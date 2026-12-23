#!/usr/bin/env python3
"""Evaluate frozen LPCodec2 v2.0.0 and external baselines on the 15-array unseen non-Earth holdout supplement.

Writes detailed per-dataset and stratum-weighted results to ./tmp/heldout_v2/part_b_results.json.
"""

from __future__ import annotations

import io
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import blosc2
import geozl
import imagecodecs
import lpcodec
from lpcodec import Dither, Tolerance
import numpy as np
import openzl.ext as zl
from pcodec import ChunkConfig, standalone as pco
import soundfile as sf
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parent.parent
PART_B_DIR = REPO_ROOT / "tmp" / "heldout_v2" / "non_earth"
MANIFEST_PATH = PART_B_DIR / "manifest.json"
OUT_JSON = REPO_ROOT / "tmp" / "heldout_v2" / "part_b_results.json"

DITHER_SEED = 0x4C50_4332_2026_0001


def nodata_arg(meta: dict[str, Any]):
    nd = meta.get("nodata")
    if nd is None:
        return None
    if nd == "NaN":
        return "nan"
    if "float" in meta["dtype"] or "complex" in meta["dtype"]:
        return float(nd)
    return int(nd)


def valid_mask(arr: np.ndarray, nd_raw) -> np.ndarray:
    if np.issubdtype(arr.dtype, np.complexfloating):
        return np.isfinite(arr.real) & np.isfinite(arr.imag)
    if nd_raw == "NaN":
        return np.isfinite(arr)
    if nd_raw is not None:
        if np.issubdtype(arr.dtype, np.floating):
            return np.isfinite(arr) & (arr != float(nd_raw))
        return arr != int(nd_raw)
    if np.issubdtype(arr.dtype, np.floating):
        return np.isfinite(arr)
    return np.ones(arr.shape, dtype=bool)


def error_diagnostics(
    ref: np.ndarray,
    dec: np.ndarray,
    nd_raw,
    emax_arr_or_scalar: np.ndarray | float,
    sigma_ref: float,
) -> dict[str, Any]:
    vm = valid_mask(ref, nd_raw)
    vm_dec = valid_mask(dec, nd_raw)
    sentinel_viol = int(np.sum(vm != vm_dec))

    if np.issubdtype(ref.dtype, np.complexfloating):
        err_re = (dec.real.astype(np.float64) - ref.real.astype(np.float64))[vm]
        err_im = (dec.imag.astype(np.float64) - ref.imag.astype(np.float64))[vm]
        err_flat = np.concatenate([err_re, err_im])
        src_flat = np.concatenate([ref.real.astype(np.float64)[vm], ref.imag.astype(np.float64)[vm]])
        if isinstance(emax_arr_or_scalar, np.ndarray):
            em_b = np.broadcast_to(emax_arr_or_scalar.astype(np.float64), ref.shape)[vm]
            em_flat = np.concatenate([em_b, em_b])
        else:
            em_flat = np.full(err_flat.shape, float(emax_arr_or_scalar), dtype=np.float64)
        # Lag-1 along longest axis on real part
        ax_long = int(np.argmax(ref.shape))
        s0 = [slice(None)] * ref.ndim
        s1 = [slice(None)] * ref.ndim
        s0[ax_long] = slice(0, -1)
        s1[ax_long] = slice(1, None)
        m_pair = vm[tuple(s0)] & vm[tuple(s1)]
        e0 = (dec.real[tuple(s0)].astype(np.float64) - ref.real[tuple(s0)].astype(np.float64))[m_pair]
        e1 = (dec.real[tuple(s1)].astype(np.float64) - ref.real[tuple(s1)].astype(np.float64))[m_pair]
        e_grid = np.where(vm, dec.real.astype(np.float64) - ref.real.astype(np.float64), np.nan)
    else:
        err_grid_full = dec.astype(np.float64) - ref.astype(np.float64)
        err_flat = err_grid_full[vm]
        src_flat = ref.astype(np.float64)[vm]
        if isinstance(emax_arr_or_scalar, np.ndarray):
            em_flat = np.broadcast_to(emax_arr_or_scalar.astype(np.float64), ref.shape)[vm]
        else:
            em_flat = np.full(err_flat.shape, float(emax_arr_or_scalar), dtype=np.float64)
        ax_long = int(np.argmax(ref.shape))
        s0 = [slice(None)] * ref.ndim
        s1 = [slice(None)] * ref.ndim
        s0[ax_long] = slice(0, -1)
        s1[ax_long] = slice(1, None)
        m_pair = vm[tuple(s0)] & vm[tuple(s1)]
        e0 = err_grid_full[tuple(s0)][m_pair]
        e1 = err_grid_full[tuple(s1)][m_pair]
        e_grid = np.where(vm, err_grid_full, np.nan)

    if err_flat.size == 0:
        return {
            "bound_violations": 0,
            "sentinel_violations": sentinel_viol,
            "max_norm_err": 0.0,
            "rmse": 0.0,
            "rmse_over_sigma": 0.0,
            "mean_err": 0.0,
            "corr_x_e": 0.0,
            "lag1_ac": 0.0,
            "pool_ratio_256": 1.0,
        }

    abs_e = np.abs(err_flat)
    tol_allow = em_flat + np.maximum(1e-12, 1e-6 * em_flat)
    bound_viol = int(np.sum((abs_e > tol_allow) & (em_flat >= 0)))
    pos_em = em_flat > 0
    max_norm = float(np.max(abs_e[pos_em] / em_flat[pos_em])) if np.any(pos_em) else float(np.max(abs_e))
    rmse = float(np.sqrt(np.mean(err_flat ** 2)))
    mean_err = float(np.mean(err_flat))

    if rmse > 0.0 and np.std(src_flat) > 0.0:
        st = max(1, err_flat.size // 500_000)
        corr_xe = float(np.corrcoef(src_flat[::st], err_flat[::st])[0, 1])
    else:
        corr_xe = 0.0

    if rmse > 0.0 and e0.size >= 16 and np.std(e0) > 0.0 and np.std(e1) > 0.0:
        st2 = max(1, e0.size // 500_000)
        lag1 = float(np.corrcoef(e0[::st2], e1[::st2])[0, 1])
    else:
        lag1 = 0.0

    # Regional pooling ratio over M = 256 contiguous valid samples (16x16 in >=2D, 256 in 1D)
    pool_ratio = 1.0
    if rmse > 0.0:
        if e_grid.ndim >= 2 and e_grid.shape[-2] >= 16 and e_grid.shape[-1] >= 16:
            ny = (e_grid.shape[-2] // 16) * 16
            nx = (e_grid.shape[-1] // 16) * 16
            sub = e_grid[..., :ny, :nx].reshape(-1, ny // 16, 16, nx // 16, 16)
            valid_blk = np.all(np.isfinite(sub), axis=(2, 4))
            if int(np.sum(valid_blk)) >= 8:
                blk_means = np.mean(sub.transpose(0, 1, 3, 2, 4)[valid_blk], axis=(1, 2))
                pool_ratio = float(np.sqrt(np.mean(blk_means ** 2)) * 16.0 / rmse)
        elif e_grid.size >= 2048:
            n1 = (e_grid.size // 256) * 256
            sub1 = e_grid.reshape(-1)[:n1].reshape(-1, 256)
            valid_blk = np.all(np.isfinite(sub1), axis=1)
            if int(np.sum(valid_blk)) >= 8:
                blk_means = np.mean(sub1[valid_blk], axis=1)
                pool_ratio = float(np.sqrt(np.mean(blk_means ** 2)) * 16.0 / rmse)

    return {
        "bound_violations": bound_viol,
        "sentinel_violations": sentinel_viol,
        "max_norm_err": round(max_norm, 6),
        "rmse": float(f"{rmse:.6g}"),
        "rmse_over_sigma": round(rmse / sigma_ref, 5) if sigma_ref > 0 else 0.0,
        "mean_err": float(f"{mean_err:.6g}"),
        "corr_x_e": round(corr_xe, 5),
        "lag1_ac": round(lag1, 5),
        "pool_ratio_256": round(pool_ratio, 4),
    }


def eval_codec_once(encode_fn, decode_fn, nbytes: int) -> tuple[bytes, np.ndarray, float, float]:
    t0 = time.perf_counter_ns()
    comp = encode_fn()
    enc_ns = max(1, time.perf_counter_ns() - t0)
    t1 = time.perf_counter_ns()
    dec = decode_fn(comp)
    dec_ns = max(1, time.perf_counter_ns() - t1)
    return comp, dec, round((nbytes / 1e6) / (enc_ns / 1e9), 2), round((nbytes / 1e6) / (dec_ns / 1e9), 2)


def decode_lpc(data: bytes, ref_arr: np.ndarray, num_threads: int = 8) -> np.ndarray:
    dec = lpcodec.decode(data, num_threads=num_threads)
    if np.issubdtype(ref_arr.dtype, np.complexfloating):
        return dec.view(ref_arr.dtype).reshape(ref_arr.shape)
    return dec


def scalar_view_for_competitors(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.complex64:
        return np.ascontiguousarray(arr.view(np.float32).reshape(*arr.shape, 2))
    if arr.dtype == np.complex128:
        return np.ascontiguousarray(arr.view(np.float64).reshape(*arr.shape, 2))
    return arr


def run_lossless_baselines(arr: np.ndarray, meta: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    nb = arr.nbytes
    nd = nodata_arg(meta)
    s_arr = scalar_view_for_competitors(arr)

    # 1. LPCodec2 (default & fast; multi-threaded execution is byte-exact identical to 1T)
    for key, eff in [
        ("lpcodec2", "default"),
        ("lpcodec2_fast", "fast"),
    ]:
        comp, dec, embs, dmbs = eval_codec_once(
            lambda eff=eff: lpcodec.encode(arr, effort=eff, nodata=nd, num_threads=8),
            lambda b: decode_lpc(b, arr, 8),
            nb,
        )
        assert dec.shape == arr.shape and dec.dtype == arr.dtype and memoryview(dec).tobytes() == memoryview(arr).tobytes()
        out[key] = {"bytes": len(comp), "ratio": round(nb / len(comp), 4), "enc_mbs_diag": embs, "dec_mbs_diag": dmbs}

    # 2. Zstd-3
    zc = zstd.ZstdCompressor(level=3)
    zd = zstd.ZstdDecompressor()
    raw_b = arr.tobytes()
    comp, _, embs, dmbs = eval_codec_once(lambda: zc.compress(raw_b), lambda b: np.frombuffer(zd.decompress(b), dtype=arr.dtype).reshape(arr.shape), nb)
    out["zstd_3"] = {"bytes": len(comp), "ratio": round(nb / len(comp), 4), "enc_mbs_diag": embs, "dec_mbs_diag": dmbs}

    # 3. Blosc2-Zstd3-Bitshuffle
    comp, _, embs, dmbs = eval_codec_once(
        lambda: blosc2.compress(raw_b, typesize=arr.dtype.itemsize, clevel=3, filter=blosc2.Filter.BITSHUFFLE, codec=blosc2.Codec.ZSTD),
        lambda b: np.frombuffer(blosc2.decompress(b), dtype=arr.dtype).reshape(arr.shape),
        nb,
    )
    out["blosc_zstd3_bitshf"] = {"bytes": len(comp), "ratio": round(nb / len(comp), 4), "enc_mbs_diag": embs, "dec_mbs_diag": dmbs}

    # 4. Pcodec-8 (supports 16/32/64-bit ints & floats)
    if s_arr.dtype.itemsize in (2, 4, 8):
        flat = s_arr.reshape(-1)
        cfg = ChunkConfig()
        comp, _, embs, dmbs = eval_codec_once(
            lambda: bytes(pco.simple_compress(flat, cfg)),
            lambda b: pco.simple_decompress(b).reshape(s_arr.shape),
            nb,
        )
        out["pcodec"] = {"bytes": len(comp), "ratio": round(nb / len(comp), 4), "enc_mbs_diag": embs, "dec_mbs_diag": dmbs}

    # 5. OpenZL-Generic
    try:
        def _ozl_enc():
            c = zl.Compressor()
            g = zl.graphs.generic(c)
            c.select_starting_graph(g)
            cctx = zl.CCtx()
            cctx.ref_compressor(c)
            return cctx.compress([zl.Input.from_array(s_arr)])
        dctx = zl.DCtx()
        comp, _, embs, dmbs = eval_codec_once(_ozl_enc, lambda b: dctx.decompress(b)[0].to_numpy().reshape(s_arr.shape), nb)
        out["openzl_generic"] = {"bytes": len(comp), "ratio": round(nb / len(comp), 4), "enc_mbs_diag": embs, "dec_mbs_diag": dmbs}
    except Exception:
        pass

    # 6. GeoZL-MED-Entropy (>= 2D)
    if s_arr.ndim >= 2:
        try:
            recipe = "med>zigzag>entropy" if s_arr.dtype.itemsize == 1 else "med>zigzag>transpose>entropy"
            gr = geozl.graph(np.zeros(s_arr.shape, s_arr.dtype), recipe)
            comp, _, embs, dmbs = eval_codec_once(
                lambda: geozl.compress(s_arr, graph=gr),
                lambda b: geozl.decompress(b, verify=False).view(s_arr.dtype).reshape(s_arr.shape),
                nb,
            )
            out["geozl_med_entropy"] = {"bytes": len(comp), "ratio": round(nb / len(comp), 4), "enc_mbs_diag": embs, "dec_mbs_diag": dmbs}
        except Exception:
            pass

    # 7. FLAC on 1D int16 audio
    if arr.ndim == 1 and arr.dtype == np.int16:
        def _flac_enc():
            buf = io.BytesIO()
            sf.write(buf, arr, 48000, format="FLAC", subtype="PCM_16")
            return buf.getvalue()
        comp, _, embs, dmbs = eval_codec_once(_flac_enc, lambda b: sf.read(io.BytesIO(b), dtype="int16")[0], nb)
        out["flac"] = {"bytes": len(comp), "ratio": round(nb / len(comp), 4), "enc_mbs_diag": embs, "dec_mbs_diag": dmbs}

    return out


def run_tier_eval(
    arr: np.ndarray,
    meta: dict[str, Any],
    sigma_arr: np.ndarray | None,
    mult: float,
    tier_key: str,
) -> dict[str, Any]:
    se = meta["standard_error"]
    nb = arr.nbytes
    nd = nodata_arg(meta)
    nd_raw = meta.get("nodata")

    if se["kind"] == "exact_discrete" or mult <= 0.0:
        comp, dec, embs, dmbs = eval_codec_once(
            lambda: lpcodec.encode(arr, effort="default", nodata=nd, num_threads=8),
            lambda b: decode_lpc(b, arr, 8),
            nb,
        )
        return {
            "exact_fallback": True,
            "lpcodec2_dither": {
                "bytes": len(comp),
                "ratio": round(nb / len(comp), 4),
                "enc_mbs_diag": embs,
                "dec_mbs_diag": dmbs,
                **error_diagnostics(arr, dec, nd_raw, 0.0, 0.0),
            },
        }

    sigma_ref = float(se.get("sigma_scalar", 0.0) or 0.0)
    is_int = arr.dtype.kind in "iu"
    tier_out: dict[str, Any] = {"exact_fallback": False}

    if sigma_arr is not None:
        emax_grid = sigma_arr.astype(np.float64) * mult
        if is_int:
            emax_grid = np.floor(emax_grid)
        lpc_tol_kw: dict[str, Any] = {"max_error_map": emax_grid, "nan_sigma_policy": "lossless"}
        pos_s = sigma_arr[np.isfinite(sigma_arr) & (sigma_arr > 0)]
        scalar_bound = float(np.min(pos_s)) * mult
    else:
        scalar_bound = sigma_ref * mult
        if is_int:
            scalar_bound = float(math.floor(scalar_bound))
        tol_lpc = Tolerance.lossless() if scalar_bound <= 0.0 else Tolerance.absolute(scalar_bound)
        lpc_tol_kw = {"tolerance": tol_lpc}
        emax_grid = scalar_bound

    if is_int:
        scalar_bound = float(math.floor(scalar_bound))

    # 1. LPCodec2 dithered and undithered (num_threads=8 is byte-exact identical to num_threads=1)
    for key, dith in [
        ("lpcodec2_dither", Dither.seeded(DITHER_SEED)),
        ("lpcodec2_undith", Dither.none()),
    ]:
        comp, dec, embs, dmbs = eval_codec_once(
            lambda dith=dith: lpcodec.encode(arr, effort="default", dither=dith, nodata=nd, num_threads=8, **lpc_tol_kw),
            lambda b: decode_lpc(b, arr, 8),
            nb,
        )
        diag = error_diagnostics(arr, dec, nd_raw, emax_grid, sigma_ref)
        tier_out[key] = {
            "bytes": len(comp),
            "ratio": round(nb / len(comp), 4),
            "enc_mbs_diag": embs,
            "dec_mbs_diag": dmbs,
            **diag,
        }

    # Scalar-bound external error-bounded competitors (on non-sentinel or finite-filled scalar view)
    s_arr = scalar_view_for_competitors(arr)
    has_nan = bool(np.issubdtype(s_arr.dtype, np.floating) and np.isnan(s_arr).any())

    if scalar_bound > 0.0:
        # LERC (supports NaN natively in 2D/3D!)
        if s_arr.ndim in (2, 3) and s_arr.dtype.itemsize <= 8:
            try:
                comp, dec_s, embs, dmbs = eval_codec_once(
                    lambda: bytes(imagecodecs.lerc_encode(s_arr, level=scalar_bound)),
                    lambda b: imagecodecs.lerc_decode(b),
                    nb,
                )
                dec_full = dec_s.view(arr.dtype).reshape(arr.shape) if np.issubdtype(arr.dtype, np.complexfloating) else dec_s.reshape(arr.shape)
                tier_out["lerc"] = {
                    "bytes": len(comp),
                    "ratio": round(nb / len(comp), 4),
                    "enc_mbs_diag": embs,
                    "dec_mbs_diag": dmbs,
                    **error_diagnostics(arr, dec_full, nd_raw, scalar_bound, sigma_ref),
                }
            except Exception:
                pass

        # GeoZL-Linear (>= 2D integer/float without NaN, or integer sentinel)
        if s_arr.ndim >= 2 and not has_nan:
            try:
                recipe = "med>zigzag>entropy" if s_arr.dtype.itemsize == 1 else "med>zigzag>transpose>entropy"
                nd_gzl = int(nd_raw) if (nd_raw is not None and is_int) else None
                comp, dec_s, embs, dmbs = eval_codec_once(
                    lambda: geozl.compress(s_arr, graph=geozl.graph(s_arr, recipe, error=scalar_bound, nodata=nd_gzl)),
                    lambda b: geozl.decompress(b, verify=False).view(s_arr.dtype).reshape(s_arr.shape),
                    nb,
                )
                tier_out["geozl_linear"] = {
                    "bytes": len(comp),
                    "ratio": round(nb / len(comp), 4),
                    "enc_mbs_diag": embs,
                    "dec_mbs_diag": dmbs,
                    **error_diagnostics(arr, dec_s, nd_raw, scalar_bound, sigma_ref),
                }
            except Exception:
                pass

        # SZ3, ZFP, SPERR on clean finite arrays (no NaN / integer sentinel that they would smear across neighbors)
        if not has_nan and nd_raw is None and s_arr.ndim in (1, 2, 3, 4):
            work_dt = np.float32 if s_arr.dtype in (np.float32, np.int8, np.uint8, np.int16, np.uint16) else np.float64
            f_arr = np.ascontiguousarray(s_arr, dtype=work_dt)
            lim_i = np.iinfo(s_arr.dtype) if is_int else None

            def _back(x_f: np.ndarray) -> np.ndarray:
                if is_int:
                    x_r = np.clip(np.rint(x_f), lim_i.min, lim_i.max).astype(s_arr.dtype)
                    return x_r.reshape(arr.shape)
                if np.issubdtype(arr.dtype, np.complexfloating):
                    return x_f.astype(np.float32).view(arr.dtype).reshape(arr.shape)
                return x_f.astype(arr.dtype).reshape(arr.shape)

            # SZ3-Abs
            try:
                comp, dec_f, embs, dmbs = eval_codec_once(
                    lambda: bytes(imagecodecs.sz3_encode(f_arr, mode="abs", abs=scalar_bound)),
                    lambda b: imagecodecs.sz3_decode(b, f_arr.shape, work_dt),
                    nb,
                )
                dec_a = _back(dec_f)
                tier_out["sz3_abs"] = {
                    "bytes": len(comp),
                    "ratio": round(nb / len(comp), 4),
                    "enc_mbs_diag": embs,
                    "dec_mbs_diag": dmbs,
                    **error_diagnostics(arr, dec_a, nd_raw, scalar_bound, sigma_ref),
                }
            except Exception:
                pass

            # ZFP-Accuracy
            try:
                comp, dec_f, embs, dmbs = eval_codec_once(
                    lambda: bytes(imagecodecs.zfp_encode(f_arr, level=scalar_bound, mode="accuracy", numthreads=1)),
                    lambda b: imagecodecs.zfp_decode(b, numthreads=1),
                    nb,
                )
                dec_a = _back(dec_f)
                tier_out["zfp_acc"] = {
                    "bytes": len(comp),
                    "ratio": round(nb / len(comp), 4),
                    "enc_mbs_diag": embs,
                    "dec_mbs_diag": dmbs,
                    **error_diagnostics(arr, dec_a, nd_raw, scalar_bound, sigma_ref),
                }
            except Exception:
                pass

            # SPERR-PWE (2D / 3D)
            if f_arr.ndim in (2, 3):
                try:
                    comp, dec_f, embs, dmbs = eval_codec_once(
                        lambda: bytes(imagecodecs.sperr_encode(f_arr, scalar_bound, "pwe", numthreads=1)),
                        lambda b: imagecodecs.sperr_decode(b, numthreads=1),
                        nb,
                    )
                    dec_a = _back(dec_f)
                    tier_out["sperr_pwe"] = {
                        "bytes": len(comp),
                        "ratio": round(nb / len(comp), 4),
                        "enc_mbs_diag": embs,
                        "dec_mbs_diag": dmbs,
                        **error_diagnostics(arr, dec_a, nd_raw, scalar_bound, sigma_ref),
                    }
                except Exception:
                    pass

    return tier_out


def compute_stratum_weighted(ds_results: list[dict[str, Any]], tier_getter) -> dict[str, Any]:
    by_stratum: dict[str, list[float]] = {}
    shares: dict[str, float] = {}
    for d in ds_results:
        val = tier_getter(d)
        if val is None:
            return {"eligible_count": sum(1 for x in ds_results if tier_getter(x) is not None), "complete": False}
        sid = d["global_volume"]["stratum_id"]
        shares[sid] = float(d["global_volume"]["stratum_global_share"])
        by_stratum.setdefault(sid, []).append(1.0 / float(val))  # compressed / raw fraction
    total_share = sum(shares.values())
    expected_frac = sum((shares[sid] / total_share) * (sum(fracs) / len(fracs)) for sid, fracs in by_stratum.items())
    return {
        "eligible_count": len(ds_results),
        "complete": True,
        "non_earth_vol_cr": round(1.0 / expected_frac, 4),
        "bytes_saved_pct": round(100.0 * (1.0 - expected_frac), 2),
    }


def main() -> None:
    prev_pb: dict[str, Any] | None = None
    if OUT_JSON.exists():
        prev_pb = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        hv2_json = REPO_ROOT / "docs" / "experiments" / "heldout_v2_results.json"
        if hv2_json.exists():
            prev_pb = json.loads(hv2_json.read_text(encoding="utf-8")).get("part_b_nonearth")
    prev_by_name = {d["name"]: d for d in prev_pb.get("datasets", [])} if prev_pb else {}

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ds_results: list[dict[str, Any]] = []

    for idx, meta in enumerate(manifest["datasets"], 1):
        name = meta["name"]
        arr = np.load(PART_B_DIR / meta["file"])
        se = meta["standard_error"]
        sigma_arr = np.load(PART_B_DIR / se["sigma_file"]) if se.get("sigma_file") else None
        vq_mult = float(se.get("vq_crossover_sigma_mult", 0.0) or 0.0)

        print(f"[{idx:2d}/15] Benchmarking {name} ({arr.shape} {arr.dtype}, {arr.nbytes/1e6:.2f} MB)...", flush=True)
        lossless_res = run_lossless_baselines(arr, meta)
        tiers_res = {
            "0.25sigma": run_tier_eval(arr, meta, sigma_arr, 0.25, "0.25sigma"),
            "0.50sigma": run_tier_eval(arr, meta, sigma_arr, 0.50, "0.50sigma"),
            "1.00sigma": run_tier_eval(arr, meta, sigma_arr, 1.00, "1.00sigma"),
            "vq_xovr": run_tier_eval(arr, meta, sigma_arr, vq_mult, "vq_xovr"),
        }
        # Preserve any pre-existing augmented external baselines (e.g. `falcons`) not emitted here.
        if name in prev_by_name:
            od = prev_by_name[name]
            for k, v in od.get("lossless", {}).items():
                lossless_res.setdefault(k, v)
            for tk, tv in od.get("tiers", {}).items():
                if tk in tiers_res:
                    for k, v in tv.items():
                        tiers_res[tk].setdefault(k, v)
        print(
            f"       lossless LPCodec2={lossless_res['lpcodec2']['ratio']:.2f}x (Pco={lossless_res.get('pcodec', {}).get('ratio', 0):.2f}x, Zstd={lossless_res['zstd_3']['ratio']:.2f}x) | "
            f"0.25sig={tiers_res['0.25sigma']['lpcodec2_dither']['ratio']:.2f}x | "
            f"0.50sig={tiers_res['0.50sigma']['lpcodec2_dither']['ratio']:.2f}x | "
            f"1.00sig={tiers_res['1.00sigma']['lpcodec2_dither']['ratio']:.2f}x | "
            f"VQ-Xovr={tiers_res['vq_xovr']['lpcodec2_dither']['ratio']:.2f}x",
            flush=True,
        )
        ds_results.append(
            {
                **meta,
                "lossless": lossless_res,
                "tiers": tiers_res,
            }
        )

    agg_lossless_keys = [
        "lpcodec2",
        "lpcodec2_fast",
        "zstd_3",
        "blosc_zstd3_bitshf",
        "pcodec",
        "openzl_generic",
    ]
    if prev_pb:
        for k in prev_pb.get("aggregates", {}).get("lossless", {}):
            if k not in agg_lossless_keys:
                agg_lossless_keys.append(k)
    aggregates = {
        "lossless": {
            k: compute_stratum_weighted(ds_results, lambda d, k=k: d["lossless"].get(k, {}).get("ratio"))
            for k in agg_lossless_keys
        },
        "tiers_lpcodec2_dither": {
            tk: compute_stratum_weighted(ds_results, lambda d, tk=tk: d["tiers"][tk]["lpcodec2_dither"]["ratio"])
            for tk in ("0.25sigma", "0.50sigma", "1.00sigma", "vq_xovr")
        },
    }
    out = {
        "suite": "lpcodec_heldout_v2_part_b_nonearth",
        "codec_version": lpcodec.__version__,
        "dataset_count": len(ds_results),
        "total_bytes": sum(d["nbytes"] for d in ds_results),
        "aggregates": aggregates,
        "datasets": ds_results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_JSON} | Non-Earth GLOBAL-VOL summary:", json.dumps(aggregates, indent=2), flush=True)


if __name__ == "__main__":
    main()
