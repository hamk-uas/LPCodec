#!/usr/bin/env python3
"""Reproducible supplementary benchmarks for `paper/main.tex` Section 8:

  1. 77-array `C-Blosc2 2.15` (`ByteShuffle` and `BitShuffle` + `Zstd-3`, `256 KiB` blocks)
     lossless `GLOBAL-VOL` compression ratios (`blosc77_lossless`).
  2. Matched-subset `LPCodec2` (`Effort::Default`, `1T` & `18T`) throughput (`MB/s`),
     `1T` vs. `18T` external compression ratios, and matched-subset lossy error-integrity
     metrics (`mean |AC_1|` and `16x16` regional-averaging excess) for `Table 5` (`matched_subsets`).
  3. `CCSDS 123.0-B-2` (`tmp/ccsds123/libccsds123.so`, BSQ Hybrid Entropy Coder) vs. `LPCodec2`
     across all four 16-bit 3D hyperspectral cubes (`ccsds123_hsi_3d`).
  4. `FITS fpack` (`astropy.io.fits.CompImageHDU`, `RICE_1` + `SUBTRACTIVE_DITHER_1`) vs.
     `LPCodec2` on astronomical floating-point arrays and 10-generation re-tiling drift (`fits_fpack`).
  5. Cloud byte-range partial-box reads (`parse_chunk_directory_prefix` + `plan_box_partial_decode`
     + `gather_box_partial_decode`) and zero-transcode streaming sensor muxing (`mux_subchunk_frames`)
     vs. monolithic `Blosc2+ByteShuf+Zstd-3` and `Pcodec-8` (`partial_reads_and_mux`).
  6. 13-stratum `GLOBAL-VOL` weight-sensitivity analysis (`weight_sensitivity`) and `TESSERA v2`
     full-rank `Chunk-PCA` decoded-basis orthonormality / cross-channel error correlation
     (`chunk_pca_orthogonality`).

Writes: `docs/experiments/paper_supplementary_benchmarks.json`
"""

from __future__ import annotations

import ctypes
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

from astropy.io import fits
import imagecodecs
import lpcodec
from lpcodec import (
    Dither,
    Tolerance,
    derive_chunk_key,
    encode_subchunk_frame_at_index,
    gather_box_partial_decode,
    mux_subchunk_frames,
    parse_chunk_directory_prefix,
    plan_box_partial_decode,
    reencode,
)
import numcodecs
from numcodecs import Blosc
import numpy as np
import pcodec

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from augment_dev_falcons_and_preproc import falcons_abs_timed, falcons_lossless_timed  # noqa: E402
from bench_dev_speed_pareto import host_summary, lpcodec2_encode_decode_tier  # noqa: E402
from exp_earthcompress_and_hpc_codecs import (  # noqa: E402
    error_integrity,
    run_geozl_linear,
    run_geozl_lossless,
    run_lerc,
    run_quant_pco,
    run_safeguarded,
)
import volume_weights as vw  # noqa: E402

from pyfalcons import falcons, falconsAlgorithm, falconsConfig, falconsErrorBoundMode

DEV_DIR = ROOT / "tmp" / "sample_data"
OUT_JSON = ROOT / "docs" / "experiments" / "paper_supplementary_benchmarks.json"
CCSDS_SO = ROOT / "tmp" / "ccsds123" / "libccsds123.so"


def load_dev_corpus() -> list[dict[str, Any]]:
    manifest = json.loads((DEV_DIR / "manifest.json").read_text(encoding="utf-8"))["datasets"]
    vw.attach_normalized_volume_weights(manifest)
    out = []
    for d in manifest:
        arr = np.load(DEV_DIR / d["file"])
        se = d.get("standard_error") or {}
        sig_file = se.get("sigma_file")
        sig_arr = np.load(DEV_DIR / sig_file) if sig_file and (DEV_DIR / sig_file).exists() else None
        out.append({
            "meta": d,
            "name": d["name"],
            "stratum_id": d["global_volume"]["stratum_id"],
            "arr": arr,
            "sigma_arr": sig_arr,
            "is_complex": str(d.get("dtype", "")).startswith("complex"),
            "raw_bytes": int(arr.nbytes),
            "w_all": float(d["global_volume"]["weight_all"]),
            "w_scalar": float(d["global_volume"].get("weight_scalar", 0.0)),
        })
    return out


def bench_blosc77(loaded: list[dict[str, Any]], lp2_ll_cr: float) -> dict[str, Any]:
    prev_thr = numcodecs.blosc.use_threads
    numcodecs.blosc.use_threads = False
    try:
        res: dict[str, Any] = {}
        for key, shuf in [("byteshuf_zstd3", Blosc.SHUFFLE), ("bitshuf_zstd3", Blosc.BITSHUFFLE)]:
            codec = Blosc(cname="zstd", clevel=3, shuffle=shuf, blocksize=256 * 1024)
            w_frac = 0.0
            tot_comp = 0
            tot_raw = 0
            for it in loaded:
                a = np.ascontiguousarray(it["arr"])
                # View complex64/128 as float32/float64 pairs so Blosc shuffles component typesize cleanly
                if a.dtype == np.complex64:
                    a_in = a.view(np.float32)
                elif a.dtype == np.complex128:
                    a_in = a.view(np.float64)
                else:
                    a_in = a
                enc = codec.encode(a_in)
                nb = len(enc)
                tot_comp += nb
                tot_raw += it["raw_bytes"]
                w_frac += it["w_all"] * (nb / it["raw_bytes"])
            gvol_cr = 1.0 / w_frac
            saved_vs_blosc_pct = (1.0 - gvol_cr / lp2_ll_cr) * 100.0
            res[key] = {
                "n_datasets": len(loaded),
                "comp_bytes": int(tot_comp),
                "pool_cr": round(tot_raw / tot_comp, 4),
                "gvol_cr": round(gvol_cr, 4),
                "lp2_savings_over_baseline_pct": round(saved_vs_blosc_pct, 2),
            }
        return res
    finally:
        numcodecs.blosc.use_threads = prev_thr


def _lp2_decode_025(item: dict[str, Any], dithered: bool = True) -> tuple[bytes, np.ndarray, float]:
    arr = item["arr"]
    dmeta = item["meta"]
    raw_nd = dmeta.get("nodata")
    nd = np.nan if (isinstance(raw_nd, str) and raw_nd.lower() == "nan") else raw_nd
    se = dmeta.get("standard_error") or {}
    sig_arr = item["sigma_arr"]
    is_exact = (not se) or se.get("kind") == "exact_discrete" or se.get("error_model") == "exact"
    if is_exact:
        enc = lpcodec.encode(arr, nodata=nd, effort="default", num_threads=1)
        return enc, lpcodec.decode(enc, num_threads=1), 0.0
    dith = 42 if dithered else "none"
    if sig_arr is not None:
        pos = sig_arr[np.isfinite(sig_arr) & (sig_arr > 0)]
        sig_med = float(np.median(pos)) if pos.size else 0.0
        enc = lpcodec.encode(
            arr,
            nodata=nd,
            noise_sigma_map=sig_arr,
            step_over_sigma=0.5,
            nan_sigma_policy="lossless",
            dither=dith,
            effort="default",
            num_threads=1,
        )
        return enc, lpcodec.decode(enc, num_threads=1), 0.25 * sig_med
    sig_val = float(se.get("sigma_scalar") or 0.0)
    if sig_val <= 0.0 or not math.isfinite(sig_val):
        enc = lpcodec.encode(arr, nodata=nd, effort="default", num_threads=1)
        return enc, lpcodec.decode(enc, num_threads=1), 0.0
    tol = Tolerance.from_noise_sigma(sig_val, step_over_sigma=0.5)
    enc = lpcodec.encode(arr, nodata=nd, tolerance=tol, dither=dith, effort="default", num_threads=1)
    return enc, lpcodec.decode(enc, num_threads=1), 0.25 * sig_val


def _pool16_ratio(err: np.ndarray, valid: np.ndarray, rmse: float) -> float | None:
    """Ratio of 256-sample (`16x16` on >=2D, `256` along-track on 1D) regional-mean error to ideal `RMSE / 16`."""
    if rmse <= 1e-30:
        return 1.0
    if err.ndim >= 2 and err.shape[-2] >= 32 and err.shape[-1] >= 32:
        lead = int(math.prod(err.shape[:-2])) if err.ndim > 2 else 1
        e2 = err.reshape(lead, err.shape[-2], err.shape[-1])
        v2 = valid.reshape(lead, valid.shape[-2], valid.shape[-1])
        ny, nx = (e2.shape[1] // 16) * 16, (e2.shape[2] // 16) * 16
        eb = e2[:, :ny, :nx].reshape(lead, ny // 16, 16, nx // 16, 16)
        vb = v2[:, :ny, :nx].reshape(lead, ny // 16, 16, nx // 16, 16)
        full = vb.all(axis=(2, 4))
        if int(full.sum()) >= 8:
            means = eb.mean(axis=(2, 4))[full]
            return float(np.sqrt(np.mean(means * means)) / (rmse / 16.0))
    valid_e = err[valid]
    nb = valid_e.size // 256
    if nb >= 8:
        means = valid_e[: nb * 256].reshape(nb, 256).mean(axis=1)
        return float(np.sqrt(np.mean(means * means)) / (rmse / 16.0))
    return None


def _err_corr_metrics(orig: np.ndarray, rec: np.ndarray, nd_raw: Any) -> tuple[float, float | None]:
    if nd_raw == "nan":
        valid = np.isfinite(orig)
    elif nd_raw is not None:
        valid = orig != nd_raw
    else:
        valid = np.ones(orig.shape, dtype=bool)
    err = np.where(valid, rec.astype(np.float64) - orig.astype(np.float64), 0.0)
    ve = err[valid]
    if ve.size < 32:
        return 0.0, None
    rmse = float(np.sqrt(np.mean(ve * ve)))
    if rmse <= 1e-30:
        return 0.0, 1.0
    # Lag-1 neighbor correlation along last axis on valid adjacent pairs
    v_adj = valid[..., 1:] & valid[..., :-1]
    if int(v_adj.sum()) >= 16:
        e0 = err[..., :-1][v_adj]
        e1 = err[..., 1:][v_adj]
        s0, s1 = float(np.std(e0)), float(np.std(e1))
        ac1 = abs(float(np.corrcoef(e0, e1)[0, 1])) if (s0 > 1e-30 and s1 > 1e-30) else 0.0
    else:
        ac1 = 0.0
    return ac1, _pool16_ratio(err, valid, rmse)


def bench_matched_subsets(loaded: list[dict[str, Any]]) -> dict[str, Any]:
    ec_doc = json.loads((ROOT / "docs/experiments/earthcompress_and_hpc_codecs.json").read_text(encoding="utf-8"))
    par_doc = json.loads((ROOT / "docs/experiments/dev_speed_pareto.json").read_text(encoding="utf-8"))
    scalar_items = [it for it in loaded if not it["is_complex"]]
    by_name = {it["name"]: it for it in scalar_items}

    # 1. Lossless matched subsets: measure live v2.0.5 LPCodec2 1T & 18T per-dataset timings
    ll_per_ds = {r["name"]: r for r in ec_doc["lossless_per_dataset"]}
    lp2_ll_timing: dict[str, dict[str, float]] = {}
    _ = lpcodec2_encode_decode_tier(scalar_items[0]["arr"], scalar_items[0]["meta"], None, "lossless", effort="default", num_threads=0)
    for it in scalar_items:
        _, e1, d1 = lpcodec2_encode_decode_tier(it["arr"], it["meta"], None, "lossless", effort="default", num_threads=1)
        _, em, dm = lpcodec2_encode_decode_tier(it["arr"], it["meta"], None, "lossless", effort="default", num_threads=0)
        lp2_ll_timing[it["name"]] = {"e1": e1, "d1": d1, "em": em, "dm": dm}

    ll_specs = [
        ("openzl_generic", "openzl-generic", "openzl-generic-1t", None),
        ("blosc_byteshuf", "byteshuf-zstd3", "blosc-byteshf-1t", "blosc-byteshf-mt"),
        ("blosc_bitshf", "blosc-zstd3-bitshuffle", "blosc-bitshf-1t", "blosc-bitshf-mt"),
        ("falcons", None, "falcons-1t", "falcons-mt"),
        ("pcodec_8", "pco-8", "pcodec-8-1t", None),
        ("geozl_med", "geozl-med-entropy", "geozl-med-entropy-1t", None),
        ("lerc", "lerc-lossless", "lerc-1t", None),
        ("zfp_rev", "zfp-reversible", "zfp-rev-1t", "zfp-rev-mt"),
        ("jpegls", "jpegls-lossless", "jpegls-1t", None),
    ]
    ll_out: dict[str, Any] = {}
    for out_k, ec_k, p1_k, pm_k in ll_specs:
        p1 = par_doc["lossless_73_external"][p1_k]
        pm = par_doc["lossless_73_external"].get(pm_k) if pm_k else None
        if ec_k is not None:
            names = [r["name"] for r in ec_doc["lossless_per_dataset"] if ec_k in r["results"]]
        else:
            # Falcons lossless supports 1D-4D scalar arrays (72/73, excluding 5D wb2_ifs_ens_5d)
            names = [it["name"] for it in scalar_items if falcons_lossless_timed(it["arr"], openmp=False) is not None]
        assert len(names) == int(p1["n_datasets"]), (out_k, len(names), p1["n_datasets"])
        raw_mb = sum(by_name[nm]["raw_bytes"] for nm in names) / 1e6
        lp_1t_enc_s = sum(lp2_ll_timing[nm]["e1"] for nm in names)
        lp_1t_dec_s = sum(lp2_ll_timing[nm]["d1"] for nm in names)
        lp_mt_enc_s = sum(lp2_ll_timing[nm]["em"] for nm in names)
        lp_mt_dec_s = sum(lp2_ll_timing[nm]["dm"] for nm in names)
        ll_out[out_k] = {
            "n_datasets": len(names),
            "ext_1t_cr": round(float(p1["gvol_cr"]), 4),
            "ext_mt_cr": round(float(pm["gvol_cr"]), 4) if pm else None,
            "lp2_matched_cr": round(float(p1["lpcodecd_matched_gvol_cr"]), 4),
            "ext_1t_enc_mbs": round(float(p1["enc_mb_s"]), 2),
            "ext_1t_dec_mbs": round(float(p1["dec_mb_s"]), 2),
            "ext_mt_enc_mbs": round(float(pm["enc_mb_s"]), 2) if pm else None,
            "ext_mt_dec_mbs": round(float(pm["dec_mb_s"]), 2) if pm else None,
            "lp2_matched_1t_enc_mbs": round(raw_mb / max(lp_1t_enc_s, 1e-9), 2),
            "lp2_matched_1t_dec_mbs": round(raw_mb / max(lp_1t_dec_s, 1e-9), 2),
            "lp2_matched_mt_enc_mbs": round(raw_mb / max(lp_mt_enc_s, 1e-9), 2),
            "lp2_matched_mt_dec_mbs": round(raw_mb / max(lp_mt_dec_s, 1e-9), 2),
        }

    # 2. Calibrated ±0.25σ lossy matched subsets: measure per-dataset LPCodec2 1T & 18T speeds
    #    plus exact error correlation (`|AC_1|` and `16x16` regional pooling) on every active lossy array
    lp2_025_timing: dict[str, dict[str, float]] = {}
    lp2_025_err: dict[str, tuple[float, float | None]] = {}
    additive_items = [
        it for it in scalar_items if (it["meta"].get("standard_error") or {}).get("error_model") != "multiplicative"
    ]
    assert len(additive_items) == len(scalar_items) - 4

    # Warm up thread pool
    _ = lpcodec2_encode_decode_tier(additive_items[0]["arr"], additive_items[0]["meta"], additive_items[0]["sigma_arr"], "pm_0.25_sigma", effort="default", num_threads=0)
    for it in additive_items:
        nm = it["name"]
        _, e1, d1 = lpcodec2_encode_decode_tier(it["arr"], it["meta"], it["sigma_arr"], "pm_0.25_sigma", effort="default", num_threads=1, dithered=True)
        _, em, dm = lpcodec2_encode_decode_tier(it["arr"], it["meta"], it["sigma_arr"], "pm_0.25_sigma", effort="default", num_threads=0, dithered=True)
        lp2_025_timing[nm] = {"e1": e1, "d1": d1, "em": em, "dm": dm}
        _, dec_lp, tau_lp = _lp2_decode_025(it, dithered=True)
        raw_nd = it["meta"].get("nodata")
        nd_raw = "nan" if isinstance(raw_nd, str) and raw_nd.lower() == "nan" else raw_nd
        if tau_lp > 0.0 and not np.array_equal(dec_lp, it["arr"], equal_nan=True):
            lp2_025_err[nm] = _err_corr_metrics(it["arr"], dec_lp, nd_raw)

    # Reconstruct exact subset membership & external decoded error stats on active lossy arrays
    subsets_025: dict[str, list[str]] = {
        "quant_pco": [],
        "geozl_linear": [],
        "sg_falcons": [],
        "falcons_abs": [],
        "lerc": [],
        "sg_sz3": [],
        "sg_zfp": [],
        "sg_sperr": [],
    }
    ext_err_stats: dict[str, list[tuple[float, float | None]]] = {k: [] for k in subsets_025}

    for it in additive_items:
        arr = it["arr"]
        nm = it["name"]
        dmeta = it["meta"]
        raw_nd = dmeta.get("nodata")
        nd_raw = "nan" if isinstance(raw_nd, str) and raw_nd.lower() == "nan" else raw_nd
        se = dmeta.get("standard_error") or {}
        is_exact = (not se) or se.get("kind") == "exact_discrete" or se.get("error_model") == "exact"
        sig_arr = it["sigma_arr"]
        if sig_arr is not None:
            pos = sig_arr[np.isfinite(sig_arr) & (sig_arr > 0)]
            sig_scalar = float(np.median(pos)) if pos.size else 0.0
        else:
            sig_scalar = float(se.get("sigma_scalar") or 0.0)
        tau = 0.0 if (is_exact or sig_scalar <= 0.0 or not math.isfinite(sig_scalar)) else 0.25 * sig_scalar
        if arr.dtype.kind in ("i", "u") and math.floor(tau) < 1:
            tau = 0.0

        # 1. Quant+Pcodec-8
        if arr.dtype.itemsize in (2, 4, 8) and arr.dtype.kind in ("i", "u", "f"):
            if tau <= 0.0:
                subsets_025["quant_pco"].append(nm)
            else:
                qp = run_quant_pco(arr, tau, nd_raw)
                if qp is not None:
                    subsets_025["quant_pco"].append(nm)
                    if not np.array_equal(qp[1], arr, equal_nan=True):
                        ext_err_stats["quant_pco"].append(_err_corr_metrics(arr, qp[1], nd_raw))

        # 2. GeoZL-MED-Linear
        if arr.ndim >= 2 and arr.dtype != np.float16:
            if tau <= 0.0:
                if run_geozl_lossless(arr, "med>zigzag>transpose>entropy") is not None:
                    subsets_025["geozl_linear"].append(nm)
            else:
                gr = run_geozl_linear(arr, "med>zigzag>transpose>entropy", tau, nd_raw)
                if gr is not None:
                    st = error_integrity(arr, gr[1], tau, nd_raw)
                    if st["bound_ok"] and st["sentinel_ok"]:
                        subsets_025["geozl_linear"].append(nm)
                        if not np.array_equal(gr[1], arr, equal_nan=True):
                            ext_err_stats["geozl_linear"].append(_err_corr_metrics(arr, gr[1], nd_raw))

        # 3. Falcons-Abs & Safeguard Falcons
        if tau <= 0.0:
            if falcons_lossless_timed(arr, openmp=False) is not None:
                subsets_025["falcons_abs"].append(nm)
                if 1 <= arr.ndim <= 4 and arr.dtype != np.uint64:
                    subsets_025["sg_falcons"].append(nm)
        else:
            fr = falcons_abs_timed(arr, tau, nd_raw, openmp=False)
            if fr is not None:
                subsets_025["falcons_abs"].append(nm)
                if not np.array_equal(fr[1], arr, equal_nan=True):
                    ext_err_stats["falcons_abs"].append(_err_corr_metrics(arr, fr[1], nd_raw))
            if 1 <= arr.ndim <= 4 and arr.dtype in (np.float32, np.float64):
                try:
                    def _f_enc(a: np.ndarray, _t: float = tau) -> bytes:
                        clean = np.where(np.isnan(a), 0.0, a)
                        cfg = falconsConfig(*clean.shape)
                        cfg.cmprAlgo = falconsAlgorithm.INTERP
                        cfg.errorBoundMode = falconsErrorBoundMode.ABS
                        cfg.absErrorBound = float(_t)
                        cfg.openmp = False
                        comp, _ = falcons.compress(np.ascontiguousarray(clean), cfg, copy=True)
                        return bytes(comp)

                    def _f_dec(b: bytes, _dt=arr.dtype, _sh=arr.shape) -> np.ndarray:
                        u8 = np.frombuffer(b, dtype=np.uint8)
                        dec, _ = falcons.decompress(u8, _dt, _sh)
                        return dec.reshape(_sh)

                    sfr = run_safeguarded(arr, _f_enc, _f_dec, tau, nd_raw, preserve_zero=False)
                    subsets_025["sg_falcons"].append(nm)
                    if not np.array_equal(sfr[1], arr, equal_nan=True):
                        ext_err_stats["sg_falcons"].append(_err_corr_metrics(arr, sfr[1], nd_raw))
                except Exception:
                    pass

        # 4. LERC 4.0
        lr = run_lerc(arr, tau, nd_raw)
        if lr is not None:
            ok = np.array_equal(lr[1], arr, equal_nan=True) if tau <= 0 else (
                error_integrity(arr, lr[1], tau, nd_raw)["bound_ok"] and error_integrity(arr, lr[1], tau, nd_raw)["sentinel_ok"]
            )
            if ok:
                subsets_025["lerc"].append(nm)
                if tau > 0 and not np.array_equal(lr[1], arr, equal_nan=True):
                    ext_err_stats["lerc"].append(_err_corr_metrics(arr, lr[1], nd_raw))

        # 5. Safeguard SZ3 / ZFP / SPERR
        if arr.dtype in (np.float32, np.float64) and tau > 0.0:
            if 1 <= arr.ndim <= 4:
                try:
                    s_sz = run_safeguarded(
                        arr,
                        lambda a, _t=tau: bytes(imagecodecs.sz3_encode(np.where(np.isnan(a), 0.0, a), mode="abs", abs=float(_t))),
                        lambda b, _s=arr.shape, _d=arr.dtype: imagecodecs.sz3_decode(b, shape=_s, dtype=_d),
                        tau,
                        nd_raw,
                        preserve_zero=False,
                    )
                    subsets_025["sg_sz3"].append(nm)
                    if not np.array_equal(s_sz[1], arr, equal_nan=True):
                        ext_err_stats["sg_sz3"].append(_err_corr_metrics(arr, s_sz[1], nd_raw))
                except Exception:
                    pass
                try:
                    s_zf = run_safeguarded(
                        arr,
                        lambda a, _t=tau: bytes(imagecodecs.zfp_encode(np.where(np.isnan(a), 0.0, a), mode=imagecodecs.ZFP.MODE.FIXED_ACCURACY, level=float(_t), numthreads=1)),
                        lambda b: imagecodecs.zfp_decode(b, numthreads=1),
                        tau,
                        nd_raw,
                        preserve_zero=False,
                    )
                    subsets_025["sg_zfp"].append(nm)
                    if not np.array_equal(s_zf[1], arr, equal_nan=True):
                        ext_err_stats["sg_zfp"].append(_err_corr_metrics(arr, s_zf[1], nd_raw))
                except Exception:
                    pass
            if arr.ndim in (2, 3) and min(arr.shape) >= 9:
                try:
                    s_sp = run_safeguarded(
                        arr,
                        lambda a, _t=tau: bytes(imagecodecs.sperr_encode(np.where(np.isnan(a), 0.0, a), mode="pwe", level=float(_t))),
                        lambda b, _s=arr.shape, _d=arr.dtype: imagecodecs.sperr_decode(b, shape=_s, dtype=_d),
                        tau,
                        nd_raw,
                        preserve_zero=False,
                    )
                    subsets_025["sg_sperr"].append(nm)
                    if not np.array_equal(s_sp[1], arr, equal_nan=True):
                        ext_err_stats["sg_sperr"].append(_err_corr_metrics(arr, s_sp[1], nd_raw))
                except Exception:
                    pass

    lossy_map = [
        ("quant_pco", "quant-pco-1t", None),
        ("geozl_linear", "geozl-med-linear-1t", None),
        ("sg_falcons", "sg-falcons-1t", "sg-falcons-mt"),
        ("falcons_abs", "falcons-abs-1t", "falcons-abs-mt"),
        ("lerc", "lerc-1t", None),
        ("sg_sz3", "sg-sz3-1t", "sg-sz3-mt"),
        ("sg_zfp", "sg-zfp-1t", "sg-zfp-mt"),
        ("sg_sperr", "sg-sperr-1t", "sg-sperr-mt"),
    ]
    lossy_out: dict[str, Any] = {}
    for ok_k, p1_k, pm_k in lossy_map:
        p1 = par_doc["lossy_025_sigma_external"][p1_k]
        pm = par_doc["lossy_025_sigma_external"].get(pm_k) if pm_k else None
        names = subsets_025[ok_k]
        assert len(names) == int(p1["n_datasets"]), (ok_k, len(names), p1["n_datasets"])
        raw_mb = sum(by_name[nm]["raw_bytes"] for nm in names) / 1e6
        e1_s = sum(lp2_025_timing[nm]["e1"] for nm in names)
        d1_s = sum(lp2_025_timing[nm]["d1"] for nm in names)
        em_s = sum(lp2_025_timing[nm]["em"] for nm in names)
        dm_s = sum(lp2_025_timing[nm]["dm"] for nm in names)

        ext_ac1s = [x[0] for x in ext_err_stats[ok_k]]
        ext_p16s = [x[1] for x in ext_err_stats[ok_k] if x[1] is not None]
        lp_pairs = [lp2_025_err[nm] for nm in names if nm in lp2_025_err]
        lp_ac1s = [x[0] for x in lp_pairs]
        lp_p16s = [x[1] for x in lp_pairs if x[1] is not None]

        lossy_out[ok_k] = {
            "n_datasets": len(names),
            "ext_1t_cr": round(float(p1["gvol_cr"]), 4),
            "ext_mt_cr": round(float(pm["gvol_cr"]), 4) if pm else None,
            "lp2_matched_cr": round(float(p1["lpcodec2_matched_gvol_cr"]), 4),
            "ext_1t_enc_mbs": round(float(p1["enc_mb_s"]), 2),
            "ext_1t_dec_mbs": round(float(p1["dec_mb_s"]), 2),
            "ext_mt_enc_mbs": round(float(pm["enc_mb_s"]), 2) if pm else None,
            "ext_mt_dec_mbs": round(float(pm["dec_mb_s"]), 2) if pm else None,
            "lp2_matched_1t_enc_mbs": round(raw_mb / max(e1_s, 1e-9), 2),
            "lp2_matched_1t_dec_mbs": round(raw_mb / max(d1_s, 1e-9), 2),
            "lp2_matched_mt_enc_mbs": round(raw_mb / max(em_s, 1e-9), 2),
            "lp2_matched_mt_dec_mbs": round(raw_mb / max(dm_s, 1e-9), 2),
            "ext_mean_abs_ac1": round(float(np.mean(ext_ac1s)), 4) if ext_ac1s else 0.0,
            "ext_mean_pool16_ratio": round(float(np.mean(ext_p16s)), 2) if ext_p16s else 1.0,
            "lp2_mean_abs_ac1": round(float(np.mean(lp_ac1s)), 4) if lp_ac1s else 0.0,
            "lp2_mean_pool16_ratio": round(float(np.mean(lp_p16s)), 2) if lp_p16s else 1.0,
        }

    return {"lossless_73": ll_out, "lossy_025_sigma_69": lossy_out}


def bench_ccsds123(loaded: list[dict[str, Any]]) -> dict[str, Any]:
    lib = ctypes.CDLL(str(CCSDS_SO))
    lib.ccsds123_bench_u16.argtypes = [
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.ccsds123_bench_u16.restype = ctypes.c_int

    by_name = {it["name"]: it for it in loaded}
    hsi_specs = [
        # (dataset_name, band_axis)
        ("aviris_cuprite_3d", 2),   # (128, 128, 224) -> transpose to BSQ (224, 128, 128)
        ("hsi_indian_pines_3d", 0), # (200, 145, 145) BSQ
        ("hsi_paviau_3d", 0),       # (103, 610, 340) BSQ
        ("hsi_salinas_3d", 0),      # (204, 512, 217) BSQ
    ]
    out: dict[str, Any] = {}
    for nm, b_ax in hsi_specs:
        it = by_name[nm]
        arr = it["arr"]
        bsq = np.moveaxis(arr, b_ax, 0) if b_ax != 0 else arr
        if bsq.dtype == np.int16:
            mn = int(bsq.min())
            bsq_u16 = np.ascontiguousarray((bsq.astype(np.int32) - mn).astype(np.uint16))
        else:
            bsq_u16 = np.ascontiguousarray(bsq.astype(np.uint16))
        bands, lines, samples = bsq_u16.shape
        out_b = ctypes.c_size_t(0)
        es = ctypes.c_double(0.0)
        ds = ctypes.c_double(0.0)
        rc = lib.ccsds123_bench_u16(
            bsq_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            bands,
            lines,
            samples,
            16,
            ctypes.byref(out_b),
            ctypes.byref(es),
            ctypes.byref(ds),
        )
        assert rc == 0, f"CCSDS 123.0-B-2 failed on {nm} (rc={rc})"

        # LPCodec2 1T Default
        nd = it["meta"].get("nodata")
        lp_enc_ts, lp_dec_ts = [], []
        lp_b = b""
        for _ in range(3):
            t0 = time.perf_counter()
            lp_b = lpcodec.encode(arr, nodata=nd, effort="default", num_threads=1)
            t1 = time.perf_counter()
            dec = lpcodec.decode(lp_b, num_threads=1)
            t2 = time.perf_counter()
            assert np.array_equal(dec, arr)
            lp_enc_ts.append(t1 - t0)
            lp_dec_ts.append(t2 - t1)

        raw_mb = arr.nbytes / 1e6
        out[nm] = {
            "shape_bsq": [int(bands), int(lines), int(samples)],
            "raw_bytes": int(arr.nbytes),
            "ccsds_bytes": int(out_b.value),
            "ccsds_cr": round(arr.nbytes / out_b.value, 4),
            "ccsds_enc_mbs": round(raw_mb / max(es.value, 1e-9), 2),
            "ccsds_dec_mbs": round(raw_mb / max(ds.value, 1e-9), 2),
            "lpcodec2_bytes": len(lp_b),
            "lpcodec2_cr": round(arr.nbytes / len(lp_b), 4),
            "lpcodec2_1t_enc_mbs": round(raw_mb / statistics.median(lp_enc_ts), 2),
            "lpcodec2_1t_dec_mbs": round(raw_mb / statistics.median(lp_dec_ts), 2),
        }
    return out


def _fpack_roundtrip(arr: np.ndarray, step_delta: float, seed: int = 1, tile_shape: tuple[int, ...] | None = None) -> tuple[int, np.ndarray]:
    work = np.ascontiguousarray(arr)
    # In FITS CompImageHDU with negative quantize_level, |quantize_level| sets exact step size Delta!
    hdu = fits.CompImageHDU(
        data=work,
        compression_type="RICE_1",
        quantize_method=1,  # SUBTRACTIVE_DITHER_1
        quantize_level=-float(step_delta),
        dither_seed=int(seed),
        tile_shape=tile_shape,
    )
    buf = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(buf)
    raw_fits = buf.getvalue()
    with fits.open(io.BytesIO(raw_fits), disable_image_compression=True) as raw_hdul:
        bhdr = raw_hdul[1].header
        payload_bytes = int(bhdr["PCOUNT"]) + int(bhdr["NAXIS1"]) * int(bhdr["NAXIS2"])
    with fits.open(io.BytesIO(raw_fits)) as hdul:
        rec = np.asarray(hdul[1].data, dtype=arr.dtype).reshape(arr.shape).copy()
    return payload_bytes, rec


def bench_fits_fpack(loaded: list[dict[str, Any]]) -> dict[str, Any]:
    by_name = {it["name"]: it for it in loaded}
    astro_names = [
        "jwst_smacs0723_nircam_3d",
        "jwst_stephans_quintet_ifu_3d",
        "sdo_hmi_bvec_4d",
        "wmap_cmb_healpix_1d",
        "chime_frb_waterfall_2d",
        "desi_galaxy_spectra_2d",
    ]
    astro_out: dict[str, Any] = {}
    for nm in astro_names:
        it = by_name[nm]
        arr = it["arr"]
        se = it["meta"]["standard_error"]
        sig_arr = it["sigma_arr"]
        if sig_arr is not None:
            pos = sig_arr[np.isfinite(sig_arr) & (sig_arr > 0)]
            sig_scalar = float(np.median(pos))
        else:
            sig_scalar = float(se["sigma_scalar"])
        tau = 0.25 * sig_scalar
        delta = 2.0 * tau
        raw_nd = it["meta"].get("nodata")
        nd = np.nan if (isinstance(raw_nd, str) and raw_nd.lower() == "nan") else raw_nd

        arr_fits = arr.reshape(-1, arr.shape[-2], arr.shape[-1]) if arr.ndim == 4 else arr
        fp_row_bytes, _ = _fpack_roundtrip(arr_fits, delta, seed=1, tile_shape=None)
        t2d = (
            (1, arr_fits.shape[1], arr_fits.shape[2])
            if arr_fits.ndim == 3
            else ((min(64, arr_fits.shape[0]), arr_fits.shape[1]) if arr_fits.ndim == 2 else None)
        )
        fp_2d_bytes, _ = _fpack_roundtrip(arr_fits, delta, seed=1, tile_shape=t2d)

        lp_b = lpcodec.encode(
            arr,
            nodata=nd,
            tolerance=Tolerance.from_noise_sigma(sig_scalar, step_over_sigma=0.5),
            dither=42,
            effort="default",
            num_threads=1,
        )
        astro_out[nm] = {
            "tau_scalar": tau,
            "raw_bytes": int(arr.nbytes),
            "fpack_row_bytes": int(fp_row_bytes),
            "fpack_row_cr": round(arr.nbytes / fp_row_bytes, 4),
            "fpack_2d_bytes": int(fp_2d_bytes),
            "fpack_2d_cr": round(arr.nbytes / fp_2d_bytes, 4),
            "lpcodec2_scalar_025_bytes": len(lp_b),
            "lpcodec2_scalar_025_cr": round(arr.nbytes / len(lp_b), 4),
        }

    # 10-generation re-encoding / re-tiling drift on era5_sst_3d (e_max = 0.01 K -> step Delta = 0.02 K)
    era = by_name["era5_sst_3d"]["arr"]
    valid = np.isfinite(era)
    e_max = 0.01
    delta_era = 2.0 * e_max
    tile_cycle_fpack = [
        (1, 1, era.shape[2]),
        (1, 16, 64),
        (1, 32, 32),
        (1, 64, 16),
    ]
    cur_fp = era.copy()
    for g in range(1, 11):
        tsh = tile_cycle_fpack[(g - 1) % len(tile_cycle_fpack)]
        # Distinct seed (1..10) + changing tile shape across 10 re-encoding generations
        _, cur_fp = _fpack_roundtrip(cur_fp, delta_era, seed=g, tile_shape=tsh)
    fp_err = np.abs(cur_fp[valid].astype(np.float64) - era[valid].astype(np.float64))
    fp_max_over_emax = float(fp_err.max() / e_max)
    fp_viol_pct = float((fp_err > e_max + 1e-6).mean() * 100.0)

    # Compare against LPCodec2 `reencode_preserving_dither` across 10 generations of changing subchunk_shape & dim_order
    sc_cycle = [
        ([4, 64, 64], [0, 1, 2]),
        ([8, 32, 64], [2, 1, 0]),
        ([2, 64, 128], [1, 2, 0]),
        ([16, 32, 32], [0, 2, 1]),
    ]
    b_gen1 = lpcodec.encode(era, nodata=np.nan, tolerance=Tolerance.absolute(e_max), dither=42, subchunk_shape=[4, 64, 64], num_threads=1)
    dec_gen1 = lpcodec.decode(b_gen1, num_threads=1)
    b_cur = b_gen1
    for g in range(2, 11):
        sc_s, d_ord = sc_cycle[(g - 2) % len(sc_cycle)]
        b_cur = reencode(b_cur, subchunk_shape=sc_s, dim_order=d_ord, num_threads=1)
    dec_gen10 = lpcodec.decode(b_cur, num_threads=1)
    lp_drift = float(np.max(np.abs(dec_gen10[valid].astype(np.float64) - dec_gen1[valid].astype(np.float64))))

    return {
        "astro_025_sigma_scalar": astro_out,
        "multigen_10_era5_sst_3d": {
            "e_max": e_max,
            "fpack_gen10_peak_over_emax": round(fp_max_over_emax, 2),
            "fpack_gen10_viol_pct": round(fp_viol_pct, 1),
            "lpcodec2_reencode_preserving_dither_drift_K": lp_drift,
        },
    }


def _coalesce_ranges(prefix_end: int, tile_ranges: list[tuple[int, int | None]], total_len: int) -> tuple[int, int]:
    """Return `(num_coalesced_requests, total_fetched_bytes)` including the initial directory prefix read."""
    intervals = [(0, min(prefix_end, total_len))]
    for off, length in tile_ranges:
        end = total_len if length is None else (off + length)
        intervals.append((int(off), int(end)))
    intervals.sort()
    merged: list[list[int]] = []
    for s, e in intervals:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    return len(merged), sum(e - s for s, e in merged)


def bench_partial_and_mux(loaded: list[dict[str, Any]]) -> dict[str, Any]:
    by_name = {it["name"]: it for it in loaded}
    prev_thr = numcodecs.blosc.use_threads
    numcodecs.blosc.use_threads = False
    try:
        blosc_byte = Blosc(cname="zstd", clevel=3, shuffle=Blosc.SHUFFLE, blocksize=256 * 1024)
        queries = [
            ("era5_1d_drill", "era5_sst_3d", [0, 100, 100], [32, 1, 1], True),
            ("era5_2d_crop", "era5_sst_3d", [0, 64, 64], [1, 64, 64], True),
            ("s2_band_slice", "sentinel2_l2a_4d", [0, 2, 0, 0], [1, 1, 128, 128], False),
        ]
        q_out: dict[str, Any] = {}
        encoded_cache: dict[str, tuple[bytes, bytes, bytes]] = {}
        for qid, ds_name, b_start, b_shape, test_f16 in queries:
            arr = np.ascontiguousarray(by_name[ds_name]["arr"])
            raw_nd = by_name[ds_name]["meta"].get("nodata")
            nd = np.nan if (isinstance(raw_nd, str) and raw_nd.lower() == "nan") else raw_nd
            if ds_name not in encoded_cache:
                lp_b = lpcodec.encode(arr, nodata=nd, effort="default", num_threads=1)
                bl_b = bytes(blosc_byte.encode(arr))
                pc_b = bytes(pcodec.standalone.simple_compress(arr.reshape(-1), pcodec.ChunkConfig(compression_level=8)))
                encoded_cache[ds_name] = (lp_b, bl_b, pc_b)
            lp_b, bl_b, pc_b = encoded_cache[ds_name]

            req_bytes = int(math.prod(b_shape)) * arr.dtype.itemsize
            mv = memoryview(lp_b)
            # Initial 4 KiB prefix window (expanded if directory exceeds 4 KiB)
            init_win = min(4096, len(lp_b))
            try:
                dir_obj = parse_chunk_directory_prefix(mv[:init_win])
            except Exception:
                init_win = min(32768, len(lp_b))
                dir_obj = parse_chunk_directory_prefix(mv[:init_win])
            dir_end = int(dir_obj.data_offset)
            plan = plan_box_partial_decode(dir_obj, b_start, b_shape)
            n_reqs, fetched_b = _coalesce_ranges(max(init_win, dir_end), list(plan.tile_byte_ranges), len(lp_b))

            def _run_lp(out_dt: str | None = None) -> np.ndarray:
                w0 = min(4096, len(lp_b))
                try:
                    d0 = parse_chunk_directory_prefix(mv[:w0])
                except Exception:
                    d0 = parse_chunk_directory_prefix(mv[: min(32768, len(lp_b))])
                pl = plan_box_partial_decode(d0, b_start, b_shape)
                slices = [mv[o:] if ln is None else mv[o : o + ln] for o, ln in pl.tile_byte_ranges]
                return gather_box_partial_decode(d0, pl, slices, out_dtype=out_dt, num_threads=1)

            # Verify exact slice equality
            sl_tuple = tuple(slice(s, s + n) for s, n in zip(b_start, b_shape))
            got = _run_lp(None)
            assert np.array_equal(got, arr[sl_tuple], equal_nan=True)

            lp_ts = []
            for _ in range(25):
                t0 = time.perf_counter()
                _ = _run_lp(None)
                lp_ts.append((time.perf_counter() - t0) * 1e3)

            lp_f16_ms = None
            if test_f16:
                f16_ts = []
                for _ in range(25):
                    t0 = time.perf_counter()
                    _ = _run_lp("float16")
                    f16_ts.append((time.perf_counter() - t0) * 1e3)
                lp_f16_ms = round(statistics.median(f16_ts), 2)

            bl_ts, pc_ts = [], []
            for _ in range(15):
                t0 = time.perf_counter()
                dec_bl = np.frombuffer(blosc_byte.decode(bl_b), dtype=arr.dtype).reshape(arr.shape)[sl_tuple].copy()
                bl_ts.append((time.perf_counter() - t0) * 1e3)
                assert dec_bl.shape == tuple(b_shape)

                t1 = time.perf_counter()
                dec_pc = pcodec.standalone.simple_decompress(pc_b).reshape(arr.shape)[sl_tuple].copy()
                pc_ts.append((time.perf_counter() - t1) * 1e3)
                assert dec_pc.shape == tuple(b_shape)

            q_out[qid] = {
                "dataset": ds_name,
                "raw_mb": round(arr.nbytes / 1e6, 2),
                "lpcodec2_chunk_kib": round(len(lp_b) / 1024.0, 1),
                "requested_kib": round(req_bytes / 1024.0, 2),
                "coalesced_requests": int(n_reqs),
                "lpcodec2_fetched_kib": round(fetched_b / 1024.0, 1),
                "lpcodec2_pct_of_chunk": round(fetched_b * 100.0 / len(lp_b), 1),
                "lpcodec2_byte_amp": round(fetched_b / req_bytes, 2),
                "lpcodec2_ms": round(statistics.median(lp_ts), 2),
                "lpcodec2_f16_ms": lp_f16_ms,
                "blosc2_fetched_kib": round(len(bl_b) / 1024.0, 1),
                "blosc2_byte_amp": round(len(bl_b) / req_bytes, 1),
                "blosc2_ms": round(statistics.median(bl_ts), 2),
                "pcodec_fetched_kib": round(len(pc_b) / 1024.0, 1),
                "pcodec_byte_amp": round(len(pc_b) / req_bytes, 1),
                "pcodec_ms": round(statistics.median(pc_ts), 2),
            }

        # Zero-transcode 32-frame sensor muxing on era5_sst_3d (e_max = 0.01 K)
        era = np.ascontiguousarray(by_name["era5_sst_3d"]["arr"])
        ck = derive_chunk_key(0x1234_5678, [0, 0, 0])
        frames = [
            encode_subchunk_frame_at_index(
                era[t : t + 1],
                t,
                nodata=np.nan,
                tolerance=Tolerance.absolute(0.01),
                dither=Dither.seeded(ck),
                effort="default",
            )
            for t in range(era.shape[0])
        ]
        sum_frame_bytes = sum(len(f) for f in frames)
        mux_ts = []
        muxed = b""
        for _ in range(35):
            t0 = time.perf_counter()
            muxed = mux_subchunk_frames(frames)
            mux_ts.append((time.perf_counter() - t0) * 1e3)
        mux_ms = statistics.median(mux_ts)
        dec_mux = lpcodec.decode(muxed, num_threads=1)
        direct_chunk = lpcodec.encode(
            era,
            nodata=np.nan,
            tolerance=Tolerance.absolute(0.01),
            dither=Dither.seeded(ck),
            subchunk_shape=[1, era.shape[1], era.shape[2]],
            effort="default",
            num_threads=1,
        )
        dec_direct = lpcodec.decode(direct_chunk, num_threads=1)
        valid = np.isfinite(era)
        drift_k = float(np.max(np.abs(dec_mux[valid].astype(np.float64) - dec_direct[valid].astype(np.float64))))
        assert drift_k == 0.0
        assert float(np.max(np.abs(dec_mux[valid].astype(np.float64) - era[valid].astype(np.float64)))) <= 0.01 + 1e-6

        # Compare against 1-thread decode of 32 standalone [1, H, W] chunks + monolithic [32, H, W] re-encode
        standalone_frames = [
            lpcodec.encode(
                era[t : t + 1],
                nodata=np.nan,
                tolerance=Tolerance.absolute(0.01),
                dither=Dither.seeded(derive_chunk_key(0x1234_5678, [t, 0, 0])),
                effort="default",
                num_threads=1,
            )
            for t in range(era.shape[0])
        ]
        trans_ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            cat = np.concatenate([lpcodec.decode(f, num_threads=1) for f in standalone_frames], axis=0)
            _ = lpcodec.encode(cat, nodata=np.nan, tolerance=Tolerance.absolute(0.01), dither=Dither.seeded(ck), effort="default", num_threads=1)
            trans_ts.append((time.perf_counter() - t0) * 1e3)
        trans_ms = statistics.median(trans_ts)

        return {
            "queries": q_out,
            "mux_era5_sst_32_frames": {
                "raw_mb": round(era.nbytes / 1e6, 2),
                "sum_frame_bytes": int(sum_frame_bytes),
                "muxed_bytes": len(muxed),
                "header_bytes_saved": int(sum_frame_bytes - len(muxed)),
                "mux_ms": round(mux_ms, 2),
                "mux_mbs": round((era.nbytes / 1e6) / (mux_ms * 1e-3), 1),
                "transcode_1t_ms": round(trans_ms, 1),
                "transcode_1t_mbs": round((era.nbytes / 1e6) / (trans_ms * 1e-3), 1),
                "speedup_over_transcode": round(trans_ms / mux_ms, 0),
                "drift_K": drift_k,
            },
        }
    finally:
        numcodecs.blosc.use_threads = prev_thr


def compute_weight_sensitivity() -> dict[str, Any]:
    tol = json.loads((ROOT / "docs/experiments/corpus_tolerance_results.json").read_text(encoding="utf-8"))
    tol_by = {d["name"]: d for d in tol["datasets"]}
    manifest = {d["name"]: d["global_volume"]["stratum_id"] for d in json.loads((DEV_DIR / "manifest.json").read_text(encoding="utf-8"))["datasets"]}
    strata = vw.VOLUME_STRATA
    n_all = len(tol["datasets"])

    out: dict[str, Any] = {}
    for label, key in [("lpcodec2", "lpcodecd_ratios"), ("lpcodec1", "lpcodec1_ratios")]:
        eq_arr = [round(n_all / sum(1.0 / float(d[key][ti]) for d in tol["datasets"]), 2) for ti in [0, 1, 4]]
        eq_str = []
        for ti in [0, 1, 4]:
            s_fracs = [
                sum(1.0 / float(tol_by[nm][key][ti]) for nm, s in manifest.items() if s == st["id"])
                / sum(1 for nm, s in manifest.items() if s == st["id"])
                for st in strata
            ]
            eq_str.append(round(len(strata) / sum(s_fracs), 2))
        out[label] = {"equal_stratum_ll_025_vq": eq_str, "equal_array_ll_025_vq": eq_arr}

    for ti, tname in [(0, "ll"), (1, "025s")]:
        loo, dbl = [], []
        for drop_st in strata:
            w_tot = sum(st["global_share"] for st in strata if st["id"] != drop_st["id"])
            c_sum = sum(
                (st["global_share"] / w_tot)
                * (sum(1.0 / float(tol_by[nm]["lpcodecd_ratios"][ti]) for nm, s in manifest.items() if s == st["id"]) / sum(1 for nm, s in manifest.items() if s == st["id"]))
                for st in strata
                if st["id"] != drop_st["id"]
            )
            loo.append(1.0 / c_sum)
            w_tot2 = sum((2.0 if st["id"] == drop_st["id"] else 1.0) * st["global_share"] for st in strata)
            c_sum2 = sum(
                ((2.0 if st["id"] == drop_st["id"] else 1.0) * st["global_share"] / w_tot2)
                * (sum(1.0 / float(tol_by[nm]["lpcodecd_ratios"][ti]) for nm, s in manifest.items() if s == st["id"]) / sum(1 for nm, s in manifest.items() if s == st["id"]))
                for st in strata
            )
            dbl.append(1.0 / c_sum2)
        out[f"lpcodec2_{tname}_leave_one_stratum_out"] = [round(min(loo), 2), round(max(loo), 2)]
        out[f"lpcodec2_{tname}_double_one_stratum"] = [round(min(dbl), 2), round(max(dbl), 2)]
    return out


def compute_chunk_pca_orthogonality(loaded: list[dict[str, Any]]) -> dict[str, Any]:
    by_name = {it["name"]: it for it in loaded}
    arr = by_name["tessera_v2_matryoshka_4d"]["arr"]  # e.g. [T, C=128, H, W] or [H, W, 128]
    # Locate 128-channel axis
    ch_ax = [i for i, s in enumerate(arr.shape) if s == 128][0]
    mat = np.moveaxis(arr, ch_ax, -1).reshape(-1, 128).astype(np.float64)
    mat = mat[np.all(np.isfinite(mat), axis=1)]
    # Use a 128x128 = 16,384-pixel chunk
    fv = mat[:16384]
    mu = fv.mean(axis=0).astype(np.float32)
    mu_d = mu.astype(np.float64)
    _, _, vt = np.linalg.svd(fv - mu_d, full_matrices=False)
    q_basis = vt.astype(np.float32)

    res: dict[str, Any] = {}
    for lbl, btau in [("btau_1e3", 1e-3), ("btau_2e4", 2e-4)]:
        bb = lpcodec.encode(q_basis, tolerance=Tolerance.absolute(btau), dither=Dither.none(), preserve_zero_in_lossy=True, num_threads=1)
        bd = lpcodec.decode(bb, num_threads=1).astype(np.float64)
        gram_err = bd.T @ bd - np.eye(128)
        off_mask = ~np.eye(128, dtype=bool)
        max_off = float(np.max(np.abs(gram_err[off_mask])))
        # Empirical off-diagonal cross-channel correlation under isotropic dithered score quantization (tau = 0.048)
        binv = np.linalg.pinv(bd, rcond=1e-4)
        scores = ((fv - mu_d) @ binv).T.astype(np.float32).reshape(128, 128, 128)
        sb = lpcodec.encode(scores, tolerance=Tolerance.absolute(0.048), dither=42, num_threads=1)
        s_dec = lpcodec.decode(sb, num_threads=1).astype(np.float64).reshape(128, -1).T
        recon = s_dec @ bd + mu_d
        err = recon - fv
        corr = np.corrcoef(err, rowvar=False)
        mean_abs_r = float(np.mean(np.abs(corr[off_mask])))
        res[lbl] = {
            "btau": btau,
            "max_off_diag_gram": round(max_off, 5),
            "empirical_mean_off_diag_abs_corr": round(mean_abs_r, 4),
            "finite_sample_inv_sqrt_n": round(1.0 / math.sqrt(fv.shape[0]), 4),
        }
    return res


def main() -> None:
    t_start = time.perf_counter()
    host = host_summary()
    print(f"Running supplementary paper benchmarks on: {host}")
    loaded = load_dev_corpus()
    if "--only-matched-ll" in sys.argv[1:] and OUT_JSON.exists():
        doc = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        ec_doc = json.loads((ROOT / "docs/experiments/earthcompress_and_hpc_codecs.json").read_text(encoding="utf-8"))
        par_doc = json.loads((ROOT / "docs/experiments/dev_speed_pareto.json").read_text(encoding="utf-8"))
        scalar_items = [it for it in loaded if not it["is_complex"]]
        by_name = {it["name"]: it for it in scalar_items}
        lp2_ll_timing: dict[str, dict[str, float]] = {}
        _ = lpcodec2_encode_decode_tier(scalar_items[0]["arr"], scalar_items[0]["meta"], None, "lossless", effort="default", num_threads=0)
        for it in scalar_items:
            _, e1, d1 = lpcodec2_encode_decode_tier(it["arr"], it["meta"], None, "lossless", effort="default", num_threads=1)
            _, em, dm = lpcodec2_encode_decode_tier(it["arr"], it["meta"], None, "lossless", effort="default", num_threads=0)
            lp2_ll_timing[it["name"]] = {"e1": e1, "d1": d1, "em": em, "dm": dm}
        ll_specs = [
            ("openzl_generic", "openzl-generic", "openzl-generic-1t", None),
            ("blosc_byteshuf", "byteshuf-zstd3", "blosc-byteshf-1t", "blosc-byteshf-mt"),
            ("blosc_bitshf", "blosc-zstd3-bitshuffle", "blosc-bitshf-1t", "blosc-bitshf-mt"),
            ("falcons", None, "falcons-1t", "falcons-mt"),
            ("pcodec_8", "pco-8", "pcodec-8-1t", None),
            ("geozl_med", "geozl-med-entropy", "geozl-med-entropy-1t", None),
            ("lerc", "lerc-lossless", "lerc-1t", None),
            ("zfp_rev", "zfp-reversible", "zfp-rev-1t", "zfp-rev-mt"),
            ("jpegls", "jpegls-lossless", "jpegls-1t", None),
        ]
        for out_k, ec_k, p1_k, _pm_k in ll_specs:
            names = (
                [r["name"] for r in ec_doc["lossless_per_dataset"] if ec_k in r["results"]]
                if ec_k is not None
                else [it["name"] for it in scalar_items if falcons_lossless_timed(it["arr"], openmp=False) is not None]
            )
            raw_mb = sum(by_name[nm]["raw_bytes"] for nm in names) / 1e6
            doc["matched_subsets"]["lossless_73"][out_k]["lp2_matched_1t_enc_mbs"] = round(raw_mb / sum(lp2_ll_timing[nm]["e1"] for nm in names), 2)
            doc["matched_subsets"]["lossless_73"][out_k]["lp2_matched_1t_dec_mbs"] = round(raw_mb / sum(lp2_ll_timing[nm]["d1"] for nm in names), 2)
            doc["matched_subsets"]["lossless_73"][out_k]["lp2_matched_mt_enc_mbs"] = round(raw_mb / sum(lp2_ll_timing[nm]["em"] for nm in names), 2)
            doc["matched_subsets"]["lossless_73"][out_k]["lp2_matched_mt_dec_mbs"] = round(raw_mb / sum(lp2_ll_timing[nm]["dm"] for nm in names), 2)
        OUT_JSON.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print("Updated lossless_73 matched LPCodec2 speeds:", json.dumps(doc["matched_subsets"]["lossless_73"], indent=2))
        return
        doc = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        doc["fits_fpack"] = bench_fits_fpack(loaded)
        OUT_JSON.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print("Updated fits_fpack:", json.dumps(doc["fits_fpack"], indent=2))
        return
    tol = json.loads((ROOT / "docs/experiments/corpus_tolerance_results.json").read_text(encoding="utf-8"))
    lp2_ll_cr = float(tol["global_vol_storage_lpcodecd_ratios"][0])

    print("1/6 Benchmarking 77-array Blosc2 lossless baselines...")
    blosc77 = bench_blosc77(loaded, lp2_ll_cr)

    print("2/6 Benchmarking matched-subset LPCodec2 speeds & error-integrity metrics (Table 5)...")
    matched = bench_matched_subsets(loaded)

    print("3/6 Benchmarking CCSDS 123.0-B-2 on 4x 3D hyperspectral cubes...")
    ccsds = bench_ccsds123(loaded)

    print("4/6 Benchmarking FITS fpack on astronomical cubes & 10-gen re-tiling...")
    fpack = bench_fits_fpack(loaded)

    print("5/6 Benchmarking byte-range partial-box reads & zero-transcode sensor muxing...")
    partial_mux = bench_partial_and_mux(loaded)

    print("6/6 Computing 13-stratum weight sensitivity & Chunk-PCA basis orthogonality...")
    wsens = compute_weight_sensitivity()
    pca_orth = compute_chunk_pca_orthogonality(loaded)

    doc = {
        "host": host,
        "lpcodec_version": lpcodec.__version__,
        "blosc77_lossless": blosc77,
        "matched_subsets": matched,
        "ccsds123_hsi_3d": ccsds,
        "fits_fpack": fpack,
        "partial_reads_and_mux": partial_mux,
        "weight_sensitivity": wsens,
        "chunk_pca_orthogonality": pca_orth,
    }
    OUT_JSON.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
