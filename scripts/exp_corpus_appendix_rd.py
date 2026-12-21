#!/usr/bin/env python3
"""Augment `tmp/lpcodec_appendix_rd_rust.json` (77-array LPCodecD + LPCodec1 v0.5.0 Rate-RMSE)
with external lossless & lossy codecs on the exact same 77 arrays and `taus` budgets:
  - `openzl` (`openzl-generic`, level 7)
  - `geozl` (`geozl-med-entropy` lossless & `geozl-med-entropy-linear` lossy)
  - `pco` (`Pcodec-8` lossless & `quant-pco` lossy)
  - `bshuf_zstd3` (`Blosc-BitShuffle-Zstd3` lossless)
  - `lerc` (`imagecodecs` lossless & bounded-error)
  - `sperr` (`imagecodecs` `mode='pwe'` on 2D/3D finite float arrays)
  - `zfp` (`imagecodecs` `REVERSIBLE` & `FIXED_ACCURACY`)
  - `jpegls` (`CharLS` lossless & `NEAR` on 2D/3D uint8/uint16)

Writes complete unified archive to `docs/experiments/corpus_appendix_rd.json`.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import imagecodecs
import numcodecs
from numcodecs import Blosc
import numpy as np
import pcodec

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from exp_earthcompress_and_hpc_codecs import (  # noqa: E402
    run_geozl_linear,
    run_geozl_lossless,
    run_jpegls,
    run_lerc,
    run_openzl,
    run_quant_pco,
)

FLAC_SO = Path("/usr/lib/x86_64-linux-gnu/libFLAC.so.14")
_FLAC_LIB = None
_FLAC_WRITE_CB = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_void_p,
)
if FLAC_SO.exists():
    _FLAC_LIB = ctypes.CDLL(str(FLAC_SO))
    _FLAC_LIB.FLAC__stream_encoder_new.restype = ctypes.c_void_p
    _FLAC_LIB.FLAC__stream_encoder_delete.argtypes = [ctypes.c_void_p]
    _FLAC_LIB.FLAC__stream_encoder_set_channels.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _FLAC_LIB.FLAC__stream_encoder_set_bits_per_sample.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _FLAC_LIB.FLAC__stream_encoder_set_sample_rate.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _FLAC_LIB.FLAC__stream_encoder_set_compression_level.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _FLAC_LIB.FLAC__stream_encoder_set_streamable_subset.argtypes = [ctypes.c_void_p, ctypes.c_int]
    _FLAC_LIB.FLAC__stream_encoder_init_stream.argtypes = [
        ctypes.c_void_p, _FLAC_WRITE_CB, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    _FLAC_LIB.FLAC__stream_encoder_process_interleaved.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
    ]
    _FLAC_LIB.FLAC__stream_encoder_finish.argtypes = [ctypes.c_void_p]

AUDIO_DATASETS_SR: dict[str, int] = {
    "pam_audiomoth_bird_1d": 48000,
    "pam_bat_ultrasound_1d": 375000,
    "xiph_ed_audio_mono_1d": 48000,
    "xiph_ed_audio_stereo_2d": 48000,
    "mbari_hydrophone_1d": 256000,
}


def run_flac8(arr: np.ndarray, sample_rate: int) -> int | None:
    if _FLAC_LIB is None or arr.dtype not in (np.int16, np.int32):
        return None
    if arr.ndim == 1:
        channels, frames = 1, arr.shape[0]
    elif arr.ndim == 2 and arr.shape[1] <= 8:
        frames, channels = arr.shape
    else:
        return None
    if arr.dtype == np.int16:
        bps = 16
    else:
        mx = int(max(abs(int(arr.min())), abs(int(arr.max()))))
        bps = 24 if mx < (1 << 23) else 32
    pcm32 = np.ascontiguousarray(arr, dtype=np.int32)
    chunks: list[bytes] = []

    @_FLAC_WRITE_CB
    def _write(_enc, buf, nbytes, _samples, _frame, _client):
        chunks.append(ctypes.string_at(buf, nbytes))
        return 0

    enc = _FLAC_LIB.FLAC__stream_encoder_new()
    try:
        _FLAC_LIB.FLAC__stream_encoder_set_streamable_subset(enc, 0)
        _FLAC_LIB.FLAC__stream_encoder_set_channels(enc, channels)
        _FLAC_LIB.FLAC__stream_encoder_set_bits_per_sample(enc, bps)
        _FLAC_LIB.FLAC__stream_encoder_set_sample_rate(enc, sample_rate)
        _FLAC_LIB.FLAC__stream_encoder_set_compression_level(enc, 8)
        if _FLAC_LIB.FLAC__stream_encoder_init_stream(enc, _write, None, None, None, None) != 0:
            return None
        if _FLAC_LIB.FLAC__stream_encoder_process_interleaved(
            enc, pcm32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), frames
        ) != 1:
            return None
        if _FLAC_LIB.FLAC__stream_encoder_finish(enc) != 1:
            return None
    finally:
        _FLAC_LIB.FLAC__stream_encoder_delete(enc)
    return sum(len(c) for c in chunks)


def run_jpeg2k(arr: np.ndarray, tau: float) -> tuple[int, np.ndarray] | None:
    if arr.dtype not in (np.uint8, np.uint16, np.int16) or arr.ndim not in (2, 3, 4):
        return None
    h, w = arr.shape[-2], arr.shape[-1]
    if h < 32 or w < 32:
        return None
    planes = arr.reshape(-1, h, w) if arr.ndim >= 3 else arr[np.newaxis]
    if planes.shape[0] > 256:
        return None
    if tau <= 0.0:
        lvl = 0
    else:
        peak = 65535.0 if arr.dtype.itemsize == 2 else 255.0
        lvl = max(1, min(999, int(round(20.0 * math.log10(peak / max(tau / math.sqrt(3.0), 1e-6))))))
    try:
        enc_frames = [
            bytes(imagecodecs.jpeg2k_encode(np.ascontiguousarray(p), level=lvl, codecformat="J2K", numthreads=4))
            for p in planes
        ]
        nb = sum(len(f) for f in enc_frames) + 4 + 4 * len(enc_frames)
        if tau <= 0.0:
            return nb, arr
        dec = np.stack([imagecodecs.jpeg2k_decode(f, numthreads=4) for f in enc_frames]).reshape(arr.shape)
        return nb, dec
    except Exception:
        return None


def run_png_lossless(arr: np.ndarray) -> int | None:
    if arr.dtype not in (np.uint8, np.uint16) or arr.ndim not in (2, 3):
        return None
    planes = arr if arr.ndim == 3 else arr[np.newaxis]
    if planes.shape[0] > 256:
        return None
    try:
        return sum(len(imagecodecs.png_encode(np.ascontiguousarray(p), level=9)) for p in planes) + 4 * len(planes)
    except Exception:
        return None

DEV_DIR = ROOT / "tmp" / "sample_data"
RUST_RD_JSON = ROOT / "tmp" / "lpcodec_appendix_rd_rust.json"
TOL_JSON = ROOT / "docs" / "experiments" / "corpus_tolerance_results.json"
OUT_JSON = ROOT / "docs" / "experiments" / "corpus_appendix_rd.json"


def compute_empirical_rmse(orig: np.ndarray, rec: np.ndarray, nodata, is_mult: bool) -> float:
    if orig.dtype.kind == "c":
        orig_r = orig.view(np.float32 if orig.dtype == np.complex64 else np.float64)
        rec_r = rec.view(np.float32 if rec.dtype == np.complex64 else np.float64)
        return compute_empirical_rmse(orig_r, rec_r, nodata, is_mult)

    if nodata == "nan":
        valid = (~np.isnan(orig)) & (~np.isnan(rec)) & np.isfinite(orig) & np.isfinite(rec)
    elif nodata is not None:
        if orig.dtype.kind == "f":
            valid = (orig != nodata) & (rec != nodata) & np.isfinite(orig) & np.isfinite(rec)
        else:
            valid = (orig != nodata) & (rec != nodata)
    else:
        valid = np.isfinite(orig) & np.isfinite(rec) if orig.dtype.kind == "f" else np.ones(orig.shape, dtype=bool)

    if not np.any(valid):
        return 0.0
    v0 = orig[valid].astype(np.float64)
    v1 = rec[valid].astype(np.float64)
    if is_mult:
        nz = np.abs(v0) > 1e-30
        if not np.any(nz):
            return 0.0
        diff = (v1[nz] - v0[nz]) / np.abs(v0[nz])
    else:
        diff = v1 - v0
    return float(np.sqrt(np.mean(diff * diff)))


def main() -> None:
    numcodecs.blosc.set_nthreads(1)
    blosc_bit = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)

    manifest = {d["name"]: d for d in json.loads((DEV_DIR / "manifest.json").read_text(encoding="utf-8"))["datasets"]}
    rust_rd = json.loads(RUST_RD_JSON.read_text(encoding="utf-8"))
    tol_by_name = {
        d["name"]: d
        for d in json.loads(TOL_JSON.read_text(encoding="utf-8"))["datasets"]
    }

    out_datasets: list[dict[str, Any]] = []
    for rds in rust_rd["datasets"]:
        name = rds["name"]
        meta = manifest[name]
        arr = np.load(DEV_DIR / meta["file"])
        is_complex = bool(rds["is_complex"])
        # For external codecs, represent complex `[..., 2]` as real-component trailing axis of float32/float64
        work_arr = (
            arr.view(np.float32 if arr.dtype == np.complex64 else np.float64).reshape((*arr.shape, 2))
            if is_complex
            else arr
        )
        nd = meta.get("nodata")
        if is_complex and nd == "nan":
            nd_work: Any = "nan"
        else:
            nd_work = nd
        logical_el = int(rds["logical_elements"])
        bpe_denom = max(logical_el, 1)
        is_mult = bool(rds["is_multiplicative"])
        taus: list[float] = list(rds["taus"])

        ll_map: dict[str, Any] = dict(rds["lossless"])

        # Blosc-BitShuffle-Zstd3
        bb = bytes(blosc_bit.encode(np.ascontiguousarray(work_arr)))
        ll_map["bshuf_zstd3"] = {"bytes": len(bb), "bpe": (len(bb) * 8.0) / bpe_denom}

        # OpenZL-Generic
        oz = run_openzl(work_arr, "generic")
        if oz is not None:
            ll_map["openzl"] = {"bytes": oz[0], "bpe": (oz[0] * 8.0) / bpe_denom}

        # GeoZL lossless
        gz = run_geozl_lossless(work_arr, "med>zigzag>transpose>entropy")
        if gz is not None:
            ll_map["geozl"] = {"bytes": gz[0], "bpe": (gz[0] * 8.0) / bpe_denom}

        # Pcodec-8 lossless
        if work_arr.dtype.itemsize in (2, 4, 8) and work_arr.dtype.kind in ("i", "u", "f"):
            try:
                pb = bytes(
                    pcodec.standalone.simple_compress(
                        np.ascontiguousarray(work_arr).reshape(-1),
                        pcodec.ChunkConfig(compression_level=8),
                    )
                )
                ll_map["pco8"] = {"bytes": len(pb), "bpe": (len(pb) * 8.0) / bpe_denom}
            except Exception:
                pass

        # LERC lossless (2D/3D)
        lr0 = run_lerc(work_arr, 0.0, nd_work)
        if lr0 is not None:
            ll_map["lerc"] = {"bytes": lr0[0], "bpe": (lr0[0] * 8.0) / bpe_denom}

        # JPEG-LS lossless (2D/3D u8/u16)
        wj0 = work_arr.reshape(-1, work_arr.shape[-2], work_arr.shape[-1]) if work_arr.ndim == 4 else work_arr
        if wj0.ndim in (2, 3) and wj0.shape[0] <= 256:
            jr0 = run_jpegls(wj0, 0)
            if jr0 is not None:
                ll_map["jpegls"] = {"bytes": jr0[0], "bpe": (jr0[0] * 8.0) / bpe_denom}

        # JPEG 2000 lossless (OpenJPEG 5/3 reversible on 2D-4D u8/u16/i16)
        j2k0 = run_jpeg2k(work_arr, 0.0)
        if j2k0 is not None:
            ll_map["jpeg2k"] = {"bytes": j2k0[0], "bpe": (j2k0[0] * 8.0) / bpe_denom}

        # PNG lossless (2D/3D u8/u16 classification/segmentation & radiographs)
        png0 = run_png_lossless(work_arr)
        if png0 is not None:
            ll_map["png"] = {"bytes": png0, "bpe": (png0 * 8.0) / bpe_denom}

        # FLAC-8 lossless (domain-specific audio / bioacoustics / ocean hydrophone codec)
        if name in AUDIO_DATASETS_SR:
            fl_b = run_flac8(work_arr, AUDIO_DATASETS_SR[name])
            if fl_b is not None:
                ll_map["flac"] = {"bytes": fl_b, "bpe": (fl_b * 8.0) / bpe_denom}

        # ZFP reversible (1D-4D i32/i64/f32/f64)
        if work_arr.dtype in (np.int32, np.int64, np.float32, np.float64) and 1 <= work_arr.ndim <= 4:
            try:
                zfb = bytes(
                    imagecodecs.zfp_encode(
                        np.ascontiguousarray(work_arr),
                        mode=imagecodecs.ZFP.MODE.REVERSIBLE,
                        numthreads=1,
                    )
                )
                ll_map["zfp"] = {"bytes": len(zfb), "bpe": (len(zfb) * 8.0) / bpe_denom}
            except Exception:
                pass

        # Lossy Rate-RMSE curves across external codecs (additive RMSE, or relative RMSE on log-scale fields)
        ext_rd: dict[str, list[dict[str, Any]]] = {}
        ext_taus = taus
        if is_mult and taus:
            finite_pos = np.abs(work_arr[np.isfinite(work_arr) & (work_arr != 0)])
            ref_scale = float(np.percentile(finite_pos, 25)) if finite_pos.size > 0 else 1.0
            ext_taus = [ref_scale * rt for rt in taus]
        if ext_taus:
            for cid in ("geozl_linear", "quant_pco", "lerc", "sperr", "zfp", "jpegls", "jpeg2k"):
                pts: list[dict[str, Any]] = []
                for tau in ext_taus:
                    res = None
                    if cid == "geozl_linear":
                        r = run_geozl_linear(work_arr, "med>zigzag>transpose>entropy", tau, nd_work)
                        if r is not None:
                            res = (r[0], r[1])
                    elif cid == "quant_pco":
                        r = run_quant_pco(work_arr, tau, nd_work)
                        if r is not None:
                            res = (r[0], r[1])
                    elif cid == "lerc":
                        if work_arr.ndim in (2, 3):
                            r = run_lerc(work_arr, tau, nd_work)
                            if r is not None:
                                res = (r[0], r[1])
                        elif work_arr.ndim == 4:
                            w3 = work_arr.reshape(-1, work_arr.shape[-2], work_arr.shape[-1])
                            r = run_lerc(w3, tau, nd_work)
                            if r is not None:
                                res = (r[0], r[1].reshape(work_arr.shape))
                    elif cid == "sperr":
                        if (
                            work_arr.dtype in (np.float32, np.float64)
                            and work_arr.ndim in (2, 3)
                            and not np.isnan(work_arr).any()
                        ):
                            try:
                                sb = bytes(imagecodecs.sperr_encode(work_arr, level=tau, mode="pwe", numthreads=1))
                                sd = imagecodecs.sperr_decode(sb)
                                res = (len(sb), sd)
                            except Exception:
                                pass
                    elif cid == "zfp":
                        if (
                            work_arr.dtype in (np.float32, np.float64)
                            and 1 <= work_arr.ndim <= 4
                            and not np.isnan(work_arr).any()
                        ):
                            try:
                                zb = bytes(
                                    imagecodecs.zfp_encode(
                                        work_arr,
                                        mode=imagecodecs.ZFP.MODE.FIXED_ACCURACY,
                                        level=tau,
                                        numthreads=1,
                                    )
                                )
                                zd = imagecodecs.zfp_decode(zb, numthreads=1)
                                res = (len(zb), zd)
                            except Exception:
                                pass
                    elif cid == "jpegls":
                        wj = work_arr.reshape(-1, work_arr.shape[-2], work_arr.shape[-1]) if work_arr.ndim == 4 else work_arr
                        if (
                            wj.dtype in (np.uint8, np.uint16)
                            and wj.ndim in (2, 3)
                            and wj.shape[0] <= 256
                            and nd_work is None
                            and int(math.floor(tau)) >= 1
                        ):
                            r = run_jpegls(wj, int(math.floor(tau)))
                            if r is not None:
                                res = (r[0], r[1].reshape(work_arr.shape))
                    elif cid == "jpeg2k":
                        if nd_work != "nan" and tau >= 1.0:
                            r = run_jpeg2k(work_arr, tau)
                            if r is not None:
                                res = r

                    if res is not None:
                        nb, rec_a = res
                        rmse_val = compute_empirical_rmse(work_arr, rec_a, nd_work, is_mult)
                        if rmse_val > 0.0:
                            pts.append({
                                "tau": tau,
                                "bytes": int(nb),
                                "bpe": (nb * 8.0) / bpe_denom,
                                "rmse": rmse_val,
                            })
                if pts:
                    ext_rd[cid] = pts

        # Prepend exact lossless (tau=0, rmse=0) point onto every applicable dual lossy+lossless RD curve!
        raw_rd: dict[str, list[dict[str, Any]]] = {
            "lpcodecd": list(rds["lpcodecd_rd"]),
            "lpcodec1": list(rds["lpcodec1_rd"]),
            "lpcodecd_sigmap": list(rds["lpcodecd_sigmap_rd"]),
            **ext_rd,
        }
        ll_pairing = {
            "lpcodecd": "lpcodecd",
            "lpcodecd_sigmap": "lpcodecd",
            "lpcodec1": "lpcodec1",
            "geozl_linear": "geozl",
            "quant_pco": "pco8",
            "lerc": "lerc",
            "zfp": "zfp",
            "jpegls": "jpegls",
            "jpeg2k": "jpeg2k",
        }
        rd_with_ll: dict[str, list[dict[str, Any]]] = {}
        for rkey, pts in raw_rd.items():
            if not pts:
                rd_with_ll[rkey] = []
                continue
            ll_key = ll_pairing.get(rkey)
            if ll_key and ll_key in ll_map:
                ll_entry = ll_map[ll_key]
                rd_with_ll[rkey] = [
                    {"tau": 0.0, "bytes": int(ll_entry["bytes"]), "bpe": float(ll_entry["bpe"]), "rmse": 0.0},
                    *pts,
                ]
            else:
                rd_with_ll[rkey] = pts

        tol_entry = tol_by_name.get(name, {})
        out_datasets.append({
            "name": name,
            "domain": meta["domain"],
            "group": meta.get("group", name),
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "axes": meta.get("axes", []),
            "nodata": nd,
            "is_complex": is_complex,
            "logical_elements": logical_el,
            "raw_bytes": int(rds["raw_bytes"]),
            "raw_bpe": float(rds["raw_bpe"]),
            "is_multiplicative": is_mult,
            "has_lossy": bool(rds["has_lossy"]),
            "sigma_scalar": float(rds["sigma_scalar"]),
            "vq_crossover_max_error": float(rds["vq_crossover_max_error"]),
            "standard_error": meta.get("standard_error"),
            "source_name": meta.get("source", ""),
            "license": meta.get("license", ""),
            "tolerance_tiers": {
                "lpcodecd_ratios": tol_entry.get("lpcodecd_ratios", []),
                "lpcodec1_ratios": tol_entry.get("lpcodec1_ratios", []),
                "vq_xovr_bits_per_el": tol_entry.get("vq_xovr_bits_per_el", 0.0),
            },
            "lossless": ll_map,
            "rd_curves": rd_with_ll,
        })
        print(f"  merged {name:32s} | LL codecs={len(ll_map)} | RD families={1 + len(ext_rd) if rds['lpcodecd_rd'] else 0}")

    tol_full = json.loads(TOL_JSON.read_text(encoding="utf-8"))
    out = {
        "host": rust_rd["host"],
        "num_datasets": len(out_datasets),
        "global_vol_lpcodecd_ratios": tol_full.get("global_vol_storage_lpcodecd_ratios", []),
        "global_vol_lpcodec1_ratios": tol_full.get("global_vol_storage_lpcodec1_ratios", []),
        "datasets": out_datasets,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote complete 77-dataset multi-codec Rate-RMSE archive to {OUT_JSON}")


if __name__ == "__main__":
    main()
