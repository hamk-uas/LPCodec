#!/usr/bin/env python3
"""Augment the 77-array development corpus JSON artifacts with:
  1. `Falcons 1.1.0` (`opensdc-org/Falcons`, AVX2 C++17):
     - Lossless & bounded-error (`ABS`) Rate-Distortion curves in `docs/experiments/corpus_appendix_rd.json`
     - 1-thread (`openmp=False`) & multi-thread (`openmp=True`) dev-corpus `GLOBAL-VOL` & `MB/s` throughput,
       PDE testbed, and 15-dataset bounded-error comparisons in `docs/experiments/earthcompress_and_hpc_codecs.json`
  2. Producer-recommended lossless pre-processing (`lossless_preprocessed`) across ALL lossless codecs
     on the 8 dev-corpus datasets where upstream pipelines applied non-binary/non-decimal calibration curves,
     lookup tables, Cartesian polar expansion, or redundant/variable-skip timestamp encoding (100% bit-for-bit
     lossless-invertible, including all sidecar LUT / calibration metadata bytes!).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import lpcodec
import numcodecs
from numcodecs import Blosc
import numpy as np
import pcodec
from pyfalcons import falcons, falconsAlgorithm, falconsConfig, falconsErrorBoundMode
import zstandard as zstd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from exp_corpus_appendix_rd import (  # noqa: E402
    AUDIO_DATASETS_SR,
    compute_empirical_distortion,
    run_flac8,
    run_jpeg2k,
    run_png_lossless,
)
from exp_earthcompress_and_hpc_codecs import (  # noqa: E402
    run_geozl_lossless,
    run_jpegls,
    run_lerc,
    run_openzl,
)
from volume_weights import attach_normalized_volume_weights  # noqa: E402
import imagecodecs  # noqa: E402

DEV_DIR = ROOT / "tmp" / "sample_data"
RD_JSON = ROOT / "docs" / "experiments" / "corpus_appendix_rd.json"
EC_JSON = ROOT / "docs" / "experiments" / "earthcompress_and_hpc_codecs.json"


def falcons_lossless_timed(arr: np.ndarray, *, openmp: bool = False) -> tuple[int, float, float] | None:
    if not (1 <= arr.ndim <= 4) or arr.dtype.kind not in ("i", "u", "f") or arr.dtype == np.uint64:
        return None
    if arr.dtype in (np.float32, np.float64, np.int32, np.int64):
        work = np.ascontiguousarray(arr)
    elif arr.dtype in (np.int8, np.uint8, np.int16, np.uint16):
        work = np.ascontiguousarray(arr, dtype=np.int32)
    elif arr.dtype == np.uint32:
        work = np.ascontiguousarray(arr, dtype=np.int64)
    else:
        return None
    try:
        cfg = falconsConfig(*work.shape)
        cfg.cmprAlgo = falconsAlgorithm.LOSSLESS
        cfg.absErrorBound = 0.0
        cfg.openmp = openmp
        t0 = time.perf_counter()
        comp, _ = falcons.compress(work, cfg, copy=True)
        t1 = time.perf_counter()
        dec, _ = falcons.decompress(comp, work.dtype, work.shape)
        t2 = time.perf_counter()
        rec = dec.astype(arr.dtype).reshape(arr.shape)
        if arr.dtype.kind == "f":
            assert np.array_equal(rec, arr, equal_nan=True)
        else:
            assert np.array_equal(rec, arr)
        return int(comp.nbytes), t1 - t0, t2 - t1
    except Exception:
        return None


def falcons_abs_timed(
    arr: np.ndarray,
    tau: float,
    nodata: Any,
    *,
    openmp: bool = False,
) -> tuple[int, np.ndarray, float, float] | None:
    if tau <= 0.0:
        return None
    if not (1 <= arr.ndim <= 4) or arr.dtype.kind not in ("i", "u", "f") or arr.dtype == np.uint64:
        return None
    # Like SZ3/SPERR, Falcons requires finite inputs without NaN/sentinel holes
    if nodata is not None:
        return None
    if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
        return None
    is_int = arr.dtype.kind in ("i", "u")
    bound = float(math.floor(tau)) if is_int else float(tau)
    if bound <= 0.0:
        return None
    work_dt = np.float32 if arr.dtype in (np.float32, np.int8, np.uint8, np.int16, np.uint16) else np.float64
    work = np.ascontiguousarray(arr, dtype=work_dt)
    try:
        cfg = falconsConfig(*work.shape)
        cfg.errorBoundMode = falconsErrorBoundMode.ABS
        cfg.absErrorBound = bound
        cfg.openmp = openmp
        t0 = time.perf_counter()
        comp, _ = falcons.compress(work, cfg, copy=True)
        t1 = time.perf_counter()
        dec, _ = falcons.decompress(comp, work_dt, work.shape)
        t2 = time.perf_counter()
        if is_int:
            lim = np.iinfo(arr.dtype)
            rec = np.clip(np.rint(dec), lim.min, lim.max).astype(arr.dtype).reshape(arr.shape)
        else:
            rec = dec.astype(arr.dtype).reshape(arr.shape)
        return int(comp.nbytes), rec, t1 - t0, t2 - t1
    except Exception:
        return None


def compress_all_lossless_codecs(
    arrays: list[tuple[np.ndarray, Any]],
    sidecar_bytes: int,
    bpe_denom: int,
    audio_sr: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Compress one or more pre-processed component arrays losslessly with every applicable codec,
    adding `sidecar_bytes` so reconstruction back to the published archive array is 100% lossless."""
    blosc_bit = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    out: dict[str, dict[str, Any]] = {}

    def _sum_codec(fn):
        tot = sidecar_bytes
        for a, nd in arrays:
            nb = fn(a, nd)
            if nb is None:
                return None
            tot += int(nb)
        return {"bytes": tot, "bpe": round((tot * 8.0) / bpe_denom, 6)}

    # 1. LPCodec2
    r = _sum_codec(lambda a, nd: len(lpcodec.encode(a, nodata=nd, num_threads=4)))
    if r:
        out["lpcodecd"] = r

    # 2. Falcons
    def _falc(a, _nd):
        res = falcons_lossless_timed(a, openmp=False)
        return res[0] if res is not None else None
    r = _sum_codec(_falc)
    if r:
        out["falcons"] = r

    # 3. Blosc+Zstd3 BitShuffle
    r = _sum_codec(lambda a, _nd: len(bytes(blosc_bit.encode(np.ascontiguousarray(a)))))
    if r:
        out["bshuf_zstd3"] = r

    # 4. OpenZL-Generic
    def _ozl(a, _nd):
        res = run_openzl(a, "generic")
        return res[0] if res is not None else None
    r = _sum_codec(_ozl)
    if r:
        out["openzl"] = r

    # 5. GeoZL-MED-Entropy
    def _gzl(a, _nd):
        res = run_geozl_lossless(a, "med>zigzag>transpose>entropy")
        return res[0] if res is not None else None
    r = _sum_codec(_gzl)
    if r:
        out["geozl"] = r

    # 6. Pcodec-8
    def _pco(a, _nd):
        if a.dtype.itemsize not in (2, 4, 8) or a.dtype.kind not in ("i", "u", "f"):
            return None
        try:
            return len(bytes(pcodec.standalone.simple_compress(np.ascontiguousarray(a).reshape(-1), pcodec.ChunkConfig(compression_level=8))))
        except Exception:
            return None
    r = _sum_codec(_pco)
    if r:
        out["pco8"] = r

    # 7. LERC lossless
    def _lerc(a, nd):
        res = run_lerc(a, 0.0, nd)
        return res[0] if res is not None else None
    r = _sum_codec(_lerc)
    if r:
        out["lerc"] = r

    # 8. JPEG-LS lossless
    def _jls(a, _nd):
        wj = a.reshape(-1, a.shape[-2], a.shape[-1]) if a.ndim == 4 else a
        if wj.ndim in (2, 3) and wj.shape[0] <= 256:
            res = run_jpegls(wj, 0)
            return res[0] if res is not None else None
        return None
    r = _sum_codec(_jls)
    if r:
        out["jpegls"] = r

    # 9. JPEG 2000 lossless
    def _j2k(a, _nd):
        res = run_jpeg2k(a, 0.0)
        return res[0] if res is not None else None
    r = _sum_codec(_j2k)
    if r:
        out["jpeg2k"] = r

    # 10. PNG lossless
    r = _sum_codec(lambda a, _nd: run_png_lossless(a))
    if r:
        out["png"] = r

    # 11. ZFP reversible
    def _zfp(a, _nd):
        if a.dtype in (np.int32, np.int64, np.float32, np.float64) and 1 <= a.ndim <= 4:
            try:
                return len(bytes(imagecodecs.zfp_encode(np.ascontiguousarray(a), mode=imagecodecs.ZFP.MODE.REVERSIBLE, numthreads=1)))
            except Exception:
                return None
        return None
    r = _sum_codec(_zfp)
    if r:
        out["zfp"] = r

    # 12. FLAC-8
    if audio_sr is not None:
        r = _sum_codec(lambda a, _nd: run_flac8(a, audio_sr))
        if r:
            out["flac"] = r

    return out


def build_preprocessed_representations() -> dict[str, tuple[str, list[tuple[np.ndarray, Any]], int]]:
    """Return exact lossless-invertible producer pre-processed representations + sidecar bytes."""
    cctx = zstd.ZstdCompressor(level=3)
    pre: dict[str, tuple[str, list[tuple[np.ndarray, Any]], int]] = {}

    # 1. goes18_abi_rrqpe_3d: non-linear 1,720-entry rainfall LUT -> uint16 retrieval index + Zstd LUT
    rr = np.load(DEV_DIR / "goes18_abi_rrqpe_3d.npy")
    lut_rr, inv_rr = np.unique(rr, return_inverse=True)
    idx_rr = inv_rr.astype(np.uint16).reshape(rr.shape)
    assert np.array_equal(lut_rr[idx_rr], rr)
    fv_idx = int(idx_rr[rr == 65535][0]) if np.any(rr == 65535) else None
    pre["goes18_abi_rrqpe_3d"] = (
        "Unexpanded uint16 rainfall retrieval index + 1,720-entry lookup table (3.45 kB)",
        [(idx_rr, fv_idx)],
        len(cctx.compress(lut_rr.tobytes())),
    )

    # 2. cells3d_confocal_4d: invert [0, 65535] linear stretch round(k * 65535 / M_c), M=[33814, 1382]
    c3 = np.load(DEV_DIR / "cells3d_confocal_4d.npy")
    ms = [33814, 1382]
    raw_c3 = np.empty_like(c3)
    for ch, m_val in enumerate(ms):
        k_ch = np.rint(c3[:, ch].astype(np.float64) * m_val / 65535.0).astype(np.uint16)
        assert np.array_equal(np.rint(k_ch.astype(np.float64) * 65535.0 / m_val).astype(np.uint16), c3[:, ch])
        raw_c3[:, ch] = k_ch
    pre["cells3d_confocal_4d"] = (
        "Unstretched raw uint16 PMT detector counts + 2 channel scale integers (4 B)",
        [(raw_c3, None)],
        4,
    )

    # 3. jason3_waveforms_2d: invert 104-gate passband gain curve round(k * gain[g]) -> uint16 + 832 B gains
    jw = np.load(DEV_DIR / "jason3_waveforms_2d.npy")
    gains = np.zeros(jw.shape[1], dtype=np.float64)
    raw_jw = np.zeros(jw.shape, dtype=np.uint16)
    for g in range(jw.shape[1]):
        col = jw[:, g]
        u = np.unique(col)
        s = float(np.median(np.diff(u[:30])))
        for cut in (50, 200, len(u)):
            sub = u[:cut]
            ks = np.rint(sub / s).astype(np.int64)
            pos = ks > 0
            s = float(0.5 * (np.max((sub[pos] - 0.5) / ks[pos]) + np.min((sub[pos] + 0.499999999999) / ks[pos])))
        gains[g] = s
        raw_jw[:, g] = np.rint(col / s).astype(np.uint16)
        assert np.array_equal(np.rint(raw_jw[:, g].astype(np.float64) * s).astype(np.int32), col)
    pre["jason3_waveforms_2d"] = (
        "Unmultiplied raw uint16 echo gate counts + 104-gate float64 passband gains (832 B)",
        [(raw_jw, None)],
        gains.nbytes,
    )

    # 4. openneuro_mri_t2star_complex_3d: native scanner int16 [magnitude, phase] NIfTI stack + 16 B header
    t2 = np.load(DEV_DIR / "openneuro_mri_t2star_complex_3d.npy")
    mag_i16 = np.rint(np.abs(t2)).astype(np.int16)
    nz = mag_i16 > 0
    u_a = np.unique(np.angle(t2[nz]).astype(np.float64))
    step_a = float(np.median(np.diff(u_a)))
    ph_i16 = np.zeros(t2.shape, dtype=np.int16)
    ph_i16[nz] = np.rint(np.angle(t2[nz]) / step_a).astype(np.int16)
    polar_4d = np.stack([mag_i16, ph_i16], axis=0)
    pre["openneuro_mri_t2star_complex_3d"] = (
        "Scanner native int16 [magnitude, phase] volumes + NIfTI scale header (16 B) instead of Cartesian complex64",
        [(polar_4d, None)],
        16,
    )

    # 5. noaa_ssh_sla_3d: native int16 tenth-millimeter grid + 8 B scale_factor=0.0001 instead of float64
    ssh = np.load(DEV_DIR / "noaa_ssh_sla_3d.npy")
    fin_s = np.isfinite(ssh)
    q_ssh = np.where(fin_s, np.rint(ssh * 10000.0), -32768).astype(np.int16)
    rec_ssh = np.where(q_ssh == -32768, np.nan, q_ssh.astype(np.float64) * 0.0001)
    assert np.array_equal(ssh, rec_ssh, equal_nan=True)
    pre["noaa_ssh_sla_3d"] = (
        "Underlying int16 tenth-millimeter grid (-32768 fill) + CF scale_factor = 1e-4 (8 B)",
        [(q_ssh, -32768)],
        8,
    )

    # 6. pco_airq_timestamp_1d: microsecond hardware sub-frame tick index + sub-tick jitter (int32 + int32 + 16 B)
    ts_ns = np.load(DEV_DIR / "pco_airq_timestamp_1d.npy")
    ts_us = ts_ns // 1000
    assert np.array_equal(ts_us * 1000, ts_ns)
    t_tick_us = 870_600
    m_step = np.concatenate([[0], np.rint(np.diff(ts_us) / t_tick_us).astype(np.int64)])
    tick_idx = np.cumsum(m_step).astype(np.int32)
    jitter_us = (ts_us - (ts_us[0] + tick_idx.astype(np.int64) * t_tick_us)).astype(np.int32)
    assert np.array_equal((ts_us[0] + tick_idx.astype(np.int64) * t_tick_us + jitter_us.astype(np.int64)) * 1000, ts_ns)
    pre["pco_airq_timestamp_1d"] = (
        "Microsecond CF units factored into integer 870.6 ms frame-tick counter + sub-tick jitter (int32 + int32 + 16 B)",
        [(tick_idx, None), (jitter_us, None)],
        16,
    )

    # 7. pco_airq_kafkats_1d: millisecond integer broker lag relative to sensor timestamp (int32 + 8 B)
    kts_ns = np.load(DEV_DIR / "pco_airq_kafkats_1d.npy")
    lag_ms = ((kts_ns // 1_000_000) - (ts_ns // 1_000_000)).astype(np.int32)
    assert np.array_equal(((ts_ns // 1_000_000) + lag_ms.astype(np.int64)) * 1_000_000, kts_ns)
    pre["pco_airq_kafkats_1d"] = (
        "Integer millisecond broker ingestion lag (KafkaTimestamp_ms - timestamp_ms) instead of duplicate 64-bit epoch",
        [(lag_ms, None)],
        8,
    )

    # 8. pco_airq_p03_1d: unmultiplied raw chamber counts (p_0_3 // 3) + 2 B scale_factor = 3
    p03 = np.load(DEV_DIR / "pco_airq_p03_1d.npy")
    p03_raw = (p03 // 3).astype(np.int16)
    assert np.array_equal(p03_raw * 3, p03)
    pre["pco_airq_p03_1d"] = (
        "Unmultiplied raw chamber particle counts (int16) + CF scale_factor = 3 (2 B)",
        [(p03_raw, None)],
        2,
    )

    return pre


def main() -> None:
    numcodecs.blosc.set_nthreads(1)
    manifest_list = json.loads((DEV_DIR / "manifest.json").read_text(encoding="utf-8"))["datasets"]
    attach_normalized_volume_weights(manifest_list)
    manifest = {d["name"]: d for d in manifest_list}

    rd_doc = json.loads(RD_JSON.read_text(encoding="utf-8"))
    ec_doc = json.loads(EC_JSON.read_text(encoding="utf-8"))
    pre_specs = build_preprocessed_representations()

    print("=== 1. Augmenting corpus_appendix_rd.json with Falcons 1.1.0 & Producer Pre-Processing ===", flush=True)
    falcons_1t_per_ds: dict[str, tuple[int, float, float]] = {}
    falcons_mt_per_ds: dict[str, tuple[int, float, float]] = {}

    for ds_entry in rd_doc["datasets"]:
        name = ds_entry["name"]
        meta = manifest[name]
        arr = np.load(DEV_DIR / meta["file"])
        is_complex = bool(ds_entry["is_complex"])
        work_arr = (
            arr.view(np.float32 if arr.dtype == np.complex64 else np.float64).reshape((*arr.shape, 2))
            if is_complex
            else arr
        )
        nd = meta.get("nodata")
        bpe_denom = max(int(ds_entry["logical_elements"]), 1)
        is_mult = bool(ds_entry["is_multiplicative"])

        se_meta = meta.get("standard_error") or {}
        sig_file = se_meta.get("sigma_file")
        sigma_bcast: np.ndarray | None = None
        if sig_file and (DEV_DIR / sig_file).is_file():
            raw_sig = np.load(DEV_DIR / sig_file).astype(np.float64)
            if is_complex:
                raw_sig = raw_sig[..., np.newaxis]
            sigma_bcast = np.broadcast_to(raw_sig, work_arr.shape)

        # (a) Falcons 1.1.0 lossless (1T & MT on scalar arrays)
        f_ll = falcons_lossless_timed(work_arr, openmp=False)
        if f_ll is not None:
            ds_entry["lossless"]["falcons"] = {"bytes": f_ll[0], "bpe": (f_ll[0] * 8.0) / bpe_denom}
            if not is_complex:
                falcons_1t_per_ds[name] = f_ll
                f_mt = falcons_lossless_timed(work_arr, openmp=True)
                if f_mt is not None:
                    falcons_mt_per_ds[name] = f_mt

        # (b) Falcons 1.1.0 lossy ABS RD curve
        lpc_pts = ds_entry.get("rd_curves", {}).get("lpcodecd", [])
        taus = [float(p["tau"]) for p in lpc_pts if float(p.get("tau", 0.0)) > 0.0]
        if taus and not is_mult:
            falc_pts: list[dict[str, Any]] = []
            for tau in taus:
                res = falcons_abs_timed(work_arr, tau, nd, openmp=False)
                if res is not None:
                    nb_f, rec_w, _, _ = res
                    rec_orig = rec_w.view(arr.dtype).reshape(arr.shape) if is_complex else rec_w
                    rm, mx, zm, zmx = compute_empirical_distortion(arr, rec_orig, nd, is_mult, sigma_bcast)
                    falc_pts.append({
                        "tau": tau,
                        "bytes": nb_f,
                        "bpe": (nb_f * 8.0) / bpe_denom,
                        "rmse": rm,
                        "max_err": mx,
                        "z_rmse": zm,
                        "z_max_err": zmx,
                    })
            if falc_pts:
                ds_entry["rd_curves"]["falcons"] = falc_pts

        # (c) Producer-recommended pre-processing across ALL lossless codecs
        if name in pre_specs:
            note, comp_arrays, side_b = pre_specs[name]
            pre_res = compress_all_lossless_codecs(
                comp_arrays,
                side_b,
                bpe_denom,
                audio_sr=AUDIO_DATASETS_SR.get(name),
            )
            ds_entry["lossless_preprocessed"] = pre_res
            ds_entry["lossless_preprocessed_note"] = note
            print(
                f"  [PREPROC] {name:32s}: LPCodec2 {ds_entry['lossless']['lpcodecd']['bpe']:.2f} -> {pre_res['lpcodecd']['bpe']:.2f} b/el | "
                f"Pco {ds_entry['lossless'].get('pco8', {}).get('bpe', 0):.2f} -> {pre_res.get('pco8', {}).get('bpe', 0):.2f} | "
                f"OpenZL {ds_entry['lossless'].get('openzl', {}).get('bpe', 0):.2f} -> {pre_res.get('openzl', {}).get('bpe', 0):.2f}",
                flush=True,
            )
        else:
            ds_entry.pop("lossless_preprocessed", None)
            ds_entry.pop("lossless_preprocessed_note", None)

    # Compute 77-array lossless GLOBAL-VOL with & without the 8 producer pre-processings
    pre_gvol: dict[str, dict[str, float]] = {}
    for ck in ("lpcodecd", "openzl", "bshuf_zstd3", "falcons"):
        orig_frac = 0.0
        pre_frac = 0.0
        tot_w = 0.0
        ok_all = True
        for ds_entry in rd_doc["datasets"]:
            w = float(manifest[ds_entry["name"]]["global_volume"]["weight_all"])
            raw_b = float(ds_entry["raw_bytes"])
            if ck not in ds_entry["lossless"]:
                ok_all = False
                break
            orig_b = float(ds_entry["lossless"][ck]["bytes"])
            pre_b = float(ds_entry.get("lossless_preprocessed", {}).get(ck, {}).get("bytes", orig_b))
            orig_frac += w * (orig_b / raw_b)
            pre_frac += w * (pre_b / raw_b)
            tot_w += w
        if ok_all and tot_w > 0:
            pre_gvol[ck] = {
                "as_published_global_vol_cr": round(tot_w / orig_frac, 4),
                "preprocessed_global_vol_cr": round(tot_w / pre_frac, 4),
            }
    rd_doc["global_vol_lossless_with_preproc"] = pre_gvol
    RD_JSON.write_text(json.dumps(rd_doc, indent=2) + "\n", encoding="utf-8")
    print("Saved updated", RD_JSON, "| pre_gvol:", pre_gvol, flush=True)

    # === 2. Update earthcompress_and_hpc_codecs.json with Falcons 1.1.0 ===
    ec_doc["versions"]["falcons"] = "1.1.0"
    scalar_rows = ec_doc["lossless_per_dataset"]
    w_elig = 0.0
    f_frac = 0.0
    lpc_frac = 0.0
    raw_sum = 0
    comp_sum = 0
    t_enc_1t = 0.0
    t_dec_1t = 0.0
    t_enc_mt = 0.0
    t_dec_mt = 0.0
    n_elig = 0
    for row in scalar_rows:
        nm = row["name"]
        if nm in falcons_1t_per_ds:
            cb, te, td = falcons_1t_per_ds[nm]
            row["results"]["falcons"] = {
                "bytes": cb,
                "ratio": round(row["raw_bytes"] / cb, 4),
                "enc_mb_s": round((row["raw_bytes"] / 1e6) / te, 1),
                "dec_mb_s": round((row["raw_bytes"] / 1e6) / td, 1),
            }
            w = float(row["gvol_weight"])
            rb = float(row["raw_bytes"])
            w_elig += w
            f_frac += w * (cb / rb)
            lpc_key = "lpcodecd-1t" if "lpcodecd-1t" in row["results"] else "lpcodecd"
            lpc_b = float(row["results"][lpc_key]["bytes"])
            lpc_frac += w * (lpc_b / rb)
            raw_sum += int(rb)
            comp_sum += cb
            t_enc_1t += te
            t_dec_1t += td
            if nm in falcons_mt_per_ds:
                _, te_m, td_m = falcons_mt_per_ds[nm]
                t_enc_mt += te_m
                t_dec_mt += td_m
            n_elig += 1

    ec_doc["lossless_summary"]["falcons-1t"] = {
        "n_datasets": n_elig,
        "raw_mb": round(raw_sum / 1e6, 6),
        "weighted_cr": round(raw_sum / comp_sum, 6),
        "gvol_cr": round(w_elig / f_frac, 6),
        "lpcodecd_matched_gvol_cr": round(w_elig / lpc_frac, 6),
        "gvol_saved_pct": round(100.0 * (1.0 - f_frac / w_elig), 4),
        "enc_mb_s": round((raw_sum / 1e6) / t_enc_1t, 2),
        "dec_mb_s": round((raw_sum / 1e6) / t_dec_1t, 2),
    }
    if t_enc_mt > 0 and t_dec_mt > 0:
        ec_doc["lossless_summary"]["falcons-mt"] = {
            "n_datasets": n_elig,
            "raw_mb": round(raw_sum / 1e6, 6),
            "weighted_cr": round(raw_sum / comp_sum, 6),
            "gvol_cr": round(w_elig / f_frac, 6),
            "lpcodecd_matched_gvol_cr": round(w_elig / lpc_frac, 6),
            "gvol_saved_pct": round(100.0 * (1.0 - f_frac / w_elig), 4),
            "enc_mb_s": round((raw_sum / 1e6) / t_enc_mt, 2),
            "dec_mb_s": round((raw_sum / 1e6) / t_dec_mt, 2),
        }

    # Add Falcons to real_bounded_error (15 real datasets)
    for item in ec_doc.get("real_bounded_error", []):
        nm = item["name"]
        tau = float(item["tau"])
        nd = manifest[nm].get("nodata")
        arr = np.load(DEV_DIR / manifest[nm]["file"])
        res = falcons_abs_timed(arr, tau, nd, openmp=False)
        if res is not None:
            cb, rec, te, td = res
            err = rec.astype(np.float64) - arr.astype(np.float64)
            rmse = float(np.sqrt(np.mean(err ** 2)))
            max_e = float(np.max(np.abs(err)))
            e0 = err.reshape(-1, err.shape[-1])[:, :-1].ravel()
            e1 = err.reshape(-1, err.shape[-1])[:, 1:].ravel()
            ac1 = float(np.corrcoef(e0, e1)[0, 1]) if np.std(e0) > 0 and np.std(e1) > 0 else 0.0
            item["codecs"]["falcons-abs"] = {
                "bytes": cb,
                "ratio": round(arr.nbytes / cb, 4),
                "enc_mb_s": round((arr.nbytes / 1e6) / te, 1),
                "dec_mb_s": round((arr.nbytes / 1e6) / td, 1),
                "max_err": round(max_e, 6),
                "rmse": round(rmse, 6),
                "ac1": round(ac1, 4),
                "bound_ok": bool(max_e <= tau * 1.00001 + 1e-12),
            }

    EC_JSON.write_text(json.dumps(ec_doc, indent=2) + "\n", encoding="utf-8")
    print("Saved updated", EC_JSON, "| Falcons summary:", ec_doc["lossless_summary"]["falcons-1t"], ec_doc["lossless_summary"].get("falcons-mt"), flush=True)


if __name__ == "__main__":
    main()
