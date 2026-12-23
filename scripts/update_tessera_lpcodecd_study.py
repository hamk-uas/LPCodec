#!/usr/bin/env python3
"""Evaluate formally verified LPCodecD (`crates/lpcodec` v0.6.0) across all TESSERA v2 & v1.1
study cubes, update `docs/experiments/tessera_v2_case_study.json`, and render:
  1. `docs/images/tessera_v2_rgb_comparison.png` (false-color RGB [ch0, ch1, ch2] visual comparison
     across bitrates and compression methods on WI Driftless & CA Delta using a locked ground-truth stretch)
  2. `docs/images/tessera_v2_case_study.png` (holistic overview, selective I/O & error statistics)
  3. `docs/images/tessera_vq_crossover.png` (LPCodecD vs. Tessera-VQ, FAISS PQ, and deep RVQ crossover)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import faiss  # type: ignore
import lpcodec
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import zarr
from lpcodec import Dither, LpcodecCodec, Rounding, iter_zarr_subchunks, zarr_view
from zarr.storage import MemoryStore

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import bench_tessera_v2_case_study as bt  # noqa: E402

CACHE_DIR = ROOT / "tmp" / "tessera_case_study"
JSON_PATH = ROOT / "docs" / "experiments" / "tessera_v2_case_study.json"
IMG_RGB_CMP = ROOT / "docs" / "images" / "tessera_v2_rgb_comparison.png"
IMG_OVERVIEW = ROOT / "docs" / "images" / "tessera_v2_case_study.png"
IMG_CROSSOVER = ROOT / "docs" / "images" / "tessera_vq_crossover.png"


def load_4d_site(prefix: str, mask_open_water: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    embs, cdls = [], []
    odd_2020 = None
    even_2020 = None
    for yr in (2019, 2020, 2021):
        z = np.load(CACHE_DIR / f"{prefix}_{yr}_raw_and_emb.npz")
        cdl = z["cdl"].copy()
        emb = z["emb_large"].astype(np.float32, copy=True)
        if mask_open_water:
            emb[cdl == 111] = np.nan
        embs.append(emb)
        cdls.append(cdl)
        if yr == 2020:
            odd_2020 = z["emb_odd"].astype(np.float32)
            even_2020 = z["emb_even"].astype(np.float32)
    assert odd_2020 is not None and even_2020 is not None
    emb_4d = np.stack(embs, axis=0)
    cdl_3d = np.where(np.isin(np.stack(cdls, axis=0), [122, 123, 124]), np.uint8(121), np.stack(cdls, axis=0))
    valid_2020 = np.isfinite(emb_4d[1, :, :, 0])
    half_diff = (odd_2020[valid_2020] - even_2020[valid_2020]).astype(np.float64) * 0.5
    sigma_obs = float(np.sqrt(np.mean(half_diff**2)))
    return emb_4d, cdl_3d, odd_2020, even_2020, sigma_obs


def eval_matryoshka_lpcodecd(
    emb_4d: np.ndarray,
    tier_emax: tuple[float, float, float, float],
    *,
    dither: str = "auto",
    seed: int = 20261213,
) -> tuple[int, np.ndarray, dict[str, Any]]:
    T, H, W, D = emb_4d.shape
    water = ~np.isfinite(emb_4d[..., 0])
    recon = np.full_like(emb_4d, np.nan, dtype=np.float32)
    total_bytes = 0
    k16_bytes = 0
    roi_bytes = 0

    ch_err = np.empty((128,), dtype=np.float32)
    ch_err[0:16] = tier_emax[0]
    ch_err[16:32] = tier_emax[1]
    ch_err[32:64] = tier_emax[2]
    ch_err[64:128] = tier_emax[3]

    for t in range(T):
        for r0 in range(0, H, 128):
            for c0 in range(0, W, 128):
                w_sub = water[t, r0 : r0 + 128, c0 : c0 + 128]
                if np.all(w_sub):
                    continue
                sub_bf = np.ascontiguousarray(emb_4d[t, r0 : r0 + 128, c0 : c0 + 128].transpose(2, 0, 1))
                rec_bf = np.empty_like(sub_bf)
                for s_idx in range(8):
                    blk = np.ascontiguousarray(sub_bf[s_idx * 16 : (s_idx + 1) * 16])
                    emap = np.broadcast_to(ch_err[s_idx * 16 : (s_idx + 1) * 16, None, None], blk.shape).copy()
                    emap[:, w_sub] = np.nan
                    dith_arg = (
                        Dither.seeded(lpcodec.derive_chunk_key(seed, [t, s_idx, r0 // 128, c0 // 128]))
                        if dither != "none"
                        else "none"
                    )
                    eb = lpcodec.encode(
                        blk,
                        max_error_map=emap,
                        nan_sigma_policy="lossless",
                        nodata="nan",
                        subchunk_shape=[1, 64, 64],
                        dither=dith_arg,
                    )
                    total_bytes += len(eb)
                    rec_bf[s_idx * 16 : (s_idx + 1) * 16] = lpcodec.decode(eb)
                    if t == 1 and s_idx == 0:
                        k16_bytes += len(eb)
                    if t == 1 and r0 == 128 and c0 == 128 and s_idx < 2:
                        plan = lpcodec.plan_box_partial_decode(lpcodec.parse_chunk_directory(eb), [0, 0, 0], [16, 64, 64])
                        roi_bytes += sum(ln for _, ln in plan.tile_byte_ranges) + 128
                recon[t, r0 : r0 + 128, c0 : c0 + 128] = rec_bf.transpose(1, 2, 0)
    return total_bytes, recon, {"arrays": 1, "k16_1yr_bytes": k16_bytes, "roi64_k32_bytes": roi_bytes}


def eval_store_pca_lpcodecd(
    emb_4d: np.ndarray,
    *,
    e_max: float,
    dither: str,
    matryoshka_blocks: bool = False,
) -> tuple[int, np.ndarray, dict[str, Any]]:
    """Modular Zarr v3 ArrayToArray orthogonal rotation (either global 128-D PCA or
    Matryoshka tier-preserving [0:16],[16:32],[32:64],[64:128] block KLT) followed by LPCodecD."""
    T, H, W, D = emb_4d.shape
    water = ~np.isfinite(emb_4d[..., 0])
    valid_vecs = emb_4d[~water].astype(np.float64)
    rng = np.random.default_rng(20261213)
    sub_v = valid_vecs[rng.choice(len(valid_vecs), size=min(30000, len(valid_vecs)), replace=False)]
    mean_v = sub_v.mean(axis=0).astype(np.float32)
    centered = sub_v - mean_v

    if matryoshka_blocks:
        Q = np.zeros((D, D), dtype=np.float32)
        for a, b in ((0, 16), (16, 32), (32, 64), (64, 128)):
            cov = (centered[:, a:b].T @ centered[:, a:b]) / max(1, len(centered) - 1)
            eigvals, eigvecs = np.linalg.eigh(cov)
            Q[a:b, a:b] = eigvecs[:, np.argsort(eigvals)[::-1]].astype(np.float32)
    else:
        cov = (centered.T @ centered) / max(1, len(centered) - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        Q = eigvecs[:, np.argsort(eigvals)[::-1]].astype(np.float32)

    basis_bytes = len(lpcodec.encode(Q)) + len(lpcodec.encode(mean_v))
    clean = np.where(water[..., None], 0.0, emb_4d - mean_v)
    rot = (clean @ Q).astype(np.float32)
    rot[water] = np.nan

    sb, rec_rot, meta = fast_holistic_chunks_4d(rot, e_max=e_max, dither=dither)
    rec_clean = (np.where(water[..., None], 0.0, rec_rot) @ Q.T + mean_v).astype(np.float32)
    rec_clean[water] = np.nan
    total_b = sb + basis_bytes
    return total_b, rec_clean, {**meta, "basis_bytes": basis_bytes}


def fast_holistic_chunks_4d(
    emb_4d: np.ndarray,
    *,
    e_max: float,
    dither: str = "auto",
) -> tuple[int, np.ndarray, dict[str, Any]]:
    """Parallel exact chunk encoder/decoder matching [1, 16, 128, 128] Zarr chunks with [1, 1, 64, 64] sub-chunks."""
    T, H, W, D = emb_4d.shape
    water = ~np.isfinite(emb_4d[..., 0])
    recon = np.full_like(emb_4d, np.nan, dtype=np.float32)
    tol = lpcodec.Tolerance.absolute(float(e_max))

    tasks = []
    for t in range(T):
        for r0 in range(0, H, 128):
            for c0 in range(0, W, 128):
                if not np.all(water[t, r0 : r0 + 128, c0 : c0 + 128]):
                    tasks.append((t, r0, c0))

    def _work(item: tuple[int, int, int]) -> tuple[int, int, int, int, int, int, np.ndarray]:
        t, r0, c0 = item
        sub_bf = np.ascontiguousarray(emb_4d[t, r0 : r0 + 128, c0 : c0 + 128].transpose(2, 0, 1))
        rec_bf = np.empty_like(sub_bf)
        b_sum = 0
        k16_b = 0
        roi_b = 0
        for s_idx in range(8):
            blk = np.ascontiguousarray(sub_bf[s_idx * 16 : (s_idx + 1) * 16])[None, ...]
            eb = lpcodec.encode(
                blk,
                tolerance=tol,
                nodata="nan",
                subchunk_shape=[1, 1, 64, 64],
                dither=dither,
                num_threads=1,
            )
            b_sum += len(eb)
            rec_bf[s_idx * 16 : (s_idx + 1) * 16] = lpcodec.decode(eb, num_threads=1)[0]
            if t == 1 and s_idx == 0:
                k16_b += len(eb)
            if t == 1 and r0 == 128 and c0 == 128 and s_idx < 2:
                plan = lpcodec.plan_box_partial_decode(lpcodec.parse_chunk_directory(eb), [0, 0, 0, 0], [1, 16, 64, 64])
                roi_b += sum(ln for _, ln in plan.tile_byte_ranges) + 128
        return t, r0, c0, b_sum, k16_b, roi_b, rec_bf.transpose(1, 2, 0)

    tot_b = 0
    k16_tot = 0
    roi_tot = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        for t, r0, c0, b_sum, k16_b, roi_b, rec_hwc in pool.map(_work, tasks):
            tot_b += b_sum
            k16_tot += k16_b
            roi_tot += roi_b
            recon[t, r0 : r0 + 128, c0 : c0 + 128] = rec_hwc
    return tot_b, recon, {"arrays": 1, "k16_1yr_bytes": k16_tot, "roi64_k32_bytes": roi_tot}


def eval_faiss_pq_2020(emb_2020: np.ndarray, m_sub: int = 8) -> tuple[float, np.ndarray]:
    H, W, D = emb_2020.shape
    valid = np.isfinite(emb_2020[..., 0])
    xv = np.ascontiguousarray(emb_2020[valid], dtype=np.float32)
    pq = faiss.ProductQuantizer(D, m_sub, 8)
    pq.cp.niter = 20
    pq.train(xv)
    codes = pq.compute_codes(xv)
    rec_v = pq.decode(codes)
    rec = np.full_like(emb_2020, np.nan, dtype=np.float32)
    rec[valid] = rec_v
    cb_f16_b = m_sub * 256 * (D // m_sub) * 2
    idx_b = len(bt.zstd.ZstdCompressor(level=3).compress(codes.tobytes()))
    bpx = (cb_f16_b + idx_b) / max(1, int(valid.sum()))
    return float(bpx), rec


def spatial_terracing_and_ac1(cand_2020: np.ndarray, ref_2020: np.ndarray) -> tuple[float, float]:
    valid = np.isfinite(ref_2020[..., 0])
    mh = valid[:, :-1] & valid[:, 1:]
    terr = float(100.0 * np.mean((cand_2020[:, :-1, :] == cand_2020[:, 1:, :])[mh]))
    err = (cand_2020 - ref_2020).astype(np.float64)
    e0 = err[:, :-1, :][mh].ravel()
    e1 = err[:, 1:, :][mh].ravel()
    ac1 = 0.0 if np.std(e0) < 1e-15 else float(np.corrcoef(e0, e1)[0, 1])
    return terr, ac1


def fast_rmse_and_recall(ref_4d: np.ndarray, cand_4d: np.ndarray, pre: dict[str, Any]) -> dict[str, float]:
    diff_all = (cand_4d[pre["valid_4d"]] - ref_4d[pre["valid_4d"]]).astype(np.float64)
    rmse = float(np.sqrt(np.mean(diff_all**2)))
    max_err = float(np.max(np.abs(diff_all)))
    cand_v = cand_4d[1][pre["valid_2020"]]
    q_idx = pre["ret_query_idx"]
    db_idx = pre["ret_db_idx"]
    excl = pre["ret_excl_mask"]
    out = {"rmse": rmse, "max_abs_err": max_err}
    for K in (16, 128):
        cv = cand_v[:, :K].astype(np.float32)
        cn = cv / np.maximum(np.linalg.norm(cv, axis=-1, keepdims=True), 1e-12)
        sim = cn[q_idx] @ cn[db_idx].T
        sim[excl] = -2.0
        top10 = np.argpartition(-sim, kth=10, axis=1)[:, :10]
        gt10 = pre[f"gt_top10_k{K}"]
        out[f"recall_k{K}"] = float(np.mean([len(set(top10[i]).intersection(gt10[i])) / 10.0 for i in range(len(q_idx))]))
    return out


def eval_recompress_from_int8(
    emb_4d: np.ndarray,
    pre: dict[str, Any],
    cdl_3d: np.ndarray,
    e_max: float,
    preserve_zero: bool,
) -> dict[str, Any]:
    T, H, W, D = emb_4d.shape
    water = ~np.isfinite(emb_4d[..., 0])
    clean = np.where(water[..., None], 0.0, emb_4d)
    code, scl = bt.quantize(clean)
    scl_m = np.where(water, np.float32(np.nan), scl)
    unpacked = bt.dequantize(code, scl_m).astype(np.float32)  # exact +0.0f wherever code == 0, NaN on water

    total_b = 0
    rec = np.full_like(emb_4d, np.nan, dtype=np.float32)
    for t in range(T):
        for r0 in range(0, H, 128):
            for c0 in range(0, W, 128):
                w_sub = water[t, r0 : r0 + 128, c0 : c0 + 128]
                if np.all(w_sub):
                    continue
                sub_bf = np.ascontiguousarray(unpacked[t, r0 : r0 + 128, c0 : c0 + 128].transpose(2, 0, 1))
                rec_bf = np.empty_like(sub_bf)
                for s_idx in range(8):
                    blk = np.ascontiguousarray(sub_bf[s_idx * 16 : (s_idx + 1) * 16])
                    eb = lpcodec.encode(
                        blk,
                        tolerance=lpcodec.Tolerance.absolute(float(e_max)),
                        nodata="nan",
                        subchunk_shape=[1, 64, 64],
                        dither="auto",
                        preserve_zero_in_lossy=preserve_zero,
                    )
                    total_b += len(eb)
                    rec_bf[s_idx * 16 : (s_idx + 1) * 16] = lpcodec.decode(eb)
                rec[t, r0 : r0 + 128, c0 : c0 + 128] = rec_bf.transpose(1, 2, 0)

    land_px = int(np.sum(~water))
    m = fast_rmse_and_recall(emb_4d, rec, pre)
    return {
        "land_bytes_per_px": round(total_b / land_px, 2),
        "rmse": round(m["rmse"], 4),
        "recall_k128": round(m["recall_k128"], 4),
    }


def eval_cambridge_lpcodecd() -> dict[str, Any]:
    z = np.load(CACHE_DIR / "cambridge_uk_2023_raw_and_emb.npz")
    emb = z["emb_large"].astype(np.float32)[None, ...]  # (1, 256, 256, 128)
    odd = z["emb_odd"].astype(np.float32)
    even = z["emb_even"].astype(np.float32)
    n_s2 = z["n_s2"].astype(np.float32)
    sigma_obs = float(np.sqrt(np.mean(((odd - even).astype(np.float64) * 0.5) ** 2)))
    land_px = 256 * 256
    e_half = round(0.5 * sigma_obs, 4)
    e_one = round(1.0 * sigma_obs, 4)
    graded = (
        round(0.32 * sigma_obs, 4),
        round(0.45 * sigma_obs, 4),
        round(0.60 * sigma_obs, 4),
        round(0.85 * sigma_obs, 4),
    )

    tb_i8, _, _ = bt.encode_chunked_4d_baseline(emb, "tessera_int8_lp1_lossless")
    _, _, sb_match, _, _ = bt.build_holistic_lpcodec_zarr(emb, e_max=0.015, dither="auto", temporal_chunk=1)
    _, _, sb_half, _, _ = bt.build_holistic_lpcodec_zarr(emb, e_max=e_half, dither="auto", temporal_chunk=1)
    _, _, sb_half_u, _, _ = bt.build_holistic_lpcodec_zarr(emb, e_max=e_half, dither="none", temporal_chunk=1)
    gb, _, _ = eval_matryoshka_lpcodecd(emb, graded, dither="auto")
    _, _, sb_one, _, _ = bt.build_holistic_lpcodec_zarr(emb, e_max=e_one, dither="auto", temporal_chunk=1)

    # Spatially varying cloud-revisit sigma_map(y, x) = 0.070 + 0.113 / sqrt(n_s2) via LPCodecD SmoothKnot
    sigma_2d = (0.070 + 0.113 / np.sqrt(np.maximum(n_s2, 1.0))).astype(np.float32)
    sk_bytes = 0
    for r0 in (0, 128):
        for c0 in (0, 128):
            sub_bf = np.ascontiguousarray(emb[0, r0 : r0 + 128, c0 : c0 + 128].transpose(2, 0, 1))
            smap = np.broadcast_to(sigma_2d[None, r0 : r0 + 128, c0 : c0 + 128], sub_bf.shape)
            for s_idx in range(8):
                eb = lpcodec.encode(
                    np.ascontiguousarray(sub_bf[s_idx * 16 : (s_idx + 1) * 16]),
                    noise_sigma_map=np.ascontiguousarray(smap[s_idx * 16 : (s_idx + 1) * 16]),
                    step_over_sigma=1.0,
                    subchunk_shape=[1, 64, 64],
                    dither="auto",
                )
                sk_bytes += len(eb)

    return {
        "sigma_obs": round(sigma_obs, 4),
        "int8_scale_lpcodecd_bpx": round(tb_i8 / land_px, 2),
        "matched_rmse_bpx": round(sb_match / land_px, 2),
        "half_sig_dith_bpx": round(sb_half / land_px, 2),
        "half_sig_undith_bpx": round(sb_half_u / land_px, 2),
        "matryoshka_graded_bpx": round(gb / land_px, 2),
        "smooth_knot_cloud_bpx": round(sk_bytes / land_px, 2),
        "one_sig_dith_bpx": round(sb_one / land_px, 2),
    }


def eval_v11_lpcodecd(prefix: str) -> dict[str, Any]:
    z = np.load(CACHE_DIR / f"{prefix}_v11_2019_2021.npz")
    q_i8 = np.ascontiguousarray(z["q"].transpose(0, 2, 3, 1))  # (3, 512, 512, 128) int8
    scl = z["s"]  # (3, 512, 512) float32
    water = ~np.isfinite(scl) | (scl == 0.0)
    emb_f32 = (q_i8.astype(np.float32) * np.where(water, 0.0, scl)[..., None]).astype(np.float32)
    emb_f32[water] = np.nan
    land_px = int(np.sum(~water))
    sigma_comp = float(np.std(emb_f32[~water]))

    # Lossless Int8 + Scale with LPCodecD
    ll_b = 0
    T, H, W, _ = emb_f32.shape
    for t in range(T):
        for r0 in range(0, H, 128):
            for c0 in range(0, W, 128):
                w_sub = water[t, r0 : r0 + 128, c0 : c0 + 128]
                if np.all(w_sub):
                    continue
                code_m = np.where(w_sub[..., None], np.int8(-128), np.clip(q_i8[t, r0 : r0 + 128, c0 : c0 + 128], -127, 127))
                scl_m = np.where(w_sub, np.float32(np.nan), scl[t, r0 : r0 + 128, c0 : c0 + 128])
                ll_b += len(lpcodec.encode(scl_m, nodata="nan"))
                code_bf = np.ascontiguousarray(code_m.transpose(2, 0, 1))
                for s_idx in range(8):
                    ll_b += len(lpcodec.encode(np.ascontiguousarray(code_bf[s_idx * 16 : (s_idx + 1) * 16]), nodata=-128, subchunk_shape=[1, 64, 64]))

    pts: dict[str, Any] = {"lossless_int8_scale_bpx": round(ll_b / land_px, 2)}
    v_tasks = [(t, r0, c0) for t in range(T) for r0 in range(0, H, 128) for c0 in range(0, W, 128) if not np.all(water[t, r0 : r0 + 128, c0 : c0 + 128])]
    for mult in (0.05, 0.10, 0.22, 0.45, 0.95):
        em = round(mult * sigma_comp, 4)
        tol_v = lpcodec.Tolerance.absolute(float(em))
        for dmode, dtag in (("auto", "dith"), ("none", "undith")):
            def _vwork(rc: tuple[int, int, int]) -> int:
                t, r0, c0 = rc
                sub_bf = np.ascontiguousarray(emb_f32[t, r0 : r0 + 128, c0 : c0 + 128].transpose(2, 0, 1))
                return sum(
                    len(lpcodec.encode(np.ascontiguousarray(sub_bf[s_idx * 16 : (s_idx + 1) * 16]), tolerance=tol_v, nodata="nan", subchunk_shape=[1, 64, 64], dither=dmode, preserve_zero_in_lossy=False, num_threads=1))
                    for s_idx in range(8)
                )
            with ThreadPoolExecutor(max_workers=16) as pool:
                tot_b = sum(pool.map(_vwork, v_tasks))
            pts[f"{dtag}_{mult:.2f}sig_bpx"] = round(tot_b / land_px, 2)
    return pts


def compute_locked_rgb_bounds(ref_2020: np.ndarray) -> list[tuple[float, float]]:
    valid = np.isfinite(ref_2020[..., 0])
    bounds = []
    for ch in range(3):
        lo, hi = np.percentile(ref_2020[:, :, ch][valid], [2.0, 98.0])
        bounds.append((float(lo), float(hi)))
    return bounds


def apply_locked_rgb(emb_hwc: np.ndarray, bounds: list[tuple[float, float]]) -> np.ndarray:
    H, W, _ = emb_hwc.shape
    water = ~np.isfinite(emb_hwc[..., 0])
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    for ch in range(3):
        lo, hi = bounds[ch]
        rgb[:, :, ch] = np.clip((emb_hwc[:, :, ch] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    if np.any(water):
        rgb[water] = np.array([0.09, 0.22, 0.38], dtype=np.float32)
    return rgb


def select_diverse_crop_origin(ref_2020: np.ndarray, cdl_2020: np.ndarray, crop_sz: int = 128, want_water_frac: tuple[float, float] = (0.0, 1.0)) -> tuple[int, int]:
    H, W, _ = ref_2020.shape
    water = ~np.isfinite(ref_2020[..., 0])
    best_score = -1.0
    best_rc = (128, 128)
    for r0 in range(0, H - crop_sz + 1, 32):
        for c0 in range(0, W - crop_sz + 1, 32):
            wf = float(np.mean(water[r0 : r0 + crop_sz, c0 : c0 + crop_sz]))
            if not (want_water_frac[0] <= wf <= want_water_frac[1]):
                continue
            sub_v = ref_2020[r0 : r0 + crop_sz, c0 : c0 + crop_sz, :3][~water[r0 : r0 + crop_sz, c0 : c0 + crop_sz]]
            if len(sub_v) < 1000:
                continue
            n_cls = len(np.unique(cdl_2020[r0 : r0 + crop_sz, c0 : c0 + crop_sz]))
            score = float(np.std(sub_v)) * (1.0 + 0.08 * n_cls)
            if score > best_score:
                best_score = score
                best_rc = (r0, c0)
    return best_rc


def render_rgb_comparison_figure(
    wi_panels: list[tuple[str, str, np.ndarray]],
    ca_panels: list[tuple[str, str, np.ndarray]],
    wi_bounds: list[tuple[float, float]],
    ca_bounds: list[tuple[float, float]],
    wi_rc: tuple[int, int],
    ca_rc: tuple[int, int],
) -> None:
    fig = plt.figure(figsize=(14.4, 11.4), dpi=180)
    fig.suptitle(
        "TESSERA v2 First-Three-Channel False-Color RGB ([ch0, ch1, ch2]) Across Bitrates & Compression Methods\n"
        "(1.28 km × 1.28 km crops at 10 m resolution; locked ground-truth color scale; nearest-pixel rendering)",
        fontsize=11.0,
        fontweight="bold",
        y=0.982,
    )

    sections = [
        (
            f"(a) Continental Agricultural Mosaic — Wisconsin Driftless Area (2020, 100% Land, crop @ y={wi_rc[0]}..{wi_rc[0]+128}, x={wi_rc[1]}..{wi_rc[1]+128})",
            wi_panels,
            wi_bounds,
            wi_rc,
            0.525,
            0.915,
        ),
        (
            f"(b) Coastal & Estuarine Parcels — California Sacramento–San Joaquin Delta (2020, Estuarine Water in Dark Blue, crop @ y={ca_rc[0]}..{ca_rc[0]+128}, x={ca_rc[1]}..{ca_rc[1]+128})",
            ca_panels,
            ca_bounds,
            ca_rc,
            0.035,
            0.425,
        ),
    ]

    for sec_title, panels, bounds, (r0, c0), y_bot, y_top in sections:
        fig.text(0.02, y_top + 0.022, sec_title, fontsize=9.8, fontweight="bold", color="#0f172a")
        gs = fig.add_gridspec(
            2,
            5,
            left=0.018,
            right=0.988,
            bottom=y_bot,
            top=y_top,
            wspace=0.08,
            hspace=0.30,
        )
        for idx, (title_s, sub_s, arr_2020) in enumerate(panels):
            ax = fig.add_subplot(gs[idx // 5, idx % 5])
            crop = arr_2020[r0 : r0 + 128, c0 : c0 + 128, :3]
            ax.imshow(apply_locked_rgb(crop, bounds), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cbd5e1")
                sp.set_linewidth(0.8)
            ax.set_title(f"{title_s}\n{sub_s}", fontsize=7.4, pad=3.2, linespacing=1.18)

    IMG_RGB_CMP.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG_RGB_CMP, dpi=180)
    from svg_theme import save_light_and_dark_svg
    save_light_and_dark_svg(fig, IMG_RGB_CMP)
    plt.close(fig)
    print(f"Wrote {IMG_RGB_CMP} (+ light/dark SVGs)")


def render_overview_and_crossover_figures(data: dict[str, Any]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
    })

    wi = data["lpcodecd_sites"]["wi_driftless"]
    ca = data["lpcodecd_sites"]["ca_delta"]
    m_wi = wi["methods"]
    m_ca = ca["methods"]

    # 1. Overview 2x2 figure (`docs/images/tessera_v2_case_study.png`)
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.8), dpi=180)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.915, bottom=0.075, wspace=0.23, hspace=0.31)
    fig.suptitle(
        "TESSERA v2 Holistic Single-Array Zarr v3 Storage & LPCodec2 Compression (Wisconsin & California)",
        fontsize=11.2,
        fontweight="bold",
        y=0.972,
    )

    # Panel (a): Full 512x512 RGB [ch0..2] maps
    ax_a = axes[0, 0]
    ax_a.axis("off")
    sub_l = ax_a.inset_axes([0.0, 0.04, 0.48, 0.88])
    sub_r = ax_a.inset_axes([0.52, 0.04, 0.48, 0.88])

    zw20 = np.load(CACHE_DIR / "wi_driftless_2020_raw_and_emb.npz")
    w_emb = zw20["emb_large"].astype(np.float32)
    sub_l.imshow(bt.plot_rgb_helper(w_emb, zw20["cdl"] == 111) if hasattr(bt, "plot_rgb_helper") else apply_locked_rgb(w_emb, compute_locked_rgb_bounds(w_emb)), interpolation="nearest")
    for g in (128, 256, 384):
        sub_l.axhline(g - 0.5, color="#e2e8f0", lw=0.65, ls="--", alpha=0.65)
        sub_l.axvline(g - 0.5, color="#e2e8f0", lw=0.65, ls="--", alpha=0.65)
    sub_l.set_title("WI Driftless (100% Land, 0% Water)", fontsize=8.1, fontweight="bold")
    sub_l.set_xticks([0, 256, 511])
    sub_l.set_xticklabels(["0", "2.56", "5.12"], fontsize=7.0)
    sub_l.set_xlabel("Distance (km)")
    sub_l.set_yticks([0, 256, 511])
    sub_l.set_yticklabels(["0", "2.56", "5.12 km"], fontsize=7.0)

    zc20 = np.load(CACHE_DIR / "ca_delta_2020_raw_and_emb.npz")
    c_emb = zc20["emb_large"].astype(np.float32, copy=True)
    c_wat = zc20["cdl"] == 111
    c_emb[c_wat] = np.nan
    sub_r.imshow(apply_locked_rgb(c_emb, compute_locked_rgb_bounds(c_emb)), interpolation="nearest")
    for g in (128, 256, 384):
        sub_r.axhline(g - 0.5, color="#e2e8f0", lw=0.65, ls="--", alpha=0.65)
        sub_r.axvline(g - 0.5, color="#e2e8f0", lw=0.65, ls="--", alpha=0.65)
    for br in range(0, 512, 128):
        for bc in range(0, 512, 128):
            if float(c_wat[br : br + 128, bc : bc + 128].mean()) == 1.0:
                sub_r.add_patch(mpatches.Rectangle((bc - 0.5, br - 0.5), 128, 128, lw=1.6, ec="#38bdf8", fc="none"))
                sub_r.text(
                    bc + 64, br + 64, "Unwritten\nchunk (0 B)",
                    color="#f8fafc", fontsize=6.3, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#0f172a", ec="#38bdf8", alpha=0.86),
                )
    sub_r.set_title("CA Delta (31.9% Estuarine Water)", fontsize=8.1, fontweight="bold")
    sub_r.set_xticks([0, 256, 511])
    sub_r.set_xticklabels(["0", "2.56", "5.12"], fontsize=7.0)
    sub_r.set_xlabel("Distance (km)")
    sub_r.set_yticks([])
    ax_a.set_title("(a) First three embedding channels [ch0, ch1, ch2] (2020)", fontweight="bold", pad=8)

    # Panel (b): Storage size vs non-local similarity search Recall@10
    ax_b = axes[0, 1]
    ax_b.grid(True, ls="--", lw=0.55, alpha=0.35, color="#94a3b8")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    wi_dith_curve = [p for p in wi["rd_sweep_dith"] if p["land_bytes_per_px"] >= 18.0]
    ca_dith_curve = [p for p in ca["rd_sweep_dith"] if p["land_bytes_per_px"] >= 18.0]
    ax_b.plot(
        [p["land_bytes_per_px"] for p in wi_dith_curve],
        [p["recall_k128"] for p in wi_dith_curve],
        "-o", color="#1d4ed8", lw=2.2, ms=5.4, label="LPCodec2 (dithered, single f32) — WI",
    )
    ax_b.plot(
        [p["land_bytes_per_px"] for p in ca_dith_curve],
        [p["recall_k128"] for p in ca_dith_curve],
        "--o", color="#0284c7", lw=1.6, ms=4.8, mfc="white", mew=1.3, label="LPCodec2 (dithered, single f32) — CA",
    )
    # Historical LPCodec1 reference on WI
    lp1_wi_m = data["wi_driftless"]["methods"]
    lp1_wi_al = data["wi_driftless"]["key_aliases"]
    lp1_keys = ["LP1-MatchedRMSE-SubDith(0.015)", "LP1-MatchInt8-SubDith(0.025)", "LP1-0.5sig-SubDith", "LP1-1.0sig-SubDith", "LP1-1.5sig-SubDith"]
    lp1_pts = [lp1_wi_m[lp1_wi_al.get(k, k)] for k in lp1_keys]
    ax_b.plot(
        [p["land_bytes_per_px"] for p in lp1_pts],
        [p["prefixes"]["K128"]["recall_at_10"] for p in lp1_pts],
        ":s", color="#64748b", lw=1.35, ms=4.2, label="LPCodec1 v0.5.0 (historical) — WI",
    )

    # Key baseline markers on WI
    for mkey, lbl, col, mk in [
        ("LPD-Matryoshka-Graded", "LPCodec2 Matryoshka-Graded (WI)", "#059669", "P"),
        ("TESSERA-Int8+Scale-LPCodecD", "Int8+Scale + LPCodec2 lossless (WI)", "#7c3aed", "D"),
        ("dClimate-ADR031-v2-Zstd1", "dClimate ADR-031 v2 (int8+scale, Zstd1)", "#d97706", "^"),
        ("dClimate-v1.1-Int8+Scale", "dClimate v1.1 (int8+scale, Zstd3)", "#b45309", "v"),
        ("PreCast-BF16+B2Shf", "bfloat16 + Blosc2-Shuffle", "#dc2626", "X"),
    ]:
        src = m_wi[mkey] if mkey in m_wi else lp1_wi_m[mkey]
        ax_b.plot(
            [src["land_bytes_per_px"]],
            [src["prefixes"]["K128"]["recall_at_10"]],
            linestyle="None", marker=mk, ms=7.2, color=col, label=lbl,
        )
    ax_b.set_xlim(16, 175)
    ax_b.set_ylim(0.55, 1.015)
    ax_b.set_xlabel("Storage bytes / valid land pixel (512 B = raw float32)")
    ax_b.set_ylabel("Non-local cosine similarity search Recall@10 (K=128)")
    ax_b.set_title("(b) Archive Size vs. Similarity-Search Fidelity", fontweight="bold")
    ax_b.legend(loc="lower right", fontsize=6.8, framealpha=0.92)

    # Panel (c): Selective partial-read I/O (WI 100% land)
    ax_c = axes[1, 0]
    ax_c.grid(True, axis="x", ls="--", lw=0.55, alpha=0.35, color="#94a3b8")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    io_items = [
        ("dClimate v1.1\n(band-last Zstd3)", lp1_wi_m["dClimate-v1.1-Int8+Scale"]["k16_1yr_bytes"] / 1000.0, lp1_wi_m["dClimate-v1.1-Int8+Scale"]["roi64_k32_bytes"] / 1000.0),
        ("dClimate ADR-031 v2\n(sharded int8+scale)", lp1_wi_m["dClimate-ADR031-v2-Zstd1"]["k16_1yr_bytes"] / 1000.0, lp1_wi_m["dClimate-ADR031-v2-Zstd1"]["roi64_k32_bytes"] / 1000.0),
        ("bfloat16 + Blosc2\n(single array)", lp1_wi_m["PreCast-BF16+B2Shf"]["k16_1yr_bytes"] / 1000.0, lp1_wi_m["PreCast-BF16+B2Shf"]["roi64_k32_bytes"] / 1000.0),
        ("Int8+Scale +\nLPCodec2 lossless", m_wi["TESSERA-Int8+Scale-LPCodecD"]["k16_1yr_bytes"] / 1000.0, m_wi["TESSERA-Int8+Scale-LPCodecD"]["roi64_k32_bytes"] / 1000.0),
        ("LPCodec2 0.5σ\n(single float32)", m_wi["LPD-0.5sig-SubDith"]["k16_1yr_bytes"] / 1000.0, m_wi["LPD-0.5sig-SubDith"]["roi64_k32_bytes"] / 1000.0),
        ("LPCodec2 1.0σ\n(single float32)", m_wi["LPD-1.0sig-SubDith"]["k16_1yr_bytes"] / 1000.0, m_wi["LPD-1.0sig-SubDith"]["roi64_k32_bytes"] / 1000.0),
        ("Tessera-VQ p=512\n(0.95 B/px tile)", lp1_wi_m["Tessera-VQ-RVQ-p512"]["k16_1yr_bytes"] / 1000.0, lp1_wi_m["Tessera-VQ-RVQ-p512"]["roi64_k32_bytes"] / 1000.0),
    ]
    yp = np.arange(len(io_items))
    h_bar = 0.36
    b_k16 = [x[1] for x in io_items]
    b_roi = [x[2] for x in io_items]
    ax_c.barh(yp + h_bar / 2, b_k16, height=h_bar, color="#3b82f6", label="1-year full scene, K=16 prefix (kB)")
    ax_c.barh(yp - h_bar / 2, b_roi, height=h_bar, color="#10b981", label="64×64 parcel (640×640 m), K=32 prefix (kB)")
    ax_c.set_xscale("log")
    ax_c.set_yticks(yp)
    ax_c.set_yticklabels([x[0] for x in io_items], fontsize=7.3)
    ax_c.invert_yaxis()
    ax_c.set_xlim(15.0, 65000.0)
    for yi, (v1, v2) in enumerate(zip(b_k16, b_roi)):
        ax_c.text(v1 * 1.08, yi + h_bar / 2, f"{v1:,.0f} kB", va="center", fontsize=6.7, color="#1e3a8a")
        ax_c.text(v2 * 1.08, yi - h_bar / 2, f"{v2:,.1f} kB" if v2 < 100 else f"{v2:,.0f} kB", va="center", fontsize=6.7, color="#065f46")
    ax_c.set_xlabel("Bytes fetched from Zarr store (log scale, smaller is better)")
    ax_c.set_title("(c) Selective Matryoshka Prefix & Parcel Byte-Range I/O (WI 100% Land)", fontweight="bold")
    ax_c.legend(loc="lower right", fontsize=6.9, framealpha=0.92)

    # Panel (d): Subtractive dither vs undithered & VQ spatial integrity (Terrace % and Parcel Pooling Excess)
    ax_d = axes[1, 1]
    ax_d.grid(True, axis="y", ls="--", lw=0.55, alpha=0.35, color="#94a3b8")
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    sp_items = [
        ("Int8+Scale\n(dClimate)", m_wi["Int8+Scale-Ref"]["terracing_pct"], m_wi["Int8+Scale-Ref"]["parcel_excess_256"]),
        ("LPCodec2 0.5σ\nDithered", m_wi["LPD-0.5sig-SubDith"]["terracing_pct"], m_wi["LPD-0.5sig-SubDith"]["parcel_pooling_excess_vs_iid"]["M_256_511"]),
        ("LPCodec2 0.5σ\nUndithered", m_wi["LPD-0.5sig-Undith"]["terracing_pct"], m_wi["LPD-0.5sig-Undith"]["parcel_pooling_excess_vs_iid"]["M_256_511"]),
        ("LPCodec2 1.0σ\nDithered", m_wi["LPD-1.0sig-SubDith"]["terracing_pct"], m_wi["LPD-1.0sig-SubDith"]["parcel_pooling_excess_vs_iid"]["M_256_511"]),
        ("LPCodec2 1.0σ\nUndithered", m_wi["LPD-1.0sig-Undith"]["terracing_pct"], m_wi["LPD-1.0sig-Undith"]["parcel_pooling_excess_vs_iid"]["M_256_511"]),
        ("Tessera-VQ\n(p=512, 0.95 B)", data["wi_driftless"]["cross_revisit_and_spatial_stats"]["codecs"]["Tessera-VQ-RVQ-p512"]["terracing_pct"], lp1_wi_m["Tessera-VQ-RVQ-p512"]["parcel_pooling_excess_vs_iid"]["M_256_511"]),
    ]
    xp = np.arange(len(sp_items))
    w_b = 0.36
    terr_v = [x[1] for x in sp_items]
    exc_v = [x[2] for x in sp_items]
    ax_d.bar(xp - w_b / 2, terr_v, width=w_b, color="#f59e0b", label="Identical-neighbor plateau terracing (%)")
    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.bar(xp + w_b / 2, exc_v, width=w_b, color="#6366f1", alpha=0.88, label="256–511 px field-average error vs. 1/√M ideal (×)")
    ax_d2.axhline(1.0, color="#4338ca", ls=":", lw=1.1)
    ax_d.set_xticks(xp)
    ax_d.set_xticklabels([x[0] for x in sp_items], fontsize=7.1)
    ax_d.set_ylabel("Adjacent identical-pixel terracing (%)", color="#b45309")
    ax_d2.set_ylabel("Field-polygon pooling excess ratio (1.0× = ideal white error)", color="#4338ca")
    ax_d.set_ylim(0, 62)
    ax_d2.set_ylim(0, 10.5)
    for xi, (tv, ev) in enumerate(zip(terr_v, exc_v)):
        ax_d.text(xi - w_b / 2, tv + 1.1, f"{tv:.2f}%" if tv < 1 else f"{tv:.1f}%", ha="center", fontsize=6.4, color="#92400e")
        ax_d2.text(xi + w_b / 2, ev + 0.18, f"{ev:.2f}×", ha="center", fontsize=6.4, color="#3730a3")
    ax_d.set_title("(d) Spatial Plateau Terracing & Field-Averaging Error Integrity (WI)", fontweight="bold")
    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.7, framealpha=0.92)

    fig.savefig(IMG_OVERVIEW, dpi=180)
    from svg_theme import save_light_and_dark_svg
    save_light_and_dark_svg(fig, IMG_OVERVIEW)
    plt.close(fig)
    print(f"Wrote {IMG_OVERVIEW} (+ light/dark SVGs)")

    # 2. Crossover figure (`docs/images/tessera_vq_crossover.png`)
    xo_wi = data["vq_crossover"]["wi_driftless"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=180)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.82, bottom=0.14, wspace=0.22)
    fig.suptitle(
        "Rate–Distortion & Similarity-Search Crossover on TESSERA v2 (WI Driftless, 100% Land): LPCodec2 vs. Vector Quantization",
        fontsize=10.5,
        fontweight="bold",
        y=0.965,
    )

    curves_to_plot = [
        (wi["rd_sweep_dith"], "LPCodec2 (dithered, strict |e|≤τ, white error)", "#1d4ed8", "-", "o", 2.1),
        (wi["rd_sweep_undith"], "LPCodec2 (undithered, strict |e|≤τ)", "#0284c7", "--", "o", 1.65),
        (wi["pca_sweep_dith"], "Global PCA + LPCodec2 (dithered, L₂-rotated)", "#059669", "-", "P", 1.75),
        (wi["pca_sweep_undith"], "Global PCA + LPCodec2 (undithered, L₂-rotated)", "#10b981", ":", "P", 1.5),
        (xo_wi["rvq_multistage_sweep"], "Deep Multi-Stage RVQ (S=1..68, p=512)", "#e11d48", "--", "H", 1.65),
        (xo_wi["pq_subspace_sweep"], "FAISS Product Quantizer (M=2..64 subspaces)", "#db2777", "-.", "d", 1.5),
        (xo_wi["vq_2stage_tile_sweep"], "Tessera-VQ 2-Stage (p=512→32, k=20/256)", "#7c2d12", "-", "p", 1.7),
    ]

    handles_all, labels_all = [], []
    for pts, lbl, col, ls, mk, lw in curves_to_plot:
        s_pts = sorted(pts, key=lambda d: d["land_bytes_per_px"])
        xs = [p["land_bytes_per_px"] for p in s_pts]
        y_rmse = [p["rmse"] for p in s_pts]
        y_r10 = [p.get("recall_k128", p.get("k128_recall_at_10", 0.0)) for p in s_pts]
        mfc = "white" if "undithered" in lbl else col
        (ln,) = ax1.plot(xs, y_rmse, ls=ls, marker=mk, ms=4.2, mfc=mfc, color=col, lw=lw, label=lbl)
        ax2.plot(xs, y_r10, ls=ls, marker=mk, ms=4.2, mfc=mfc, color=col, lw=lw, label=lbl)
        handles_all.append(ln)
        labels_all.append(lbl)

    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xlim(0.7, 95.0)
        ax.grid(True, which="both", ls=":", lw=0.55, alpha=0.45, color="#94a3b8")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
        ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64 B/px"])
        ax.set_xlabel("Storage bytes / valid land pixel (log scale; 16 B/px = 1 bit/element)")

    ax1.set_yscale("log")
    ax1.set_ylim(0.006, 0.70)
    ax1.axhline(wi["sigma_obs"], color="#475569", ls=":", lw=1.0)
    ax1.text(0.82, wi["sigma_obs"] * 1.07, "1.0σ revisit noise", fontsize=7.0, color="#334155")
    ax1.set_ylabel("Empirical 128-D RMSE vs. float32 ground truth (log scale)")
    ax1.set_title("(a) Rate vs. Empirical 128-D RMSE", fontweight="bold")

    ax2.set_ylim(0.0, 1.02)
    ax2.set_ylabel("Non-local cosine similarity search Recall@10 (K=128)")
    ax2.set_title("(b) Rate vs. Non-Local Similarity Search Recall@10", fontweight="bold")

    fig.legend(
        handles_all,
        labels_all,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.915),
        ncol=4,
        fontsize=7.0,
        framealpha=0.93,
    )
    fig.savefig(IMG_CROSSOVER, dpi=180)
    save_light_and_dark_svg(fig, IMG_CROSSOVER)
    plt.close(fig)
    print(f"Wrote {IMG_CROSSOVER} (+ light/dark SVGs)")


def main() -> None:
    t0 = time.perf_counter()
    data = json.loads(JSON_PATH.read_text())

    site_configs = [
        ("wi_driftless", False, {1, 5, 24, 28, 36, 37}, {121, 141, 142, 143, 176, 190}),
        ("ca_delta", True, {1, 21, 24, 33, 36, 37, 54, 61, 205}, {69, 75, 76, 121, 190, 195}),
    ]

    lpcodecd_sites: dict[str, Any] = {}
    rgb_recons_by_site: dict[str, dict[str, tuple[float, float, float, float, np.ndarray]]] = {}
    site_meta_rgb: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for prefix, mask_w, ann_c, per_c in site_configs:
        print(f"\n=== Evaluating formally verified LPCodecD on {prefix} ===")
        emb_4d, cdl_3d, _odd20, _even20, sigma_obs = load_4d_site(prefix, mask_w)
        pre = bt.prepare_benchmark_ground_truth(emb_4d, cdl_3d, annual_crops=ann_c, perennials=per_c)
        land_px = int(np.sum(np.isfinite(emb_4d[..., 0])))
        raw_b = emb_4d.nbytes

        e_025 = round(0.25 * sigma_obs, 4)
        e_050 = round(0.50 * sigma_obs, 4)
        e_100 = round(1.00 * sigma_obs, 4)
        e_150 = round(1.50 * sigma_obs, 4)
        graded = (
            round(0.32 * sigma_obs, 4),
            round(0.45 * sigma_obs, 4),
            round(0.60 * sigma_obs, 4),
            round(0.85 * sigma_obs, 4),
        )

        methods_out: dict[str, Any] = {}
        recons_2020: dict[str, tuple[float, float, float, float, np.ndarray]] = {}
        site_meta_rgb[prefix] = (emb_4d[1], cdl_3d[1])

        def reg(mname: str, tot_b: int, rec_4d: np.ndarray, meta: dict[str, Any], keep_2020: bool = False) -> dict[str, Any]:
            m = bt.evaluate_downstream_tasks(emb_4d, rec_4d, cdl_3d, pre)
            terr, ac1 = spatial_terracing_and_ac1(rec_4d[1], emb_4d[1])
            bpx = tot_b / land_px
            entry = {
                "compressed_bytes": int(tot_b),
                "land_bytes_per_px": round(bpx, 2),
                "land_ratio_vs_f32": round(512.0 / bpx, 2),
                "terracing_pct": round(terr, 4),
                "spatial_err_ac1": round(ac1, 4),
                **meta,
                **m,
            }
            methods_out[mname] = entry
            if keep_2020:
                recons_2020[mname] = (
                    bpx,
                    m["rmse"],
                    m["prefixes"]["K128"]["recall_at_10"],
                    terr,
                    rec_4d[1].copy(),
                )
            print(
                f"  {mname:30s}: {bpx:6.2f} B/px ({512.0/bpx:5.2f}x) | RMSE={m['rmse']:.4f} | "
                f"R@10={m['prefixes']['K16']['recall_at_10']:.3f}/{m['prefixes']['K128']['recall_at_10']:.3f} | "
                f"Terr={terr:6.3f}% | AC1={ac1:+.4f}"
            )
            return entry

        # Ground truth & dClimate int8+scale reconstruction for RGB figure
        recons_2020["FP32-GroundTruth"] = (512.0, 0.0, 1.0, 0.0, emb_4d[1].copy())
        tb_dclim, rec_dclim, _ = bt.encode_chunked_4d_baseline(emb_4d, "dclimate_v2_adr031_zstd1")
        terr_dc, _ = spatial_terracing_and_ac1(rec_dclim[1], emb_4d[1])
        m_dc = bt.evaluate_downstream_tasks(emb_4d, rec_dclim, cdl_3d, pre)
        methods_out["Int8+Scale-Ref"] = {
            "terracing_pct": round(terr_dc, 4),
            "parcel_excess_256": m_dc["parcel_pooling_excess_vs_iid"]["M_256_511"],
        }
        recons_2020["dClimate-ADR031-v2"] = (
            tb_dclim / land_px,
            m_dc["rmse"],
            m_dc["prefixes"]["K128"]["recall_at_10"],
            terr_dc,
            rec_dclim[1].copy(),
        )

        # Verified LPCodecD lossless & int8+scale lossless
        tb_ll, rec_ll, meta_ll = bt.encode_chunked_4d_baseline(emb_4d, "fp32_lossless_lp1")
        reg("FP32-Lossless-LPCodecD", tb_ll, rec_ll, meta_ll)
        tb_i8, rec_i8, meta_i8 = bt.encode_chunked_4d_baseline(emb_4d, "tessera_int8_lp1_lossless")
        reg("TESSERA-Int8+Scale-LPCodecD", tb_i8, rec_i8, meta_i8)

        # Core single-array float32 LPCodecD modes
        for mname, emax, dith, tchk, keep in [
            ("LPD-MatchedRMSE-SubDith", 0.015, "auto", 1, False),
            ("LPD-0.025-SubDith", 0.025, "auto", 1, False),
            ("LPD-0.25sig-SubDith", e_025, "auto", 1, False),
            ("LPD-0.5sig-Undith", e_050, "none", 1, False),
            ("LPD-0.5sig-SubDith", e_050, "auto", 1, True),
            ("LPD-0.5sig-4DTemp", e_050, "auto", 3, False),
            ("LPD-1.0sig-Undith", e_100, "none", 1, True),
            ("LPD-1.0sig-SubDith", e_100, "auto", 1, True),
            ("LPD-1.5sig-Undith", e_150, "none", 1, False),
            ("LPD-1.5sig-SubDith", e_150, "auto", 1, False),
        ]:
            if mname == "LPD-0.5sig-SubDith" or tchk != 1:
                z_arr, _st, sb, rec, meta = bt.build_holistic_lpcodec_zarr(emb_4d, e_max=emax, dither=dith, temporal_chunk=tchk)
            else:
                z_arr = None
                sb, rec, meta = fast_holistic_chunks_4d(emb_4d, e_max=emax, dither=dith)
            reg(mname, sb, rec, meta, keep_2020=keep)
            if mname == "LPD-0.5sig-SubDith":
                assert z_arr is not None
                for odt, sfx in (("bfloat16", "BF16-Stoch"), ("float16", "F16-Stoch")):
                    vw = zarr_view(z_arr, out_dtype=odt, rounding=Rounding.stochastic(777), saturate_overflow=True)
                    arr_n = vw[:]
                    rec_n = np.ascontiguousarray(arr_n.astype(np.float32).transpose(0, 2, 3, 1))
                    reg(f"LPD-0.5sig->{sfx}", sb, rec_n, {**meta, "reader_out_dtype": odt, "decoded_ram_mib": round(arr_n.nbytes / 1024**2, 1)})
                n_tiles = 0
                pk_b = 0
                t_s0 = time.perf_counter()
                for tl in iter_zarr_subchunks(z_arr, selection=(slice(1, 2), slice(0, 16), slice(None), slice(None)), out_dtype="bfloat16"):
                    n_tiles += 1
                    pk_b = max(pk_b, tl.data.nbytes)
                methods_out["streaming_k16_bf16"] = {
                    "streamed_tiles": n_tiles,
                    "peak_tile_buffer_bytes": pk_b,
                    "elapsed_s": round(time.perf_counter() - t_s0, 4),
                }

        gb_d, grec_d, gmeta_d = eval_matryoshka_lpcodecd(emb_4d, graded, dither="auto")
        reg("LPD-Matryoshka-Graded", gb_d, grec_d, {**gmeta_d, "tier_emax": list(graded)}, keep_2020=True)
        gb_u, grec_u, gmeta_u = eval_matryoshka_lpcodecd(emb_4d, graded, dither="none")
        reg("LPD-Matryoshka-Graded-Undith", gb_u, grec_u, {**gmeta_u, "tier_emax": list(graded)})

        # Modular ArrayToArray KLT / PCA + LPCodecD
        kb_d, krec_d, kmeta_d = eval_store_pca_lpcodecd(emb_4d, e_max=e_050, dither="auto", matryoshka_blocks=True)
        reg("Matryoshka-BlockKLT+LPD-0.5sig", kb_d, krec_d, kmeta_d)
        pb_d, prec_d, pmeta_d = eval_store_pca_lpcodecd(emb_4d, e_max=e_050, dither="auto", matryoshka_blocks=False)
        reg("GlobalPCA+LPD-0.5sig-SubDith", pb_d, prec_d, pmeta_d)

        # Full RD sweeps (dithered, undithered, and GlobalPCA + LPCodecD)
        rd_dith = []
        rd_undith = []
        sweep_emax = sorted({0.015, 0.025, e_025, e_050, 0.070, e_100, e_150, 0.22, 0.32, 0.45, 0.65, 0.95, 1.35})
        for em in sweep_emax:
            for dmode, bucket in (("auto", rd_dith), ("none", rd_undith)):
                sb_s, rec_s, _ = fast_holistic_chunks_4d(emb_4d, e_max=em, dither=dmode)
                ms = fast_rmse_and_recall(emb_4d, rec_s, pre)
                terr_s, ac1_s = spatial_terracing_and_ac1(rec_s[1], emb_4d[1])
                bpx_s = sb_s / land_px
                bucket.append({
                    "e_max": round(em, 4),
                    "land_bytes_per_px": round(bpx_s, 2),
                    "rmse": round(ms["rmse"], 4),
                    "max_abs_err": round(ms["max_abs_err"], 4),
                    "recall_k16": round(ms["recall_k16"], 4),
                    "recall_k128": round(ms["recall_k128"], 4),
                    "terracing_pct": round(terr_s, 3),
                    "spatial_err_ac1": round(ac1_s, 4),
                })
                if dmode == "none" and abs(em - 0.32) < 1e-6:
                    recons_2020["LPD-Coarse-Undith"] = (bpx_s, ms["rmse"], ms["recall_k128"], terr_s, rec_s[1].copy())

        pca_dith = []
        pca_undith = []
        for em in (0.025, e_050, e_100, 0.22, 0.32, 0.45, 0.70):
            for dmode, bucket in (("auto", pca_dith), ("none", pca_undith)):
                pb_s, prec_s, _ = eval_store_pca_lpcodecd(emb_4d, e_max=em, dither=dmode, matryoshka_blocks=False)
                ms = fast_rmse_and_recall(emb_4d, prec_s, pre)
                terr_s, ac1_s = spatial_terracing_and_ac1(prec_s[1], emb_4d[1])
                bpx_s = pb_s / land_px
                bucket.append({
                    "e_max": round(em, 4),
                    "land_bytes_per_px": round(bpx_s, 2),
                    "rmse": round(ms["rmse"], 4),
                    "max_abs_err": round(ms["max_abs_err"], 4),
                    "recall_k128": round(ms["recall_k128"], 4),
                    "terracing_pct": round(terr_s, 3),
                    "spatial_err_ac1": round(ac1_s, 4),
                })
                if dmode == "none" and abs(em - 0.22) < 1e-6:
                    recons_2020["GlobalPCA+LPD-LowRate"] = (bpx_s, ms["rmse"], ms["recall_k128"], terr_s, prec_s[1].copy())

        # Matryoshka K=16 prefix-only storage bytes & K=16 Recall@10
        k16_only = []
        for em in (e_050, e_100, 0.22):
            tot_k16 = 0
            T, H, W, _ = emb_4d.shape
            water = ~np.isfinite(emb_4d[..., 0])
            rec_k16 = np.zeros_like(emb_4d)
            rec_k16[water] = np.nan
            for t in range(T):
                for r0 in range(0, H, 128):
                    for c0 in range(0, W, 128):
                        w_sub = water[t, r0 : r0 + 128, c0 : c0 + 128]
                        if np.all(w_sub):
                            continue
                        blk = np.ascontiguousarray(emb_4d[t, r0 : r0 + 128, c0 : c0 + 128, :16].transpose(2, 0, 1))
                        eb = lpcodec.encode(blk, tolerance=lpcodec.Tolerance.absolute(float(em)), nodata="nan", subchunk_shape=[1, 64, 64], dither="auto", preserve_zero_in_lossy=False)
                        tot_k16 += len(eb)
                        rec_k16[t, r0 : r0 + 128, c0 : c0 + 128, :16] = lpcodec.decode(eb).transpose(1, 2, 0)
            mk = fast_rmse_and_recall(emb_4d, rec_k16, pre)
            k16_only.append({
                "e_max": round(em, 4),
                "land_bytes_per_px": round(tot_k16 / land_px, 2),
                "k16_recall_at_10": round(mk["recall_k16"], 4),
            })

        # Tessera-VQ reconstructions for RGB visual comparison (p=128 and p=512)
        for vq_p in (128, 512):
            vb, vrec, _ = bt.eval_tessera_vq_rvq(emb_4d[1:2], tile_p=vq_p, k1=20, k2=256, seed=42)
            # Use full 3-year metrics already recorded in data
            orig_m = (data["wi_driftless"]["methods"] if prefix == "wi_driftless" else data["methods"])[f"Tessera-VQ-RVQ-p{vq_p}"]
            terr_vq, _ = spatial_terracing_and_ac1(vrec[0], emb_4d[1])
            recons_2020[f"Tessera-VQ-p{vq_p}"] = (
                orig_m["land_bytes_per_px"],
                orig_m["rmse"],
                orig_m["prefixes"]["K128"]["recall_at_10"],
                terr_vq,
                vrec[0].copy(),
            )

        # Recompression from published int8 + scale
        recomp = {
            "0.5sig_pz_false": eval_recompress_from_int8(emb_4d, pre, cdl_3d, e_050, preserve_zero=False),
            "0.5sig_pz_true": eval_recompress_from_int8(emb_4d, pre, cdl_3d, e_050, preserve_zero=True),
            "1.0sig_pz_false": eval_recompress_from_int8(emb_4d, pre, cdl_3d, e_100, preserve_zero=False),
        }

        # Crossover intersections against cached VQ curves
        xo_src = data["vq_crossover"][prefix]
        crossovers = {}
        for fam_k in ("vq_2stage_tile_sweep", "pq_subspace_sweep", "rvq_multistage_sweep"):
            crossovers[fam_k] = {
                "dith_rmse": bt.interpolate_lograte_crossover(rd_dith, xo_src[fam_k], "rmse"),
                "undith_rmse": bt.interpolate_lograte_crossover(rd_undith, xo_src[fam_k], "rmse"),
                "dith_r10": bt.interpolate_lograte_crossover(rd_dith, xo_src[fam_k], "recall_k128"),
                "undith_r10": bt.interpolate_lograte_crossover(rd_undith, xo_src[fam_k], "recall_k128"),
                "pca_dith_rmse": bt.interpolate_lograte_crossover(pca_dith, xo_src[fam_k], "rmse"),
                "pca_undith_rmse": bt.interpolate_lograte_crossover(pca_undith, xo_src[fam_k], "rmse"),
            }

        lpcodecd_sites[prefix] = {
            "sigma_obs": round(sigma_obs, 4),
            "raw_bytes": raw_b,
            "land_pixels": land_px,
            "methods": methods_out,
            "rd_sweep_dith": rd_dith,
            "rd_sweep_undith": rd_undith,
            "pca_sweep_dith": pca_dith,
            "pca_sweep_undith": pca_undith,
            "k16_prefix_only": k16_only,
            "recompress_from_int8": recomp,
            "crossovers": crossovers,
        }
        rgb_recons_by_site[prefix] = recons_2020

    print("\n=== Evaluating Cambridge UK 2023 & TESSERA v1.1 LPCodecD ===")
    lpcodecd_cambridge = eval_cambridge_lpcodecd()
    lpcodecd_v11 = {
        "wi_driftless": eval_v11_lpcodecd("wi_driftless"),
        "ca_delta": eval_v11_lpcodecd("ca_delta"),
    }
    print("Cambridge UK LPCodecD:", lpcodecd_cambridge)
    print("TESSERA v1.1 LPCodecD:", lpcodecd_v11)

    data["lpcodecd_version"] = "LPCodecD Revision-0 (crates/lpcodec v0.6.0, 4,105 Verus items)"
    data["lpcodecd_sites"] = lpcodecd_sites
    data["lpcodecd_cambridge_2023"] = lpcodecd_cambridge
    data["lpcodecd_v11"] = lpcodecd_v11
    JSON_PATH.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Updated {JSON_PATH} in {time.perf_counter() - t0:.1f}s")

    # Build RGB visual comparison panels (10 methods/bitrates per site)
    panel_order = [
        ("FP32-GroundTruth", "FP32 Ground Truth"),
        ("dClimate-ADR031-v2", "dClimate ADR-031 v2 (int8+scale)"),
        ("LPD-0.5sig-SubDith", "LPCodec2 0.5σ (Dithered)"),
        ("LPD-Matryoshka-Graded", "LPCodec2 Matryoshka (Dithered)"),
        ("LPD-1.0sig-SubDith", "LPCodec2 1.0σ (Dithered)"),
        ("LPD-1.0sig-Undith", "LPCodec2 1.0σ (Undithered)"),
        ("LPD-Coarse-Undith", "LPCodec2 Coarse (e=0.32, Undith)"),
        ("GlobalPCA+LPD-LowRate", "Global PCA + LPCodec2 (Undith)"),
        ("Tessera-VQ-p128", "Tessera-VQ (p=128, k=20/256)"),
        ("Tessera-VQ-p512", "Tessera-VQ (p=512, k=20/256)"),
    ]

    wi_ref, wi_cdl = site_meta_rgb["wi_driftless"]
    ca_ref, ca_cdl = site_meta_rgb["ca_delta"]
    wi_rc = select_diverse_crop_origin(wi_ref, wi_cdl, crop_sz=128, want_water_frac=(0.0, 0.01))
    ca_rc = select_diverse_crop_origin(ca_ref, ca_cdl, crop_sz=128, want_water_frac=(0.15, 0.40))
    wi_bounds = compute_locked_rgb_bounds(wi_ref)
    ca_bounds = compute_locked_rgb_bounds(ca_ref)

    def fmt_sub(bpx: float, rmse: float, r10: float, terr: float, is_gt: bool = False) -> str:
        bpe = bpx / 16.0
        if is_gt:
            return f"512 B/px (32.0 b/el) · RMSE 0 · R@10 1.00"
        t_s = f"{terr:.2f}%" if terr < 1.0 else f"{terr:.1f}%"
        return f"{bpx:.1f} B/px ({bpe:.2f} b/el) · RMSE {rmse:.3f}\nR@10 {r10:.2f} · Terrace {t_s}"

    wi_panels = [
        (lbl, fmt_sub(*rgb_recons_by_site["wi_driftless"][k][:4], is_gt=(k == "FP32-GroundTruth")), rgb_recons_by_site["wi_driftless"][k][4])
        for k, lbl in panel_order
    ]
    ca_panels = [
        (lbl, fmt_sub(*rgb_recons_by_site["ca_delta"][k][:4], is_gt=(k == "FP32-GroundTruth")), rgb_recons_by_site["ca_delta"][k][4])
        for k, lbl in panel_order
    ]

    render_rgb_comparison_figure(wi_panels, ca_panels, wi_bounds, ca_bounds, wi_rc, ca_rc)
    render_overview_and_crossover_figures(data)


if __name__ == "__main__":
    main()
