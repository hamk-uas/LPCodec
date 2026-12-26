#!/usr/bin/env python3
"""Evaluate formally verified LPCodecD (`crates/lpcodec` v0.6.0) across all TESSERA v2 & v1.1
study cubes, update `docs/experiments/tessera_v2_case_study.json`, and render:
  1. `docs/images/tessera_v2_rgb_comparison.png` (false-color RGB [ch0, ch1, ch2] visual comparison
     across bitrates and compression methods on WI Driftless & CA Delta using a locked ground-truth stretch)
  2. `docs/images/tessera_v2_case_study.png` (holistic overview, selective I/O & error statistics)
  3. `docs/images/tessera_vq_crossover.png` (LPCodecD vs. Tessera-VQ, FAISS PQ, and deep RVQ crossover)
"""

from __future__ import annotations

import argparse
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
    dither: str = "auto",
    matryoshka_blocks: bool = False,
    r_comp: int = 128,
    basis_emax: float = 1e-3,
) -> tuple[int, np.ndarray, dict[str, Any]]:
    """Composable Zarr v3 Group Chunk-Local PCA (`T_pca = 1` year, `S_pca = 128` px = 1.28x1.28 km)
    selected out-of-sample on the European Bavaria & Garda/Alps 4x1024x1024 search cubes.

    Projects scores against the exact right-pseudoinverse `pinv(Q_dec)` of the decoded basis so
    full-rank (`r_comp = 128`) subtractively dithered mode achieves zero basis-quantization drift
    and `1.00x` white spatial field averaging.
    """
    T, H, W, D = emb_4d.shape
    water = ~np.isfinite(emb_4d[..., 0])
    recon = np.full_like(emb_4d, np.nan, dtype=np.float32)
    tol_score = lpcodec.Tolerance.absolute(float(e_max))
    tol_basis = lpcodec.Tolerance.absolute(float(basis_emax))

    tasks = [
        (t, r0, min(r0 + 128, H), c0, min(c0 + 128, W))
        for t in range(T)
        for r0 in range(0, H, 128)
        for c0 in range(0, W, 128)
        if not np.all(water[t, r0 : min(r0 + 128, H), c0 : min(c0 + 128, W)])
    ]

    def _encode_chunk_pca(item: tuple[int, int, int, int, int]):
        t, r0, r1, c0, c1 = item
        patch = emb_4d[t, r0:r1, c0:c1, :]  # (hc, wc, 128)
        w_sub = water[t, r0:r1, c0:c1]
        pts = patch[~w_sub].astype(np.float64)
        mean_v = pts.mean(axis=0).astype(np.float32)
        mean_enc = lpcodec.encode(mean_v, num_threads=1)
        mean_b = len(mean_enc)
        mean_dec = lpcodec.decode(mean_enc, num_threads=1).astype(np.float64)
        centered = pts - mean_dec

        if len(centered) >= 2:
            if matryoshka_blocks:
                Q = np.zeros((D, D), dtype=np.float32)
                for a, b in ((0, 16), (16, 32), (32, 64), (64, 128)):
                    cov = (centered[:, a:b].T @ centered[:, a:b]) / (len(centered) - 1)
                    eigvals, eigvecs = np.linalg.eigh(cov)
                    Q[a:b, a:b] = eigvecs[:, np.argsort(eigvals)[::-1]].astype(np.float32)
            else:
                cov = (centered.T @ centered) / (len(centered) - 1)
                eigvals, eigvecs = np.linalg.eigh(cov)
                Q = eigvecs[:, np.argsort(eigvals)[::-1]].astype(np.float32)
        else:
            Q = np.eye(D, dtype=np.float32)

        r_cap = D if matryoshka_blocks else min(int(r_comp), D)
        if matryoshka_blocks:
            Q_dec = np.zeros((D, D), dtype=np.float32)
            shell_basis_b = []
            for a, b in ((0, 16), (16, 32), (32, 64), (64, 128)):
                blk_q = np.ascontiguousarray(Q[a:b, a:b].T)
                qe = lpcodec.encode(blk_q, tolerance=tol_basis, dither="none", num_threads=1)
                shell_basis_b.append(len(qe))
                Q_dec[a:b, a:b] = lpcodec.decode(qe, num_threads=1)
            basis_b = sum(shell_basis_b)
            basis_k16_b = shell_basis_b[0] + mean_b
            basis_k32_b = shell_basis_b[0] + shell_basis_b[1] + mean_b
            r_act = D
            Q_pinv = np.linalg.pinv(Q_dec.astype(np.float64), rcond=1e-4)
        else:
            Q_rows = np.ascontiguousarray(Q[:, :r_cap].T)  # (r_cap, 128)
            qe = lpcodec.encode(Q_rows, tolerance=tol_basis, dither="none", preserve_zero_in_lossy=True, num_threads=1)
            Q_dec = lpcodec.decode(qe, num_threads=1)
            Q_pinv = np.linalg.pinv(Q_dec.astype(np.float64), rcond=1e-4)
            basis_b = len(qe)
            r_act = r_cap

            if dither == "none":
                proj_pts = centered @ Q_pinv
                abs_mx = np.max(np.abs(proj_pts), axis=0) if proj_pts.shape[0] > 0 else np.zeros((r_cap,))
                nz = np.where(abs_mx >= e_max)[0]
                r_act = int(nz[-1] + 1) if len(nz) > 0 else 0
                if r_act == 0:
                    rec_patch = np.where(w_sub[..., None], np.nan, mean_dec).astype(np.float32)
                    k16_b = mean_b if t == 1 else 0
                    roi_b = mean_b if (t == 1 and r0 == 128 and c0 == 128) else 0
                    return t, r0, r1, c0, c1, 0, mean_b, 0, k16_b, roi_b, rec_patch
                if r_act < r_cap:
                    Q_pruned = Q_rows.copy()
                    Q_pruned[r_act:, :] = 0.0
                    qe = lpcodec.encode(
                        Q_pruned, tolerance=tol_basis, dither="none", preserve_zero_in_lossy=True, num_threads=1
                    )
                    basis_b = len(qe)
                    Q_dec = lpcodec.decode(qe, num_threads=1)[:r_act]
                    Q_pinv = np.linalg.pinv(Q_dec.astype(np.float64), rcond=1e-4)
            basis_k16_b = basis_b + mean_b
            basis_k32_b = basis_b + mean_b

        clean = np.where(w_sub[..., None], 0.0, patch.astype(np.float64) - mean_dec)
        rot = (clean @ Q_pinv).astype(np.float32)
        rot[w_sub] = np.nan
        rot_bf = np.ascontiguousarray(rot.transpose(2, 0, 1))  # (r_act, hc, wc)

        score_b = 0
        k16_score_b = 0
        roi_score_b = 0
        dec_bf = np.full((r_act, r1 - r0, c1 - c0), np.nan, dtype=np.float32)
        n_s = (r_act + 15) // 16
        for s_idx in range(n_s):
            b0 = s_idx * 16
            b1 = min(b0 + 16, r_act)
            blk = np.ascontiguousarray(rot_bf[b0:b1])[None, ...]
            eb = lpcodec.encode(
                blk,
                tolerance=tol_score,
                nodata="nan",
                subchunk_shape=[1, 1, min(64, r1 - r0), min(64, c1 - c0)],
                dither=dither,
                num_threads=1,
            )
            score_b += len(eb)
            dec_bf[b0:b1] = lpcodec.decode(eb, num_threads=1)[0]
            if t == 1 and (not matryoshka_blocks or s_idx == 0):
                k16_score_b += len(eb)
            if t == 1 and r0 == 128 and c0 == 128 and (not matryoshka_blocks or s_idx < 2):
                pdir = lpcodec.parse_chunk_directory(eb)
                plan = lpcodec.plan_box_partial_decode(
                    pdir, [0, 0, 0, 0], [1, b1 - b0, min(64, r1 - r0), min(64, c1 - c0)]
                )
                roi_score_b += sum(ln for _, ln in plan.tile_byte_ranges) + 128

        dec_clean = np.where(np.isfinite(dec_bf), dec_bf, 0.0)
        rec_patch = (dec_clean.transpose(1, 2, 0).astype(np.float64) @ Q_dec.astype(np.float64) + mean_dec).astype(np.float32)
        rec_patch[w_sub] = np.nan
        k16_tot_c = (k16_score_b + basis_k16_b) if t == 1 else 0
        roi_tot_c = (roi_score_b + basis_k32_b) if (t == 1 and r0 == 128 and c0 == 128) else 0
        return t, r0, r1, c0, c1, score_b, basis_b + mean_b, r_act, k16_tot_c, roi_tot_c, rec_patch

    tot_score_b = 0
    tot_basis_b = 0
    k16_tot = 0
    roi_tot = 0
    r_acts = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for t, r0, r1, c0, c1, sb, bb, ra, k16_c, roi_c, rec_p in pool.map(_encode_chunk_pca, tasks):
            tot_score_b += sb
            tot_basis_b += bb
            k16_tot += k16_c
            roi_tot += roi_c
            r_acts.append(ra)
            recon[t, r0:r1, c0:c1] = rec_p

    total_b = tot_score_b + tot_basis_b
    return total_b, recon, {
        "arrays": 3,
        "pca_locality": [1, 128, 128],
        "basis_bytes": tot_basis_b,
        "mean_r_active": round(float(np.mean(r_acts)), 1) if r_acts else 0.0,
        "k16_1yr_bytes": k16_tot,
        "roi64_k32_bytes": roi_tot,
    }


def fast_holistic_chunks_4d(
    emb_4d: np.ndarray,
    *,
    e_max: float,
    dither: str = "auto",
    k_prefix: int = 128,
) -> tuple[int, np.ndarray, dict[str, Any]]:
    """Parallel exact chunk encoder/decoder matching [1, 16, 128, 128] Zarr chunks with [1, 1, 64, 64] sub-chunks."""
    T, H, W, D = emb_4d.shape
    k_cap = min(int(k_prefix), D)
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
        w_sub = water[t, r0 : r0 + 128, c0 : c0 + 128]
        sub_bf = np.ascontiguousarray(emb_4d[t, r0 : r0 + 128, c0 : c0 + 128, :k_cap].transpose(2, 0, 1))
        rec_bf = np.zeros((D, 128, 128), dtype=np.float32)
        rec_bf[:, w_sub] = np.nan
        b_sum = 0
        k16_b = 0
        roi_b = 0
        n_s = (k_cap + 15) // 16
        for s_idx in range(n_s):
            b0 = s_idx * 16
            b1 = min(b0 + 16, k_cap)
            blk = np.ascontiguousarray(sub_bf[b0:b1])[None, ...]
            eb = lpcodec.encode(
                blk,
                tolerance=tol,
                nodata="nan",
                subchunk_shape=[1, 1, 64, 64],
                dither=dither,
                num_threads=1,
            )
            b_sum += len(eb)
            rec_bf[b0:b1] = lpcodec.decode(eb, num_threads=1)[0]
            if t == 1 and s_idx == 0:
                k16_b += len(eb)
            if t == 1 and r0 == 128 and c0 == 128 and s_idx < 2:
                plan = lpcodec.plan_box_partial_decode(
                    lpcodec.parse_chunk_directory(eb), [0, 0, 0, 0], [1, b1 - b0, 64, 64]
                )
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
    from svg_theme import save_light_and_dark_png

    sections = [
        (
            "tessera_v2_rgb_comparison_a_wi.png",
            f"(a) Continental Agricultural Mosaic — Wisconsin Driftless Area (2020, 100% Land, crop @ y={wi_rc[0]}..{wi_rc[0]+128}, x={wi_rc[1]}..{wi_rc[1]+128})",
            wi_panels,
            wi_bounds,
            wi_rc,
            0.505,
            0.865,
        ),
        (
            "tessera_v2_rgb_comparison_b_ca.png",
            f"(b) Coastal & Estuarine Parcels — California Sacramento–San Joaquin Delta (2020, Estuarine Water in Dark Blue, crop @ y={ca_rc[0]}..{ca_rc[0]+128}, x={ca_rc[1]}..{ca_rc[1]+128})",
            ca_panels,
            ca_bounds,
            ca_rc,
            0.030,
            0.390,
        ),
    ]

    # Standalone split sections (a = WI, b = CA) for zoom-free Markdown reading (light + dark PNGs & SVGs)
    IMG_RGB_CMP.parent.mkdir(parents=True, exist_ok=True)
    for stem, sec_title, panels, bounds, (r0, c0), _yb, _yt in sections:
        fp = plt.figure(figsize=(12.2, 6.5), dpi=180)
        fp.suptitle(
            f"{sec_title}\n(1.28 km × 1.28 km crop at 10 m resolution; locked ground-truth color scale; nearest-pixel rendering)",
            fontsize=9.6,
            fontweight="bold",
            y=0.975,
        )
        gs = fp.add_gridspec(2, 5, left=0.015, right=0.988, bottom=0.02, top=0.805, wspace=0.08, hspace=0.38)
        for idx, (title_s, sub_s, arr_2020) in enumerate(panels):
            ax = fp.add_subplot(gs[idx // 5, idx % 5])
            crop = arr_2020[r0 : r0 + 128, c0 : c0 + 128, :3]
            ax.imshow(apply_locked_rgb(crop, bounds), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cbd5e1")
                sp.set_linewidth(0.8)
            ax.set_title(f"{title_s}\n{sub_s}", fontsize=7.6, pad=4.0, linespacing=1.20)
        save_light_and_dark_png(fp, IMG_RGB_CMP.with_name(stem))
        plt.close(fp)

    print("Wrote 2 split tessera_v2_rgb_comparison light/dark PNG+SVG assets")


def _draw_overview_a(ax_a: plt.Axes, *, standalone: bool = False) -> None:
    ax_a.axis("off")
    sub_l = ax_a.inset_axes([0.0, 0.06, 0.48, 0.86])
    sub_r = ax_a.inset_axes([0.52, 0.06, 0.48, 0.86])

    zw20 = np.load(CACHE_DIR / "wi_driftless_2020_raw_and_emb.npz")
    w_emb = zw20["emb_large"].astype(np.float32)
    sub_l.imshow(
        bt.plot_rgb_helper(w_emb, zw20["cdl"] == 111)
        if hasattr(bt, "plot_rgb_helper")
        else apply_locked_rgb(w_emb, compute_locked_rgb_bounds(w_emb)),
        interpolation="nearest",
    )
    for g in (128, 256, 384):
        sub_l.axhline(g - 0.5, color="#e2e8f0", lw=0.65, ls="--", alpha=0.65)
        sub_l.axvline(g - 0.5, color="#e2e8f0", lw=0.65, ls="--", alpha=0.65)
    sub_l.set_title("WI Driftless (100% Land, 0% Water)", fontsize=9.2 if standalone else 8.1, fontweight="bold")
    sub_l.set_xticks([0, 256, 511])
    sub_l.set_xticklabels(["0", "2.56", "5.12"], fontsize=8.0 if standalone else 7.0)
    sub_l.set_xlabel("Distance (km)", fontsize=8.8 if standalone else 8.5)
    sub_l.set_yticks([0, 256, 511])
    sub_l.set_yticklabels(["0", "2.56", "5.12 km"], fontsize=8.0 if standalone else 7.0)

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
                    color="#f8fafc", fontsize=7.6 if standalone else 6.3, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#0f172a", ec="#38bdf8", alpha=0.86),
                )
    sub_r.set_title("CA Delta (31.9% Estuarine Water)", fontsize=9.2 if standalone else 8.1, fontweight="bold")
    sub_r.set_xticks([0, 256, 511])
    sub_r.set_xticklabels(["0", "2.56", "5.12"], fontsize=8.0 if standalone else 7.0)
    sub_r.set_xlabel("Distance (km)", fontsize=8.8 if standalone else 8.5)
    sub_r.set_yticks([])
    ax_a.set_title(
        "TESSERA v2 First Three Embedding Channels [ch0, ch1, ch2] (2020)"
        if standalone
        else "(a) First three embedding channels [ch0, ch1, ch2] (2020)",
        fontweight="bold",
        fontsize=10.6 if standalone else 9.5,
        pad=10 if standalone else 8,
    )


def _draw_overview_b(ax_b: plt.Axes, data: dict[str, Any], wi: dict, ca: dict, m_wi: dict, *, standalone: bool = False) -> None:
    ax_b.grid(True, ls="--", lw=0.55, alpha=0.35, color="#94a3b8")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    wi_dith_curve = sorted([p for p in wi["rd_sweep_dith"] if p["recall_k128"] >= 0.52], key=lambda x: x["land_bytes_per_px"])
    ca_dith_curve = sorted([p for p in ca["rd_sweep_dith"] if p["recall_k128"] >= 0.52], key=lambda x: x["land_bytes_per_px"])
    wi_pca_curve = sorted([p for p in wi["pca_sweep_dith"] if p["recall_k128"] >= 0.52], key=lambda x: x["land_bytes_per_px"])
    ax_b.plot(
        [p["land_bytes_per_px"] for p in wi_dith_curve],
        [p["recall_k128"] for p in wi_dith_curve],
        "-o", color="#1d4ed8", lw=2.2, ms=5.5 if standalone else 5.0, label="Direct LPCodec2 (dithered f32, |e|≤0.004..2.0σ_obs) — WI",
    )
    ax_b.plot(
        [p["land_bytes_per_px"] for p in ca_dith_curve],
        [p["recall_k128"] for p in ca_dith_curve],
        "--o", color="#0284c7", lw=1.6, ms=5.0 if standalone else 4.6, mfc="white", mew=1.3, label="Direct LPCodec2 (dithered f32, |e|≤0.004..2.0σ_obs) — CA",
    )
    ax_b.plot(
        [p["land_bytes_per_px"] for p in wi_pca_curve],
        [p["recall_k128"] for p in wi_pca_curve],
        "-P", color="#059669", lw=2.0, ms=5.6 if standalone else 5.0, label="Chunk-PCA 128² + LPCodec2 (dithered, τ=0.004..0.15, 3 arrays) — WI",
    )
    lp1_wi_m = data["wi_driftless"]["methods"]

    for mkey, lbl, col, mk in [
        ("LPD-Matryoshka-Graded", "LPCodec2 Matryoshka-Graded (|e_b|=0.32..0.85σ_obs, WI)", "#0d9488", "*"),
        ("TESSERA-Int8+Scale-LPCodecD", "Pre-quant int8+scale + LPCodec2 lossless (RMSE 0.009, WI)", "#7c3aed", "D"),
        ("dClimate-ADR031-v2-Zstd1", "dClimate ADR-031 v2 (int8+scale + Zstd1, RMSE 0.009)", "#d97706", "^"),
        ("dClimate-v1.1-Int8+Scale", "dClimate v1.1 (int8+scale + Zstd3, RMSE 0.009)", "#b45309", "v"),
        ("PreCast-BF16+B2Shf", "Pre-cast bfloat16 + Blosc2 lossless (RMSE 0.0016)", "#dc2626", "X"),
    ]:
        src = m_wi[mkey] if mkey in m_wi else lp1_wi_m[mkey]
        ax_b.plot(
            [src["land_bytes_per_px"]],
            [src["prefixes"]["K128"]["recall_at_10"]],
            linestyle="None", marker=mk, ms=9.5 if mk == "*" else (8.0 if standalone else 7.2), color=col, label=lbl,
        )
    ax_b.set_xlim(12, 172)
    ax_b.set_ylim(0.50, 1.015)
    ax_b.set_xlabel("Storage bytes / valid land pixel (512 B = raw float32; 395 B = float32 LPCodec2 lossless)", fontsize=9.1 if standalone else 8.5)
    ax_b.set_ylabel("Non-local cosine similarity search Recall@10 (K=128)", fontsize=9.4 if standalone else 8.5)
    ax_b.set_title(
        "TESSERA v2 Archive Size vs. Similarity-Search Fidelity"
        if standalone
        else "(b) Archive Size vs. Similarity-Search Fidelity",
        fontweight="bold",
        fontsize=10.6 if standalone else 9.5,
    )
    ax_b.legend(loc="lower right", fontsize=7.3 if standalone else 6.5, framealpha=0.92)


def _draw_overview_c(ax_c: plt.Axes, data: dict[str, Any], m_wi: dict, *, standalone: bool = False) -> None:
    lp1_wi_m = data["wi_driftless"]["methods"]
    ax_c.grid(True, axis="x", ls="--", lw=0.55, alpha=0.35, color="#94a3b8")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    io_items = [
        ("dClimate v1.1 (Zstd3)\n[int8+scale, RMSE 0.009]", lp1_wi_m["dClimate-v1.1-Int8+Scale"]["k16_1yr_bytes"] / 1000.0, lp1_wi_m["dClimate-v1.1-Int8+Scale"]["roi64_k32_bytes"] / 1000.0),
        ("dClimate ADR-031 v2\n[int8+scale, RMSE 0.009]", lp1_wi_m["dClimate-ADR031-v2-Zstd1"]["k16_1yr_bytes"] / 1000.0, lp1_wi_m["dClimate-ADR031-v2-Zstd1"]["roi64_k32_bytes"] / 1000.0),
        ("Pre-cast bfloat16 + Blosc2\n[lossless on bf16, RMSE 0.0016]", lp1_wi_m["PreCast-BF16+B2Shf"]["k16_1yr_bytes"] / 1000.0, lp1_wi_m["PreCast-BF16+B2Shf"]["roi64_k32_bytes"] / 1000.0),
        ("Int8+Scale + LPCodec2\n[lossless on int8, RMSE 0.009]", m_wi["TESSERA-Int8+Scale-LPCodecD"]["k16_1yr_bytes"] / 1000.0, m_wi["TESSERA-Int8+Scale-LPCodecD"]["roi64_k32_bytes"] / 1000.0),
        ("LPCodec2 ±0.5σ_obs dithered\n[single f32, RMSE 0.028]", m_wi["LPD-0.5sig-SubDith"]["k16_1yr_bytes"] / 1000.0, m_wi["LPD-0.5sig-SubDith"]["roi64_k32_bytes"] / 1000.0),
        ("LPCodec2 ±1.0σ_obs dithered\n[single f32, RMSE 0.056]", m_wi["LPD-1.0sig-SubDith"]["k16_1yr_bytes"] / 1000.0, m_wi["LPD-1.0sig-SubDith"]["roi64_k32_bytes"] / 1000.0),
        ("Tessera-VQ p=512 (0.95 B/px)\n[2-stage VQ, RMSE 0.140]", lp1_wi_m["Tessera-VQ-RVQ-p512"]["k16_1yr_bytes"] / 1000.0, lp1_wi_m["Tessera-VQ-RVQ-p512"]["roi64_k32_bytes"] / 1000.0),
    ]
    yp = np.arange(len(io_items))
    h_bar = 0.36
    b_k16 = [x[1] for x in io_items]
    b_roi = [x[2] for x in io_items]
    ax_c.barh(yp + h_bar / 2, b_k16, height=h_bar, color="#3b82f6", label="1-year full scene, K=16 prefix (kB)")
    ax_c.barh(yp - h_bar / 2, b_roi, height=h_bar, color="#10b981", label="64×64 parcel (640×640 m), K=32 prefix (kB)")
    ax_c.set_xscale("log")
    ax_c.set_yticks(yp)
    ax_c.set_yticklabels([x[0] for x in io_items], fontsize=8.4 if standalone else 7.3)
    ax_c.invert_yaxis()
    ax_c.set_xlim(15.0, 85000.0 if standalone else 65000.0)
    for yi, (v1, v2) in enumerate(zip(b_k16, b_roi)):
        ax_c.text(v1 * 1.08, yi + h_bar / 2, f"{v1:,.0f} kB", va="center", fontsize=8.0 if standalone else 6.7, color="#1e3a8a")
        ax_c.text(v2 * 1.08, yi - h_bar / 2, f"{v2:,.1f} kB" if v2 < 100 else f"{v2:,.0f} kB", va="center", fontsize=8.0 if standalone else 6.7, color="#065f46")
    ax_c.set_xlabel("Bytes fetched from Zarr store (log scale, smaller is better)", fontsize=9.4 if standalone else 8.5)
    ax_c.set_title(
        "Selective Matryoshka Prefix & Parcel Byte-Range I/O (WI 100% Land)"
        if standalone
        else "(c) Selective Matryoshka Prefix & Parcel Byte-Range I/O (WI 100% Land)",
        fontweight="bold",
        fontsize=10.5 if standalone else 9.5,
    )
    ax_c.legend(loc="lower right", fontsize=8.1 if standalone else 6.9, framealpha=0.92)


def _draw_overview_d(ax_d: plt.Axes, data: dict[str, Any], m_wi: dict, *, standalone: bool = False) -> None:
    lp1_wi_m = data["wi_driftless"]["methods"]
    ax_d.grid(True, axis="y", ls="--", lw=0.55, alpha=0.35, color="#94a3b8")
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    sp_items = [
        ("Int8+Scale\n(dClimate)", m_wi["Int8+Scale-Ref"]["terracing_pct"], m_wi["Int8+Scale-Ref"]["parcel_excess_256"]),
        ("LPCodec2 0.5σ\nDithered", m_wi["LPD-0.5sig-SubDith"]["terracing_pct"], m_wi["LPD-0.5sig-SubDith"]["parcel_pooling_excess_vs_iid"]["M_256_511"]),
        ("Chunk-PCA 0.5σ\nDithered", m_wi["GlobalPCA+LPD-0.5sig-SubDith"]["terracing_pct"], m_wi["GlobalPCA+LPD-0.5sig-SubDith"]["parcel_pooling_excess_vs_iid"]["M_256_511"]),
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
    ax_d.set_xticklabels([x[0] for x in sp_items], fontsize=8.3 if standalone else 7.1)
    ax_d.set_ylabel("Adjacent identical-pixel terracing (%)", color="#b45309", fontsize=9.3 if standalone else 8.5)
    ax_d2.set_ylabel("Field-polygon pooling excess ratio (1.0× = ideal white error)", color="#4338ca", fontsize=9.3 if standalone else 8.5)
    ax_d.set_ylim(0, 62)
    ax_d2.set_ylim(0, 10.5)
    for xi, (tv, ev) in enumerate(zip(terr_v, exc_v)):
        ax_d.text(xi - w_b / 2, tv + 1.1, f"{tv:.2f}%" if tv < 1 else f"{tv:.1f}%", ha="center", fontsize=7.8 if standalone else 6.4, color="#92400e")
        ax_d2.text(xi + w_b / 2, ev + 0.18, f"{ev:.2f}×", ha="center", fontsize=7.8 if standalone else 6.4, color="#3730a3")
    ax_d.set_title(
        "Spatial Plateau Terracing & Field-Averaging Error Integrity (WI)"
        if standalone
        else "(d) Spatial Plateau Terracing & Field-Averaging Error Integrity (WI)",
        fontweight="bold",
        fontsize=10.5 if standalone else 9.5,
    )
    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0 if standalone else 6.7, framealpha=0.92)


def _draw_crossover_panel(
    ax: plt.Axes,
    curves_to_plot: list[tuple],
    metric: str,
    sigma_obs: float,
    *,
    standalone: bool = False,
) -> tuple[list, list]:
    handles_all, labels_all = [], []
    for pts, lbl, col, ls, mk, lw in curves_to_plot:
        s_pts = sorted(pts, key=lambda d: d["land_bytes_per_px"])
        xs = [p["land_bytes_per_px"] for p in s_pts]
        ys = [p["rmse"] for p in s_pts] if metric == "rmse" else [p.get("recall_k128", p.get("k128_recall_at_10", 0.0)) for p in s_pts]
        mfc = col if "White" in lbl else "white"
        (ln,) = ax.plot(xs, ys, ls=ls, marker=mk, ms=4.8 if standalone else 4.2, mfc=mfc, color=col, lw=lw, label=lbl)
        handles_all.append(ln)
        labels_all.append(lbl)

    ax.set_xscale("log")
    ax.set_xlim(0.18, 112.0)
    ax.grid(True, which="both", ls=":", lw=0.55, alpha=0.45, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 96])
    ax.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8", "16", "32", "64", "96 B/px"], fontsize=8.3 if standalone else 7.4)
    ax.set_xlabel("Storage bytes / valid land pixel (log scale; 16 B/px = 1 bit/element)", fontsize=9.4 if standalone else 8.5)

    if metric == "rmse":
        ax.set_yscale("log")
        ax.set_ylim(0.0018, 0.55)
        ax.axhline(sigma_obs, color="#475569", ls=":", lw=1.0)
        ax.text(0.21, sigma_obs * 1.08, "1.0σ revisit noise", fontsize=8.1 if standalone else 7.0, color="#334155")
        ax.set_ylabel("Empirical 128-D RMSE vs. float32 ground truth (log scale)", fontsize=9.4 if standalone else 8.5)
        ax.set_title(
            "TESSERA v2 Rate vs. 128-D RMSE Across Error-Statistical Regimes"
            if standalone
            else "(a) Rate vs. Empirical 128-D RMSE",
            fontweight="bold",
            fontsize=10.3 if standalone else 9.5,
        )
        if standalone:
            ax.legend(loc="lower left", fontsize=7.1, framealpha=0.93)
    else:
        ax.set_ylim(0.0, 1.02)
        ax.set_ylabel("Non-local cosine similarity search Recall@10 (K=128)", fontsize=9.4 if standalone else 8.5)
        ax.set_title(
            "TESSERA v2 Rate vs. Similarity-Search Recall@10 Across Error-Statistical Regimes"
            if standalone
            else "(b) Rate vs. Non-Local Similarity Search Recall@10",
            fontweight="bold",
            fontsize=10.3 if standalone else 9.5,
        )
        if standalone:
            ax.legend(loc="upper left", fontsize=7.1, framealpha=0.93)
    return handles_all, labels_all


def render_overview_and_crossover_figures(data: dict[str, Any]) -> None:
    from svg_theme import save_light_and_dark_png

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

    # 1. Standalone split panels for overview (light + dark PNGs & SVGs)
    for stem, fsz, draw_fn in [
        ("tessera_v2_case_study_a_maps.png", (9.2, 5.2), lambda a: _draw_overview_a(a, standalone=True)),
        ("tessera_v2_case_study_b_fidelity.png", (8.8, 5.2), lambda a: _draw_overview_b(a, data, wi, ca, m_wi, standalone=True)),
        ("tessera_v2_case_study_c_io.png", (9.2, 5.2), lambda a: _draw_overview_c(a, data, m_wi, standalone=True)),
        ("tessera_v2_case_study_d_integrity.png", (9.2, 5.2), lambda a: _draw_overview_d(a, data, m_wi, standalone=True)),
    ]:
        fp, ap = plt.subplots(figsize=fsz, dpi=180)
        draw_fn(ap)
        save_light_and_dark_png(fp, IMG_OVERVIEW.with_name(stem))
        plt.close(fp)

    print("Wrote 4 split tessera_v2_case_study light/dark PNG+SVG assets")

    # 2. Standalone split panels for crossover (light + dark PNGs & SVGs)
    for stem, metric in [
        ("tessera_vq_crossover_a_rmse.png", "rmse"),
        ("tessera_vq_crossover_b_recall.png", "recall"),
    ]:
        lpc_dist_curve = wi.get("rd_pareto_recall" if metric == "recall" else "rd_pareto_rmse", wi["rd_sweep_undith"])
        pca_dist_curve = wi.get("pca_pareto_opt", wi["pca_sweep_undith"])
        rvq_curve = wi.get("rvq_pareto_opt", data["vq_crossover"]["wi_driftless"]["rvq_multistage_sweep"])
        pq_curve = wi.get("pq_pareto_opt", data["vq_crossover"]["wi_driftless"]["pq_subspace_sweep"])
        curves_to_plot = [
            (wi["rd_sweep_dith"], "[Regime 1: Indep. White] Direct LPCodec2 (K=128, dithered, 1 array)", "#1d4ed8", "-", "o", 2.15),
            (wi["pca_sweep_dith"], "[Regime 2: Uncorr. White] Chunk-PCA 128² + LPCodec2 (R=128, dithered)", "#059669", "-", "P", 2.0),
            (lpc_dist_curve, "[Regime 3: Dist.-Opt] Direct LPCodec2 (K, τ) Matryoshka (1 array)", "#0284c7", "--", "o", 1.55),
            (pca_dist_curve, "[Regime 3: Dist.-Opt] Chunk-PCA 128² + LPCodec2 (R, τ) (3 arrays)", "#10b981", "--", "s", 1.75),
            (rvq_curve, "[Regime 3: Dist.-Opt] Multi-Stage RVQ / Tessera-VQ (p, S, k₁)", "#e11d48", "-.", "H", 1.65),
            (pq_curve, "[Regime 3: Dist.-Opt] FAISS Product Quantizer (p, M, k)", "#9333ea", ":", "d", 1.5),
        ]
        fp, ap = plt.subplots(figsize=(8.8, 5.5), dpi=180)
        _draw_crossover_panel(ap, curves_to_plot, metric, wi["sigma_obs"], standalone=True)
        save_light_and_dark_png(fp, IMG_CROSSOVER.with_name(stem))
        plt.close(fp)

    print("Wrote 2 split tessera_vq_crossover light/dark PNG+SVG assets")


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
        ("GlobalPCA+LPD-LowRate", "Chunk PCA 128² + LPCodec2 (Undith)"),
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


def render_only_from_json() -> None:
    """Fast path: render overview, crossover, and 2020 RGB visual comparison figures from cached JSON + 2020 npz."""
    data = json.loads(JSON_PATH.read_text())
    render_overview_and_crossover_figures(data)

    panel_order = [
        ("FP32-GroundTruth", "FP32 Ground Truth"),
        ("dClimate-ADR031-v2", "dClimate ADR-031 v2 (int8+scale)"),
        ("LPD-0.5sig-SubDith", "LPCodec2 0.5σ (Dithered)"),
        ("LPD-Matryoshka-Graded", "LPCodec2 Matryoshka (Dithered)"),
        ("LPD-1.0sig-SubDith", "LPCodec2 1.0σ (Dithered)"),
        ("LPD-1.0sig-Undith", "LPCodec2 1.0σ (Undithered)"),
        ("LPD-Coarse-Undith", "LPCodec2 Coarse (e=0.32, Undith)"),
        ("GlobalPCA+LPD-LowRate", "Chunk PCA 128² + LPCodec2 (Undith)"),
        ("Tessera-VQ-p128", "Tessera-VQ (p=128, k=20/256)"),
        ("Tessera-VQ-p512", "Tessera-VQ (p=512, k=20/256)"),
    ]

    def fmt_sub(bpx: float, rmse: float, r10: float, terr: float, is_gt: bool = False) -> str:
        bpe = bpx / 16.0
        if is_gt:
            return "512 B/px (32.0 b/el) · RMSE 0 · R@10 1.00"
        t_s = f"{terr:.2f}%" if terr < 1.0 else f"{terr:.1f}%"
        return f"{bpx:.1f} B/px ({bpe:.2f} b/el) · RMSE {rmse:.3f}\nR@10 {r10:.2f} · Terrace {t_s}"

    site_panels: dict[str, list[tuple[str, str, np.ndarray]]] = {}
    site_bounds: dict[str, list[tuple[float, float]]] = {}
    site_rcs: dict[str, tuple[int, int]] = {}

    for prefix, mask_w, want_wf in [
        ("wi_driftless", False, (0.0, 0.01)),
        ("ca_delta", True, (0.15, 0.40)),
    ]:
        z20 = np.load(CACHE_DIR / f"{prefix}_2020_raw_and_emb.npz")
        cdl20 = z20["cdl"].copy()
        emb20 = z20["emb_large"].astype(np.float32, copy=True)
        if mask_w:
            emb20[cdl20 == 111] = np.nan
        emb_1 = emb20[None, ...]
        site_bounds[prefix] = compute_locked_rgb_bounds(emb20)
        site_rcs[prefix] = select_diverse_crop_origin(emb20, cdl20, crop_sz=128, want_water_frac=want_wf)

        s_info = data["lpcodecd_sites"][prefix]
        sigma_obs = float(s_info["sigma_obs"])
        e_050 = round(0.50 * sigma_obs, 4)
        e_100 = round(1.00 * sigma_obs, 4)
        graded = (
            round(0.32 * sigma_obs, 4),
            round(0.45 * sigma_obs, 4),
            round(0.60 * sigma_obs, 4),
            round(0.85 * sigma_obs, 4),
        )
        m_s = s_info["methods"]
        orig_m = data["wi_driftless"]["methods"] if prefix == "wi_driftless" else data["methods"]

        # Reconstruct only the single 2020 year for each of the 10 visual panels
        water20 = ~np.isfinite(emb20[..., 0])
        clean20 = np.where(water20[..., None], 0.0, emb20)
        q_dc, scl_dc = bt.quantize(clean20)
        rec_dc = bt.dequantize(q_dc, np.where(water20, np.float32(np.nan), scl_dc)).astype(np.float32)

        _, rec_050_d, _ = fast_holistic_chunks_4d(emb_1, e_max=e_050, dither="auto")
        _, rec_mat, _ = eval_matryoshka_lpcodecd(emb_1, graded, dither="auto")
        _, rec_100_d, _ = fast_holistic_chunks_4d(emb_1, e_max=e_100, dither="auto")
        _, rec_100_u, _ = fast_holistic_chunks_4d(emb_1, e_max=e_100, dither="none")
        _, rec_coarse, _ = fast_holistic_chunks_4d(emb_1, e_max=0.32, dither="none")
        _, rec_pca, _ = eval_store_pca_lpcodecd(emb_1, e_max=0.22, dither="none", matryoshka_blocks=False)
        _, rec_vq128, _ = bt.eval_tessera_vq_rvq(emb_1, tile_p=128, k1=20, k2=256, seed=42)
        _, rec_vq512, _ = bt.eval_tessera_vq_rvq(emb_1, tile_p=512, k1=20, k2=256, seed=42)

        coarse_pt = min(s_info["rd_sweep_undith"], key=lambda p: abs(p["e_max"] - 0.32))
        pca_pt = min(s_info["pca_sweep_undith"], key=lambda p: abs(p["e_max"] - 0.22))
        dc_orig = orig_m["dClimate-ADR031-v2-Zstd1"]
        vq128_orig = orig_m["Tessera-VQ-RVQ-p128"]
        vq512_orig = orig_m["Tessera-VQ-RVQ-p512"]
        sp_orig = (data["wi_driftless"] if prefix == "wi_driftless" else data)["cross_revisit_and_spatial_stats"]["codecs"]

        by_key = {
            "FP32-GroundTruth": (512.0, 0.0, 1.0, 0.0, emb20),
            "dClimate-ADR031-v2": (
                dc_orig["land_bytes_per_px"],
                dc_orig["rmse"],
                dc_orig["prefixes"]["K128"]["recall_at_10"],
                m_s["Int8+Scale-Ref"]["terracing_pct"],
                rec_dc,
            ),
            "LPD-0.5sig-SubDith": (
                m_s["LPD-0.5sig-SubDith"]["land_bytes_per_px"],
                m_s["LPD-0.5sig-SubDith"]["rmse"],
                m_s["LPD-0.5sig-SubDith"]["prefixes"]["K128"]["recall_at_10"],
                m_s["LPD-0.5sig-SubDith"]["terracing_pct"],
                rec_050_d[0],
            ),
            "LPD-Matryoshka-Graded": (
                m_s["LPD-Matryoshka-Graded"]["land_bytes_per_px"],
                m_s["LPD-Matryoshka-Graded"]["rmse"],
                m_s["LPD-Matryoshka-Graded"]["prefixes"]["K128"]["recall_at_10"],
                m_s["LPD-Matryoshka-Graded"]["terracing_pct"],
                rec_mat[0],
            ),
            "LPD-1.0sig-SubDith": (
                m_s["LPD-1.0sig-SubDith"]["land_bytes_per_px"],
                m_s["LPD-1.0sig-SubDith"]["rmse"],
                m_s["LPD-1.0sig-SubDith"]["prefixes"]["K128"]["recall_at_10"],
                m_s["LPD-1.0sig-SubDith"]["terracing_pct"],
                rec_100_d[0],
            ),
            "LPD-1.0sig-Undith": (
                m_s["LPD-1.0sig-Undith"]["land_bytes_per_px"],
                m_s["LPD-1.0sig-Undith"]["rmse"],
                m_s["LPD-1.0sig-Undith"]["prefixes"]["K128"]["recall_at_10"],
                m_s["LPD-1.0sig-Undith"]["terracing_pct"],
                rec_100_u[0],
            ),
            "LPD-Coarse-Undith": (
                coarse_pt["land_bytes_per_px"],
                coarse_pt["rmse"],
                coarse_pt["recall_k128"],
                coarse_pt["terracing_pct"],
                rec_coarse[0],
            ),
            "GlobalPCA+LPD-LowRate": (
                pca_pt["land_bytes_per_px"],
                pca_pt["rmse"],
                pca_pt["recall_k128"],
                pca_pt["terracing_pct"],
                rec_pca[0],
            ),
            "Tessera-VQ-p128": (
                vq128_orig["land_bytes_per_px"],
                vq128_orig["rmse"],
                vq128_orig["prefixes"]["K128"]["recall_at_10"],
                sp_orig["Tessera-VQ-RVQ-p128"]["terracing_pct"],
                rec_vq128[0],
            ),
            "Tessera-VQ-p512": (
                vq512_orig["land_bytes_per_px"],
                vq512_orig["rmse"],
                vq512_orig["prefixes"]["K128"]["recall_at_10"],
                sp_orig["Tessera-VQ-RVQ-p512"]["terracing_pct"],
                rec_vq512[0],
            ),
        }
        site_panels[prefix] = [
            (lbl, fmt_sub(*by_key[k][:4], is_gt=(k == "FP32-GroundTruth")), by_key[k][4])
            for k, lbl in panel_order
        ]

    render_rgb_comparison_figure(
        site_panels["wi_driftless"],
        site_panels["ca_delta"],
        site_bounds["wi_driftless"],
        site_bounds["ca_delta"],
        site_rcs["wi_driftless"],
        site_rcs["ca_delta"],
    )


def _eval_rvq_schedule_4d(emb_4d: np.ndarray, pre: Any, land_px: int, schedule: list[tuple[int, int, int]]) -> list[dict[str, Any]]:
    """Evaluate out-of-sample locked `(tile_p, stages, k1)` RVQ schedule on a 3-year 4D cube."""
    import io
    T, H, W, D = emb_4d.shape
    valid_3d = np.isfinite(emb_4d[..., 0])
    out = []
    # Group by (tile_p, k1) so multi-stage residuals are fitted incrementally once!
    by_pk: dict[tuple[int, int], list[int]] = {}
    for tp, stg, k1 in schedule:
        by_pk.setdefault((tp, k1), []).append(stg)

    for (tile_p, k1), stg_list in by_pk.items():
        s_max = max(stg_list)
        s_set = set(stg_list)
        ny, nx = H // tile_p, W // tile_p
        tiles_res = []
        tiles_kw: list[dict[str, Any]] = []
        for t in range(T):
            for ty in range(ny):
                for tx in range(nx):
                    v = valid_3d[t, ty * tile_p : (ty + 1) * tile_p, tx * tile_p : (tx + 1) * tile_p]
                    fv = emb_4d[t, ty * tile_p : (ty + 1) * tile_p, tx * tile_p : (tx + 1) * tile_p][v].copy()
                    tiles_res.append((t, ty, tx, v, fv))
                    tiles_kw.append({"v": np.packbits(v.ravel())} if not np.all(v) else {})

        for si in range(s_max):
            k = k1 if si == 0 else 256
            for idx_t, (t, ty, tx, v, fv) in enumerate(tiles_res):
                if fv.shape[0] == 0:
                    continue
                cb = bt.kmeans_fit(fv, min(k, fv.shape[0]), seed=42 + si, n_iter=18)
                iv = bt.assign_blocked(fv, cb)
                q, lo, hi = bt.quantize_codebook_uint8(cb[None])
                cb_r = bt.dequantize_codebook_uint8(q, lo, hi)[0]
                tiles_res[idx_t] = (t, ty, tx, v, (fv - cb_r[iv]).astype(np.float32))
                idx_plane = np.zeros((tile_p, tile_p), dtype=np.uint8)
                idx_plane[v] = iv.astype(np.uint8)
                tiles_kw[idx_t][f"q{si}"], tiles_kw[idx_t][f"lo{si}"], tiles_kw[idx_t][f"hi{si}"] = q, lo, hi
                tiles_kw[idx_t][f"i{si}"] = idx_plane

            s_now = si + 1
            if s_now in s_set:
                tot_b = 0
                rec_4d = np.full_like(emb_4d, np.nan)
                for idx_t, (t, ty, tx, v, _) in enumerate(tiles_res):
                    if not np.any(v):
                        continue
                    buf = io.BytesIO()
                    np.savez_compressed(buf, **tiles_kw[idx_t])
                    raw = buf.getvalue()
                    tot_b += len(raw)
                    z = np.load(io.BytesIO(raw))
                    acc = np.zeros((tile_p, tile_p, D), dtype=np.float32)
                    for sj in range(s_now):
                        cj = bt.dequantize_codebook_uint8(z[f"q{sj}"], z[f"lo{sj}"], z[f"hi{sj}"])[0]
                        acc += cj[z[f"i{sj}"]]
                    if not np.all(v):
                        acc = np.where(v[..., None], acc, np.float32(np.nan))
                    rec_4d[t, ty * tile_p : (ty + 1) * tile_p, tx * tile_p : (tx + 1) * tile_p] = acc
                ms = fast_rmse_and_recall(emb_4d, rec_4d, pre)
                terr_s, ac1_s = spatial_terracing_and_ac1(rec_4d[1], emb_4d[1])
                bpx_s = tot_b / land_px
                out.append({
                    "tile_p": tile_p,
                    "stages": s_now,
                    "k1": k1,
                    "land_bytes_per_px": round(bpx_s, 3),
                    "rmse": round(ms["rmse"], 4),
                    "max_abs_err": round(ms["max_abs_err"], 4),
                    "recall_k128": round(ms["recall_k128"], 4),
                    "terracing_pct": round(terr_s, 3),
                    "spatial_err_ac1": round(ac1_s, 4),
                })
                print(f"    RVQ (p={tile_p}, S={s_now}, k1={k1}): {bpx_s:6.2f} B/px | RMSE={ms['rmse']:.4f} | R@10={ms['recall_k128']:.3f}")
    return sorted(out, key=lambda p: p["land_bytes_per_px"])


def _eval_pq_schedule_4d(emb_4d: np.ndarray, pre: Any, land_px: int, schedule: list[tuple[int, int, int]]) -> list[dict[str, Any]]:
    """Evaluate out-of-sample locked `(tile_p, M, k)` PQ schedule on a 3-year 4D cube."""
    import io
    T, H, W, D = emb_4d.shape
    valid_3d = np.isfinite(emb_4d[..., 0])
    out = []
    for tile_p, m_sub, k in schedule:
        d_sub = D // m_sub
        ny, nx = H // tile_p, W // tile_p
        tot_b = 0
        rec_4d = np.full_like(emb_4d, np.nan)
        for t in range(T):
            for ty in range(ny):
                for tx in range(nx):
                    v = valid_3d[t, ty * tile_p : (ty + 1) * tile_p, tx * tile_p : (tx + 1) * tile_p]
                    if not np.any(v):
                        continue
                    fv = emb_4d[t, ty * tile_p : (ty + 1) * tile_p, tx * tile_p : (tx + 1) * tile_p][v]
                    k_eff = min(k, fv.shape[0])
                    cbooks = np.zeros((m_sub, k_eff, d_sub), dtype=np.float32)
                    ix = np.zeros((m_sub, tile_p, tile_p), dtype=np.uint8)
                    rt = np.zeros((tile_p, tile_p, D), dtype=np.float32)
                    for mi in range(m_sub):
                        sub_v = np.ascontiguousarray(fv[:, mi * d_sub : (mi + 1) * d_sub])
                        cb = bt.kmeans_fit(sub_v, k_eff, seed=100 + mi, n_iter=18)
                        iv = bt.assign_blocked(sub_v, cb)
                        cbooks[mi] = cb
                        ix_m = np.zeros((tile_p, tile_p), dtype=np.uint8)
                        ix_m[v] = iv.astype(np.uint8)
                        ix[mi] = ix_m
                    cq, clo, chi = bt.quantize_codebook_uint8(cbooks)
                    kw: dict[str, Any] = {"cq": cq, "clo": clo, "chi": chi, "ix": ix}
                    if not np.all(v):
                        kw["v"] = np.packbits(v.ravel())
                    buf = io.BytesIO()
                    np.savez_compressed(buf, **kw)
                    raw = buf.getvalue()
                    tot_b += len(raw)
                    for mi in range(m_sub):
                        cm = bt.dequantize_codebook_uint8(cq[mi : mi + 1], clo[mi : mi + 1], chi[mi : mi + 1])[0]
                        rt[:, :, mi * d_sub : (mi + 1) * d_sub] = cm[ix[mi]]
                    if not np.all(v):
                        rt = np.where(v[..., None], rt, np.float32(np.nan))
                    rec_4d[t, ty * tile_p : (ty + 1) * tile_p, tx * tile_p : (tx + 1) * tile_p] = rt
        ms = fast_rmse_and_recall(emb_4d, rec_4d, pre)
        terr_s, ac1_s = spatial_terracing_and_ac1(rec_4d[1], emb_4d[1])
        bpx_s = tot_b / land_px
        out.append({
            "tile_p": tile_p,
            "M": m_sub,
            "k": k,
            "land_bytes_per_px": round(bpx_s, 3),
            "rmse": round(ms["rmse"], 4),
            "max_abs_err": round(ms["max_abs_err"], 4),
            "recall_k128": round(ms["recall_k128"], 4),
            "terracing_pct": round(terr_s, 3),
            "spatial_err_ac1": round(ac1_s, 4),
        })
        print(f"    PQ (p={tile_p}, M={m_sub}, k={k}): {bpx_s:6.2f} B/px | RMSE={ms['rmse']:.4f} | R@10={ms['recall_k128']:.3f}")
    return sorted(out, key=lambda p: p["land_bytes_per_px"])


def update_pca_only_and_render() -> None:
    """Evaluate the out-of-sample Bavaria & Garda/Alps Pareto schedules across all 3 Error-Statistical Regimes on WI & CA, then render all figures."""
    t0 = time.perf_counter()
    data = json.loads(JSON_PATH.read_text())

    # Out-of-sample consensus parameter schedules locked strictly on Bavaria & Garda/Alps (tessera_pareto_regimes.json)
    DIRECT_RECALL_SCHEDULE = [
        (8, 0.40), (8, 0.20), (16, 0.20), (16, 0.10), (24, 0.10),
        (32, 0.10), (32, 0.048), (48, 0.048), (96, 0.075),
        (128, 0.048), (128, 0.025), (128, 0.015), (128, 0.008), (128, 0.004),
    ]
    PCA_PARETO_SCHEDULE = [
        (4, 5e-3, 0.90), (4, 3e-3, 0.45), (6, 3e-3, 0.45), (8, 5e-3, 0.32),
        (12, 5e-3, 0.15), (16, 5e-3, 0.15), (24, 3e-3, 0.15), (32, 1e-3, 0.15),
        (32, 1e-3, 0.10), (48, 1e-3, 0.06), (96, 1e-3, 0.06),
        (128, 1e-3, 0.048), (128, 1e-3, 0.025), (128, 1e-3, 0.015),
        (128, 1e-3, 0.008), (128, 2e-4, 0.004),
    ]
    RVQ_PARETO_SCHEDULE = [
        (512, 1, 20), (128, 1, 20), (512, 2, 20), (256, 2, 20), (256, 2, 256),
        (512, 4, 256), (256, 4, 256), (512, 8, 256), (256, 8, 256),
        (512, 16, 256), (256, 16, 256), (512, 32, 256), (256, 32, 256),
    ]
    PQ_PARETO_SCHEDULE = [
        (512, 1, 64), (256, 1, 64), (512, 1, 256), (256, 1, 256),
        (256, 2, 256), (256, 4, 256), (256, 8, 256), (256, 16, 256),
        (256, 32, 64), (256, 32, 256), (256, 64, 64), (256, 64, 256),
    ]

    site_configs = [
        ("wi_driftless", False, {1, 5, 24, 28, 36, 37}, {121, 141, 142, 143, 176, 190}),
        ("ca_delta", True, {1, 21, 24, 33, 36, 37, 54, 61, 205}, {69, 75, 76, 121, 190, 195}),
    ]

    for prefix, mask_w, ann_c, per_c in site_configs:
        print(f"\n=== Evaluating 3-Regime Out-of-Sample Pareto Schedules on {prefix} ===")
        emb_4d, cdl_3d, _odd20, _even20, sigma_obs = load_4d_site(prefix, mask_w)
        pre = bt.prepare_benchmark_ground_truth(emb_4d, cdl_3d, annual_crops=ann_c, perennials=per_c)
        land_px = int(np.sum(np.isfinite(emb_4d[..., 0])))
        e_050 = round(0.50 * sigma_obs, 4)
        e_100 = round(1.00 * sigma_obs, 4)

        s_entry = data["lpcodecd_sites"][prefix]
        methods_out = s_entry["methods"]

        # Update table methods with exact pinv(B_dec) white-error projection
        for mkey, mat_blk in [("Matryoshka-BlockKLT+LPD-0.5sig", True), ("GlobalPCA+LPD-0.5sig-SubDith", False)]:
            tot_b, rec_4d, meta = eval_store_pca_lpcodecd(emb_4d, e_max=e_050, dither="auto", matryoshka_blocks=mat_blk)
            m = bt.evaluate_downstream_tasks(emb_4d, rec_4d, cdl_3d, pre)
            terr, ac1 = spatial_terracing_and_ac1(rec_4d[1], emb_4d[1])
            bpx = tot_b / land_px
            methods_out[mkey] = {
                "compressed_bytes": int(tot_b),
                "land_bytes_per_px": round(bpx, 2),
                "land_ratio_vs_f32": round(512.0 / bpx, 2),
                "terracing_pct": round(terr, 4),
                "spatial_err_ac1": round(ac1, 4),
                **meta,
                **m,
            }
            print(
                f"  {mkey:32s}: {bpx:6.2f} B/px | RMSE={m['rmse']:.4f} | R@10={m['prefixes']['K128']['recall_at_10']:.3f} | "
                f"Pool256={m['parcel_pooling_excess_vs_iid']['M_256_511']:.2f}x | AC1={ac1:+.4f}"
            )

        # Regime 1: Direct LPCodec2 (K=128, dithered, independent bounded white error)
        rd_dith = []
        for em in (0.004, 0.008, 0.015, 0.025, e_050, 0.075, e_100, 0.14, 0.20, 0.28, 0.40, 0.55):
            tb, r4, _ = fast_holistic_chunks_4d(emb_4d, e_max=em, dither="auto", k_prefix=128)
            ms = fast_rmse_and_recall(emb_4d, r4, pre)
            terr_s, ac1_s = spatial_terracing_and_ac1(r4[1], emb_4d[1])
            rd_dith.append({
                "K": 128, "e_max": round(em, 4), "land_bytes_per_px": round(tb / land_px, 3),
                "rmse": round(ms["rmse"], 4), "max_abs_err": round(ms["max_abs_err"], 4),
                "recall_k128": round(ms["recall_k128"], 4), "terracing_pct": round(terr_s, 3), "spatial_err_ac1": round(ac1_s, 4),
            })

        # Regime 2: Full-rank Chunk-PCA 1x128^2 + LPCodec2 (R=128, dithered + pinv, uncorrelated white error)
        pca_dith = []
        for em in (0.004, 0.008, 0.015, 0.025, e_050, 0.075, e_100, 0.15, 0.22, 0.32, 0.45, 0.65):
            bt_d = 2e-4 if em <= 0.005 else 1e-3
            pb_s, prec_s, pmeta_s = eval_store_pca_lpcodecd(emb_4d, e_max=em, dither="auto", r_comp=128, basis_emax=bt_d)
            ms = fast_rmse_and_recall(emb_4d, prec_s, pre)
            terr_s, ac1_s = spatial_terracing_and_ac1(prec_s[1], emb_4d[1])
            pca_dith.append({
                "R": 128, "basis_emax": bt_d, "e_max": round(em, 4),
                "land_bytes_per_px": round(pb_s / land_px, 3),
                "basis_bytes_per_px": round(pmeta_s["basis_bytes"] / land_px, 3),
                "mean_r_active": pmeta_s["mean_r_active"],
                "rmse": round(ms["rmse"], 4), "max_abs_err": round(ms["max_abs_err"], 4),
                "recall_k128": round(ms["recall_k128"], 4), "terracing_pct": round(terr_s, 3), "spatial_err_ac1": round(ac1_s, 4),
            })

        # Regime 3a: Direct LPCodec2 (K, tau) Matryoshka schedules (RMSE schedule & Recall@10 schedule)
        rd_pareto_rmse = []
        for em in (0.55, 0.40, 0.32, 0.22, 0.14, e_100, 0.075, e_050, 0.025, 0.015, 0.008, 0.004):
            tb, r4, _ = fast_holistic_chunks_4d(emb_4d, e_max=em, dither="none", k_prefix=128)
            ms = fast_rmse_and_recall(emb_4d, r4, pre)
            terr_s, ac1_s = spatial_terracing_and_ac1(r4[1], emb_4d[1])
            rd_pareto_rmse.append({
                "K": 128, "e_max": round(em, 4), "land_bytes_per_px": round(tb / land_px, 3),
                "rmse": round(ms["rmse"], 4), "max_abs_err": round(ms["max_abs_err"], 4),
                "recall_k128": round(ms["recall_k128"], 4), "terracing_pct": round(terr_s, 3), "spatial_err_ac1": round(ac1_s, 4),
            })

        rd_pareto_recall = []
        for kp, em in DIRECT_RECALL_SCHEDULE:
            tb, r4, _ = fast_holistic_chunks_4d(emb_4d, e_max=em, dither="none", k_prefix=kp)
            ms = fast_rmse_and_recall(emb_4d, r4, pre)
            terr_s, ac1_s = spatial_terracing_and_ac1(r4[1], emb_4d[1])
            rd_pareto_recall.append({
                "K": kp, "e_max": round(em, 4), "land_bytes_per_px": round(tb / land_px, 3),
                "rmse": round(ms["rmse"], 4), "max_abs_err": round(ms["max_abs_err"], 4),
                "recall_k128": round(ms["recall_k128"], 4), "terracing_pct": round(terr_s, 3), "spatial_err_ac1": round(ac1_s, 4),
            })

        # Regime 3b: Chunk-PCA 1x128^2 + LPCodec2 (R, basis_tau, tau) schedule (plus e=0.22 R=128 for RGB panel)
        pca_pareto = []
        for rc, bt_e, em in [*PCA_PARETO_SCHEDULE, (128, 1e-3, 0.22)]:
            pb_s, prec_s, pmeta_s = eval_store_pca_lpcodecd(emb_4d, e_max=em, dither="none", r_comp=rc, basis_emax=bt_e)
            ms = fast_rmse_and_recall(emb_4d, prec_s, pre)
            terr_s, ac1_s = spatial_terracing_and_ac1(prec_s[1], emb_4d[1])
            pca_pareto.append({
                "R": rc, "basis_emax": bt_e, "e_max": round(em, 4),
                "land_bytes_per_px": round(pb_s / land_px, 3),
                "basis_bytes_per_px": round(pmeta_s["basis_bytes"] / land_px, 3),
                "mean_r_active": pmeta_s["mean_r_active"],
                "rmse": round(ms["rmse"], 4), "max_abs_err": round(ms["max_abs_err"], 4),
                "recall_k128": round(ms["recall_k128"], 4), "terracing_pct": round(terr_s, 3), "spatial_err_ac1": round(ac1_s, 4),
            })
        pca_sweep_undith_legacy = [p for p in pca_pareto if p["R"] == 128]
        # Keep strict monotone Pareto envelope on WI/CA over the locked schedule points
        pca_pareto_clean = []
        best_r = 1e9
        for pt in sorted([p for p in pca_pareto if not (p["R"] == 128 and abs(p["e_max"] - 0.22) < 1e-6)], key=lambda x: x["land_bytes_per_px"]):
            if pt["rmse"] < best_r - 1e-4:
                best_r = pt["rmse"]
                pca_pareto_clean.append(pt)

        # Regime 3c & 3d: RVQ / Tessera-VQ and FAISS PQ out-of-sample Pareto schedules (reuse cached WI VQ curves when already present)
        if prefix == "wi_driftless":
            rvq_pareto = s_entry.get("rvq_pareto_opt") or _eval_rvq_schedule_4d(emb_4d, pre, land_px, RVQ_PARETO_SCHEDULE)
            pq_pareto = s_entry.get("pq_pareto_opt") or _eval_pq_schedule_4d(emb_4d, pre, land_px, PQ_PARETO_SCHEDULE)
            s_entry["rvq_pareto_opt"] = rvq_pareto
            s_entry["pq_pareto_opt"] = pq_pareto
        else:
            rvq_pareto = data["vq_crossover"][prefix]["rvq_multistage_sweep"]
            pq_pareto = data["vq_crossover"][prefix]["pq_subspace_sweep"]

        s_entry["rd_sweep_dith"] = rd_dith
        s_entry["rd_sweep_undith"] = [p for p in rd_pareto_rmse if p["K"] == 128]
        s_entry["rd_pareto_rmse"] = [p for p in rd_pareto_rmse if p["K"] == 128]
        s_entry["rd_pareto_recall"] = rd_pareto_recall
        s_entry["pca_sweep_dith"] = pca_dith
        s_entry["pca_sweep_undith"] = pca_sweep_undith_legacy
        s_entry["pca_pareto_opt"] = pca_pareto_clean

        s_entry["pareto_crossovers"] = {
            "rvq_vs_direct_white": {
                "rmse": bt.interpolate_lograte_crossover(rd_dith, rvq_pareto, "rmse"),
                "recall_k128": bt.interpolate_lograte_crossover(rd_dith, rvq_pareto, "recall_k128"),
            },
            "rvq_vs_pca_white": {
                "rmse": bt.interpolate_lograte_crossover(pca_dith, rvq_pareto, "rmse"),
                "recall_k128": bt.interpolate_lograte_crossover(pca_dith, rvq_pareto, "recall_k128"),
            },
            "rvq_vs_direct_dist": {
                "rmse": bt.interpolate_lograte_crossover(s_entry["rd_pareto_rmse"], rvq_pareto, "rmse"),
                "recall_k128": bt.interpolate_lograte_crossover(rd_pareto_recall, rvq_pareto, "recall_k128"),
            },
            "rvq_vs_pca_dist": {
                "rmse": bt.interpolate_lograte_crossover(pca_pareto_clean, rvq_pareto, "rmse"),
                "recall_k128": bt.interpolate_lograte_crossover(pca_pareto_clean, rvq_pareto, "recall_k128"),
            },
            "pq_vs_pca_white": {
                "rmse": bt.interpolate_lograte_crossover(pca_dith, pq_pareto, "rmse"),
                "recall_k128": bt.interpolate_lograte_crossover(pca_dith, pq_pareto, "recall_k128"),
            },
            "pq_vs_pca_dist": {
                "rmse": bt.interpolate_lograte_crossover(pca_pareto_clean, pq_pareto, "rmse"),
                "recall_k128": bt.interpolate_lograte_crossover(pca_pareto_clean, pq_pareto, "recall_k128"),
            },
        }
        print(f"  [{prefix}] 3-Regime crossovers:", json.dumps(s_entry["pareto_crossovers"], indent=2))

    JSON_PATH.write_text(json.dumps(data, indent=2) + "\n")
    print(f"\nUpdated {JSON_PATH} in {time.perf_counter() - t0:.1f}s; rendering figures...")
    render_only_from_json()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Update TESSERA v2 LPCodec2 study and render figures.")
    ap.add_argument("--render-only", action="store_true", help="Only re-render figures from existing JSON + 2020 npz.")
    ap.add_argument("--update-pca-only", action="store_true", help="Recompute only Chunk-Local PCA (1x128x128) entries/sweeps and re-render.")
    cli_args = ap.parse_args()
    if cli_args.render_only:
        render_only_from_json()
    elif cli_args.update_pca_only:
        update_pca_only_and_render()
    else:
        main()
