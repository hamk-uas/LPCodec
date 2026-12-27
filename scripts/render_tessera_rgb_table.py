#!/usr/bin/env python3
"""Render full `B/px (b/el)` vs. compression-method visual comparison tables for the
TESSERA v2 case study using the exact error-statistical regime configurations from
Figures 2(a) & 2(b), styled similarly to the paper's `visual_2x2_chunks` RGB grid.

For every continuous-`tau` LPCodec2 / Chunk-PCA column, `tau` is binary-searched on the
2020 cube so every column tightly matches each row's target `B/px` (`1`, `4`, `16`, `30`,
`40 B/px`). For discrete `Multi-Stage RVQ` and `FAISS PQ`, exact integer stage counts `S`
and `(tile_p, M, k)` candidates are evaluated to match each target `B/px` closely.

Outputs (light & GitHub dark PNG + SVG):
  - `docs/images/tessera_v2_rgb_comparison_a_wi.{png,svg}` & `-dark.{png,svg}`
  - `docs/images/tessera_v2_rgb_comparison_b_ca.{png,svg}` & `-dark.{png,svg}`
"""

from __future__ import annotations

import io
import math
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import lpcodec
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lpcodec import Dither, Tolerance

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import bench_tessera_v2_case_study as bt  # noqa: E402
import exp_tessera_pca_locality_search as loc  # noqa: E402
from svg_theme import save_light_and_dark_png  # noqa: E402

CACHE_DIR = ROOT / "tmp" / "tessera_case_study"
OUT_DIR = ROOT / "docs" / "images"

# 7 compression-method columns matching Figures 2(a) & 2(b) verbatim (with exact curve colors):
METHOD_COLUMNS: list[tuple[str, str, str, str]] = [
    ("rd_sweep_dith", "direct_dith", "Direct LPCodec2\n(R1: K=128 Indep.)", "#1d4ed8"),
    ("rd_pareto_rmse", "direct_undith", "Direct LPCodec2\n(R3: K=128 Undith)", "#0284c7"),
    ("rd_pareto_recall", "direct_matryoshka", "Direct LPCodec2\n(R3: Matryoshka K,τ)", "#0284c7"),
    ("pca_sweep_dith", "pca_dith", "Chunk-PCA 128² +\nLPCodec2 (R2: Uncorr.)", "#059669"),
    ("pca_pareto_opt", "pca_undith", "Chunk-PCA 128² +\nLPCodec2 (R3: R,τ)", "#10b981"),
    ("rvq_pareto_opt", "rvq", "Multi-Stage RVQ\n(R3: Tessera-VQ)", "#e11d48"),
    ("pq_pareto_opt", "pq", "FAISS PQ\n(R3: Product Quant.)", "#9333ea"),
]

TARGET_ROWS_BPX: list[tuple[float, str]] = [
    (1.0, "~1 B/px\n(~0.06 b/el)\n(~512×)"),
    (4.0, "~4 B/px\n(~0.25 b/el)\n(~128×)"),
    (16.0, "~16 B/px\n(~1.00 b/el)\n(~32×)"),
    (30.0, "~30 B/px\n(~1.88 b/el)\n(~17×)"),
    (40.0, "~40 B/px\n(~2.50 b/el)\n(~13×)"),
]

# Out-of-sample Pareto-optimal prefix K (Matryoshka) and PCA rank R per target B/px
MATRYOSHKA_K_BY_TARGET: dict[float, int] = {1.0: 8, 4.0: 16, 16.0: 48, 30.0: 96, 40.0: 128}
PCA_R_BY_TARGET: dict[float, tuple[int, float]] = {
    1.0: (6, 3e-3),
    4.0: (16, 1e-3),
    16.0: (48, 1e-3),
    30.0: (128, 1e-3),
    40.0: (128, 1e-3),
}

# Candidate discrete (tile_p, M, k) PQ configs around each target B/px
PQ_CANDIDATES_BY_TARGET: dict[float, list[tuple[int, int, int]]] = {
    1.0: [(512, 2, 64), (512, 2, 128), (256, 1, 256)],
    4.0: [(512, 8, 64), (256, 8, 64), (512, 8, 128)],
    16.0: [(512, 32, 64), (256, 32, 48), (512, 32, 96)],
    30.0: [(512, 64, 32), (256, 64, 32), (512, 64, 48), (256, 32, 256)],
    40.0: [(256, 64, 64), (512, 64, 96), (512, 64, 128)],
}


def compute_locked_rgb_bounds(ref_2020: np.ndarray) -> list[tuple[float, float]]:
    valid = np.isfinite(ref_2020[..., 0])
    bounds = []
    for ch in range(3):
        lo, hi = np.percentile(ref_2020[:, :, ch][valid], [2.0, 98.0])
        bounds.append((float(lo), float(hi)))
    return bounds


def apply_locked_rgb(emb_hwc: np.ndarray, bounds: list[tuple[float, float]]) -> np.ndarray:
    h, w, _ = emb_hwc.shape
    water = ~np.isfinite(emb_hwc[..., 0])
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for ch in range(3):
        lo, hi = bounds[ch]
        rgb[:, :, ch] = np.clip((emb_hwc[:, :, ch] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    if np.any(water):
        rgb[water] = np.array([0.09, 0.22, 0.38], dtype=np.float32)
    return rgb


def select_diverse_crop_origin(
    ref_2020: np.ndarray,
    cdl_2020: np.ndarray,
    crop_sz: int = 128,
    want_water_frac: tuple[float, float] = (0.0, 1.0),
) -> tuple[int, int]:
    h, w, _ = ref_2020.shape
    water = ~np.isfinite(ref_2020[..., 0])
    best_score = -1.0
    best_rc = (128, 128)
    for r0 in range(0, h - crop_sz + 1, 32):
        for c0 in range(0, w - crop_sz + 1, 32):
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


def terracing_pct(cand_2020: np.ndarray, ref_2020: np.ndarray) -> float:
    valid = np.isfinite(ref_2020[..., 0])
    mh = valid[:, :-1] & valid[:, 1:]
    return float(100.0 * np.mean((cand_2020[:, :-1, :] == cand_2020[:, 1:, :])[mh]))


def eval_direct_2020(emb: np.ndarray, k_pre: int, tau: float, dmode: str) -> tuple[float, np.ndarray]:
    h, w, d = emb.shape
    valid = np.isfinite(emb[..., 0])
    land_px = int(valid.sum())
    rec = np.zeros_like(emb)
    rec[~valid] = np.nan
    tol = Tolerance.absolute(float(tau))

    def _blk(rc: tuple[int, int]) -> tuple[int, int, int, np.ndarray]:
        r0, c0 = rc
        v_sub = valid[r0 : r0 + 128, c0 : c0 + 128]
        out = np.zeros((128, 128, d), dtype=np.float32)
        out[~v_sub] = np.nan
        if not np.any(v_sub):
            return r0, c0, 0, out
        sub_bf = np.ascontiguousarray(emb[r0 : r0 + 128, c0 : c0 + 128, :k_pre].transpose(2, 0, 1))
        dec_bf = np.empty_like(sub_bf)
        nb = 0
        for b0 in range(0, k_pre, 16):
            b1 = min(k_pre, b0 + 16)
            eb = lpcodec.encode(
                np.ascontiguousarray(sub_bf[b0:b1]),
                tolerance=tol,
                nodata="nan",
                subchunk_shape=[1, 64, 64],
                dither=dmode,
                preserve_zero_in_lossy=False,
                num_threads=1,
            )
            nb += len(eb)
            dec_bf[b0:b1] = lpcodec.decode(eb, num_threads=1)
        out[:, :, :k_pre] = dec_bf.transpose(1, 2, 0)
        return r0, c0, nb, out

    tasks = [(r0, c0) for r0 in range(0, h, 128) for c0 in range(0, w, 128)]
    tot_b = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        for r0, c0, nb, blk_rec in pool.map(_blk, tasks):
            tot_b += nb
            rec[r0 : r0 + 128, c0 : c0 + 128] = blk_rec
    return tot_b / land_px, rec


def precompute_pca_blocks(emb: np.ndarray) -> list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]]:
    h, w, d = emb.shape
    valid = np.isfinite(emb[..., 0])
    blocks = []
    for r0 in range(0, h, 128):
        for c0 in range(0, w, 128):
            v_sub = valid[r0 : r0 + 128, c0 : c0 + 128]
            if not np.any(v_sub):
                continue
            sub_hw = emb[r0 : r0 + 128, c0 : c0 + 128]
            fv = sub_hw[v_sub].astype(np.float64)
            mu = fv.mean(axis=0).astype(np.float32)
            mu_b = lpcodec.encode(mu, num_threads=1)
            mu_d = lpcodec.decode(mu_b, num_threads=1).astype(np.float64)
            if fv.shape[0] >= 2:
                _, _, vt = np.linalg.svd(fv - mu_d, full_matrices=False)
                q_full = np.eye(d, dtype=np.float64)
                q_full[: vt.shape[0], :] = vt
            else:
                q_full = np.eye(d, dtype=np.float64)
            blocks.append((r0, c0, v_sub, fv, mu_d, len(mu_b), q_full.astype(np.float32)))
    return blocks


def eval_pca_2020(
    emb: np.ndarray,
    pca_blocks: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]],
    r_comp: int,
    tau: float,
    dmode: str,
    basis_tau: float = 1e-3,
) -> tuple[float, np.ndarray]:
    _, _, d = emb.shape
    valid = np.isfinite(emb[..., 0])
    land_px = int(valid.sum())
    rec = np.full_like(emb, np.nan)
    tol_s = Tolerance.absolute(float(tau))
    tol_b = Tolerance.absolute(float(basis_tau))

    def _blk(item: tuple[int, int, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]) -> tuple[int, int, int, np.ndarray]:
        r0, c0, v_sub, fv, mu_d, mu_len, q_full = item
        q_sub = np.ascontiguousarray(q_full[:r_comp])
        bb = lpcodec.encode(q_sub, tolerance=tol_b, dither=Dither.none(), preserve_zero_in_lossy=True, num_threads=1)
        bd = lpcodec.decode(bb, num_threads=1).astype(np.float64)
        b_len = len(bb)
        binv = np.linalg.pinv(bd, rcond=1e-4)
        proj_v = (fv - mu_d) @ binv

        if dmode == "none":
            abs_mx = np.max(np.abs(proj_v), axis=0) if proj_v.shape[0] > 0 else np.zeros((r_comp,))
            nz = np.where(abs_mx >= tau)[0]
            r_act = int(nz[-1] + 1) if len(nz) > 0 else 0
            if r_act == 0:
                blk_rec = np.full((128, 128, d), np.nan, dtype=np.float32)
                blk_rec[v_sub] = mu_d.astype(np.float32)
                return r0, c0, mu_len, blk_rec
            if r_act < r_comp:
                q_p = q_sub.copy()
                q_p[r_act:, :] = 0.0
                bb_p = lpcodec.encode(q_p, tolerance=tol_b, dither=Dither.none(), preserve_zero_in_lossy=True, num_threads=1)
                b_len = len(bb_p)
                bd = lpcodec.decode(bb_p, num_threads=1)[:r_act].astype(np.float64)
                binv = np.linalg.pinv(bd, rcond=1e-4)
                proj_v = (fv - mu_d) @ binv
        else:
            r_act = r_comp

        sc_act = np.full((r_act, 128, 128), np.nan, dtype=np.float32)
        sc_act[:, v_sub] = proj_v.T.astype(np.float32)
        sd_full = np.empty((r_act, 128, 128), dtype=np.float32)
        sc_b = 0
        for b0 in range(0, r_act, 16):
            b1 = min(r_act, b0 + 16)
            eb = lpcodec.encode(
                np.ascontiguousarray(sc_act[b0:b1]),
                tolerance=tol_s,
                nodata="nan",
                subchunk_shape=[1, 64, 64],
                dither=dmode,
                preserve_zero_in_lossy=False,
                num_threads=1,
            )
            sc_b += len(eb)
            sd_full[b0:b1] = lpcodec.decode(eb, num_threads=1)
        sd_v = sd_full[:, v_sub].T.astype(np.float64)
        blk_rec = np.full((128, 128, d), np.nan, dtype=np.float32)
        blk_rec[v_sub] = (sd_v @ bd + mu_d).astype(np.float32)
        return r0, c0, mu_len + b_len + sc_b, blk_rec

    tot_b = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        for r0, c0, nb, blk_rec in pool.map(_blk, pca_blocks):
            tot_b += nb
            rec[r0 : r0 + 128, c0 : c0 + 128] = blk_rec
    return tot_b / land_px, rec


def search_tau_for_target_bpx(
    target_bpx: float,
    lo_tau: float,
    hi_tau: float,
    eval_fn: Callable[[float], tuple[float, np.ndarray]],
    iters: int = 11,
) -> tuple[float, float, np.ndarray] | tuple[None, float, None]:
    """Log-space binary search on `tau` (larger `tau` => lower `B/px`).
    Returns `(None, floor_bpx, None)` if even `hi_tau` cannot get within 15% of `target_bpx`."""
    b_hi, rec_hi = eval_fn(hi_tau)
    if b_hi > target_bpx * 1.15:
        return None, b_hi, None
    best = (hi_tau, b_hi, rec_hi)
    best_diff = abs(b_hi - target_bpx)
    a, b = math.log(lo_tau), math.log(hi_tau)
    for _ in range(iters):
        mid_log = 0.5 * (a + b)
        tau = math.exp(mid_log)
        got, rec = eval_fn(tau)
        diff = abs(got - target_bpx)
        if diff < best_diff:
            best_diff = diff
            best = (tau, got, rec)
        if got > target_bpx:
            a = mid_log
        else:
            b = mid_log
        if best_diff <= max(0.03, 0.012 * target_bpx):
            break
    return best


def eval_rvq_targets(emb: np.ndarray, targets: list[float]) -> dict[float, tuple[float, np.ndarray, str]]:
    """Run incremental single-pass RVQ on `tile_p=512` (`k1=20` for 1-3 stages and `k1=256` up to 44 stages)
    and select the exact integer stage `S` closest to each target `B/px`."""
    h, w, d = emb.shape
    valid = np.isfinite(emb[..., 0])
    land_px = int(valid.sum())
    candidates: list[tuple[float, np.ndarray, str]] = []

    for k1, s_max in ((20, 3), (256, 44)):
        tile_p = 512
        v = valid
        fv = emb[v].copy()
        acc = np.zeros((tile_p, tile_p, d), dtype=np.float32)
        kw: dict[str, Any] = {"v": np.packbits(v.ravel())} if not np.all(v) else {}
        for si in range(s_max):
            k = k1 if si == 0 else 256
            cb = bt.kmeans_fit(fv, min(k, fv.shape[0]), seed=42 + si, n_iter=15)
            iv = bt.assign_blocked(fv, cb)
            q, lo, hi = bt.quantize_codebook_uint8(cb[None])
            cb_r = bt.dequantize_codebook_uint8(q, lo, hi)[0]
            fv = (fv - cb_r[iv]).astype(np.float32)
            idx_plane = np.zeros((tile_p, tile_p), dtype=np.uint8)
            idx_plane[v] = iv.astype(np.uint8)
            kw[f"q{si}"], kw[f"lo{si}"], kw[f"hi{si}"], kw[f"i{si}"] = q, lo, hi, idx_plane
            acc = acc + cb_r[idx_plane]
            s_now = si + 1
            est_bpx = s_now * (1.02 if land_px < 220_000 else 0.94)
            if s_now <= 6 or any(abs(est_bpx - t) < 4.0 for t in targets):
                buf = io.BytesIO()
                np.savez_compressed(buf, **kw)
                bpx = len(buf.getvalue()) / land_px
                rec = np.where(v[..., None], acc, np.float32(np.nan)) if not np.all(v) else acc.copy()
                candidates.append((bpx, rec, f"p512,S={s_now},k1={k1}"))

    out: dict[float, tuple[float, np.ndarray, str]] = {}
    for tbpx in targets:
        best = min(candidates, key=lambda c: abs(c[0] - tbpx))
        out[tbpx] = best
    return out


def eval_pq_one(emb: np.ndarray, tile_p: int, m_sub: int, k: int) -> tuple[float, np.ndarray]:
    h, w, d = emb.shape
    valid = np.isfinite(emb[..., 0])
    land_px = int(valid.sum())
    d_sub = d // m_sub
    ny, nx = h // tile_p, w // tile_p
    rec = np.full_like(emb, np.nan)

    def _tile(ty_tx: tuple[int, int]) -> tuple[int, int, int, np.ndarray | None]:
        ty, tx = ty_tx
        v = valid[ty * tile_p : (ty + 1) * tile_p, tx * tile_p : (tx + 1) * tile_p]
        if not np.any(v):
            return ty, tx, 0, None
        fv = emb[ty * tile_p : (ty + 1) * tile_p, tx * tile_p : (tx + 1) * tile_p][v]
        k_eff = min(k, fv.shape[0])
        cbooks = np.zeros((m_sub, k_eff, d_sub), dtype=np.float32)
        ix = np.zeros((m_sub, tile_p, tile_p), dtype=np.uint8)
        rt = np.zeros((tile_p, tile_p, d), dtype=np.float32)
        for mi in range(m_sub):
            sub_v = np.ascontiguousarray(fv[:, mi * d_sub : (mi + 1) * d_sub])
            cb = bt.kmeans_fit(sub_v, k_eff, seed=100 + mi, n_iter=15)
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
        nb = len(buf.getvalue())
        for mi in range(m_sub):
            cm = bt.dequantize_codebook_uint8(cq[mi : mi + 1], clo[mi : mi + 1], chi[mi : mi + 1])[0]
            rt[:, :, mi * d_sub : (mi + 1) * d_sub] = cm[ix[mi]]
        if not np.all(v):
            rt = np.where(v[..., None], rt, np.float32(np.nan))
        return ty, tx, nb, rt

    tot_b = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for ty, tx, nb, rt in pool.map(_tile, [(ty, tx) for ty in range(ny) for tx in range(nx)]):
            tot_b += nb
            if rt is not None:
                rec[ty * tile_p : (ty + 1) * tile_p, tx * tile_p : (tx + 1) * tile_p] = rt
    return tot_b / land_px, rec


def render_site_table(
    site_prefix: str,
    mask_water: bool,
    want_wf: tuple[float, float],
    out_stem: str,
    sec_title: str,
) -> None:
    t0 = time.perf_counter()
    z20 = np.load(CACHE_DIR / f"{site_prefix}_2020_raw_and_emb.npz")
    cdl20 = z20["cdl"].copy()
    emb20 = z20["emb_large"].astype(np.float32, copy=True)
    if mask_water:
        emb20[cdl20 == 111] = np.nan
    valid = np.isfinite(emb20[..., 0])

    bounds = compute_locked_rgb_bounds(emb20)
    r0, c0 = select_diverse_crop_origin(emb20, cdl20, crop_sz=128, want_water_frac=want_wf)
    cache_pkl = CACHE_DIR / f"{site_prefix}_v2_rgb_table_cache.pkl"
    print(f"\n=== Rendering {out_stem} ({site_prefix}, crop y={r0}..{r0+128}, x={c0}..{c0+128}) ===", flush=True)

    if "--render-only" in sys.argv and cache_pkl.exists():
        cell_data = pickle.loads(cache_pkl.read_bytes())
        print(f"Loaded cached cell data from {cache_pkl}", flush=True)
    else:
        prep = loc.prepare_nonlocal_recall_queries(emb20, n_queries=500, seed=20261226)
        pca_blocks = precompute_pca_blocks(emb20)
        targets = [t for t, _ in TARGET_ROWS_BPX]
        rvq_by_target = eval_rvq_targets(emb20, targets)

        cell_data: dict[tuple[int, int], Any] = {}

        def _score_and_store(ri: int, ci: int, kind: str, tbpx: float, bpx: float, rec: np.ndarray, note: str = "") -> None:
            diff = rec[valid] - emb20[valid]
            rmse = float(np.sqrt(np.mean(diff * diff)))
            r10 = float(loc.eval_nonlocal_recall10(rec, prep))
            terr = terracing_pct(rec, emb20)
            cell_data[(ri, ci)] = (bpx, rmse, r10, terr, rec[r0 : r0 + 128, c0 : c0 + 128, :3].copy())
            print(
                f"  row={tbpx:4.0f} col={ci} ({kind:17s}): {bpx:5.2f} B/px ({bpx/16:5.2f} b/el) | "
                f"RMSE={rmse:6.3f} | R@10={r10:.2f} | Terr={terr:5.2f}% {note}",
                flush=True,
            )

        for ci, (_sched_key, kind, _lbl, _col_hex) in enumerate(METHOD_COLUMNS):
            for ri, (tbpx, _rlbl) in enumerate(TARGET_ROWS_BPX):
                if kind == "direct_dith":
                    tau, got, rec = search_tau_for_target_bpx(
                        tbpx, 0.01, 45.0, lambda t: eval_direct_2020(emb20, 128, t, "auto")
                    )
                    if tau is None:
                        cell_data[(ri, ci)] = ("FLOOR", got)
                        print(f"  row={tbpx:4.0f} col={ci} ({kind:17s}): FLOOR {got:.2f} B/px", flush=True)
                    else:
                        assert rec is not None
                        _score_and_store(ri, ci, kind, tbpx, got, rec, f"[tau={tau:.3f}]")
                elif kind == "direct_undith":
                    tau, got, rec = search_tau_for_target_bpx(
                        tbpx, 0.01, 8.0, lambda t: eval_direct_2020(emb20, 128, t, "none")
                    )
                    if tau is None:
                        cell_data[(ri, ci)] = ("FLOOR", got)
                        print(f"  row={tbpx:4.0f} col={ci} ({kind:17s}): FLOOR {got:.2f} B/px", flush=True)
                    else:
                        assert rec is not None
                        _score_and_store(ri, ci, kind, tbpx, got, rec, f"[tau={tau:.3f}]")
                elif kind == "direct_matryoshka":
                    k_pre = MATRYOSHKA_K_BY_TARGET[tbpx]
                    tau, got, rec = search_tau_for_target_bpx(
                        tbpx, 0.005, 4.0, lambda t, k=k_pre: eval_direct_2020(emb20, k, t, "none")
                    )
                    if tau is None:
                        cell_data[(ri, ci)] = ("FLOOR", got)
                        print(f"  row={tbpx:4.0f} col={ci} ({kind:17s}): FLOOR {got:.2f} B/px", flush=True)
                    else:
                        assert rec is not None
                        _score_and_store(ri, ci, kind, tbpx, got, rec, f"[K={k_pre},tau={tau:.3f}]")
                elif kind == "pca_dith":
                    tau, got, rec = search_tau_for_target_bpx(
                        tbpx, 0.005, 35.0, lambda t: eval_pca_2020(emb20, pca_blocks, 128, t, "auto", 1e-3)
                    )
                    if tau is None:
                        cell_data[(ri, ci)] = ("FLOOR", got)
                        print(f"  row={tbpx:4.0f} col={ci} ({kind:17s}): FLOOR {got:.2f} B/px", flush=True)
                    else:
                        assert rec is not None
                        _score_and_store(ri, ci, kind, tbpx, got, rec, f"[tau={tau:.3f}]")
                elif kind == "pca_undith":
                    r_comp, btau = PCA_R_BY_TARGET[tbpx]
                    tau, got, rec = search_tau_for_target_bpx(
                        tbpx, 0.005, 3.0, lambda t, rc=r_comp, bt_=btau: eval_pca_2020(emb20, pca_blocks, rc, t, "none", bt_)
                    )
                    if tau is None:
                        cell_data[(ri, ci)] = ("FLOOR", got)
                        print(f"  row={tbpx:4.0f} col={ci} ({kind:17s}): FLOOR {got:.2f} B/px", flush=True)
                    else:
                        assert rec is not None
                        _score_and_store(ri, ci, kind, tbpx, got, rec, f"[R={r_comp},tau={tau:.3f}]")
                elif kind == "rvq":
                    bpx, rec, tag = rvq_by_target[tbpx]
                    _score_and_store(ri, ci, kind, tbpx, bpx, rec, f"[{tag}]")
                elif kind == "pq":
                    best_pq = None
                    for tp, m_sub, k in PQ_CANDIDATES_BY_TARGET[tbpx]:
                        bpx_c, rec_c = eval_pq_one(emb20, tp, m_sub, k)
                        if best_pq is None or abs(bpx_c - tbpx) < abs(best_pq[0] - tbpx):
                            best_pq = (bpx_c, rec_c, f"p{tp},M={m_sub},k={k}")
                    assert best_pq is not None
                    _score_and_store(ri, ci, kind, tbpx, best_pq[0], best_pq[1], f"[{best_pq[2]}]")

        cache_pkl.write_bytes(pickle.dumps(cell_data))
        print(f"Saved cell cache to {cache_pkl}", flush=True)

    # Render square-cell grid with identical horizontal & vertical gaps (matching `visual_2x2_chunks.png`)
    ncols = 1 + len(METHOD_COLUMNS)
    nrows = len(TARGET_ROWS_BPX)
    cell_in = 1.98
    gap_in = 0.34
    left_in, right_in = 1.06, 0.14
    bottom_in, top_in = 0.12, 1.38
    fig_w = left_in + ncols * cell_in + (ncols - 1) * gap_in + right_in
    fig_h = bottom_in + nrows * cell_in + (nrows - 1) * gap_in + top_in

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), dpi=180)
    fig.subplots_adjust(
        left=left_in / fig_w,
        right=1.0 - right_in / fig_w,
        bottom=bottom_in / fig_h,
        top=1.0 - top_in / fig_h,
        wspace=gap_in / cell_in,
        hspace=gap_in / cell_in,
    )
    fig.suptitle(
        f"{sec_title} (crop @ y={r0}..{r0+128}, x={c0}..{c0+128})\n"
        "(1.28 km × 1.28 km at 10 m resolution · [ch0, ch1, ch2] locked ground-truth RGB · outer red ticks mark 128×128 chunk seams)",
        fontsize=11.4,
        fontweight="bold",
        y=0.985,
    )

    full_rgb = apply_locked_rgb(emb20[:, :, :3], bounds)
    orig_zoom = apply_locked_rgb(emb20[r0 : r0 + 128, c0 : c0 + 128, :3], bounds)
    yt_seam = [g - r0 - 0.5 for g in (128, 256, 384) if r0 < g < r0 + 128]
    xt_seam = [g - c0 - 0.5 for g in (128, 256, 384) if c0 < g < c0 + 128]

    for ri, (_tbpx, row_lbl) in enumerate(TARGET_ROWS_BPX):
        ax0 = axes[ri, 0]
        if ri == 0:
            ax0.imshow(full_rgb, interpolation="nearest")
            for g in (128, 256, 384):
                ax0.axhline(g - 0.5, color="#facc15", ls="--", lw=0.75, alpha=0.80)
                ax0.axvline(g - 0.5, color="#facc15", ls="--", lw=0.75, alpha=0.80)
            ax0.add_patch(
                plt.Rectangle((c0 - 0.5, r0 - 0.5), 128, 128, fill=False, edgecolor="#ef4444", linewidth=1.4)
            )
            ax0.text(
                0.5, 1.20, "Reference Scene\n(FP32 Ground Truth)",
                transform=ax0.transAxes, ha="center", va="bottom", fontsize=8.8, fontweight="bold",
            )
            ax0.set_title("Full 512×512 · Red = Zoom\n512 B/px (32.0 b/el)", fontsize=6.9, pad=3.2, linespacing=1.18)
            ax0.set_xticks([])
            ax0.set_yticks([])
        else:
            ax0.imshow(orig_zoom, interpolation="nearest")
            ax0.set_title("512 B/px (32.0 b/el)\nRMSE 0 · R@10 1.00 · Exact", fontsize=6.9, pad=3.2, linespacing=1.18)
            ax0.set_xticks(xt_seam)
            ax0.set_yticks(yt_seam)
            ax0.set_xticklabels([])
            ax0.set_yticklabels([])
            ax0.tick_params(axis="both", which="both", length=3.2, width=1.1, color="#dc2626", top=True, right=True)
        for sp in ax0.spines.values():
            sp.set_edgecolor("#94a3b8")
            sp.set_linewidth(0.8)
        ax0.set_ylabel(row_lbl, fontsize=8.7, fontweight="bold", labelpad=6)

        for ci, (_sched_key, _kind, col_lbl, col_hex) in enumerate(METHOD_COLUMNS):
            ax = axes[ri, 1 + ci]
            if ri == 0:
                ax.text(
                    0.5, 1.20, col_lbl,
                    transform=ax.transAxes, ha="center", va="bottom", fontsize=8.6, fontweight="bold",
                    color=col_hex,
                )
            entry = cell_data[(ri, ci)]
            if isinstance(entry, tuple) and entry[0] == "FLOOR":
                floor_bpx = float(entry[1])
                ax.set_facecolor("#f1f5f9")
                ax.text(
                    0.5, 0.5,
                    f"—\nStructural floor\n({floor_bpx:.1f} B/px)",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=8.2, color="#64748b", linespacing=1.35,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(" ", fontsize=6.9, pad=3.2)
                for sp in ax.spines.values():
                    sp.set_edgecolor("#cbd5e1")
                    sp.set_linewidth(0.75)
                    sp.set_linestyle("--")
            else:
                bpx, rmse, r10, terr, crop_rec = entry
                ax.imshow(apply_locked_rgb(crop_rec, bounds), interpolation="nearest")
                ax.set_xticks(xt_seam)
                ax.set_yticks(yt_seam)
                ax.set_xticklabels([])
                ax.set_yticklabels([])
                ax.tick_params(axis="both", which="both", length=3.2, width=1.1, color="#dc2626", top=True, right=True)
                bpe = bpx / 16.0
                t_s = f"{terr:.2f}%" if terr < 1.0 else f"{terr:.1f}%"
                bpx_s = f"{bpx:.2f}" if bpx < 10.0 else f"{bpx:.1f}"
                rmse_s = f"{rmse:.1f}" if rmse >= 10.0 else (f"{rmse:.2f}" if rmse >= 1.0 else f"{rmse:.3f}")
                ax.set_title(
                    f"{bpx_s} B/px ({bpe:.2f} b/el) · RMSE {rmse_s}\nR@10 {r10:.2f} · Terrace {t_s}",
                    fontsize=6.8,
                    pad=3.2,
                    linespacing=1.18,
                    color=col_hex,
                )
                for sp in ax.spines.values():
                    sp.set_edgecolor("#94a3b8")
                    sp.set_linewidth(0.8)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_light_and_dark_png(fig, OUT_DIR / out_stem)
    plt.close(fig)
    print(f"Saved {out_stem} (light & dark PNG+SVG) in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    render_site_table(
        "wi_driftless",
        False,
        (0.0, 0.01),
        "tessera_v2_rgb_comparison_a_wi.png",
        "(a) Continental Agricultural Mosaic — Wisconsin Driftless Area (2020, 100% Land)",
    )
    render_site_table(
        "ca_delta",
        True,
        (0.15, 0.40),
        "tessera_v2_rgb_comparison_b_ca.png",
        "(b) Coastal & Estuarine Parcels — California Sacramento–San Joaquin Delta (2020, 31.9% Water)",
    )


if __name__ == "__main__":
    main()
