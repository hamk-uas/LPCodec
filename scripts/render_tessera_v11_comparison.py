#!/usr/bin/env python3
"""Evaluate `Chunk-PCA 128² + LPCodec2`, `Direct LPCodec2`, and `Multi-Stage RVQ`
in-distribution on the 3-year `WI Driftless` `TESSERA v1.1` cube using the exact
same ground-truth protocol (`rel_l2`, `Recall@10`) as the cached `GeoRVQ` (`georvq-tessera-v1.1`)
and `Tessera-VQ` benchmarks, store the curves in `docs/experiments/tessera_v2_case_study.json`,
and render two standalone light/dark figures:
  - `docs/images/tessera_v11_comparison_a_rell2.{png,svg}` & `-dark.{png,svg}`
  - `docs/images/tessera_v11_comparison_b_recall.{png,svg}` & `-dark.{png,svg}`
"""

from __future__ import annotations

import io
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

import lpcodec
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lpcodec import Dither, Tolerance
from scipy.fft import dctn, idctn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import bench_tessera_v2_case_study as bt  # noqa: E402
import update_tessera_lpcodecd_study as up  # noqa: E402
from svg_theme import save_light_and_dark_png  # noqa: E402

CACHE_DIR = ROOT / "tmp" / "tessera_case_study"
JSON_PATH = ROOT / "docs" / "experiments" / "tessera_v2_case_study.json"
OUT_DIR = ROOT / "docs" / "images"


def load_wi_v11() -> tuple[np.ndarray, np.ndarray, dict[str, Any], float]:
    v11_p = CACHE_DIR / "wi_driftless_v11_2019_2021.npz"
    if not v11_p.exists():
        import render_tessera_v11_additional_experiments as r_add
        r_add.ensure_v11_georvq_artifacts()
    v11 = np.load(v11_p)
    q_all = v11["q"]  # (3, 128, 512, 512) int8
    s_all = v11["s"]  # (3, 512, 512) float32
    cdl_cache = CACHE_DIR / "wi_driftless_cdl_2019_2021.npy"
    raw_embs = [CACHE_DIR / f"wi_driftless_{yr}_raw_and_emb.npz" for yr in (2019, 2020, 2021)]
    if all(p.exists() for p in raw_embs):
        cdls = [np.load(p)["cdl"] for p in raw_embs]
    elif cdl_cache.exists():
        cdls = list(np.load(cdl_cache))
    else:
        import prepare_tessera_v2_case_study as prep_v2
        cdls = [
            prep_v2.fetch_cdl_year("EPSG:32615", (670000.0, 4824000.0, 675120.0, 4829120.0), 512, 512, yr)
            for yr in (2019, 2020, 2021)
        ]
        np.save(cdl_cache, np.stack(cdls, 0))
    cdl_3d = np.where(np.isin(np.stack(cdls, 0), [122, 123, 124]), np.uint8(121), np.stack(cdls, 0))
    emb_v11 = np.where(
        np.isfinite(s_all)[:, None, :, :],
        q_all.astype(np.float32) * s_all[:, None, :, :],
        np.float32(np.nan),
    ).transpose(0, 2, 3, 1)  # (3, 512, 512, 128)
    pre = bt.prepare_benchmark_ground_truth(
        emb_v11, cdl_3d, annual_crops={1, 5, 24, 28, 36, 37}, perennials={121, 141, 142, 143, 176, 190}
    )
    comp_rms = float(np.sqrt(np.mean(emb_v11[pre["valid_4d"]].astype(np.float64) ** 2)))
    return emb_v11, cdl_3d, pre, comp_rms


def score_v11(emb_v11: np.ndarray, rec_4d: np.ndarray, pre: dict[str, Any], tot_b: int) -> dict[str, Any]:
    valid_4d = pre["valid_4d"]
    land_px = int(np.sum(valid_4d))
    diff_v = (rec_4d[valid_4d] - emb_v11[valid_4d]).astype(np.float64)
    src_v = emb_v11[valid_4d].astype(np.float64)
    rel_l2 = float(np.mean(np.linalg.norm(diff_v, axis=-1) / np.maximum(np.linalg.norm(src_v, axis=-1), 1e-6)))
    ms = up.fast_rmse_and_recall(emb_v11, rec_4d, pre)
    terr, ac1 = up.spatial_terracing_and_ac1(rec_4d[1], emb_v11[1])
    return {
        "land_bytes_per_px": round(tot_b / land_px, 3),
        "rel_l2": round(rel_l2, 5),
        "rmse": round(ms["rmse"], 5),
        "recall_k128": round(ms["recall_k128"], 4),
        "terracing_pct": round(terr, 3),
        "spatial_err_ac1": round(ac1, 4),
    }


def eval_rvq_v11(emb_4d: np.ndarray, pre: dict[str, Any]) -> list[dict[str, Any]]:
    T, H, W, D = emb_4d.shape
    valid_3d = pre["valid_4d"]
    land_px = int(np.sum(valid_3d))
    out: list[dict[str, Any]] = []
    # Incremental p=512 RVQ for k1=20 (S=1,2) and k1=256 (S=2,4,8,16,32)
    for k1, s_targets in ((20, {1, 2}), (256, {2, 4, 8, 16, 32})):
        s_max = max(s_targets)
        tiles_res = [(t, emb_4d[t].reshape(-1, D).copy()) for t in range(T)]
        tiles_acc = [np.zeros((H, W, D), dtype=np.float32) for _ in range(T)]
        tiles_kw: list[dict[str, Any]] = [{} for _ in range(T)]
        for si in range(s_max):
            k = k1 if si == 0 else 256
            for t in range(T):
                fv = tiles_res[t][1]
                cb = bt.kmeans_fit(fv, min(k, fv.shape[0]), seed=42 + si, n_iter=15)
                iv = bt.assign_blocked(fv, cb)
                q, lo, hi = bt.quantize_codebook_uint8(cb[None])
                cb_r = bt.dequantize_codebook_uint8(q, lo, hi)[0]
                tiles_res[t] = (t, (fv - cb_r[iv]).astype(np.float32))
                idx_plane = iv.reshape(H, W).astype(np.uint8)
                tiles_kw[t][f"q{si}"], tiles_kw[t][f"lo{si}"], tiles_kw[t][f"hi{si}"], tiles_kw[t][f"i{si}"] = (
                    q, lo, hi, idx_plane
                )
                tiles_acc[t] += cb_r[idx_plane]
            s_now = si + 1
            if s_now in s_targets:
                tot_b = 0
                for t in range(T):
                    buf = io.BytesIO()
                    np.savez_compressed(buf, **tiles_kw[t])
                    tot_b += len(buf.getvalue())
                rec_4d = np.stack(tiles_acc, axis=0)
                pt = score_v11(emb_4d, rec_4d, pre, tot_b)
                pt.update({"tile_p": 512, "stages": s_now, "k1": k1})
                out.append(pt)
                print(
                    f"  [RVQ v1.1] p=512 S={s_now:2d} k1={k1:3d}: {pt['land_bytes_per_px']:6.2f} B/px | "
                    f"relL2={pt['rel_l2']:.4f} | R@10={pt['recall_k128']:.3f}",
                    flush=True,
                )
    return sorted(out, key=lambda p: p["land_bytes_per_px"])


def compute_v11_curves() -> dict[str, Any]:
    t0 = time.perf_counter()
    emb_v11, _cdl, pre, comp_rms = load_wi_v11()
    print(f"Loaded WI TESSERA v1.1 {emb_v11.shape}, comp_rms={comp_rms:.4f}", flush=True)

    # 1. Chunk-PCA 128² + LPCodec2 (Regime 3: Dist.-Opt, R=1..128 undithered)
    pca_r3_schedule = [
        (1, 5e-3, 4.0),
        (1, 5e-3, 2.5),
        (2, 5e-3, 2.0),
        (2, 5e-3, 1.4),
        (3, 5e-3, 1.4),
        (3, 5e-3, 1.0),
        (4, 5e-3, 1.0),
        (4, 3e-3, 0.70),
        (6, 3e-3, 0.70),
        (8, 3e-3, 0.50),
        (12, 1e-3, 0.30),
        (16, 1e-3, 0.22),
        (24, 1e-3, 0.22),
        (32, 1e-3, 0.16),
        (48, 1e-3, 0.12),
        (96, 1e-3, 0.09),
        (128, 1e-3, 0.07),
        (128, 1e-3, 0.04),
        (128, 1e-3, 0.022),
        (128, 2e-4, 0.012),
    ]
    pca_r3: list[dict[str, Any]] = []
    for r_c, btau, tau in pca_r3_schedule:
        tb, rec, _ = up.eval_store_pca_lpcodecd(
            emb_v11, e_max=tau, dither="none", matryoshka_blocks=False, r_comp=r_c, basis_emax=btau
        )
        pt = score_v11(emb_v11, rec, pre, tb)
        pt.update({"R": r_c, "basis_tau": btau, "e_max": tau})
        pca_r3.append(pt)
        print(
            f"  [PCA R3] R={r_c:3d} tau={tau:5.3f}: {pt['land_bytes_per_px']:6.2f} B/px | "
            f"relL2={pt['rel_l2']:.4f} | R@10={pt['recall_k128']:.3f}",
            flush=True,
        )

    # 2. Chunk-PCA 128² + LPCodec2 (Regime 2: Uncorr. Error, R=128 dithered)
    pca_r2: list[dict[str, Any]] = []
    for tau in (2.5, 1.2, 0.65, 0.35, 0.20, 0.11, 0.06, 0.032, 0.016):
        btau = 2e-4 if tau <= 0.02 else 1e-3
        tb, rec, _ = up.eval_store_pca_lpcodecd(
            emb_v11, e_max=tau, dither="auto", matryoshka_blocks=False, r_comp=128, basis_emax=btau
        )
        pt = score_v11(emb_v11, rec, pre, tb)
        pt.update({"R": 128, "basis_tau": btau, "e_max": tau})
        pca_r2.append(pt)
        print(
            f"  [PCA R2] R=128 tau={tau:5.3f}: {pt['land_bytes_per_px']:6.2f} B/px | "
            f"relL2={pt['rel_l2']:.4f} | R@10={pt['recall_k128']:.3f}",
            flush=True,
        )

    # 3. Direct LPCodec2 (Regime 1: Indep. Error dithered & Regime 3: K=128 undithered)
    direct_r1: list[dict[str, Any]] = []
    direct_r3: list[dict[str, Any]] = []
    for dmode, bucket, taus in (
        ("auto", direct_r1, (3.0, 1.5, 0.80, 0.45, 0.25, 0.14, 0.075, 0.04, 0.02)),
        ("none", direct_r3, (2.5, 1.4, 0.80, 0.45, 0.25, 0.14, 0.075, 0.04, 0.02)),
    ):
        for tau in taus:
            tb, rec, _ = up.fast_holistic_chunks_4d(emb_v11, e_max=tau, dither=dmode)
            pt = score_v11(emb_v11, rec, pre, tb)
            pt.update({"K": 128, "e_max": tau})
            bucket.append(pt)
            print(
                f"  [Dir {dmode:4s}] tau={tau:5.3f}: {pt['land_bytes_per_px']:6.2f} B/px | "
                f"relL2={pt['rel_l2']:.4f} | R@10={pt['recall_k128']:.3f}",
                flush=True,
            )

    # 4. Multi-Stage RVQ on v1.1 (p=512, S=1..32)
    rvq_v11 = eval_rvq_v11(emb_v11, pre)

    print(f"Finished TESSERA v1.1 sweeps in {time.perf_counter() - t0:.1f}s", flush=True)
    return {
        "comp_rms": round(comp_rms, 5),
        "pca_r3_dist_opt": sorted(pca_r3, key=lambda p: p["land_bytes_per_px"]),
        "pca_r2_uncorr": sorted(pca_r2, key=lambda p: p["land_bytes_per_px"]),
        "direct_r1_indep": sorted(direct_r1, key=lambda p: p["land_bytes_per_px"]),
        "direct_r3_undith": sorted(direct_r3, key=lambda p: p["land_bytes_per_px"]),
        "rvq_multistage": rvq_v11,
    }


GEORVQ_BASE_BPX = 1.251


def compute_v11_hybrid_curves() -> dict[str, Any]:
    t0 = time.perf_counter()
    emb_v11, _cdl, pre, _comp_rms = load_wi_v11()
    rec_g = np.load(CACHE_DIR / "wi_driftless_v11_georvq_20_13_12.npy").astype(np.float32)
    res_v11 = (emb_v11 - rec_g).astype(np.float32)
    land_px = int(np.sum(pre["valid_4d"]))
    base_bytes = int(round(GEORVQ_BASE_BPX * land_px))

    # Base endpoint (0 residual bytes = pure GeoRVQ 20-13-12)
    base_pt = score_v11(emb_v11, rec_g, pre, base_bytes)
    print(f"[Hybrid base] GeoRVQ (20-13-12): {base_pt['land_bytes_per_px']:.3f} B/px | relL2={base_pt['rel_l2']:.4f} | R@10={base_pt['recall_k128']:.3f}", flush=True)

    # (a) GeoRVQ 1.25 B/px + Chunk-PCA 128² + LPCodec2 residual (R3: Dist.-Opt, undithered)
    hyb_pca_schedule = [
        (2, 5e-3, 1.0),
        (4, 5e-3, 0.70),
        (8, 3e-3, 0.45),
        (12, 1e-3, 0.30),
        (16, 1e-3, 0.22),
        (24, 1e-3, 0.18),
        (32, 1e-3, 0.14),
        (48, 1e-3, 0.10),
        (96, 1e-3, 0.075),
        (128, 1e-3, 0.055),
        (128, 1e-3, 0.032),
        (128, 1e-3, 0.018),
        (128, 2e-4, 0.010),
    ]
    hyb_pca_r3: list[dict[str, Any]] = [{**base_pt, "R": 0, "e_max": 0.0}]
    for r_c, btau, tau in hyb_pca_schedule:
        tb, rec_res, _ = up.eval_store_pca_lpcodecd(
            res_v11, e_max=tau, dither="none", matryoshka_blocks=False, r_comp=r_c, basis_emax=btau
        )
        pt = score_v11(emb_v11, rec_g + rec_res, pre, base_bytes + tb)
        pt.update({"R": r_c, "basis_tau": btau, "e_max": tau})
        hyb_pca_r3.append(pt)
        print(
            f"  [Hyb PCA R3] R={r_c:3d} tau={tau:5.3f}: {pt['land_bytes_per_px']:6.2f} B/px | "
            f"relL2={pt['rel_l2']:.4f} | R@10={pt['recall_k128']:.3f}",
            flush=True,
        )

    # (b) GeoRVQ 1.25 B/px + Direct LPCodec2 residual (R3: undithered & R1: dithered)
    hyb_dir_r3: list[dict[str, Any]] = [{**base_pt, "K": 128, "e_max": 0.0}]
    hyb_dir_r1: list[dict[str, Any]] = []
    for dmode, bucket, taus in (
        ("none", hyb_dir_r3, (1.2, 0.75, 0.50, 0.32, 0.20, 0.12, 0.07, 0.04, 0.02)),
        ("auto", hyb_dir_r1, (0.60, 0.35, 0.20, 0.12, 0.07, 0.04, 0.02)),
    ):
        for tau in taus:
            tb, rec_res, _ = up.fast_holistic_chunks_4d(res_v11, e_max=tau, dither=dmode)
            pt = score_v11(emb_v11, rec_g + rec_res, pre, base_bytes + tb)
            pt.update({"K": 128, "e_max": tau})
            bucket.append(pt)
            print(
                f"  [Hyb Dir {dmode:4s}] tau={tau:5.3f}: {pt['land_bytes_per_px']:6.2f} B/px | "
                f"relL2={pt['rel_l2']:.4f} | R@10={pt['recall_k128']:.3f}",
                flush=True,
            )

    print(f"Finished TESSERA v1.1 hybrid residual sweeps in {time.perf_counter() - t0:.1f}s", flush=True)
    return {
        "base_bpx": GEORVQ_BASE_BPX,
        "georvq_plus_pca_r3": sorted(hyb_pca_r3, key=lambda p: p["land_bytes_per_px"]),
        "georvq_plus_direct_r3": sorted(hyb_dir_r3, key=lambda p: p["land_bytes_per_px"]),
        "georvq_plus_direct_r1": sorted(hyb_dir_r1, key=lambda p: p["land_bytes_per_px"]),
    }


def precompute_chunk_pca_128_4d(emb_4d: np.ndarray) -> tuple[list[dict[str, Any]], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute fair 1x128x128 chunk-local PCA SVDs and 128x128 radial 2D DCT-II frequency tables."""
    T, H, W, D = emb_4d.shape
    S = 128
    uu, vv = np.meshgrid(np.arange(S, dtype=np.int16), np.arange(S, dtype=np.int16), indexing="ij")
    f2 = (uu.astype(np.int32) ** 2 + vv.astype(np.int32) ** 2).ravel()
    non_dc = f2 > 0
    f_sort = np.argsort(f2[non_dc], kind="mergesort")
    uu_s = uu.ravel()[non_dc][f_sort]
    vv_s = vv.ravel()[non_dc][f_sort]
    f2_s = f2[non_dc][f_sort].astype(np.float64)

    chunks = []
    for t in range(T):
        for r0 in range(0, H, S):
            for c0 in range(0, W, S):
                sub = emb_4d[t, r0 : r0 + S, c0 : c0 + S]
                valid = np.isfinite(sub[..., 0])
                if not np.any(valid):
                    continue
                fv = sub[valid].astype(np.float64)
                mu = fv.mean(axis=0).astype(np.float32)
                mu_b = lpcodec.encode(mu, num_threads=1)
                mu_d = lpcodec.decode(mu_b, num_threads=1).astype(np.float64)
                if fv.shape[0] >= 2:
                    _, s_vals, vt = np.linalg.svd(fv - mu_d, full_matrices=False)
                    q_full = np.eye(D, dtype=np.float32)
                    q_full[: vt.shape[0]] = vt.astype(np.float32)
                    sig_r = np.zeros((D,), dtype=np.float32)
                    sig_r[: len(s_vals)] = (s_vals / math.sqrt(len(fv))).astype(np.float32)
                else:
                    q_full = np.eye(D, dtype=np.float32)
                    sig_r = np.ones((D,), dtype=np.float32)
                chunks.append({
                    "t": t,
                    "r0": r0,
                    "c0": c0,
                    "valid": valid,
                    "fv": fv,
                    "mu_d": mu_d,
                    "mu_len": len(mu_b),
                    "sig_r": sig_r,
                    "q_full": q_full,
                })
    return chunks, (uu_s, vv_s, f2_s)


def encode_chunk_dct_pca_128_4d(
    emb_shape: tuple[int, int, int, int],
    chunks: list[dict[str, Any]],
    freq_tables: tuple[np.ndarray, np.ndarray, np.ndarray],
    r_cap: int,
    btau: float,
    n_keep_chunk: int,
    *,
    c_tau: float = 0.65,
    fixed_tau: float | None = None,
) -> tuple[int, np.ndarray, dict[str, Any]]:
    """Encode 4D cube via self-contained 1x128x128 Chunk-PCA + 128x128 2D DCT-II + LPCodec2
    (`3` Zarr arrays per chunk: lossless `pca_mean`, Modified-Gram-Schmidt orthonormalized
    `pca_basis`, and radially interleaved `dct_scores` under `J(r, u, v) = (r + 6)^2.4 * (u^2 + v^2 + 2)`
    selected out-of-sample on Bavaria + Garda/Alps)."""
    T, H, W, D = emb_shape
    uu_s, vv_s, f2_s = freq_tables
    r_weights = (np.arange(r_cap, dtype=np.float64) + 6.0) ** 2.4
    n_avail = r_cap * len(f2_s)
    if n_keep_chunk >= n_avail:
        cnts_base = np.full(r_cap, len(f2_s), dtype=np.int64)
    else:
        lo_t = r_weights[0] * (f2_s[0] + 2.0)
        hi_t = r_weights[-1] * (f2_s[-1] + 2.0)
        for _ in range(38):
            mid_t = math.sqrt(lo_t * hi_t)
            if int(np.searchsorted(f2_s, mid_t / r_weights - 2.0, side="right").sum()) < n_keep_chunk:
                lo_t = mid_t
            else:
                hi_t = mid_t
        cnts_base = np.searchsorted(f2_s, hi_t / r_weights - 2.0, side="right")

    nz_r = np.where(cnts_base > 0)[0]
    r_d = int(nz_r[-1] + 1) if len(nz_r) > 0 else 1
    cnts = cnts_base[:r_d]
    r_l = np.repeat(np.arange(r_d, dtype=np.int16), cnts)
    m_l = np.concatenate([np.arange(c, dtype=np.int32) for c in cnts])
    ord_1d = np.argsort(((r_l.astype(np.float64) + 6.0) ** 2.4) * (f2_s[m_l] + 2.0), kind="mergesort")
    r_1d, u_1d, v_1d = r_l[ord_1d], uu_s[m_l[ord_1d]], vv_s[m_l[ord_1d]]

    def _orthonormalize_rows(wd: np.ndarray) -> np.ndarray:
        out = np.zeros_like(wd, dtype=np.float64)
        for i in range(wd.shape[0]):
            v = wd[i].copy()
            if np.linalg.norm(v) < 1e-12:
                v = np.zeros((D,), dtype=np.float64)
                v[i] = 1.0
            if i > 0:
                v = v - out[:i].T @ (out[:i] @ v)
            nrm = float(np.linalg.norm(v))
            if nrm < 1e-12:
                for ct in range(D):
                    e = np.zeros((D,), dtype=np.float64)
                    e[ct] = 1.0
                    e = e - out[:i].T @ (out[:i] @ e)
                    if np.linalg.norm(e) > 1e-6:
                        v = e
                        nrm = float(np.linalg.norm(v))
                        break
            out[i] = v / nrm
        return out

    def _one_chunk(cd: dict[str, Any]) -> tuple[int, int, int, int, np.ndarray, int, float, float]:
        t0_dec = 0.0
        valid = cd["valid"]
        w_sub = np.ascontiguousarray(cd["q_full"][:r_d])
        bb = lpcodec.encode(
            w_sub, tolerance=Tolerance.absolute(btau), dither="none", preserve_zero_in_lossy=True, num_threads=1
        )
        td0 = time.perf_counter()
        bd = _orthonormalize_rows(lpcodec.decode(bb, num_threads=1).astype(np.float64))
        t0_dec += time.perf_counter() - td0
        b_len = len(bb)

        sc_p = np.zeros((r_d, 128, 128), dtype=np.float32)
        sc_p[:, valid] = ((cd["fv"] - cd["mu_d"]) @ bd.T).T.astype(np.float32)
        dc_p = dctn(sc_p, axes=(1, 2), norm="ortho")
        sv = np.ascontiguousarray(dc_p[r_1d, u_1d, v_1d], dtype=np.float32)

        if fixed_tau is not None:
            tau = fixed_tau
        else:
            tail = sv[max(0, int(len(sv) * 0.85)) :]
            tau = max(1e-4, c_tau * float(np.sqrt(np.mean(tail.astype(np.float64) ** 2))))

        nz = np.where(np.abs(sv) >= tau)[0]
        mask_b = 0 if np.all(valid) else len(lpcodec.encode(valid.astype(np.uint8), num_threads=1))
        if len(nz) == 0:
            blk_rec = np.where(valid[..., None], cd["mu_d"], np.nan).astype(np.float32)
            return cd["t"], cd["r0"], cd["c0"], cd["mu_len"] + mask_b, blk_rec, 0, tau, t0_dec

        na = int(nz[-1] + 1)
        r_act = int(r_1d[:na].max()) + 1
        if r_act < r_d:
            w_p = w_sub.copy()
            w_p[r_act:] = 0.0
            bb_p = lpcodec.encode(
                w_p, tolerance=Tolerance.absolute(btau), dither="none", preserve_zero_in_lossy=True, num_threads=1
            )
            b_len = len(bb_p)
            td1 = time.perf_counter()
            bd = _orthonormalize_rows(lpcodec.decode(bb_p, num_threads=1)[:r_act].astype(np.float64))
            t0_dec += time.perf_counter() - td1
        else:
            bd = bd[:r_act]

        eb = lpcodec.encode(
            sv[:na],
            tolerance=Tolerance.absolute(tau),
            dither="none",
            preserve_zero_in_lossy=False,
            subchunk_shape=[min(na, 2048)],
            num_threads=1,
        )
        td2 = time.perf_counter()
        dec_sv = lpcodec.decode(eb, num_threads=1)
        dc_rec = np.zeros((r_act, 128, 128), dtype=np.float32)
        dc_rec[r_1d[:na], u_1d[:na], v_1d[:na]] = dec_sv
        sc_rec = idctn(dc_rec, axes=(1, 2), norm="ortho")
        blk_rec = (sc_rec.reshape(r_act, -1).T.astype(np.float64) @ bd + cd["mu_d"]).reshape(128, 128, D).astype(np.float32)
        if not np.all(valid):
            blk_rec[~valid] = np.nan
        t0_dec += time.perf_counter() - td2
        return cd["t"], cd["r0"], cd["c0"], cd["mu_len"] + b_len + len(eb) + mask_b, blk_rec, r_act, tau, t0_dec

    rec_4d = np.full(emb_shape, np.nan, dtype=np.float32)
    tot_b = 0
    r_acts = []
    taus = []
    dec_s = 0.0
    with ThreadPoolExecutor(max_workers=16) as pool:
        for t_i, r0, c0, nb, br, ra, tau, ds in pool.map(_one_chunk, chunks):
            rec_4d[t_i, r0 : r0 + 128, c0 : c0 + 128] = br
            tot_b += nb
            r_acts.append(ra)
            taus.append(tau)
            dec_s += ds
    raw_mb = (T * H * W * D * 4) / 1e6
    return tot_b, rec_4d, {
        "N_keep_chunk": int(n_keep_chunk),
        "R_cap": int(r_cap),
        "R": round(float(np.mean(r_acts)), 1),
        "basis_tau": btau,
        "e_max": round(float(np.mean(taus)), 4),
        "cpu_dec_mb_s_1t": round(raw_mb / max(dec_s, 1e-6), 1),
    }


def eval_full_tasks_v11(
    emb_v11: np.ndarray, rec_4d: np.ndarray, cdl_3d: np.ndarray, pre: dict[str, Any], tot_b: int, extra: dict[str, Any]
) -> dict[str, Any]:
    pt = score_v11(emb_v11, rec_4d, pre, tot_b)
    m = bt.evaluate_downstream_tasks(emb_v11, rec_4d, cdl_3d, pre)
    pt.update({
        "recall_k16": round(float(m["prefixes"]["K16"]["recall_at_10"]), 4),
        "linear_f1": round(float(m["prefixes"]["K128"]["cdl_linear_macro_f1"]), 4),
        "parcel_f1": round(float(m["parcel_knn3_macro_f1"]), 4),
        "change_auc": round(float(m["temporal_change_roc_auc"]), 4),
    })
    pt.update(extra)
    return pt


PROG_R_BLOCKS: list[tuple[int, int]] = [
    (0, 2), (2, 4), (4, 8), (8, 12), (12, 16), (16, 24), (24, 32),
]
PROG_F_SHELLS: list[tuple[int, int]] = [
    (0, 16), (16, 64), (64, 256), (256, 1024),
]


def compute_progressive_interleaved_128_v11(emb_v11: np.ndarray, pre: dict[str, Any]) -> dict[str, Any]:
    """Learn a 28-packet single-pass low-frequency-subspace BFOS (PCA ⊗ DCT) progressive schedule
    strictly out-of-sample on European Bavaria + Garda/Alps (`R <= 32`, `DCT < 1024` = 6.25% of
    spatial modes, avoiding multi-pass and Equitz-Cover cross-domain quantization-noise bloat),
    encode each 1x128x128 WI v1.1 chunk into ONE progressive base bitstream (`0.045..1.25 B/px`),
    and hand off the spatial residual once the 28-packet list is exhausted (`1.25..71.5 B/px`)."""
    uu, vv = np.meshgrid(np.arange(128, dtype=np.int16), np.arange(128, dtype=np.int16), indexing="ij")
    ord_f = np.argsort((uu.astype(np.int32) ** 2 + vv.astype(np.int32) ** 2).ravel(), kind="mergesort")
    uu_f, vv_f = uu.ravel()[ord_f][:1024], vv.ravel()[ord_f][:1024]

    def _enc_prog_chunk(sub_hwc: np.ndarray) -> dict[str, Any]:
        valid = np.isfinite(sub_hwc[..., 0])
        fv = sub_hwc[valid].astype(np.float64)
        mu = fv.mean(axis=0).astype(np.float32)
        mu_eb = lpcodec.encode(mu, num_threads=1)
        mu_d = lpcodec.decode(mu_eb, num_threads=1).astype(np.float64)
        mask_b = 0 if np.all(valid) else len(lpcodec.encode(valid.astype(np.uint8), num_threads=1))
        centered = fv - mu_d
        sig = max(1e-6, float(np.sqrt(np.mean(centered ** 2))))
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        q_raw = np.eye(128, dtype=np.float64)
        q_raw[: vt.shape[0]] = vt

        b_dec = np.zeros((32, 128), dtype=np.float64)
        b_bytes = []
        no = 0
        for r0, r1 in PROG_R_BLOCKS:
            eb_b = lpcodec.encode(
                np.ascontiguousarray(q_raw[r0:r1].astype(np.float32)),
                tolerance=Tolerance.absolute(0.008),
                dither="none",
                preserve_zero_in_lossy=True,
                num_threads=1,
            )
            b_bytes.append(len(eb_b))
            qd = lpcodec.decode(eb_b, num_threads=1).astype(np.float64)
            for i in range(r1 - r0):
                v = qd[i].copy()
                if np.linalg.norm(v) < 1e-12:
                    v = np.zeros(128)
                    v[r0 + i] = 1.0
                if no > 0:
                    v = v - b_dec[:no].T @ (b_dec[:no] @ v)
                nrm = float(np.linalg.norm(v))
                if nrm < 1e-12:
                    for ct in range(128):
                        e = np.zeros(128)
                        e[ct] = 1.0
                        e -= b_dec[:no].T @ (b_dec[:no] @ e)
                        if np.linalg.norm(e) > 1e-6:
                            v = e
                            nrm = float(np.linalg.norm(v))
                            break
                b_dec[no] = v / nrm
                no += 1

        sc = np.zeros((32, 128, 128), dtype=np.float32)
        sc[:, valid] = (centered @ b_dec.T).T.astype(np.float32)
        dct_rad = dctn(sc, axes=(1, 2), norm="ortho")[:, uu_f, vv_f]

        tp = max(1e-4, 0.45 * sig)
        ab: dict[tuple[int, int], int] = {}
        ad: dict[tuple[int, int], float] = {}
        arec: dict[tuple[int, int], np.ndarray] = {}
        for bi, (r0, r1) in enumerate(PROG_R_BLOCKS):
            for fi, (f0, f1) in enumerate(PROG_F_SHELLS):
                tgt = dct_rad[r0:r1, f0:f1].astype(np.float32)
                e0 = float(np.sum(tgt.astype(np.float64) ** 2))
                res = tgt.ravel()
                if np.max(np.abs(res)) < tp:
                    ab[(bi, fi)] = 1
                    ad[(bi, fi)] = 0.0
                    arec[(bi, fi)] = np.zeros_like(tgt)
                else:
                    eb = lpcodec.encode(
                        np.ascontiguousarray(res),
                        tolerance=Tolerance.absolute(tp),
                        dither="none",
                        preserve_zero_in_lossy=False,
                        subchunk_shape=[min(len(res), 2048)],
                        num_threads=1,
                    )
                    dec = lpcodec.decode(eb, num_threads=1).reshape(tgt.shape)
                    e1 = float(np.sum((tgt.astype(np.float64) - dec.astype(np.float64)) ** 2))
                    ab[(bi, fi)] = len(eb)
                    ad[(bi, fi)] = e0 - e1
                    arec[(bi, fi)] = dec
        return {
            "valid": valid,
            "mu_d": mu_d,
            "hb": len(mu_eb) + mask_b,
            "bb": b_bytes,
            "b_dec": b_dec,
            "ab": ab,
            "ad": ad,
            "arec": arec,
        }

    import exp_tessera_pca_locality_search as loc

    train_c = []
    for name in ("bavaria_1024_2021_2024", "garda_alps_1024_2021_2024"):
        z = np.load(loc.ensure_search_cube(name))
        emb_tr = (z["q"][1, :, :512, :512].astype(np.float32) * z["scale"][1, :512, :512][None]).transpose(1, 2, 0)
        subs = [emb_tr[r0 : r0 + 128, c0 : c0 + 128] for r0 in range(0, 512, 128) for c0 in range(0, 512, 128)]
        with ThreadPoolExecutor(max_workers=16) as pool:
            train_c.extend(pool.map(_enc_prog_chunk, subs))

    n_rb, n_fb = len(PROG_R_BLOCKS), len(PROG_F_SHELLS)
    tot_bb = [sum(c["bb"][bi] for c in train_c) for bi in range(n_rb)]
    tot_ab = {k: sum(c["ab"][k] for c in train_c) for k in train_c[0]["ab"]}
    tot_ad = {k: sum(c["ad"][k] for c in train_c) for k in train_c[0]["ad"]}

    rb_open = [False] * n_rb
    nxt_f = [0] * n_rb
    sched: list[tuple[int, int]] = []
    while True:
        best_r = -1e18
        best_b: list[tuple[int, int]] | None = None
        for bi in range(n_rb):
            if bi > 0 and not rb_open[bi - 1]:
                continue
            if not rb_open[bi]:
                cb = float(tot_bb[bi])
                cd_sum = 0.0
                cand: list[tuple[int, int]] = []
                for fi in range(n_fb):
                    cb += tot_ab[(bi, fi)]
                    cd_sum += tot_ad[(bi, fi)]
                    cand.append((bi, fi))
                    if cd_sum / cb > best_r:
                        best_r = cd_sum / cb
                        best_b = list(cand)
            else:
                fi = nxt_f[bi]
                if fi >= n_fb:
                    continue
                r = tot_ad[(bi, fi)] / max(1.0, tot_ab[(bi, fi)])
                if r > best_r:
                    best_r = r
                    best_b = [(bi, fi)]
        if best_b is None:
            break
        for bi, fi in best_b:
            rb_open[bi] = True
            nxt_f[bi] += 1
            sched.append((bi, fi))

    T_y, H_y, W_y, _ = emb_v11.shape
    subs_wi = [emb_v11[t, r0 : r0 + 128, c0 : c0 + 128] for t in range(T_y) for r0 in range(0, H_y, 128) for c0 in range(0, W_y, 128)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        chks_wi = list(pool.map(_enc_prog_chunk, subs_wi))

    def _eval_prefix(ks: int) -> tuple[int, np.ndarray, int]:
        act = sched[:ks]
        mb = max(b for b, _ in act)
        r_end = PROG_R_BLOCKS[mb][1]
        rec4 = np.empty_like(emb_v11)
        tb = 0
        idx = 0
        for t in range(T_y):
            for r0 in range(0, H_y, 128):
                for c0 in range(0, W_y, 128):
                    cd = chks_wi[idx]
                    idx += 1
                    nb = cd["hb"] + sum(cd["bb"][: mb + 1]) + sum(cd["ab"][a] for a in act)
                    dr = np.zeros((r_end, 1024), dtype=np.float32)
                    for b, f in act:
                        dr[PROG_R_BLOCKS[b][0] : PROG_R_BLOCKS[b][1], PROG_F_SHELLS[f][0] : PROG_F_SHELLS[f][1]] = cd["arec"][(b, f)]
                    d2 = np.zeros((r_end, 128, 128), dtype=np.float32)
                    d2[:, uu_f, vv_f] = dr
                    sr = idctn(d2, axes=(1, 2), norm="ortho")
                    blk = (sr.reshape(r_end, -1).T.astype(np.float64) @ cd["b_dec"][:r_end] + cd["mu_d"]).reshape(128, 128, 128).astype(np.float32)
                    if not np.all(cd["valid"]):
                        blk[~cd["valid"]] = np.nan
                    rec4[t, r0 : r0 + 128, c0 : c0 + 128] = blk
                    tb += nb
        return tb, rec4, r_end

    prog_curve: list[dict[str, Any]] = []
    for ks in [1, 2, 4, 7, 11, 16, 22, len(sched)]:
        tb_k, rec_k, rend_k = _eval_prefix(ks)
        pt_k = score_v11(emb_v11, rec_k, pre, tb_k)
        pt_k.update({"stage": "dct_pca_interleaved", "k_atoms": int(ks), "R": int(rend_k)})
        prog_curve.append(pt_k)
        print(
            f"  [Prog Subspace k={ks:2d}/{len(sched)} R={rend_k:2d}] "
            f"{pt_k['land_bytes_per_px']:6.3f} B/px | relL2={pt_k['rel_l2']:.4f} | R@10={pt_k['recall_k128']:.4f}",
            flush=True,
        )
        if ks == len(sched):
            tb_end, rec_end = tb_k, rec_k

    # Stage 2 after the 28-packet low-frequency (PCA ⊗ DCT) list is exhausted (~1.25 B/px):
    # (a) Chunk-PCA 128² + LPCodec2 residual (exact same schedule as GeoRVQ hybrid -> zero sag!)
    res_4d = (emb_v11 - rec_end).astype(np.float32)
    hyb_pca_schedule = [
        (2, 5e-3, 1.0),
        (4, 5e-3, 0.70),
        (8, 3e-3, 0.45),
        (12, 1e-3, 0.30),
        (16, 1e-3, 0.22),
        (24, 1e-3, 0.18),
        (32, 1e-3, 0.14),
        (48, 1e-3, 0.10),
        (96, 1e-3, 0.075),
        (128, 1e-3, 0.055),
        (128, 1e-3, 0.032),
        (128, 1e-3, 0.018),
        (128, 2e-4, 0.010),
    ]
    prog_full_curve = list(prog_curve)
    for r_c, btau, tau in hyb_pca_schedule:
        tb_r, rec_r, _ = up.eval_store_pca_lpcodecd(
            res_4d, e_max=tau, dither="none", matryoshka_blocks=False, r_comp=r_c, basis_emax=btau
        )
        pt_s = score_v11(emb_v11, rec_end + rec_r, pre, tb_end + tb_r)
        pt_s.update({"stage": "chunk_pca_lpcodec2_residual", "R": r_c, "e_max": tau})
        prog_full_curve.append(pt_s)

    # (b) Optional final pure pixel-domain LPCodec2 residual guaranteeing strict |x_hat - x| <= tau
    raw_pixel_tail: list[dict[str, Any]] = [dict(prog_curve[-1])]
    for tau_p in (0.35, 0.18, 0.10, 0.055, 0.030, 0.016):
        tb_p, rec_p, _ = up.fast_holistic_chunks_4d(res_4d, e_max=tau_p, dither="none")
        rec_tot = rec_end + rec_p
        pt_p = score_v11(emb_v11, rec_tot, pre, tb_end + tb_p)
        pt_p.update({"stage": "pixel_lpcodec2_residual", "e_max": tau_p, "max_abs_err": round(float(np.max(np.abs(rec_tot - emb_v11))), 5)})
        raw_pixel_tail.append(pt_p)

    return {
        "num_atoms": len(sched),
        "all_atoms": [
            {"step": i + 1, "pca_block": list(PROG_R_BLOCKS[b]), "dct_shell": list(PROG_F_SHELLS[f])}
            for i, (b, f) in enumerate(sched)
        ],
        "progressive_curve": sorted(prog_full_curve, key=lambda p: p["land_bytes_per_px"]),
        "strict_linf_pixel_tail": sorted(raw_pixel_tail, key=lambda p: p["land_bytes_per_px"]),
    }


def compute_v11_dct_pca_curves() -> dict[str, Any]:
    """Evaluate self-contained 1x128x128 `Chunk-DCT 128² + PCA + LPCodec2` across 0.045..71 B/px
    plus single-archive progressive BFOS-interleaved `(DCT ⊗ PCA) 128² + LPCodec2` on WI v1.1."""
    t0 = time.perf_counter()
    emb_v11, cdl_3d, pre, _comp_rms = load_wi_v11()
    land_px = int(np.sum(pre["valid_4d"]))

    chunks_128, freq_128 = precompute_chunk_pca_128_4d(emb_v11)
    lo_c, hi_c = 40_000, 75_000
    best_c125 = None
    for _ in range(10):
        mid_c = (lo_c + hi_c) // 2
        tb_c, rec_c, inf_c = encode_chunk_dct_pca_128_4d(emb_v11.shape, chunks_128, freq_128, 36, 4e-3, mid_c)
        bpx_c = tb_c / land_px
        if best_c125 is None or abs(bpx_c - 1.2506) < abs(best_c125[0] / land_px - 1.2506):
            best_c125 = (tb_c, rec_c, mid_c, inf_c)
        if bpx_c < 1.2506:
            lo_c = mid_c
        else:
            hi_c = mid_c
    assert best_c125 is not None
    tb_c125, rec_c125, nk_c125, info_c125 = best_c125

    # Out-of-sample Bavaria+Garda Pareto-optimal (R_cap, btau, n_keep_chunk, fixed_tau) schedule
    chunk_dct_sched = [
        (4, 1.5e-2, 320, None),
        (6, 1.2e-2, 700, None),
        (8, 1.0e-2, 1_450, None),
        (12, 8.0e-3, 3_000, None),
        (16, 6.0e-3, 6_500, None),
        (20, 5.0e-3, 14_000, None),
        (28, 4.5e-3, 30_000, None),
        (36, 4.0e-3, nk_c125, None),
        (48, 2.5e-3, 130_000, None),
        (64, 2.0e-3, 250_000, None),
        (96, 1.5e-3, 600_000, None),
        (128, 1.0e-3, 1_100_000, None),
        (128, 8.0e-4, 2_097_024, 0.065),
        (128, 6.0e-4, 2_097_024, 0.036),
        (128, 2.5e-4, 2_097_024, 0.018),
        (128, 1.5e-4, 2_097_024, 0.011),
    ]
    chunk_dct_128_r3: list[dict[str, Any]] = []
    rec_c012, tb_c012, info_c012 = None, 0, {}
    rec_c53, tb_c53, info_c53 = None, 0, {}
    for r_c, bt_, nk_c, ft in chunk_dct_sched:
        tb_c, rec_c, inf_c = encode_chunk_dct_pca_128_4d(
            emb_v11.shape, chunks_128, freq_128, r_c, bt_, nk_c, fixed_tau=ft
        )
        pt_c = score_v11(emb_v11, rec_c, pre, tb_c)
        pt_c.update(inf_c)
        chunk_dct_128_r3.append(pt_c)
        if r_c == 12 and nk_c == 3_000:
            rec_c012, tb_c012, info_c012 = rec_c.copy(), tb_c, dict(inf_c)
        if r_c == 64 and nk_c == 250_000:
            rec_c53, tb_c53, info_c53 = rec_c.copy(), tb_c, dict(inf_c)
        print(
            f"  [Chunk-DCT 128²] R={r_c:3d} nk={nk_c:9,d}: {pt_c['land_bytes_per_px']:6.3f} B/px | "
            f"relL2={pt_c['rel_l2']:.4f} | R@10={pt_c['recall_k128']:.4f} | dec={inf_c['cpu_dec_mb_s_1t']:5.1f} MB/s",
            flush=True,
        )

    prog_interleaved = compute_progressive_interleaved_128_v11(emb_v11, pre)

    assert rec_c012 is not None and rec_c53 is not None
    key_pts: dict[str, Any] = {
        "chunk_dct128_012": eval_full_tasks_v11(emb_v11, rec_c012, cdl_3d, pre, tb_c012, info_c012),
        "chunk_dct128_125": eval_full_tasks_v11(emb_v11, rec_c125, cdl_3d, pre, tb_c125, info_c125),
        "chunk_dct128_5b": eval_full_tasks_v11(emb_v11, rec_c53, cdl_3d, pre, tb_c53, info_c53),
    }
    if (CACHE_DIR / "wi_driftless_v11_georvq_20_13_12.npy").exists():
        rec_g = np.load(CACHE_DIR / "wi_driftless_v11_georvq_20_13_12.npy").astype(np.float32)
        tb_gr, rec_gr, _ = up.eval_store_pca_lpcodecd(
            (emb_v11 - rec_g).astype(np.float32), e_max=0.22, dither="none", matryoshka_blocks=False, r_comp=16, basis_emax=1e-3
        )
        key_pts["georvq_hyb_r16_tau022"] = eval_full_tasks_v11(
            emb_v11, rec_g + rec_gr, cdl_3d, pre, int(round(GEORVQ_BASE_BPX * land_px)) + tb_gr, {"R_res": 16, "e_max": 0.22}
        )

    print(f"Finished TESSERA v1.1 Chunk-DCT 128² + PCA sweeps in {time.perf_counter() - t0:.1f}s", flush=True)
    return {
        "chunk_dct_128_r3": sorted(chunk_dct_128_r3, key=lambda p: p["land_bytes_per_px"]),
        "prog_interleaved_128": prog_interleaved,
        "key_operating_points": key_pts,
    }


def render_v11_figures(data: dict[str, Any]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.6,
        "axes.titlesize": 10.3,
        "axes.labelsize": 9.4,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.1,
    })

    g_wi = data["georvq_benchmark"]["wi_driftless_v11"]
    rungs = g_wi["georvq_rungs"]
    tvq_2stg = [b for b in g_wi["same_cube_baselines"] if b["label"].startswith("Tessera-VQ")]
    curves = data["lpcodecd_v11"]["wi_curves"]
    ll_bpx = data["lpcodecd_v11"]["wi_driftless"]["lossless_int8_scale_bpx"]
    dclim_bpx = next(b["land_bytes_per_px"] for b in g_wi["same_cube_baselines"] if "dClimate" in b["label"])

    series = [
        (rungs, "payload_bytes_per_px", "[Trained v1.1 Neural] GeoRVQ (42 rungs, ceiling 1.25 B/px)", "#f59e0b", "-", "D", 2.3, True, 1.0),
        (tvq_2stg, "land_bytes_per_px", "[Zero-Shot 2-Stage VQ] Tessera-VQ (p=512..64, k=20/256)", "#fb7185", ":", "o", 1.6, False, 1.0),
        (curves["rvq_multistage"], "land_bytes_per_px", "[Zero-Shot Multi-Stage] Multi-Stage RVQ (p=512, S=1..32)", "#e11d48", "-.", "H", 1.7, False, 1.0),
        (curves["pca_r3_dist_opt"], "land_bytes_per_px", "[Regime 3: Dist.-Opt] Chunk-PCA 128² + LPCodec2 (R=1..128, τ)", "#10b981", "--", "s", 1.9, False, 1.0),
        (curves["pca_r2_uncorr"], "land_bytes_per_px", "[Regime 2: Uncorr. Error] Chunk-PCA 128² + LPCodec2 (R=128, dith)", "#059669", "-", "P", 2.0, True, 1.0),
        (curves["direct_r1_indep"], "land_bytes_per_px", "[Regime 1: Indep. Error] Direct LPCodec2 (K=128, dith)", "#1d4ed8", "-", "o", 1.85, True, 1.0),
        (curves["direct_r3_undith"], "land_bytes_per_px", "[Regime 3: Dist.-Opt] Direct LPCodec2 (K=128, undith)", "#0284c7", "--", "^", 1.45, False, 1.0),
    ]
    hyb = data["lpcodecd_v11"].get("wi_hybrid_curves")
    if hyb:
        series.append(
            (hyb["georvq_plus_pca_r3"], "land_bytes_per_px", "[Hybrid] GeoRVQ 1.25 B + Chunk-PCA + LPCodec2 residual", "#14b8a6", "-", "v", 2.1, True, 0.55),
        )

    for stem, metric in [
        ("tessera_v11_comparison_a_rell2.png", "rel_l2"),
        ("tessera_v11_comparison_b_recall.png", "recall_k128"),
    ]:
        fig, ax = plt.subplots(figsize=(9.2, 5.7), dpi=180)
        for pts, xk, lbl, col, ls, mk, lw, filled, alp in series:
            s_pts = sorted(pts, key=lambda p: p[xk])
            xs = [p[xk] for p in s_pts]
            ys = [p[metric] for p in s_pts]
            ax.plot(xs, ys, ls=ls, marker=mk, ms=4.8, mfc=(col if filled else "white"), color=col, lw=lw, alpha=alp, label=lbl)

        # Mark GeoRVQ hard architectural ceiling at 1.25 B/px
        ax.axvline(1.251, color="#d97706", ls=":", lw=1.1, alpha=0.8)

        ax.set_xscale("log")
        ax.set_xlim(0.04, 140.0)
        ax.set_xticks([0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128])
        ax.set_xticklabels(["0.05", "0.1", "0.25", "0.5", "1", "2", "4", "8", "16", "32", "64", "128 B/px"])
        ax.set_xlabel("Storage bytes / valid land pixel (log scale — lower is better; 16 B/px = 1 bit/element)")
        ax.grid(True, which="both", ls=":", lw=0.55, alpha=0.45, color="#94a3b8")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if metric == "rel_l2":
            ax.set_yscale("log")
            ax.set_ylim(0.008, 1.4)
            ax.text(1.33, 0.72, "GeoRVQ ceiling\n(1.25 B/px)", fontsize=7.6, color="#b45309", fontweight="bold")
            ax.axvline(ll_bpx, color="#7c3aed", ls=":", lw=1.0, alpha=0.75)
            ax.text(ll_bpx * 1.07, 0.014, f"Lossless\nLPCodec2\n({ll_bpx:.1f} B)", fontsize=7.4, color="#6d28d9", ha="left")
            ax.set_ylabel("Mean relative L₂ error ||x̂ − x||₂ / ||x||₂ (log scale — lower is better)")
            ax.set_title(
                "TESSERA v1.1 (WI 100% Land): Trained GeoRVQ vs. Zero-Shot Chunk-PCA & LPCodec2 (Relative L₂)",
                fontweight="bold",
            )
            ax.legend(loc="lower left", framealpha=0.93)
        else:
            ax.set_ylim(0.0, 1.04)
            ax.scatter([ll_bpx], [1.0], color="#7c3aed", marker="*", s=110, zorder=6, label=f"Lossless Int8+Scale + LPCodec2 ({ll_bpx:.1f} B/px)")
            ax.scatter([dclim_bpx], [1.0], color="#64748b", marker="X", s=65, zorder=6, label=f"Lossless dClimate v1.1 ({dclim_bpx:.1f} B/px)")
            ax.text(1.19, 0.465, "GeoRVQ ceiling\n(1.25 B/px)", fontsize=7.6, color="#b45309", fontweight="bold", ha="right")
            ax.set_ylabel("Non-local cosine similarity search Recall@10 (K=128 — higher is better)")
            ax.set_title(
                "TESSERA v1.1 (WI 100% Land): Trained GeoRVQ vs. Zero-Shot Chunk-PCA & LPCodec2 (Recall@10)",
                fontweight="bold",
            )
            ax.legend(loc="upper left", framealpha=0.93)

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        save_light_and_dark_png(fig, OUT_DIR / stem)
        plt.close(fig)
        print(f"Saved {stem} (light & dark PNG+SVG)", flush=True)


def main() -> None:
    data = json.loads(JSON_PATH.read_text())
    if "--dct-only" in sys.argv:
        data["lpcodecd_v11"]["wi_dct_pca_curves"] = compute_v11_dct_pca_curves()
        JSON_PATH.write_text(json.dumps(data, indent=2) + "\n")
        print(f"Updated {JSON_PATH}", flush=True)
    elif "--hybrid-only" in sys.argv:
        data["lpcodecd_v11"]["wi_hybrid_curves"] = compute_v11_hybrid_curves()
        JSON_PATH.write_text(json.dumps(data, indent=2) + "\n")
        print(f"Updated {JSON_PATH}", flush=True)
    elif "--render-only" not in sys.argv:
        data["lpcodecd_v11"]["wi_curves"] = compute_v11_curves()
        if (CACHE_DIR / "wi_driftless_v11_georvq_20_13_12.npy").exists():
            data["lpcodecd_v11"]["wi_hybrid_curves"] = compute_v11_hybrid_curves()
        data["lpcodecd_v11"]["wi_dct_pca_curves"] = compute_v11_dct_pca_curves()
        JSON_PATH.write_text(json.dumps(data, indent=2) + "\n")
        print(f"Updated {JSON_PATH}", flush=True)
    render_v11_figures(data)


if __name__ == "__main__":
    main()
