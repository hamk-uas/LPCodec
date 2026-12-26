#!/usr/bin/env python3
"""Out-of-sample hyperparameter Pareto optimization across TESSERA v2 compression families.

Sweeps parameterizations strictly on the two disjoint European TESSERA v2 cubes
(`Bavaria` 100% land and `Lake Garda / Alps` 62% land, `tmp/tessera_pca_search/`)
so that evaluation on `WI Driftless` and `CA Delta` has zero hyperparameter tuning leakage:

  1. Direct `LPCodec2` (`1` Zarr array):
     - Strict full-128 white-error (`K=128`, `dither="auto"`)
     - Joint `(K, tau)` Matryoshka-prefix + tolerance grid (`K in {8..128}`, `dither in {"auto", "none"}`)
  2. `Chunk-Local PCA 1x128x128 + LPCodec2` (`3`-array Zarr Group, exact `pinv(B_dec)`):
     - Strict full-rank uncorrelated white-error (`R=128`, `dither="auto"`)
     - Joint `(R, basis_tau, tau)` rank + tolerance grid (`R in {1..128}`, `dither in {"auto", "none"}`)
  3. Vector Quantization (`RVQ / Tessera-VQ` and `FAISS PQ`):
     - `RVQ` over `(tile_p in {64, 128, 256, 512}, stages S in {1..44}, k1 in {20, 256})`
     - `PQ` over `(tile_p in {256, 512}, subspaces M in {1, 2, 4, 8, 16, 32, 64}, k in {64, 256})`
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import lpcodec
import numpy as np
from lpcodec import Dither, Tolerance

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import bench_tessera_v2_case_study as bt  # noqa: E402
import exp_tessera_pca_locality_search as loc  # noqa: E402

OUT_JSON = ROOT / "docs" / "experiments" / "tessera_pareto_regimes.json"


def pareto_frontier(points: list[dict[str, Any]], metric: str, maximize: bool = False) -> list[dict[str, Any]]:
    """Extract the monotone rate-distortion Pareto frontier over `land_bytes_per_px`."""
    ordered = sorted(points, key=lambda p: (p["land_bytes_per_px"], -p[metric] if maximize else p[metric]))
    if maximize:
        hull = []
        best = -1e18
        for pt in ordered:
            if pt[metric] > best + 1e-5:
                best = pt[metric]
                hull.append(pt)
        return hull
    # Minimize (e.g. RMSE): lower rate AND lower RMSE dominates higher rate / higher RMSE
    hull = []
    best = 1e18
    for pt in ordered:
        if pt[metric] < best - 1e-5:
            best = pt[metric]
            hull.append(pt)
    return hull


def eval_direct_grid(emb: np.ndarray, valid: np.ndarray, prep: Any) -> dict[str, list[dict[str, Any]]]:
    H, W, D = emb.shape
    land_px = int(np.sum(valid))
    out: dict[str, list[dict[str, Any]]] = {"auto": [], "none": []}

    for dmode in ("auto", "none"):
        for k_pre in (8, 12, 16, 24, 32, 48, 64, 96, 128):
            taus = (
                (0.004, 0.008, 0.015, 0.025, 0.048, 0.075, 0.10, 0.14, 0.20, 0.28, 0.40, 0.55)
                if k_pre == 128
                else (0.048, 0.075, 0.10, 0.14, 0.20, 0.28, 0.40)
            )
            for tau in taus:
                tot = 0
                rec = np.zeros_like(emb)
                rec[~valid] = np.nan
                for r0 in range(0, H, 128):
                    for c0 in range(0, W, 128):
                        v_sub = valid[r0 : r0 + 128, c0 : c0 + 128]
                        if not np.any(v_sub):
                            continue
                        blk = np.ascontiguousarray(emb[r0 : r0 + 128, c0 : c0 + 128, :k_pre].transpose(2, 0, 1))
                        eb = lpcodec.encode(
                            blk,
                            tolerance=Tolerance.absolute(float(tau)),
                            nodata="nan",
                            subchunk_shape=[1, 64, 64],
                            dither=dmode,
                            preserve_zero_in_lossy=False,
                            num_threads=1,
                        )
                        tot += len(eb)
                        rec[r0 : r0 + 128, c0 : c0 + 128, :k_pre] = lpcodec.decode(eb, num_threads=1).transpose(1, 2, 0)
                diff = rec[valid] - emb[valid]
                rmse = float(np.sqrt(np.mean(diff * diff)))
                r10 = float(loc.eval_nonlocal_recall10(rec, prep))
                out[dmode].append({
                    "K": k_pre,
                    "tau": tau,
                    "dither": dmode,
                    "land_bytes_per_px": round(tot / land_px, 3),
                    "rmse": round(rmse, 5),
                    "recall_k128": round(r10, 4),
                })
    return out


def eval_pca_grid(emb: np.ndarray, valid: np.ndarray, prep: Any) -> dict[str, list[dict[str, Any]]]:
    H, W, D = emb.shape
    land_px = int(np.sum(valid))

    # Precompute 128x128 block SVDs once
    blocks = []
    for r0 in range(0, H, 128):
        for c0 in range(0, W, 128):
            v_sub = valid[r0 : r0 + 128, c0 : c0 + 128]
            if not np.any(v_sub):
                continue
            sub_hw = emb[r0 : r0 + 128, c0 : c0 + 128]
            fv = sub_hw[v_sub].astype(np.float64)
            mu = fv.mean(axis=0).astype(np.float32)
            mu_b = lpcodec.encode(mu)
            mu_d = lpcodec.decode(mu_b).astype(np.float64)
            if fv.shape[0] >= 2:
                _, _, vt = np.linalg.svd(fv - mu_d, full_matrices=False)
                q_full = np.eye(D, dtype=np.float64)
                q_full[: vt.shape[0], :] = vt
            else:
                q_full = np.eye(D, dtype=np.float64)
            blocks.append((r0, c0, v_sub, fv, mu_d, len(mu_b), q_full.astype(np.float32)))

    from concurrent.futures import ThreadPoolExecutor

    jobs: list[tuple[str, int, float]] = []
    for dmode in ("auto", "none"):
        r_candidates = (
            (8, 12, 16, 24, 32, 48, 64, 96, 128)
            if dmode == "auto"
            else (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
        )
        for r_comp in r_candidates:
            if r_comp <= 4:
                btaus = (3e-3, 5e-3, 1e-2)
            elif r_comp <= 32:
                btaus = (1e-3, 3e-3, 5e-3)
            elif r_comp <= 64:
                btaus = (1e-3, 2e-3)
            else:
                btaus = (2e-4, 1e-3) if r_comp == 128 else (1e-3,)
            for btau in btaus:
                if dmode == "auto" and btau > 3e-3:
                    continue
                jobs.append((dmode, r_comp, btau))

    def _run_job(job: tuple[str, int, float]) -> tuple[str, list[dict[str, Any]]]:
        dmode, r_comp, btau = job
        encoded_bases = []
        for r0, c0, v_sub, fv, mu_d, mu_len, q_full in blocks:
            q_sub = q_full[:r_comp]
            bb = lpcodec.encode(
                q_sub,
                tolerance=Tolerance.absolute(float(btau)),
                dither=Dither.none(),
                preserve_zero_in_lossy=True,
                num_threads=1,
            )
            bd = lpcodec.decode(bb, num_threads=1).astype(np.float64)
            binv = np.linalg.pinv(bd, rcond=1e-4)
            proj_v = (fv - mu_d) @ binv
            sc_blk = np.full((r_comp, 128, 128), np.nan, dtype=np.float32)
            sc_blk[:, v_sub] = proj_v.T.astype(np.float32)
            encoded_bases.append((r0, c0, v_sub, fv, mu_d, mu_len, q_sub, len(bb), bd, sc_blk))

        if r_comp == 128:
            taus = (0.004, 0.008, 0.015, 0.025, 0.048, 0.075, 0.10, 0.15, 0.22, 0.32, 0.45, 0.65)
        elif r_comp <= 4:
            taus = (0.45, 0.65, 0.90, 1.25, 1.75, 2.50)
        else:
            taus = (0.06, 0.10, 0.15, 0.22, 0.32, 0.45, 0.65, 0.90)

        job_pts: list[dict[str, Any]] = []
        for tau in taus:
            if r_comp == 128 and btau < 1e-3 and tau > 0.015:
                continue
            tot = 0
            rec = np.full_like(emb, np.nan)
            for r0, c0, v_sub, fv, mu_d, mu_len, q_sub, b_len, bd, sc_blk in encoded_bases:
                if dmode == "none":
                    finite_sc = np.where(np.isfinite(sc_blk), np.abs(sc_blk), 0.0)
                    act = np.any(finite_sc >= tau, axis=(1, 2))
                    r_act = int(np.max(np.where(act)[0]) + 1) if np.any(act) else 0
                else:
                    r_act = r_comp

                if r_act == 0:
                    tot += mu_len
                    blk_rec = np.full((128, 128, D), np.nan, dtype=np.float32)
                    blk_rec[v_sub] = mu_d.astype(np.float32)
                    rec[r0 : r0 + 128, c0 : c0 + 128] = blk_rec
                    continue

                if r_act < r_comp:
                    q_pruned = q_sub.copy()
                    q_pruned[r_act:, :] = 0.0
                    bb_p = lpcodec.encode(
                        q_pruned,
                        tolerance=Tolerance.absolute(float(btau)),
                        dither=Dither.none(),
                        preserve_zero_in_lossy=True,
                        num_threads=1,
                    )
                    bd_p = lpcodec.decode(bb_p, num_threads=1)[:r_act].astype(np.float64)
                    binv_p = np.linalg.pinv(bd_p, rcond=1e-4)
                    sc_act = np.full((r_act, 128, 128), np.nan, dtype=np.float32)
                    sc_act[:, v_sub] = ((fv - mu_d) @ binv_p).T.astype(np.float32)
                    b_used = len(bb_p)
                    bd_used = bd_p
                else:
                    sc_act = sc_blk
                    b_used = b_len
                    bd_used = bd

                sc_b_tot = 0
                sd_full = np.empty((r_act, 128, 128), dtype=np.float32)
                for b0 in range(0, r_act, 16):
                    b1 = min(r_act, b0 + 16)
                    eb = lpcodec.encode(
                        np.ascontiguousarray(sc_act[b0:b1]),
                        tolerance=Tolerance.absolute(float(tau)),
                        nodata="nan",
                        subchunk_shape=[1, 64, 64],
                        dither=dmode,
                        preserve_zero_in_lossy=False,
                        num_threads=1,
                    )
                    sc_b_tot += len(eb)
                    sd_full[b0:b1] = lpcodec.decode(eb, num_threads=1)

                tot += mu_len + b_used + sc_b_tot
                sd_v = sd_full[:, v_sub].T.astype(np.float64)
                blk_rec = np.full((128, 128, D), np.nan, dtype=np.float32)
                blk_rec[v_sub] = (sd_v @ bd_used + mu_d).astype(np.float32)
                rec[r0 : r0 + 128, c0 : c0 + 128] = blk_rec

            diff = rec[valid] - emb[valid]
            rmse = float(np.sqrt(np.mean(diff * diff)))
            r10 = float(loc.eval_nonlocal_recall10(rec, prep))
            job_pts.append({
                "R": r_comp,
                "basis_tau": btau,
                "tau": tau,
                "dither": dmode,
                "land_bytes_per_px": round(tot / land_px, 3),
                "rmse": round(rmse, 5),
                "recall_k128": round(r10, 4),
            })
        return dmode, job_pts

    out: dict[str, list[dict[str, Any]]] = {"auto": [], "none": []}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for dmode, job_pts in pool.map(_run_job, jobs):
            out[dmode].extend(job_pts)
    return out


def eval_vq_grids(emb: np.ndarray, valid: np.ndarray, prep: Any) -> dict[str, list[dict[str, Any]]]:
    H, W, D = emb.shape
    land_px = int(np.sum(valid))
    emb_4d = emb[None, ...]

    rvq_pts: list[dict[str, Any]] = []
    # Sweep tile_p in {64, 128, 256, 512} x stages S in {1, 2, 4, 8, 16, 32} x k1 in {20, 256}
    for tile_p in (64, 128, 256, 512):
        max_s = 32 if tile_p >= 256 else (8 if tile_p == 128 else 4)
        s_targets = [s for s in (1, 2, 4, 8, 16, 32) if s <= max_s]
        for k1 in (20, 256):
            if tile_p <= 128 and k1 == 256 and max_s > 2:
                s_run = [1, 2, 4]
            else:
                s_run = s_targets
            s_max = max(s_run)
            s_set = set(s_run)
            # Tile-wise residual VQ
            ny, nx = H // tile_p, W // tile_p
            tiles_res = []
            tiles_kw: list[dict[str, Any]] = []
            for ty in range(ny):
                for tx in range(nx):
                    v = valid[ty * tile_p : (ty + 1) * tile_p, tx * tile_p : (tx + 1) * tile_p]
                    fv = emb[ty * tile_p : (ty + 1) * tile_p, tx * tile_p : (tx + 1) * tile_p][v].copy()
                    tiles_res.append((ty, tx, v, fv))
                    tiles_kw.append({"v": np.packbits(v.ravel())} if not np.all(v) else {})

            for si in range(s_max):
                k = k1 if si == 0 else 256
                for idx_t, (ty, tx, v, fv) in enumerate(tiles_res):
                    if fv.shape[0] == 0:
                        continue
                    cb = bt.kmeans_fit(fv, min(k, fv.shape[0]), seed=42 + si, n_iter=15)
                    iv = bt.assign_blocked(fv, cb)
                    q, lo, hi = bt.quantize_codebook_uint8(cb[None])
                    cb_r = bt.dequantize_codebook_uint8(q, lo, hi)[0]
                    fv_new = (fv - cb_r[iv]).astype(np.float32)
                    tiles_res[idx_t] = (ty, tx, v, fv_new)
                    idx_plane = np.zeros((tile_p, tile_p), dtype=np.uint8)
                    idx_plane[v] = iv.astype(np.uint8)
                    tiles_kw[idx_t][f"q{si}"], tiles_kw[idx_t][f"lo{si}"], tiles_kw[idx_t][f"hi{si}"] = q, lo, hi
                    tiles_kw[idx_t][f"i{si}"] = idx_plane

                s_now = si + 1
                if s_now in s_set:
                    tot_b = 0
                    rec = np.full_like(emb, np.nan)
                    for idx_t, (ty, tx, v, _) in enumerate(tiles_res):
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
                        rec[ty * tile_p : (ty + 1) * tile_p, tx * tile_p : (tx + 1) * tile_p] = acc
                    diff = rec[valid] - emb[valid]
                    rvq_pts.append({
                        "tile_p": tile_p,
                        "stages": s_now,
                        "k1": k1,
                        "land_bytes_per_px": round(tot_b / land_px, 3),
                        "rmse": round(float(np.sqrt(np.mean(diff * diff))), 5),
                        "recall_k128": round(float(loc.eval_nonlocal_recall10(rec, prep)), 4),
                    })

    pq_pts: list[dict[str, Any]] = []
    for tile_p in (256, 512):
        ny, nx = H // tile_p, W // tile_p
        for m_sub in (1, 2, 4, 8, 16, 32, 64):
            d_sub = D // m_sub
            for k in (64, 256):
                tot_b = 0
                rec = np.full_like(emb, np.nan)
                for ty in range(ny):
                    for tx in range(nx):
                        v = valid[ty * tile_p : (ty + 1) * tile_p, tx * tile_p : (tx + 1) * tile_p]
                        if not np.any(v):
                            continue
                        fv = emb[ty * tile_p : (ty + 1) * tile_p, tx * tile_p : (tx + 1) * tile_p][v]
                        k_eff = min(k, fv.shape[0])
                        cbooks = np.zeros((m_sub, k_eff, d_sub), dtype=np.float32)
                        ix = np.zeros((m_sub, tile_p, tile_p), dtype=np.uint8)
                        rt = np.zeros((tile_p, tile_p, D), dtype=np.float32)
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
                        raw = buf.getvalue()
                        tot_b += len(raw)
                        for mi in range(m_sub):
                            cm = bt.dequantize_codebook_uint8(cq[mi : mi + 1], clo[mi : mi + 1], chi[mi : mi + 1])[0]
                            rt[:, :, mi * d_sub : (mi + 1) * d_sub] = cm[ix[mi]]
                        if not np.all(v):
                            rt = np.where(v[..., None], rt, np.float32(np.nan))
                        rec[ty * tile_p : (ty + 1) * tile_p, tx * tile_p : (tx + 1) * tile_p] = rt
                diff = rec[valid] - emb[valid]
                pq_pts.append({
                    "tile_p": tile_p,
                    "M": m_sub,
                    "k": k,
                    "land_bytes_per_px": round(tot_b / land_px, 3),
                    "rmse": round(float(np.sqrt(np.mean(diff * diff))), 5),
                    "recall_k128": round(float(loc.eval_nonlocal_recall10(rec, prep)), 4),
                })

    return {"rvq": rvq_pts, "pq": pq_pts}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Out-of-sample hyperparameter Pareto search on Bavaria & Garda/Alps.")
    ap.add_argument("--pca-only", action="store_true", help="Recompute PCA frontiers while keeping cached Direct & VQ frontiers.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    cached = json.loads(OUT_JSON.read_text()) if (args.pca_only and OUT_JSON.exists()) else None
    bav_4d, _ = loc.load_search_cube("bavaria_1024_2021_2024")
    gar_4d, _ = loc.load_search_cube("garda_alps_1024_2021_2024")
    sites = {
        "bavaria": bav_4d[2, :512, :512, :].copy(),
        "garda_alps": gar_4d[2, 256:768, 256:768, :].copy(),
    }

    results: dict[str, Any] = {"sites": {}}
    for sname, emb in sites.items():
        ts = time.perf_counter()
        valid = np.isfinite(emb[..., 0])
        prep = loc.prepare_nonlocal_recall_queries(emb, n_queries=500, seed=20261226)
        pca = eval_pca_grid(emb, valid, prep)

        if cached is not None and sname in cached.get("sites", {}):
            prev_f = cached["sites"][sname]["frontiers"]
            frontiers = {
                **prev_f,
                "pca_dith_white_r128": sorted(
                    [
                        p
                        for p in pca["auto"]
                        if p["R"] == 128 and (p["basis_tau"] == 2e-4 if p["tau"] <= 0.005 else p["basis_tau"] == 1e-3)
                    ],
                    key=lambda p: p["land_bytes_per_px"],
                ),
                "pca_dith_rmse": pareto_frontier(pca["auto"], "rmse", False),
                "pca_dith_recall": pareto_frontier(pca["auto"], "recall_k128", True),
                "pca_undith_rmse": pareto_frontier(pca["none"], "rmse", False),
                "pca_undith_recall": pareto_frontier(pca["none"], "recall_k128", True),
            }
        else:
            direct = eval_direct_grid(emb, valid, prep)
            vq = eval_vq_grids(emb, valid, prep)
            frontiers = {
                "direct_dith_white_k128": [p for p in direct["auto"] if p["K"] == 128],
                "direct_dith_rmse": pareto_frontier(direct["auto"], "rmse", False),
                "direct_dith_recall": pareto_frontier(direct["auto"], "recall_k128", True),
                "direct_undith_rmse": pareto_frontier(direct["none"], "rmse", False),
                "direct_undith_recall": pareto_frontier(direct["none"], "recall_k128", True),
                "pca_dith_white_r128": sorted(
                    [
                        p
                        for p in pca["auto"]
                        if p["R"] == 128 and (p["basis_tau"] == 2e-4 if p["tau"] <= 0.005 else p["basis_tau"] == 1e-3)
                    ],
                    key=lambda p: p["land_bytes_per_px"],
                ),
                "pca_dith_rmse": pareto_frontier(pca["auto"], "rmse", False),
                "pca_dith_recall": pareto_frontier(pca["auto"], "recall_k128", True),
                "pca_undith_rmse": pareto_frontier(pca["none"], "rmse", False),
                "pca_undith_recall": pareto_frontier(pca["none"], "recall_k128", True),
                "rvq_rmse": pareto_frontier(vq["rvq"], "rmse", False),
                "rvq_recall": pareto_frontier(vq["rvq"], "recall_k128", True),
                "pq_rmse": pareto_frontier(vq["pq"], "rmse", False),
                "pq_recall": pareto_frontier(vq["pq"], "recall_k128", True),
            }
        results["sites"][sname] = {"frontiers": frontiers}
        print(f"\n=== {sname} completed in {time.perf_counter() - ts:.1f}s ===")
        for fk in (
            "direct_dith_rmse",
            "direct_dith_recall",
            "direct_undith_rmse",
            "pca_dith_white_r128",
            "pca_dith_rmse",
            "pca_undith_rmse",
            "rvq_rmse",
            "pq_rmse",
        ):
            print(f"  [{fk}]")
            for p in frontiers[fk]:
                cfg = ", ".join(f"{k}={v}" for k, v in p.items() if k not in ("land_bytes_per_px", "rmse", "recall_k128", "dither"))
                print(f"    {p['land_bytes_per_px']:6.2f} B/px | {cfg:28s} -> RMSE={p['rmse']:.4f} R@10={p['recall_k128']:.3f}")

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
