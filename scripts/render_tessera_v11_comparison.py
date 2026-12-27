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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import bench_tessera_v2_case_study as bt  # noqa: E402
import update_tessera_lpcodecd_study as up  # noqa: E402
from svg_theme import save_light_and_dark_png  # noqa: E402

CACHE_DIR = ROOT / "tmp" / "tessera_case_study"
JSON_PATH = ROOT / "docs" / "experiments" / "tessera_v2_case_study.json"
OUT_DIR = ROOT / "docs" / "images"


def load_wi_v11() -> tuple[np.ndarray, np.ndarray, dict[str, Any], float]:
    v11 = np.load(CACHE_DIR / "wi_driftless_v11_2019_2021.npz")
    q_all = v11["q"]  # (3, 128, 512, 512) int8
    s_all = v11["s"]  # (3, 512, 512) float32
    cdls = [np.load(CACHE_DIR / f"wi_driftless_{yr}_raw_and_emb.npz")["cdl"] for yr in (2019, 2020, 2021)]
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


def render_v11_figures(data: dict[str, Any]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.6,
        "axes.titlesize": 10.3,
        "axes.labelsize": 9.4,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.3,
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
            (hyb["georvq_plus_pca_r3"], "land_bytes_per_px", "[Hybrid] GeoRVQ 1.25 B + Chunk-PCA + LPCodec2 residual", "#14b8a6", "-", "v", 2.1, True, 0.5),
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
                "TESSERA v1.1 (WI 100% Land): Trained GeoRVQ & Tessera-VQ vs. Chunk-PCA + LPCodec2 (Relative L₂)",
                fontweight="bold",
            )
            ax.legend(loc="lower left", framealpha=0.93)
        else:
            ax.set_ylim(0.0, 1.04)
            ax.scatter([ll_bpx], [1.0], color="#7c3aed", marker="*", s=110, zorder=6, label=f"Lossless Int8+Scale + LPCodec2 ({ll_bpx:.1f} B/px)")
            ax.scatter([dclim_bpx], [1.0], color="#64748b", marker="X", s=65, zorder=6, label=f"Lossless dClimate v1.1 ({dclim_bpx:.1f} B/px)")
            ax.text(1.36, 0.36, "GeoRVQ ceiling\n(1.25 B/px)", fontsize=7.6, color="#b45309", fontweight="bold")
            ax.set_ylabel("Non-local cosine similarity search Recall@10 (K=128 — higher is better)")
            ax.set_title(
                "TESSERA v1.1 (WI 100% Land): Trained GeoRVQ & Tessera-VQ vs. Chunk-PCA + LPCodec2 (Recall@10)",
                fontweight="bold",
            )
            ax.legend(loc="upper left", framealpha=0.93)

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        save_light_and_dark_png(fig, OUT_DIR / stem)
        plt.close(fig)
        print(f"Saved {stem} (light & dark PNG+SVG)", flush=True)


def main() -> None:
    data = json.loads(JSON_PATH.read_text())
    if "--hybrid-only" in sys.argv:
        data["lpcodecd_v11"]["wi_hybrid_curves"] = compute_v11_hybrid_curves()
        JSON_PATH.write_text(json.dumps(data, indent=2) + "\n")
        print(f"Updated {JSON_PATH}", flush=True)
    elif "--render-only" not in sys.argv:
        data["lpcodecd_v11"]["wi_curves"] = compute_v11_curves()
        if (CACHE_DIR / "wi_driftless_v11_georvq_20_13_12.npy").exists():
            data["lpcodecd_v11"]["wi_hybrid_curves"] = compute_v11_hybrid_curves()
        JSON_PATH.write_text(json.dumps(data, indent=2) + "\n")
        print(f"Updated {JSON_PATH}", flush=True)
    render_v11_figures(data)


if __name__ == "__main__":
    main()
