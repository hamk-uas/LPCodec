#!/usr/bin/env python3
"""Render a full `B/px (b/el)` vs. compression-method RGB (`[ch0, ch1, ch2]`) visual
comparison table for `TESSERA v1.1` on `WI Driftless` (2020, 100% land), spanning
`~0.0625 B/px` (`~0.004 b/el`) up to `~32 B/px` (`~2.00 b/el`), with `GeoRVQ`
(`<= 1.25 B/px`) and its `GeoRVQ 1.25 B + Chunk-PCA + LPCodec2` hybrid extension
(`>= 4 B/px`) in the same column.

Outputs (light & GitHub dark PNG + SVG):
  - `docs/images/tessera_v11_rgb_comparison_wi.{png,svg}` & `-dark.{png,svg}`
"""

from __future__ import annotations

import io
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import bench_tessera_v2_case_study as bt  # noqa: E402
import exp_tessera_pca_locality_search as loc  # noqa: E402
import render_tessera_rgb_table as rt  # noqa: E402
from svg_theme import save_light_and_dark_png  # noqa: E402

CACHE_DIR = ROOT / "tmp" / "tessera_case_study"
JSON_PATH = ROOT / "docs" / "experiments" / "tessera_v2_case_study.json"
OUT_DIR = ROOT / "docs" / "images"

GEORVQ_BASE_BPX = 1.251

METHOD_COLUMNS: list[tuple[str, str, str]] = [
    ("georvq_hybrid", "GeoRVQ (≤1.25 B)\n+ Chunk-PCA res.", "#f59e0b"),
    ("rvq", "Multi-Stage RVQ\n(Tessera-VQ @ 1 B)", "#e11d48"),
    ("pca_undith", "Chunk-PCA 128² +\nLPCodec2 (R3: R,τ)", "#10b981"),
    ("pca_dith", "Chunk-PCA 128² +\nLPCodec2 (R2: Uncorr.)", "#059669"),
    ("direct_undith", "Direct LPCodec2\n(R3: K=128 Undith)", "#0284c7"),
    ("direct_dith", "Direct LPCodec2\n(R1: K=128 Indep.)", "#1d4ed8"),
]

TARGET_ROWS_BPX: list[tuple[float, str]] = [
    (0.0625, "~0.06 B/px\n(~0.004 b/el)\n(~2112×*)"),
    (0.25, "~0.25 B/px\n(~0.016 b/el)\n(~528×*)"),
    (1.0, "~1 B/px\n(~0.06 b/el)\n(~132×*)"),
    (4.0, "~4 B/px\n(~0.25 b/el)\n(~33×*)"),
    (16.0, "~16 B/px\n(~1.00 b/el)\n(~8.3×*)"),
    (32.0, "~32 B/px\n(~2.00 b/el)\n(~4.1×*)"),
]

GEORVQ_PURE_RUNGS: dict[float, tuple[str, float]] = {
    0.0625: ("20-2-0", 0.063),
    0.25: ("20-13-1", 0.217),
    1.0: ("20-13-9", 0.968),
}

HYB_PCA_R_BY_TARGET: dict[float, tuple[int, float]] = {
    4.0: (12, 1e-3),
    16.0: (48, 1e-3),
    32.0: (128, 1e-3),
}

PCA_R_BY_TARGET: dict[float, tuple[int, float]] = {
    0.0625: (1, 5e-3),
    0.25: (2, 5e-3),
    1.0: (6, 3e-3),
    4.0: (16, 1e-3),
    16.0: (48, 1e-3),
    32.0: (128, 1e-3),
}


def eval_rvq_v11_targets(emb: np.ndarray, targets: list[float]) -> dict[float, tuple[float, np.ndarray, str] | tuple[None, float, None]]:
    """Evaluate p=512 RVQ across k1 in {4, 20, 256} and S=1..36 to match targets from 0.0625 to 32 B/px."""
    h, w, d = emb.shape
    land_px = h * w
    candidates: list[tuple[float, np.ndarray, str]] = []

    for k1, s_max in ((4, 1), (20, 2), (256, 36)):
        fv = emb.reshape(-1, d).copy()
        acc = np.zeros((h, w, d), dtype=np.float32)
        kw: dict[str, Any] = {}
        for si in range(s_max):
            k = k1 if si == 0 else 256
            cb = bt.kmeans_fit(fv, min(k, fv.shape[0]), seed=42 + si, n_iter=15)
            iv = bt.assign_blocked(fv, cb)
            q, lo, hi = bt.quantize_codebook_uint8(cb[None])
            cb_r = bt.dequantize_codebook_uint8(q, lo, hi)[0]
            fv = (fv - cb_r[iv]).astype(np.float32)
            idx_plane = iv.reshape(h, w).astype(np.uint8)
            kw[f"q{si}"], kw[f"lo{si}"], kw[f"hi{si}"], kw[f"i{si}"] = q, lo, hi, idx_plane
            acc = acc + cb_r[idx_plane]
            s_now = si + 1
            est_bpx = s_now * 0.94
            if s_now <= 5 or any(abs(est_bpx - t) < 3.5 for t in targets):
                buf = io.BytesIO()
                np.savez_compressed(buf, **kw)
                bpx = len(buf.getvalue()) / land_px
                candidates.append((bpx, acc.copy(), f"p512,S={s_now},k1={k1}"))

    min_bpx = min(c[0] for c in candidates)
    out: dict[float, Any] = {}
    for tbpx in targets:
        best = min(candidates, key=lambda c: abs(c[0] - tbpx))
        if best[0] > tbpx * 1.25:
            out[tbpx] = (None, min_bpx, None)
        else:
            out[tbpx] = best
    return out


def main() -> None:
    t0 = time.perf_counter()
    v11 = np.load(CACHE_DIR / "wi_driftless_v11_2019_2021.npz")
    q20 = v11["q"][1]
    s20 = v11["s"][1]
    emb20 = (q20.astype(np.float32) * s20[None, :, :]).transpose(1, 2, 0)  # (512, 512, 128)
    g_rungs = np.load(CACHE_DIR / "wi_driftless_v11_2020_georvq_rungs.npz")
    rec_g_base = g_rungs["20-13-12"].astype(np.float32)
    res20 = (emb20 - rec_g_base).astype(np.float32)

    # Same 128x128 Wisconsin crop origin as Fig. 3(a) for direct visual consistency
    r0, c0 = 160, 32
    bounds = rt.compute_locked_rgb_bounds(emb20)
    cache_pkl = CACHE_DIR / "wi_v11_rgb_table_cache.pkl"

    if "--render-only" in sys.argv and cache_pkl.exists():
        cell_data = pickle.loads(cache_pkl.read_bytes())
        print(f"Loaded cached cell data from {cache_pkl}", flush=True)
    else:
        prep = loc.prepare_nonlocal_recall_queries(emb20, n_queries=500, seed=20261226)
        src_norms = np.maximum(np.linalg.norm(emb20.reshape(-1, 128).astype(np.float64), axis=-1), 1e-6)

        pca_blocks = rt.precompute_pca_blocks(emb20)
        hyb_pca_blocks = rt.precompute_pca_blocks(res20)
        targets = [t for t, _ in TARGET_ROWS_BPX]
        rvq_by_target = eval_rvq_v11_targets(emb20, targets)

        cell_data: dict[tuple[int, int], Any] = {}

        def _score_store(ri: int, ci: int, kind: str, tbpx: float, bpx: float, rec: np.ndarray, tag: str = "") -> None:
            diff = (rec - emb20).reshape(-1, 128).astype(np.float64)
            rel_l2 = float(np.mean(np.linalg.norm(diff, axis=-1) / src_norms))
            r10 = float(loc.eval_nonlocal_recall10(rec, prep))
            terr = rt.terracing_pct(rec, emb20)
            cell_data[(ri, ci)] = (bpx, rel_l2, r10, terr, rec[r0 : r0 + 128, c0 : c0 + 128, :3].copy(), tag)
            print(
                f"  row={tbpx:6.4f} col={ci} ({kind:13s}): {bpx:6.3f} B/px ({bpx/16:6.4f} b/el) | "
                f"relL2={rel_l2:.3f} | R@10={r10:.2f} | Terr={terr:5.2f}% {tag}",
                flush=True,
            )

        for ci, (kind, _lbl, _col_hex) in enumerate(METHOD_COLUMNS):
            for ri, (tbpx, _rlbl) in enumerate(TARGET_ROWS_BPX):
                if kind == "georvq_hybrid":
                    if tbpx in GEORVQ_PURE_RUNGS:
                        rg, bpx = GEORVQ_PURE_RUNGS[tbpx]
                        _score_store(ri, ci, kind, tbpx, bpx, g_rungs[rg].astype(np.float32), f"GeoRVQ {rg}")
                    else:
                        r_c, btau = HYB_PCA_R_BY_TARGET[tbpx]
                        res_target = tbpx - GEORVQ_BASE_BPX
                        tau, got_res, rec_res = rt.search_tau_for_target_bpx(
                            res_target, 0.005, 3.0,
                            lambda t, rc=r_c, bt_=btau: rt.eval_pca_2020(res20, hyb_pca_blocks, rc, t, "none", bt_),
                        )
                        assert tau is not None and rec_res is not None
                        _score_store(ri, ci, kind, tbpx, GEORVQ_BASE_BPX + got_res, rec_g_base + rec_res, "+PCA res")
                elif kind == "rvq":
                    entry = rvq_by_target[tbpx]
                    if entry[0] is None:
                        cell_data[(ri, ci)] = ("FLOOR", entry[1])
                        print(f"  row={tbpx:6.4f} col={ci} ({kind:13s}): FLOOR {entry[1]:.3f} B/px", flush=True)
                    else:
                        _score_store(ri, ci, kind, tbpx, entry[0], entry[1], entry[2])
                elif kind == "pca_undith":
                    r_c, btau = PCA_R_BY_TARGET[tbpx]
                    tau, got, rec = rt.search_tau_for_target_bpx(
                        tbpx, 0.005, 10.0,
                        lambda t, rc=r_c, bt_=btau: rt.eval_pca_2020(emb20, pca_blocks, rc, t, "none", bt_),
                    )
                    if tau is None:
                        cell_data[(ri, ci)] = ("FLOOR", got)
                        print(f"  row={tbpx:6.4f} col={ci} ({kind:13s}): FLOOR {got:.3f} B/px", flush=True)
                    else:
                        assert rec is not None
                        _score_store(ri, ci, kind, tbpx, got, rec, f"R={r_c}")
                elif kind == "pca_dith":
                    tau, got, rec = rt.search_tau_for_target_bpx(
                        tbpx, 0.01, 45.0,
                        lambda t: rt.eval_pca_2020(emb20, pca_blocks, 128, t, "auto", 1e-3),
                    )
                    if tau is None:
                        cell_data[(ri, ci)] = ("FLOOR", got)
                        print(f"  row={tbpx:6.4f} col={ci} ({kind:13s}): FLOOR {got:.3f} B/px", flush=True)
                    else:
                        assert rec is not None
                        _score_store(ri, ci, kind, tbpx, got, rec)
                elif kind == "direct_undith":
                    tau, got, rec = rt.search_tau_for_target_bpx(
                        tbpx, 0.01, 14.0,
                        lambda t: rt.eval_direct_2020(emb20, 128, t, "none"),
                    )
                    if tau is None:
                        cell_data[(ri, ci)] = ("FLOOR", got)
                        print(f"  row={tbpx:6.4f} col={ci} ({kind:13s}): FLOOR {got:.3f} B/px", flush=True)
                    else:
                        assert rec is not None
                        _score_store(ri, ci, kind, tbpx, got, rec)
                elif kind == "direct_dith":
                    tau, got, rec = rt.search_tau_for_target_bpx(
                        tbpx, 0.01, 60.0,
                        lambda t: rt.eval_direct_2020(emb20, 128, t, "auto"),
                    )
                    if tau is None:
                        cell_data[(ri, ci)] = ("FLOOR", got)
                        print(f"  row={tbpx:6.4f} col={ci} ({kind:13s}): FLOOR {got:.3f} B/px", flush=True)
                    else:
                        assert rec is not None
                        _score_store(ri, ci, kind, tbpx, got, rec)

        cache_pkl.write_bytes(pickle.dumps(cell_data))
        print(f"Saved cell cache to {cache_pkl}", flush=True)

    # Render square-cell grid matching Figures 3(a)-(b)
    ncols = 1 + len(METHOD_COLUMNS)
    nrows = len(TARGET_ROWS_BPX)
    cell_in = 1.98
    gap_in = 0.34
    left_in, right_in = 1.12, 0.14
    bottom_in, top_in = 0.14, 1.38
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
        f"TESSERA v1.1 RGB Comparison — Wisconsin Driftless Area (2020, 100% Land, crop @ y={r0}..{r0+128}, x={c0}..{c0+128})\n"
        "([ch0, ch1, ch2] locked ground-truth RGB · *compression ratio vs. 132 B/px v1.1 int8+scale · outer red ticks mark 128×128 chunk seams)",
        fontsize=11.0,
        fontweight="bold",
        y=0.988,
    )

    full_rgb = rt.apply_locked_rgb(emb20[:, :, :3], bounds)
    orig_zoom = rt.apply_locked_rgb(emb20[r0 : r0 + 128, c0 : c0 + 128, :3], bounds)
    yt_seam = [g - r0 - 0.5 for g in (128, 256, 384) if r0 < g < r0 + 128]
    xt_seam = [g - c0 - 0.5 for g in (128, 256, 384) if c0 < g < c0 + 128]

    for ri, (_tbpx, row_lbl) in enumerate(TARGET_ROWS_BPX):
        ax0 = axes[ri, 0]
        if ri == 0:
            ax0.imshow(full_rgb, interpolation="nearest")
            for g in (128, 256, 384):
                ax0.axhline(g - 0.5, color="#facc15", ls="--", lw=0.75, alpha=0.80)
                ax0.axvline(g - 0.5, color="#facc15", ls="--", lw=0.75, alpha=0.80)
            ax0.add_patch(plt.Rectangle((c0 - 0.5, r0 - 0.5), 128, 128, fill=False, edgecolor="#ef4444", linewidth=1.4))
            ax0.text(
                0.5, 1.20, "Reference Scene\n(v1.1 Int8+Scale)",
                transform=ax0.transAxes, ha="center", va="bottom", fontsize=8.8, fontweight="bold",
            )
            ax0.set_title("Full 512×512 · Red = Zoom\n132 B/px (8.25 b/el)", fontsize=6.9, pad=3.2, linespacing=1.18)
            ax0.set_xticks([])
            ax0.set_yticks([])
        else:
            ax0.imshow(orig_zoom, interpolation="nearest")
            ax0.set_title("132 B/px (8.25 b/el)\nRelL₂ 0 · R@10 1.00 · Exact", fontsize=6.9, pad=3.2, linespacing=1.18)
            ax0.set_xticks(xt_seam)
            ax0.set_yticks(yt_seam)
            ax0.set_xticklabels([])
            ax0.set_yticklabels([])
            ax0.tick_params(axis="both", which="both", length=3.2, width=1.1, color="#dc2626", top=True, right=True)
        for sp in ax0.spines.values():
            sp.set_edgecolor("#94a3b8")
            sp.set_linewidth(0.8)
        ax0.set_ylabel(row_lbl, fontsize=8.5, fontweight="bold", labelpad=6)

        for ci, (kind, col_lbl, col_hex) in enumerate(METHOD_COLUMNS):
            ax = axes[ri, 1 + ci]
            if ri == 0:
                if kind == "georvq_hybrid":
                    ax.text(
                        0.5, 1.29, "GeoRVQ (≤1.25 B)",
                        transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                        color="#f59e0b",
                    )
                    ax.text(
                        0.5, 1.20, "+ Chunk-PCA+LPCodec2",
                        transform=ax.transAxes, ha="center", va="bottom", fontsize=8.0, fontweight="bold",
                        color="#14b8a6",
                    )
                else:
                    ax.text(
                        0.5, 1.20, col_lbl,
                        transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                        color=col_hex,
                    )
            entry = cell_data[(ri, ci)]
            if isinstance(entry, tuple) and entry[0] == "FLOOR":
                fl = float(entry[1])
                fl_s = f"{fl:.3f}" if fl < 0.2 else (f"{fl:.2f}" if fl < 10.0 else f"{fl:.1f}")
                ax.set_facecolor("#f1f5f9")
                ax.text(
                    0.5, 0.5,
                    f"—\nStructural floor\n({fl_s} B/px)",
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
                bpx, rel_l2, r10, terr, crop_rec, tag = entry
                ax.imshow(rt.apply_locked_rgb(crop_rec, bounds), interpolation="nearest")
                ax.set_xticks(xt_seam)
                ax.set_yticks(yt_seam)
                ax.set_xticklabels([])
                ax.set_yticklabels([])
                ax.tick_params(axis="both", which="both", length=3.2, width=1.1, color="#dc2626", top=True, right=True)
                bpe = bpx / 16.0
                bpx_s = f"{bpx:.3f}" if bpx < 0.2 else (f"{bpx:.2f}" if bpx < 10.0 else f"{bpx:.1f}")
                bpe_s = f"{bpe:.3f}" if bpe < 0.05 else f"{bpe:.2f}"
                t_s = f"{terr:.2f}%" if terr < 1.0 else f"{terr:.1f}%"
                rl2_s = f"{rel_l2:.2f}" if rel_l2 >= 1.0 else f"{rel_l2:.3f}"
                hyb_prefix = "[Hybrid] " if (kind == "georvq_hybrid" and tag == "+PCA res") else ""
                border_col = "#14b8a6" if (kind == "georvq_hybrid" and tag == "+PCA res") else (
                    "#f59e0b" if kind == "georvq_hybrid" else "#94a3b8"
                )
                title_col = ("#0f766e" if tag == "+PCA res" else "#b45309") if kind == "georvq_hybrid" else col_hex
                ax.set_title(
                    f"{hyb_prefix}{bpx_s} B/px ({bpe_s} b/el)\nRelL₂ {rl2_s} · R@10 {r10:.2f} · T {t_s}",
                    fontsize=6.7,
                    pad=3.2,
                    linespacing=1.18,
                    color=title_col,
                )
                for sp in ax.spines.values():
                    sp.set_edgecolor(border_col)
                    sp.set_linewidth(1.2 if kind == "georvq_hybrid" else 0.8)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_light_and_dark_png(fig, OUT_DIR / "tessera_v11_rgb_comparison_wi.png")
    plt.close(fig)
    print(f"Saved tessera_v11_rgb_comparison_wi (light & dark PNG+SVG) in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
