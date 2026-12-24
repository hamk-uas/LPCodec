#!/usr/bin/env python3
"""Render the 4-panel Development-Corpus Throughput vs. Compression Ratio Pareto figure:
  - `paper/fig_speed_pareto.pdf`
  - `docs/images/speed_pareto.{svg, -dark.svg, png}`

Panels:
  (a) Lossless Compression Throughput (`MB/s`, log) vs. Archive-Weighted Ratio (`×`) [73 scalar arrays]
  (b) Lossless Decompression Throughput (`MB/s`, log) vs. Archive-Weighted Ratio (`×`) [73 scalar arrays]
  (c) Error-Bounded (`±0.25σ`, `+1%` noise) Compression Throughput (`MB/s`, log) vs. Archive-Weighted Ratio (`×`)
  (d) Error-Bounded (`±0.25σ`, `+1%` noise) Decompression Throughput (`MB/s`, log) vs. Archive-Weighted Ratio (`×`)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from svg_theme import save_light_and_dark_png  # noqa: E402

PARETO_JSON = ROOT / "docs" / "experiments" / "dev_speed_pareto.json"
OUT_PDF = ROOT / "paper" / "fig_speed_pareto.pdf"
OUT_PNG = ROOT / "docs" / "images" / "speed_pareto.png"


def _compute_pareto_frontier(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return non-dominated upper-right Pareto frontier sorted by ascending x (speed)."""
    if not pts:
        return []
    # Sort by speed descending, keep strictly increasing ratio
    by_spd = sorted(pts, key=lambda p: (-p[0], -p[1]))
    front = []
    best_y = -1.0
    for x, y in by_spd:
        if y > best_y + 1e-6:
            front.append((x, y))
            best_y = y
    front.sort(key=lambda p: p[0])
    return front


def _style_log_speed_axis(
    ax: Any,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    xlabel: str,
    ylabel: str,
    title: str,
    *,
    standalone: bool = False,
) -> None:
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, which="major", ls="--", lw=0.55, alpha=0.38, color="#94a3b8")
    ax.grid(True, which="minor", axis="x", ls=":", lw=0.38, alpha=0.25, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    maj = [v for v in [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000] if xlim[0] * 0.95 <= v <= xlim[1] * 1.05]
    ax.xaxis.set_major_locator(FixedLocator(maj))
    ax.set_xticklabels([f"{v:g}" for v in maj], fontsize=8.6 if standalone else 7.6)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(xlabel, fontsize=9.2 if standalone else 8.3)
    ax.set_ylabel(ylabel, fontsize=9.2 if standalone else 8.3)
    ax.set_title(title, fontweight="bold", fontsize=10.4 if standalone else 9.1, pad=7.0 if standalone else 5.0)


def _draw_lossless_panel(
    ax: Any,
    spd_k: str,
    lp_ll_1t: list[dict],
    lp_ll_mt: list[dict],
    lp1_pts: dict,
    ext_ll: dict,
    ll_ext_specs: list[tuple],
    *,
    standalone: bool = False,
) -> None:
    fs_ann = 8.0 if standalone else 6.8
    fs_lbl = 7.7 if standalone else 6.5
    fs_sm = 7.5 if standalone else 6.3
    ax.plot(
        [p[spd_k] for p in lp_ll_1t],
        [p["gvol_cr"] for p in lp_ll_1t],
        color="#0b6e4f", ls="-", lw=1.6 if standalone else 1.4, zorder=6,
    )
    ax.plot(
        [p[spd_k] for p in lp_ll_mt],
        [p["gvol_cr"] for p in lp_ll_mt],
        color="#0b6e4f", ls="--", lw=1.6 if standalone else 1.4, zorder=6,
    )
    for eff_lbl, p1, pm in zip(["Fast", "Default", "Best"], lp_ll_1t, lp_ll_mt):
        sz = (82 if eff_lbl == "Default" else 56) if standalone else (72 if eff_lbl == "Default" else 48)
        ax.scatter([p1[spd_k]], [p1["gvol_cr"]], color="#0b6e4f", marker="o", s=sz, edgecolors="#ffffff", linewidths=0.7, zorder=8)
        ax.scatter([pm[spd_k]], [pm["gvol_cr"]], color="#10b981", marker="D", s=sz, edgecolors="#0b6e4f", linewidths=0.9, zorder=8)

    ax.scatter([lp1_pts["1t"][spd_k]], [2.33], color="#cbd5e1", marker="o", s=46 if standalone else 40, edgecolors="#94a3b8", linewidths=0.7, zorder=4)
    ax.scatter([lp1_pts["mt"][spd_k]], [2.33], color="#e2e8f0", marker="D", s=46 if standalone else 40, edgecolors="#94a3b8", linewidths=0.7, zorder=4)

    for _lbl, k, col, mk, th_kind, _all73 in ll_ext_specs:
        d = ext_ll[k]
        fc = col if th_kind == "1t" else "#ffffff"
        ax.scatter([d[spd_k]], [d["gvol_cr"]], color=fc, edgecolors=col, marker=mk, s=58 if standalone else 50, linewidths=1.1, zorder=6)

    if spd_k == "enc_mb_s":
        ax.annotate("LPCodec2 (1T)\nBest / Def / Fast", xy=(lp_ll_1t[1]["enc_mb_s"], lp_ll_1t[1]["gvol_cr"]), xytext=(10.5, 2.54), fontsize=fs_ann, fontweight="bold", color="#0b6e4f")
        ax.annotate("LPCodec2 (18T)\nBest / Def / Fast", xy=(lp_ll_mt[2]["enc_mb_s"], lp_ll_mt[2]["gvol_cr"]), xytext=(86.0, 2.55), fontsize=fs_ann, fontweight="bold", color="#0b6e4f")
        ax.text(lp1_pts["1t"]["enc_mb_s"] * 1.07, 2.31, "LPCodec1 (1T)", fontsize=fs_sm, color="#94a3b8")
        ax.text(lp1_pts["mt"]["enc_mb_s"] * 1.06, 2.31, "LPCodec1 (18T)", fontsize=fs_sm, color="#94a3b8")
        ax.text(ext_ll["openzl-generic-1t"]["enc_mb_s"] * 1.08, ext_ll["openzl-generic-1t"]["gvol_cr"] + 0.015, "OpenZL-Gen", fontsize=fs_lbl, color="#b45309")
        ax.text(ext_ll["geozl-med-entropy-1t"]["enc_mb_s"] * 1.06, ext_ll["geozl-med-entropy-1t"]["gvol_cr"] + 0.02, "GeoZL-MED* (60)", fontsize=fs_lbl, color="#1d4ed8")
        ax.text(ext_ll["geozl-planar-pivco-1t"]["enc_mb_s"] * 1.07, ext_ll["geozl-planar-pivco-1t"]["gvol_cr"] + 0.005, "GeoZL-Planar* (60)", fontsize=fs_sm, color="#2563eb")
        ax.text(ext_ll["pcodec-8-1t"]["enc_mb_s"] * 0.92, ext_ll["pcodec-8-1t"]["gvol_cr"] + 0.04, "Pcodec-8* (65)", fontsize=fs_lbl, ha="right", color="#6d28d9")
        ax.text(ext_ll["blosc-byteshf-1t"]["enc_mb_s"] * 0.92, ext_ll["blosc-byteshf-1t"]["gvol_cr"] - 0.005, "ByteShf+Zstd (1T, 18T)", fontsize=fs_sm, ha="right", color="#334155")
        ax.text(ext_ll["blosc-bitshf-mt"]["enc_mb_s"] * 1.05, ext_ll["blosc-bitshf-mt"]["gvol_cr"] - 0.02, "Blosc+BitShf (1T, 18T)", fontsize=fs_sm, color="#475569")
        ax.text(ext_ll["zstd-3-1t"]["enc_mb_s"] * 1.06, ext_ll["zstd-3-1t"]["gvol_cr"] - 0.045, "Zstd-3", fontsize=fs_sm, color="#64748b")
        ax.text(ext_ll["falcons-1t"]["enc_mb_s"] * 1.07, ext_ll["falcons-1t"]["gvol_cr"] - 0.06, "Falcons 1.1* (72)", fontsize=fs_sm, color="#047857")
        ax.text(ext_ll["lerc-1t"]["enc_mb_s"] * 0.92, ext_ll["lerc-1t"]["gvol_cr"] - 0.06, "LERC* (42)", fontsize=fs_sm, ha="right", color="#92400e")
        ax.text(ext_ll["zfp-rev-1t"]["enc_mb_s"] * 1.08, ext_ll["zfp-rev-1t"]["gvol_cr"] + 0.01, "ZFP-Rev* (37)", fontsize=fs_sm, color="#15803d")
        _style_log_speed_axis(
            ax, (8.0, 2600.0), (1.10, 2.74),
            "Compression Throughput (MB/s, log scale — right is faster)",
            "Archive-Weighted Lossless Ratio (× — up is better)",
            "Lossless Compression Speed vs. Ratio (73 Scalar Arrays)" if standalone else "(a) Lossless Compression Speed vs. Ratio (73 Scalar Arrays)",
            standalone=standalone,
        )
    else:
        ll_1t_lo = round(min(p["dec_mb_s"] for p in lp_ll_1t))
        ll_1t_hi = round(max(p["dec_mb_s"] for p in lp_ll_1t))
        ll_mt_lo = round(min(p["dec_mb_s"] for p in lp_ll_mt))
        ll_mt_hi = round(max(p["dec_mb_s"] for p in lp_ll_mt))
        ax.annotate(f"LPCodec2 (1T)\n~{ll_1t_lo}–{ll_1t_hi} MB/s", xy=(lp_ll_1t[1]["dec_mb_s"], lp_ll_1t[1]["gvol_cr"]), xytext=(86.0, 2.55), fontsize=fs_ann, fontweight="bold", color="#0b6e4f")
        ax.annotate(f"LPCodec2 (18T)\n~{ll_mt_lo}–{ll_mt_hi} MB/s", xy=(lp_ll_mt[1]["dec_mb_s"], lp_ll_mt[1]["gvol_cr"]), xytext=(430.0, 2.55), fontsize=fs_ann, fontweight="bold", color="#0b6e4f")
        ax.text(lp1_pts["1t"]["dec_mb_s"] * 1.06, 2.31, "LPCodec1 (1T)", fontsize=fs_sm, color="#94a3b8")
        ax.text(lp1_pts["mt"]["dec_mb_s"] * 1.05, 2.31, "LPCodec1 (18T)", fontsize=fs_sm, color="#94a3b8")
        ax.text(ext_ll["openzl-generic-1t"]["dec_mb_s"] * 0.93, ext_ll["openzl-generic-1t"]["gvol_cr"] + 0.025, "OpenZL-Gen", fontsize=fs_lbl, ha="right", color="#b45309")
        ax.text(ext_ll["geozl-med-entropy-1t"]["dec_mb_s"] * 0.92, ext_ll["geozl-med-entropy-1t"]["gvol_cr"] + 0.02, "GeoZL-MED* (60)", fontsize=fs_lbl, ha="right", color="#1d4ed8")
        ax.text(ext_ll["geozl-planar-pivco-1t"]["dec_mb_s"] * 1.05, ext_ll["geozl-planar-pivco-1t"]["gvol_cr"] + 0.015, "GeoZL-Planar* (60)", fontsize=fs_sm, color="#2563eb")
        ax.text(ext_ll["pcodec-8-1t"]["dec_mb_s"] * 1.05, ext_ll["pcodec-8-1t"]["gvol_cr"] + 0.03, "Pcodec-8* (65)", fontsize=fs_lbl, color="#6d28d9")
        ax.text(ext_ll["blosc-byteshf-mt"]["dec_mb_s"] * 0.96, ext_ll["blosc-byteshf-mt"]["gvol_cr"] + 0.03, "ByteShf+Zstd (18T)", fontsize=fs_sm, ha="right", color="#334155")
        ax.text(ext_ll["blosc-bitshf-mt"]["dec_mb_s"] * 0.96, ext_ll["blosc-bitshf-mt"]["gvol_cr"] - 0.055, "Blosc+BitShf (18T)", fontsize=fs_sm, ha="right", color="#475569")
        ax.text(ext_ll["zstd-3-1t"]["dec_mb_s"] * 1.05, ext_ll["zstd-3-1t"]["gvol_cr"] - 0.04, "Zstd-3", fontsize=fs_sm, color="#64748b")
        ax.text(ext_ll["falcons-mt"]["dec_mb_s"] * 1.06, ext_ll["falcons-mt"]["gvol_cr"] - 0.05, "Falcons 1.1* (72)", fontsize=fs_sm, color="#047857")
        ax.text(ext_ll["lerc-1t"]["dec_mb_s"] * 0.92, ext_ll["lerc-1t"]["gvol_cr"] - 0.04, "LERC* (42)", fontsize=fs_sm, ha="right", color="#92400e")
        ax.text(ext_ll["zfp-rev-1t"]["dec_mb_s"] * 1.08, ext_ll["zfp-rev-1t"]["gvol_cr"] + 0.01, "ZFP-Rev* (37)", fontsize=fs_sm, color="#15803d")
        _style_log_speed_axis(
            ax, (70.0, 7500.0), (1.10, 2.74),
            "Decompression Throughput (MB/s, log scale — right is faster)",
            "Archive-Weighted Lossless Ratio (× — up is better)",
            "Lossless Decompression Speed vs. Ratio (73 Scalar Arrays)" if standalone else "(b) Lossless Decompression Speed vs. Ratio (73 Scalar Arrays)",
            standalone=standalone,
        )
    ll_handles = [
        Line2D([0], [0], color="#0b6e4f", ls="-", lw=1.6 if standalone else 1.4, marker="o", ms=6.2 if standalone else 5.5, markerfacecolor="#0b6e4f", markeredgecolor="#ffffff", markeredgewidth=0.7, label="LPCodec2 (1T)"),
        Line2D([0], [0], color="#0b6e4f", ls="--", lw=1.6 if standalone else 1.4, marker="D", ms=5.8 if standalone else 5.2, markerfacecolor="#10b981", markeredgecolor="#0b6e4f", markeredgewidth=0.9, label="LPCodec2 (18T)"),
    ]
    ax.legend(handles=ll_handles, loc="upper right", fontsize=8.0 if standalone else 6.9, framealpha=0.92)


def _draw_lossy_panel(
    ax: Any,
    spd_k: str,
    dith_1t: list[dict],
    dith_mt: list[dict],
    und_1t: list[dict],
    und_mt: list[dict],
    ext_025: dict,
    b025_specs: list[tuple],
    *,
    standalone: bool = False,
) -> None:
    fs_ann = 8.0 if standalone else 6.8
    fs_lbl = 7.7 if standalone else 6.5
    fs_sm = 7.5 if standalone else 6.3
    ax.plot([p[spd_k] for p in dith_1t], [p["gvol_cr"] for p in dith_1t], color="#0b6e4f", ls="-", lw=1.7 if standalone else 1.5, zorder=7)
    ax.plot([p[spd_k] for p in dith_mt], [p["gvol_cr"] for p in dith_mt], color="#0b6e4f", ls="--", lw=1.7 if standalone else 1.5, zorder=7)
    ax.plot([p[spd_k] for p in und_1t], [p["gvol_cr"] for p in und_1t], color="#0284c7", ls=":", lw=1.5 if standalone else 1.3, zorder=6)
    ax.plot([p[spd_k] for p in und_mt], [p["gvol_cr"] for p in und_mt], color="#0284c7", ls="-.", lw=1.5 if standalone else 1.3, zorder=6)

    for eff_lbl, pd1, pdm, pu1, pum in zip(["Fast", "Default", "Best"], dith_1t, dith_mt, und_1t, und_mt):
        sz = (82 if eff_lbl == "Default" else 56) if standalone else (72 if eff_lbl == "Default" else 48)
        ax.scatter([pd1[spd_k]], [pd1["gvol_cr"]], color="#0b6e4f", marker="o", s=sz, edgecolors="#ffffff", linewidths=0.7, zorder=9)
        ax.scatter([pdm[spd_k]], [pdm["gvol_cr"]], color="#10b981", marker="D", s=sz, edgecolors="#0b6e4f", linewidths=0.9, zorder=9)
        ax.scatter([pu1[spd_k]], [pu1["gvol_cr"]], color="#ffffff", marker="o", s=sz * 0.85, edgecolors="#0284c7", linewidths=1.1, zorder=8)
        ax.scatter([pum[spd_k]], [pum["gvol_cr"]], color="#e0f2fe", marker="D", s=sz * 0.85, edgecolors="#0284c7", linewidths=1.1, zorder=8)

    for _lbl, k, col, mk in b025_specs:
        d = ext_025[k]
        ax.scatter([d[spd_k]], [d["gvol_cr"]], color=col, edgecolors="#ffffff", marker=mk, s=66 if standalone else 58, linewidths=0.6, zorder=6)

    if spd_k == "enc_mb_s":
        ax.annotate("LPCodec2 (1T)\nBest / Def / Fast", xy=(dith_1t[1]["enc_mb_s"], dith_1t[1]["gvol_cr"]), xytext=(4.3, 7.62), fontsize=fs_ann, fontweight="bold", color="#0b6e4f")
        ax.annotate("LPCodec2 (18T)\nBest / Def / Fast", xy=(dith_mt[1]["enc_mb_s"], dith_mt[1]["gvol_cr"]), xytext=(26.0, 7.62), fontsize=fs_ann, fontweight="bold", color="#0b6e4f")
        ax.text(ext_025["geozl-med-linear-1t"]["enc_mb_s"] * 1.07, ext_025["geozl-med-linear-1t"]["gvol_cr"] + 0.12, "GeoZL-MED-Lin* (56)", fontsize=fs_lbl, color="#1d4ed8")
        ax.text(ext_025["geozl-planar-linear-1t"]["enc_mb_s"] * 1.07, ext_025["geozl-planar-linear-1t"]["gvol_cr"] - 0.15, "GeoZL-Planar-Lin* (56)", fontsize=fs_sm, color="#2563eb")
        ax.text(ext_025["lerc-1t"]["enc_mb_s"] * 0.90, ext_025["lerc-1t"]["gvol_cr"] + 0.12, "LERC* (35)", fontsize=fs_sm, ha="right", color="#92400e")
        ax.text(ext_025["sg-sz3-1t"]["enc_mb_s"] * 1.12, ext_025["sg-sz3-1t"]["gvol_cr"] + 0.08, "Safeguard SZ3* (26)", fontsize=fs_sm, color="#c2410c")
        ax.text(ext_025["quant-pco-1t"]["enc_mb_s"] * 0.90, ext_025["quant-pco-1t"]["gvol_cr"] + 0.10, "Quant+Pcodec* (61)", fontsize=fs_sm, ha="right", color="#6d28d9")
        ax.text(ext_025["falcons-abs-1t"]["enc_mb_s"] * 1.08, ext_025["falcons-abs-1t"]["gvol_cr"] - 0.14, "Falcons 1.1* (35)", fontsize=fs_sm, color="#047857")
        ax.text(ext_025["sg-zfp-1t"]["enc_mb_s"] * 1.12, ext_025["sg-zfp-1t"]["gvol_cr"] - 0.12, "Safeguard ZFP* (26)", fontsize=fs_sm, color="#15803d")
        ax.text(ext_025["sg-falcons-1t"]["enc_mb_s"] * 1.07, ext_025["sg-falcons-1t"]["gvol_cr"] - 0.08, "Safeguard Falcons* (16)", fontsize=fs_sm, color="#0f766e")
        ax.text(ext_025["sg-sperr-1t"]["enc_mb_s"] * 1.12, ext_025["sg-sperr-1t"]["gvol_cr"] - 0.10, "Safeguard SPERR* (17)", fontsize=fs_sm, color="#7e22ce")
        _style_log_speed_axis(
            ax, (3.2, 1100.0), (2.4, 8.35),
            "Compression Throughput (MB/s, log scale — right is faster)",
            "Archive-Weighted ±0.25σ Ratio (× — up is better)",
            "Calibrated ±0.25σ (+1% Noise) Compression Speed vs. Ratio" if standalone else "(c) Calibrated ±0.25σ (+1% Noise) Compression Speed vs. Ratio",
            standalone=standalone,
        )
    else:
        bd_mt_lo = round(min(p["dec_mb_s"] for p in dith_mt + und_mt))
        bd_mt_hi = round(max(p["dec_mb_s"] for p in dith_mt + und_mt))
        ax.annotate("LPCodec2 (1T)", xy=(dith_1t[1]["dec_mb_s"], dith_1t[1]["gvol_cr"]), xytext=(32.0, 7.60), fontsize=fs_ann, fontweight="bold", color="#0b6e4f")
        ax.annotate(f"LPCodec2 (18T)\n{bd_mt_lo}–{bd_mt_hi} MB/s", xy=(dith_mt[1]["dec_mb_s"], dith_mt[1]["gvol_cr"]), xytext=(190.0, 7.58), fontsize=fs_ann, fontweight="bold", color="#0b6e4f")
        ax.text(ext_025["geozl-med-linear-1t"]["dec_mb_s"] * 1.06, ext_025["geozl-med-linear-1t"]["gvol_cr"] + 0.12, "GeoZL-MED-Lin* (56)", fontsize=fs_lbl, color="#1d4ed8")
        ax.text(ext_025["geozl-planar-linear-1t"]["dec_mb_s"] * 0.95, ext_025["geozl-planar-linear-1t"]["gvol_cr"] + 0.20, "GeoZL-Planar-Lin* (56)", fontsize=fs_sm, ha="center", color="#2563eb")
        ax.text(ext_025["lerc-1t"]["dec_mb_s"] * 0.93, ext_025["lerc-1t"]["gvol_cr"] - 0.08, "LERC* (35)", fontsize=fs_sm, ha="right", color="#92400e")
        ax.text(ext_025["sg-sz3-1t"]["dec_mb_s"] * 0.92, ext_025["sg-sz3-1t"]["gvol_cr"] + 0.10, "Safeguard SZ3* (26)", fontsize=fs_sm, ha="right", color="#c2410c")
        ax.text(ext_025["quant-pco-1t"]["dec_mb_s"] * 0.92, ext_025["quant-pco-1t"]["gvol_cr"] - 0.22, "Quant+Pcodec* (61)", fontsize=fs_sm, ha="right", color="#6d28d9")
        ax.text(ext_025["falcons-abs-1t"]["dec_mb_s"] * 1.06, ext_025["falcons-abs-1t"]["gvol_cr"] - 0.14, "Falcons 1.1* (35)", fontsize=fs_sm, color="#047857")
        ax.text(ext_025["sg-zfp-1t"]["dec_mb_s"] * 1.06, ext_025["sg-zfp-1t"]["gvol_cr"] - 0.08, "Safeguard ZFP* (26)", fontsize=fs_sm, color="#15803d")
        ax.text(ext_025["sg-falcons-1t"]["dec_mb_s"] * 1.06, ext_025["sg-falcons-1t"]["gvol_cr"] - 0.08, "Safeguard Falcons* (16)", fontsize=fs_sm, color="#0f766e")
        ax.text(ext_025["sg-sperr-1t"]["dec_mb_s"] * 1.08, ext_025["sg-sperr-1t"]["gvol_cr"] - 0.10, "Safeguard SPERR* (17)", fontsize=fs_sm, color="#7e22ce")
        _style_log_speed_axis(
            ax, (25.0, 2600.0), (2.4, 8.35),
            "Decompression Throughput (MB/s, log scale — right is faster)",
            "Archive-Weighted ±0.25σ Ratio (× — up is better)",
            "Calibrated ±0.25σ (+1% Noise) Decompression Speed vs. Ratio" if standalone else "(d) Calibrated ±0.25σ (+1% Noise) Decompression Speed vs. Ratio",
            standalone=standalone,
        )
    lossy_handles = [
        Line2D([0], [0], color="#0b6e4f", ls="-", lw=1.7 if standalone else 1.5, marker="o", ms=6.2 if standalone else 5.5, markerfacecolor="#0b6e4f", markeredgecolor="#ffffff", markeredgewidth=0.7, label="LPCodec2 dithered (1T)"),
        Line2D([0], [0], color="#0b6e4f", ls="--", lw=1.7 if standalone else 1.5, marker="D", ms=5.8 if standalone else 5.2, markerfacecolor="#10b981", markeredgecolor="#0b6e4f", markeredgewidth=0.9, label="LPCodec2 dithered (18T)"),
        Line2D([0], [0], color="#0284c7", ls=":", lw=1.5 if standalone else 1.3, marker="o", ms=5.8 if standalone else 5.2, markerfacecolor="#ffffff", markeredgecolor="#0284c7", markeredgewidth=1.1, label="LPCodec2 undithered (1T)"),
        Line2D([0], [0], color="#0284c7", ls="-.", lw=1.5 if standalone else 1.3, marker="D", ms=5.5 if standalone else 4.9, markerfacecolor="#e0f2fe", markeredgecolor="#0284c7", markeredgewidth=1.1, label="LPCodec2 undithered (18T)"),
    ]
    ax.legend(handles=lossy_handles, loc="upper right", fontsize=8.0 if standalone else 6.9, framealpha=0.92)


def main() -> None:
    doc = json.loads(PARETO_JSON.read_text(encoding="utf-8"))
    lp73 = doc["lpcodec2_73_scalar"]
    ext_ll = doc["lossless_73_external"]
    lp69 = doc["lpcodec2_69_additive_025"]
    ext_025 = doc["lossy_025_sigma_external"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.0,
    })

    lp_ll_1t = [lp73["lossless"][f"{e}-1t"] for e in ("fast", "default", "best")]
    lp_ll_mt = [lp73["lossless"][f"{e}-mt"] for e in ("fast", "default", "best")]
    lp1_pts = {"1t": {"enc_mb_s": 42.2, "dec_mb_s": 181.7, "gvol_cr": 2.33}, "mt": {"enc_mb_s": 271.1, "dec_mb_s": 1050.7, "gvol_cr": 2.33}}
    ll_ext_specs = [
        ("OpenZL-Gen", "openzl-generic-1t", "#d97706", "s", "1t", True),
        ("GeoZL-MED* (60)", "geozl-med-entropy-1t", "#2563eb", "^", "1t", False),
        ("GeoZL-Planar* (60)", "geozl-planar-pivco-1t", "#3b82f6", "v", "1t", False),
        ("Pcodec-8* (65)", "pcodec-8-1t", "#7c3aed", "P", "1t", False),
        ("ByteShf+Zstd (1T)", "blosc-byteshf-1t", "#475569", "s", "1t", True),
        ("ByteShf+Zstd (18T)", "blosc-byteshf-mt", "#475569", "D", "mt", True),
        ("Blosc+BitShf (1T)", "blosc-bitshf-1t", "#64748b", "o", "1t", True),
        ("Blosc+BitShf (18T)", "blosc-bitshf-mt", "#64748b", "D", "mt", True),
        ("Zstd-3", "zstd-3-1t", "#94a3b8", "h", "1t", True),
        ("Falcons 1.1* (72, 1T)", "falcons-1t", "#059669", "<", "1t", False),
        ("Falcons 1.1* (72, 18T)", "falcons-mt", "#059669", ">", "mt", False),
        ("LERC* (42)", "lerc-1t", "#b45309", "d", "1t", False),
        ("ZFP-Rev* (37)", "zfp-rev-1t", "#16a34a", "X", "1t", False),
    ]
    dith_1t = [lp69["dithered"][f"{e}-1t"] for e in ("fast", "default", "best")]
    dith_mt = [lp69["dithered"][f"{e}-mt"] for e in ("fast", "default", "best")]
    und_1t = [lp69["undithered"][f"{e}-1t"] for e in ("fast", "default", "best")]
    und_mt = [lp69["undithered"][f"{e}-mt"] for e in ("fast", "default", "best")]
    b025_specs = [
        ("GeoZL-MED-Lin* (56)", "geozl-med-linear-1t", "#2563eb", "^"),
        ("GeoZL-Planar-Lin* (56)", "geozl-planar-linear-1t", "#3b82f6", "v"),
        ("LERC 4.0* (35)", "lerc-1t", "#b45309", "d"),
        ("Safeguard SZ3* (26)", "sg-sz3-1t", "#ea580c", "s"),
        ("Quant+Pcodec* (61)", "quant-pco-1t", "#7c3aed", "P"),
        ("Falcons 1.1* (35, raw)", "falcons-abs-1t", "#059669", "<"),
        ("Safeguard ZFP* (26)", "sg-zfp-1t", "#16a34a", "X"),
        ("Safeguard Falcons* (16)", "sg-falcons-1t", "#0d9488", ">"),
        ("Safeguard SPERR* (17)", "sg-sperr-1t", "#9333ea", "*"),
    ]

    # Combined 2x2 figure for paper PDF & full PNG/SVGs
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.4), dpi=180)
    fig.subplots_adjust(left=0.058, right=0.986, top=0.905, bottom=0.075, wspace=0.19, hspace=0.30)
    fig.suptitle(
        "Development-Corpus Compression & Decompression Throughput vs. Archive-Weighted Ratio (Intel Core Ultra 5 125H, 1T & 18T)",
        fontsize=11.3,
        fontweight="bold",
        y=0.968,
    )
    _draw_lossless_panel(axes[0, 0], "enc_mb_s", lp_ll_1t, lp_ll_mt, lp1_pts, ext_ll, ll_ext_specs)
    _draw_lossless_panel(axes[0, 1], "dec_mb_s", lp_ll_1t, lp_ll_mt, lp1_pts, ext_ll, ll_ext_specs)
    _draw_lossy_panel(axes[1, 0], "enc_mb_s", dith_1t, dith_mt, und_1t, und_mt, ext_025, b025_specs)
    _draw_lossy_panel(axes[1, 1], "dec_mb_s", dith_1t, dith_mt, und_1t, und_mt, ext_025, b025_specs)

    fig.text(
        0.5, 0.012,
        "*Numbers in parentheses denote supported subset size out of 73 scalar (top) or 69 additive/exact scalar (bottom) arrays; LPCodec2 covers 100% of arrays and leads on every matched subset.",
        ha="center", fontsize=7.0, color="#475569",
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)

    # Standalone split panels for zoom-free Markdown reading (light + dark PNGs & SVGs)
    ll_note = (
        "*Numbers in parentheses denote supported subset size out of 73 scalar arrays;\n"
        "LPCodec2 covers 100% of arrays and leads on every matched subset."
    )
    lossy_note = (
        "*Numbers in parentheses denote supported subset size out of 69 additive/exact scalar arrays;\n"
        "LPCodec2 covers 100% of arrays and leads on every matched subset."
    )
    for stem, fn, spd_k, note in [
        ("speed_pareto_a_lossless_encode.png", _draw_lossless_panel, "enc_mb_s", ll_note),
        ("speed_pareto_b_lossless_decode.png", _draw_lossless_panel, "dec_mb_s", ll_note),
        ("speed_pareto_c_lossy_encode.png", _draw_lossy_panel, "enc_mb_s", lossy_note),
        ("speed_pareto_d_lossy_decode.png", _draw_lossy_panel, "dec_mb_s", lossy_note),
    ]:
        f_part, ax_part = plt.subplots(figsize=(8.8, 5.4), dpi=180)
        if fn is _draw_lossless_panel:
            _draw_lossless_panel(ax_part, spd_k, lp_ll_1t, lp_ll_mt, lp1_pts, ext_ll, ll_ext_specs, standalone=True)
        else:
            _draw_lossy_panel(ax_part, spd_k, dith_1t, dith_mt, und_1t, und_mt, ext_025, b025_specs, standalone=True)
        ax_part.text(0.0, -0.16, note, transform=ax_part.transAxes, va="top", fontsize=7.6, color="#475569")
        save_light_and_dark_png(f_part, OUT_PNG.with_name(stem))
        plt.close(f_part)

    print(f"Wrote {OUT_PDF} and 4 split light/dark PNG+SVG assets")


if __name__ == "__main__":
    main()
