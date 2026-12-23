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
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from svg_theme import save_light_and_dark_svg  # noqa: E402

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


def _style_log_speed_axis(ax: Any, xlim: tuple[float, float], ylim: tuple[float, float], xlabel: str, ylabel: str, title: str) -> None:
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, which="major", ls="--", lw=0.55, alpha=0.38, color="#94a3b8")
    ax.grid(True, which="minor", axis="x", ls=":", lw=0.38, alpha=0.25, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    maj = [v for v in [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000] if xlim[0] * 0.95 <= v <= xlim[1] * 1.05]
    ax.xaxis.set_major_locator(FixedLocator(maj))
    ax.set_xticklabels([f"{v:g}" for v in maj], fontsize=7.6)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(xlabel, fontsize=8.3)
    ax.set_ylabel(ylabel, fontsize=8.3)
    ax.set_title(title, fontweight="bold", fontsize=9.1, pad=5.0)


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

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.4), dpi=180)
    fig.subplots_adjust(left=0.058, right=0.986, top=0.905, bottom=0.075, wspace=0.19, hspace=0.30)
    fig.suptitle(
        "Development-Corpus Compression & Decompression Throughput vs. Archive-Weighted Ratio (Intel Core Ultra 5 125H, 1T & 18T)",
        fontsize=11.3,
        fontweight="bold",
        y=0.968,
    )

    ax_le, ax_ld = axes[0, 0], axes[0, 1]
    ax_be, ax_bd = axes[1, 0], axes[1, 1]

    # =========================================================================
    # TOP ROW: LOSSLESS (73 Scalar Arrays, 598.0 MB, 13-Stratum GLOBAL-VOL)
    # =========================================================================
    # Connect LPCodec2 Fast -> Default -> Best trajectories for 1T and 18T
    lp_ll_1t = [lp73["lossless"][f"{e}-1t"] for e in ("fast", "default", "best")]
    lp_ll_mt = [lp73["lossless"][f"{e}-mt"] for e in ("fast", "default", "best")]

    for ax, spd_k in [(ax_le, "enc_mb_s"), (ax_ld, "dec_mb_s")]:
        ax.plot(
            [p[spd_k] for p in lp_ll_1t],
            [p["gvol_cr"] for p in lp_ll_1t],
            color="#0b6e4f", ls="-", lw=1.4, zorder=6,
        )
        ax.plot(
            [p[spd_k] for p in lp_ll_mt],
            [p["gvol_cr"] for p in lp_ll_mt],
            color="#0b6e4f", ls="--", lw=1.4, zorder=6,
        )
        for eff_lbl, p1, pm in zip(["Fast", "Default", "Best"], lp_ll_1t, lp_ll_mt):
            sz = 72 if eff_lbl == "Default" else 48
            ax.scatter([p1[spd_k]], [p1["gvol_cr"]], color="#0b6e4f", marker="o", s=sz, edgecolors="#ffffff", linewidths=0.7, zorder=8)
            ax.scatter([pm[spd_k]], [pm["gvol_cr"]], color="#10b981", marker="D", s=sz, edgecolors="#0b6e4f", linewidths=0.9, zorder=8)

    # Retired LPCodec1 v0.5.0 reference (grayed out, from lpcodec-bench --mode prod 73 scalar arrays: 2.33x, 1T 42.2/181.7, 18T 271.1/1050.7)
    lp1_pts = {"1t": {"enc_mb_s": 42.2, "dec_mb_s": 181.7, "gvol_cr": 2.33}, "mt": {"enc_mb_s": 271.1, "dec_mb_s": 1050.7, "gvol_cr": 2.33}}
    for ax, spd_k in [(ax_le, "enc_mb_s"), (ax_ld, "dec_mb_s")]:
        ax.scatter([lp1_pts["1t"][spd_k]], [2.33], color="#cbd5e1", marker="o", s=40, edgecolors="#94a3b8", linewidths=0.7, zorder=4)
        ax.scatter([lp1_pts["mt"][spd_k]], [2.33], color="#e2e8f0", marker="D", s=40, edgecolors="#94a3b8", linewidths=0.7, zorder=4)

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

    # Connect 1T -> 18T lines for Blosc & Falcons
    for k1, km, col in [
        ("blosc-byteshf-1t", "blosc-byteshf-mt", "#475569"),
        ("blosc-bitshf-1t", "blosc-bitshf-mt", "#64748b"),
        ("falcons-1t", "falcons-mt", "#059669"),
    ]:
        for ax, spd_k in [(ax_le, "enc_mb_s"), (ax_ld, "dec_mb_s")]:
            ax.plot(
                [ext_ll[k1][spd_k], ext_ll[km][spd_k]],
                [ext_ll[k1]["gvol_cr"], ext_ll[km]["gvol_cr"]],
                color=col, ls=":", lw=0.95, alpha=0.65, zorder=3,
            )

    for lbl, k, col, mk, th_kind, _all73 in ll_ext_specs:
        d = ext_ll[k]
        fc = col if th_kind == "1t" else "#ffffff"
        for ax, spd_k in [(ax_le, "enc_mb_s"), (ax_ld, "dec_mb_s")]:
            ax.scatter([d[spd_k]], [d["gvol_cr"]], color=fc, edgecolors=col, marker=mk, s=50, linewidths=1.1, zorder=6)

    # All-73/73 Pareto frontier (1T + 18T)
    for ax, spd_k in [(ax_le, "enc_mb_s"), (ax_ld, "dec_mb_s")]:
        univ_pts = (
            [(p[spd_k], p["gvol_cr"]) for p in lp_ll_1t + lp_ll_mt]
            + [(ext_ll[k][spd_k], ext_ll[k]["gvol_cr"]) for _, k, _, _, _, all73 in ll_ext_specs if all73]
        )
        front = _compute_pareto_frontier(univ_pts)
        ax.plot([x for x, _ in front], [y for _, y in front], color="#0b6e4f", ls=":", lw=1.1, alpha=0.55, zorder=2)

    # Crisp non-overlapping annotations for Panel (a) Lossless Encode
    ax_le.annotate("LPCodec2 (1T)\nBest / Def / Fast", xy=(lp_ll_1t[1]["enc_mb_s"], lp_ll_1t[1]["gvol_cr"]), xytext=(10.5, 2.54), fontsize=6.8, fontweight="bold", color="#0b6e4f", arrowprops=dict(arrowstyle="-", lw=0.6, color="#0b6e4f"))
    ax_le.annotate("LPCodec2 (18T)\nBest / Def / Fast", xy=(lp_ll_mt[2]["enc_mb_s"], lp_ll_mt[2]["gvol_cr"]), xytext=(86.0, 2.55), fontsize=6.8, fontweight="bold", color="#0b6e4f", arrowprops=dict(arrowstyle="-", lw=0.6, color="#0b6e4f"))
    ax_le.text(lp1_pts["1t"]["enc_mb_s"] * 1.07, 2.31, "LPCodec1 (1T)", fontsize=6.3, color="#94a3b8")
    ax_le.text(lp1_pts["mt"]["enc_mb_s"] * 1.06, 2.31, "LPCodec1 (18T)", fontsize=6.3, color="#94a3b8")
    ax_le.text(ext_ll["openzl-generic-1t"]["enc_mb_s"] * 1.08, ext_ll["openzl-generic-1t"]["gvol_cr"] + 0.015, "OpenZL-Gen", fontsize=6.6, color="#b45309")
    ax_le.text(ext_ll["geozl-med-entropy-1t"]["enc_mb_s"] * 1.06, ext_ll["geozl-med-entropy-1t"]["gvol_cr"] + 0.02, "GeoZL-MED* (60)", fontsize=6.5, color="#1d4ed8")
    ax_le.text(ext_ll["geozl-planar-pivco-1t"]["enc_mb_s"] * 1.07, ext_ll["geozl-planar-pivco-1t"]["gvol_cr"] - 0.045, "GeoZL-Planar* (60)", fontsize=6.4, color="#2563eb")
    ax_le.text(ext_ll["pcodec-8-1t"]["enc_mb_s"] * 0.92, ext_ll["pcodec-8-1t"]["gvol_cr"] + 0.04, "Pcodec-8* (65)", fontsize=6.5, ha="right", color="#6d28d9")
    ax_le.text(ext_ll["blosc-byteshf-1t"]["enc_mb_s"] * 0.92, ext_ll["blosc-byteshf-1t"]["gvol_cr"] + 0.025, "ByteShf+Zstd (1T→18T)", fontsize=6.4, ha="right", color="#334155")
    ax_le.text(ext_ll["blosc-bitshf-mt"]["enc_mb_s"] * 1.05, ext_ll["blosc-bitshf-mt"]["gvol_cr"] - 0.02, "Blosc+BitShf (18T)", fontsize=6.3, color="#475569")
    ax_le.text(ext_ll["zstd-3-1t"]["enc_mb_s"] * 1.06, ext_ll["zstd-3-1t"]["gvol_cr"] - 0.035, "Zstd-3", fontsize=6.4, color="#64748b")
    ax_le.text(ext_ll["falcons-1t"]["enc_mb_s"] * 1.07, ext_ll["falcons-1t"]["gvol_cr"] - 0.06, "Falcons 1.1* (72)", fontsize=6.4, color="#047857")
    ax_le.text(ext_ll["lerc-1t"]["enc_mb_s"] * 0.92, ext_ll["lerc-1t"]["gvol_cr"] - 0.06, "LERC* (42)", fontsize=6.3, ha="right", color="#92400e")
    ax_le.text(ext_ll["zfp-rev-1t"]["enc_mb_s"] * 1.08, ext_ll["zfp-rev-1t"]["gvol_cr"] + 0.01, "ZFP-Rev* (37)", fontsize=6.3, color="#15803d")

    # Crisp annotations for Panel (b) Lossless Decode
    ax_ld.annotate("LPCodec2 (1T)\n~145–148 MB/s", xy=(lp_ll_1t[1]["dec_mb_s"], lp_ll_1t[1]["gvol_cr"]), xytext=(86.0, 2.55), fontsize=6.8, fontweight="bold", color="#0b6e4f", arrowprops=dict(arrowstyle="-", lw=0.6, color="#0b6e4f"))
    ax_ld.annotate("LPCodec2 (18T)\n~822–834 MB/s", xy=(lp_ll_mt[1]["dec_mb_s"], lp_ll_mt[1]["gvol_cr"]), xytext=(430.0, 2.55), fontsize=6.8, fontweight="bold", color="#0b6e4f", arrowprops=dict(arrowstyle="-", lw=0.6, color="#0b6e4f"))
    ax_ld.text(lp1_pts["1t"]["dec_mb_s"] * 1.06, 2.31, "LPCodec1 (1T)", fontsize=6.3, color="#94a3b8")
    ax_ld.text(lp1_pts["mt"]["dec_mb_s"] * 1.05, 2.31, "LPCodec1 (18T)", fontsize=6.3, color="#94a3b8")
    ax_ld.text(ext_ll["openzl-generic-1t"]["dec_mb_s"] * 0.93, ext_ll["openzl-generic-1t"]["gvol_cr"] + 0.025, "OpenZL-Gen", fontsize=6.6, ha="right", color="#b45309")
    ax_ld.text(ext_ll["geozl-med-entropy-1t"]["dec_mb_s"] * 0.92, ext_ll["geozl-med-entropy-1t"]["gvol_cr"] + 0.02, "GeoZL-MED* (60)", fontsize=6.5, ha="right", color="#1d4ed8")
    ax_ld.text(ext_ll["geozl-planar-pivco-1t"]["dec_mb_s"] * 1.05, ext_ll["geozl-planar-pivco-1t"]["gvol_cr"] + 0.015, "GeoZL-Planar* (60)", fontsize=6.4, color="#2563eb")
    ax_ld.text(ext_ll["pcodec-8-1t"]["dec_mb_s"] * 1.05, ext_ll["pcodec-8-1t"]["gvol_cr"] + 0.03, "Pcodec-8* (65)", fontsize=6.5, color="#6d28d9")
    ax_ld.text(ext_ll["blosc-byteshf-mt"]["dec_mb_s"] * 0.96, ext_ll["blosc-byteshf-mt"]["gvol_cr"] + 0.03, "ByteShf+Zstd (18T)", fontsize=6.4, ha="right", color="#334155")
    ax_ld.text(ext_ll["blosc-bitshf-mt"]["dec_mb_s"] * 0.96, ext_ll["blosc-bitshf-mt"]["gvol_cr"] - 0.055, "Blosc+BitShf (18T)", fontsize=6.3, ha="right", color="#475569")
    ax_ld.text(ext_ll["zstd-3-1t"]["dec_mb_s"] * 1.05, ext_ll["zstd-3-1t"]["gvol_cr"] - 0.04, "Zstd-3", fontsize=6.4, color="#64748b")
    ax_ld.text(ext_ll["falcons-mt"]["dec_mb_s"] * 1.06, ext_ll["falcons-mt"]["gvol_cr"] - 0.05, "Falcons 1.1* (72)", fontsize=6.4, color="#047857")
    ax_ld.text(ext_ll["lerc-1t"]["dec_mb_s"] * 0.92, ext_ll["lerc-1t"]["gvol_cr"] - 0.04, "LERC* (42)", fontsize=6.3, ha="right", color="#92400e")
    ax_ld.text(ext_ll["zfp-rev-1t"]["dec_mb_s"] * 1.08, ext_ll["zfp-rev-1t"]["gvol_cr"] + 0.01, "ZFP-Rev* (37)", fontsize=6.3, color="#15803d")

    _style_log_speed_axis(
        ax_le, (8.0, 2600.0), (1.10, 2.74),
        "Compression Throughput (MB/s, log scale — right is faster)",
        "Archive-Weighted Lossless Ratio (×)",
        "(a) Lossless Compression Speed vs. Ratio (73 Scalar Arrays)",
    )
    _style_log_speed_axis(
        ax_ld, (70.0, 7500.0), (1.10, 2.74),
        "Decompression Throughput (MB/s, log scale — right is faster)",
        "Archive-Weighted Lossless Ratio (×)",
        "(b) Lossless Decompression Speed vs. Ratio (73 Scalar Arrays)",
    )

    # =========================================================================
    # BOTTOM ROW: ERROR-BOUNDED ±0.25σ (+1% RMS noise, 69 Additive/Exact Arrays)
    # =========================================================================
    dith_1t = [lp69["dithered"][f"{e}-1t"] for e in ("fast", "default", "best")]
    dith_mt = [lp69["dithered"][f"{e}-mt"] for e in ("fast", "default", "best")]
    und_1t = [lp69["undithered"][f"{e}-1t"] for e in ("fast", "default", "best")]
    und_mt = [lp69["undithered"][f"{e}-mt"] for e in ("fast", "default", "best")]

    for ax, spd_k in [(ax_be, "enc_mb_s"), (ax_bd, "dec_mb_s")]:
        ax.plot([p[spd_k] for p in dith_1t], [p["gvol_cr"] for p in dith_1t], color="#0b6e4f", ls="-", lw=1.5, zorder=7, label="LPCodec2 dithered (1T: ●, 18T: ◆)")
        ax.plot([p[spd_k] for p in dith_mt], [p["gvol_cr"] for p in dith_mt], color="#0b6e4f", ls="--", lw=1.5, zorder=7)
        ax.plot([p[spd_k] for p in und_1t], [p["gvol_cr"] for p in und_1t], color="#0284c7", ls=":", lw=1.3, zorder=6, label="LPCodec2 undithered (1T: ○, 18T: ◇)")
        ax.plot([p[spd_k] for p in und_mt], [p["gvol_cr"] for p in und_mt], color="#0284c7", ls="-.", lw=1.3, zorder=6)

        for eff_lbl, pd1, pdm, pu1, pum in zip(["Fast", "Default", "Best"], dith_1t, dith_mt, und_1t, und_mt):
            sz = 72 if eff_lbl == "Default" else 48
            ax.scatter([pd1[spd_k]], [pd1["gvol_cr"]], color="#0b6e4f", marker="o", s=sz, edgecolors="#ffffff", linewidths=0.7, zorder=9)
            ax.scatter([pdm[spd_k]], [pdm["gvol_cr"]], color="#10b981", marker="D", s=sz, edgecolors="#0b6e4f", linewidths=0.9, zorder=9)
            ax.scatter([pu1[spd_k]], [pu1["gvol_cr"]], color="#ffffff", marker="o", s=sz * 0.85, edgecolors="#0284c7", linewidths=1.1, zorder=8)
            ax.scatter([pum[spd_k]], [pum["gvol_cr"]], color="#e0f2fe", marker="D", s=sz * 0.85, edgecolors="#0284c7", linewidths=1.1, zorder=8)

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
    for _lbl, k, col, mk in b025_specs:
        d = ext_025[k]
        for ax, spd_k in [(ax_be, "enc_mb_s"), (ax_bd, "dec_mb_s")]:
            ax.scatter([d[spd_k]], [d["gvol_cr"]], color=col, edgecolors="#ffffff", marker=mk, s=58, linewidths=0.6, zorder=6)

    # Annotations for Panel (c) ±0.25σ Encode
    ax_be.annotate("LPCodec2 (1T)\nBest / Def / Fast", xy=(dith_1t[1]["enc_mb_s"], dith_1t[1]["gvol_cr"]), xytext=(4.3, 7.62), fontsize=6.8, fontweight="bold", color="#0b6e4f", arrowprops=dict(arrowstyle="-", lw=0.6, color="#0b6e4f"))
    ax_be.annotate("LPCodec2 (18T)\nBest / Def / Fast", xy=(dith_mt[1]["enc_mb_s"], dith_mt[1]["gvol_cr"]), xytext=(26.0, 7.62), fontsize=6.8, fontweight="bold", color="#0b6e4f", arrowprops=dict(arrowstyle="-", lw=0.6, color="#0b6e4f"))
    ax_be.text(ext_025["geozl-med-linear-1t"]["enc_mb_s"] * 1.07, ext_025["geozl-med-linear-1t"]["gvol_cr"] + 0.12, "GeoZL-MED-Lin* (56)", fontsize=6.5, color="#1d4ed8")
    ax_be.text(ext_025["geozl-planar-linear-1t"]["enc_mb_s"] * 1.07, ext_025["geozl-planar-linear-1t"]["gvol_cr"] - 0.15, "GeoZL-Planar-Lin* (56)", fontsize=6.4, color="#2563eb")
    ax_be.text(ext_025["lerc-1t"]["enc_mb_s"] * 0.90, ext_025["lerc-1t"]["gvol_cr"] + 0.12, "LERC* (35)", fontsize=6.4, ha="right", color="#92400e")
    ax_be.text(ext_025["sg-sz3-1t"]["enc_mb_s"] * 1.12, ext_025["sg-sz3-1t"]["gvol_cr"] + 0.08, "Safeguard SZ3* (26)", fontsize=6.4, color="#c2410c")
    ax_be.text(ext_025["quant-pco-1t"]["enc_mb_s"] * 0.90, ext_025["quant-pco-1t"]["gvol_cr"] + 0.10, "Quant+Pcodec* (61)", fontsize=6.4, ha="right", color="#6d28d9")
    ax_be.text(ext_025["falcons-abs-1t"]["enc_mb_s"] * 1.08, ext_025["falcons-abs-1t"]["gvol_cr"] - 0.14, "Falcons 1.1* (35)", fontsize=6.4, color="#047857")
    ax_be.text(ext_025["sg-zfp-1t"]["enc_mb_s"] * 1.12, ext_025["sg-zfp-1t"]["gvol_cr"] - 0.12, "Safeguard ZFP* (26)", fontsize=6.3, color="#15803d")
    ax_be.text(ext_025["sg-falcons-1t"]["enc_mb_s"] * 1.07, ext_025["sg-falcons-1t"]["gvol_cr"] - 0.08, "Safeguard Falcons* (16)", fontsize=6.3, color="#0f766e")
    ax_be.text(ext_025["sg-sperr-1t"]["enc_mb_s"] * 1.12, ext_025["sg-sperr-1t"]["gvol_cr"] - 0.10, "Safeguard SPERR* (17)", fontsize=6.3, color="#7e22ce")

    # Annotations for Panel (d) ±0.25σ Decode
    ax_bd.annotate("LPCodec2 (1T)", xy=(dith_1t[1]["dec_mb_s"], dith_1t[1]["gvol_cr"]), xytext=(32.0, 7.60), fontsize=6.8, fontweight="bold", color="#0b6e4f", arrowprops=dict(arrowstyle="-", lw=0.6, color="#0b6e4f"))
    ax_bd.annotate("LPCodec2 (18T)\n305–562 MB/s", xy=(dith_mt[1]["dec_mb_s"], dith_mt[1]["gvol_cr"]), xytext=(190.0, 7.58), fontsize=6.8, fontweight="bold", color="#0b6e4f", arrowprops=dict(arrowstyle="-", lw=0.6, color="#0b6e4f"))
    ax_bd.text(ext_025["geozl-med-linear-1t"]["dec_mb_s"] * 1.06, ext_025["geozl-med-linear-1t"]["gvol_cr"] + 0.12, "GeoZL-MED-Lin* (56)", fontsize=6.5, color="#1d4ed8")
    ax_bd.text(ext_025["geozl-planar-linear-1t"]["dec_mb_s"] * 0.95, ext_025["geozl-planar-linear-1t"]["gvol_cr"] + 0.20, "GeoZL-Planar-Lin* (56)", fontsize=6.4, ha="center", color="#2563eb")
    ax_bd.text(ext_025["lerc-1t"]["dec_mb_s"] * 0.93, ext_025["lerc-1t"]["gvol_cr"] - 0.08, "LERC* (35)", fontsize=6.4, ha="right", color="#92400e")
    ax_bd.text(ext_025["sg-sz3-1t"]["dec_mb_s"] * 0.92, ext_025["sg-sz3-1t"]["gvol_cr"] + 0.10, "Safeguard SZ3* (26)", fontsize=6.4, ha="right", color="#c2410c")
    ax_bd.text(ext_025["quant-pco-1t"]["dec_mb_s"] * 0.92, ext_025["quant-pco-1t"]["gvol_cr"] - 0.22, "Quant+Pcodec* (61)", fontsize=6.4, ha="right", color="#6d28d9")
    ax_bd.text(ext_025["falcons-abs-1t"]["dec_mb_s"] * 1.06, ext_025["falcons-abs-1t"]["gvol_cr"] - 0.14, "Falcons 1.1* (35)", fontsize=6.4, color="#047857")
    ax_bd.text(ext_025["sg-zfp-1t"]["dec_mb_s"] * 1.06, ext_025["sg-zfp-1t"]["gvol_cr"] - 0.08, "Safeguard ZFP* (26)", fontsize=6.3, color="#15803d")
    ax_bd.text(ext_025["sg-falcons-1t"]["dec_mb_s"] * 1.06, ext_025["sg-falcons-1t"]["gvol_cr"] - 0.08, "Safeguard Falcons* (16)", fontsize=6.3, color="#0f766e")
    ax_bd.text(ext_025["sg-sperr-1t"]["dec_mb_s"] * 1.08, ext_025["sg-sperr-1t"]["gvol_cr"] - 0.10, "Safeguard SPERR* (17)", fontsize=6.3, color="#7e22ce")

    _style_log_speed_axis(
        ax_be, (3.2, 1100.0), (2.4, 8.35),
        "Compression Throughput (MB/s, log scale — right is faster)",
        "Archive-Weighted ±0.25σ Ratio (×)",
        "(c) Calibrated ±0.25σ (+1% Noise) Compression Speed vs. Ratio",
    )
    _style_log_speed_axis(
        ax_bd, (25.0, 2600.0), (2.4, 8.35),
        "Decompression Throughput (MB/s, log scale — right is faster)",
        "Archive-Weighted ±0.25σ Ratio (×)",
        "(d) Calibrated ±0.25σ (+1% Noise) Decompression Speed vs. Ratio",
    )
    ax_be.legend(loc="upper right", fontsize=6.9, framealpha=0.92)
    ax_bd.legend(loc="upper right", fontsize=6.9, framealpha=0.92)

    fig.text(
        0.5, 0.012,
        "*Numbers in parentheses denote supported subset size out of 73 scalar (top) or 69 additive/exact scalar (bottom) arrays; LPCodec2 covers 100% of arrays and leads on every matched subset.",
        ha="center", fontsize=7.0, color="#475569",
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    save_light_and_dark_svg(fig, OUT_PNG)
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG} (+ light/dark SVGs)")


if __name__ == "__main__":
    main()
