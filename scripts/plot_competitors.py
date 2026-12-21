#!/usr/bin/env python3
"""Render `docs/images/error_bounded_vs_competitors.png` from
`docs/experiments/earthcompress_and_hpc_codecs.json` and `docs/experiments/error_bounded_codecs.json`."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EC_JSON = ROOT / "docs" / "experiments" / "earthcompress_and_hpc_codecs.json"
HPC_JSON = ROOT / "docs" / "experiments" / "error_bounded_codecs.json"
OUT_PNG = ROOT / "docs" / "images" / "error_bounded_vs_competitors.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
})


def style_ax(ax: plt.Axes) -> None:
    ax.grid(True, which="major", linestyle="--", linewidth=0.55, alpha=0.38, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def main() -> None:
    ec = json.loads(EC_JSON.read_text(encoding="utf-8"))
    hpc = json.loads(HPC_JSON.read_text(encoding="utf-8"))
    hpc_abs = {r["name"]: r for r in hpc["abs_comparisons"]}

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.4), dpi=180)
    fig.suptitle(
        "LPCodecD vs. Earth-Observation & HPC Compressors — Lossless, Bounded-Error Ratio, Autocorrelation & Regional Averaging",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )

    # ------------------------------------------------------------------
    # Panel (a): Lossless GLOBAL-VOL across All 73 Scalar Arrays & Matched Subsets
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    style_ax(ax)
    ll = ec["lossless_summary"]
    ll_bars = [
        ("LPCodecD\n(All 73)", ll["lpcodecd-mt"]["gvol_cr"], "#047857"),
        ("OpenZL\nGeneric (73)", ll["openzl-generic"]["gvol_cr"], "#2563eb"),
        ("GeoZL Med\nEntropy (60*)", ll["geozl-med-entropy"]["gvol_cr"], "#0891b2"),
        ("Pcodec-8\n(65*)", ll["pco-8"]["gvol_cr"], "#d97706"),
        ("ByteShuf+\nZstd-3 (73)", ll["byteshuf-zstd3"]["gvol_cr"], "#0284c7"),
        ("BitShuf+\nZstd-3 (73)", ll["blosc-zstd3-bitshuffle"]["gvol_cr"], "#7c3aed"),
        ("Zstd-3\n(All 73)", ll["zstd-c3"]["gvol_cr"], "#64748b"),
    ]
    bx = np.arange(len(ll_bars))
    bvals = [b[1] for b in ll_bars]
    bcols = [b[2] for b in ll_bars]
    rects = ax.bar(bx, bvals, width=0.62, color=bcols, edgecolor="white", linewidth=0.8)
    for rect, v in zip(rects, bvals):
        ax.text(rect.get_x() + rect.get_width() / 2.0, v + 0.04, f"{v:.2f}x", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(bx)
    ax.set_xticklabels([b[0] for b in ll_bars], fontsize=7.8)
    ax.set_ylabel("GLOBAL-VOL Storage Compression (x)")
    ax.set_ylim(0.0, 2.82)
    ax.set_title("(a) Lossless Compression Across 13 Global Archive Strata (*matched subset)", fontweight="bold")

    # ------------------------------------------------------------------
    # Panel (b): Real Scientific & EO Bounded-Error Compression Ratios
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    style_ax(ax)
    real_by_name = {r["name"]: r["codecs"] for r in ec["real_bounded_error"]}
    ds_items = [
        ("era5_sst_3d", "ERA5 SST\n(0.01 K)"),
        ("cmip6_ocean_thetao_4d", "CMIP6 4D\n(2 mK)"),
        ("medical_ct_abdo_3d", "Abdo CT\n(8 HU)"),
        ("noaa_oisst_3d", "OISST\n(0.02 C)"),
        ("porotomo_das_2d", "DAS 2D\n(2e-4)"),
        ("jwst_smacs0723_nircam_3d", "JWST\n(5e-4)"),
        ("era5_mslp_3d", "ERA5 MSLP\n(1 Pa)"),
        ("hsi_paviau_3d", "PaviaU HSI\n(6 DN)"),
        ("sentinel2_l2a_4d", "Sentinel-2\n(5 DN)"),
    ]
    series = [
        ("LPCodecD (SubDith)", "lpcodecd-subdith", "#047857"),
        ("SPERR (PWE)", "sperr-pwe", "#dc2626"),
        ("SZ3 (ABS)", "sz3-abs", "#ea580c"),
        ("GeoZL-Linear", "geozl-med-entropy-linear", "#0891b2"),
        ("Quant+Pcodec", "quant-pco", "#d97706"),
        ("LERC", "lerc", "#7c3aed"),
    ]
    x = np.arange(len(ds_items))
    w = 0.135
    for si, (lbl, key, col) in enumerate(series):
        ys = []
        nd_bad = []
        for di, (dname, _) in enumerate(ds_items):
            cdict = real_by_name[dname]
            if key in cdict:
                ys.append(cdict[key]["ratio"])
                if not cdict[key].get("sentinel_ok", True):
                    nd_bad.append((di, cdict[key]["ratio"]))
            elif key == "sz3-abs" and dname in hpc_abs:
                ys.append(hpc_abs[dname]["sz3_abs"]["ratio"])
            else:
                ys.append(0.0)
        offs = x + (si - (len(series) - 1) / 2.0) * w
        ax.bar(offs, ys, width=w * 0.94, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        for di, yv in nd_bad:
            ax.text(offs[di], yv + 0.45, "!", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#b91c1c")
    ax.set_xticks(x)
    ax.set_xticklabels([d[1] for d in ds_items], fontsize=7.5)
    ax.set_ylabel("Compression Ratio (x)")
    ax.set_ylim(0.0, 30.5)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.9)
    ax.set_title("(b) Pointwise Bounded-Error Ratios (! = NaN/nodata mask lost without imputation)", fontweight="bold")

    # ------------------------------------------------------------------
    # Panel (c): Lag-1 Spatial Error Autocorrelation (AC1) on 2D Smooth PDE
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    style_ax(ax)
    pde_by = {r["codec"]: r for r in ec["pde_testbed"]}
    hpc_pde = hpc["pde_2d_study"]
    ac_items = [
        ("LPCodecD\nSubDith", pde_by["lpcodecd-subdith"]["ac1"], "#047857"),
        ("ZFP 1.0\n(Block 4x4)", pde_by["zfp-abs"]["ac1"], "#64748b"),
        ("LERC 4.0\n(Tile Quant)", pde_by["lerc"]["ac1"], "#7c3aed"),
        ("GeoZL-Linear\n(Undithered)", pde_by["geozl-med-entropy-linear"]["ac1"], "#0891b2"),
        ("Quant+Pcodec\n(Undithered)", pde_by["quant-pco"]["ac1"], "#d97706"),
        ("SPERR 0.8\n(Wavelet)", pde_by["sperr-pwe"]["ac1"], "#dc2626"),
        ("MGARD 1.7\n(Multigrid)", hpc_pde["mgard_abs"]["ac1"], "#0284c7"),
        ("SZ3 3.4\n(Spline)", hpc_pde["sz3_abs"]["ac1"], "#ea580c"),
    ]
    ax_x = np.arange(len(ac_items))
    ac_v = [a[1] for a in ac_items]
    rects_c = ax.bar(ax_x, ac_v, width=0.58, color=[a[2] for a in ac_items], edgecolor="white", linewidth=0.8)
    ax.axhline(0.0, color="#1e293b", linewidth=0.9)
    for rect, v in zip(rects_c, ac_v):
        ax.text(rect.get_x() + rect.get_width() / 2.0, v + 0.02, f"{v:+.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(ax_x)
    ax.set_xticklabels([a[0] for a in ac_items], fontsize=7.5)
    ax.set_ylabel("Lag-1 Neighbor Error Correlation (AC1)")
    ax.set_ylim(-0.06, 1.12)
    ax.set_title("(c) Spatial Error Autocorrelation on Smooth Geophysical Field (0 = Ideal White)", fontweight="bold")

    # ------------------------------------------------------------------
    # Panel (d): 16x16 Regional-Averaging Error Excess vs. Independent Noise
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    style_ax(ax)
    box_items = [
        ("LPCodecD\nSubDith", pde_by["lpcodecd-subdith"]["box16_excess"], "#047857"),
        ("GeoZL-Linear\n(Undithered)", pde_by["geozl-med-entropy-linear"]["box16_excess"], "#0891b2"),
        ("Quant+Pcodec\n(Undithered)", pde_by["quant-pco"]["box16_excess"], "#d97706"),
        ("ZFP 1.0\n(Block 4x4)", pde_by["zfp-abs"]["box16_excess"], "#64748b"),
        ("LERC 4.0\n(Tile Quant)", pde_by["lerc"]["box16_excess"], "#7c3aed"),
        ("SPERR 0.8\n(Wavelet)", pde_by["sperr-pwe"]["box16_excess"], "#dc2626"),
    ]
    bx_d = np.arange(len(box_items))
    bv_d = [b[1] for b in box_items]
    rects_d = ax.bar(bx_d, bv_d, width=0.56, color=[b[2] for b in box_items], edgecolor="white", linewidth=0.8)
    ax.axhline(1.0, color="#047857", linestyle="--", linewidth=1.1, label="1.00x = Ideal 1/sqrt(256) averaging")
    for rect, v in zip(rects_d, bv_d):
        ax.text(rect.get_x() + rect.get_width() / 2.0, v + 0.16, f"{v:.2f}x", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(bx_d)
    ax.set_xticklabels([b[0] for b in box_items], fontsize=7.8)
    ax.set_ylabel("16x16 Regional-Mean RMSE / (RMSE / 16)")
    ax.set_ylim(0.0, 9.5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax.set_title("(d) Error Excess After Averaging Over 16x16 Regions (Lower = Better)", fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
