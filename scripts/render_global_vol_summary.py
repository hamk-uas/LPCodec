#!/usr/bin/env python3
"""Render the 3-panel 13-Stratum Worldwide Scientific Archive Volume (`GLOBAL-VOL`) summary figure:
  - `paper/fig_global_vol_summary.pdf`
  - `docs/images/global_vol_summary.{svg, -dark.svg, png}`

Reads dynamically from:
  - `docs/experiments/corpus_tolerance_results.json`
  - `docs/experiments/corpus_appendix_rd.json`
  - `docs/experiments/earthcompress_and_hpc_codecs.json`
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from svg_theme import save_light_and_dark_svg  # noqa: E402
import volume_weights as vw  # noqa: E402

TOL_JSON = ROOT / "docs" / "experiments" / "corpus_tolerance_results.json"
RD_JSON = ROOT / "docs" / "experiments" / "corpus_appendix_rd.json"
EC_JSON = ROOT / "docs" / "experiments" / "earthcompress_and_hpc_codecs.json"
OUT_PDF = ROOT / "paper" / "fig_global_vol_summary.pdf"
OUT_PNG = ROOT / "docs" / "images" / "global_vol_summary.png"

SHORT_STRATUM_LABELS: dict[str, str] = {
    "nwp_climate_ocean_grids": "Weather, Climate & Ocean (27.5%)",
    "sar_backscatter_slc": "Spaceborne / Airborne SAR (15.5%)",
    "optical_geostationary_eo": "Optical & Geostationary EO (15.0%)",
    "medical_radiology_tomography": "Medical CT, MRI & k-Space (11.0%)",
    "radio_interferometry": "Radio Interferometry (9.0%)",
    "hpc_pde_simulations": "HPC Fluid & Cosmo DNS (7.0%)",
    "bioimaging_em_xfel": "Bioimaging, Cryo-EM & XFEL (5.0%)",
    "hyperspectral_sounders": "Hyperspectral & IR Sounders (3.0%)",
    "optical_ir_solar_astro": "Optical, IR & Solar Astro (3.0%)",
    "seismology_das_radar_acoustics": "Seismology, DAS & Altimetry (2.0%)",
    "bioacoustics_pam_audio": "Bioacoustics & Audio (1.0%)",
    "environmental_sensor_tables": "Station & Telemetry Tables (0.5%)",
    "geospatial_embeddings": "Geospatial Embeddings (0.5%)",
}


def compute_per_stratum_ratios(rd_doc: dict) -> list[dict]:
    manifest_by_name = {
        d["name"]: d["global_volume"]["stratum_id"]
        for d in json.loads((ROOT / "tmp" / "sample_data" / "manifest.json").read_text(encoding="utf-8"))["datasets"]
    }
    rd_by_name = {d["name"]: d for d in rd_doc["datasets"]}

    out = []
    for st in vw.VOLUME_STRATA:
        sid = st["id"]
        share = float(st["global_share"])
        sub_names = [nm for nm, st_id in manifest_by_name.items() if st_id == sid]
        n_s = len(sub_names)
        # Tier indices: 0=lossless, 1=0.25sigma, 2=0.50sigma, 3=1.00sigma, 4=vq_xovr
        dith_crs = []
        for ti in range(5):
            frac = sum(1.0 / float(rd_by_name[nm]["tolerance_tiers"]["lpcodecd_ratios"][ti]) for nm in sub_names) / n_s
            dith_crs.append(1.0 / frac)
        out.append({
            "id": sid,
            "label": SHORT_STRATUM_LABELS[sid],
            "share": share,
            "count": n_s,
            "dith_crs": dith_crs,
        })
    return out


def main() -> None:
    tol_doc = json.loads(TOL_JSON.read_text(encoding="utf-8"))
    rd_doc = json.loads(RD_JSON.read_text(encoding="utf-8"))
    ec_doc = json.loads(EC_JSON.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.3,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.7,
        "ytick.labelsize": 7.7,
        "legend.fontsize": 7.2,
    })

    fig = plt.figure(figsize=(15.4, 8.8), dpi=180)
    gs_top = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0], left=0.125, right=0.985, top=0.90, bottom=0.555, wspace=0.24)
    gs_bot = fig.add_gridspec(1, 1, left=0.225, right=0.985, top=0.435, bottom=0.075)
    fig.suptitle(
        "Worldwide Scientific Archive Storage Compression (GLOBAL-VOL Across 13 Modality Strata, 77-Array Corpus)",
        fontsize=11.8,
        fontweight="bold",
        y=0.968,
    )

    # ------------------------------------------------------------------
    # Panel (a): Lossless GLOBAL-VOL across Codecs (73 Scalar Arrays + Pre-Proc | markers)
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs_top[0, 0])
    ax1.grid(True, axis="x", ls="--", lw=0.55, alpha=0.36, color="#94a3b8")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ls_sum = ec_doc["lossless_summary"]
    pre_gvol = rd_doc.get("global_vol_lossless_with_preproc", {})

    # Compute scalar-73 preproc GLOBAL-VOL for codecs present in corpus_appendix_rd.json
    manifest_w = {d["name"]: float(d["gvol_weight"]) for d in ec_doc["lossless_per_dataset"]}
    tot_scalar_w = sum(manifest_w.values())

    def subset_cr(rd_key: str, *, use_preproc: bool) -> float | None:
        frac = 0.0
        w_tot = 0.0
        for d in rd_doc["datasets"]:
            if d["is_complex"] or d["name"] not in manifest_w:
                continue
            if rd_key not in d["lossless"]:
                continue
            orig_b = float(d["lossless"][rd_key]["bytes"])
            b_use = float(d.get("lossless_preprocessed", {}).get(rd_key, {}).get("bytes", orig_b)) if use_preproc else orig_b
            w = manifest_w[d["name"]]
            frac += w * (b_use / float(d["raw_bytes"]))
            w_tot += w
        return w_tot / frac if frac > 0 else None

    lpc_scalar_cr = subset_cr("lpcodecd", use_preproc=False) or float(ls_sum["lpcodecd-1t"]["gvol_cr"])
    ll_bars = [
        ("LPCodec2 (73/73)", lpc_scalar_cr, "#0b6e4f", subset_cr("lpcodecd", use_preproc=True)),
        ("OpenZL-Gen (73/73)", float(ls_sum["openzl-generic"]["gvol_cr"]), "#d97706", subset_cr("openzl", use_preproc=True)),
        ("GeoZL-MED* (60/73)", float(ls_sum["geozl-med-entropy"]["gvol_cr"]), "#3b82f6", subset_cr("geozl", use_preproc=True)),
        ("Pcodec-8* (65/73)", float(ls_sum["pco-8"]["gvol_cr"]), "#7c3aed", subset_cr("pco8", use_preproc=True)),
        ("ByteShuf+Zstd (73/73)", float(ls_sum["byteshuf-zstd3"]["gvol_cr"]), "#475569", None),
        ("Blosc+BitShf (73/73)", float(ls_sum["blosc-zstd3-bitshuffle"]["gvol_cr"]), "#64748b", subset_cr("bshuf_zstd3", use_preproc=True)),
        ("Zstd-3 (73/73)", float(ls_sum["zstd-c3"]["gvol_cr"]), "#94a3b8", None),
    ]
    if "falcons-1t" in ls_sum:
        n_f = int(ls_sum["falcons-1t"]["n_datasets"])
        ll_bars.append((
            f"Falcons 1.1* ({n_f}/73)",
            float(ls_sum["falcons-1t"]["gvol_cr"]),
            "#059669",
            subset_cr("falcons", use_preproc=True),
        ))
    ll_bars.sort(key=lambda t: t[1])

    yp = np.arange(len(ll_bars))
    vals_a = [b[1] for b in ll_bars]
    ax1.barh(yp, vals_a, height=0.62, color=[b[2] for b in ll_bars], alpha=0.92)
    for yi, (_lbl, val, _col, pre_v) in enumerate(ll_bars):
        if pre_v is not None and pre_v > 0:
            if pre_v > val:
                ax1.plot([val, pre_v], [yi, yi], color="#111827", ls=":", lw=0.9, zorder=8)
            ax1.plot([pre_v, pre_v], [yi - 0.34, yi + 0.34], color="#ffffff", lw=2.8, zorder=9, solid_capstyle="butt")
            ax1.plot([pre_v, pre_v], [yi - 0.34, yi + 0.34], color="#000000", lw=1.6, zorder=10, solid_capstyle="butt")
        tx = max(val, pre_v or 0.0) + 0.05
        is_lpc = "LPCodec2" in _lbl
        ax1.text(tx, yi, f"{val:.2f}×", va="center", fontsize=7.2, fontweight="bold" if is_lpc else "normal", color="#0f172a")

    ax1.set_yticks(yp)
    ax1.set_yticklabels([b[0] for b in ll_bars], fontsize=7.4)
    ax1.get_yticklabels()[-1].set_fontweight("bold")
    ax1.set_xlim(0, max(max(vals_a), max((b[3] or 0.0) for b in ll_bars)) * 1.24)
    ax1.set_xlabel("GLOBAL-VOL Lossless Compression Ratio")
    ax1.set_title("(a) Scalar Lossless GLOBAL-VOL  [ | = w/ pre-proc ]", fontweight="bold", fontsize=9.0)
    ax1.text(
        0.0, -0.20,
        "*Subset-restricted codecs: LPCodec2 achieves 2.46× on GeoZL's 60 arrays, 2.30× on Pcodec's 65, and 2.47× on Falcons's 72.",
        transform=ax1.transAxes, fontsize=6.7, color="#475569",
    )

    # ------------------------------------------------------------------
    # Panel (b): 77-Array GLOBAL-VOL Across Calibrated Error Tiers (LPCodec2 vs LPCodec1)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs_top[0, 1])
    ax2.grid(True, axis="y", ls="--", lw=0.55, alpha=0.36, color="#94a3b8")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    gv_dith = rd_doc["global_vol_lpcodecd_ratios"]
    gv_undith = rd_doc["global_vol_lpcodecd_undith_ratios"]
    gv_lp1 = rd_doc["global_vol_lpcodec1_ratios"]
    tier_lbls = ["Lossless", "±0.25σ\n(+1% noise)", "±0.50σ\n(+4% noise)", "±1.00σ\n(+15% noise)", "VQ-Xovr\n(~1 b/val)"]
    xt = np.arange(len(tier_lbls))
    wb = 0.26
    ax2.bar(xt - wb, gv_lp1, width=wb, color="#94a3b8", label="LPCodec1 v0.5.0 (dithered)")
    ax2.bar(xt, gv_dith, width=wb, color="#0b6e4f", label="LPCodec2 v2.0.0 (dithered)")
    ax2.bar(xt + wb, gv_undith, width=wb, color="#10b981", alpha=0.82, label="LPCodec2 v2.0.0 (undithered)")
    for xi in range(len(tier_lbls)):
        ax2.text(xi, gv_dith[xi] + 0.42, f"{gv_dith[xi]:.2f}×", ha="center", fontsize=7.0, fontweight="bold", color="#0f172a")
        if xi > 0:
            ax2.text(xi - wb - 0.02, gv_lp1[xi] + 0.32, f"{gv_lp1[xi]:.1f}×", ha="center", fontsize=6.2, color="#475569")
        if xi >= 3:
            ax2.text(xi + wb + 0.03, gv_undith[xi] + 0.35, f"{gv_undith[xi]:.1f}×", ha="center", fontsize=6.2, color="#047857")
    ax2.set_xticks(xt)
    ax2.set_xticklabels(tier_lbls, fontsize=7.5)
    ax2.set_ylim(0, max(gv_undith) * 1.19)
    ax2.set_ylabel("13-Stratum GLOBAL-VOL Compression Ratio")
    ax2.set_title("(b) All 77 Arrays Across Calibrated Error Tiers", fontweight="bold", fontsize=9.3)
    ax2.legend(loc="upper left", fontsize=7.1, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (c): All 13 Worldwide Scientific Archive Strata (Log-Scale Breakdown)
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(gs_bot[0, 0])
    ax3.grid(True, axis="x", which="major", ls="--", lw=0.55, alpha=0.36, color="#94a3b8")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    strata_rows = compute_per_stratum_ratios(rd_doc)
    ys = np.arange(len(strata_rows))
    hs = 0.20
    c_ll = [r["dith_crs"][0] for r in strata_rows]
    c_025 = [r["dith_crs"][1] for r in strata_rows]
    c_100 = [r["dith_crs"][3] for r in strata_rows]
    c_vq = [r["dith_crs"][4] for r in strata_rows]

    ax3.barh(ys + 1.5 * hs, c_ll, height=hs, color="#64748b", label="Lossless (2.25× total)")
    ax3.barh(ys + 0.5 * hs, c_025, height=hs, color="#2563eb", label="±0.25σ dithered (6.72×)")
    ax3.barh(ys - 0.5 * hs, c_100, height=hs, color="#10b981", label="±1.00σ dithered (9.87×)")
    ax3.barh(ys - 1.5 * hs, c_vq, height=hs, color="#d97706", label="VQ-Xovr dithered (17.29×)")
    ax3.set_xscale("log")
    ax3.set_yticks(ys)
    ax3.set_yticklabels([r["label"] for r in strata_rows], fontsize=7.0)
    ax3.invert_yaxis()
    ax3.set_xlim(1.0, 95.0)
    ax3.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50]))
    ax3.set_xticklabels(["1×", "2×", "5×", "10×", "20×", "50×"])
    ax3.xaxis.set_minor_locator(NullLocator())
    for yi, (v_ll, v_025, v_vq) in enumerate(zip(c_ll, c_025, c_vq)):
        ax3.text(v_vq * 1.05, yi - 1.4 * hs, f"{v_vq:.1f}×", va="center", fontsize=6.0, color="#0f172a")
    ax3.set_xlabel("Stratum Storage Compression Ratio (log scale)")
    ax3.set_title("(c) Breakdown Across All 13 Global Archive Strata (% Global Share)", fontweight="bold", fontsize=9.0)
    ax3.legend(loc="lower right", fontsize=6.7, framealpha=0.93)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    save_light_and_dark_svg(fig, OUT_PNG)
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG} (+ light/dark SVGs)")


if __name__ == "__main__":
    main()
