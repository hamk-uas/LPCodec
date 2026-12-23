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

from numcodecs import Blosc
import zstandard as zstd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from augment_dev_falcons_and_preproc import build_preprocessed_representations  # noqa: E402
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

    # Panel (c) is full-width and ~double height so all 4 bars across all 13 strata carry crisp numeric labels
    fig = plt.figure(figsize=(15.4, 13.0), dpi=180)
    gs_top = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0], left=0.128, right=0.985, top=0.925, bottom=0.680, wspace=0.24)
    gs_bot = fig.add_gridspec(1, 1, left=0.225, right=0.985, top=0.585, bottom=0.052)
    fig.suptitle(
        "Worldwide Archive-Volume-Weighted Storage Compression (GLOBAL-VOL Across 13 Strata, 77-Array Corpus)",
        fontsize=11.7,
        fontweight="bold",
        y=0.974,
    )

    # ------------------------------------------------------------------
    # Panel (a): Lossless GLOBAL-VOL across Codecs (73 Scalar Arrays + Pre-Proc | markers & (CR))
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs_top[0, 0])
    ax1.grid(True, axis="x", ls="--", lw=0.55, alpha=0.36, color="#94a3b8")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ls_sum = ec_doc["lossless_summary"]
    manifest_w = {d["name"]: float(d["gvol_weight"]) for d in ec_doc["lossless_per_dataset"]}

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

    # Also compute exact pre-processed GLOBAL-VOL for Zstd-3 and ByteShuf+Zstd-3 across the 7 scalar pre-proc arrays
    pre_specs = build_preprocessed_representations()
    zstd_c3 = zstd.ZstdCompressor(level=3, write_checksum=False)
    blosc_byte = Blosc(cname="zstd", clevel=3, shuffle=Blosc.SHUFFLE)

    def ec_preproc_cr(ec_key: str, enc_fn) -> float:
        frac = 0.0
        w_tot = 0.0
        for drow in ec_doc["lossless_per_dataset"]:
            nm = drow["name"]
            w = float(drow["gvol_weight"])
            raw_b = float(drow["raw_bytes"])
            if nm in pre_specs:
                _desc, parts, side_b = pre_specs[nm]
                b_use = float(side_b + sum(len(enc_fn(np.ascontiguousarray(pa))) for pa, _fv in parts))
            else:
                b_use = float(drow["results"][ec_key]["bytes"])
            frac += w * (b_use / raw_b)
            w_tot += w
        return w_tot / frac

    lpc_scalar_cr = subset_cr("lpcodecd", use_preproc=False) or float(ls_sum["lpcodecd-1t"]["gvol_cr"])
    ll_bars = [
        ("LPCodec2 (73/73)", lpc_scalar_cr, "#0b6e4f", subset_cr("lpcodecd", use_preproc=True)),
        ("OpenZL-Gen (73/73)", float(ls_sum["openzl-generic"]["gvol_cr"]), "#d97706", subset_cr("openzl", use_preproc=True)),
        ("GeoZL-MED* (60/73)", float(ls_sum["geozl-med-entropy"]["gvol_cr"]), "#3b82f6", subset_cr("geozl", use_preproc=True)),
        ("Pcodec-8* (65/73)", float(ls_sum["pco-8"]["gvol_cr"]), "#7c3aed", subset_cr("pco8", use_preproc=True)),
        (
            "ByteShuf+Zstd (73/73)",
            float(ls_sum["byteshuf-zstd3"]["gvol_cr"]),
            "#475569",
            ec_preproc_cr("byteshuf-zstd3", lambda a: bytes(blosc_byte.encode(a))),
        ),
        ("Blosc+BitShf (73/73)", float(ls_sum["blosc-zstd3-bitshuffle"]["gvol_cr"]), "#64748b", subset_cr("bshuf_zstd3", use_preproc=True)),
        (
            "Zstd-3 (73/73)",
            float(ls_sum["zstd-c3"]["gvol_cr"]),
            "#94a3b8",
            ec_preproc_cr("zstd-c3", lambda a: zstd_c3.compress(a.tobytes())),
        ),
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
            lbl_txt = f"{val:.2f}× ({pre_v:.2f}×)"
        else:
            lbl_txt = f"{val:.2f}×"
        tx = max(val, pre_v or 0.0) + 0.05
        is_lpc = "LPCodec2" in _lbl
        ax1.text(tx, yi, lbl_txt, va="center", fontsize=7.1, fontweight="bold" if is_lpc else "normal", color="#0f172a")

    ax1.set_yticks(yp)
    ax1.set_yticklabels([b[0] for b in ll_bars], fontsize=7.4)
    ax1.get_yticklabels()[-1].set_fontweight("bold")
    ax1.set_xlim(0, max(max(vals_a), max((b[3] or 0.0) for b in ll_bars)) * 1.32)
    ax1.set_xlabel("Archive-Volume-Weighted Lossless Compression Ratio (×)")
    ax1.set_title("(a) Scalar Lossless Volume-Weighted Ratio  [ | = w/ pre-proc (CR) ]", fontweight="bold", fontsize=8.8)
    gz_m = float(ls_sum["geozl-med-entropy"]["lpcodecd_matched_gvol_cr"])
    pco_m = float(ls_sum["pco-8"]["lpcodecd_matched_gvol_cr"])
    flc_m = float(ls_sum["falcons-1t"]["lpcodecd_matched_gvol_cr"])
    ax1.text(
        0.0, -0.22,
        f"*Subset-restricted codecs: LPCodec2 achieves {gz_m:.2f}× on GeoZL's 60 arrays, {pco_m:.2f}× on Pcodec's 65, and {flc_m:.2f}× on Falcons's 72.",
        transform=ax1.transAxes, fontsize=6.6, color="#475569",
    )

    # ------------------------------------------------------------------
    # Panel (b): 77-Array GLOBAL-VOL Across Calibrated Error Tiers (LPCodec1 grayed out)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs_top[0, 1])
    ax2.grid(True, axis="y", ls="--", lw=0.55, alpha=0.36, color="#94a3b8")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    gv_dith = tol_doc["global_vol_storage_lpcodecd_ratios"]
    gv_undith = tol_doc["global_vol_storage_lpcodecd_undith_ratios"]
    gv_lp1 = tol_doc["global_vol_storage_lpcodec1_ratios"]
    tier_lbls = [
        "Lossless\n(0% noise)",
        "±0.25σ\n(+1% noise)",
        "±0.50σ\n(+4% noise)",
        "±1.00σ\n(+15% noise)",
        "VQ-Xovr (≥±2σ,\nmed +112% noise)",
    ]
    xt = np.arange(len(tier_lbls))
    wb = 0.26
    ax2.axvline(3.5, color="#94a3b8", ls="--", lw=0.85, alpha=0.72, zorder=2)
    ax2.bar(xt - wb, gv_lp1, width=wb, color="#cbd5e1", edgecolor="#94a3b8", linewidth=0.5, alpha=0.72, label="LPCodec1 v0.5.0 (retired, dithered)")
    ax2.bar(xt, gv_dith, width=wb, color="#0b6e4f", label="LPCodec2 v2.0.0 (dithered)")
    ax2.bar(xt + wb, gv_undith, width=wb, color="#10b981", alpha=0.82, label="LPCodec2 v2.0.0 (undithered)")
    for xi in range(len(tier_lbls)):
        ax2.text(xi, gv_dith[xi] + 0.42, f"{gv_dith[xi]:.2f}×", ha="center", fontsize=6.9, fontweight="bold", color="#0f172a")
        if xi > 0:
            ax2.text(xi - wb - 0.02, gv_lp1[xi] + 0.30, f"{gv_lp1[xi]:.1f}×", ha="center", fontsize=6.0, color="#94a3b8")
        if xi >= 1:
            ax2.text(xi + wb + 0.03, gv_undith[xi] + 0.34, f"{gv_undith[xi]:.1f}×", ha="center", fontsize=6.1, color="#047857")
    ax2.set_xticks(xt)
    ax2.set_xticklabels(tier_lbls, fontsize=7.1)
    ax2.set_ylim(0, max(gv_undith) * 1.19)
    ax2.set_ylabel("13-Stratum Volume-Weighted Ratio (×)")
    ax2.set_title("(b) All 77 Arrays Across Calibrated Error Tiers (Archive-Weighted)", fontweight="bold", fontsize=8.8)
    leg2 = ax2.legend(loc="upper left", fontsize=7.0, framealpha=0.92)
    if leg2.get_texts():
        leg2.get_texts()[0].set_color("#64748b")

    # ------------------------------------------------------------------
    # Panel (c): All 13 Worldwide Scientific Archive Strata (~Double Height, All Bars Labeled)
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(gs_bot[0, 0])
    ax3.grid(True, axis="x", which="major", ls="--", lw=0.55, alpha=0.36, color="#94a3b8")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    strata_rows = compute_per_stratum_ratios(rd_doc)
    ys = np.arange(len(strata_rows))
    hs = 0.205
    c_ll = [r["dith_crs"][0] for r in strata_rows]
    c_025 = [r["dith_crs"][1] for r in strata_rows]
    c_100 = [r["dith_crs"][3] for r in strata_rows]
    c_vq = [r["dith_crs"][4] for r in strata_rows]

    # Notice y-axis is inverted (`0` at top), so `-1.5*hs` is the top bar in each stratum group and `+1.5*hs` is the bottom bar!
    ax3.barh(ys - 1.5 * hs, c_ll, height=hs * 0.94, color="#64748b", label=f"Lossless (0% added noise — {gv_dith[0]:.2f}× weighted global)")
    ax3.barh(ys - 0.5 * hs, c_025, height=hs * 0.94, color="#2563eb", label=f"±0.25σ dithered (+1.0% RMS noise — {gv_dith[1]:.2f}× weighted global)")
    ax3.barh(ys + 0.5 * hs, c_100, height=hs * 0.94, color="#10b981", label=f"±1.00σ dithered (+15.5% RMS noise — {gv_dith[3]:.2f}× weighted global)")
    ax3.barh(ys + 1.5 * hs, c_vq, height=hs * 0.94, color="#d97706", label=f"VQ-Xovr dithered (≥±2σ, med +112% noise — {gv_dith[4]:.2f}× weighted global)")
    ax3.set_xscale("log")
    ax3.set_yticks(ys)
    ax3.set_yticklabels([r["label"] for r in strata_rows], fontsize=7.6)
    ax3.invert_yaxis()
    ax3.set_xlim(1.0, 92.0)
    ax3.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50]))
    ax3.set_xticklabels(["1×", "2×", "5×", "10×", "20×", "50×"])
    ax3.xaxis.set_minor_locator(NullLocator())

    def _fmt_bar(v: float) -> str:
        return f"{v:.2f}×" if v < 10.0 else f"{v:.1f}×"

    for yi in range(len(strata_rows)):
        for off, val, col in [
            (-1.5 * hs, c_ll[yi], "#334155"),
            (-0.5 * hs, c_025[yi], "#1e40af"),
            (0.5 * hs, c_100[yi], "#065f46"),
            (1.5 * hs, c_vq[yi], "#9a3412"),
        ]:
            ax3.text(val * 1.028, yi + off, _fmt_bar(val), va="center", ha="left", fontsize=6.4, color=col, fontweight="bold" if off > hs else "normal")

    ax3.set_xlabel("Within-Stratum Storage Compression Ratio (log scale; stratum % weights give weighted global totals in legend)")
    ax3.set_title("(c) Breakdown Across All 13 Worldwide Scientific Archive Strata (% Global Archive Share)", fontweight="bold", fontsize=9.2)
    ax3.legend(loc="lower right", fontsize=7.1, framealpha=0.94)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    save_light_and_dark_svg(fig, OUT_PNG)
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG} (+ light/dark SVGs)")


if __name__ == "__main__":
    main()
