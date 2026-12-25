#!/usr/bin/env python3
"""Render graphical summaries for `docs/experiments/heteroscedastic_seams_and_v2.md`:
  `docs/images/heteroscedastic_seams_and_v2_{a_smooth,b_noisy,c_observatory}.{png,-dark.png,svg,-dark.svg}`:
  Per-(sub-)chunk heteroscedastic error seam profiles (smooth prior vs. noisy sensor) and
  `LPCodec2` C^0 smooth-knot decode-blind per-element tolerance compression ratios across 5 real
  observatory datasets (TROPOMI, Cloudnet, JWST).
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from svg_theme import save_light_and_dark_png

EXP_DIR = pathlib.Path("docs/experiments")
IMG_DIR = pathlib.Path("docs/images")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
})


def style_ax(ax: plt.Axes) -> None:
    ax.grid(True, which="major", linestyle="--", linewidth=0.55, alpha=0.36, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def _draw_hs_panel_a(ax: plt.Axes, xs: np.ndarray, ideal_q_rms: np.ndarray, syn_clean: dict, *, standalone: bool = False) -> None:
    style_ax(ax)
    ax.set_yscale("log")
    for seam_x in (128, 256, 384):
        ax.axvline(seam_x, color="#cbd5e1", linestyle=":", lw=1.1)
    c_und_terr = 100.0 * syn_clean["lp1_subchunk_undith"]["terrace_frac"]
    c_sub_step = syn_clean["lp1_subchunk_subdith"]["quant_rms_ratio_across_seam"]
    c_lp2_step = syn_clean["lp2_perelem_subdith"]["quant_rms_ratio_across_seam"]
    ax.plot(xs, ideal_q_rms, "--", color="#475569", lw=1.15, label="Target Pixel Quant. RMS  σ(x)/√12")
    ax.plot(xs, syn_clean["lp1_subchunk_undith"]["col_quant_rms"], "-", color="#dc2626", lw=1.1, alpha=0.75,
            label=f"LP1 Per-Subchunk Undith ({c_und_terr:.0f}% terr + step edges)")
    ax.plot(xs, syn_clean["lp1_subchunk_subdith"]["col_quant_rms"], "-", color="#d97706", lw=1.7,
            label=f"LP1 Per-Subchunk SubDith (0 bias, {c_sub_step:.1f}× tile RMS step)")
    ax.plot(xs, syn_clean["lp2_perelem_subdith"]["col_quant_rms"], "-", color="#0b6e4f", lw=1.9,
            label=f"LP2 Smooth-Knot SubDith (C⁰ seamless, {c_lp2_step:.2f}×)")
    ax.set_xlim(0, 511)
    ax.set_xlabel("Column Index  x  (sub-chunk borders at x = 128, 256, 384)", fontsize=9.4 if standalone else 9.0)
    ax.set_ylabel("Quantization Error RMS  √E[(x̂ − x)²]  (log)", fontsize=9.4 if standalone else 9.0)
    ax.set_title(
        "Smooth Field: Tile Quantization-RMS Steps" if standalone else "(a) Smooth Field: Tile Quantization-RMS Steps",
        fontweight="bold", fontsize=10.6 if standalone else 9.4,
    )
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0 if standalone else 6.7)


def _draw_hs_panel_b(ax: plt.Axes, xs: np.ndarray, sig_x: np.ndarray, syn_noisy: dict, *, standalone: bool = False) -> None:
    style_ax(ax)
    ax.set_yscale("log")
    for seam_x in (128, 256, 384):
        ax.axvline(seam_x, color="#cbd5e1", linestyle=":", lw=1.1)
    n_sub_step_pct = (syn_noisy["lp1_subchunk_subdith"]["total_phys_rms_ratio_across_seam"] - 1.0) * 100.0
    n_lp2_rat = syn_noisy["lp2_perelem_subdith"]["ratio"]
    n_flat_rat = syn_noisy["flat_min_subdith"]["ratio"]
    ax.plot(xs, sig_x, "--", color="#1e293b", lw=1.3, label="True Sensor Noise  σ(x)  (uncompressed)")
    ax.plot(xs, syn_noisy["lp1_subchunk_subdith"]["col_total_phys_rms"], "-", color="#d97706", lw=1.5, alpha=0.9,
            label=f"LP1 Per-Subchunk SubDith ({n_sub_step_pct:+.1f}% seam RMS, step masked!)")
    ax.plot(xs, syn_noisy["lp2_perelem_subdith"]["col_total_phys_rms"], "-", color="#0b6e4f", lw=1.5, alpha=0.9,
            label=f"LP2 Smooth-Knot SubDith ({n_lp2_rat:.2f}x vs {n_flat_rat:.2f}x flat)")
    ax.text(
        0.03, 0.16,
        "At step_over_sigma ≤ 1.0, physical noise σ(x)\nmasks LP1's tile variance step (σ² + Δ²/12 ≤ 1.08σ²)",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=8.0 if standalone else 6.8, color="#065f46",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor="#6ee7b7"),
    )
    ax.set_xlim(0, 511)
    ax.set_xlabel("Column Index  x  (sub-chunk borders at x = 128, 256, 384)", fontsize=9.4 if standalone else 9.0)
    ax.set_ylabel("Total Error vs. Truth  √E[(x̂ − x_true)²]  (log)", fontsize=9.4 if standalone else 9.0)
    ax.set_title(
        "Noisy Sensor (Δ ≤ 1σ): Noise Masks Tile Steps" if standalone else "(b) Noisy Sensor (Δ ≤ 1σ): Noise Masks Tile Steps",
        fontweight="bold", fontsize=10.6 if standalone else 9.4,
    )
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0 if standalone else 6.7)


def _draw_hs_panel_c(ax: plt.Axes, obs: list[dict], *, standalone: bool = False) -> None:
    style_ax(ax)
    short_lbls = {
        "tropomi_co_2d": "TROPOMI\nCO 2D",
        "tropomi_co_qa_2d": "TROPOMI\nCO QA",
        "cloudnet_radar_z_2d": "Cloudnet\nRadar Z",
        "jwst_smacs0723_nircam_3d": "JWST\nNIRCam 3D",
        "jwst_stephans_quintet_ifu_3d": "JWST\nMIRI IFU",
    }
    xo = np.arange(len(obs))
    wo = 0.20
    r_flat = [r["flat_min_subdith"]["ratio"] for r in obs]
    r_tube = [r["lp2_zerosideband_tube"]["ratio"] for r in obs]
    r_lp1 = [r["lp1_subchunk_subdith"]["ratio"] for r in obs]
    r_lp2 = [r["lp2_perelem_subdith"]["ratio"] for r in obs]

    ax.bar(xo - 1.5 * wo, r_flat, width=wo * 0.92, color="#94a3b8", label="Flat Global min(σ) SubDith")
    ax.bar(xo - 0.5 * wo, r_tube, width=wo * 0.92, color="#dc2626", alpha=0.82, label="LP2 Zero-Sideband Tube (autocorr.)")
    ax.bar(xo + 0.5 * wo, r_lp1, width=wo * 0.92, color="#d97706", label="LP1 Per-Subchunk min(σ) SubDith")
    ax.bar(xo + 1.5 * wo, r_lp2, width=wo * 0.92, color="#0b6e4f", label="LP2 Smooth-Knot Per-Elem SubDith (0 aux @ dec)")

    for i, r in enumerate(obs):
        v1 = r_lp1[i]
        v2 = r_lp2[i]
        ax.text(xo[i] + 0.5 * wo, v1 + 0.35, f"{v1:.1f}x", ha="center", va="bottom", fontsize=7.5 if standalone else 6.2, rotation=90, color="#92400e")
        ax.text(
            xo[i] + 1.5 * wo, v2 + 0.35,
            f"{v2:.1f}x\n({r['lp2_perelem_subdith']['size_change_vs_flat_pct']:+.0f}%)",
            ha="center", va="bottom", fontsize=7.4 if standalone else 6.1, fontweight="bold", color="#064e3b",
        )

    ax.set_xticks(xo)
    ax.set_xticklabels([short_lbls[r["name"]] for r in obs], fontsize=8.8 if standalone else 7.6)
    ax.set_ylim(0, 27.8)
    ax.set_ylabel("Compression Ratio (|x̂_i − x_i| ≤ 0.5 σ_i)", fontsize=9.4 if standalone else 9.0)
    ax.set_title(
        "Real Observatory Uncertainty Maps (0 Aux @ Decode)" if standalone else "(c) Real Observatory Uncertainty Maps (0 Aux @ Decode)",
        fontweight="bold", fontsize=10.6 if standalone else 9.4,
    )
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0 if standalone else 6.6)


def plot_heteroscedastic_seams_and_v2() -> pathlib.Path:
    hs = json.loads((EXP_DIR / "heteroscedastic_seams_and_v2.json").read_text())
    syn_clean = hs["synthetic_seam_dissection"]["smooth_prior_no_noise"]
    syn_noisy = hs["synthetic_seam_dissection"]["noisy_sensor_1sigma"]
    obs = hs["observatory_datasets"]

    xs = np.arange(512)
    sig_x = np.array(syn_clean["sigma_x_profile"], dtype=np.float64)
    ideal_q_rms = sig_x / np.sqrt(12.0)

    out = IMG_DIR / "heteroscedastic_seams_and_v2_a_smooth.png"
    for stem, draw_fn in [
        ("heteroscedastic_seams_and_v2_a_smooth.png", lambda a: _draw_hs_panel_a(a, xs, ideal_q_rms, syn_clean, standalone=True)),
        ("heteroscedastic_seams_and_v2_b_noisy.png", lambda a: _draw_hs_panel_b(a, xs, sig_x, syn_noisy, standalone=True)),
        ("heteroscedastic_seams_and_v2_c_observatory.png", lambda a: _draw_hs_panel_c(a, obs, standalone=True)),
    ]:
        fp, ap = plt.subplots(figsize=(8.6, 5.0), dpi=180)
        draw_fn(ap)
        save_light_and_dark_png(fp, IMG_DIR / stem)
        plt.close(fp)

    print("Wrote 3 split heteroscedastic_seams_and_v2 light/dark PNG+SVG assets")
    return out


if __name__ == "__main__":
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    plot_heteroscedastic_seams_and_v2()
