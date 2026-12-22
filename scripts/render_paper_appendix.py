#!/usr/bin/env python3
"""Autogenerate the complete 77-dataset Corpus Rate-Distortion & Producer Guidance Appendix:
  - `paper/appendix_rd/<dataset>.pdf` (69 zoomed pure-log sigma-normalized Rate-Distortion &
    Max-Error vector PDFs floored at 10^-3 sigma, plus 8 lossless discrete/categorical bar PDFs)
  - `paper/appendix_rd/<dataset>_ll.pdf` (69 horizontal Lossless Codec Comparison bar PDFs
    paired with each continuous dataset's summary and producer guidance)
  - `paper/appendix_corpus.tex` (10 domain subsections with summary tables and 77 profiles)

Run whenever codec performance or corpus measurements update:
  ./tmp/ec_venv/bin/python scripts/render_paper_appendix.py
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import producer_guidance as pg  # noqa: E402

RD_JSON = ROOT / "docs" / "experiments" / "corpus_appendix_rd.json"
OUT_TEX = ROOT / "paper" / "appendix_corpus.tex"
OUT_RD_DIR = ROOT / "paper" / "appendix_rd"
PAPER_SAMPLES_LINK = ROOT / "paper" / "samples"

Y_SIGMA_FLOOR = 1e-3

# Lossy & VQ curve styles (lossless tau == 0 points are excluded from lossy curves and shown in bar charts)
CURVE_STYLES: list[tuple[str, str, str, str, str, float, int]] = [
    # (key, label, color, linestyle, marker, lw, zorder)
    ("lpcodecd", "LPCodecD (dithered)", "#1f77b4", "-", "o", 1.90, 8),
    ("lpcodecd_undith", "LPCodecD (undithered)", "#0369a1", ":", "o", 1.45, 8),
    ("lpcodecd_sigmap", "LPCodecD (σ-map, dithered)", "#009e73", "--", "P", 1.70, 9),
    ("lpcodecd_sigmap_undith", "LPCodecD (σ-map, undithered)", "#047857", ":", "P", 1.40, 9),
    ("tessera_vq", "Tessera-VQ", "#7c2d12", "-", "p", 1.55, 7),
    ("faiss_rq", "FAISS Residual Quantizer", "#e11d48", "--", "H", 1.50, 7),
    ("faiss_pq", "FAISS Product Quantizer", "#db2777", "-.", "d", 1.35, 7),
    ("geozl_linear", "GeoZL", "#ff7f0e", "-", "s", 1.30, 4),
    ("quant_pco", "Quant + Pcodec", "#9467bd", "-.", "^", 1.25, 4),
    ("jpeg2k", "JPEG 2000", "#0f766e", "-", "h", 1.35, 6),
    ("jpegls", "JPEG-LS", "#e377c2", ":", "v", 1.25, 4),
    ("lerc", "LERC 4.0", "#b45309", ":", "D", 1.20, 4),
    ("sperr", "SPERR (wavelet)", "#8c564b", "-", "*", 1.40, 6),
    ("zfp", "ZFP 1.0", "#2ca02c", "-.", "X", 1.20, 4),
]

LL_DISPLAY_NAMES: list[tuple[str, str]] = [
    ("lpcodecd", "LPCodecD"),
    ("flac", "FLAC"),
    ("openzl", "OpenZL"),
    ("geozl", "GeoZL"),
    ("pco8", "Pcodec"),
    ("jpeg2k", "JPEG 2000"),
    ("jpegls", "JPEG-LS"),
    ("png", "PNG"),
    ("lerc", "LERC"),
    ("zfp", "ZFP"),
    ("bshuf_zstd3", "Blosc+Zstd"),
]

LL_BAR_COLORS: dict[str, str] = {
    "lpcodecd": "#1f77b4",
    "flac": "#be123c",
    "openzl": "#d97706",
    "geozl": "#ff7f0e",
    "pco8": "#9467bd",
    "jpeg2k": "#0f766e",
    "jpegls": "#e377c2",
    "png": "#4d7c0f",
    "lerc": "#d62728",
    "zfp": "#2ca02c",
    "bshuf_zstd3": "#6b7280",
}

SHORT_DTYPE: dict[str, str] = {
    "float16": "f16",
    "bfloat16": "bf16",
    "float32": "f32",
    "float64": "f64",
    "int8": "i8",
    "uint8": "u8",
    "int16": "i16",
    "uint16": "u16",
    "int32": "i32",
    "uint32": "u32",
    "int64": "i64",
    "uint64": "u64",
    "complex64": "c64",
    "complex128": "c128",
}


def tex_escape(text: str) -> str:
    out = text.replace("\\", "\\textbackslash{}")
    for ch, rep in (
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
        ("{", "\\{"),
        ("}", "\\}"),
        ("~", "\\textasciitilde{}"),
    ):
        out = out.replace(ch, rep)
    out = re.sub(r"(\d+)\^(\d+)", r"$\1^{\2}$", out)
    out = out.replace("^", "\\textasciicircum{}")
    out = out.replace("\u00b5", "$\\mu$").replace("\u03bc", "$\\mu$")
    return out


def tex_format_provenance(text: str) -> str:
    """Format provenance/license text into clean LaTeX, turning `code` and snake_case tokens into \\texttt{...}."""
    parts = text.split("`")
    out_parts: list[str] = []
    for idx, seg in enumerate(parts):
        if idx % 2 == 1:
            out_parts.append(f"\\texttt{{{tex_escape(seg)}}}")
        else:
            tokens = re.split(r"([A-Za-z0-9][A-Za-z0-9._-]*_[A-Za-z0-9._-]*)", seg)
            for ti, tok in enumerate(tokens):
                if ti % 2 == 1:
                    out_parts.append(f"\\texttt{{{tex_escape(tok)}}}")
                else:
                    out_parts.append(tex_escape(tok))
    return "".join(out_parts)


def tex_codeid_arg(name: str) -> str:
    return name.replace("_", "\\_")


def fmt_shape(shape: list[int]) -> str:
    dims = "\\!\\times\\!".join(str(d) for d in shape)
    return f"${dims}$"


def fmt_bpe(val: float | None) -> str:
    if val is None or not math.isfinite(val) or val <= 0.0:
        return "---"
    if val < 10.0:
        return f"{val:.2f}"
    return f"{val:.1f}"


def fmt_ratio(d_val: float | None) -> str:
    if d_val is None or not math.isfinite(d_val) or d_val <= 0.0:
        return "---"
    return f"{d_val:.2f}$\\times$" if d_val < 100.0 else f"{d_val:.1f}$\\times$"


def fmt_ratio_plain(d_val: float) -> str:
    return f"{d_val:.2f}×" if d_val < 100.0 else f"{d_val:.1f}×"


def fmt_ratio_pair(d_val: float | None, u_val: float | None) -> str:
    if d_val is None or d_val <= 0.0:
        return "---"
    ds = f"{d_val:.2f}$\\times$" if d_val < 100.0 else f"{d_val:.1f}$\\times$"
    if u_val is None or u_val <= 0.0:
        return ds
    us = f"{u_val:.2f}$\\times$" if u_val < 100.0 else f"{u_val:.1f}$\\times$"
    return f"{ds} / {us}"


def format_pow10_tick(val: float) -> str:
    exp = int(round(math.log10(val)))
    if abs(val - (10.0**exp)) <= 1e-6 * val:
        if exp == 0:
            return "1"
        if exp == 1:
            return "10"
        if exp == 2:
            return "100"
        return f"$10^{{{exp}}}$"
    return f"{val:.2g}"


def dataset_raw_bpe(ds: dict[str, Any]) -> float:
    n_el = max(1, math.prod(int(s) for s in ds["shape"]))
    return (float(ds["raw_bytes"]) * 8.0) / float(n_el)


def dataset_sigma_norm(ds: dict[str, Any]) -> float:
    sig = float(ds.get("sigma_scalar") or 0.0)
    if sig <= 0.0 or not math.isfinite(sig):
        sig = 0.5 * float(ds.get("vq_crossover_max_error") or 2.0)
    if sig <= 0.0 or not math.isfinite(sig):
        sig = 1.0
    return sig


def is_fullwidth_vq_dataset(ds: dict[str, Any]) -> bool:
    curves = ds.get("rd_curves") or {}
    return any(bool(curves.get(k)) for k in ("faiss_rq", "faiss_pq", "tessera_vq"))


def has_varying_sigmap(ds: dict[str, Any]) -> bool:
    curves = ds.get("rd_curves") or {}
    return bool(ds.get("sigma_is_varying")) and bool(curves.get("lpcodecd_sigmap"))


def _extract_clipped_curve(
    pts: list[dict[str, Any]],
    point_dist_fn: Any,
    y_floor: float = Y_SIGMA_FLOOR,
) -> tuple[list[float], list[float], list[int]]:
    """Extract lossy (tau > 0) trajectory clipped log-linearly at y == y_floor."""
    raw_pts: list[tuple[float, float]] = []
    for p in pts:
        if float(p.get("tau", 1.0)) <= 0.0:
            continue
        bpe = float(p.get("bpe", 0.0))
        val = point_dist_fn(p)
        if bpe > 0.0 and val is not None and math.isfinite(val) and val > 0.0:
            raw_pts.append((bpe, float(val)))

    xs_out: list[float] = []
    ys_out: list[float] = []
    marker_idx: list[int] = []
    for i, (bx, vy) in enumerate(raw_pts):
        if i > 0:
            px, py = raw_pts[i - 1]
            if (py < y_floor <= vy) or (vy < y_floor <= py):
                if py != vy:
                    t = (math.log(y_floor) - math.log(py)) / (math.log(vy) - math.log(py))
                    t = min(1.0, max(0.0, t))
                    xc = px + t * (bx - px)
                    xs_out.append(xc)
                    ys_out.append(y_floor)
        if vy >= y_floor:
            marker_idx.append(len(xs_out))
            xs_out.append(bx)
            ys_out.append(vy)
    return xs_out, ys_out, marker_idx


def _populate_sigma_log_axis(
    ax: Any,
    curves: dict[str, list[dict[str, Any]]],
    *,
    allowed_rd_keys: set[str],
    label_overrides: dict[str, str],
    point_dist_fn: Any,
    ylab: str,
    title: str,
    shared_xlim: tuple[float, float],
    ymax_val: float,
    log_x: bool = False,
    show_xlabel: bool = True,
) -> tuple[list[Any], list[str]]:
    handles: list[Any] = []
    labels: list[str] = []

    ax.set_yscale("log")
    for key, default_lbl, color, ls, marker, lw, zord in CURVE_STYLES:
        if key not in allowed_rd_keys:
            continue
        pts = curves.get(key) or []
        xs, ys, m_idx = _extract_clipped_curve(pts, point_dist_fn, Y_SIGMA_FLOOR)
        if not xs:
            continue
        mfc = "none" if key in ("lpcodecd_undith", "lpcodecd_sigmap_undith") else color
        lbl = label_overrides.get(key, default_lbl)
        (ln,) = ax.plot(
            xs,
            ys,
            linestyle=ls,
            marker=marker if m_idx else None,
            markevery=m_idx if m_idx else None,
            markersize=3.4,
            markerfacecolor=mfc,
            markeredgewidth=0.9,
            color=color,
            linewidth=lw,
            zorder=zord,
            alpha=0.93,
            label=lbl,
        )
        handles.append(ln)
        labels.append(lbl)

    ln_sig = ax.axhline(
        1.0,
        color="#1d4ed8",
        linestyle=":",
        linewidth=1.05,
        alpha=0.72,
        zorder=2,
        label="1.0σ noise",
    )
    handles.append(ln_sig)
    labels.append("1.0σ noise")

    top_y = max(ymax_val * 1.45, 2.5)
    e_hi = int(math.floor(math.log10(top_y)))
    span_dec = max(1, e_hi - (-3))
    if span_dec <= 5:
        pow_exps = list(range(-3, e_hi + 1))
    else:
        step = 2 if span_dec <= 9 else 3
        pow_exps = sorted(set(range(-3, e_hi + 1, step)) | {-3, -1, 0, 1})
        pow_exps = [e for e in pow_exps if e in (-3, -1, 0, 1) or abs(e) >= 3]
    yticks = [10.0**e for e in pow_exps if Y_SIGMA_FLOOR * 0.99 <= (10.0**e) <= top_y * 1.02]
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([format_pow10_tick(v) for v in yticks], fontsize=6.9)
    ax.set_ylim(Y_SIGMA_FLOOR, top_y)

    if log_x:
        ax.set_xscale("log")
        ax.set_xlim(*shared_xlim)
        x_lo_e = int(math.floor(math.log10(max(shared_xlim[0], 1e-6))))
        x_hi_e = int(math.ceil(math.log10(max(shared_xlim[1], 1e-5))))
        x_maj = [10.0**e for e in range(x_lo_e, x_hi_e + 1) if shared_xlim[0] * 0.98 <= (10.0**e) <= shared_xlim[1] * 1.02]
        x_min = [
            m * (10.0**e)
            for e in range(x_lo_e - 1, x_hi_e + 1)
            for m in (2.0, 3.0, 5.0)
            if shared_xlim[0] < m * (10.0**e) < shared_xlim[1]
        ]
        if x_maj:
            ax.xaxis.set_major_locator(FixedLocator(x_maj))
            ax.set_xticklabels([format_pow10_tick(v) for v in x_maj], fontsize=6.9)
        ax.xaxis.set_minor_locator(FixedLocator(x_min))
        ax.xaxis.set_minor_formatter( matplotlib.ticker.NullFormatter() )
        ax.grid(True, which="minor", axis="x", linestyle=":", linewidth=0.38, alpha=0.32)
    else:
        ax.set_xlim(*shared_xlim)

    if show_xlabel:
        xlab = "Average bits / element (log scale)" if log_x else "Average bits / element"
        ax.set_xlabel(xlab, fontsize=7.5, labelpad=2.2)
    ax.set_ylabel(ylab, fontsize=7.4, labelpad=2.8)
    ax.set_title(title, fontsize=7.9, fontweight="bold", pad=3.2)
    ax.tick_params(axis="x", labelsize=6.9)
    ax.grid(True, which="major", linestyle=":", linewidth=0.55, alpha=0.55)
    return handles, labels


def _attach_top_legend(
    fig: Any,
    handle_label_lists: list[tuple[list[Any], list[str]]],
    lbl_ovr: dict[str, str],
    ncol: int,
    x_center: float = 0.542,
) -> None:
    by_lbl: dict[str, Any] = {}
    for hs, ls in handle_label_lists:
        for h, l in zip(hs, ls):
            by_lbl.setdefault(l, h)
    ordered_labels: list[str] = []
    for key, def_lbl, *_ in CURVE_STYLES:
        cand = lbl_ovr.get(key, def_lbl)
        if cand in by_lbl and cand not in ordered_labels:
            ordered_labels.append(cand)
    if "1.0σ noise" in by_lbl:
        ordered_labels.append("1.0σ noise")
    merged_handles = [by_lbl[l] for l in ordered_labels]
    if not merged_handles:
        return
    fig.legend(
        merged_handles,
        ordered_labels,
        loc="upper center",
        bbox_to_anchor=(x_center, 0.994),
        ncol=ncol,
        fontsize=6.3,
        frameon=True,
        framealpha=0.92,
        facecolor="#ffffff",
        edgecolor="#d1d5db",
        handlelength=1.8,
        columnspacing=0.90,
        labelspacing=0.24,
        borderpad=0.30,
    )


def render_lossless_bar_pdf(ds: dict[str, Any], out_pdf: Path, *, discrete_only: bool) -> None:
    ll_map = ds["lossless"]
    raw_bpe = dataset_raw_bpe(ds)
    bars: list[tuple[str, float, str, bool]] = []
    for k, disp in LL_DISPLAY_NAMES:
        if k in ll_map and ll_map[k].get("bpe", 0.0) > 0.0:
            bars.append((disp, float(ll_map[k]["bpe"]), LL_BAR_COLORS.get(k, "#6b7280"), k == "lpcodecd"))
    bars.sort(key=lambda t: t[1], reverse=True)

    fig_h = max(1.75, min(2.65, 0.22 * len(bars) + 0.66))
    fig, ax = plt.subplots(figsize=(4.55, fig_h))
    top_y = max(0.84, 1.0 - (0.28 / fig_h))
    bot_y = min(0.24, 0.38 / fig_h)
    fig.subplots_adjust(left=0.225, right=0.978, top=top_y, bottom=bot_y)

    y_pos = list(range(len(bars)))
    vals = [b[1] for b in bars]
    cols = [b[2] for b in bars]
    ax.barh(y_pos, vals, color=cols, height=0.66, alpha=0.92)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([b[0] for b in bars], fontsize=6.9)
    for tick_lbl, b_item in zip(ax.get_yticklabels(), bars):
        if b_item[3]:
            tick_lbl.set_fontweight("bold")

    xmax = max(vals) * 1.48 if vals else 1.0
    ax.set_xlim(0.0, xmax)
    for yp, (_, v, _, is_lpc) in zip(y_pos, bars):
        cr = raw_bpe / v if v > 0.0 else 0.0
        txt = f"{fmt_bpe(v)} b/el ({fmt_ratio_plain(cr)})"
        ax.text(
            v + xmax * 0.016,
            yp,
            txt,
            va="center",
            ha="left",
            fontsize=6.3,
            fontweight="bold" if is_lpc else "normal",
        )

    ax.set_xlabel("Lossless bits / element (compression ratio)", fontsize=7.3, labelpad=2.2)
    title_s = (
        "Lossless Codec Comparison (Discrete / Clock)"
        if discrete_only
        else "Lossless Codec Comparison"
    )
    ax.set_title(title_s, fontsize=7.9, fontweight="bold", pad=3.2)
    ax.tick_params(axis="x", labelsize=6.8)
    ax.grid(True, which="major", linestyle=":", linewidth=0.55, alpha=0.55)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


def render_single_dataset_rd(ds: dict[str, Any], out_pdf: Path, out_ll_pdf: Path) -> None:
    has_lossy = ds["has_lossy"] and bool((ds.get("rd_curves") or {}).get("lpcodecd"))
    if not has_lossy:
        render_lossless_bar_pdf(ds, out_pdf, discrete_only=True)
        return

    render_lossless_bar_pdf(ds, out_ll_pdf, discrete_only=False)

    curves = ds.get("rd_curves") or {}
    sigma_norm = dataset_sigma_norm(ds)
    vq_full = is_fullwidth_vq_dataset(ds)
    sig_var = has_varying_sigmap(ds)
    rel_tag = "Rel. " if ds.get("is_multiplicative") else ""

    if sig_var:
        keys_a = {k for k, *_ in CURVE_STYLES if k not in ("lpcodecd_sigmap", "lpcodecd_sigmap_undith")}
        keys_b = {k for k, *_ in CURVE_STYLES if k not in ("lpcodecd", "lpcodecd_undith")}
        lbl_ovr = {
            "lpcodecd": "LPCodecD (no σ-map, dithered)",
            "lpcodecd_undith": "LPCodecD (no σ-map, undithered)",
            "lpcodecd_sigmap": "LPCodecD (with σ-map, dithered)",
            "lpcodecd_sigmap_undith": "LPCodecD (with σ-map, undithered)",
        }
        panel_specs = [
            (
                keys_a,
                lambda p: (p["rmse"] / sigma_norm) if p.get("rmse") is not None else None,
                "RMSE / σ",
                "(a) Without σ-Map: Uniform Rate vs. Empirical RMSE / σ",
                "rms",
            ),
            (
                keys_b,
                lambda p: p.get("z_rmse"),
                "RMS(E / σ)",
                "(b) With σ-Map: Elementwise Rate vs. Empirical RMS(E / σ)",
                "rms",
            ),
            (
                keys_a,
                lambda p: (p["max_err"] / sigma_norm) if p.get("max_err") is not None else None,
                "max |E| / σ",
                "(c) Without σ-Map: Uniform Rate vs. Empirical max |E| / σ",
                "max",
            ),
            (
                keys_b,
                lambda p: p.get("z_max_err"),
                "max |E / σ|",
                "(d) With σ-Map: Elementwise Rate vs. Empirical max |E / σ|",
                "max",
            ),
        ]
    else:
        keys_single = {k for k, *_ in CURVE_STYLES if k not in ("lpcodecd_sigmap", "lpcodecd_sigmap_undith")}
        lbl_ovr = {}
        panel_specs = [
            (
                keys_single,
                lambda p: (p["rmse"] / sigma_norm) if p.get("rmse") is not None else None,
                f"{rel_tag}RMSE / σ",
                f"(a) Rate vs. Empirical {rel_tag}RMSE / σ",
                "rms",
            ),
            (
                keys_single,
                lambda p: (p["max_err"] / sigma_norm) if p.get("max_err") is not None else None,
                f"{rel_tag}max |E| / σ",
                f"(b) Rate vs. Empirical {rel_tag}max |E| / σ",
                "max",
            ),
        ]

    # Pre-scan clipped trajectories (>= 10^-3 sigma) to determine zoomed shared_xlim and group ymax
    active_xs: list[float] = []
    ymax_by_grp: dict[str, float] = {"rms": 1.0, "max": 1.0}
    for p_keys, p_fn, _yl, _ti, grp in panel_specs:
        for key, *_ in CURVE_STYLES:
            if key not in p_keys:
                continue
            xs_c, ys_c, _ = _extract_clipped_curve(curves.get(key) or [], p_fn, Y_SIGMA_FLOOR)
            active_xs.extend(xs_c)
            if ys_c:
                ymax_by_grp[grp] = max(ymax_by_grp[grp], max(ys_c))

    xmax_zoom = max(active_xs) if active_xs else 8.0
    if vq_full and active_xs:
        xmin_zoom = max(min(active_xs) * 0.80, 1e-4)
        shared_xlim = (xmin_zoom, max(xmin_zoom * 2.0, xmax_zoom * 1.18))
    else:
        shared_xlim = (0.0, max(0.35, xmax_zoom * 1.055))

    active_curve_count = sum(1 for k, *_ in CURVE_STYLES if curves.get(k))
    est_items = active_curve_count + 1
    ncol = 5 if est_items > 8 else 4
    n_leg_rows = max(1, math.ceil(est_items / ncol))
    leg_in = 0.19 * n_leg_rows + 0.14

    if sig_var:
        # 2 x 2 full-width grid for all varying-sigma-map datasets (log_x on VQ datasets)
        plot_h = 3.80
        fig_h = plot_h + leg_in + 0.44
        fig, axes_2d = plt.subplots(2, 2, figsize=(9.25, fig_h))
        fig.subplots_adjust(
            left=0.098,
            right=0.988,
            top=1.0 - (leg_in + 0.10) / fig_h,
            bottom=0.38 / fig_h,
            hspace=0.33,
            wspace=0.25,
        )
        flat_axes = [axes_2d[0, 0], axes_2d[0, 1], axes_2d[1, 0], axes_2d[1, 1]]
        hl_lists = []
        for idx, (ax, (p_keys, p_fn, yl, ti, grp)) in enumerate(zip(flat_axes, panel_specs)):
            hl_lists.append(
                _populate_sigma_log_axis(
                    ax,
                    curves,
                    allowed_rd_keys=p_keys,
                    label_overrides=lbl_ovr,
                    point_dist_fn=p_fn,
                    ylab=yl,
                    title=ti,
                    shared_xlim=shared_xlim,
                    ymax_val=ymax_by_grp[grp],
                    log_x=vq_full,
                    show_xlabel=(idx >= 2),
                )
            )
        _attach_top_legend(fig, hl_lists, lbl_ovr, ncol, x_center=0.544)
    else:
        # 1 x 2 full-width grid for all scalar-sigma continuous datasets (log_x on VQ datasets)
        plot_h = 2.05
        fig_h = plot_h + leg_in + 0.42
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.25, fig_h))
        fig.subplots_adjust(
            left=0.098,
            right=0.988,
            top=1.0 - (leg_in + 0.10) / fig_h,
            bottom=0.38 / fig_h,
            wspace=0.25,
        )
        hl_lists = []
        for ax, (p_keys, p_fn, yl, ti, grp) in zip((ax_a, ax_b), panel_specs):
            hl_lists.append(
                _populate_sigma_log_axis(
                    ax,
                    curves,
                    allowed_rd_keys=p_keys,
                    label_overrides=lbl_ovr,
                    point_dist_fn=p_fn,
                    ylab=yl,
                    title=ti,
                    shared_xlim=shared_xlim,
                    ymax_val=ymax_by_grp[grp],
                    log_x=vq_full,
                    show_xlabel=True,
                )
            )
        _attach_top_legend(fig, hl_lists, lbl_ovr, ncol, x_center=0.544)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


def pick_domain_ll_column(dom_ds: list[dict[str, Any]]) -> tuple[str, str] | None:
    """Choose the primary domain-specific lossless codec column for a domain summary table if applicable."""
    counts = {k: sum(1 for d in dom_ds if k in d["lossless"]) for k in ("flac", "jpeg2k", "jpegls", "png")}
    if counts["flac"] > 0:
        return ("flac", "FLAC")
    if counts["jpeg2k"] >= max(1, len(dom_ds) // 3):
        return ("jpeg2k", "JPEG 2000")
    return None


def main() -> None:
    for dname, entry in pg.DATASET_GUIDANCE.items():
        for field in ("summary", "guidance"):
            digits = re.findall(r"\d+", entry[field])
            if digits:
                raise SystemExit(
                    f"ERROR: Hardcoded digits {digits} found in scripts/producer_guidance.py:{dname}.{field}"
                )

    data = json.loads(RD_JSON.read_text(encoding="utf-8"))
    ds_by_name = {d["name"]: d for d in data["datasets"]}
    if set(ds_by_name.keys()) != set(pg.DATASET_GUIDANCE.keys()):
        missing = set(ds_by_name.keys()) - set(pg.DATASET_GUIDANCE.keys())
        extra = set(pg.DATASET_GUIDANCE.keys()) - set(ds_by_name.keys())
        raise SystemExit(f"Dataset mismatch between JSON and producer_guidance: missing={missing}, extra={extra}")

    if not PAPER_SAMPLES_LINK.exists():
        os.symlink("../docs/images/samples", PAPER_SAMPLES_LINK)

    OUT_RD_DIR.mkdir(parents=True, exist_ok=True)
    for ds in data["datasets"]:
        nm = ds["name"]
        sample_png = ROOT / "docs" / "images" / "samples" / f"{nm}.png"
        if not sample_png.is_file():
            raise SystemExit(f"Missing sample diagnostic image: {sample_png}")
        ll_pdf = OUT_RD_DIR / f"{nm}_ll.pdf"
        if ll_pdf.exists():
            ll_pdf.unlink()
        render_single_dataset_rd(ds, OUT_RD_DIR / f"{nm}.pdf", ll_pdf)
    print(f"Rendered {len(data['datasets'])} per-dataset RD & lossless bar plots in {OUT_RD_DIR}")

    by_domain: dict[str, list[dict[str, Any]]] = {}
    for d in data["datasets"]:
        by_domain.setdefault(d["domain"], []).append(d)
    for dom_list in by_domain.values():
        dom_list.sort(key=lambda x: (len(x["shape"]), x["name"]))

    gv_d = data.get("global_vol_lpcodecd_ratios", [0, 0, 0, 0, 0])
    gv_u = data.get("global_vol_lpcodecd_undith_ratios", [0, 0, 0, 0, 0])

    lines: list[str] = [
        "% AUTOGENERATED BY scripts/render_paper_appendix.py -- DO NOT EDIT NUMERICAL VALUES MANUALLY.",
        "% Regenerate from docs/experiments/corpus_appendix_rd.json + scripts/producer_guidance.py.",
        "\\appendix",
        "\\section{Per-Dataset Visual Profiles, Rate--Distortion Curves, and Producer Guidance}\\label{sec:appendix-corpus}",
        "",
        f"This appendix documents all {data['num_datasets']} arrays in the ten-domain open development corpus (Sections~\\ref{{sec:app-dom-eo}}--\\allowbreak\\ref{{sec:app-dom-embeddings}}). All codecs are benchmarked at their neutral out-of-the-box default effort presets (\\texttt{{LPCodecD}} \\codeid{{Effort::Default}}, \\texttt{{Pcodec}} level~8, \\texttt{{Zstd}}/\\texttt{{Blosc+Zstd}} level~3, and library-default \\texttt{{OpenZL}}, \\texttt{{GeoZL}}, \\texttt{{LERC}}, \\texttt{{ZFP}}, and \\texttt{{SPERR}}). Each domain section opens with an autogenerated numerical summary table and then interleaves a dedicated, self-contained profile for every dataset combining: (1)~its three-panel visual diagnostic banner (representative spatial/spectral/waveform views, uncertainty or zoom slice, value histogram, and per-axis lag-1 neighbor correlations); (2)~for all $69$ continuous datasets, $\\sigma$-normalized logarithmic rate--distortion and worst-case error charts ($\\mathrm{{RMSE}}/\\sigma$ and $\\max |E|/\\sigma$, floored at $10^{{-3}}\\sigma$ so both the near-$\\sigma$ noise band and near-zero bitrates are zoomed without sub-thousandth-$\\sigma$ clutter) comparing subtractively dithered and undithered \\texttt{{LPCodecD}} against general scientific array codecs, domain-specific codecs (\\texttt{{JPEG~2000}}, \\texttt{{JPEG-LS}}, \\texttt{{PNG}}), and self-contained per-chunk vector quantizers extended into the sub-$0.1$-bit regime (\\texttt{{FAISS}} \\texttt{{ResidualQuantizer}} and \\texttt{{ProductQuantizer}}~\\cite{{douze2025faiss,jegou2011pq,babenko2014aq}}, plus \\texttt{{Tessera-VQ}}~\\cite{{samar2026tesseravq}} on geospatial foundation-model embeddings, counting exact codebook bytes inside each chunk on a logarithmic rate axis)---with four-panel comparisons adding elementwise $\\mathrm{{RMS}}(E/\\sigma)$ and $\\max |E/\\sigma|$ on all $29$ datasets carrying a spatially, spectrally, or channel-varying companion uncertainty map $\\sigma_i$ (the $30$th companion file, \\codeid{{argo\\_socean\\_temp\\_2d}}, carries a uniform $0.002\\,^\\circ\\text{{C}}$ quality-controlled error across all valid samples); (3)~a dedicated horizontal lossless codec comparison bar chart (showing both lossless bits per element and lossless compression ratio across \\texttt{{LPCodecD}}, \\texttt{{FLAC}}, \\texttt{{OpenZL}}, \\texttt{{GeoZL}}, \\texttt{{Pcodec}}, \\texttt{{JPEG~2000}}, \\texttt{{JPEG-LS}}, \\texttt{{PNG}}, \\texttt{{LERC}}, \\texttt{{ZFP}}, and \\texttt{{Blosc+Zstd}}); and (4)~source and license attribution plus holistic archive design guidance for data producers. Across all $77$ arrays weighted by thirteen worldwide scientific archive strata, formally verified \\texttt{{LPCodecD}} achieves ${gv_d[0]:.2f}\\times$ lossless storage compression, ${gv_d[1]:.2f}\\times$ dithered (${gv_u[1]:.2f}\\times$ undithered) at $\\pm 0.25\\sigma$, ${gv_d[2]:.2f}\\times$ (${gv_u[2]:.2f}\\times$) at $\\pm 0.50\\sigma$, ${gv_d[3]:.2f}\\times$ (${gv_u[3]:.2f}\\times$) at $\\pm 1.00\\sigma$, and ${gv_d[4]:.2f}\\times$ (${gv_u[4]:.2f}\\times$) at the vector-quantization cross-over (\\texttt{{VQ-Xovr}}).",
        "",
        "\\paragraph{Reading $\\sigma$-normalized error curves, lossless bars, and upstream archive structure.}",
        "Six recurring physical and archive-design effects shape individual $\\mathrm{RMSE}/\\sigma$ curves, $\\max |E|/\\sigma$ curves, and lossless bar charts across the profiles below: (i)~\\emph{bounded pointwise error vs.\\ unbounded transform and vector-quantization spikes}: subtractively dithered and undithered \\texttt{LPCodecD} hold $\\max |E| \\approx \\sqrt{3}\\,\\mathrm{RMSE}$ ($\\max |E/\\sigma| \\le \\tau_i/\\sigma_i$) strictly across every sample, whereas vector quantizers (\\texttt{FAISS RQ}, \\texttt{FAISS PQ}, \\texttt{Tessera-VQ}) and block/wavelet codecs without pointwise clipping (\\texttt{JPEG~2000} irreversible, \\texttt{ZFP} at coarse tolerances) can achieve low average $\\mathrm{RMSE}/\\sigma$ near $0$ bits per element while suffering $5\\times\\text{--}30\\times$ larger $\\max |E|/\\sigma$ on rare anomalies or sharp edges; (ii)~\\emph{native-grid lossless capping} (\\codeid{lossy\\_is\\_exact}): whenever a requested tolerance lies below IEEE~754 rounding spacing or finer than an archive's pre-existing quantization grid (such as bit-rounded \\texttt{cmip6\\_ocean\\_thetao\\_bitround\\_4d} or $0.01\\,\\text{K}$-scaled \\texttt{era5\\_sst\\_3d}), \\texttt{LPCodecD} automatically emits its smaller lossless payload; (iii)~\\emph{pre-existing archive quantization knees}: variables packed upstream onto binary or decimal grids---such as \\texttt{era5\\_mslp\\_3d} on a $1/128\\,\\text{Pa}$ grid---show a step-alignment inflection near $4\\text{--}8\\times$ the archive grid spacing; (iv)~\\emph{steep 1D slopes and sub-bit dither scaling}: on noiseless orbital trajectories such as \\texttt{jason3\\_altitude\\_1d}, lossless second-order differencing already reaches $2.45$ bits per sample so lossy steps activate only above $\\pm 16\\,\\text{mm}$, while below $\\approx 1$ bit per element undithered rounding shrinks quiet regions to $0$ ($100\\%$ attenuation bias) whereas unbiased subtractive dithering preserves $\\mathbb{E}[\\hat{X}_i \\mid X_i] = X_i$ with variance $\\Delta^2/12$; (v)~\\emph{partial $\\sigma$-maps across mixed surfaces}: on \\texttt{jason3\\_range\\_ocean\\_1d}, $24.3\\%$ of valid returns cross land or sea ice ($\\sigma_i = \\mathrm{NaN}$), which \\texttt{nan\\_sigma\\_policy = \"lossless\"} preserves bit-for-bit in the $\\sigma$-map panels while scoring $\\mathrm{RMS}(E/\\sigma)$ and $\\max |E/\\sigma|$ over valid ocean returns; and (vi)~\\emph{upstream lookup tables, per-gate gains, and multiplexed clocks in lossless mode}: on the few arrays where dictionary/token matching (\\texttt{OpenZL}) or multi-bin quantile coding (\\texttt{Pcodec}) leads losslessly by $\\ge 10\\%$, upstream processing expanded low-bit-depth discrete values onto irregular grids that leave empty gap bits between rungs---including non-linear rainfall lookup codes (\\texttt{goes18\\_abi\\_rrqpe\\_3d}, $1{,}720$ active \\texttt{uint16} values), rescaled thirteen-bit photomultiplier counts (\\texttt{cells3d\\_confocal\\_4d}, $8{,}563$ \\texttt{uint16} levels), per-range-gate fractional passband multipliers (\\texttt{jason3\\_waveforms\\_2d}, $\\approx 1002\\text{--}1045\\times$ across $104$ gates), discrete polar magnitude/phase converted to Cartesian \\texttt{complex64} (\\texttt{openneuro\\_mri\\_t2star\\_complex\\_3d}), and three sensor stations interleaved into one timestamp column (\\texttt{pco\\_airq\\_kafkats\\_1d}, \\texttt{pco\\_airq\\_timestamp\\_1d})---all of which vanish at zero per-chunk header cost when producers store raw detector/retrieval counts with Zarr or Climate-and-Forecast metadata and split multiplexed event streams by sensor.",
        "",
    ]

    for _dom_idx, (dom_key, dom_title, dom_intro) in enumerate(pg.DOMAIN_ORDER, start=1):
        dom_ds = by_domain[dom_key]
        dom_col = pick_domain_ll_column(dom_ds)
        has_dom_col = dom_col is not None
        col_spec = "@{}llrrrrrcccc@{}" if has_dom_col else "@{}llrrrrcccc@{}"
        ll_span = 5 if has_dom_col else 4
        lossy_start = 3 + ll_span
        lossy_end = lossy_start + 3
        dom_hdr = f" & \\textbf{{{dom_col[1]}}}" if dom_col else ""

        lines.extend([
            f"\\subsection{{{tex_escape(dom_title)} ({len(dom_ds)} Datasets)}}\\label{{sec:app-dom-{dom_key}}}",
            "",
            f"{tex_escape(dom_intro)} Table~\\ref{{tab:app-dom-{dom_key}}} summarizes lossless bits per element across \\texttt{{LPCodecD}} and external codecs alongside \\texttt{{LPCodecD}}'s calibrated bounded-error compression ratios (dithered / undithered) across the domain, followed by per-dataset visual profiles, $\\sigma$-normalized rate--error curves, lossless codec bar charts, and holistic producer guidance.",
            "",
            "\\begin{table}[htbp]",
            "\\centering",
            f"\\caption{{Autogenerated lossless bits per element and calibrated \\texttt{{LPCodecD}} lossy compression ratios (dithered / undithered) for {tex_escape(dom_title)} ({len(dom_ds)} datasets).}}\\label{{tab:app-dom-{dom_key}}}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{2.4pt}",
            "\\renewcommand{\\arraystretch}{1.07}",
            f"\\sbox0{{\\begin{{tabular}}{{{col_spec}}}",
            "\\toprule",
            f" & & \\multicolumn{{{ll_span}}}{{c}}{{\\textbf{{Lossless (bits / element)}}}} & \\multicolumn{{4}}{{c}}{{\\textbf{{LPCodecD Lossy Compression Ratio (Dithered / Undithered)}}}} \\\\",
            f"\\cmidrule(lr){{3-{2 + ll_span}}}\\cmidrule(l){{{lossy_start}-{lossy_end}}}",
            f"\\textbf{{Dataset}} & \\textbf{{Type \\& Shape}} & \\textbf{{LPCodecD}}{dom_hdr} & \\textbf{{OpenZL/GeoZL}} & \\textbf{{Pcodec}} & \\textbf{{Blosc+Zstd}} & \\textbf{{$\\pm 0.25\\sigma$}} & \\textbf{{$\\pm 0.50\\sigma$}} & \\textbf{{$\\pm 1.00\\sigma$}} & \\textbf{{VQ Cross-Over}} \\\\",
            "\\midrule",
        ])

        for ds in dom_ds:
            nm = ds["name"]
            ll = ds["lossless"]
            d_bpe = ll.get("lpcodecd", {}).get("bpe")
            ozl_candidates = [ll[k]["bpe"] for k in ("openzl", "geozl") if k in ll and ll[k]["bpe"] > 0.0]
            ozl_bpe = min(ozl_candidates) if ozl_candidates else None
            pco_bpe = ll.get("pco8", {}).get("bpe")
            bsh_bpe = ll.get("bshuf_zstd3", {}).get("bpe")
            dom_cell = f" & {fmt_bpe(ll.get(dom_col[0], {}).get('bpe'))}" if dom_col else ""

            d_rat = ds["tolerance_tiers"].get("lpcodecd_ratios") or []
            u_rat = ds["tolerance_tiers"].get("lpcodecd_undith_ratios") or []
            if not ds["has_lossy"] or len(d_rat) < 5:
                r025, r050, r100, rvq = "\\emph{lossless}", "\\emph{only}", "---", "---"
            else:
                r025 = fmt_ratio_pair(d_rat[1], u_rat[1] if len(u_rat) >= 5 else None)
                r050 = fmt_ratio_pair(d_rat[2], u_rat[2] if len(u_rat) >= 5 else None)
                r100 = fmt_ratio_pair(d_rat[3], u_rat[3] if len(u_rat) >= 5 else None)
                rvq = fmt_ratio_pair(d_rat[4], u_rat[4] if len(u_rat) >= 5 else None)

            dtype_tex = SHORT_DTYPE.get(ds["dtype"], tex_escape(ds["dtype"]))
            shape_tex = fmt_shape(ds["shape"])
            lines.append(
                f"\\codeid{{{tex_codeid_arg(nm)}}} & \\texttt{{{dtype_tex}}} {shape_tex} & "
                f"\\textbf{{{fmt_bpe(d_bpe)}}}{dom_cell} & {fmt_bpe(ozl_bpe)} & {fmt_bpe(pco_bpe)} & {fmt_bpe(bsh_bpe)} & "
                f"{r025} & {r050} & {r100} & {rvq} \\\\"
            )

        lines.extend([
            "\\bottomrule",
            "\\end{tabular}}",
            "\\ifdim\\wd0>\\textwidth\\resizebox{\\textwidth}{!}{\\usebox0}\\else\\usebox0\\fi",
            "\\end{table}",
            "",
        ])

        for ds in dom_ds:
            nm = ds["name"]
            g = pg.DATASET_GUIDANCE[nm]
            ll = ds["lossless"]
            raw_bpe = dataset_raw_bpe(ds)
            raw_mb = ds["raw_bytes"] / 1_000_000.0
            mb_str = f"{raw_mb:.2f}\\,\\text{{MB}}" if raw_mb >= 0.1 else f"{ds['raw_bytes'] / 1000.0:.0f}\\,\\text{{KB}}"
            axes_str = ", ".join(tex_escape(str(a)) for a in ds.get("axes", []))
            axes_part = f" ({axes_str})" if axes_str else ""

            ll_parts: list[str] = []
            shown_ll = [ll[k]["bpe"] for k, _ in LL_DISPLAY_NAMES if k in ll and ll[k].get("bpe", 0.0) > 0.0]
            best_ll = min(shown_ll, default=0.0)
            for lkey, ldisp in LL_DISPLAY_NAMES:
                if lkey in ll and ll[lkey]["bpe"] > 0.0:
                    bv = float(ll[lkey]["bpe"])
                    b_s = fmt_bpe(bv)
                    cr_s = fmt_ratio(raw_bpe / bv)
                    if bv <= best_ll * 1.002:
                        ll_parts.append(f"{ldisp}~\\textbf{{{b_s}}} (\\textbf{{{cr_s}}})")
                    else:
                        ll_parts.append(f"{ldisp}~{b_s} ({cr_s})")

            d_rat = ds["tolerance_tiers"].get("lpcodecd_ratios") or []
            u_rat = ds["tolerance_tiers"].get("lpcodecd_undith_ratios") or []
            has_lossy = ds["has_lossy"] and bool((ds.get("rd_curves") or {}).get("lpcodecd"))
            if has_lossy and len(d_rat) >= 5:
                u1 = u_rat[1] if len(u_rat) >= 5 else None
                u2 = u_rat[2] if len(u_rat) >= 5 else None
                u3 = u_rat[3] if len(u_rat) >= 5 else None
                u4 = u_rat[4] if len(u_rat) >= 5 else None
                tier_line = (
                    f"\\textbf{{LPCodecD calibrated lossy compression ratio (dithered / undithered):}} "
                    f"$\\pm 0.25\\sigma$: \\textbf{{{fmt_ratio_pair(d_rat[1], u1)}}}; "
                    f"$\\pm 0.50\\sigma$: \\textbf{{{fmt_ratio_pair(d_rat[2], u2)}}}; "
                    f"$\\pm 1.00\\sigma$: \\textbf{{{fmt_ratio_pair(d_rat[3], u3)}}}; "
                    f"VQ cross-over: \\textbf{{{fmt_ratio_pair(d_rat[4], u4)}}}."
                )
            else:
                tier_line = "\\textbf{Operating regime:} Strictly lossless discrete classification, segmentation, or clock series."

            src_raw = str(ds.get("source_name") or "").strip()
            lic_raw = str(ds.get("license") or "").strip()
            mod_note = ""
            if any(tok in lic_raw for tok in ("CC BY", "Copernicus")) and "modified" not in lic_raw.lower() and "derived" not in lic_raw.lower():
                mod_note = "; spatial/temporal subset"
            credit_line = (
                f"\\textbf{{Source \\& license:}} {tex_format_provenance(src_raw)} "
                f"({tex_format_provenance(lic_raw)}{mod_note})."
            )

            if has_lossy:
                lines.extend([
                    "\\noindent\\begin{minipage}{\\textwidth}",
                    "\\vspace{3pt}",
                    f"\\phantomsection\\label{{app:ds:{nm}}}\\textbf{{\\small \\codeid{{{tex_codeid_arg(nm)}}}}} "
                    f"\\hfill {{\\scriptsize \\texttt{{{tex_escape(ds['dtype'])}}} {fmt_shape(ds['shape'])}{axes_part} $\\cdot$ ${mb_str}$}}\\par",
                    "\\vspace{1.5pt}\\hrule height 0.4pt\\vspace{3pt}",
                    f"{{\\centering\\includegraphics[width=0.99\\textwidth]{{samples/{nm}.png}}\\par}}",
                    "\\vspace{2pt}",
                    f"{{\\centering\\includegraphics[width=0.99\\textwidth]{{appendix_rd/{nm}.pdf}}\\par}}",
                    "\\end{minipage}\\par\\nopagebreak[3]\\vspace{2.5pt}",
                    "\\noindent\\begin{minipage}{\\textwidth}",
                    "\\begin{minipage}[t]{0.455\\textwidth}",
                    "\\vspace{0pt}",
                    f"\\includegraphics[width=\\linewidth]{{appendix_rd/{nm}_ll.pdf}}",
                    "\\end{minipage}\\hfill",
                    "\\begin{minipage}[t]{0.525\\textwidth}",
                    "\\vspace{1pt}\\scriptsize\\raggedright\\setlength{\\parskip}{2.0pt}",
                    f"\\emph{{{tex_escape(g['summary'])}}} {credit_line}\\par",
                    f"\\textbf{{Lossless bits/el (ratio):}} {', '.join(ll_parts)}.\\par",
                    f"{tier_line}\\par",
                    f"\\textbf{{Producer guidance:}} {tex_escape(g['guidance'])}\\par",
                    "\\end{minipage}",
                    "\\vspace{4pt}",
                    "\\end{minipage}\\par\\medskip",
                    "",
                ])
            else:
                lines.extend([
                    "\\noindent\\begin{minipage}{\\textwidth}",
                    "\\vspace{3pt}",
                    f"\\phantomsection\\label{{app:ds:{nm}}}\\textbf{{\\small \\codeid{{{tex_codeid_arg(nm)}}}}} "
                    f"\\hfill {{\\scriptsize \\texttt{{{tex_escape(ds['dtype'])}}} {fmt_shape(ds['shape'])}{axes_part} $\\cdot$ ${mb_str}$}}\\par",
                    "\\vspace{1.5pt}\\hrule height 0.4pt\\vspace{3pt}",
                    f"{{\\centering\\includegraphics[width=0.99\\textwidth]{{samples/{nm}.png}}\\par}}",
                    "\\vspace{2pt}",
                    "\\begin{minipage}[t]{0.465\\textwidth}",
                    "\\vspace{0pt}",
                    f"\\includegraphics[width=\\linewidth]{{appendix_rd/{nm}.pdf}}",
                    "\\end{minipage}\\hfill",
                    "\\begin{minipage}[t]{0.515\\textwidth}",
                    "\\vspace{1pt}\\scriptsize\\raggedright\\setlength{\\parskip}{2.2pt}",
                    f"\\emph{{{tex_escape(g['summary'])}}} {credit_line}\\par",
                    f"\\textbf{{Lossless bits/el (ratio):}} {', '.join(ll_parts)}.\\par",
                    f"{tier_line}\\par",
                    f"\\textbf{{Producer guidance:}} {tex_escape(g['guidance'])}\\par",
                    "\\end{minipage}",
                    "\\vspace{4pt}",
                    "\\end{minipage}\\par\\medskip",
                    "",
                ])

    OUT_TEX.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote autogenerated appendix LaTeX ({len(lines)} lines) to {OUT_TEX}")


if __name__ == "__main__":
    main()
