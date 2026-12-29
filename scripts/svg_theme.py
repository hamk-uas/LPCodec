#!/usr/bin/env python3
"""Shared Matplotlib helper to export light and GitHub-aligned dark PNG/SVG figures."""

from __future__ import annotations

from pathlib import Path
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt


def _luminance(color) -> float | None:
    try:
        r, g, b, a = mcolors.to_rgba(color)
    except Exception:
        return None
    if a == 0.0:
        return None
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _hex_lower(color) -> str:
    try:
        return mcolors.to_hex(color, keep_alpha=False).lower()
    except Exception:
        return ""


def _map_series_or_text_color(color, *, is_text: bool = False):
    hx = _hex_lower(color)
    if hx in ("#0b6e4f", "#065f46", "#047857", "#064e3b", "#15803d", "#059669"):
        return "#34d399" if is_text else "#10b981"
    if hx == "#10b981":
        return "#34d399" if is_text else "#10b981"
    if hx in ("#14b8a6", "#0f766e"):
        return "#2dd4bf" if is_text else "#14b8a6"
    if hx in ("#18324a", "#1e3a8a", "#1d4ed8", "#1f5aa6", "#1e40af", "#2563eb"):
        return "#60a5fa" if is_text else "#3b82f6"
    if hx == "#0284c7":
        return "#38bdf8" if is_text else "#0284c7"
    if hx in ("#6b21a8", "#6d28d9", "#7e22ce", "#3730a3", "#4338ca", "#9333ea", "#a855f7"):
        return "#c084fc" if is_text else "#a855f7"
    if hx in ("#c026d3", "#a21caf", "#d946ef"):
        return "#e879f9" if is_text else "#d946ef"
    if hx == "#ea580c":
        return "#fb923c" if is_text else "#fb923c"
    if hx in ("#9a3412", "#92400e", "#b45309", "#c2410c", "#a64d00", "#f59e0b"):
        return "#fbbf24" if is_text else "#f59e0b"
    if hx in ("#7c2d12", "#8c2d19", "#991b1b", "#b91c1c"):
        return "#f87171" if is_text else "#ef4444"
    if hx == "#e11d48":
        return "#fb7185" if is_text else "#f43f5e"
    lum = _luminance(color)
    if lum is None:
        return color
    if is_text:
        if lum < 0.24:
            return "#e6edf3"
        if lum < 0.45:
            return "#cbd5e1"
        if lum < 0.58:
            return "#9ca3af"
        return color
    if lum < 0.16:
        return "#cbd5e1"
    return color


def _restyle_legend(leg) -> None:
    if leg is None:
        return
    frame = leg.get_frame()
    if frame is not None:
        frame.set_facecolor("#161b22")
        frame.set_edgecolor("#30363d")
        frame.set_alpha(0.94)
    for txt in leg.get_texts():
        txt.set_color(_map_series_or_text_color(txt.get_color(), is_text=True))
    for h in getattr(leg, "legend_handles", []):
        if h is None:
            continue
        if hasattr(h, "get_facecolor") and hasattr(h, "set_facecolor"):
            try:
                fc = h.get_facecolor()
                if len(fc) and not hasattr(fc[0], "__len__"):
                    if _hex_lower(fc) == "#ffffff":
                        h.set_facecolor("#161b22")
                    else:
                        h.set_facecolor(_map_series_or_text_color(fc))
            except Exception:
                pass
        if hasattr(h, "get_color") and hasattr(h, "set_color"):
            try:
                h.set_color(_map_series_or_text_color(h.get_color()))
            except Exception:
                pass
        if hasattr(h, "get_markerfacecolor") and hasattr(h, "set_markerfacecolor"):
            try:
                mfc = _hex_lower(h.get_markerfacecolor())
                if mfc == "#ffffff":
                    h.set_markerfacecolor("#161b22")
                elif mfc not in ("", "none"):
                    h.set_markerfacecolor(_map_series_or_text_color(h.get_markerfacecolor(), is_text=False))
            except Exception:
                pass
        if hasattr(h, "get_markeredgecolor") and hasattr(h, "set_markeredgecolor"):
            try:
                mec = _hex_lower(h.get_markeredgecolor())
                if mec == "#ffffff":
                    h.set_markeredgecolor("#0d1117")
                elif mec not in ("", "none"):
                    h.set_markeredgecolor(_map_series_or_text_color(h.get_markeredgecolor(), is_text=False))
            except Exception:
                pass


def apply_dark_theme(fig: plt.Figure, *, dark_bad_color: str | None = None) -> None:
    """Mutate an active Matplotlib figure in-place to GitHub-aligned dark theme (#0d1117 / #161b22)."""
    fig.patch.set_facecolor("#0d1117")
    for txt in fig.texts:
        txt.set_color(_map_series_or_text_color(txt.get_color(), is_text=True))
        bb = txt.get_bbox_patch()
        if bb is not None:
            lum = _luminance(bb.get_facecolor())
            if lum is not None and lum > 0.75:
                bb.set_facecolor("#1f2937")
                bb.set_edgecolor("#3b434f")

    def _iter_all_axes(axes_list):
        for a in axes_list:
            yield a
            children = getattr(a, "child_axes", None)
            if children:
                yield from _iter_all_axes(children)

    for ax in _iter_all_axes(fig.axes):
        has_img = len(ax.images) > 0
        ax.set_facecolor("#0d1117" if has_img or not ax.axison else "#161b22")

        if dark_bad_color is not None and has_img:
            for im in ax.images:
                try:
                    cm = im.get_cmap().copy()
                    cm.set_bad(color=dark_bad_color)
                    im.set_cmap(cm)
                except Exception:
                    pass

        for sp in ax.spines.values():
            if sp.get_visible():
                sp.set_edgecolor("#3b434f")
        ax.tick_params(axis="both", which="both", colors="#cbd5e1", labelcolor="#cbd5e1")
        for item in (ax.title, ax.xaxis.label, ax.yaxis.label):
            item.set_color(_map_series_or_text_color(item.get_color(), is_text=True))
        for gl in ax.xaxis.get_gridlines() + ax.yaxis.get_gridlines():
            gl.set_color("#30363d")
            gl.set_alpha(0.65)

        for line in ax.lines:
            lc_hex = _hex_lower(line.get_color())
            if lc_hex == "#ffffff":
                line.set_color("#0d1117")
            elif lc_hex == "#000000":
                line.set_color("#f8fafc")
            else:
                line.set_color(_map_series_or_text_color(line.get_color(), is_text=False))
            mfc_hex = _hex_lower(line.get_markerfacecolor())
            if mfc_hex == "#ffffff":
                line.set_markerfacecolor("#161b22")
            elif mfc_hex not in ("", "none"):
                line.set_markerfacecolor(_map_series_or_text_color(line.get_markerfacecolor(), is_text=False))
            mec = _hex_lower(line.get_markeredgecolor())
            if mec == "#ffffff":
                line.set_markeredgecolor("#0d1117")
            elif mec not in ("", "none"):
                line.set_markeredgecolor(_map_series_or_text_color(line.get_markeredgecolor()))

        for patch in ax.patches:
            fc = patch.get_facecolor()
            lum = _luminance(fc)
            hx = _hex_lower(fc)
            if hx in ("#0b6e4f", "#065f46", "#047857"):
                patch.set_facecolor("#10b981")
            elif lum is not None and lum > 0.86:
                r, g, b, a = mcolors.to_rgba(fc)
                if r > b + 0.06:
                    patch.set_facecolor((0.23, 0.17, 0.08, min(a, 0.55)))
                else:
                    patch.set_facecolor((0.13, 0.17, 0.24, min(a, 0.65)))
            ec = patch.get_edgecolor()
            ec_lum = _luminance(ec)
            if _hex_lower(ec) == "#ffffff":
                patch.set_edgecolor("#0d1117")
            elif ec_lum is not None and ec_lum < 0.28:
                patch.set_edgecolor("#94a3b8")

        for coll in ax.collections:
            try:
                fcs = coll.get_facecolors()
                if len(fcs) == 1:
                    fhx = _hex_lower(fcs[0])
                    if fhx == "#ffffff":
                        coll.set_facecolor("#161b22")
                    elif fhx in ("#0b6e4f", "#065f46", "#047857", "#18324a", "#1e3a8a", "#7c2d12", "#8c2d19"):
                        coll.set_facecolor(_map_series_or_text_color(fcs[0], is_text=False))
                ecs = coll.get_edgecolors()
                if len(ecs) == 1:
                    if _hex_lower(ecs[0]) == "#ffffff":
                        coll.set_edgecolor("#0d1117")
                    elif (_luminance(ecs[0]) or 1.0) < 0.25:
                        coll.set_edgecolor("#cbd5e1")
            except Exception:
                pass

        for txt in ax.texts:
            txt.set_color(_map_series_or_text_color(txt.get_color(), is_text=True))
            bb = txt.get_bbox_patch()
            if bb is not None:
                lum = _luminance(bb.get_facecolor())
                if lum is not None and lum > 0.72:
                    bb.set_facecolor("#1f2937")
                    bb.set_edgecolor("#3b434f")
            arrow = getattr(txt, "arrow_patch", None)
            if arrow is not None:
                arrow.set_edgecolor(_map_series_or_text_color(arrow.get_edgecolor(), is_text=True))
                if (_luminance(arrow.get_facecolor()) or 1.0) < 0.25:
                    arrow.set_facecolor("#cbd5e1")

        _restyle_legend(ax.get_legend())

    for leg in getattr(fig, "legends", []):
        _restyle_legend(leg)


def save_dark_png(
    fig: plt.Figure,
    base_path: Path,
    *,
    dpi: int = 180,
    dark_bad_color: str | None = None,
    bbox_inches: str | None = "tight",
) -> Path:
    """Apply dark theme in-place and save `<stem>-dark.png`."""
    png_dark = base_path.with_name(f"{base_path.stem}-dark.png")
    png_dark.parent.mkdir(parents=True, exist_ok=True)
    apply_dark_theme(fig, dark_bad_color=dark_bad_color)
    save_kw = {"dpi": dpi, "facecolor": "#0d1117"}
    if bbox_inches is not None:
        save_kw["bbox_inches"] = bbox_inches
    fig.savefig(png_dark, **save_kw)
    return png_dark


def save_light_and_dark_png(
    fig: plt.Figure,
    base_path: Path,
    *,
    dpi: int = 180,
    dark_bad_color: str | None = None,
    bbox_inches: str | None = "tight",
    emit_svg: bool = True,
) -> tuple[Path, Path]:
    """Save `<stem>.png` (light), `<stem>-dark.png` (dark), and optionally `<stem>.svg` / `<stem>-dark.svg`."""
    png_light = base_path.with_suffix(".png")
    png_dark = base_path.with_name(f"{base_path.stem}-dark.png")
    png_light.parent.mkdir(parents=True, exist_ok=True)
    save_kw = {"dpi": dpi, "facecolor": "#ffffff"}
    if bbox_inches is not None:
        save_kw["bbox_inches"] = bbox_inches
    fig.savefig(png_light, **save_kw)

    prev_fonttype = plt.rcParams.get("svg.fonttype", "path")
    if emit_svg:
        plt.rcParams["svg.fonttype"] = "path"
    try:
        if emit_svg:
            svg_light = base_path.with_suffix(".svg")
            fig.savefig(svg_light, format="svg", facecolor="#ffffff", bbox_inches="tight")
        apply_dark_theme(fig, dark_bad_color=dark_bad_color)
        dark_kw = {"dpi": dpi, "facecolor": "#0d1117"}
        if bbox_inches is not None:
            dark_kw["bbox_inches"] = bbox_inches
        fig.savefig(png_dark, **dark_kw)
        if emit_svg:
            svg_dark = base_path.with_name(f"{base_path.stem}-dark.svg")
            fig.savefig(svg_dark, format="svg", facecolor="#0d1117", bbox_inches="tight")
    finally:
        if emit_svg:
            plt.rcParams["svg.fonttype"] = prev_fonttype
    return png_light, png_dark


def save_light_and_dark_svg(
    fig: plt.Figure,
    base_path: Path,
    *,
    dpi: int = 180,
    save_dark_png_too: bool = True,
) -> tuple[Path, Path]:
    """Save `<stem>.svg` (light), `<stem>-dark.svg` (dark), and optionally `<stem>-dark.png` (dark).

    Call this *after* any light `.png` / `.pdf` saves and *before* `plt.close(fig)`, as dark restyling mutates `fig`.
    """
    svg_light = base_path.with_suffix(".svg")
    svg_dark = base_path.with_name(f"{base_path.stem}-dark.svg")
    svg_light.parent.mkdir(parents=True, exist_ok=True)

    prev_fonttype = plt.rcParams.get("svg.fonttype", "path")
    plt.rcParams["svg.fonttype"] = "path"
    try:
        fig.savefig(svg_light, format="svg", facecolor="#ffffff", bbox_inches="tight")
        apply_dark_theme(fig)
        fig.savefig(svg_dark, format="svg", facecolor="#0d1117", bbox_inches="tight")
        if save_dark_png_too:
            png_dark = base_path.with_name(f"{base_path.stem}-dark.png")
            fig.savefig(png_dark, dpi=dpi, facecolor="#0d1117", bbox_inches="tight")
    finally:
        plt.rcParams["svg.fonttype"] = prev_fonttype

    return svg_light, svg_dark


def picture_markdown(rel_path: str, alt: str) -> str:
    """Return the simplest standard Markdown image embed."""
    return f"![{alt}]({rel_path})"
