#!/usr/bin/env python3
"""Shared Matplotlib helper to export paired light (.svg) and dark (-dark.svg) vector figures."""

from __future__ import annotations

from pathlib import Path
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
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
    if hx in ("#0b6e4f", "#065f46", "#047857"):
        return "#34d399" if is_text else "#10b981"
    if hx in ("#18324a", "#1e3a8a", "#1d4ed8", "#1f5aa6"):
        return "#60a5fa"
    if hx in ("#7c2d12", "#8c2d19", "#991b1b"):
        return "#f87171"
    lum = _luminance(color)
    if lum is None:
        return color
    if is_text:
        if lum < 0.30:
            return "#e6edf3"
        if lum < 0.50:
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
        txt.set_color("#e6edf3")
    for h in getattr(leg, "legend_handles", []):
        if h is None:
            continue
        if hasattr(h, "get_facecolor") and hasattr(h, "set_facecolor"):
            try:
                fc = h.get_facecolor()
                if len(fc) and not hasattr(fc[0], "__len__"):
                    h.set_facecolor(_map_series_or_text_color(fc))
            except Exception:
                pass
        if hasattr(h, "get_color") and hasattr(h, "set_color"):
            try:
                h.set_color(_map_series_or_text_color(h.get_color()))
            except Exception:
                pass


def save_light_and_dark_svg(fig: plt.Figure, base_path: Path) -> tuple[Path, Path]:
    """Save `<stem>.svg` (light mode) and `<stem>-dark.svg` (dark mode) from an active Matplotlib figure.

    Call this *after* any `.png` / `.pdf` saves and *before* `plt.close(fig)`, as dark restyling mutates `fig`.
    """
    svg_light = base_path.with_suffix(".svg")
    svg_dark = base_path.with_name(f"{base_path.stem}-dark.svg")
    svg_light.parent.mkdir(parents=True, exist_ok=True)

    prev_fonttype = plt.rcParams.get("svg.fonttype", "path")
    plt.rcParams["svg.fonttype"] = "path"
    try:
        fig.savefig(svg_light, format="svg", facecolor="#ffffff", bbox_inches="tight")

        # Mutate figure to GitHub-aligned dark theme (#0d1117 / #161b22)
        fig.patch.set_facecolor("#0d1117")
        for txt in fig.texts:
            txt.set_color(_map_series_or_text_color(txt.get_color(), is_text=True))
            bb = txt.get_bbox_patch()
            if bb is not None:
                lum = _luminance(bb.get_facecolor())
                if lum is not None and lum > 0.75:
                    bb.set_facecolor("#1f2937")
                    bb.set_edgecolor("#3b434f")

        for ax in fig.axes:
            has_img = len(ax.images) > 0
            ax.set_facecolor("#0d1117" if has_img or not ax.axison else "#161b22")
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
                mec = _hex_lower(line.get_markeredgecolor())
                if mec == "#ffffff":
                    line.set_markeredgecolor("#0d1117")
                else:
                    line.set_markeredgecolor(_map_series_or_text_color(line.get_markeredgecolor()))

            for patch in ax.patches:
                fc = patch.get_facecolor()
                lum = _luminance(fc)
                hx = _hex_lower(fc)
                if hx in ("#0b6e4f", "#065f46", "#047857"):
                    patch.set_facecolor("#10b981")
                elif lum is not None and lum > 0.86:
                    # Subtle background highlight box / span
                    r, g, b, a = mcolors.to_rgba(fc)
                    if r > b + 0.06:
                        patch.set_facecolor((0.23, 0.17, 0.08, min(a, 0.55)))
                    else:
                        patch.set_facecolor((0.13, 0.17, 0.24, min(a, 0.65)))
                ec = patch.get_edgecolor()
                ec_lum = _luminance(ec)
                if _hex_lower(ec) == "#ffffff":
                    patch.set_edgecolor("#0d1117")
                elif ec_lum is not None and ec_lum < 0.20:
                    patch.set_edgecolor("#94a3b8")

            for coll in ax.collections:
                try:
                    ecs = coll.get_edgecolors()
                    if len(ecs) == 1:
                        if _hex_lower(ecs[0]) == "#ffffff":
                            coll.set_edgecolor("#0d1117")
                        elif (_luminance(ecs[0]) or 1.0) < 0.20:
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

        fig.savefig(svg_dark, format="svg", facecolor="#0d1117", bbox_inches="tight")
    finally:
        plt.rcParams["svg.fonttype"] = prev_fonttype

    return svg_light, svg_dark


def picture_markdown(rel_light_svg: str, alt: str) -> str:
    """Return a clickable GitHub-flavored Markdown `<a><picture>` block preferring dark/light SVGs."""
    assert rel_light_svg.endswith(".svg")
    rel_dark_svg = rel_light_svg[:-4] + "-dark.svg"
    return (
        f'<a href="{rel_light_svg}">\n'
        "  <picture>\n"
        f'    <source media="(prefers-color-scheme: dark)" srcset="{rel_dark_svg}">\n'
        f'    <source media="(prefers-color-scheme: light)" srcset="{rel_light_svg}">\n'
        f'    <img alt="{alt}" src="{rel_light_svg}">\n'
        "  </picture>\n"
        "</a>"
    )
