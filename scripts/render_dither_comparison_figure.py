#!/usr/bin/env python3
"""Render two-panel vector comparison of subtractive vs. additive dithering near zero:
  - Horizontal 2-panel light vector PDF for the paper: `paper/fig_subtractive_vs_additive_dither.pdf`
  - Vertical 2-panel stacked light & dark PNG/SVG for Markdown:
    `docs/images/subtractive_vs_additive_dither_vertical.{png,-dark.png,svg,-dark.svg}`
"""

from __future__ import annotations

import math
import os
import pathlib
import shutil
import subprocess

REPO = pathlib.Path(__file__).resolve().parent.parent
PDF_OUT = REPO / "paper" / "fig_subtractive_vs_additive_dither.pdf"
OUT_DIR = REPO / "docs" / "images"
VERT_STEM = "subtractive_vs_additive_dither_vertical"
SCRATCH = REPO / "tmp" / "checks" / "dither_comp_fig"

LIGHT_PALETTE = r"""
\definecolor{lpbg}{HTML}{FFFFFF}
\definecolor{lpcard}{HTML}{F7FAFC}
\definecolor{lpborder}{HTML}{CBD5E1}
\definecolor{lpink}{HTML}{18324A}
\definecolor{lpblue}{HTML}{1F5AA6}
\definecolor{lpteal}{HTML}{0B7A6B}
\definecolor{lpamber}{HTML}{B35900}
\definecolor{lpambertxt}{HTML}{9A4B00}
\definecolor{lpred}{HTML}{B83227}
\definecolor{lpgray}{HTML}{52606D}
\definecolor{lpgrid}{HTML}{E2E8F0}
\definecolor{lpstrip}{HTML}{DEEBF7}
"""

DARK_PALETTE = r"""
\definecolor{lpbg}{HTML}{0D1117}
\definecolor{lpcard}{HTML}{161B22}
\definecolor{lpborder}{HTML}{30363D}
\definecolor{lpink}{HTML}{E6EDF3}
\definecolor{lpblue}{HTML}{58A6FF}
\definecolor{lpteal}{HTML}{2DD4BF}
\definecolor{lpamber}{HTML}{F59E0B}
\definecolor{lpambertxt}{HTML}{FBBF24}
\definecolor{lpred}{HTML}{F87171}
\definecolor{lpgray}{HTML}{9CA3AF}
\definecolor{lpgrid}{HTML}{262C36}
\definecolor{lpstrip}{HTML}{162C46}
"""


def norm_pdf(x: float, sig: float) -> float:
    return math.exp(-0.5 * (x / sig) ** 2) / (sig * math.sqrt(2.0 * math.pi))


def norm_cdf(x: float, sig: float) -> float:
    return 0.5 * (1.0 + math.erf(x / (sig * math.sqrt(2.0))))


def h_disc(probs: list[float]) -> float:
    return -sum(p * math.log2(p) for p in probs if p > 1e-15)


def trapz(f, a: float, b: float, n: int = 800) -> float:
    if b <= a:
        return 0.0
    h = (b - a) / n
    return h * (0.5 * f(a) + sum(f(a + i * h) for i in range(1, n)) + 0.5 * f(b))


def rate_mse_sub(step_over_sig: float) -> tuple[float, float]:
    sig = 1.0 / step_over_sig
    mse = (step_over_sig**2) / 12.0

    def h_q_given_u(u: float) -> float:
        kmin = int(math.floor(-8.0 * sig - 0.5 - u))
        kmax = int(math.ceil(8.0 * sig + 0.5 - u))
        ps = [
            norm_cdf(k + 0.5 - u, sig) - norm_cdf(k - 0.5 - u, sig)
            for k in range(kmin, kmax + 1)
        ]
        return h_disc(ps)

    r = trapz(h_q_given_u, -0.5, 0.5, 600)
    return r, mse


def rate_mse_add_unif(step_over_sig: float) -> tuple[float, float]:
    sig = 1.0 / step_over_sig
    mse_unit = trapz(
        lambda x: (x - math.floor(x)) * (1.0 - (x - math.floor(x))) * norm_pdf(x, sig),
        -8.0 * sig,
        8.0 * sig,
        900,
    )
    mse = (step_over_sig**2) * mse_unit
    kmax_q = int(math.ceil(8.0 * sig + 2.0))
    ps = []
    for k in range(-kmax_q, kmax_q + 1):
        lo = max(-8.0 * sig, k - 1.0)
        hi = min(8.0 * sig, k + 1.0)
        p_k = (
            trapz(lambda x, kk=k: max(0.0, 1.0 - abs(x - kk)) * norm_pdf(x, sig), lo, hi, 360)
            if hi > lo
            else 0.0
        )
        ps.append(p_k)
    return h_disc(ps), mse


def rate_mse_add_tri(step_over_sig: float) -> tuple[float, float]:
    sig = 1.0 / step_over_sig
    mse = (step_over_sig**2) / 4.0

    def cdf_t(v: float) -> float:
        if v <= -1.0:
            return 0.0
        if v >= 1.0:
            return 1.0
        if v <= 0.0:
            return 0.5 * (1.0 + v) ** 2
        return 1.0 - 0.5 * (1.0 - v) ** 2

    kmax_q = int(math.ceil(8.0 * sig + 2.0))
    ps = []
    for k in range(-kmax_q, kmax_q + 1):
        lo = max(-8.0 * sig, k - 1.5)
        hi = min(8.0 * sig, k + 1.5)
        p_k = (
            trapz(
                lambda x, kk=k: (cdf_t(kk + 0.5 - x) - cdf_t(kk - 0.5 - x)) * norm_pdf(x, sig),
                lo,
                hi,
                360,
            )
            if hi > lo
            else 0.0
        )
        ps.append(p_k)
    return h_disc(ps), mse


def _poly(pts: list[tuple[float, float]]) -> str:
    return " -- ".join(f"({x:.3f},{y:.3f})" for x, y in pts)


def build_panels_data() -> dict:
    u_cross = 0.5 * (1.0 - math.sqrt(2.0 / 3.0))  # 0.091752
    us_left = [-0.5 + 0.5 * i / 60 for i in range(61)]
    us_right = [0.5 * i / 60 for i in range(61)]
    us_all = us_left + us_right[1:]
    us_undith = [-0.5 + i / 80 for i in range(81)]
    us_shade = [-u_cross + 2.0 * u_cross * i / 40 for i in range(41)]

    steps_sub = [0.76 * (65.0 / 0.76) ** (i / 75) for i in range(76)]
    pts_sub_raw = [rate_mse_sub(s) for s in steps_sub]

    steps_add = [0.78 * (205.0 / 0.78) ** (i / 80) for i in range(81)]
    pts_add_raw = [rate_mse_add_unif(s) for s in steps_add]

    steps_tri = [0.82 * (34.0 / 0.82) ** (i / 60) for i in range(61)]
    pts_tri_raw = [rate_mse_add_tri(s) for s in steps_tri]

    rs_epi = [0.042 + (2.18 - 0.042) * i / 95 for i in range(96)]

    return {
        "u_cross": u_cross,
        "us_all": us_all,
        "us_undith": us_undith,
        "us_shade": us_shade,
        "pts_sub_raw": pts_sub_raw,
        "pts_add_raw": pts_add_raw,
        "pts_tri_raw": pts_tri_raw,
        "rs_epi": rs_epi,
        "r_tri_floor": h_disc([0.125, 0.75, 0.125]),  # 1.061278
        "r_cross": 0.10198,
        "mse_cross": 54.42,
    }


def render_panel_a(d: dict, ox: float, oy: float, *, show_card: bool) -> str:
    # u = r / Delta in [-0.5, +0.5] -> x in [ox + 1.05, ox + 1.05 + w]
    # mse / Delta^2 in [0.0, 0.28] -> y in [oy + 0.95, oy + 5.05]
    w = 8.05 if show_card else 7.40
    x_lo = ox + 1.05
    x_hi = x_lo + w
    x_mid = 0.5 * (x_lo + x_hi)

    def px(u: float) -> float:
        return x_lo + (u + 0.5) * w

    def py(m: float) -> float:
        return oy + 0.95 + (m / 0.28) * 4.1

    u_cross = d["u_cross"]
    add_unif_a = [(px(u), py(abs(u) * (1.0 - abs(u)))) for u in d["us_all"]]
    undith_a = [(px(u), py(u * u)) for u in d["us_undith"]]
    shade_poly_a = (
        [(px(-u_cross), py(1.0 / 12.0))]
        + [(px(u), py(abs(u) * (1.0 - abs(u)))) for u in d["us_shade"]]
        + [(px(u_cross), py(1.0 / 12.0))]
    )

    bg_fill = "lpcard" if show_card else "lpbg"
    hdr_y = oy + (5.74 if show_card else 5.54)
    hdr_font = r"\small\sffamily\bfseries" if show_card else r"\footnotesize\sffamily\bfseries"
    card_tex = (
        rf"\fill[lpcard, rounded corners=5pt, draw=lpborder, line width=0.6pt] "
        rf"({ox - 0.12:.3f}, {oy + 0.02:.3f}) rectangle ({x_hi + 0.42:.3f}, {oy + 5.38:.3f});"
        if show_card
        else ""
    )

    return rf"""
% ================= PANEL (A) =================
\node[font={hdr_font}, text=lpink, anchor=west] at ({ox - 0.12 if show_card else ox + 0.40:.3f}, {hdr_y:.3f})
  {{(a) Fixed Step $\Delta$: Conditional Error Variance Across $[-\Delta/2, +\Delta/2]$}};
{card_tex}

% Shaded near-zero strip where additive uniform MSE < Delta^2 / 12
\fill[lpstrip] {_poly(shade_poly_a)} -- cycle;

% Grid
\foreach \u in {{-0.5, -0.25, 0, 0.25, 0.5}} {{
  \pgfmathsetmacro{{\xx}}{{{x_lo:.3f} + (\u + 0.5) * {w:.3f}}}
  \draw[lpgrid, line width=0.4pt] (\xx, {oy + 0.95:.3f}) -- (\xx, {oy + 5.05:.3f});
}}
\foreach \mv in {{0.05, 0.10, 0.15, 0.20, 0.25}} {{
  \pgfmathsetmacro{{\yy}}{{{oy + 0.95:.3f} + (\mv / 0.28) * 4.1}}
  \draw[lpgrid, line width=0.4pt] ({x_lo:.3f}, \yy) -- ({x_hi:.3f}, \yy);
}}

% Axes Panel (a)
\draw[-{{Stealth[length=4.5pt]}}, line width=0.75pt, lpink] ({x_lo:.3f}, {oy + 0.95:.3f}) -- ({x_hi + 0.15:.3f}, {oy + 0.95:.3f});
\draw[-{{Stealth[length=4.5pt]}}, line width=0.75pt, lpink] ({x_lo:.3f}, {oy + 0.95:.3f}) -- ({x_lo:.3f}, {oy + 5.20:.3f});
\node[text=lpink] at ({x_mid:.3f}, {oy + 0.32:.3f}) {{Pre-dither value or residual $r / \Delta$ (center $0$ = fixed quantization level)}};
\node[text=lpink, rotate=90] at ({ox + 0.24:.3f}, {oy + 3.00:.3f}) {{Conditional MSE $\mathbb{{E}}[(\hat{{r}}-r)^2 \mid r] / \Delta^2$}};

\foreach \u/\lbl in {{-0.5/$-0.5$, -0.25/$-0.25$, 0/$0$, 0.25/$+0.25$, 0.5/$+0.5$}} {{
  \pgfmathsetmacro{{\xx}}{{{x_lo:.3f} + (\u + 0.5) * {w:.3f}}}
  \draw[lpink] (\xx, {oy + 0.95:.3f}) -- (\xx, {oy + 0.87:.3f}) node[below, font=\tiny\sffamily, text=lpink] {{\lbl}};
}}
\foreach \mv/\lbl in {{0/0, 0.05/0.05, 0.10/0.10, 0.15/0.15, 0.20/0.20, 0.25/0.25}} {{
  \pgfmathsetmacro{{\yy}}{{{oy + 0.95:.3f} + (\mv / 0.28) * 4.1}}
  \draw[lpink] ({x_lo:.3f}, \yy) -- ({x_lo - 0.08:.3f}, \yy) node[left, font=\tiny\sffamily, text=lpink] {{\lbl}};
}}

% Phase-averaged uniform additive reference (1/6 = 0.1667)
\draw[lpblue, opacity=0.72, densely dashed, line width=0.7pt] ({x_lo:.3f}, {py(1.0 / 6.0):.3f}) -- ({x_hi:.3f}, {py(1.0 / 6.0):.3f});

% Curves Panel (a)
\draw[lpgray, densely dotted, line width=1.05pt] {_poly(undith_a)};
\draw[lpred, line width=1.25pt] ({x_lo:.3f}, {py(0.25):.3f}) -- ({x_hi:.3f}, {py(0.25):.3f});
\draw[lpblue, line width=1.3pt] {_poly(add_unif_a)};
\draw[lpteal, line width=1.45pt] ({x_lo:.3f}, {py(1.0 / 12.0):.3f}) -- ({x_hi:.3f}, {py(1.0 / 12.0):.3f});

% Crossover dots at |r| = 0.0918 Delta
\fill[lpamber] ({px(-u_cross):.3f}, {py(1.0 / 12.0):.3f}) circle (2.0pt);
\fill[lpamber] ({px(u_cross):.3f}, {py(1.0 / 12.0):.3f}) circle (2.0pt);

% Annotations Panel (a)
\node[text=lpred, fill={bg_fill}, inner sep=1.2pt, anchor=south, font=\tiny\sffamily] at ({x_mid:.3f}, {py(0.25) + 0.05:.3f})
  {{\textbf{{Additive triangular}} ($V_1{{+}}V_2$): $\Delta^2/4 = 0.25$ everywhere ($3\times$ subtractive; peak $1.5\Delta$)}};

\node[text=lpblue, inner sep=0.9pt, align=center, font=\tiny\sffamily] at ({x_mid:.3f}, {oy + 3.99:.3f})
  {{\textbf{{Additive uniform}} ($V \in [-\Delta/2,+\Delta/2)$):\\$|r|(\Delta-|r|)/\Delta^2$ ($0 \to 0.25$, peak $1.0\Delta$)\\phase mean $\Delta^2/6 = 2\times$ (dashed)}};

\node[text=lpteal, inner sep=0.9pt, anchor=north west, align=left, font=\tiny\sffamily\bfseries] at ({x_lo + 0.05:.3f}, {py(1.0 / 12.0) - 0.07:.3f})
  {{Subtractive uniform:\\$\Delta^2/12 \approx 0.083$\\(peak $0.5\Delta$)}};

\node[text=lpambertxt, inner sep=0.8pt, align=center, font=\tiny\sffamily] at ({x_mid:.3f}, {oy + 2.99:.3f})
  {{$|r| < 0.092\Delta$:\\additive uniform\\$< \Delta^2/12$}};
\draw[-{{Stealth[length=3.3pt]}}, lpamber, line width=0.55pt] ({x_mid - 0.34:.3f}, {oy + 2.63:.3f}) -- ({px(-u_cross) + 0.03:.3f}, {py(1.0 / 12.0) + 0.05:.3f});
\draw[-{{Stealth[length=3.3pt]}}, lpamber, line width=0.55pt] ({x_mid + 0.34:.3f}, {oy + 2.63:.3f}) -- ({px(u_cross) - 0.03:.3f}, {py(1.0 / 12.0) + 0.05:.3f});

\node[text=lpgray, fill={bg_fill}, inner sep=1.1pt, anchor=south east, align=right, font=\tiny\sffamily] at ({x_hi - 0.06:.3f}, {oy + 1.01:.3f})
  {{Undithered rounding:\\[0.5pt]$100\%$ biased ($\hat{{r}}\equiv 0$)}};
"""


def render_panel_b(d: dict, ox: float, oy: float, *, show_card: bool) -> str:
    # R in [0.0, 2.2] -> x in [ox + 1.05, ox + 1.05 + w]
    # log10(MSE / sigma^2) in [-1.3, 2.5] -> y in [oy + 0.95, oy + 5.05]
    log_lo, log_hi = -1.3, 2.5
    w = 8.05 if show_card else 7.40
    x_lo = ox + 1.05
    x_hi = x_lo + w
    x_mid = 0.5 * (x_lo + x_hi)

    def px(r: float) -> float:
        return x_lo + (r / 2.2) * w

    def py(mse: float) -> float:
        lv = max(log_lo, min(log_hi, math.log10(mse)))
        return oy + 0.95 + ((lv - log_lo) / (log_hi - log_lo)) * 4.1

    pts_sub_b = [(px(r), py(m)) for r, m in d["pts_sub_raw"] if 0.042 <= r <= 2.18]
    pts_add_b = [(px(r), py(m)) for r, m in d["pts_add_raw"] if 0.042 <= r <= 2.18]
    pts_tri_b = [(px(r), py(m)) for r, m in d["pts_tri_raw"] if r <= 2.18 and m <= 10**log_hi]
    pts_epi_b = [(px(r), py(1.0 / (2.0 ** (2.0 * r) - 1.0))) for r in d["rs_epi"]]

    r_tri_floor = d["r_tri_floor"]
    r_cross = d["r_cross"]
    mse_cross = d["mse_cross"]

    x_r1 = px(1.0)
    y_sub_r1 = py(0.551)
    y_add_r1 = py(1.806)

    bg_fill = "lpcard" if show_card else "lpbg"
    hdr_y = oy + (5.74 if show_card else 5.54)
    hdr_font = r"\small\sffamily\bfseries" if show_card else r"\footnotesize\sffamily\bfseries"
    card_tex = (
        rf"\fill[lpcard, rounded corners=5pt, draw=lpborder, line width=0.6pt] "
        rf"({ox - 0.12:.3f}, {oy + 0.02:.3f}) rectangle ({x_hi + 0.42:.3f}, {oy + 5.38:.3f});"
        if show_card
        else ""
    )

    return rf"""
% ================= PANEL (B) =================
\node[font={hdr_font}, text=lpink, anchor=west] at ({ox - 0.12 if show_card else ox + 0.30:.3f}, {hdr_y:.3f})
  {{(b) Matched Bitrate $R$: Noise on Gaussian Residuals $R_{{\text{{res}}}} \sim \mathcal{{N}}(0, \sigma^2)$}};
{card_tex}

% Grid Panel (b)
\foreach \rv in {{0, 0.5, 1.0, 1.5, 2.0}} {{
  \pgfmathsetmacro{{\xx}}{{{x_lo:.3f} + (\rv / 2.2) * {w:.3f}}}
  \draw[lpgrid, line width=0.4pt] (\xx, {oy + 0.95:.3f}) -- (\xx, {oy + 5.05:.3f});
}}
\foreach \lv in {{-1, 0, 1, 2}} {{
  \pgfmathsetmacro{{\yy}}{{{oy + 0.95:.3f} + ((\lv - ({log_lo})) / ({log_hi - log_lo})) * 4.1}}
  \draw[lpgrid, line width=0.4pt] ({x_lo:.3f}, \yy) -- ({x_hi:.3f}, \yy);
}}

% Axes Panel (b)
\draw[-{{Stealth[length=4.5pt]}}, line width=0.75pt, lpink] ({x_lo:.3f}, {oy + 0.95:.3f}) -- ({x_hi + 0.15:.3f}, {oy + 0.95:.3f});
\draw[-{{Stealth[length=4.5pt]}}, line width=0.75pt, lpink] ({x_lo:.3f}, {oy + 0.95:.3f}) -- ({x_lo:.3f}, {oy + 5.20:.3f});
\node[text=lpink] at ({x_mid:.3f}, {oy + 0.32:.3f}) {{Compressed entropy rate $R$ (bits per sample — lower is better)}};
\node[text=lpink, rotate=90] at ({ox + 0.24:.3f}, {oy + 3.00:.3f}) {{Normalized MSE / $\sigma^2$ (log scale — lower is better)}};

\foreach \rv in {{0, 0.5, 1.0, 1.5, 2.0}} {{
  \pgfmathsetmacro{{\xx}}{{{x_lo:.3f} + (\rv / 2.2) * {w:.3f}}}
  \draw[lpink] (\xx, {oy + 0.95:.3f}) -- (\xx, {oy + 0.87:.3f}) node[below, font=\tiny\sffamily, text=lpink] {{\rv}};
}}
\foreach \lv/\lbl in {{-1/$0.1$, 0/$1$, 1/$10$, 2/$100$}} {{
  \pgfmathsetmacro{{\yy}}{{{oy + 0.95:.3f} + ((\lv - ({log_lo})) / ({log_hi - log_lo})) * 4.1}}
  \draw[lpink] ({x_lo:.3f}, \yy) -- ({x_lo - 0.08:.3f}, \yy) node[left, font=\tiny\sffamily, text=lpink] {{\lbl}};
}}

% Reference MSE = sigma^2 horizontal line and triangular-dither 1.061 bits/sample rate wall
\draw[lpgray, opacity=0.82, dotted, line width=0.8pt] ({x_lo:.3f}, {py(1.0):.3f}) -- ({x_hi:.3f}, {py(1.0):.3f});
\draw[lpred, opacity=0.75, densely dotted, line width=0.8pt] ({px(r_tri_floor):.3f}, {oy + 2.50:.3f}) -- ({px(r_tri_floor):.3f}, {oy + 5.05:.3f});

% Curves Panel (b)
\draw[lpgray, densely dashed, line width=0.95pt] {_poly(pts_epi_b)};
\draw[lpred, line width=1.25pt] {_poly(pts_tri_b)};
\draw[lpblue, line width=1.3pt] {_poly(pts_add_b)};
\draw[lpteal, line width=1.45pt] {_poly(pts_sub_b)};

% Gap indicator at R = 1.0 bits/sample (3.28x) & crossover dot at R* = 0.102 bits/sample
\draw[<->, >={{Stealth[length=3.2pt]}}, lpteal, line width=0.65pt] ({x_r1:.3f}, {y_sub_r1 + 0.03:.3f}) -- ({x_r1:.3f}, {y_add_r1 - 0.03:.3f});
\fill[lpamber] ({px(r_cross):.3f}, {py(mse_cross):.3f}) circle (2.1pt);

% Annotations Panel (b)
\node[text=lpred, fill={bg_fill}, inner sep=1.2pt, anchor=north west, align=left, font=\tiny\sffamily] at ({px(r_tri_floor) + 0.08:.3f}, {oy + 4.97:.3f})
  {{\textbf{{Additive triangular}} $H(Q)$:\\rate wall $\ge 1.061$ bits/sample}};

\node[text=lpblue, fill={bg_fill}, inner sep=1.2pt, anchor=south west, align=left, font=\tiny\sffamily] at ({px(0.41):.3f}, {oy + 3.47:.3f})
  {{\textbf{{Additive uniform}} $H(Q)$}};

\node[text=lpteal, fill={bg_fill}, inner sep=1.1pt, anchor=north west, align=left, font=\tiny\sffamily\bfseries] (sublbl) at ({x_lo + 0.10:.3f}, {oy + 1.99:.3f})
  {{Subtractive $H(Q \mid U)$:\\$3.28\times$ lower MSE at $1$ bit/sample}};
\draw[-{{Stealth[length=3.3pt]}}, lpteal, line width=0.55pt] (sublbl.east) -- ({x_r1 - 0.05:.3f}, {y_sub_r1 - 0.01:.3f});

\node[text=lpambertxt, fill={bg_fill}, inner sep=1.2pt, anchor=west, align=left, font=\tiny\sffamily] at ({px(0.155):.3f}, {oy + 4.43:.3f})
  {{Crossover $R^* = 0.102$ bits/sample\\($\mathrm{{MSE}} = 54.4\sigma^2 \gg \sigma^2$)}};
\draw[-{{Stealth[length=3.3pt]}}, lpamber, line width=0.55pt] ({px(0.152):.3f}, {oy + 4.37:.3f}) -- ({px(r_cross) + 0.04:.3f}, {py(mse_cross) + 0.02:.3f});

\node[text=lpgray, fill={bg_fill}, inner sep=1.1pt, anchor=south west, align=left, font=\tiny\sffamily] at ({x_lo + 0.08:.3f}, {oy + 1.01:.3f})
  {{White-error limit $(2^{{2R}}{{-}}1)^{{-1}}$}};

\node[text=lpgray, fill={bg_fill}, inner sep=1.0pt, anchor=south east, font=\tiny\sffamily] at ({x_hi - 0.04:.3f}, {py(1.0) + 0.04:.3f})
  {{$\mathrm{{MSE}} = \sigma^2$ ($0$-bit zero)}};
"""


def _wrap_doc(palette: str, body: str, *, border: str = "8pt", inner_sep: str | None = None) -> str:
    frame_opt = f", inner frame sep={inner_sep}" if inner_sep else ""
    return rf"""\documentclass[tikz,border={border}]{{standalone}}
\usepackage{{amsmath}}
\usepackage{{unicode-math}}
\usetikzlibrary{{arrows.meta,positioning,calc,backgrounds}}
{palette}
\pagecolor{{lpbg}}
\begin{{document}}
\begin{{tikzpicture}}[background rectangle/.style={{fill=lpbg}}{frame_opt}, show background rectangle, font=\scriptsize\sffamily]
{body}
\end{{tikzpicture}}
\end{{document}}
"""


def main() -> None:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tectonic_bin = REPO / "tmp" / "bin" / "tectonic"
    if not tectonic_bin.is_file():
        subprocess.run([str(REPO / "scripts" / "build-paper"), "--outdir", str(SCRATCH)], check=True)
    env = dict(os.environ)
    env["XDG_CACHE_HOME"] = str(REPO / "tmp" / "cache")

    d = build_panels_data()

    # 1. Horizontal 2-panel light vector PDF for paper/main.tex
    horiz_body = render_panel_a(d, 0.0, 0.0, show_card=False) + render_panel_b(d, 9.75, 0.0, show_card=False)
    horiz_tex = SCRATCH / "fig_subtractive_vs_additive_dither.tex"
    horiz_tex.write_text(_wrap_doc(LIGHT_PALETTE, horiz_body, border="8pt"), encoding="utf-8")
    subprocess.run(
        [str(tectonic_bin), "-X", "compile", str(horiz_tex), "--outdir", str(SCRATCH)],
        check=True,
        env=env,
    )
    PDF_OUT.write_bytes((SCRATCH / "fig_subtractive_vs_additive_dither.pdf").read_bytes())

    # 2. Vertical 2-panel stacked light & dark PNG/SVG for Markdown (docs/design.md)
    vert_body = render_panel_a(d, 0.0, 6.55, show_card=True) + render_panel_b(d, 0.0, 0.0, show_card=True)
    for suffix, palette in [("", LIGHT_PALETTE), ("-dark", DARK_PALETTE)]:
        stem = f"{VERT_STEM}{suffix}"
        tex_path = SCRATCH / f"{stem}.tex"
        pdf_path = SCRATCH / f"{stem}.pdf"
        tex_path.write_text(
            _wrap_doc(palette, vert_body, border="-1pt", inner_sep="11pt"),
            encoding="utf-8",
        )
        subprocess.run(
            [str(tectonic_bin), "-X", "compile", str(tex_path), "--outdir", str(SCRATCH)],
            check=True,
            env=env,
        )
        subprocess.run(
            ["pdftocairo", "-svg", str(pdf_path), str(OUT_DIR / f"{stem}.svg")],
            check=True,
        )
        subprocess.run(
            ["pdftoppm", "-png", "-r", "240", "-singlefile", str(pdf_path), str(SCRATCH / stem)],
            check=True,
        )
        shutil.copy2(SCRATCH / f"{stem}.png", OUT_DIR / f"{stem}.png")

    print(
        f"Rendered {PDF_OUT} and "
        f"{OUT_DIR / VERT_STEM}.{{png,-dark.png,svg,-dark.svg}}"
    )


if __name__ == "__main__":
    main()
