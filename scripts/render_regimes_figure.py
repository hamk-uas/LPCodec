#!/usr/bin/env python3
"""Render JSON-driven Track F regime & 10-generation re-tiling figure into paper/ and docs/images/."""

from __future__ import annotations

import json
import pathlib
import subprocess

REPO = pathlib.Path(__file__).resolve().parent.parent
JSON_PATH = REPO / "docs" / "experiments" / "lpcodecd_regimes.json"
PDF_OUT = REPO / "paper" / "fig_regimes_multigen.pdf"
PNG_OUT = REPO / "docs" / "images" / "regimes_multigen.png"
SCRATCH = REPO / "tmp" / "checks" / "regimes_fig"


def main() -> None:
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    # Extract Panel (a) curves on noaa_oisst_3d directly from JSON:
    tf = [r for r in data["track_f_paradigms"] if r["dataset"] == "noaa_oisst_3d"]
    by_method: dict[str, list[dict]] = {}
    for row in tf:
        by_method.setdefault(row["method"], []).append(row)
    for m in by_method:
        by_method[m].sort(key=lambda r: r["step_over_sigma"])

    # Extract Panel (b) 10-generation re-tiling on era5_sst_3d directly from JSON:
    mg = [r for r in data["multigen_retiling"] if r["dataset"] == "era5_sst_3d"]
    mg.sort(key=lambda r: r["generation"])
    e_max_sst = mg[0]["e_max"]

    # Map Panel (a): x = bpe in [0.3 .. 4.6] -> [0.9 .. 8.3], y = max_over_bound in [0.0 .. 5.4] -> [0.9 .. 4.9]
    def px_a(bpe: float) -> float:
        return 0.9 + (bpe - 0.3) / (4.6 - 0.3) * 7.4

    def py_a(mob: float) -> float:
        return 0.9 + (min(mob, 5.4) / 5.4) * 4.0

    # Map Panel (b): x = gen in [1 .. 10] -> [10.8 .. 18.2], y = max_err / e_max in [0.0 .. 9.0] -> [0.9 .. 4.9]
    def px_b(gen: int) -> float:
        return 10.8 + (gen - 1) / 9.0 * 7.4

    def py_b(ratio_e: float) -> float:
        return 0.9 + (min(ratio_e, 9.0) / 9.0) * 4.0

    def poly(pts: list[tuple[float, float]]) -> str:
        return " -- ".join(f"({x:.3f},{y:.3f})" for x, y in pts)

    lpd_pts = [(px_a(r["bpe"]), py_a(r["stats"]["max_over_bound"])) for r in by_method["LPCodecD (White)"]]
    lpdu_pts = [(px_a(r["bpe"]), py_a(r["stats"]["max_over_bound"])) for r in by_method["LPCodecD (Undithered)"]]
    pw_pts = [(px_a(r["bpe"]), py_a(r["stats"]["max_over_bound"])) for r in by_method["LPD + PostWiener"]]
    d4_l2_pts = [(px_a(r["bpe"]), py_a(r["stats"]["max_over_bound"])) for r in by_method["D4-Lattice (L2)"]]
    d4_li_pts = [(px_a(r["bpe"]), py_a(r["stats"]["max_over_bound"])) for r in by_method["D4-Lattice (Linf)"]]
    dct_pts = [(px_a(r["bpe"]), py_a(r["stats"]["max_over_bound"])) for r in by_method["DCT-8x8 (WaterF)"]]

    lpd_coarse = by_method["LPCodecD (White)"][-1]
    lpdu_coarse = by_method["LPCodecD (Undithered)"][-1]
    dct_coarse = by_method["DCT-8x8 (WaterF)"][-1]
    d4_li_coarse = by_method["D4-Lattice (Linf)"][-1]
    d4_l2_coarse = by_method["D4-Lattice (L2)"][-1]

    auto_pts = [(px_b(r["generation"]), py_b(r["fresh_auto_max_err"] / e_max_sst)) for r in mg]
    pres_pts = [(px_b(r["generation"]), py_b(r["preserve_dither_max_err"] / e_max_sst)) for r in mg]
    g10 = mg[-1]

    y_bound_a = py_a(1.0)
    y_bound_b = py_b(1.0)

    tex = rf"""\documentclass[tikz,border=8pt]{{standalone}}
\usepackage{{amsmath}}
\usepackage{{unicode-math}}
\usetikzlibrary{{arrows.meta,positioning,calc,backgrounds}}

\definecolor{{lpink}}{{HTML}}{{18324A}}
\definecolor{{lpblue}}{{HTML}}{{1F5AA6}}
\definecolor{{lpteal}}{{HTML}}{{0B7A6B}}
\definecolor{{lpamber}}{{HTML}}{{B35900}}
\definecolor{{lpred}}{{HTML}}{{B83227}}
\definecolor{{lppurple}}{{HTML}}{{6B46C1}}
\definecolor{{lpgray}}{{HTML}}{{52606D}}
\definecolor{{lpgrid}}{{HTML}}{{E2E8F0}}

\begin{{document}}
\begin{{tikzpicture}}[background rectangle/.style={{fill=white}}, show background rectangle, font=\scriptsize\sffamily]

% ================= PANEL (A) =================
\node[font=\footnotesize\sffamily\bfseries, text=lpink, anchor=west] at (0.3, 5.42)
  {{(a) Codec Regimes on Sea Temperature (\texttt{{noaa\_oisst\_3d}}, $0.5\sigma \to 8\sigma$)}};

\fill[lpteal!7] (0.9, 0.9) rectangle (8.3, {y_bound_a:.3f});
\draw[lpgrid, line width=0.4pt] (0.9, 0.9) grid[xstep=1.48, ystep=0.7407] (8.3, 4.9);
\draw[lpteal, densely dashed, line width=0.85pt] (0.9, {y_bound_a:.3f}) -- (8.3, {y_bound_a:.3f});
\node[text=lpteal, fill=white, inner sep=1.2pt, anchor=south east, font=\tiny\sffamily\bfseries] at (8.25, {y_bound_a + 0.08:.3f})
  {{Allowed bound $|\hat{{x}}_i - x_i| \le e_{{\max}}$ ($1.00\times$)}};

\draw[-{{Stealth[length=4.5pt]}}, line width=0.75pt, lpink] (0.9, 0.9) -- (8.45, 0.9);
\draw[-{{Stealth[length=4.5pt]}}, line width=0.75pt, lpink] (0.9, 0.9) -- (0.9, 5.05);
\node[text=lpink] at (4.6, 0.30) {{Compressed size (bits per value — lower is better)}};
\node[text=lpink, rotate=90] at (0.22, 2.9) {{Peak error / $e_{{\max}}$ (lower is better)}};

\foreach \bv in {{1, 2, 3, 4}} {{
  \pgfmathsetmacro{{\xx}}{{0.9 + (\bv - 0.3) / 4.3 * 7.4}}
  \draw[lpink] (\xx, 0.9) -- (\xx, 0.82) node[below, font=\tiny\sffamily] {{\bv}};
}}
\foreach \yv in {{0, 1, 2, 3, 4, 5}} {{
  \pgfmathsetmacro{{\yy}}{{0.9 + \yv / 5.4 * 4.0}}
  \draw[lpink] (0.9, \yy) -- (0.82, \yy) node[left, font=\tiny\sffamily] {{\yv$\times$}};
}}

% Curves Panel (a)
\draw[lpred, line width=1.1pt] {poly(dct_pts)};
\foreach \p in {{{",".join(f"({x:.3f},{y:.3f})" for x, y in dct_pts)}}} \fill[lpred] \p circle (1.8pt);

\draw[lpamber, line width=1.0pt, densely dashed] {poly(pw_pts)};
\foreach \p in {{{",".join(f"({x:.3f},{y:.3f})" for x, y in pw_pts)}}} \fill[lpamber] \p circle (1.6pt);

\draw[lppurple, line width=1.0pt] {poly(d4_l2_pts)};
\foreach \p in {{{",".join(f"({x:.3f},{y:.3f})" for x, y in d4_l2_pts)}}} \fill[lppurple] \p circle (1.6pt);

\draw[lpgray, line width=1.0pt, dotted] {poly(d4_li_pts)};
\foreach \p in {{{",".join(f"({x:.3f},{y:.3f})" for x, y in d4_li_pts)}}} \fill[lpgray] \p circle (1.6pt);

\draw[lpblue, line width=1.15pt, densely dotted] {poly(lpdu_pts)};
\foreach \p in {{{",".join(f"({x:.3f},{y:.3f})" for x, y in lpdu_pts)}}} \draw[lpblue, fill=white, line width=0.8pt] \p circle (2.0pt);

\draw[lpteal, line width=1.4pt] {poly(lpd_pts)};
\foreach \p in {{{",".join(f"({x:.3f},{y:.3f})" for x, y in lpd_pts)}}} \fill[lpteal] \p circle (2.1pt);

% Callouts Panel (a) — non-overlapping with white backing
\node[text=lpred, fill=white, inner sep=1.5pt, anchor=north west, align=left, font=\tiny\sffamily] at (1.55, 3.92)
  {{\textbf{{8$\times$8 Cosine Transform}}: {dct_coarse["bpe"]:.2f} b/val, {dct_coarse["stats"]["max_over_bound"]:.2f}$\times$ peak\\[-1pt]$\mathrm{{AC}}_1 = +{dct_coarse["stats"]["ac1"]:.2f}$, {dct_coarse["stats"]["seam8_bger"]:.2f}$\times$ block seams}};

\node[text=lpamber, fill=white, inner sep=1.2pt, anchor=south west, align=left, font=\tiny\sffamily] at (1.15, 2.56)
  {{\textbf{{Post-Decode Wiener}}: {by_method["LPD + PostWiener"][-1]["stats"]["box16_excess"]:.2f}$\times$ regional excess}};

\node[text=lppurple, fill=white, inner sep=1.2pt, anchor=north west, align=left, font=\tiny\sffamily] at (3.65, 2.26)
  {{\textbf{{$D_4$ Lattice ($L_2$-matched)}}: {d4_l2_coarse["stats"]["violation_pct"]:.1f}\% violations}};

\node[text=lpgray, fill=white, inner sep=1.2pt, anchor=north east, align=right, font=\tiny\sffamily] at (8.25, {y_bound_a - 0.06:.3f})
  {{\textbf{{$D_4$ Lattice (strict $L_\infty$)}}: {d4_li_coarse["bpe"]:.2f} b/val}};

\node[text=lpteal, anchor=south west, align=left, font=\tiny\sffamily\bfseries] at (0.94, 0.93)
  {{LPCodec2 (dithered): {lpd_coarse["bpe"]:.2f}b, 0\% viol., $|\mathrm{{AC}}_1|={abs(lpd_coarse["stats"]["ac1"]):.4f}$ \textcolor{{lpblue}}{{$\cdot$ (undithered: {lpdu_coarse["bpe"]:.2f}b, {lpdu_coarse["stats"]["box16_excess"]:.2f}$\times$ reg.\ excess)}}}};

% ================= PANEL (B) =================
\node[font=\footnotesize\sffamily\bfseries, text=lpink, anchor=west] at (10.1, 5.42)
  {{(b) 10-Generation Re-Tiling (\texttt{{era5\_sst\_3d}}, $e_{{\max}} = {e_max_sst:g}\,\text{{K}}$)}};

\fill[lpteal!7] (10.8, 0.9) rectangle (18.2, {y_bound_b:.3f});
\draw[lpgrid, line width=0.4pt] (10.8, 0.9) grid[xstep=0.8222, ystep=0.8889] (18.2, 4.9);
\draw[lpteal, densely dashed, line width=0.85pt] (10.8, {y_bound_b:.3f}) -- (18.2, {y_bound_b:.3f});

\draw[-{{Stealth[length=4.5pt]}}, line width=0.75pt, lpink] (10.8, 0.9) -- (18.4, 0.9);
\draw[-{{Stealth[length=4.5pt]}}, line width=0.75pt, lpink] (10.8, 0.9) -- (10.8, 5.05);
\node[text=lpink] at (14.5, 0.30) {{Re-encoding generation $G$ (changing tile shape \& axis order every step)}};
\node[text=lpink, rotate=90] at (10.12, 2.9) {{Peak error / $e_{{\max}}$ (lower is better)}};

\foreach \g in {{1, 2, 4, 6, 8, 10}} {{
  \pgfmathsetmacro{{\xx}}{{10.8 + (\g - 1) / 9.0 * 7.4}}
  \draw[lpink] (\xx, 0.9) -- (\xx, 0.82) node[below, font=\tiny\sffamily] {{\g}};
}}
\foreach \yv in {{0, 2, 4, 6, 8}} {{
  \pgfmathsetmacro{{\yy}}{{0.9 + \yv / 9.0 * 4.0}}
  \draw[lpink] (10.8, \yy) -- (10.72, \yy) node[left, font=\tiny\sffamily] {{\yv$\times$}};
}}

\draw[lpred, line width=1.2pt] {poly(auto_pts)};
\foreach \p in {{{",".join(f"({x:.3f},{y:.3f})" for x, y in auto_pts)}}} \fill[lpred] \p circle (1.8pt);

\draw[lpblue, line width=1.4pt] {poly(pres_pts)};
\foreach \p in {{{",".join(f"({x:.3f},{y:.3f})" for x, y in pres_pts)}}} \fill[lpblue] \p circle (2.0pt);

\node[text=lpred, fill=white, inner sep=1.4pt, anchor=north west, align=left, font=\tiny\sffamily] at (11.15, 4.78)
  {{\textbf{{Fresh random dither each pass}}:\\[-1pt]peak $= {g10["fresh_auto_max_err"] / e_max_sst:.2f}\times e_{{\max}}$ ({g10["fresh_auto_viol_pct"]:.1f}\% violations at $G=10$)}};

\node[text=lpblue, fill=white, inner sep=1.3pt, anchor=south east, align=right, font=\tiny\sffamily\bfseries] at (18.15, {y_bound_b + 0.10:.3f})
  {{LPCodec2 \texttt{{reencode\_preserving\_dither}}:\\[-1pt]{g10["preserve_dither_drift_vs_g1"]:.6f} K extra drift across 10 tile shapes}};

\end{{tikzpicture}}
\end{{document}}
"""

    SCRATCH.mkdir(parents=True, exist_ok=True)
    tex_file = SCRATCH / "fig_regimes_multigen.tex"
    tex_file.write_text(tex, encoding="utf-8")
    tectonic_bin = REPO / "tmp" / "bin" / "tectonic"
    env = dict(**__import__("os").environ)
    env["XDG_CACHE_HOME"] = str(REPO / "tmp" / "cache")
    subprocess.run(
        [str(tectonic_bin), "-X", "compile", str(tex_file), "--outdir", str(SCRATCH)],
        check=True,
        env=env,
    )
    built_pdf = SCRATCH / "fig_regimes_multigen.pdf"
    PDF_OUT.write_bytes(built_pdf.read_bytes())
    subprocess.run(
        ["pdftoppm", "-png", "-r", "220", "-singlefile", str(PDF_OUT), str(PNG_OUT.with_suffix(""))],
        check=True,
    )
    print(f"Rendered {PDF_OUT} and {PNG_OUT}")


if __name__ == "__main__":
    main()
