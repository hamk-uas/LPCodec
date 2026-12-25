#!/usr/bin/env python3
"""Render pedagogical signal-flow and 2D-cascade diagrams into docs/images/ (light + dark SVGs & PNG) and paper/."""

from __future__ import annotations

import pathlib
import shutil
import subprocess

REPO = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "docs" / "images"
SCRATCH = REPO / "tmp" / "checks" / "exposition_diagrams"

LIGHT_PALETTE = r"""
\definecolor{lpbg}{HTML}{FFFFFF}
\definecolor{lpcard}{HTML}{F7FAFC}
\definecolor{lpbox}{HTML}{FFFFFF}
\definecolor{lpborder}{HTML}{CBD5E1}
\definecolor{lpink}{HTML}{18324A}
\definecolor{lpblue}{HTML}{1F5AA6}
\definecolor{lpteal}{HTML}{0B7A6B}
\definecolor{lpamber}{HTML}{B35900}
\definecolor{lpgray}{HTML}{52606D}
\definecolor{lpbluefill}{HTML}{EDF4FC}
\definecolor{lptealfill}{HTML}{E9F7F5}
\definecolor{lpdith}{HTML}{FBF5EC}
\definecolor{lpamberfill}{HTML}{FDF0D5}
\definecolor{lpcorner}{HTML}{243E56}
"""

DARK_PALETTE = r"""
\definecolor{lpbg}{HTML}{0D1117}
\definecolor{lpcard}{HTML}{161B22}
\definecolor{lpbox}{HTML}{1F2937}
\definecolor{lpborder}{HTML}{30363D}
\definecolor{lpink}{HTML}{E6EDF3}
\definecolor{lpblue}{HTML}{58A6FF}
\definecolor{lpteal}{HTML}{2DD4BF}
\definecolor{lpamber}{HTML}{F59E0B}
\definecolor{lpgray}{HTML}{9CA3AF}
\definecolor{lpbluefill}{HTML}{172A45}
\definecolor{lptealfill}{HTML}{123534}
\definecolor{lpdith}{HTML}{2D2212}
\definecolor{lpamberfill}{HTML}{3A2A10}
\definecolor{lpcorner}{HTML}{2563EB}
"""

SIGNAL_FLOW_PREAMBLE = r"""\documentclass[tikz,border=-1pt]{standalone}
\usepackage{amsmath,mathtools}
\usepackage{unicode-math}
__MATHFONT__
\usetikzlibrary{arrows.meta,positioning,calc,backgrounds}
__PALETTE__
\pagecolor{lpbg}
\tikzset{
  >=Stealth,
  flowarrow/.style={-{Stealth[length=5.5pt,width=4.2pt]}, line width=0.85pt, draw=lpink},
  ditharrow/.style={-{Stealth[length=5pt,width=4pt]}, line width=0.8pt, draw=lpamber, densely dashed},
  blk/.style={draw=lpink, line width=0.75pt, rounded corners=3pt, fill=lpbox, inner sep=5pt, align=center, font=\footnotesize\sffamily, text=lpink},
  predblk/.style={draw=lpblue, line width=0.8pt, rounded corners=3pt, fill=lpbluefill, inner sep=5pt, align=center, font=\footnotesize\sffamily, text=lpink},
  dithblk/.style={draw=lpamber, line width=0.85pt, rounded corners=3pt, fill=lpdith, inner sep=5pt, align=center, font=\footnotesize\sffamily, text=lpink},
  codeblk/.style={draw=lpteal, line width=0.8pt, rounded corners=3pt, fill=lptealfill, inner sep=5pt, align=center, font=\footnotesize\sffamily, text=lpink},
  sumj/.style={circle, draw=lpink, line width=0.85pt, fill=lpbox, minimum size=16pt, inner sep=0pt, font=\footnotesize\bfseries, text=lpink},
  dotj/.style={circle, fill=lpink, inner sep=1.3pt},
  lbl/.style={font=\scriptsize\sffamily, text=lpgray, align=center},
  sig/.style={font=\footnotesize, text=lpink},
  panelhdr/.style={font=\small\sffamily\bfseries, text=lpink, anchor=west}
}

\begin{document}
\begin{tikzpicture}[background rectangle/.style={fill=lpbg}, inner frame sep=11pt, show background rectangle]
"""

SIGNAL_FLOW_PANEL_A = r"""
% =========================================================================
% PANEL (A): 1D LOSSLESS PREDICTION & RECONSTRUCTION SIGNAL FLOW
% =========================================================================
\node[panelhdr] at (0, 6.95) {(a) 1D Lossless Linear Prediction and Exact Mirror Reconstruction ($W$-bit wrapping arithmetic $\oplus_W, \ominus_W$)};

\fill[lpcard, rounded corners=5pt, draw=lpborder, line width=0.6pt] (0, 2.85) rectangle (10.05, 6.55);
\fill[lpcard, rounded corners=5pt, draw=lpborder, line width=0.6pt] (11.55, 2.85) rectangle (21.60, 6.55);

\node[font=\footnotesize\sffamily\bfseries, text=lpblue, anchor=west] at (0.28, 6.20) {ENCODER};
\node[font=\footnotesize\sffamily\bfseries, text=lpteal, anchor=west] at (11.83, 6.20) {DECODER (100\% integer-only, zero drift)};

% Encoder nodes
\node[sig] (xin) at (0.55, 5.30) {$x[t]$};
\node[blk] (diff1) at (2.48, 5.30) {1st Difference\\[-1pt]\scriptsize $d[t] = x[t] \ominus_W x[t{-}1]$};
\node[sumj] (esum) at (5.55, 5.30) {$\ominus_W$};
\node[codeblk] (ecoder) at (8.50, 5.30) {Prefix Entropy\\[-1pt]Coder ($k$)};
\node[predblk] (epred) at (6.35, 3.62) {Linear Predictor ($\div 16$ fixed-point)\\[-1pt]\scriptsize $\hat{d}[t] = \lfloor (c_1 d[t{-}1] + c_2 d[t{-}2] + 8) / 16 \rfloor$};

\coordinate (etap) at (4.45, 5.30);
\node[dotj] at (etap) {};
\draw[flowarrow] (xin) -- (diff1.west);
\draw[flowarrow] (diff1.east) -- node[above, sig, pos=0.40] {$d[t]$} (esum.west);
\draw[flowarrow] (esum.east) -- node[above, sig] {$r[t]$} node[below, lbl] {residuals} (ecoder.west);
\draw[flowarrow] (etap) -- ++(0, -0.82) -| ([xshift=-7pt]epred.west) -- (epred.west);
\draw[flowarrow] (epred.north -| esum) -- node[right, sig, pos=0.52] {$\hat{d}[t]$} (esum.south);
\node[lbl] at (1.68, 3.62) {Anchor $a = x[0]$\\[-1pt]stored once};

% Bitstream bridge
\node[codeblk] (dcoder) at (12.90, 5.30) {Entropy\\[-1pt]Decoder};
\draw[flowarrow, line width=1.05pt, draw=lpteal] (ecoder.east) -- node[above, font=\scriptsize\sffamily\bfseries, text=lpteal] {Compressed Bytes} node[below, lbl] {$a, c_1, c_2, k$\\$+ \text{bits}(r)$} (dcoder.west);

% Decoder nodes
\node[sumj] (dsum) at (15.05, 5.30) {$\oplus_W$};
\node[blk] (csum) at (18.65, 5.30) {Cumulative Sum\\[-1pt]\scriptsize $x[t] = x[t{-}1] \oplus_W d[t]$};
\node[sig] (xout) at (20.98, 5.30) {$x[t]$};
\node[predblk] (dpred) at (15.15, 3.62) {Identical Linear Predictor ($\div 16$)\\[-1pt]\scriptsize $\hat{d}[t] = \lfloor (c_1 d[t{-}1] + c_2 d[t{-}2] + 8) / 16 \rfloor$};

\coordinate (dtap) at (16.32, 5.30);
\node[dotj] at (dtap) {};
\draw[flowarrow] (dcoder.east) -- node[above, sig] {$r[t]$} (dsum.west);
\draw[flowarrow] (dsum.east) -- node[above, sig, pos=0.38] {$d[t]$} (csum.west);
\draw[flowarrow] (csum.east) -- (xout);
\draw[flowarrow] (dtap) -- ++(0, -0.82) -| ([xshift=7pt]dpred.east) -- (dpred.east);
\draw[flowarrow] (dpred.north -| dsum) -- node[left, sig, pos=0.52] {$\hat{d}[t]$} (dsum.south);
"""

SIGNAL_FLOW_PANEL_B = r"""
% =========================================================================
% PANEL (B): CLOSED-LOOP SUBTRACTIVELY DITHERED LOSSY SIGNAL FLOW
% =========================================================================
\node[panelhdr] at (0, 2.22) {(b) Closed-Loop Subtractively Dithered Lossy Mode (Step $\Delta = 2 e_{\max}$: strict $|\hat{x}[i]-x[i]| \le \Delta/2$, unbiased white error)};

\fill[lpcard, rounded corners=5pt, draw=lpborder, line width=0.6pt] (0, -3.55) rectangle (10.05, 1.82);
\fill[lpcard, rounded corners=5pt, draw=lpborder, line width=0.6pt] (11.55, -3.55) rectangle (21.60, 1.82);

\node[font=\footnotesize\sffamily\bfseries, text=lpblue, anchor=west] at (0.28, 1.50) {ENCODER};
\node[font=\footnotesize\sffamily\bfseries, text=lpteal, anchor=west] at (11.83, 1.50) {DECODER};

% Shared PRNG banner above both pipelines
\node[dithblk] (prng) at (10.80, 1.22) {Shared Pseudorandom Dither Generator (\texttt{Threefry-4x32-12})\\[-1pt]\scriptsize keyed by $(\text{chunk\_key},\, \text{global index } i) \;\Longrightarrow\; u[i] \in [-\Delta/2, +\Delta/2)$};

% Encoder forward path: x[i] -> (+u[i]) -> [Quantize (Step Delta)] -> (- q_hat[i]) -> [Conditioned Entropy Coder]
\node[sig] (lx) at (0.64, 0.08) {$x[i]$};
\node[sumj, draw=lpamber, fill=lpdith] (eadd) at (1.68, 0.08) {$+$};
\node[blk] (eround) at (3.68, 0.08) {Quantize (Step $\Delta$)\\[-1pt]\scriptsize $\mathrm{round}(\cdot / \Delta)$};
\node[sumj] (eqsub) at (6.12, 0.08) {$-$};
\node[codeblk] (lecoder) at (8.52, 0.08) {Conditioned\\[-1pt]Entropy Coder};

% Encoder clean reconstruction & separate Linear Predictor + Quantize boxes
\node[blk, inner sep=3.2pt] (escale) at (3.55, -1.02) {\scriptsize $\times \Delta$};
\node[sumj, draw=lpamber, fill=lpdith] (edsub) at (1.88, -2.10) {$-$};
\node[predblk] (egss) at (4.22, -2.10) {Linear Predictor\\[-1pt]\scriptsize $\hat{y}[i] = P(\hat{x}[{<}i])$};
\node[sumj, draw=lpamber, fill=lpdith] (epadd) at (6.16, -2.10) {$+$};
\node[blk] (epround) at (8.05, -2.10) {Quantize\\[-1pt]\scriptsize $\mathrm{round}(\cdot / \Delta)$};

\coordinate (eqtap) at (5.16, 0.08);
\node[dotj] at (eqtap) {};
\draw[flowarrow] (lx) -- (eadd.west);
\draw[flowarrow] (eadd.east) -- (eround.west);
\draw[flowarrow] (eround.east) -- node[above, sig, pos=0.40] {$q[i]$} (eqsub.west);
\draw[flowarrow] (eqsub.east) -- node[above, sig] {$r[i]$} (lecoder.west);
\draw[flowarrow] (eqtap) |- (escale.east);
\draw[flowarrow] (escale.west) -| (edsub.north);
\draw[flowarrow] (edsub.east) -- node[above, sig] {$\hat{x}[{<}i]$} (egss.west);
\draw[flowarrow] (egss.east) -- (epadd.west);
\draw[flowarrow] (epadd.east) -- (epround.west);
\draw[flowarrow] (epround.north) -- ++(0, 0.65) -| node[pos=0.78, right, sig] {$\hat{q}[i]$} (eqsub.south);

% Decoder forward path: [Entropy Decoder] -> (+ q_hat[i]) -> scale Delta -> (- u[i]) -> x_hat[i]
\node[codeblk] (ldcoder) at (12.82, 0.08) {Entropy\\[-1pt]Decoder};
\node[sumj] (dqadd) at (14.80, 0.08) {$+$};
\node[blk, inner sep=4pt] (dscale) at (16.68, 0.08) {Step Scale\\[-1pt]\scriptsize $\times \Delta$};
\node[sumj, draw=lpamber, fill=lpdith] (ddsub) at (18.52, 0.08) {$-$};
\node[sig] (lxout) at (20.95, 0.08) {$\hat{x}[i]$};

% Decoder identical Linear Predictor + (+u[i]) + Quantize loop
\node[predblk] (dgss) at (18.42, -2.10) {Linear Predictor\\[-1pt]\scriptsize $\hat{y}[i] = P(\hat{x}[{<}i])$};
\node[sumj, draw=lpamber, fill=lpdith] (dpadd) at (16.45, -2.10) {$+$};
\node[blk] (dpround) at (14.80, -2.10) {Quantize\\[-1pt]\scriptsize $\mathrm{round}(\cdot / \Delta)$};

\coordinate (dxtap) at (20.18, 0.08);
\node[dotj] at (dxtap) {};
\draw[flowarrow, line width=1.05pt, draw=lpteal] (lecoder.east) -- node[above, font=\scriptsize\sffamily\bfseries, text=lpteal] {Compressed Bytes} node[below, lbl] {$\text{chunk\_key}$\\$+ \text{bits}(r)$} (ldcoder.west);
\draw[flowarrow] (ldcoder.east) -- node[above, sig] {$r[i]$} (dqadd.west);
\draw[flowarrow] (dqadd.east) -- node[above, sig] {$q[i]$} (dscale.west);
\draw[flowarrow] (dscale.east) -- (ddsub.west);
\draw[flowarrow] (ddsub.east) -- (lxout);
\draw[flowarrow] (dxtap) |- (dgss.east);
\draw[flowarrow] (dgss.west) -- (dpadd.east);
\draw[flowarrow] (dpadd.west) -- (dpround.east);
\draw[flowarrow] (dpround.north) -- node[left, sig, pos=0.50] {$\hat{q}[i]$} (dqadd.south);

% Clean perimeter routing for shared dither offset u[i] into (+) and (-) circles
\draw[ditharrow] (prng.west) -| node[pos=0.76, right, font=\scriptsize, text=lpamber] {$u[i]$} (eadd.north);
\draw[ditharrow] (1.68, 1.22) -- (0.18, 1.22) -- (0.18, -3.16) -| node[pos=0.80, right, font=\scriptsize, text=lpamber] {$u[i]$} (edsub.south);
\draw[ditharrow] (1.88, -3.16) -| node[pos=0.80, right, font=\scriptsize, text=lpamber] {$u[i]$} (epadd.south);

\draw[ditharrow] (prng.east) -| node[pos=0.76, left, font=\scriptsize, text=lpamber] {$u[i]$} (ddsub.north);
\draw[ditharrow] (18.52, 1.22) -- (21.38, 1.22) -- (21.38, -3.16) -| node[pos=0.80, right, font=\scriptsize, text=lpamber] {$u[i]$} (dpadd.south);

\node[lbl] at (10.80, -3.92) {Amber $+$ and $-$ nodes add $u[i]$ before rounding and subtract the exact same $u[i]$ on decode ($\hat{x}[i] = q[i]\Delta - u[i]$), eliminating bias while keeping $|\hat{x}[i]-x[i]| \le \Delta/2$.};
"""

TIKZ_POSTAMBLE = r"""
\end{tikzpicture}
\end{document}
"""

SIGNAL_FLOW_BODY = SIGNAL_FLOW_PREAMBLE + SIGNAL_FLOW_PANEL_A + SIGNAL_FLOW_PANEL_B + TIKZ_POSTAMBLE
SIGNAL_FLOW_A_VERT_BODY = SIGNAL_FLOW_PREAMBLE + r"""
% =========================================================================
% VERTICAL PANEL (A): 1D LOSSLESS PREDICTION & RECONSTRUCTION SIGNAL FLOW
% =========================================================================
\node[panelhdr, align=left] at (0, 7.15) {(a) 1D Lossless Linear Prediction \& Exact Mirror Reconstruction\\[-1pt]\scriptsize\mdseries ($W$-bit wrapping arithmetic $\oplus_W, \ominus_W$)};

\fill[lpcard, rounded corners=5pt, draw=lpborder, line width=0.6pt] (0, 2.85) rectangle (10.05, 6.55);
\fill[lpcard, rounded corners=5pt, draw=lpborder, line width=0.6pt] (0, -2.15) rectangle (10.05, 1.55);

\node[font=\footnotesize\sffamily\bfseries, text=lpblue] at (5.025, 6.20) {ENCODER};
\node[font=\footnotesize\sffamily\bfseries, text=lpteal] at (5.025, 1.20) {DECODER (100\% integer-only, zero drift)};

% Encoder nodes
\node[sig] (xin) at (0.55, 5.30) {$x[t]$};
\node[blk] (diff1) at (2.48, 5.30) {1st Difference\\[-1pt]\scriptsize $d[t] = x[t] \ominus_W x[t{-}1]$};
\node[sumj] (esum) at (5.55, 5.30) {$\ominus_W$};
\node[codeblk] (ecoder) at (8.50, 5.30) {Prefix Entropy\\[-1pt]Coder ($k$)};
\node[predblk] (epred) at (5.45, 3.62) {Linear Predictor ($\div 16$ fixed-point)\\[-1pt]\scriptsize $\hat{d}[t] = \lfloor (c_1 d[t{-}1] + c_2 d[t{-}2] + 8) / 16 \rfloor$};

\coordinate (etap) at (4.45, 5.30);
\node[dotj] at (etap) {};
\draw[flowarrow] (xin) -- (diff1.west);
\draw[flowarrow] (diff1.east) -- node[above, sig, pos=0.40] {$d[t]$} (esum.west);
\draw[flowarrow] (esum.east) -- node[above, sig] {$r[t]$} node[below, lbl] {residuals} (ecoder.west);
\draw[flowarrow] (etap) -- ++(0, -0.82) -| ([xshift=-7pt]epred.west) -- (epred.west);
\draw[flowarrow] (epred.north -| esum) -- node[right, sig, pos=0.52] {$\hat{d}[t]$} (esum.south);
\node[lbl] at (1.25, 3.62) {Anchor $a = x[0]$\\[-1pt]stored once};

% Decoder nodes (shifted from x=11.55..21.60 to x=0..10.05, y=-2.15..1.55)
\node[codeblk] (dcoder) at (1.35, 0.30) {Entropy\\[-1pt]Decoder};
\node[sumj] (dsum) at (3.50, 0.30) {$\oplus_W$};
\node[blk] (csum) at (7.10, 0.30) {Cumulative Sum\\[-1pt]\scriptsize $x[t] = x[t{-}1] \oplus_W d[t]$};
\node[sig] (xout) at (9.43, 0.30) {$x[t]$};
\node[predblk] (dpred) at (3.60, -1.38) {Identical Linear Predictor ($\div 16$)\\[-1pt]\scriptsize $\hat{d}[t] = \lfloor (c_1 d[t{-}1] + c_2 d[t{-}2] + 8) / 16 \rfloor$};

\coordinate (dtap) at (4.77, 0.30);
\node[dotj] at (dtap) {};
\draw[flowarrow] (dcoder.east) -- node[above, sig] {$r[t]$} (dsum.west);
\draw[flowarrow] (dsum.east) -- node[above, sig, pos=0.38] {$d[t]$} (csum.west);
\draw[flowarrow] (csum.east) -- (xout);
\draw[flowarrow] (dtap) -- ++(0, -0.82) -| ([xshift=7pt]dpred.east) -- (dpred.east);
\draw[flowarrow] (dpred.north -| dsum) -- node[left, sig, pos=0.52] {$\hat{d}[t]$} (dsum.south);

% Vertical bitstream bridge between Encoder and Decoder
\draw[flowarrow, line width=1.05pt, draw=lpteal] (ecoder.south) -- ++(0, -2.55) -| (dcoder.north);
\node[fill=lpbg, inner sep=2.5pt, font=\scriptsize\sffamily\bfseries, text=lpteal, align=center] at (5.02, 2.20) {Compressed Bytes\\[-1pt]\normalfont\scriptsize\color{lpgray}$a, c_1, c_2, k + \text{bits}(r)$};
""" + TIKZ_POSTAMBLE

SIGNAL_FLOW_B_VERT_BODY = SIGNAL_FLOW_PREAMBLE + r"""
% =========================================================================
% VERTICAL PANEL (B): CLOSED-LOOP SUBTRACTIVELY DITHERED LOSSY SIGNAL FLOW
% =========================================================================
\node[panelhdr, align=left] at (0, 8.75) {(b) Closed-Loop Subtractively Dithered Lossy Mode\\[-1pt]\scriptsize\mdseries (Step $\Delta = 2 e_{\max}$: strict $|\hat{x}[i]-x[i]| \le \Delta/2$, unbiased white error)};

% Shared PRNG banner at top feeding both Encoder and Decoder
\node[dithblk] (prng) at (5.02, 7.65) {Shared Pseudorandom Dither Generator (\texttt{Threefry-4x32-12})\\[-1pt]\scriptsize keyed by $(\text{chunk\_key},\, \text{global index } i) \;\Longrightarrow\; u[i] \in [-\Delta/2, +\Delta/2)$};

\fill[lpcard, rounded corners=5pt, draw=lpborder, line width=0.6pt] (0, 1.35) rectangle (10.05, 6.72);
\fill[lpcard, rounded corners=5pt, draw=lpborder, line width=0.6pt] (0, -5.40) rectangle (10.05, -0.03);

\node[font=\footnotesize\sffamily\bfseries, text=lpblue] at (5.025, 6.40) {ENCODER};
\node[font=\footnotesize\sffamily\bfseries, text=lpteal] at (5.025, -0.35) {DECODER};

% Encoder nodes (y shifted +4.90 vs horizontal panel B)
\node[sig] (lx) at (0.64, 4.98) {$x[i]$};
\node[sumj, draw=lpamber, fill=lpdith] (eadd) at (1.68, 4.98) {$+$};
\node[blk] (eround) at (3.68, 4.98) {Quantize (Step $\Delta$)\\[-1pt]\scriptsize $\mathrm{round}(\cdot / \Delta)$};
\node[sumj] (eqsub) at (6.12, 4.98) {$-$};
\node[codeblk] (lecoder) at (8.52, 4.98) {Conditioned\\[-1pt]Entropy Coder};

\node[blk, inner sep=3.2pt] (escale) at (3.25, 3.88) {\scriptsize $\times \Delta$};
\node[sumj, draw=lpamber, fill=lpdith] (edsub) at (1.15, 2.80) {$-$};
\node[predblk] (egss) at (3.42, 2.80) {Linear Predictor\\[-1pt]\scriptsize $\hat{y}[i] = P(\hat{x}[{<}i])$};
\node[sumj, draw=lpamber, fill=lpdith] (epadd) at (5.30, 2.80) {$+$};
\node[blk] (epround) at (7.02, 2.80) {Quantize\\[-1pt]\scriptsize $\mathrm{round}(\cdot / \Delta)$};

\coordinate (eqtap) at (5.16, 4.98);
\node[dotj] at (eqtap) {};
\draw[flowarrow] (lx) -- (eadd.west);
\draw[flowarrow] (eadd.east) -- (eround.west);
\draw[flowarrow] (eround.east) -- node[above, sig, pos=0.40] {$q[i]$} (eqsub.west);
\draw[flowarrow] (eqsub.east) -- node[above, sig] {$r[i]$} (lecoder.west);
\draw[flowarrow] (eqtap) |- (escale.east);
\draw[flowarrow] (escale.west) -| (edsub.north);
\draw[flowarrow] (edsub.east) -- node[above, sig] {$\hat{x}[{<}i]$} (egss.west);
\draw[flowarrow] (egss.east) -- (epadd.west);
\draw[flowarrow] (epadd.east) -- (epround.west);
\draw[flowarrow] (epround.north) -- ++(0, 0.65) -| node[pos=0.78, right, sig] {$\hat{q}[i]$} (eqsub.south);

% Decoder nodes (x shifted -11.55, y shifted -1.85 vs horizontal panel B)
\node[codeblk] (ldcoder) at (1.28, -1.77) {Entropy\\[-1pt]Decoder};
\node[sumj] (dqadd) at (3.25, -1.77) {$+$};
\node[blk, inner sep=4pt] (dscale) at (5.13, -1.77) {Step Scale\\[-1pt]\scriptsize $\times \Delta$};
\node[sumj, draw=lpamber, fill=lpdith] (ddsub) at (6.97, -1.77) {$-$};
\node[sig] (lxout) at (9.40, -1.77) {$\hat{x}[i]$};

\node[predblk] (dgss) at (6.87, -3.95) {Linear Predictor\\[-1pt]\scriptsize $\hat{y}[i] = P(\hat{x}[{<}i])$};
\node[sumj, draw=lpamber, fill=lpdith] (dpadd) at (4.90, -3.95) {$+$};
\node[blk] (dpround) at (3.25, -3.95) {Quantize\\[-1pt]\scriptsize $\mathrm{round}(\cdot / \Delta)$};

\coordinate (dxtap) at (8.63, -1.77);
\node[dotj] at (dxtap) {};
\draw[flowarrow] (ldcoder.east) -- node[above, sig] {$r[i]$} (dqadd.west);
\draw[flowarrow] (dqadd.east) -- node[above, sig] {$q[i]$} (dscale.west);
\draw[flowarrow] (dscale.east) -- (ddsub.west);
\draw[flowarrow] (ddsub.east) -- (lxout);
\draw[flowarrow] (dxtap) |- (dgss.east);
\draw[flowarrow] (dgss.west) -- (dpadd.east);
\draw[flowarrow] (dpadd.west) -- (dpround.east);
\draw[flowarrow] (dpround.north) -- node[left, sig, pos=0.50] {$\hat{q}[i]$} (dqadd.south);

% Vertical bitstream bridge between Encoder and Decoder
\draw[flowarrow, line width=1.05pt, draw=lpteal] (lecoder.south) -- (8.58, 0.66) -| (ldcoder.north);
\node[fill=lpbg, inner sep=2.5pt, font=\scriptsize\sffamily\bfseries, text=lpteal, align=center] at (5.02, 0.66) {Compressed Bytes\\[-1pt]\normalfont\scriptsize\color{lpgray}$\text{chunk\_key} + \text{bits}(r)$};

% Perimeter dither u[i] routing: direct drop from prng.south -> eadd.north, left bus -> edsub/epadd, right bus -> Decoder
\draw[ditharrow] (prng.south -| eadd.north) -- node[pos=0.62, right, font=\scriptsize, text=lpamber] {$u[i]$} (eadd.north);
\draw[ditharrow] (prng.west) -- (-0.28, 7.65) -- (-0.28, 1.74) -| node[pos=0.80, right, font=\scriptsize, text=lpamber] {$u[i]$} (edsub.south);
\draw[ditharrow] (1.15, 1.74) -| node[pos=0.80, right, font=\scriptsize, text=lpamber] {$u[i]$} (epadd.south);

\draw[ditharrow] (prng.east) -- (10.35, 7.65) -- (10.35, -0.58) -| node[pos=0.78, left, font=\scriptsize, text=lpamber] {$u[i]$} (ddsub.north);
\draw[ditharrow] (10.35, -0.58) -- (10.35, -5.01) -| node[pos=0.80, right, font=\scriptsize, text=lpamber] {$u[i]$} (dpadd.south);

\node[lbl, align=center] at (5.02, -5.92) {Amber $+$ and $-$ nodes add $u[i]$ before rounding and subtract the exact same $u[i]$ on decode\\($\hat{x}[i] = q[i]\Delta - u[i]$), eliminating bias while keeping $|\hat{x}[i]-x[i]| \le \Delta/2$.};
""" + TIKZ_POSTAMBLE

CASCADE_2D_PREAMBLE = r"""\documentclass[tikz,border=-1pt]{standalone}
\usepackage{amsmath,mathtools}
\usepackage{unicode-math}
__MATHFONT__
\usetikzlibrary{arrows.meta,positioning,calc,backgrounds}
__PALETTE__
\pagecolor{lpbg}
\tikzset{
  >=Stealth,
  flowarrow/.style={-{Stealth[length=5.5pt,width=4.2pt]}, line width=0.9pt, draw=lpink},
  lbl/.style={font=\scriptsize\sffamily, text=lpgray, align=center},
  panelhdr/.style={font=\small\sffamily\bfseries, text=lpink, anchor=west}
}

\begin{document}
\begin{tikzpicture}[background rectangle/.style={fill=lpbg}, inner frame sep=11pt, show background rectangle]
"""

CASCADE_2D_PANEL_A = r"""
% =========================================================================
% PANEL (A): 2D CASCADE ON A 4x4 TILE
% =========================================================================
\node[panelhdr] at (0, 5.55) {(a) Two-Pass Linear Prediction on a $4\times 4$ Tile (Differences Taken at Most Once)};
\fill[lpcard, rounded corners=5pt, draw=lpborder, line width=0.6pt] (0, 0.0) rectangle (12.15, 5.15);

% Stage 1: Raw 4x4 grid X[y, x]
\node[font=\footnotesize\sffamily\bfseries, text=lpink] at (1.75, 4.65) {1. Raw $4\times 4$ Tile $X[y,x]$};
\foreach \r in {0,1,2,3} {
  \foreach \c in {0,1,2,3} {
    \pgfmathsetmacro{\xx}{0.65 + \c*0.56}
    \pgfmathsetmacro{\yy}{3.72 - \r*0.56}
    \fill[lpbluefill, draw=lpborder, line width=0.5pt] (\xx,\yy) rectangle ++(0.56,0.56);
    \node[font=\tiny, text=lpink] at (\xx+0.28, \yy+0.28) {$X_{\r,\c}$};
  }
}
\draw[-{Stealth[length=4pt]}, lpgray] (0.65, 1.84) -- node[below, font=\scriptsize\sffamily] {axis $x$ (Pass 0)} (2.89, 1.84);
\draw[-{Stealth[length=4pt]}, lpgray] (0.45, 4.28) -- node[left, font=\scriptsize\sffamily, rotate=90, anchor=south] {axis $y$} (0.45, 2.04);

% Arrow Pass 0
\draw[flowarrow] (3.08, 3.16) -- node[above, font=\scriptsize\sffamily\bfseries, text=lpblue] {Pass 0} node[below, lbl] {1st diff +\\linear predict} (4.22, 3.16);

% Stage 2: Anchor column A[y] + Row residuals R^(0)[y, 1..3]
\node[font=\footnotesize\sffamily\bfseries, text=lpink] at (5.72, 4.65) {2. After Pass 0 (Rows)};
\foreach \r in {0,1,2,3} {
  \pgfmathsetmacro{\yy}{3.72 - \r*0.56}
  \fill[lpamberfill, draw=lpamber, line width=0.6pt] (4.42,\yy) rectangle ++(0.56,0.56);
  \node[font=\tiny\bfseries, text=lpink] at (4.70, \yy+0.28) {$A_{\r}$};
  \foreach \c in {1,2,3} {
    \pgfmathsetmacro{\xx}{4.58 + \c*0.56}
    \fill[lpbluefill, draw=lpblue, line width=0.5pt] (\xx,\yy) rectangle ++(0.56,0.56);
    \node[font=\tiny, text=lpink] at (\xx+0.28, \yy+0.28) {$R^{(0)}_{\r,\c}$};
  }
}
\node[lbl, text=lpamber] at (4.65, 1.56) {anchor\\levels};
\node[lbl, text=lpblue] at (6.02, 1.56) {row prediction\\residuals};

% Arrow Pass 1
\draw[flowarrow] (7.02, 3.16) -- node[above, font=\scriptsize\sffamily\bfseries, text=lpteal] {Pass 1} node[below, lbl] {along\\columns $y$} (8.16, 3.16);

% Stage 3: Final coded symbols
\node[font=\footnotesize\sffamily\bfseries, text=lpink] at (9.85, 4.65) {3. Final Coded Tile};
\fill[lpcorner, draw=lpink, line width=0.6pt] (8.36, 3.72) rectangle ++(0.56,0.56);
\node[font=\tiny\bfseries, text=white] at (8.64, 4.00) {$X_{0,0}$};
\foreach \r in {1,2,3} {
  \pgfmathsetmacro{\yy}{3.72 - \r*0.56}
  \fill[lpamberfill, draw=lpamber, line width=0.6pt] (8.36,\yy) rectangle ++(0.56,0.56);
  \node[font=\tiny, text=lpink] at (8.64, \yy+0.28) {$r^A_{\r}$};
}
\foreach \r in {0,1,2,3} {
  \foreach \c in {1,2,3} {
    \pgfmathsetmacro{\xx}{8.52 + \c*0.56}
    \pgfmathsetmacro{\yy}{3.72 - \r*0.56}
    \fill[lptealfill, draw=lpteal, line width=0.5pt] (\xx,\yy) rectangle ++(0.56,0.56);
    \node[font=\tiny, text=lpink] at (\xx+0.28, \yy+0.28) {$R^{(1)}_{\r,\c}$};
  }
}
\node[lbl, align=left, anchor=west] at (0.35, 0.58) {%
  $\bullet$ \textbf{Corner $X_{0,0}$:} 1 unpredicted value per tile. \quad
  $\bullet$ \textbf{Anchor edge $r^A_{1..3}$:} 1st difference + prediction along $y$.\\
  $\bullet$ \textbf{Interior $R^{(1)}_{y, 1..3}$:} Predicted along $y$ \emph{without} a 2nd difference (avoids doubling sensor noise variance).};
"""

CASCADE_2D_PANEL_B = r"""
% =========================================================================
% PANEL (B): CHUNK DIRECTORY & SUB-CHUNK PARTIAL READS
% =========================================================================
\node[panelhdr] at (12.65, 5.55) {(b) Sub-Chunk Directory \& Partial Byte-Range Reads};
\fill[lpcard, rounded corners=5pt, draw=lpborder, line width=0.6pt] (12.65, 0.0) rectangle (20.45, 5.15);

\node[font=\scriptsize\sffamily\bfseries, text=lpink, anchor=west] at (12.90, 4.70) {Compressed Chunk Byte Stream};
\fill[lpbox, draw=lpink, line width=0.6pt] (12.90, 3.92) rectangle (14.28, 4.48);
\node[font=\tiny\sffamily, align=center, text=lpink] at (13.59, 4.20) {Header +\\[-1pt]\texttt{chunk\_key}};
\fill[lpamberfill, draw=lpamber, line width=0.6pt] (14.28, 3.92) rectangle (15.66, 4.48);
\node[font=\tiny\sffamily, align=center, text=lpink] at (14.97, 4.20) {Lengths\\[-1pt]$\ell_0 \dots \ell_8$};

\fill[lpbox, draw=lpborder] (15.66, 3.92) rectangle (16.12, 4.48); \node[font=\tiny, text=lpgray] at (15.89,4.20) {$T_0$};
\fill[lpbox, draw=lpborder] (16.12, 3.92) rectangle (16.58, 4.48); \node[font=\tiny, text=lpgray] at (16.35,4.20) {$T_1$};
\fill[lpbox, draw=lpborder] (16.58, 3.92) rectangle (17.04, 4.48); \node[font=\tiny, text=lpgray] at (16.81,4.20) {$T_2$};
\fill[lpbox, draw=lpborder] (17.04, 3.92) rectangle (17.50, 4.48); \node[font=\tiny, text=lpgray] at (17.27,4.20) {$T_3$};
\fill[lpbox, draw=lpborder] (18.66, 3.92) rectangle (19.12, 4.48); \node[font=\tiny, text=lpgray] at (18.89,4.20) {$T_6$};
\fill[lpbox, draw=lpborder] (19.12, 3.92) rectangle (19.58, 4.48); \node[font=\tiny, text=lpgray] at (19.35,4.20) {$T_7$};
\fill[lpbox, draw=lpborder] (19.58, 3.92) rectangle (20.04, 4.48); \node[font=\tiny, text=lpgray] at (19.81,4.20) {$T_8$};
\fill[lptealfill, draw=lpteal, line width=0.8pt] (17.50, 3.92) rectangle (18.08, 4.48); \node[font=\tiny\bfseries, text=lpink] at (17.79,4.20) {$T_4$};
\fill[lptealfill, draw=lpteal, line width=0.8pt] (18.08, 3.92) rectangle (18.66, 4.48); \node[font=\tiny\bfseries, text=lpink] at (18.37,4.20) {$T_5$};

% 3x3 subchunk grid below (draw non-highlighted cells first, highlighted T4 & T5 last)
\node[font=\scriptsize\sffamily\bfseries, text=lpink, anchor=west] at (12.90, 3.30) {3$\times$3 Sub-Chunk Grid};
\foreach \tr in {0,1,2} {
  \foreach \tc in {0,1,2} {
    \pgfmathtruncatemacro{\tid}{\tr*3 + \tc}
    \pgfmathsetmacro{\gx}{13.00 + \tc*0.82}
    \pgfmathsetmacro{\gy}{2.28 - \tr*0.72}
    \ifnum\tid=4\else\ifnum\tid=5\else
      \fill[lpbox, draw=lpborder, line width=0.5pt] (\gx,\gy) rectangle ++(0.82,0.72);
      \node[font=\scriptsize\sffamily, text=lpink] at (\gx+0.41, \gy+0.36) {$T_{\tid}$};
    \fi\fi
  }
}
\foreach \tc/\tid in {1/4, 2/5} {
  \pgfmathsetmacro{\gx}{13.00 + \tc*0.82}
  \pgfmathsetmacro{\gy}{2.28 - 1*0.72}
  \fill[lptealfill, draw=lpteal, line width=0.75pt] (\gx,\gy) rectangle ++(0.82,0.72);
  \node[font=\scriptsize\sffamily, text=lpink] at (\gx+0.41, \gy+0.36) {$T_{\tid}$};
}
% Query window dashed box overlapping T4 and T5
\draw[lpamber, line width=1.15pt, densely dashed, rounded corners=1.5pt] (14.08, 1.70) rectangle (15.26, 2.15);
\node[font=\scriptsize\sffamily\bfseries, text=lpamber, anchor=west] at (15.75, 2.42) {Query window};
\node[lbl, align=left, anchor=west] at (15.75, 1.58) {Fetches \& decodes\\only \textbf{$T_4, T_5$} via\\HTTP \texttt{Range} read\\(skips 7 of 9 tiles)};
\draw[-{Stealth[length=4.5pt]}, lpteal, line width=0.85pt] (18.08, 3.88) to[out=-120,in=45] (15.48, 2.30);

\node[lbl, align=left, anchor=west] at (12.90, 0.48) {Global \texttt{chunk\_key} index keeps tile\\borders 100\% seam-free in lossy mode.};
"""

CASCADE_2D_BODY = CASCADE_2D_PREAMBLE + CASCADE_2D_PANEL_A + CASCADE_2D_PANEL_B + TIKZ_POSTAMBLE
CASCADE_2D_A_BODY = CASCADE_2D_PREAMBLE + CASCADE_2D_PANEL_A + TIKZ_POSTAMBLE
CASCADE_2D_B_BODY = CASCADE_2D_PREAMBLE + CASCADE_2D_PANEL_B + TIKZ_POSTAMBLE


def render_paper_pdf(name: str, body_tpl: str, paper_pdf_name: str) -> None:
    """Compile the combined light-mode TikZ figure directly into `paper/<paper_pdf_name>`."""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    tectonic = REPO / "tmp" / "bin" / "tectonic"
    if not tectonic.exists():
        subprocess.run([str(REPO / "scripts" / "build-paper")], cwd=REPO, check=True)
    tex_path = SCRATCH / f"{name}.tex"
    pdf_path = SCRATCH / f"{name}.pdf"
    tex_src = body_tpl.replace("__PALETTE__", LIGHT_PALETTE).replace("__MATHFONT__", "")
    tex_path.write_text(tex_src, encoding="utf-8")
    subprocess.run(
        [str(tectonic), "-X", "compile", str(tex_path), "--outdir", str(SCRATCH)],
        cwd=REPO,
        check=True,
    )
    shutil.copy2(pdf_path, REPO / "paper" / paper_pdf_name)
    print(f"Rendered paper/{paper_pdf_name} ({(REPO / 'paper' / paper_pdf_name).stat().st_size:,} B)")


def render_one(
    name: str,
    body_tpl: str,
    *,
    emit_svg: bool = True,
    dpi: int = 240,
) -> None:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tectonic = REPO / "tmp" / "bin" / "tectonic"
    if not tectonic.exists():
        subprocess.run([str(REPO / "scripts" / "build-paper")], cwd=REPO, check=True)

    for suffix, palette in [("", LIGHT_PALETTE), ("-dark", DARK_PALETTE)]:
        stem = f"{name}{suffix}"
        tex_path = SCRATCH / f"{stem}.tex"
        pdf_path = SCRATCH / f"{stem}.pdf"
        tex_src = body_tpl.replace("__PALETTE__", palette).replace(
            "__MATHFONT__", r"\setmathfont[FakeBold=1.0]{latinmodern-math.otf}"
        )
        tex_path.write_text(tex_src, encoding="utf-8")
        subprocess.run(
            [str(tectonic), "-X", "compile", str(tex_path), "--outdir", str(SCRATCH)],
            cwd=REPO,
            check=True,
        )
        if emit_svg:
            svg_path = OUT_DIR / f"{stem}.svg"
            subprocess.run(
                ["pdftocairo", "-svg", str(pdf_path), str(svg_path)],
                cwd=REPO,
                check=True,
            )
        subprocess.run(
            ["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(pdf_path), str(SCRATCH / stem)],
            cwd=REPO,
            check=True,
        )
        shutil.copy2(SCRATCH / f"{stem}.png", OUT_DIR / f"{stem}.png")

    print(
        f"Rendered {name}.{{png,-dark.png,svg,-dark.svg}} "
        f"({(OUT_DIR / f'{name}-dark.png').stat().st_size:,} B dark PNG)"
    )


def main() -> None:
    render_paper_pdf("lpcodec_signal_flow", SIGNAL_FLOW_BODY, "fig_signal_flow.pdf")
    render_one("lpcodec_signal_flow_lossless", SIGNAL_FLOW_PREAMBLE + SIGNAL_FLOW_PANEL_A + TIKZ_POSTAMBLE, emit_svg=True, dpi=240)
    render_one("lpcodec_signal_flow_lossy", SIGNAL_FLOW_PREAMBLE + SIGNAL_FLOW_PANEL_B + TIKZ_POSTAMBLE, emit_svg=True, dpi=240)
    render_one("lpcodec_signal_flow_lossless_vertical", SIGNAL_FLOW_A_VERT_BODY, emit_svg=True, dpi=240)
    render_one("lpcodec_signal_flow_lossy_vertical", SIGNAL_FLOW_B_VERT_BODY, emit_svg=True, dpi=240)

    render_paper_pdf("lpcodec_2d_cascade", CASCADE_2D_BODY, "fig_2d_cascade.pdf")
    render_one("lpcodec_2d_cascade_prediction", CASCADE_2D_A_BODY, emit_svg=True, dpi=240)
    render_one("lpcodec_2d_cascade_partial_reads", CASCADE_2D_B_BODY, emit_svg=True, dpi=240)


if __name__ == "__main__":
    main()
