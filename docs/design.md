# How `LPCodec2` Works: Mathematical Exposition, Signal Flow & Worked Examples

> **Format status (`main`):** This document gives a self-contained mathematical and visual introduction to **`LPCodec2`** (`b"LPCodec2"`, the second-generation format of **LPCodec** — *Linear Prediction Codec*), starting from concrete 1D and 2D examples and building up to general $n$-dimensional arrays while pairing standard data-compression, signal-processing, and verification terminology with plain-language definitions. The final evaluation-only `LPCodec1` (`v0.5.0`) implementation is preserved on `lpcodec1` at commit [`7d9fe95fb8fd2be2cdaf255e55f33503fce1348f`](https://github.com/OlliNiemitalo/LPCodec/commit/7d9fe95fb8fd2be2cdaf255e55f33503fce1348f).

---

## 1. Array Notation & Compression Guarantees

**Definition 1 ($n$-Dimensional Array and Flat Index).** An $n$-dimensional array $X$ of shape $(L_0, L_1, \dots, L_{n-1})$ ($0 \le n \le 15$) contains $N = \prod_{m=0}^{n-1} L_m$ elements indexed by integer coordinates $\mathbf{i} = (i_0, \dots, i_{n-1})$ with $0 \le i_m < L_m$. In standard row-major memory order, coordinate $\mathbf{i}$ sits at flat linear index

```math
I(\mathbf{i}) = \sum_{m=0}^{n-1} i_m \prod_{\ell=m+1}^{n-1} L_\ell \in \{0, \dots, N - 1\}.
```

Each element is either a **valid value** (an integer or finite IEEE 754 floating-point number) or a **missing-data marker** (`nodata`, such as `NaN` — "Not-a-Number" — over land in an ocean grid, or an integer fill value such as `-9999`).

**Definition 2 (Lossless vs. Error-Bounded White-Error Reconstruction).** Given an input array $X$, a compressor maps $X$ to a byte sequence, and the decoder reconstructs an array $\hat{X}$ of identical shape and data type:
1. **Lossless mode:** Every element of $\hat{X}$ has the **exact same binary bit pattern** as $X$ (including `-0.0` vs. `+0.0`, `±Inf`, and `NaN` payloads).
2. **Error-bounded lossy mode with unbiased white error:** Given a per-element maximum allowed error $e_{\max,\mathbf{i}} > 0$ (corresponding to quantization step size $\Delta_{\mathbf{i}} = 2 e_{\max,\mathbf{i}}$), missing-data positions are preserved exactly, and at every valid finite coordinate $\mathbf{i}$ the reconstruction error $E[\mathbf{i}] = \hat{X}[\mathbf{i}] - X[\mathbf{i}]$ satisfies:
   - **Deterministic per-sample bound:** $|E[\mathbf{i}]| \le e_{\max,\mathbf{i}}$ holds for *every* sample (never merely on average);
   - **Zero bias and zero signal correlation:** $\mathbb{E}[E[\mathbf{i}] \mid X] = 0$, which implies $`\mathbb{E}[g(X)\,E[\mathbf{i}]] = 0`$ for *every* linear or nonlinear function $g(X)$ of the true array; and
   - **Uncorrelated ("white") spatial/temporal error:** $`\mathrm{Cov}(E[\mathbf{i}],\, E[\mathbf{j}] \mid X) = 0`$ whenever $\mathbf{i} \ne \mathbf{j}$, so averaging over any region $\mathcal{R}$ of $M$ elements reduces root-mean-square compression error as $1/\sqrt{M}$.

---

## 2. Starting in 1D: Lossless Linear Prediction & Signal Flow

![1D lossless linear prediction and exact mirror reconstruction signal flow](images/lpcodec_signal_flow_lossless_vertical-dark.png)

*Figure 1(a): 1D lossless linear prediction and exact integer mirror reconstruction ($`W`$-bit two's-complement wrapping addition $`\oplus_W`$ and subtraction $`\ominus_W`$, fixed-point predictor weights $`c_1, c_2`$ in sixteenths, and prefix entropy coder scale $`k`$).*

Before considering 2D images or 4D climate cubes, Figure 1(a) traces how LPCodec compresses a **1D sequence** of $W$-bit signed integers $x[0], x[1], \dots, x[L-1]$ using **linear prediction**—estimating each step as a weighted linear combination of nearby preceding steps and encoding only the remaining difference, called the **prediction residual**—in **100% exact integer arithmetic**.

**Definition 3 ($W$-Bit Wrapping Integer Arithmetic).** Let $`\mathcal{I}_W = [-2^{W-1},\, 2^{W-1} - 1]`$ denote signed $W$-bit two's-complement integers ($`W \in \{1, \dots, 64\}`$). For any $a, b \in \mathcal{I}_W$, define **wrapping addition** $a \oplus_W b \in \mathcal{I}_W$ and **wrapping subtraction** $a \ominus_W b \in \mathcal{I}_W$ as the unique values in $\mathcal{I}_W$ congruent to $a + b$ and $a - b \pmod{2^W}$. By modular arithmetic, every pair $(u, \hat{u}) \in \mathcal{I}_W^2$ satisfies the exact cancellation identity:

```math
(u \ominus_W \hat{u}) \oplus_W \hat{u} = u.
```

### Step-by-Step 1D Signal Flow (Figure 1a)
1. **Anchor & first difference:** Store the initial value (*anchor*) $a = x[0]$, and form first differences $d[t] = x[t] \ominus_W x[t-1]$ for $t = 1, \dots, L - 1$. Taking one difference removes any large constant offset (such as `1000` or `101325 Pa`).
2. **2-step integer linear prediction (second-order autoregressive, `AR(2)`):** Estimate each difference $d[t]$ as a weighted sum of the two preceding differences $d[t-1]$ and $d[t-2]$ (with $d[0] = d[-1] = 0$) using two integer weights $(c_1, c_2)$ expressed in sixteenths (**fixed-point arithmetic** with denominator $16 = 2^4$, written `Q4`):

   $`\displaystyle \hat{d}[t] = \left\lfloor \frac{c_1\, d[t-1] + c_2\, d[t-2] + 8}{16} \right\rfloor.`$

   Adding $8$ rounds to the nearest sixteenth, and dividing by $16$ is a single 4-bit arithmetic right shift (`>> 4`) — requiring zero floating-point operations. The encoder subtracts this prediction to form the small **prediction residual** $r[t] = d[t] \ominus_W \hat{d}[t]$ and passes $r[t]$ to the **entropy coder** (§5).
3. **Exact mirror decoding:** The decoder reads $(a, c_1, c_2)$ and the residuals $r[t]$. Because $d[t-1]$ and $d[t-2]$ have already been reconstructed, the decoder evaluates the **exact same integer formula** $\hat{d}[t]$, recovers $d[t] = \hat{d}[t] \oplus_W r[t]$ without any rounding loss, and accumulates $x[t] = x[t-1] \oplus_W d[t]$ starting from $x[0] = a$.

### Concrete 1D Worked Example
Suppose a 16-bit sensor records $L = 6$ smoothly rising readings $`x = [1000,\, 1012,\, 1025,\, 1037,\, 1050,\, 1062]`$ ($W = 16$), and the encoder chooses $(c_1, c_2) = (16, 0)$, so $\hat{d}[t] = d[t-1]$:

| Index $t$ | `0` | `1` | `2` | `3` | `4` | `5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Input $x[t]$** | `1000` *(anchor $`a`$)* | `1012` | `1025` | `1037` | `1050` | `1062` |
| **1st difference $d[t] = x[t] \ominus_{16} x[t-1]$** | — | `12` | `13` | `12` | `13` | `12` |
| **Integer prediction $\hat{d}[t] = d[t-1]$** | — | `0` | `12` | `13` | `12` | `13` |
| **Encoded residual $r[t] = d[t] \ominus_{16} \hat{d}[t]$** | — | **`12`** | **`+1`** | **`-1`** | **`+1`** | **`-1`** |
| **Decoded $d[t] = \hat{d}[t] \oplus_{16} r[t]$** | — | `12` | `13` | `12` | `13` | `12` |
| **Reconstructed $x[t] = x[t-1] \oplus_{16} d[t]$** | **`1000`** | **`1012`** | **`1025`** | **`1037`** | **`1050`** | **`1062`** |

Four of the five differences collapse to `±1`, and the decoder recovers every integer bit-for-bit.

*Boundary startup & short missing-data gaps (`ShortGapKalman`):* When $t = 2$ — or immediately after a missing-data gap — only **one** past value is available while the second lag is zero. If $c_1 \ge 16$ and $c_2 < 0$, $c_2$ normally acts as a braking term, so setting the second lag to zero would overshoot. Stepping down on that single step to the matching 1-step weight $`a_1^* = \mathrm{round}(16 c_1 / (16 - c_2))`$ via a tiny 31-byte lookup table prevents overshoot with zero integer divisions and zero extra header bits. On tiles that contain missing values (`nodata`) or protected categorical holes, a 1-bit per-tile header flag selects between resetting predictor history to zero across every gap (`ZeroReset`, best at abrupt physical boundaries such as coastlines, clouds, and orbital swath edges) and **short-gap Kalman bridging** (`ShortGapKalman`) for isolated 1–2 sample detector dropouts: while a gap stays at $`G \in \{1, 2\}`$ missing samples, the predictor coasts forward using truncating-toward-zero integer predictions (snapping cleanly back to `ZeroReset` once $`G \ge 3`$ so long structural gaps never extrapolate). When valid data resumes after a 1-sample gap on a non-differenced layer, `LPCodec2` revises its unobserved estimate of the missing neighbor $`x_{t-1}`$ using the new prediction error $`v_t = x_t - \hat{x}_t`$ via the closed-form 1-step **Kalman back-smoothing** update $`\hat{x}_{t-1|t} = \hat{x}_{t-1|t-1} + \mathrm{trunc}(16 c_1 v_t / (256 + c_1^2))`$ (the exact minimum-variance revision for a 2-step linear model with one missing point, where the unknown noise variance cancels out without tracking any covariance matrix; a 2-sample gap uses the stationary 1-step correlation $`\mathrm{trunc}(c_1 x_t / \max(16 - c_2, 1))`$, and differenced passes spread $`v_t`$ evenly over $`G + 1`$ steps).

---

## 3. Moving to 2D Grids & $n$-D Sub-Chunks: Taking Differences at Most Once

![Two-pass 2D prediction cascade on a 4×4 tile](images/lpcodec_2d_cascade_prediction-dark.png)

*Figure 2(a): Two-pass linear prediction on a $`4 \times 4`$ tile $`X[y, x]`$. Pass 0 differences and linearly predicts along rows $`x`$, separating raw left-edge anchors $`A_{0..3}`$ from zero-centered row prediction residuals $`R^{(0)}`$; Pass 1 differences and predicts $`A_{0..3}`$ vertically (leaving a single raw corner $`X_{0,0}`$) while predicting $`R^{(0)}`$ vertically without a second difference.*

Flattening a 2D image into a 1D row scan throws away vertical continuity between row $y$ and row $y - 1$. Instead, LPCodec processes a 2D tile through **two sequential 1D passes** — first across rows ($x$), then down columns ($y$) — while obeying one crucial rule illustrated in Figure 2(a): **take differences at most once along every path**.

### Concrete $4 \times 4$ 2D Worked Example
Consider a $4 \times 4$ temperature or elevation tile $X[y, x] = 200 + 10y + 4x + \varepsilon_{y,x}$ with small sensor fluctuations $`\varepsilon_{y,x} \in \{-1, 0, +1\}`$:

```math
X = \begin{bmatrix} 200 & 204 & 209 & 212 \\ 210 & 214 & 218 & 223 \\ 221 & 225 & 229 & 233 \\ 230 & 234 & 238 & 242 \end{bmatrix}.
```

Applying **Pass 0** along rows $x$ with $(c_1, c_2) = (16, 0)$ yields the left anchor column $A$ and zero-centered row residuals $R^{(0)}$:

```math
A = \begin{bmatrix} 200 \\ 210 \\ 221 \\ 230 \end{bmatrix},\qquad R^{(0)} = \begin{bmatrix} 4 & +1 & -2 \\ 4 & 0 & +1 \\ 4 & 0 & 0 \\ 4 & 0 & 0 \end{bmatrix}.
```

Now **Pass 1** runs vertically along columns $y$:
1. **Left anchor column $A[0..3]$ (still raw signal levels):** Pass 1 keeps the single top-left corner $X[0, 0] = 200$, takes first differences $d^A = [10, 11, 9]^\top$, and predicts vertically ($c_1 = 16, c_2 = 0$), leaving edge residuals $r^A = [10, +1, -2]^\top$.
2. **Interior body $R^{(0)}[0..3, 1..3]$ (already zero-centered from Pass 0):** Notice that column $x = 1$ of $R^{(0)}$ is `[4, 4, 4, 4]` (the constant horizontal slope `4` at the left edge!). Predicting $R^{(0)}[y, x]$ from $R^{(0)}[y-1, x]$ with strict interior weight $c_1 = 14, c_2 = 0$ (**without** taking a second difference; e.g., $`\lfloor (14 \cdot (-2) + 8)/16 \rfloor = -2`$ at row 1, col 3) reduces $R^{(0)}$ to:

```math
R^{(1)} = \begin{bmatrix} 4 & +1 & -2 \\ 0 & -1 & +3 \\ 0 & 0 & -1 \\ 0 & 0 & 0 \end{bmatrix}.
```

Out of 16 pixels, only **one** raw corner value (`200`) remains unpredicted; every smooth horizontal and vertical slope has canceled out!

### Why Not Take First Differences Along *Every* Axis?
Suppose $X[y, x] = \mu + w[y, x]$ is a flat background plus independent measurement noise $w[y, x]$ of variance $\sigma_w^2$:
- Taking **one** horizontal difference produces $w[y, x] - w[y, x-1]$, which has variance $2\sigma_w^2$.
- If Pass 1 blindly took a **second** difference vertically, it would form $(w[y,x] - w[y,x-1]) - (w[y-1,x] - w[y-1,x-1])$, doubling variance again to **$4\sigma_w^2$** — and to **$2^n \sigma_w^2$** across an $n$-dimensional cube!
- By predicting $R^{(0)}$ with fitted weights $(c_1, c_2) \in [-31, 31] \times [-15, 15]$ *without* forced differencing, the encoder automatically picks $(c_1, c_2) \approx (0, 0)$ when residuals are uncorrelated noise (zero amplification), while on smooth 2D surfaces cascading $(1 - z_0^{-1})(1 - A_0)(1 - A_1)$ automatically supplies diagonal neighbor coupling (such as $X[y-1, x-1]$) — spanning $4 \cdot 3^{n-1} - 1$ causal neighbors in $n$ dimensions when Pass 0 applies first-order differencing ($3^n - 1$ for non-differenced `AR(2)` cascades) using only $2n$ integer weights and leaving **at most one scalar corner** per sub-chunk.

![Sub-chunk directory and partial HTTP byte-range reads](images/lpcodec_2d_cascade_partial_reads-dark.png)

*Figure 2(b): Chunk header, compressed tile byte-length directory ($`\ell_0 \dots \ell_8`$), and HTTP `Range` partial read of overlapping sub-chunks ($`T_4, T_5`$) inside a $`3 \times 3`$ sub-chunk grid.*

As Figure 2(b) shows, dividing a large chunk into byte-aligned sub-chunks (`~2–32 KiB`) with a header byte-length table (`ℓ_0, ..., ℓ_{K-1}`) lets readers fetch and decode only the tiles overlapping a spatial/spectral box while parallelizing across CPU cores. When no explicit tile shape is supplied, `LPCodec2` chooses tile dimensions automatically using outlier-resistant **60th-percentile / median-absolute-deviation (`MAD`) lag-1 correlation probes** sampled with deterministic **golden-ratio Weyl multiplicative jitter** (avoiding power-of-two stride aliasing against image or spectral row lengths) so strongly correlated axes stay wide while uncorrelated axes shrink toward `1`. The chunk axis plan (`DimPlan`) can also permute axes and optionally flatten contiguous axis groups (`groups`) into a single prediction pass when beneficial.

---

## 4. Closed-Loop Subtractive Dithering: Unbiased White Error in Lossy Mode

![Closed-loop subtractively dithered lossy signal flow](images/lpcodec_signal_flow_lossy_vertical-dark.png)

*Figure 1(b): Closed-loop subtractively dithered lossy signal flow (step size $`\Delta = 2 e_{\max}`$). Shared pseudorandom dither $`u[i] \in [-\Delta/2, +\Delta/2)`$ is added before uniform scalar quantization and subtracted on decode ($`\hat{x}[i] = q[i]\Delta - u[i]`$), while both linear prediction and entropy coding condition on the known $`u[i]`$ sequence.*

Suppose a scientist allows a maximum pointwise error $e_{\max} = \Delta / 2$ (quantization step size $\Delta = 2 e_{\max}$). Why not use ordinary **uniform scalar quantization** — simply rounding every number to the nearest multiple of $\Delta$, $\hat{x}_{\text{round}}[i] = \Delta \cdot \mathrm{round}(x[i]/\Delta)$?

On a gentle slope $`x[t] = 10.00 + 0.25\,t`$ with $\Delta = 1.0$ ($e_{\max} = 0.5$), ordinary scalar quantization flattens three consecutive samples `[10.00, 10.25, 10.50, 10.75, 11.00]` onto `[10, 10, 10, 11, 11]` — turning real physical gradients into flat stair-steps (*terracing*) and locking errors deterministically to the signal so averaging repeated or neighboring pixels cannot reduce bias.

### Exact Mathematical Mechanism (Figure 1b)
Let $U[i] \sim \mathrm{Uniform}[-\Delta/2, +\Delta/2)$ be a pseudorandom offset (*dither*) generated deterministically from a 128-bit `chunk_key` (chosen independently of the data) and the element's chunk-global flat index $I(\mathbf{i})$ via the counter-based `Threefry-4x32-12` pseudorandom generator. **Subtractive dithering** quantizes (rounds) the dither-shifted value and subtracts the exact same offset during decoding:

```math
q[i] = \mathrm{round}\!\left(\frac{x[i] + U[i]}{\Delta}\right), \qquad \hat{x}[i] = q[i]\Delta - U[i].
```

**Why this guarantees bounded, unbiased, input-independent white error (Schuchman 1964; Zamir & Feder 1992):**
1. **Strict deterministic bound:** Because $\mathrm{round}(z)$ differs from $z$ by at most $1/2$, we have

   $`\displaystyle |\hat{x}[i] - x[i]| = \Delta \left| \mathrm{round}\!\left(\frac{x[i] + U[i]}{\Delta}\right) - \frac{x[i] + U[i]}{\Delta} \right| \le \frac{\Delta}{2} = e_{\max}`$

   for **every** value of $U[i]$ — the worst-case bound never loosens!
2. **Exact uniform error independent of $x$:** Fix *any* real number $x[i]$. As $U[i]$ sweeps uniformly across an interval $`[x[i] - \Delta/2,\, x[i] + \Delta/2)`$ of width $\Delta$, the rounding remainder $(x[i] + U[i]) - q[i]\Delta$ wrap once around $[-\Delta/2, +\Delta/2)$ with constant density $1/\Delta$. Thus $E[i] = \hat{x}[i] - x[i] \sim \mathrm{Uniform}[-\Delta/2, +\Delta/2)$ independently of $x[i]$, giving $\mathbb{E}[E[i] \mid X] = 0$, $\mathrm{Var}(E[i] \mid X) = \Delta^2 / 12$ (the exact same mean-square error as ordinary rounding!), and $\mathrm{Cov}(E[i], E[j] \mid X) = 0$ for $i \ne j$.
3. **Closed-loop dither-conditioned prediction & automatic Wiener attenuation (Figure 1b):** If a linear predictor ran blindly on the dithered integers $q[i]$, random dither nudges would flip $q[i]$ back and forth by $\pm 1$. Because **both encoder and decoder know $U[i]$**, both subtract $`U[<i]`$ from past values to predict $\hat{y}[i]$ from clean history $`\hat{x}[<i]`$, then add the *current* known $+U[i]$ before rounding to form the integer guess $\hat{q}[i] = \mathrm{round}((\hat{y}[i] + U[i])/\Delta)$ and transmit $r[i] = q[i] - \hat{q}[i]$. Crucially, fitting the `Q4` predictor weights directly on the *noisy dither-subtracted reconstruction* $`\tilde{y}`$ (rather than the unquantized input $x$) automatically yields the **Errors-in-Variables Wiener predictor** $`(R_X + \frac{\Delta^2}{12} I)^{-1}\mathbf{r}_X`$ at **zero extra wire bits** — attenuating predictor weights at coarse tolerances so quantization noise is never amplified.
4. **Exact antithetic symmetry, division-free integer dither & `Relative` default:** On odd-step integer grids ($`s = 2k + 1`$), `LPCodec2` maps each 64-bit random word into $`[-k, +k]`$ via a single high-half multiply (`(r64 * s) >> 64`, zero modulo division); on floating-point grids, dyadic odd numerators $`2d + 1 - 2^b`$ guarantee **exact antithetic symmetry** (complementing all random bits $`r \leftrightarrow \lnot r`$ negates $U[i]$ identically, ensuring exact zero mean). By default, `DitherMode::Auto` applies subtractive dithering to `Absolute` and `AbsAndRel` modes while leaving `Tolerance::Relative` bit-rounded (preserving clean trailing mantissa zeros); callers wanting spatially white error on relative-tolerance arrays opt into `DitherMode::AutoWithRelative` / `SeededWithRelative`, which dithers significands in pure integer arithmetic across power-of-two exponent boundaries. Exact zero values are not exempted from dithering by default (`preserve_zero_in_lossy = false`) so error stays unbiased across `0`, though callers can opt in when exact zeros must stay untouched.

### Concrete 1D Lossy Worked Example ($\Delta = 1.0$, $e_{\max} = 0.5$, Linear Predictor $\hat{y}[t] = 2\hat{x}[t-1] - \hat{x}[t-2]$)

| Sample $t$ | `0` | `1` | `2` | `3` | `4` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **True ramp $x[t]$** | `10.00` | `10.25` | `10.50` | `10.75` | `11.00` |
| **Undithered $\mathrm{round}(x[t])$** *(terraced!)* | `10.00` | `10.00` | `10.00` | `11.00` | `11.00` |
| **Shared dither $u[t] \in [-0.5, +0.5)$** | `+0.10` | `-0.35` | `+0.30` | `-0.20` | `+0.15` |
| **Quantized integer $q[t] = \mathrm{round}(x[t] + u[t])$** | `10` | `10` | `11` | `11` | `11` |
| **Reconstructed $\hat{x}[t] = q[t] - u[t]$** *(error $`\le 0.5`$)* | **`9.90`** | **`10.35`** | **`10.70`** | **`11.20`** | **`10.85`** |
| **Dither-aware guess $\hat{q}[t] = \mathrm{round}(\hat{y}[t] + u[t])$** | — | — | `11` | `11` | `12` |
| **Transmitted residual $r[t] = q[t] - \hat{q}[t]$** | — | — | **`0`** | **`0`** | **`-1`** |

Notice at $t = 2$: even though $u[2] = +0.30$ flipped $q[2]$ up from `10` to `11`, the dither-aware predictor *knew* $u[2] = +0.30$ and also guessed $\hat{q}[2] = 11$, emitting residual **`r[2] = 0`** while reconstructing $\hat{x}[2] = 11 - 0.30 = 10.70$!

### Subtractive vs. Additive Dithering Near Zero

![Subtractive versus additive dithering near zero](images/subtractive_vs_additive_dither_vertical-dark.png)

*Figure 3: Subtractive dithering ($`\hat{r} = Q_\Delta(r + U) - U`$) vs. uniform and triangular additive (non-subtractive) dithering ($`\hat{r} = Q_\Delta(r + V)`$) near zero. Top panel (a): conditional mean-squared error at a fixed quantization step $`\Delta`$. Bottom panel (b): normalized mean-squared error $`\mathrm{MSE}/\sigma^2`$ at matched compressed entropy rate $`R`$ (bits/sample) on zero-mean Gaussian residuals $`R_{\text{res}} \sim \mathcal{N}(0, \sigma^2)`$, compared against the theoretical minimum $`(2^{2R} - 1)^{-1}`$ of any unbiased, source-uncorrelated compressor.*

Geometrically, subtractive dithering $`\hat{r} = Q_\Delta(r + U) - U`$ shifts the entire reconstruction grid $`\{k\Delta\}`$ by $`-U`$, moving the level away from `0` so that even at $`r = 0`$ the error variance is $`\Delta^2 / 12 \approx 0.0833\,\Delta^2`$. By contrast, **additive (non-subtractive) dithering** $`\hat{r} = Q_\Delta(r + V)`$ does not subtract $`V`$ at the decoder, keeping reconstruction levels pinned on $`\{k\Delta\}`$ — including an exact level at `0`:

- **At fixed step size $`\Delta`$ (panel a):** With **uniform additive dithering** ($`V \sim \mathrm{Uniform}[-\Delta/2, +\Delta/2)`$), $`\hat{r}`$ is unbiased with conditional mean-squared error $`|r|(\Delta - |r|)`$ for $`|r| \le \Delta/2`$. Inside the narrow strip $`|r| < 0.0918\,\Delta`$ (or Gaussian residuals with $`\sigma < 0.1236\,\Delta`$), keeping a level at `0` gives lower mean-squared error than subtractive dithering (reaching `0` at $`r = 0`$), at the cost of strong signal-dependent variance modulation up to $`\Delta^2/4`$ ($`3\times`$ higher at $`|r| = \Delta/2`$; phase average $`\Delta^2/6 = 2\times`$) and $`2\times`$ wider peak error ($`\pm\Delta`$ vs. $`\pm\Delta/2`$). Removing that variance modulation without subtracting dither requires **triangular additive dithering** ($`V_1 + V_2 \in [-\Delta, +\Delta]`$), which incurs $`\Delta^2/4 = 3 \times (\Delta^2/12)`$ everywhere — even at $`r = 0`$ — and cannot compress below $`1.061`$ bits/sample.
- **At matched compressed bitrate $`R`$ (panel b) & in predictive coding:** Because the decoder knows $`U`$, subtractive dithering codes at conditional entropy $`H(Q \mid U) \propto \sigma/\Delta`$, whereas uniform additive dithering codes unconditional $`H(Q) \propto (\sigma/\Delta)\log_2(\Delta/\sigma)`$. Affording a much finer $`\Delta`$ at the same bitrate, subtractive dithering achieves **`1.7×–3.3×` lower mean-squared error** down to $`R^* \approx 0.102`$ bits/sample — sitting within `1.4×–1.7×` at $`R \ge 1`$ bit/sample of the gray dashed **white-error limit** $`(2^{2R}-1)^{-1}`$ (from $`R \ge \tfrac{1}{2}\log_2(1 + \sigma^2/D)`$, the theoretical minimum error of *any* unbiased, input-uncorrelated compressor of any dimension, which crosses $`\sigma^2`$ at $`R = 0.5`$ and diverges as $`R \to 0`$ because outputs are not shrunk toward `0`; both dithered curves already exceed $`54.4\,\sigma^2`$ at $`R^*`$). Moreover, in closed-loop integer prediction on a flat plateau $`x_t \equiv (k + f)\Delta`$ ($`0 < f < 1`$), $`\hat{x}_{t-1} \in \Delta\mathbb{Z}`$ shifts the closed-loop residual to $`+f\Delta`$ or $`-(1-f)\Delta`$, erasing additive dithering's zero-level advantage on non-integer plateaus; only when the **signal itself** sits on an exact-zero background ($`x_i \equiv 0`$) does keeping an unshifted `0` level avoid $`\Delta^2/12`$ background noise (`preserve_zero_in_lossy = true`).

### Breaking Below 1 Bit/Sample & Adapting Locally Without Lookup Tables (Phase 1B)
Four integer mechanisms in `LPCodec2` push dithered and multi-band compression further without altering reconstructed values or adding lookup tables:
1. **Dither-distance partitioning & boundary-sign prediction (`PIPE`):** Both encoder and decoder know how close $(\hat{y}[i] + u[i])/\Delta$ landed to the nearest half-integer rounding line ($d_{\text{bound}}[i] \in [0, 128]$ in `1/256`-step units). A 1-byte cutoff $\tau = \max_{r[i] \ne 0} d_{\text{bound}}[i]$ skips all safe bin-center samples ($d_{\text{bound}}[i] > \tau$) in **`0` bits**, flips residual signs toward the nearest boundary (`>95%` of small boundary crossings map to `+1`), and codes the remaining boundary-adjacent samples across three forward-streaming distance bands (`[0..8]`, `[9..32]`, `[33..τ]`) using run-length subexponential coding — breaking well below `1 bit/sample` on smooth fields without arithmetic-coding tables.
2. **Shift-add exponential smoothing (`EMA`, a fixed-gain steady-state 1D Kalman smoother):** At coarse error tolerances where two noisy history samples carry substantial quantization variance, each axis can select a 1-register shift-add running average $`\hat{y}_t = s_{t-1}`$, $`s_t = s_{t-1} + \lfloor(\tilde{y}_t - s_{t-1} + 2^{m-1}) / 2^m\rfloor`$ ($`m \in \{1, 2, 3\}`$, averaging `3–15` samples with zero multiplications). Mathematically, feeding back its own smoothed state with fixed gain $`\alpha = 2^{-m}`$ makes this running average a steady-state 1-dimensional (local-level) Kalman filter for a smooth signal observed through additive white quantization noise, without any online covariance-matrix updates.
3. **Chunk-level *heteroscedastic* step maps (`ExactSlices` & continuous $C^0$ `SmoothKnot`) and continuous read-plus-shot-noise *companding* (`FloatShotCompand`):** When measurement uncertainty $\sigma_i$ varies across spectral bands, acquisition epochs, or smooth 2D/3D spatial footprints (*heteroscedastic* noise, in contrast to constant *homoscedastic* noise), `LPCodec2` stores a single compact step description (`ChunkLossySpec`) in the chunk header — choosing between exact per-slice steps (`ExactSlices`) and linearly interpolated `1/16`-octave (`Q4`) control knots spaced every `8` or `16` samples (`SmoothKnot`) — so each sub-chunk pays only `4` framing bits, smooth backgrounds never suffer rectangular noise jumps at tile borders, and compressed chunks can be re-tiled 10 times without needing the original `σ` map (`0.000000` extra drift). On floating-point arrays, `Q4` steps are evaluated with zero floating-point math by adding `level << (mantissa_bits - 4)` directly to the base IEEE 754 bit pattern (`float_q4_sbits`), and closed-loop prediction converts from a shared fine coordinate frame to each sample's local step without integer division using a 16-entry `Q24` reciprocal lookup table (`inv_16_plus_r_q24`). For sensors combining a constant dark-noise floor with brightness-proportional photon shot noise (`max(abs_err, rel_err * |x|)`), an 8-line integer-only **companding** curve (nonlinearly compressing wide signal dynamic range so step sizes match local detector noise) transitions continuously from uniform `soft_ieee_mul_i64` steps below a knee amplitude to bit-shifted IEEE 754 logarithmic steps on bright peaks without falling back to raw 32-bit floats. (Missing or negative entries in `noise_sigma_map`/`max_error_map` reject fast by default under `InvalidMapEntryPolicy::Error`, or can be treated as lossless under `InvalidMapEntryPolicy::Lossless`.)
4. **Reference-band prediction (`ChannelRef`):** On multispectral and multi-variable cubes, each channel $c$ can predict from its best-correlated earlier band $0 \le \text{ref}_c < c$ rather than only $c - 1$.

### Physical Domain Bounds (`[min, max]`, Non-Negative `≥ 0`, and Strictly Positive `> 0`)
Many quantities have physical range limits — rainfall, chemical concentrations, and photon counts cannot be negative ($\ge 0$); absolute temperatures in kelvin and matter densities are strictly positive ($> 0$); and surface albedo or cloud fraction lies in $[0, 1]$. Under additive subtractive dithering $\tilde{x}[i] = q[i]\Delta - U[i]$, a sample within $\Delta/2$ of a lower limit $x_{\min}$ can receive a positive random draw $U[i] > x[i] - x_{\min}$ and reconstruct slightly below $x_{\min}$.

`LPCodec2` supports optional chunk-level domain bounds (`ValidRange`: `NonNegative`, `StrictlyPositive`, or `[x_min, x_max]`) in a **single pass with zero compression reruns and zero per-pixel escape bits**:
- A 1-bit lossy chunk-header flag optionally stores `x_min` and/or `x_max` as exact integer or IEEE 754 total-order bit patterns (`0` floating-point instructions on decode; `-0.0` canonicalized to `+0.0` when $x_{\min} = +0.0$).
- Both encoder lattice selection and decoder reconstruction clamp valid finite values via $`\hat{x}[i] = \min(x_{\max},\, \max(x_{\min},\, \tilde{x}[i]))`$ while leaving `nodata` sentinels and `±Inf` untouched.
- **Contractive error bound & interior white error:** Whenever $x[i] \in [x_{\min}, x_{\max}]$, clamping onto $[x_{\min}, x_{\max}]$ never increases distance to $x[i]$ ($|\hat{x}[i] - x[i]| \le |\tilde{x}[i] - x[i]| \le e_{\max,i}$), leaves every interior point $`x[i] \in [x_{\min} + \Delta/2,\, x_{\max} - \Delta/2]`$ with **100% unchanged uniform white error**, and preserves **zero-additional-error re-tiling** (`reencode_preserving_dither`) even on clamped boundary pixels. *Statistical note:* Inside the thin $\Delta/2$ boundary strip $[x_{\min}, x_{\min} + \Delta/2)$, forbidding errors below $x_{\min} - x[i]$ necessarily introduces a small upward truncation bias $\le \Delta/8$; datasets such as sky-subtracted astronomy images where regional averages around `0` must stay strictly unbiased should leave range clamping off.

---

## 5. Entropy Coding with Prefix Codes: Concrete Example & Single-Pass Scale Selection

After linear prediction, most prediction residuals $r$ are small signed integers near `0`, with occasional larger jumps at physical edges. **Entropy coding** compresses these integers losslessly by assigning shorter bit sequences to high-probability small values and longer bit sequences to rare large values, approaching Shannon's information-theoretic limit (*entropy*). Specifically, LPCodec uses table-free **prefix codes**—instantaneous variable-length bit codes in which no valid codeword is the beginning (*prefix*) of any other codeword, allowing the decoder to read bits sequentially without lookup tables.

**Definition 4 (Signed Bit Depth & Bounded Subexponential Code).** For a $W$-bit signed integer $r \in \mathcal{I}_W$, define its **signed bit depth** $`b(r) \in \{0, \dots, W\}`$ as $b(0) = 0$, $b(-1) = 1$, and for $`r \notin \{0, -1\}`$ the smallest $b \ge 2$ such that $r \in [-2^{b-1}, 2^{b-1} - 1]$. Given a scale parameter $`k \in \{0, \dots, W - 1\}`$:
- **Small bucket ($b(r) \le k$):** write a single `0` bit followed by the low $k$ two's-complement bits of $r$ (**$k + 1$ bits** total).
- **Larger buckets ($k < b(r) < W$):** write $b(r) - k$ ones followed by a `0` stop bit, then the low $b(r) - 1$ two's-complement bits of $r$ (**$2b(r) - k$ bits** total; bit $b - 2$ already determines the sign because $r$ did not fit in $b - 1$ bits).
- **Maximum width ($b(r) = W$):** write $W - k$ ones (no stop `0` needed) plus the low $W - 1$ bits (**$2W - k - 1$ bits**, so $k = W - 1$ takes exactly $W$ bits for every symbol).

### Worked Bit-Coding Example ($W = 8$, $k = 2$ on `r = [0, -1, 2, -19]`)

| Residual $r$ | 8-bit two's complement | Bit depth $b(r)$ | Prefix + suffix ($k = 2$) | Length |
| :---: | :---: | :---: | :---: | :---: |
| `0` | `00000000` | `0` ($\le 2$) | `0` + `00` | `3` bits |
| `-1` | `11111111` | `1` ($\le 2$) | `0` + `11` | `3` bits |
| `+2` | `00000010` | `3` ($> 2$) | `10` + `10` *(bit 1 = `1` $`\implies`$ sign bit 2 = `0`)* | `4` bits |
| `-19` | `11101101` | `6` ($> 2$) | `11110` + `01101` *(bit 4 = `0` $`\implies`$ negative bit 5 = `1`)* | `10` bits |

*Sign-recovery check:* For $b \ge 2$, minimal two's-complement width means bit $b - 1$ is always the exact opposite of bit $b - 2$: for `+2 = 0...010` ($b = 3$), bit $1 = 1 \implies$ sign bit $2 = 0$; for `-19 = 1...101101` ($b = 6$), bit $4 = 0 \implies$ sign bit $5 = 1$. Thus dropping bit $b - 1$ loses zero information!

Each layer also compares this subexponential code (Howard & Vitter, 1994) against **escape-bounded Golomb–Rice coding** — which maps $0, -1, +1, -2, +2, \dots \mapsto 0, 1, 2, 3, 4, \dots$ ($z(r) = 2r$ for $r \ge 0$, $-2r - 1$ for $r < 0$) and divides $z(r)$ by $2^k$ for quotients $< 16$, saving `1.5%–2.9%` on pure bell-curve sensor noise — and picks the smaller with a 1-bit header flag.

### Finding the Exact Optimal $k$ in One Pass
Let $n_b$ be the count of residuals with bit depth $b$ ($\sum_{b=0}^W n_b = M$) and $A_k = \sum_{b=k+1}^W n_b$ be the tail count above $k$. Lowering $k$ to $k - 1$ saves $1$ bit on the $M - A_{k-1}$ residuals with $b < k$ and adds $1$ bit on the $A_k$ residuals with $b > k$:

```math
B(k - 1) - B(k) = A_k + A_{k-1} - M.
```

Because $A_k$ increases monotonically as $k$ decreases, $B(k - 1) - B(k)$ is non-decreasing (`discrete convexity`), so stepping $k$ down from $W - 1$ in $O(W)$ integer additions finds the global minimum immediately. Moreover, shifting magnitudes right by $s$ bits for coarser precision tiers shifts optimal $k$ down by $s$ and subtracts $s$ bits from every codeword ($\ell(z \gg s, k - s, W - s) = \ell(z, k, W) - s$), allowing one compact histogram (`DualEntropyHist`) to optimize both precision tiers and $k$ in a single pass.

---

## 6. Unified Categorical Values, Arbitrary `1`–`64`-Bit Integers, IEEE 754 Floats & Verification

- **Multi-dimensional binary mask coding (`decode_mask`):** Boolean masks for missing data (`nodata`), constant backgrounds, sparse zero layers, lossy outliers, Gray bit-planes, and categorical runs all share one compact coder that chooses between raw bits, `Subexp` run-length coding (`RLC`), and **2D/N-D stride-XOR pre-filtering + RLC** (XORing each element with its neighbor one row, plane, or slice earlier so solid 2D/3D regions collapse into long zero runs).
- **Unified categorical values — pure classification, 3D segmentation & mixed continuous+categorical arrays (`categorical.rs`, [categorical_values_study.md](./experiments/categorical_values_study.md)):**
  In both pure classification/segmentation volumes (where every integer represents an unordered class, organ, organelle, or crop label) and mixed continuous rasters carrying multiple exact discrete states (for example, `0` = dry air, `-180` = `-1.80 °C` sea-ice freezing cap, and multiple cloud/water/snow quality codes alongside continuous measurements), subtracting unordered codes breaks linear prediction. `LPCodec2` unifies both regimes through an optional chunk-header dictionary (`ChunkCategoricalDict`, up to `4,096` distinct values), which is also **auto-discovered** on pure lossless categorical chunks via a fast two-stage probe (first checking exact neighbor-equality probability $`\ge 0.45`$ so continuous arrays abort in `< 40 µs`, then verifying low distinct symbol count before scanning):
  - **Pure classification & 3D segmentation (`2 <= K <= 256` active categories per sub-chunk):** Orders axes by exact neighbor-equality probability, references active sub-chunk categories from the chunk dictionary via sorted gap deltas plus a **Lehmer-code permutation** (recovering frequency-sorted ranks in minimal bits), and chooses between **Gray-coded bit-planes** (when $`K \le 32`$, letting stride-XOR + RLC compress spatial parcels) and **3D causal neighbor-match coding** — carrying horizontal `same_left` runs seamlessly across row starts and `nodata` spans, checking 3D `(left, above, prev_slice)` causal neighbor matches, excluding those 1–3 distinct causal neighbors from the remaining mismatch alphabet (`0` bits when only 1 class remains), and coding remaining frequency-sorted mismatch ranks with LPCodec's zero-table `Dual(Subexp | Rice+Esc16)` coder (matching Zipf/Pareto and geometric tails within `< 1%` of Shannon entropy at `16K` and outperforming canonical Huffman and adaptive range coding on `512`-element partial-read tiles) — reaching **`71.29×`** on 671-region `uint32` `allen_brain_ccfv3_3d` (vs. `36.03×` `Zstd-3` and `25.82×` `Pcodec-8`), **`69.17×`** on `janelia_organelle_seg_3d`, **`30.69×`** on `esa_worldcover_2d`, **`28.62×`** on 62-organ `totalseg_ct_organs_3d`, **`26.11×`** on `hls_s30_fmask_3d`, and **`8.90×`** on 75-crop `usda_cdl_crops_3d`.
  - **Mixed continuous + multiple `categorical_values` (lossless & lossy):** Callers can list any `1..=4,096` categorical values (`EncodeConfig::categorical_values`) to keep 100% bit-exact alongside continuous lossless or lossy values. Continuous linear prediction resets cleanly across categorical boundaries (`ZeroReset`, capturing `>= 99.7%` of oracle known-history boundary coding while avoiding catastrophic spikes on non-physical codes), lossy quantization enforces exact bidirectional membership ($\hat{x}_i \in \mathcal{C} \iff x_i \in \mathcal{C}$, zero corrupted or false categories), compressed size drops by **`-28%` to `-83%`** vs. multi-value raw `pt_words`, and `reencode_preserving_dither` re-tiles 10 times with **`0.000000` extra drift**.
- **Arbitrary `1`–`64`-bit packed integers (`int1..int64`, `uint1..uint64`):** Beyond standard byte-width integers (`int8`–`uint64`), `LPCodec2` natively encodes and decodes signed and unsigned integers of **any bit width $`W \in \{1, \dots, 64\}`$** (`Dtype::IntBits(W)` / `Dtype::UintBits(W)`) packed least-significant-bit-first into $\lceil N W / 8 \rceil$ bytes (`4`-bit escape tag + `6`-bit width in the chunk header; `0` extra header bits on standard `8/16/32/64`-bit types). This covers **machine-learning low-bitwidth quantized arrays** (`int4`/`uint4` 4-bit weights and foundation-model embeddings, `int2`/`uint2` 2-bit and ternary representations, `int3`/`int6`, and 1-bit `uint1` masks) as well as **non-byte scientific sensor bit depths** (`10`-, `12`-, and `14`-bit camera, satellite, and CT converters and `24`-bit acoustic/seismic streams), competing $W$-bit wrapping prediction against `Palette` coding while bounding worst-case raw fallback against the true packed size $\lceil N W / 8 \rceil$.
- **Integer-only handling of floating-point arrays:** An IEEE 754 floating-point number packs `(1 sign bit, exponent bits, significand/mantissa bits)`. Rather than running floating-point hardware inside the predictor (which can round differently across CPU settings, math libraries, and microcontrollers without floating-point units), LPCodec maps floats reversibly onto signed integers by stripping shared trailing zero mantissa bits, collapsing unused exponent ranges near zero, emulating decimal scale factors (`0.0001`, `0.01`) in pure 64/128-bit integer arithmetic (`soft_ieee_mul_i64`), or splitting signs from median-centered log-magnitudes on zero-crossing oscillatory waves.
- **Encoder speed/compression presets (`Effort::Fast`, `Effort::Default`, `Effort::Best`), cloud partial reads & on-the-fly type conversion:** All three encoder presets produce the **exact same wire format** (`~155 MB/s` single-threaded / `~728 MB/s` 18-thread lossless decode at `209.5 MB/s` `Fast` 18-thread encode; `~76 MB/s` single-threaded / `~421 MB/s` 18-thread `±0.25σ` lossy decode, byte-identical across thread counts), with worst-case incompressible expansion capped at `10 + 4 * ndim` bytes (`+14..26 B` on `1 MiB`). Cloud readers fetch only the header-and-directory prefix (`parse_chunk_directory_prefix`), plan intersecting tiles in $O(\text{intersecting tiles})$ (`plan_box_partial_decode`), and convert tiles in small CPU cache buffers directly to a caller-chosen type (`decode_array_as`, e.g., narrowing `float32` to `float16`/`bfloat16` with `NearestEven`, `Truncate`, or per-tile deterministic `Threefry` `Stochastic` rounding — matching full-chunk vs. partial box reads bit-for-bit on a fixed tiling — or widening dithered `uint8`/`int4` directly to `float32`/`bfloat16` using unclipped integer dither reconstruction so values at `0`, `255`, or `-8..+7` remain completely free of rail clamping bias), while edge sensors concatenate pre-encoded `[1, H, W]` frames (including dithered frames sharing `derive_chunk_key`) via `mux_subchunk_frames` with zero decompression.
- **Deductive verification in Verus (proving all inputs, not just test cases):** Ordinary software tests check a finite list of arrays. At format freeze, LPCodec defines the byte-to-array decoder as a pure mathematical function (`spec_decode_array`) in [Verus](https://github.com/verus-lang/verus) and proves via automated theorem proving that for **every** possible byte slice and **every** valid array, the Rust implementation never panics, overflows, or reads out of bounds, recovers lossless inputs bit-for-bit, and satisfies $`|\hat{x}_i - x_i| \le e_{\max,i}`$ on every lossy sample — while fast floating-point encoder heuristics remain untrusted hints checked by verified integer bounds.
- **Workspace crates on `main`:**
  - **[crates/lpcodec](../crates/lpcodec)**: Formally verified **`LPCodec2`** (`b"LPCodec2"`) core crate ([docs/format_spec.md](./format_spec.md), [docs/verification.md](./verification.md)).
  - **[crates/lpcodec-lab](../crates/lpcodec-lab)**: Research and ablation crate matching `LPCodec2` ([docs/lpcodec2_guidance.md](./lpcodec2_guidance.md)).
  - **[crates/lpcodec-bench](../crates/lpcodec-bench)**: Benchmark runner across the **77-array (`636.6 MB`, 10-domain) development corpus** ([docs/sample_datasets.md](./sample_datasets.md)), including standard-error-calibrated `±0.25σ`, `±0.50σ`, `±1.00σ`, `VQ-Xovr`, and 13-stratum `GLOBAL-VOL` benchmarks.
  - **[crates/lpcodec-zarrs](../crates/lpcodec-zarrs)**, **[crates/lpcodec-py](../crates/lpcodec-py)**, **[crates/lpcodec-wasm](../crates/lpcodec-wasm)**, **[crates/lpcodec-cli](../crates/lpcodec-cli)**, **[crates/lpcodec-capi](../crates/lpcodec-capi)**, **[crates/lpcodec-micro](../crates/lpcodec-micro)**: Zarr v3, Python, WebAssembly, CLI, C99, and 32-bit `RV32IMAC` microcontroller (`1..=32`-bit sensor ADCs, `12.4 KiB` / `4.8 KiB` `.text`) packages.

