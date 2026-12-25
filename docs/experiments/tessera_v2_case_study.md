# Case Study: Holistic Zarr v3 Storage & Compression of TESSERA v2 Geospatial Embeddings with `LPCodec2`

*Reproducibly generated from [`docs/experiments/tessera_v2_case_study.json`](./tessera_v2_case_study.json) via [`scripts/update_tessera_lpcodecd_study.py`](../../scripts/update_tessera_lpcodecd_study.py) and [`scripts/render_tessera_case_study_md.py`](../../scripts/render_tessera_case_study_md.py) using formally verified `LPCodec2` (`crates/lpcodec` v2.0.0, `4,105` Verus-verified items).* 

---

## 1. Plain-Language Motivation: One `float32` Array Instead of Coupled `int8 + scale` Pairs

**TESSERA** is an Earth-observation foundation model that condenses a full year of noisy, cloud-interrupted optical (Sentinel-2) and radar (Sentinel-1) satellite passes over every `10 m × 10 m` ground pixel into a compact **`128`-number summary vector** (*embedding*). Ecologists, agronomists, and climate researchers use those pixel vectors directly for crop mapping, habitat classification, similarity search, and multi-year change detection without downloading terabytes of raw satellite bands.

**TESSERA v2** (`geotessera/TESSERA-V-2.0-2B-L`) adds **nested *Matryoshka* channel ordering**: like nested wooden dolls, the first `16`, `32`, `64`, or all `128` channels each form a complete, self-sufficient embedding (`mean = 0`, constant vector length `√128 ≈ 11.31`), so lightweight tasks only need to read the first `16` or `32` channels.

Today's public TESSERA archives store each region by splitting every pixel vector into **two coupled arrays**:
1. an `int8` array of rounded integer codes (`[-127, +127]`, `128 B/px` uncompressed), and
2. a separate `float32` array of per-pixel scale factors (`max |x_c| / 127`, `4 B/px` uncompressed), marking open-water pixels with `0` codes plus `NaN` scales.

Looking at the storage pipeline holistically reveals three practical bottlenecks in that two-array convention—and how **`LPCodec2`** (`b"LPCodec2"`, Zarr v3 codec `"lpcodec"`) resolves all three at once:

- **Precision matched to physical satellite revisit uncertainty (`2.5×–3.8×` smaller stores):** Splitting a single year's clear satellite passes into odd-numbered vs. even-numbered dates shows that natural cloud timing causes an intrinsic per-channel uncertainty of **`σ_obs ≈ 0.082–0.097`** across agricultural, estuarine, and cloudy maritime landscapes. The `int8 + scale` format (`RMSE ≈ 0.0087`, `~101–111 B/px` compressed in `dClimate`) records **`~10×` finer precision than the satellite time series itself supports**. Compressing the native `float32` embeddings directly with `LPCodec2` at **`±0.5σ_obs`** (`RMSE = 0.028`, raising total revisit variance by `< 4.2%`) shrinks pure-land storage to **`40.4 B/px`** (**`36.9 B/px`** with Matryoshka channel-graded tolerances, and **`29.5 B/px`** at `±1.0σ_obs`).
- **Simpler single-array Zarr v3 ergonomics, fast partial reads, and reader-side narrowing:** Keeping **one canonical `float32` Zarr v3 array** (`[year, band, y, x]`) eliminates dual-array metadata conventions and extra cloud HTTP requests for `scales`. Inside each Zarr chunk (`[1, 16, 128, 128]`), `LPCodec2` indexes independent `[1, 1, 64, 64]` sub-chunks (`640 m × 640 m` tiles): all-water chunks take `0 B`, coastal water sub-chunks take `1 B`, fetching a `64×64` farm parcel across `K = 32` channels reads just **`40.4 kB`** (`12×–45×` less I/O than `dClimate`), and memory-constrained Python, Rust, C, or browser WebAssembly (`zarrita.js`) clients can decode directly into `bfloat16` or `float16` (`zarr_view`, `iter_zarr_subchunks` inside an `8 KiB` buffer) without materializing `float32`.
- **Unbiased, spatially uncorrelated ("white") error via closed-loop subtractive dithering:** Ordinary coarse rounding or vector quantization snaps entire smooth fields onto identical numbers (*plateau terracing*), creating false contour steps and preventing errors from averaging out as `1/√M` over `M`-pixel parcels. `LPCodec2` adds a deterministic `Threefry-4x32-12` pseudo-random offset before rounding and subtracts the exact same offset during integer-only decoding, while conditioning its spatial predictor and zero-run coder (`PIPE`) on that shared offset—eliminating **`100%` of `LPCodec1`'s dither bitrate overhead at `0.5σ_obs`** (`40.38 B/px` dithered vs. `40.31 B/px` undithered) with **`0.000%` terracing** and **`|AC₁| ≤ 0.0005`** spatial error correlation.

---

## 2. Three Unconfounded Study Cubes & Five Downstream Evaluation Tasks

To ensure coastal water masks never distort pure-land compression numbers, [`scripts/prepare_tessera_v2_case_study.py`](../../scripts/prepare_tessera_v2_case_study.py) runs exact IEEE `float32` inference (`TF32` disabled) with official `TESSERA-V-2.0-2B-L` (`43.8M` parameters) and `TESSERA-V-2.0-2B-M` (`21.0M` parameters) across three contrasting climates (`838.9 MB` raw `float32`), paired with matching `TESSERA v1.1` cubes:

| Study Cube | Dimensions & Raw `float32` | Land Coverage | Split-Half Revisit Noise `σ_obs` | Landscape Character |
| :--- | :--- | :--- | :---: | :--- |
| **`WI Driftless` (`2019–2021`)** | `3 × 512 × 512 × 128` (`402.65 MB`) | **`100.0%` land** (`0%` water) | **`0.0972`** | Contour strip-cropped corn, soybeans, alfalfa, dairy pasture, and deciduous forest ridges around Viroqua, Wisconsin (`9` USDA crop classes, `162,507` crop rotations). |
| **`CA Delta` (`2019–2021`)** | `3 × 512 × 512 × 128` (`402.65 MB`) | **`68.1%` land** (`31.9%` water) | **`0.0816`** | Irrigated vineyards, orchards, row crops, and branching estuarine sloughs in the Sacramento–San Joaquin Delta (`16` USDA crop classes). |
| **`Cambridge UK` (`2023`)** | `256 × 256 × 128` (`33.55 MB`) | **`100.0%` land** (`0%` water) | **`0.0912`** | Cloudy maritime arable farmland (`22–43` clear Sentinel-2 passes per pixel, median `34`, following `σ_obs(n) ≈ 0.070 + 0.113 / √n`). |

Every compressed archive is scored in **bytes per valid land pixel** (`512 B/px` = `32 bits/element` uncompressed `float32`; `16 B/px` = `1 bit/element`) across five practical tasks:
1. **Pointwise & average reconstruction error (`RMSE` and `max |e|`):** Root-mean-square error and worst-case single-channel error across all valid land pixels.
2. **Non-local similarity search (`Recall@10` at `K = 16` and `K = 128`):** Fraction of true top-10 cosine-nearest-neighbor matches (at least `320 m` away, so trivial adjacent pixels are excluded) recovered from the compressed embeddings.
3. **Crop & habitat classification (`Parcel 3-NN F1` and `Linear Probe F1`):** Macro-averaged F1 score classifying contiguous USDA Cropland Data Layer field polygons (`Parcel 3-NN`) and spatially blocked held-out pixels (`Linear F1`).
4. **Multi-year crop-rotation detection (`Rotation AUC`):** Area under the ROC curve separating annual crop rotations from stable perennial orchards, forests, and wetlands across `2019 → 2020 → 2021`.
5. **Spatial statistical integrity (`Terrace %` and `Parcel Excess`):** Percentage of adjacent valid pixels rounded to bit-identical vectors (*terracing*) and the ratio of `256–511`-pixel field-average error to the ideal `RMSE / √M` white-noise decay (`1.00×` = ideal).

![TESSERA v2 first three embedding channels maps (Wisconsin and California)](../images/tessera_v2_case_study_a_maps-dark.png)

*Figure 1(a): First three `TESSERA v2` embedding channels (`[ch0, ch1, ch2]` mapped to RGB) over the `100%`-land Wisconsin Driftless cube (left) and the `31.9%`-water California Delta cube (right, where all-water `[1, 16, 128, 128]` Zarr chunks are omitted at `0` bytes).*

![TESSERA v2 archive size vs. similarity-search fidelity](../images/tessera_v2_case_study_b_fidelity-dark.png)

*Figure 1(b): Compressed archive size (`bytes / valid land pixel`; raw `float32` = `512 B/px`, lossless `float32` `LPCodec2` = `394.7 B/px` off the right edge at `Recall@10 = 1.000`) vs. non-local cosine similarity-search `Recall@10` (`K = 128` channels). The blue `LPCodec2` curves compress a single `float32` array directly with subtractive dithering (`DitherMode::Auto`), sweeping per-sample maximum error `|e_i| ≤ τ` from `0.015` (`≈ 0.16σ_obs`, matching `int8 + scale` RMSE `0.0087`) to `2.0σ_obs`; `Matryoshka-Graded` applies tighter bounds `0.32..0.85σ_obs` to leading prefix channels; `dClimate`, `Int8+Scale + LPCodec2 lossless`, and `Pre-cast bfloat16 + Blosc2` apply lossless compression after pre-quantizing `float32` to `int8 + float32 scale` (`RMSE ≈ 0.0087`) or `bfloat16` (`RMSE ≈ 0.0016`).*

![TESSERA v2 selective Matryoshka prefix and parcel byte-range I/O](../images/tessera_v2_case_study_c_io-dark.png)

*Figure 1(c): Bytes fetched from a Zarr store on Wisconsin (`100%` land, log scale) when reading either a full 1-year `512 × 512` scene on the leading `K = 16` Matryoshka channels (blue) or a single `64 × 64` (`640 × 640 m`) farm parcel on `K = 32` channels (green); bracketed labels state each representation's 128-channel `RMSE` relative to `float32` ground truth.*

![TESSERA v2 spatial plateau terracing and field-averaging error integrity](../images/tessera_v2_case_study_d_integrity-dark.png)

*Figure 1(d): Percentage of adjacent land pixels quantized to bit-identical vectors (amber, left axis) and `256–511`-pixel agricultural parcel-mean error relative to ideal `1/√M` white-noise averaging (indigo, right axis; `1.00×` = ideal independent error) across `int8 + scale` (`RMSE 0.009`), dithered vs. undithered `LPCodec2` at `±0.5σ_obs` (`|e| ≤ 0.049`, `RMSE 0.028`) and `±1.0σ_obs` (`|e| ≤ 0.097`, `RMSE 0.056`), and 2-stage `Tessera-VQ` (`0.95 B/px`, `RMSE 0.140`).*

---

## 3. Visual Comparison: First Three Channels (`[ch0, ch1, ch2]`) Across Bitrates & Methods

Because TESSERA v2 orders its `128` channels from coarse to fine, mapping the **first three channels (`[ch0, ch1, ch2]`) directly to Red, Green, and Blue** using a **single ground-truth color scale locked per site** (`2nd–98th` percentile of `FP32 Ground Truth`, nearest-pixel rendering with zero smoothing) exposes how each compression family behaves spatially from `512 B/px` down to `< 1 B/px`:

![TESSERA v2 first-three-channel RGB comparison — Wisconsin Driftless Area](../images/tessera_v2_rgb_comparison_a_wi-dark.png)

*Figure 2(a): Zoomed `128 × 128` (`1.28 × 1.28 km`) Wisconsin strip-cropping crop across 10 representations (`512 B/px` raw `float32` down to `0.95 B/px` 2-stage `Tessera-VQ`); each panel header reports storage `B/px` (`bits/element`), 128-channel `RMSE`, `Recall@10`, and adjacent-pixel `Terrace %`.*

![TESSERA v2 first-three-channel RGB comparison — California Sacramento-San Joaquin Delta](../images/tessera_v2_rgb_comparison_b_ca-dark.png)

*Figure 2(b): Matching `128 × 128` (`1.28 × 1.28 km`) California Delta crop (`NaN` estuarine sloughs in dark background) under the same 10 settings.*

Four visual regimes stand out immediately across both Wisconsin contour strip-cropping (top) and California Delta islands (bottom):
- **Indistinguishable fidelity down to `~37–40 B/px` (`LPCodec2 0.5σ` & `Matryoshka-Graded`):** Single-array `float32` `LPCodec2` at `0.5σ_obs` (`40.4 B/px` on `WI`, `45.3 B/px` on `CA`) and Matryoshka channel-graded tolerances (`36.9 B/px` on `WI`, `41.0 B/px` on `CA`) preserve subtle within-field soil/moisture gradients, narrow strip-crop borders, road networks, and shoreline transitions identically to `512 B/px` `FP32` and `101.5 B/px` `dClimate ADR-031 v2` at `2.5×–2.8×` smaller size.
- **Dithered continuous texture vs. undithered contour terracing (`~29 B/px`):** At `1.0σ_obs`, dithered `LPCodec2` (`29.5 B/px` on `WI`) replaces sub-step variations with unbiased white grain (`0.001%` terracing) that averages out cleanly across every parcel, whereas undithered `LPCodec2` (`28.8 B/px`) snaps smooth hillsides and irrigated islands into flat posterized color bands (`50.2%` terracing on `WI`, `47.9%` on `CA`).
- **Sub-bit coordinate shrinkage vs. principal-component rotation (`~9–14 B/px`):** Below `1 bit/element` (`< 16 B/px`), unrotated undithered scalar rounding (`e = 0.32`, `14.1 B/px`) washes low-amplitude channels toward zero; prepending a store-wide `128 × 128` principal-component rotation (`Global PCA + LPCodec2`, `9.2 B/px`) concentrates signal energy into leading eigen-channels so parcel colors and boundaries remain crisp at `< 10 B/px` (at the trade-off of bounding Euclidean vector error rather than individual unrotated channels).
- **Ultra-low-rate vector quantization (`Tessera-VQ`, `3.19 B/px` and `0.95 B/px`):** Fitting a two-stage `k`-means codebook per tile (`sk818/tessera-vq`) preserves overall parcel geometry and major crop colors remarkably well at **`0.95 B/px`** (`537×` compression!), while visibly discretizing smooth intra-field gradients into recurring prototype patches (`41%–44%` terracing) and blurring rare or narrow features (`Recall@10 = 0.14–0.17`).

---

## 4. Multi-Site Compression & Downstream Benchmark

### 4.1 Cross-Site Summary (`Bytes / Valid Land Pixel`)

| Storage Representation / Codec | Zarr Arrays | `WI Driftless` 4D (**100% Land**) | `Cambridge UK` 3D (**100% Land**) | `CA Delta` 4D (**31.9% Water**, Land B/px) |
| :--- | :---: | ---: | ---: | ---: |
| `FP32` Uncompressed Ground Truth | 1 | `512.0 B/px` | `512.0 B/px` | `751.9 B/px` *(raw grid)* |
| `PreCast bfloat16 + Blosc2-Shuffle` | 1 | `157.8 B/px` | `160.6 B/px` | `164.1 B/px` |
| `TESSERA Raw NPY (int8 + scale)` | 2 | `132.0 B/px` | `132.0 B/px` | `193.8 B/px` |
| `dClimate v1.1 (int8 Zstd-3 + scale Pcodec-8)` | 2 | `111.3 B/px` | `109.1 B/px` | `110.3 B/px` |
| `dClimate ADR-031 v2 (sharded int8 Zstd-1 + scale)` | 2 | `101.5 B/px` | `98.6 B/px` | `103.2 B/px` |
| **`Int8 + Scale` + Lossless `LPCodec2`** | 2 | **`67.9 B/px`** | **`72.2 B/px`** | **`68.5 B/px`** |
| **Holistic `LPCodec2` Matched-RMSE (`0.015`, Dithered)** | **1** | **`64.6 B/px`** | **`69.4 B/px`** | **`65.0 B/px`** |
| *Historical `LPCodec1 v0.5.0` `0.5σ_obs` (Dithered)* | *1* | *43.7 B/px* | *48.4 B/px* | *47.9 B/px* |
| **Holistic `LPCodec2` `0.5σ_obs` (Dithered)** | **1** | **`40.4 B/px`** | **`45.6 B/px`** | **`44.2 B/px`** |
| **Holistic `LPCodec2` Matryoshka-Graded (Dithered)** | **1** | **`36.9 B/px`** | **`41.3 B/px`** | **`40.6 B/px`** |
| **Holistic `LPCodec2` `1.0σ_obs` (Dithered)** | **1** | **`29.5 B/px`** | **`33.0 B/px`** | **`32.8 B/px`** |
| `Tessera-VQ` 2-Stage RVQ (`p=128, k=20/256`) | 4 | `3.19 B/px` | `3.58 B/px` | `4.10 B/px` |
| `Tessera-VQ` 2-Stage RVQ (`p=512, k=20/256`, Keshav 2026) | 4 | `0.95 B/px` | `1.87 B/px` | `1.07 B/px` |

On cloudy `Cambridge UK` (`22–43` clear Sentinel-2 passes per pixel), passing the per-pixel revisit uncertainty map `σ_obs(y, x) ≈ 0.070 + 0.113 / √n` directly to `LPCodec2`'s verified continuous bilinear knot mode (`noise_sigma_map`, `step_over_sigma=1.0`) allocates tighter steps (`±0.0436`) to `43`-pass clear pixels and looser steps (`±0.0470`) to `22`-pass cloudy pixels inside a single array at **`46.5 B/px`** (vs. `48.4 B/px` in `LPCodec1`).

### 4.2 Full Method Comparison — Continental `100%` Land (`WI Driftless` 4D, `402.65 MB` Raw)

| Method / Configuration | Arrays | Store Size | Land B/px (vs `f32`) | `K=16` 1-Yr I/O | `64×64` `K=32` I/O | RMSE | Parcel F1 | Linear F1 | `Recall@10` (`K=16 / 128`) | Rot. AUC | Terrace % |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | ---: |
| **FP32 Ground Truth** | 1 | 402.65 MB | **512.0 B (1.00×)** | 16,777 kB | 524 kB | 0.0000 | 0.788 | 0.624 | 1.000 / 1.000 | 0.9648 | 0.000% |
| FP32 Lossless (Pcodec-8) | 1 | 318.67 MB | 405.2 B (1.26×) | 12,879 kB | 1,618 kB | 0.0000 | 0.788 | 0.624 | 1.000 / 1.000 | 0.9648 | 0.000% |
| FP32 Lossless (LPCodec2) | 1 | 310.40 MB | 394.7 B (1.30×) | 12,557 kB | 386 kB | 0.0000 | 0.788 | 0.624 | 1.000 / 1.000 | 0.9648 | 0.000% |
| PreCast float16 + Blosc2-Shf | 1 | 155.48 MB | 197.7 B (2.59×) | 6,213 kB | 778 kB | 0.0002 | 0.788 | 0.624 | 0.997 / 0.999 | 0.9648 | 0.14% |
| PreCast bfloat16 + Blosc2-Shf | 1 | 124.06 MB | 157.8 B (3.25×) | 4,978 kB | 623 kB | 0.0016 | 0.788 | 0.624 | 0.986 / 0.991 | 0.9648 | 1.2% |
| TESSERA Raw NPY (int8 + scale) | 2 | 103.81 MB | 132.0 B (3.88×) | 103,809 kB | 2,163 kB | 0.0087 | 0.792 | 0.626 | 0.947 / 0.965 | 0.9648 | 0.27% |
| dClimate v1.1 (int8 Zstd-3 + scale Pco-8) | 2 | 87.50 MB | 111.3 B (4.60×) | 29,092 kB | 1,853 kB | 0.0087 | 0.792 | 0.626 | 0.947 / 0.965 | 0.9648 | 0.27% |
| dClimate ADR-031 v2 (sharded Zstd-1 + scale) | 2 | 79.85 MB | 101.5 B (5.04×) | 4,478 kB | 485 kB | 0.0087 | 0.792 | 0.626 | 0.947 / 0.965 | 0.9648 | 0.27% |
| dClimate ADR-031 v2 (Blosc2-Shf + scale) | 2 | 74.03 MB | 94.1 B (5.44×) | 4,258 kB | 449 kB | 0.0087 | 0.792 | 0.626 | 0.947 / 0.965 | 0.9648 | 0.27% |
| Lloyd-Max int8 + scale + Zstd-3 | 2 | 77.62 MB | 98.7 B (5.19×) | — | — | 0.0086 | 0.788 | 0.623 | 0.945 / 0.965 | 0.9648 | — |
| **Int8 + Scale + Lossless LPCodec2** | 2 | 53.40 MB | **67.9 B (7.54×)** | 3,099 kB | 109 kB | 0.0087 | 0.792 | 0.626 | 0.947 / 0.965 | 0.9648 | 0.27% |
| **Holistic LPCodec2 Matched-RMSE (0.015, Dith)** | 1 | 50.82 MB | **64.6 B (7.92×)** | 2,385 kB | 64.0 kB | 0.0087 | 0.792 | 0.623 | 0.946 / 0.964 | 0.9648 | 0.000% |
| Holistic LPCodec2 0.25σ_obs (Dithered) | 1 | 42.67 MB | 54.3 B (9.44×) | 2,034 kB | 53.5 kB | 0.0140 | 0.792 | 0.623 | 0.914 / 0.945 | 0.9648 | 0.000% |
| LPCodec2 0.5σ_obs (Undithered) | 1 | 31.70 MB | 40.3 B (12.70×) | 1,559 kB | 39.3 kB | 0.0281 | 0.788 | 0.624 | 0.849 / 0.897 | 0.9647 | 30.6% |
| **Holistic LPCodec2 0.5σ_obs (Dithered)** | 1 | 31.76 MB | **40.4 B (12.68×)** | 1,561 kB | 39.5 kB | 0.0281 | 0.788 | 0.624 | 0.843 / 0.899 | 0.9647 | 0.001% |
| ↳ same store via zarr_view(bfloat16, stoch) | 1 | 31.76 MB | 40.4 B (12.68×) | 1,561 kB | 39.5 kB | 0.0282 | 0.788 | 0.625 | 0.842 / 0.900 | 0.9647 | 1.0% |
| ↳ same store via zarr_view(float16, stoch) | 1 | 31.76 MB | 40.4 B (12.68×) | 1,561 kB | 39.5 kB | 0.0281 | 0.788 | 0.624 | 0.843 / 0.899 | 0.9647 | 0.13% |
| Holistic LPCodec2 0.5σ_obs 4D (t_chunk=3) | 1 | 30.40 MB | 38.6 B (13.25×) | 4,448 kB | 113 kB | 0.0281 | 0.788 | 0.626 | 0.845 / 0.897 | 0.9647 | 0.000% |
| **Holistic LPCodec2 Matryoshka-Graded (Dith)** | 1 | 29.03 MB | **36.9 B (13.87×)** | 1,862 kB | 44.9 kB | 0.0393 | 0.788 | 0.626 | 0.895 / 0.872 | 0.9647 | 0.001% |
| LPCodec2 1.0σ_obs (Undithered) | 1 | 22.67 MB | 28.8 B (17.76×) | 1,136 kB | 28.2 kB | 0.0561 | 0.788 | 0.623 | 0.708 / 0.800 | 0.9645 | 50.2% |
| **Holistic LPCodec2 1.0σ_obs (Dithered)** | 1 | 23.21 MB | **29.5 B (17.35×)** | 1,144 kB | 28.9 kB | 0.0561 | 0.792 | 0.628 | 0.706 / 0.804 | 0.9645 | 0.001% |
| Holistic LPCodec2 1.5σ_obs (Dithered) | 1 | 19.25 MB | 24.5 B (20.92×) | 957 kB | 24.1 kB | 0.0842 | 0.775 | 0.629 | 0.583 / 0.710 | 0.9640 | 0.001% |
| Matryoshka Block-KLT + LPCodec2 0.5σ_obs | 1 | 29.87 MB | 38.0 B (13.48×) | 1,524 kB | 38.7 kB | 0.0281 | 0.792 | 0.625 | 0.842 / 0.896 | 0.9647 | 0.000% |
| Global PCA-128 + LPCodec2 0.5σ_obs (L₂) | 1 | 23.79 MB | 30.2 B (16.93×) | 1,820 kB | 45.2 kB | 0.0281 | 0.788 | 0.624 | 0.849 / 0.893 | 0.9647 | 0.000% |
| Walsh–Hadamard WHT-16 + LPCodec (0.5σ_obs) | 1 | 34.59 MB | 44.0 B (11.64×) | 1,649 kB | 43.9 kB | 0.0279 | 0.792 | 0.623 | 0.845 / 0.898 | 0.9647 | — |
| Hybrid Tessera-VQ + LPCodec Residual (0.5σ) | 5 | 35.14 MB | 44.7 B (11.46×) | 1,970 kB | 297 kB | 0.0279 | 0.788 | 0.623 | 0.841 / 0.899 | 0.9647 | — |
| Tessera-VQ RVQ (p=128, k=20/256) | 4 | 2.51 MB | 3.2 B (160.43×) | 396 kB | 28.4 kB | 0.1343 | 0.759 | 0.612 | 0.215 / 0.243 | 0.9560 | 36.3% |
| Tessera-VQ RVQ (p=512, k=20/256) | 4 | 0.75 MB | 1.0 B (536.73×) | 254 kB | 254 kB | 0.1704 | 0.762 | 0.611 | 0.124 / 0.143 | 0.9465 | 41.1% |

### 4.3 Coastal & Estuarine Verification (`CA Delta` 4D, `31.9%` Water)

| Method / Configuration | Arrays | Store Size | Land B/px (vs `f32`) | `K=16` 1-Yr I/O | `64×64` `K=32` I/O | RMSE | Parcel F1 | Linear F1 | `Recall@10` (`K=16 / 128`) | Rot. AUC | Terrace % |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | ---: |
| **FP32 Ground Truth** | 1 | 402.65 MB | **751.9 B (0.68×)** | 16,777 kB | 524 kB | 0.0000 | 0.518 | 0.371 | 1.000 / 1.000 | 0.9113 | 0.000% |
| dClimate v1.1 (int8 Zstd-3 + scale Pco-8) | 2 | 59.10 MB | 110.3 B (4.64×) | 19,674 kB | 1,381 kB | 0.0086 | 0.520 | 0.371 | 0.952 / 0.970 | 0.9113 | 0.31% |
| dClimate ADR-031 v2 (sharded Zstd-1 + scale) | 2 | 55.26 MB | 103.2 B (4.96×) | 3,132 kB | 389 kB | 0.0086 | 0.520 | 0.371 | 0.952 / 0.970 | 0.9113 | 0.31% |
| **Int8 + Scale + Lossless LPCodec2** | 2 | 36.70 MB | **68.5 B (7.47×)** | 2,125 kB | 93.7 kB | 0.0086 | 0.520 | 0.372 | 0.952 / 0.970 | 0.9113 | 0.31% |
| **Holistic LPCodec2 Matched-RMSE (0.015, Dith)** | 1 | 34.82 MB | **65.0 B (7.87×)** | 1,626 kB | 60.5 kB | 0.0087 | 0.514 | 0.372 | 0.951 / 0.969 | 0.9113 | 0.000% |
| LPCodec2 0.5σ_obs (Undithered) | 1 | 23.66 MB | 44.2 B (11.59×) | 1,146 kB | 42.6 kB | 0.0236 | 0.513 | 0.373 | 0.873 / 0.922 | 0.9112 | 28.9% |
| **Holistic LPCodec2 0.5σ_obs (Dithered)** | 1 | 23.69 MB | **44.2 B (11.58×)** | 1,148 kB | 42.7 kB | 0.0236 | 0.512 | 0.369 | 0.878 / 0.922 | 0.9112 | 0.001% |
| **Holistic LPCodec2 Matryoshka-Graded (Dith)** | 1 | 21.72 MB | **40.6 B (12.62×)** | 1,356 kB | 47.5 kB | 0.0329 | 0.510 | 0.368 | 0.916 / 0.903 | 0.9111 | 0.001% |
| **Holistic LPCodec2 1.0σ_obs (Dithered)** | 1 | 17.58 MB | **32.8 B (15.60×)** | 855 kB | 31.8 kB | 0.0471 | 0.510 | 0.368 | 0.768 / 0.854 | 0.9108 | 0.001% |
| Global PCA-128 + LPCodec2 0.5σ_obs (L₂) | 1 | 18.14 MB | 33.9 B (15.12×) | 1,328 kB | 46.6 kB | 0.0236 | 0.514 | 0.370 | 0.879 / 0.922 | 0.9111 | 0.000% |
| Tessera-VQ RVQ (p=128, k=20/256) | 4 | 2.19 MB | 4.1 B (125.00×) | 358 kB | 28.8 kB | 0.1282 | 0.489 | 0.369 | 0.266 / 0.303 | 0.9092 | 39.9% |
| Tessera-VQ RVQ (p=512, k=20/256) | 4 | 0.57 MB | 1.1 B (477.98×) | 188 kB | 188 kB | 0.1719 | 0.460 | 0.330 | 0.149 / 0.170 | 0.8749 | 44.2% |

**Why two seemingly plausible pre-processing ideas fail (`WHT-16` and `VQ + LP`), while modular `PCA / KLT` helps under $L_2$ norms:**
- **Fixed Walsh–Hadamard rotations (`WHT-16`, `0%` gain):** A fixed data-independent mixing matrix cannot diagonalize a landscape's empirical channel covariance; by Hadamard's determinant inequality, mixing unequal-variance channels equalizes their variances *upward*, slightly increasing scalar quantization entropy while tripling worst-case per-channel error.
- **Subtracting VQ prototypes before `LPCodec` (`VQ + LP`, `+2%` to `+9%` larger):** `LPCodec2`'s 2D spatial predictor already tracks smooth within-field baselines continuously, whereas subtracting a discrete `k`-means prototype map injects sharp artificial jumps along Voronoi cell borders that cost extra residual bits to repair.
- **Data-dependent `PCA / KLT` as a modular Zarr `ArrayToArray` pre-filter (`-20%` to `-55%` bytes under Euclidean $L_2$ norms):** Rotating channels with a dataset- or shard-level eigenbasis (`Global PCA-128` or prefix-preserving `Matryoshka Block-KLT`) collapses low-variance eigen-channels into zero-runs while keeping spatial error white (`|AC₁| ≤ 0.001`). Because orthogonal rotations relax strict *per-channel* bounds (`max |e_c| ≈ 2.8 × τ`) to *vector-norm* ($L_2$) bounds, `LPCodec2` keeps channel rotations modular as optional Zarr v3 `ArrayToArray` pre-filters rather than baking `64 KiB` matrices into every chunk.

---

## 5. Vector Quantization vs. `LPCodec2`: Crossover Bitrates & `GeoRVQ`

![LPCodec2 vs. vector quantization rate vs. 128-D RMSE crossover](../images/tessera_vq_crossover_a_rmse-dark.png)

*Figure 3(a): Rate (`bytes / valid land pixel`, log scale; `16 B/px` = `1 bit/element`) vs. 128-channel `RMSE` on Wisconsin (`100%` land), sweeping `LPCodec2` per-sample tolerance `τ = 0.015 .. 1.35` (dithered `DitherMode::Auto` and undithered `DitherMode::None`, with and without a store-wide `128 × 128` `Global PCA` pre-rotation) against `Deep Multi-Stage RVQ` (`S = 1..68` residual stages), `FAISS Product Quantizer` (`M = 2..64` subspaces), and 2-stage `Tessera-VQ` (`p = 512 → 32` tile codebooks).*

![LPCodec2 vs. vector quantization rate vs. similarity-search Recall@10 crossover](../images/tessera_vq_crossover_b_recall-dark.png)

*Figure 3(b): Rate (`bytes / valid land pixel`, log scale) vs. non-local cosine similarity-search `Recall@10` (`K = 128`) across the exact same parameter sweeps.*

### 5.1 Where Vector Quantization Wins—and Where `LPCodec2` Overtakes It

**Vector Quantization (`VQ`)** compresses all `128` channels jointly by replacing each pixel vector with the index of the closest prototype in a codebook (`Tessera-VQ` stacks two `k`-means stages per tile; **Product Quantization (`PQ`)** splits the `128` channels into `M` smaller sub-vectors; **Deep Residual VQ (`RVQ`)** stacks up to `68` sequential residual stages).

| VQ Family vs. 128-Channel `LPCodec2` | `WI` RMSE Crossover (`Dith` / `Undith`) | `WI` `Recall@10` Crossover (`Dith` / `Undith`) | `WI` `Global PCA + LPCodec2` RMSE Crossover (`Dith` / `Undith`) |
| :--- | :---: | :---: | :---: |
| **2-Stage `Tessera-VQ` (`p = 512 → 32`, `k = 20/256`)** | **`23.9 B/px`** / **`22.2 B/px`** | **`16.0 B/px`** / **`8.4 B/px`** | **`15.1 B/px`** / **`6.0 B/px`** |
| **`FAISS` Product Quantizer (`M = 2..64` subspaces)** | **`22.2 B/px`** / **`19.6 B/px`** | **`20.4 B/px`** / **`13.8 B/px`** | **`12.0 B/px`** / **`3.1 B/px`** |
| **Deep Multi-Stage `RVQ` (`S = 1..68` stages, `p = 512`)** | **`38.3 B/px`** / **`38.0 B/px`** | **`36.7 B/px`** / **`34.9 B/px`** | **`21.1 B/px`** / **`10.4 B/px`** |

- **Why VQ excels below `~1–15 B/px`, and why `LPCodec2` overtakes it above:** Within any `5 km × 5 km` tile, a handful of dominant crop and forest types account for most variance, so `1–2 B/px` of prototype indices (`Tessera-VQ` at `0.95 B/px`) achieves `537×` compression while keeping coarse crop separability (`Linear F1 = 0.611` vs. `0.624`). Once those coarse prototypes are subtracted, however, the remaining within-field residual spans `~83` effective dimensions: each extra 128-D `uint8` RVQ stage (`~0.9 B/px`) reduces `RMSE` by only `1.028×` (`1.56×` per `+16 B/px` = `1 bit/element`), whereas scalar predictive `LPCodec2` **halves** its step size (`2.00×` `RMSE` reduction) every `+16 B/px` while guaranteeing strict per-value error bounds (`max |e| ≤ τ`) and fast CPU throughput (`~250 MB/s` encode / `~750 MB/s` decode vs. `4.3 MB/s` for deep multi-stage RVQ).
- **Matryoshka `K = 16` prefix queries lower the crossover below `5 B/px`:** When an application only needs the leading `K = 16` Matryoshka channels, encoding `x[..., 0:16]` with `LPCodec2` reaches `K = 16 Recall@10 = 0.708` at **`4.35 B/px`** (`1.0σ_obs`) and `0.843` at **`5.94 B/px`** (`0.5σ_obs`).

### 5.2 Zero-Shot `Tessera-VQ` vs. Learned Progressive `GeoRVQ` (`TESSERA v1.1` & Cross-Version Test)

`earth-compress/georvq` trains a `463 MB` neural Vision-Transformer pyramid (`5.5` A100 GPU-days specifically on `TESSERA v1.1`) to emit `42` progressive bitrate rungs (`0.05–1.25 B/px` payload). Evaluating `GeoRVQ`, `Tessera-VQ`, and `LPCodec2` in-distribution on the exact same `WI Driftless` and `CA Delta` windows from **`TESSERA v1.1`** reveals a clear three-tier hierarchy:

| Codec / Operating Point (`TESSERA v1.1`, `WI` `100%` Land) | Payload B/px | Relative $L_2$ Error | `K=128 Recall@10` | Linear / Parcel F1 | Terrace % | Decode Speed & Model Dependency |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`GeoRVQ` rung `20-13-0`** *(coarse progressive)* | **`0.12 B/px`** | `0.260` | `0.133` | `0.588 / 0.664` | `3.8%` | `82 MB/s` GPU (`21 MB/s` CPU); `270 MB` v1.1 decoder |
| **`GeoRVQ` rung `20-13-12`** *(full 42-rung ceiling)* | **`1.25 B/px`** | **`0.150`** | **`0.446`** | `0.614 / 0.705` | **`2.0%`** | `83 MB/s` GPU (`21 MB/s` CPU); **hard ceiling at `1.25 B/px`** |
| **`Tessera-VQ` (`p = 512, k = 20/256`)** | **`0.93 B/px`** | `0.249` | `0.127` | `0.588 / 0.686` | `42.5%` | `1,800 MB/s` CPU table lookup; **`0 MB` weights, any model** |
| **`LPCodec2` `0.22σ` (Dithered)** | **`22.5 B/px`** | `0.143` | `0.639` | `0.611 / 0.721` | **`0.02%`** | `~750 MB/s` integer CPU; strict `\|e\| ≤ τ`, `0 MB` weights |
| **`LPCodec2` `0.10σ` (Dithered)** | **`31.7 B/px`** | `0.065` | `0.837` | `0.621 / 0.730` | **`0.01%`** | `~750 MB/s` integer CPU; strict `\|e\| ≤ τ`, `0 MB` weights |
| **`LPCodec2` `0.05σ` (Dithered)** | **`43.1 B/px`** | `0.033` | `0.916` | `0.618 / 0.725` | **`0.01%`** | `~750 MB/s` integer CPU; strict `\|e\| ≤ τ`, `0 MB` weights |
| **`Int8 + Scale` + `LPCodec2` Lossless** | **`79.3 B/px`** | `0.000` | `1.000` | `0.621 / 0.725` | `0.45%` | `100%` bit-exact `v1.1` (`-34%` vs. `120.7 B/px` `dClimate`) |

- **Model lock-in vs. zero-shot generality:** Applying the `v1.1`-trained `GeoRVQ` model (`20-13-12`) to `TESSERA v2` nearly doubles relative $L_2$ error from `0.150` to **`0.291`** (`georvq` requires retraining a new neural codec for every foundation-model release), whereas zero-shot `Tessera-VQ` and formally verified `LPCodec2` work immediately on `v1.1`, `v2`, or any new regional embedding model.
- **Transparent Zarr `ArrayToBytes` codec vs. Group-level `zarr_conventions`:** Standard Zarr `ArrayToBytes` codecs (`LPCodec2`) present one clean `float32` array (narrowable on the fly via `zarr_view(out_dtype="bfloat16")` or streamed in `8 KiB` sub-chunks). Conversely, ultra-low-rate VQ archives (`Tessera-VQ`, `GeoRVQ`) benefit from exposing separate codebook and index arrays via group-level `zarr_conventions` (`geoemb:`, `tessera:`) so downstream tools can keep the `~1–2 B/px` indexed representation directly in RAM (`~36 MB` vs. `8.6 GB` per `4096²` shard) and run fast codebook dot-product lookups (`C @ W`) without decompressing to `float32`.

---

## 6. Downstream Recompression from Published `int8 + scale` & Practical Recommendations

### 6.1 Recompressing Already-Published `int8 + scale` Archives Without Upstream `float32`

Because published `int8 + scale` archives sit `~10×` below satellite revisit noise (`RMSE ≈ 0.0087`), secondary data processors who do not have raw GPU `float32` outputs can unpack `x = q_int8 * scale` and compress into a single `float32` `LPCodec2` array with negligible loss (`+0.001` RMSE vs. direct `float32` encoding):

| `LPCodec2` Operating Point (Scored vs. True `float32`) | `WI` from `float32` | `WI` from `int8 + scale` | `CA` from `float32` | `CA` from `int8 + scale` |
| :--- | :---: | :---: | :---: | :---: |
| **`0.5σ_obs` Dithered (`preserve_zero_in_lossy=False`)** | `40.38 B` (`RMSE 0.0281`) | **`40.53 B`** (`RMSE 0.0294`) | `44.23 B` (`RMSE 0.0236`) | **`44.40 B`** (`RMSE 0.0251`) |
| **`0.5σ_obs` Dithered (`preserve_zero_in_lossy=True`)** | `40.38 B` (`RMSE 0.0281`) | `43.55 B` (`RMSE 0.0291`) | `44.23 B` (`RMSE 0.0236`) | `48.89 B` (`RMSE 0.0248`) |
| **`1.0σ_obs` Dithered (`preserve_zero_in_lossy=False`)** | `29.52 B` (`RMSE 0.0561`) | **`29.61 B`** (`RMSE 0.0568`) | `32.82 B` (`RMSE 0.0471`) | **`32.91 B`** (`RMSE 0.0479`) |

*Note on coastal `int8 * scale` recompression:* Unpacking `q_int8 * scale` creates artificial exact `+0.0f` values wherever `q_int8 == 0`. In `LPCodec1`, combining `NaN` water and `+0.0f` land samples with `preserve_zero_in_lossy=True` inflated coastal `CA Delta` to `171.0 B/px` because `NaN` shared the finite outlier stream. `LPCodec2` separates `nodata` masks from finite passthrough (`48.89 B/px` even with zero-pinning on), and setting `preserve_zero_in_lossy=False` avoids pinning midpoint `q_int8 == 0` rounding artifacts (`44.40 B/px`, matching direct `float32` within `0.1 B/px`).

### 6.2 Concise Method-Selection Guide

| Workflow & Goal | Recommended Representation | `WI` Size (`B/px`) | Why Choose It |
| :--- | :--- | :---: | :--- |
| **Canonical TESSERA v2 Zarr v3 archive** | **Single `float32` Zarr v3 array + `LPCodec2` (`0.5σ_obs` or `Matryoshka-Graded`, dithered)** | **`36.9–40.4 B/px`** | Eliminates split `int8 + scale` arrays; `2.5×–2.8×` smaller than `dClimate`; strict `\|e\| ≤ τ`; `0.000%` terracing; `40 kB` `64×64` parcel reads; on-demand `bfloat16`/`float16` views across Python, Rust, C, and JS/WASM; Verus-verified integer decoder. |
| **Drop-in lossless mirror of existing `int8 + scale` stores** | **`Int8 + Scale` + Lossless `LPCodec2`** | **`67.9 B/px`** | `100%` bit-for-bit identical to `int8 + scale` (`33%–39%` smaller than `dClimate` `Zstd + Pcodec`, `4.4×` smaller parcel I/O). |
| **Fast regional mapping / similarity search on leading Matryoshka prefixes** | **Single `float32` `LPCodec2` on `K = 16` or `32` (`0.5σ–1.0σ`)** | **`4.3–5.9 B/px`** | Retains `0.71–0.84` `K = 16 Recall@10`, strict error bounds, and sub-chunk random access at `>700 MB/s` CPU decode. |
| **Sub-byte global preview, offline laptop/browser cache, or compressed-domain linear probes** | **`Tessera-VQ` (`p = 512`)** *(any model)* or **`GeoRVQ`** *(trained `v1.1`)* | **`0.12–0.95 B/px`** | `500×–4,000×` compression and tiny indexed RAM footprint for coarse land-cover mapping, trading away fine-grained similarity search (`Recall@10 ≤ 0.45`), rare-anomaly bounds, and (`GeoRVQ`) zero-shot cross-model generality. |
