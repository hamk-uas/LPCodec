# Case Study: Holistic Zarr v3 Storage & Compression of TESSERA v2 Geospatial Embeddings with `LPCodec2`

*Reproducibly generated from [`docs/experiments/tessera_v2_case_study.json`](./tessera_v2_case_study.json) via [`scripts/update_tessera_lpcodecd_study.py`](../../scripts/update_tessera_lpcodecd_study.py) and [`scripts/render_tessera_case_study_md.py`](../../scripts/render_tessera_case_study_md.py) using formally verified `LPCodec2` (`crates/lpcodec` v2.0.4, `4,591` Verus-verified items).* 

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
- **Unbiased, spatially uncorrelated ("white") error via closed-loop subtractive dithering:** Ordinary coarse rounding or vector quantization snaps entire smooth fields onto identical numbers (*plateau terracing*), creating false contour steps and preventing errors from averaging out as `1/√M` over `M`-pixel parcels. `LPCodec2` adds a deterministic `Threefry-4x32-12` pseudo-random offset before rounding and subtracts the exact same offset during integer-only decoding, while conditioning its spatial predictor and zero-run coder (`PIPE`) on that shared offset—incurring virtually zero dither bitrate overhead at `0.5σ_obs` (`40.38 B/px` dithered vs. `40.31 B/px` undithered) with **`0.000%` terracing** and **`|AC₁| ≤ 0.0005`** spatial error correlation.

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

*Figure 1(b): Compressed archive size (`bytes / valid land pixel`; raw `float32` = `512 B/px`, lossless `float32` `LPCodec2` = `394.7 B/px` off the right edge at `Recall@10 = 1.000`) vs. non-local cosine similarity-search `Recall@10` (`K = 128` channels). The blue `Direct LPCodec2` curves compress a single `float32` array with subtractive dithering (`|e_i| ≤ τ` from `0.004` to `2.0σ_obs`); the emerald `Chunk-PCA 128² + LPCodec2` curve stores a 3-array Zarr Group (`scores + pca_basis + pca_mean`, `R = 128` dithered, `τ = 0.004 .. 0.15`), shifting white-error storage left by `13–18 B/px` across all high-fidelity targets; `Matryoshka-Graded` applies tighter bounds `0.32..0.85σ_obs` to leading prefix channels; `dClimate`, `Int8+Scale + LPCodec2 lossless`, and `Pre-cast bfloat16 + Blosc2` apply lossless compression after pre-quantizing `float32` to `int8 + float32 scale` (`RMSE ≈ 0.0087`) or `bfloat16` (`RMSE ≈ 0.0016`).*

![TESSERA v2 selective Matryoshka prefix and parcel byte-range I/O](../images/tessera_v2_case_study_c_io-dark.png)

*Figure 1(c): Bytes fetched from a Zarr store on Wisconsin (`100%` land, log scale) when reading either a full 1-year `512 × 512` scene on the leading `K = 16` Matryoshka channels (blue) or a single `64 × 64` (`640 × 640 m`) farm parcel on `K = 32` channels (green); bracketed labels state each representation's 128-channel `RMSE` relative to `float32` ground truth.*

![TESSERA v2 spatial plateau terracing and field-averaging error integrity](../images/tessera_v2_case_study_d_integrity-dark.png)

*Figure 1(d): Percentage of adjacent land pixels quantized to bit-identical vectors (amber, left axis) and `256–511`-pixel agricultural parcel-mean error relative to ideal `1/√M` white-noise averaging (indigo, right axis; `1.00×` = ideal independent error) across `int8 + scale` (`RMSE 0.009`), dithered `LPCodec2` (`40.4 B/px`) and dithered `Chunk-PCA 1×128² + LPCodec2` (`29.2 B/px`, projected via exact `pinv(B_dec)`) vs. undithered `LPCodec2` at `±0.5σ_obs` (`RMSE 0.028`) and `±1.0σ_obs` (`RMSE 0.056`), and 2-stage `Tessera-VQ` (`0.95 B/px`, `RMSE 0.140`).*

---

## 3. Multi-Site Compression & Downstream Benchmark

### 3.1 Cross-Site Summary (`Bytes / Valid Land Pixel`)

| Storage Representation / Codec | Zarr Arrays | `WI Driftless` 4D (**100% Land**) | `Cambridge UK` 3D (**100% Land**) | `CA Delta` 4D (**31.9% Water**, Land B/px) |
| :--- | :---: | ---: | ---: | ---: |
| `FP32` Uncompressed Ground Truth | 1 | `512.0 B/px` | `512.0 B/px` | `751.9 B/px` *(raw grid)* |
| `PreCast bfloat16 + Blosc2-Shuffle` | 1 | `157.8 B/px` | `160.6 B/px` | `164.1 B/px` |
| `TESSERA Raw NPY (int8 + scale)` | 2 | `132.0 B/px` | `132.0 B/px` | `193.8 B/px` |
| `dClimate v1.1 (int8 Zstd-3 + scale Pcodec-8)` | 2 | `111.3 B/px` | `109.1 B/px` | `110.3 B/px` |
| `dClimate ADR-031 v2 (sharded int8 Zstd-1 + scale)` | 2 | `101.5 B/px` | `98.6 B/px` | `103.2 B/px` |
| **`Int8 + Scale` + Lossless `LPCodec2`** | 2 | **`67.9 B/px`** | **`72.2 B/px`** | **`68.5 B/px`** |
| **Holistic `LPCodec2` Matched-RMSE (`0.015`, Dithered)** | **1** | **`64.6 B/px`** | **`69.4 B/px`** | **`65.0 B/px`** |
| **Holistic `LPCodec2` `0.5σ_obs` (Dithered)** | **1** | **`40.4 B/px`** | **`45.6 B/px`** | **`44.2 B/px`** |
| **Holistic `LPCodec2` Matryoshka-Graded (Dithered)** | **1** | **`36.9 B/px`** | **`41.3 B/px`** | **`40.6 B/px`** |
| **Holistic `LPCodec2` `1.0σ_obs` (Dithered)** | **1** | **`29.5 B/px`** | **`33.0 B/px`** | **`32.8 B/px`** |
| **`Chunk-Local PCA 1×128² + LPCodec2` `0.5σ_obs` (Dithered)** | **3** | **`29.2 B/px`** | *—* | **`33.2 B/px`** |
| `Tessera-VQ` 2-Stage RVQ (`p=128, k=20/256`) | 4 | `3.19 B/px` | `3.58 B/px` | `4.10 B/px` |
| `Tessera-VQ` 2-Stage RVQ (`p=512, k=20/256`, Keshav 2026) | 4 | `0.95 B/px` | `1.87 B/px` | `1.07 B/px` |

On cloudy `Cambridge UK` (`22–43` clear Sentinel-2 passes per pixel), passing the per-pixel revisit uncertainty map `σ_obs(y, x) ≈ 0.070 + 0.113 / √n` directly to `LPCodec2`'s verified continuous bilinear knot mode (`noise_sigma_map`, `step_over_sigma=1.0`) allocates tighter steps (`±0.0436`) to `43`-pass clear pixels and looser steps (`±0.0470`) to `22`-pass cloudy pixels seamlessly inside a single array at **`46.5 B/px`**.

### 3.2 Full Method Comparison — Continental `100%` Land (`WI Driftless` 4D, `402.65 MB` Raw)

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
| Matryoshka Block-KLT 128² + LPCodec2 0.5σ_obs | 3 | 29.32 MB | 37.3 B (13.73×) | 1,510 kB | 39.2 kB | 0.0281 | 0.792 | 0.626 | 0.842 / 0.897 | 0.9647 | 0.000% |
| Chunk-Local PCA 1×128×128 + LPCodec2 0.5σ_obs | 3 | 22.97 MB | 29.2 B (17.53×) | 7,691 kB | 116 kB | 0.0281 | 0.792 | 0.624 | 0.842 / 0.897 | 0.9647 | 0.000% |
| Walsh–Hadamard WHT-16 + LPCodec (0.5σ_obs) | 1 | 34.59 MB | 44.0 B (11.64×) | 1,649 kB | 43.9 kB | 0.0279 | 0.792 | 0.623 | 0.845 / 0.898 | 0.9647 | — |
| Hybrid Tessera-VQ + LPCodec Residual (0.5σ) | 5 | 35.14 MB | 44.7 B (11.46×) | 1,970 kB | 297 kB | 0.0279 | 0.788 | 0.623 | 0.841 / 0.899 | 0.9647 | — |
| Tessera-VQ RVQ (p=128, k=20/256) | 4 | 2.51 MB | 3.2 B (160.43×) | 396 kB | 28.4 kB | 0.1343 | 0.759 | 0.612 | 0.215 / 0.243 | 0.9560 | 36.3% |
| Tessera-VQ RVQ (p=512, k=20/256) | 4 | 0.75 MB | 1.0 B (536.73×) | 254 kB | 254 kB | 0.1704 | 0.762 | 0.611 | 0.124 / 0.143 | 0.9465 | 41.1% |

### 3.3 Coastal & Estuarine Verification (`CA Delta` 4D, `31.9%` Water)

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
| Chunk-Local PCA 1×128×128 + LPCodec2 0.5σ_obs | 3 | 17.77 MB | 33.2 B (15.43×) | 5,808 kB | 127 kB | 0.0236 | 0.515 | 0.374 | 0.877 / 0.920 | 0.9112 | 0.000% |
| Tessera-VQ RVQ (p=128, k=20/256) | 4 | 2.19 MB | 4.1 B (125.00×) | 358 kB | 28.8 kB | 0.1282 | 0.489 | 0.369 | 0.266 / 0.303 | 0.9092 | 39.9% |
| Tessera-VQ RVQ (p=512, k=20/256) | 4 | 0.57 MB | 1.1 B (477.98×) | 188 kB | 188 kB | 0.1719 | 0.460 | 0.330 | 0.149 / 0.170 | 0.8749 | 44.2% |

**Why two seemingly plausible pre-processing ideas fail (`WHT-16` and `VQ + LP`), while Composable Zarr Group `Chunk-Local PCA` helps under $L_2$ norms:**
- **Fixed Walsh–Hadamard rotations (`WHT-16`, `0%` gain):** A fixed data-independent mixing matrix cannot diagonalize a landscape's empirical channel covariance; by Hadamard's determinant inequality, mixing unequal-variance channels equalizes their variances *upward*, slightly increasing scalar quantization entropy while tripling worst-case per-channel error.
- **Subtracting VQ prototypes before `LPCodec` (`VQ + LP`, `+2%` to `+9%` larger):** `LPCodec2`'s 2D spatial predictor already tracks smooth within-field baselines continuously, whereas subtracting a discrete `k`-means prototype map injects sharp artificial jumps along Voronoi cell borders that cost extra residual bits to repair.
- **Composable Zarr Group `Chunk-Local PCA (1×128×128)` (`-25%` to `-60%` bytes in the `2–35 B/px` crossover band):** Storing three standard `LPCodec2`-compressed Zarr arrays in a Group—rotated `scores`, per-`[1, 128, 128]`-chunk `[r_active, 128]` eigenvectors `pca_basis` (`Tolerance.absolute(1e-3)`), and lossless `[128]` `pca_mean` (all counted in storage and I/O bytes)—collapses trailing low-variance components while keeping spatial error white (`|AC₁| ≤ 0.001`) when dithered. Neither `zarr-extensions` nor `numcodecs` provides a PCA `ArrayToArray` filter today, and Zarr v3's `ArrayToArray` pipeline passes only one homogeneous array with a single downstream tolerance (so it cannot separately protect `pca_basis` at `1e-3` and `pca_mean` losslessly while chunking `scores` along `16`-component blocks); a 3-array Zarr Group (`zarr_conventions`) works out of the box in standard Zarr v3.

---

## 4. Vector Quantization vs. `LPCodec2`: Out-of-Sample PCA Locality Search, Crossover Bitrates & `GeoRVQ`

### 4.1 Out-of-Sample Search for Optimal Spatial & Temporal PCA Locality (`UTM32` Europe)

To choose the spatial and temporal window over which each Principal Component Analysis (`PCA`) basis is fit **without tuning on the `WI Driftless` or `CA Delta` evaluation cubes**, [`scripts/exp_tessera_pca_locality_search.py`](../../scripts/exp_tessera_pca_locality_search.py) ([`tessera_pca_locality_search.json`](./tessera_pca_locality_search.json)) evaluated two strictly disjoint `4`-year (`2021–2024`) × `1024 × 1024` × `128` (`10.24 × 10.24 km`) `TESSERA v2` cubes in Europe (`UTM32`): **Southern Bavaria** (`100.0%` land, agricultural/forest plain) and **Lake Garda / Alps** (`61.6%` land / `38.4%` open water, steep Alpine-to-irrigated-plain transition). Every candidate stores a self-contained Zarr Group of `scores` (`[1, 16, <=128, <=128]` chunks), `pca_basis` (`[r_active, 128]` eigenvectors encoded with `LPCodec2` at `max_error = 1e-3`, pruning all-zero trailing rows when undithered), and lossless `pca_mean` (`[128]`), counting **100% of all three arrays** in `B/px`:

| PCA Locality Window (`scores + pca_basis + pca_mean` all counted) | Full-Rank Basis `B/px` | `Bavaria` (`1024²`) `B/px` @ `RMSE = 0.06 / 0.09 / 0.13` | `Bavaria` `B/px` @ `Recall@10 = 0.80 / 0.60` | `Garda/Alps` (`1024²`) `B/px` @ `RMSE = 0.06 / 0.09 / 0.13` | `Garda/Alps` `B/px` @ `Recall@10 = 0.80 / 0.60` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `T = 1 yr, S = 32` (`0.32 × 0.32 km`) | `15.8 B/px` | `12.99 / 7.24 / 3.41` | `33.02 / 19.84` | `15.53 / 9.60 / 5.51` | `32.21 / 19.83` |
| `T = 1 yr, S = 64` (`0.64 × 0.64 km`) | `3.94 B/px` | `9.67 / 5.24 / 2.39` | `25.28 / 14.36` | `11.71 / 7.01 / 3.93` | `24.48 / 14.33` |
| **`T = 1 yr, S = 128` (`1.28 × 1.28 km`, Chunk-Local)** | **`0.98 B/px`** | **`9.49 / 5.09 / 2.38`** | **`24.58 / 13.63`** | **`11.24 / 6.65 / 3.63`** | **`23.36 / 13.20`** |
| `T = 1 yr, S = 256` (`2.56 × 2.56 km`) | `0.25 B/px` | `10.41 / 5.71 / 2.75` | `24.82 / 14.09` | `11.71 / 6.96 / 3.82` | `23.71 / 13.41` |
| `T = 1 yr, S = 512` (`5.12 × 5.12 km`) | `0.06 B/px` | `11.46 / 6.49 / 3.27` | `25.83 / 14.95` | `12.52 / 7.58 / 4.28` | `24.58 / 14.12` |
| `T = 1 yr, S = 1024` (`10.24 × 10.24 km`) | `0.01 B/px` | `12.19 / 7.13 / 3.66` | `26.27 / 15.48` | `13.06 / 8.06 / 4.59` | `25.33 / 14.44` |
| `Cross-Region Pooled PCA` (`Bavaria + Garda`) | `0.01 B/px` | `14.16 / 8.91 / 4.92` | `27.94 / 16.92` | `15.29 / 10.00 / 6.09` | `26.72 / 16.02` |

- **Unique U-shaped optimum at `T = 1` year, `S = 128` pixels (`1.28 × 1.28 km`):** Below `S = 128`, basis storage overhead (`3.9–15.8 B/px`) outweighs local subspace adaptation; above `S = 128`, mixing broader terrain types flattens the eigenvalue spectrum (`+27%` to `+54%` larger at `S = 512..1024`, and **`+68%` to `+107%` larger** under a cross-region pooled basis). Across the 4-year (`2021–2024`) temporal sweep, single-year `T = 1, S = 128` (`4.09 / 6.87 B/px` at `RMSE = 0.09`) also beats `T = 2` (`4.24 / 7.07 B/px`) and `T = 4` (`4.44 / 7.35 B/px`), while letting each new annual mosaic be appended without rewriting earlier years. Compressing `pca_basis` with `LPCodec2` at `max_error = 1e-3` shrinks basis overhead `3.4×` vs. lossless `float32` (`0.98` vs. `3.37 B/px` at full rank, and down to **`0.033–0.049 B/px`** at low ranks `R = 1..4` including lossless `pca_mean`) at zero `RMSE` or `Recall@10` loss.

### 4.2 Three Error-Statistical Regimes & Out-of-Sample Pareto Parameter Schedules (`0.09–95 B/px`)

Comparing compression curves fairly across the full `0.09–95 B/px` range requires separating **what statistical properties the reconstruction error $`\mathbf{e} = \hat{\mathbf{x}} - \mathbf{x}`$ guarantees** from **how each method's hyperparameters are scheduled** across bitrates. [`scripts/exp_tessera_pareto_regimes.py`](../../scripts/exp_tessera_pareto_regimes.py) ([`tessera_pareto_regimes.json`](./tessera_pareto_regimes.json)) optimized every family's multi-parameter schedule (`(K, τ)` for Matryoshka `LPCodec2`, `(R = 1..128, τ_basis = 1e-2..2e-4, τ = 2.50..0.004)` for `Chunk-PCA 1×128²`, `(p, S, k₁)` for `RVQ / Tessera-VQ`, and `(p, M, k)` for `FAISS PQ`) strictly on `Bavaria` and `Garda/Alps` before evaluating those locked schedules once on `WI Driftless` and `CA Delta` across **three genuine error-statistical regimes**:

1. **Regime 1 — *Independent Bounded Error* (`1` Zarr array, solid blue):** Direct `LPCodec2` (`K = 128`, subtractively dithered, `τ = 0.004 .. 21.0`) guarantees strict per-sample bounds $`|e_{p,c}| \le \tau_c`$ and mutually **statistically independent** zero-mean error across both pixels and all 128 channels (`0.00%` terracing, `1.04×` field-averaging ratio).
2. **Regime 2 — *Uncorrelated Error* (`3`-array Zarr Group, solid emerald):** Full-rank `Chunk-PCA 1×128² + LPCodec2` (`R = 128`, subtractively dithered, `τ = 0.004 .. 10.0`, projecting encoder scores via the exact right-inverse `pinv(B_dec)` of the decoded `1e-3`/`2e-4` basis so deterministic basis-quantization drift is `0`) keeps errors zero-mean, **independent across pixels** (`0.00%` terracing, `0.99–1.02×` $`1/\sqrt{M}`$ field averaging), and **uncorrelated across all 128 channels** ($`\mathrm{Cov}(\mathbf{e}) = \frac{\tau^2}{3}\mathbf{I}_{128}`$), cutting Regime-1 storage by **`28%–42%` across `12–40 B/px`** and maintaining Hadamard's asymptotic **`~15–18 B/px` (`~1.0–1.1 bits/el`) KLT coding gain** up to `77 B/px` (`RMSE = 0.0023`, `Recall@10 = 0.990`), while relaxing single-channel $`L_\infty`$ bounds to Euclidean $`L_2`$ norms (`max |e_c| ≈ 2.8τ`).
3. **Regime 3 — *Unconstrained Distortion-Minimizing* (biased / correlated error allowed, dashed/dash-dot/dotted):** Once unbiased white error is relaxed to optimize raw `RMSE` or `Recall@10` per byte, prefix truncation (`K < 128`), PCA rank truncation (`R < 128`), undithered dead-zone rounding, and codebook VQ all sit on equal footing:
   - **Direct `LPCodec2` `(K, τ)` (`1` array):** Keeps `K = 128` for `RMSE`, while stepping `K = 8 → 128` along TESSERA v2's Matryoshka prefixes lifts `4–12 B/px` `Recall@10` by `2×–3×` (`matching Multi-Stage RVQ across 3–25 B/px` using a single Zarr array!).
   - **`Chunk-PCA 1×128² + LPCodec2` `(R = 1..128, τ)` (`3`-array Group):** Keeping the exact `1 × 128 × 128` Zarr Group (`pca_mean` lossless + `pca_basis` + `scores`, costing just **`0.033–0.049 B/px`** of basis+mean overhead at `R = 1..4` on `WI`), stepping `R = 1 → 128` spans **`0.094–77.5 B/px`** (`5,450×` to `6.6×` compression)—reaching **below `RVQ`'s `0.212 B/px` floor (`p = 512, S = 1, k₁ = 20`) and `PQ`'s `0.340 B/px` floor (`p = 512, M = 1, k = 64`)**, dominating every method above **`1.32–1.48 B/px` (`Recall@10`)** and **`2.05–4.79 B/px` (`RMSE`)**, and **merging into Regime 2 above `~45 B/px`** (`≤ 0.3 B/px` gap at `τ ≤ 0.008`) as closed-loop `PIPE` conditioning removes dither overhead.
   - **Lowest-rate comparison (`0.09–1.5 B/px`) — `RMSE` vs. cosine `Recall@10`:** Extending `Chunk-PCA 1×128²` down to `R = 1..3` exposes a clean geometric trade-off against single-stage `VQ` (`RVQ` and `FAISS PQ`): on **`RMSE`**, discrete `k = 20..256` codebooks curve non-linearly around distinct crop/forest/water clusters (`RMSE = 0.235` at `0.212 B/px` for `RVQ` and `0.204` at `0.340 B/px` for `PQ` on `WI`, vs. `0.264` at `0.221 B/px` and `0.235` at `0.380 B/px` for affine `R = 2..3` `Chunk-PCA`), so `VQ` leads `RMSE` below `2.05 B/px` (`PQ`) / `4.79 B/px` (`RVQ`). On **cosine similarity-search `Recall@10`**, however, `S = 1, k = 20..64` `VQ` snaps `262,144` pixels onto `20–64` tied prototypes (`74%` identical-neighbor terracing), whereas `Chunk-PCA 1×128²` varies continuous graded coordinates across `16` independent `128 × 128` chunks—achieving **`2.4×` higher `Recall@10` at `~0.22 B/px`** (`0.029` at `0.221 B/px` vs. `RVQ`'s `0.012` at `0.212 B/px` on `WI`; `0.052` at `0.380 B/px` vs. `PQ`'s `0.032` at `0.340 B/px`) and **strictly beating `RVQ` at every bitrate from `0.12` to `77 B/px` on estuarine `CA Delta`** (`0.035` vs. `0.009` at `~0.25 B/px`).

![LPCodec2 vs. vector quantization rate vs. 128-D RMSE across error-statistical regimes](../images/tessera_vq_crossover_a_rmse-dark.png)

*Figure 2(a): Rate (`bytes / valid land pixel`, log scale from `0.09` to `95 B/px` — lower is better; `16 B/px` = `1 bit/element`) vs. 128-channel `RMSE` (`0.0023` to `2.5` — lower is better) on Wisconsin (`100%` land), grouped into **Regime 1** (`Direct LPCodec2` `K = 128` dithered, mutually independent bounded error), **Regime 2** (`Chunk-PCA 1×128² + LPCodec2` `R = 128` dithered with `pinv(B_dec)`, pixel-independent / channel-uncorrelated error), and **Regime 3** (unconstrained distortion-minimizing schedules optimized out-of-sample on `Bavaria` and `Garda/Alps`: `Direct LPCodec2` `(K, τ)`, `Chunk-PCA 1×128² + LPCodec2` `(R = 1..128, τ_basis = 1e-2..2e-4, τ = 2.50..0.004)` counting 100% of `scores + pca_basis + pca_mean`, `Multi-Stage RVQ / Tessera-VQ` `(p = 128..512, S = 1..32, k₁)`, and `FAISS PQ` `(p = 256..512, M = 1..64, k)`). Above `~45 B/px`, Regimes 2 and 3 converge as closed-loop `PIPE` eliminates dither overhead.*

![LPCodec2 vs. vector quantization rate vs. similarity-search Recall@10 across error-statistical regimes](../images/tessera_vq_crossover_b_recall-dark.png)

*Figure 2(b): Rate (`bytes / valid land pixel`, log scale from `0.09` to `95 B/px` — lower is better) vs. non-local cosine similarity-search `Recall@10` (`K = 128` channels — higher is better) on Wisconsin (`100%` land) across the same three error-statistical regimes. Here **`Chunk-PCA 1×128²`** (*Principal Component Analysis*, `3`-array Zarr Group counting `scores + pca_basis + pca_mean`) fits a local mean `μ` and eigenvector basis `B` per single-year `128 × 128` (`1.28 × 1.28 km`) chunk and reconstructs `scores @ B + μ`: in **Regime 2** (`R = 128` dithered, solid green) it preserves unbiased uncorrelated white error (`1.01×` parcel pooling) while saving `14–18 B/px` up to `Recall@10 = 0.990`, and in **Regime 3** (`R = 1..128` undithered, dashed green) it surpasses `RVQ` and `PQ` below `0.45 B/px` (`0.029` vs. `0.012` at `~0.22 B/px`), tracks them within `0.015` across `0.45–1.48 B/px`, and dominates across **`1.48–77.5 B/px`**.*

| Crossover Comparison (Out-of-Sample Pareto Schedules) | `WI` `RMSE` Crossover | `WI` `Recall@10` Crossover | `CA` `RMSE` Crossover | `CA` `Recall@10` Crossover |
| :--- | :---: | :---: | :---: | :---: |
| **`RVQ / Tessera-VQ` vs. Regime-1 Direct `LPCodec2` (`K=128` White)** | **`36.4 B/px`** | **`34.4 B/px`** | **`37.7 B/px`** | **`36.5 B/px`** |
| **`RVQ / Tessera-VQ` vs. Regime-2 `Chunk-PCA 128²` (`R=128` White)** | **`19.8 B/px`** | **`17.3 B/px`** | **`22.4 B/px`** | **`19.6 B/px`** |
| **`RVQ / Tessera-VQ` vs. Regime-3 `Chunk-PCA 128²` (`(R, τ)` Dist.-Opt)** | **`4.8 B/px`** | **`1.3 B/px`** | **`4.4 B/px`** | *PCA dominates all rates* |
| **`FAISS PQ` vs. Regime-3 `Chunk-PCA 128²` (`(R, τ)` Dist.-Opt)** | **`2.0 B/px`** | **`1.5 B/px`** | **`2.2 B/px`** | **`1.2 B/px`** |

- **Why VQ excels below `~1–15 B/px`, and why `LPCodec2` overtakes it above:** Within any `5 km × 5 km` tile, a handful of dominant crop and forest types account for most variance, so `1–2 B/px` of prototype indices (`Tessera-VQ` at `0.95 B/px`) achieves `537×` compression while keeping coarse crop separability (`Linear F1 = 0.611` vs. `0.624`). Once those coarse prototypes are subtracted, however, the remaining within-field residual spans `~83` effective dimensions: each extra 128-D `uint8` RVQ stage (`~0.9 B/px`) reduces `RMSE` by only `1.028×` (`1.56×` per `+16 B/px` = `1 bit/element`), whereas scalar predictive `LPCodec2` **halves** its step size (`2.00×` `RMSE` reduction) every `+16 B/px` while guaranteeing strict per-value error bounds (`max |e| ≤ τ`) and fast CPU throughput (`~250 MB/s` encode / `~750 MB/s` decode vs. `4.3 MB/s` for deep multi-stage RVQ).
- **Matryoshka `K = 16` prefix queries lower the crossover below `5 B/px`:** When an application only needs the leading `K = 16` Matryoshka channels, encoding `x[..., 0:16]` with `LPCodec2` reaches `K = 16 Recall@10 = 0.708` at **`4.35 B/px`** (`1.0σ_obs`) and `0.843` at **`5.94 B/px`** (`0.5σ_obs`).
- **VQ baseline selection in Figures 2 and 3:** `FAISS PQ` and `Multi-Stage RVQ / Tessera-VQ` together cover both zero-shot VQ winners on `TESSERA v2` (`PQ` leads `RMSE` below `~2 B/px`, `Multi-Stage RVQ` leads across `~2–40 B/px`). Beam-search `FAISS ResidualQuantizer` (benchmarked in Paper Appendix A on `tessera_v2_matryoshka_4d`) closely tracks greedy `Multi-Stage RVQ` (`RMSE = 0.0419` at `37.7 B/px` vs. `0.0464` at `37.1 B/px`), while rotated `OPQ` (`OPQMatrix + PQ`) is not benchmarked here and would narrow `PQ`'s `≥ 4 B/px` gap. Learned neural `GeoRVQ` (`earth-compress/georvq`) is the strongest VQ method overall below `1.25 B/px`, but is evaluated separately on `TESSERA v1.1` in **§4.4** because its released checkpoint is trained specifically for `v1.1` (`0.150 → 0.291` relative $L_2$ error on `v2`) and has a hard `1.25 B/px` rate ceiling.

### 4.3 Visual Comparison: First Three Channels (`[ch0, ch1, ch2]`) Across Bitrates & Error-Statistical Regimes

To show how the exact operating points from **Figures 2(a)–(b)** behave spatially from **`~1 B/px` (`~0.06 b/el`, `~512×`)** up to **`~40 B/px` (`~2.50 b/el`, `~13×`)**, **Figures 3(a)–(b)** arrange all seven Figure 2(a)–(b) configurations as columns against five shared bitrate rows, mapping the first three channels (`[ch0, ch1, ch2]`) directly to Red, Green, and Blue on a **single ground-truth color scale locked per site** (`2nd–98th` percentile of `FP32 Ground Truth`, nearest-pixel rendering with zero smoothing):

![TESSERA v2 first-three-channel RGB comparison — Wisconsin Driftless Area](../images/tessera_v2_rgb_comparison_a_wi-dark.png)

*Figure 3(a): Full `B/px (b/el)` vs. compression-method visual comparison table on the zoomed `128 × 128` (`1.28 × 1.28 km`) Wisconsin Driftless strip-cropping crop (`y=160..288, x=32..160`), using all seven Figure 2(a)–(b) configurations across five tightly matched target rates (`~1`, `~4`, `~16`, `~30`, and `~40 B/px`, i.e., `~0.06` to `~2.50 bits/element`; raw `float32` = `512 B/px` = `32.0 b/el`). For every `LPCodec2` / `Chunk-PCA` column, `τ` is binary-searched on the 2020 cube to match each row target; for `RVQ` and `FAISS PQ`, exact integer stage counts `S` and `(p, M, k)` candidates are matched to the target rate. Column 0 shows the full `512 × 512` 2020 scene with `128 × 128` chunk boundaries and red zoom box (top) followed by the exact `FP32` zoom; outer red frame ticks mark the `128 × 128` chunk-seam intersection. Dashed cells (`—`) appear only where a method hits a true structural floor (`1.3 B/px` full-rank `pca_basis + mean + headers` on WI). Each active cell header reports achieved `B/px` (`b/el`), 128-channel `RMSE`, full-grid 2020 non-local `Recall@10`, and adjacent-pixel `Terrace %`.*

![TESSERA v2 first-three-channel RGB comparison — California Sacramento-San Joaquin Delta](../images/tessera_v2_rgb_comparison_b_ca-dark.png)

*Figure 3(b): Matching `B/px (b/el)` vs. compression-method visual comparison table on the `128 × 128` (`1.28 × 1.28 km`) California Sacramento–San Joaquin Delta crop (`y=320..448, x=96..224`, `NaN` estuarine sloughs in dark blue) under the same seven Figure 2(a)–(b) configurations and five tightly matched target rates. At `~1 B/px`, the three full-128 columns hit true structural floors (`2.0–3.6 B/px`) from repeating the `1`-bit coastal `NaN` water mask across all 128 channels (plus full-rank `pca_basis` for Regime 2).*

Four visual contrasts stand out immediately across both Wisconsin contour strip-cropping and California Delta islands:
- **Ultra-low rate (`~1 B/px`, `0.06 b/el`) — why independent/uncorrelated full-128 coding needs higher rates:** On `100%`-land Wisconsin, six of seven methods reach `1.0 B/px` (only full-rank `Chunk-PCA R2` sits at its `1.3 B/px` basis+header floor): `Direct LPCodec2 (R1: K=128 Indep.)` (`1.03 B/px`, `RMSE 11.8`) turns into pure i.i.d. RGB noise, and `Direct LPCodec2 (R3: K=128 Undith)` (`1.00 B/px`, `RMSE 0.623`, `98.9%` terracing) collapses into 2–3 flat blobs. By contrast, `Direct LPCodec2 (R3: Matryoshka K=8)` (`0.99–1.01 B/px`) preserves recognizable RGB field geometry by focusing bits on the first 8 channels, `RVQ / Tessera-VQ` (`0.97–1.05 B/px`, `40.9%–44.9%` terracing) and `FAISS PQ` (`0.90–1.02 B/px`, `51.2%–62.6%`) snap fields onto recurring prototype patches, and `Chunk-PCA 128² (R3: R=6)` (`1.00–1.02 B/px`, `21.9%–25.9%` terracing) retains continuous within-field gradients with faint `128 × 128` chunk-boundary tone shifts (along the outer red ticks).
- **Sub-bit crossover (`~4 B/px`, `0.25 b/el`) — all seven configurations active on both sites:** `Direct LPCodec2 (R1: Indep.)` (`3.98 B/px`) still shows heavy dither noise (`RMSE 1.94–4.71`), `Direct LPCodec2 (R3: K=128 Undith)` (`3.96 B/px`, `95.0%–97.6%` terracing) shows coarse multi-level posterization, and `Chunk-PCA 128² (R2: Uncorr.)` (`3.96–4.00 B/px`) already begins to resolve parcel structure on WI (`RMSE 0.730`) while remaining noisy on CA near its `3.6 B/px` water-mask+basis floor. Meanwhile `Chunk-PCA 128² (R3: R=16)` (`4.00–4.05 B/px`, `RMSE 0.114–0.119`, `0.45%–0.86%` terracing) and `RVQ (S=4)` (`3.59–3.88 B/px`, `2.2%–3.1%`) both recover crisp parcel geometry, clearly ahead of `FAISS PQ` (`3.86–3.94 B/px`, `RMSE 0.176–0.177`, `50.2%–55.3%` terracing).
- **`1 bit/element` (`~16 B/px`) — Regime 1/2 error structure vs. Regime 3 terracing:** Direct pixel-domain `LPCodec2 (R1: Indep.)` (`15.9–16.0 B/px`) preserves unbiased regional averages (`0.00%` terracing, zero chunk seams) with colorful RGB grain (`RMSE 0.188–0.214`), whereas undithered `Direct LPCodec2 (R3: K=128)` (`15.9–16.1 B/px`) snaps hillsides and irrigated islands into flat posterized bands (`76.1%–79.5%` terracing). Rotating channels via `Chunk-PCA 128² (R2: Uncorr.)` (`15.9–16.0 B/px`) cuts dithered `RMSE` more than in half (`0.083–0.098`, `0.00%` terracing, fine neutral grain), and `Chunk-PCA 128² (R3: R=48)` (`15.9–16.1 B/px`, `RMSE 0.046–0.048`, `0.05%–0.07%` terracing) already looks nearly indistinguishable from `FP32`.
- **`1.0σ_obs` (`~30 B/px`) and `0.5σ_obs` (`~40 B/px`) archival tiers:** At `~30 B/px`, `Direct LPCodec2 (R1: Indep.)` (`29.8–30.1 B/px`, `0.00%` terracing) cleanly contrasts with undithered `Direct LPCodec2 (R3: K=128)` (`29.7–30.0 B/px`, `47.8%–52.3%` terracing), while both `Chunk-PCA 128²` columns (`R2 Uncorr.` and `R3`, `RMSE 0.022–0.028`) are visually indistinguishable from `FP32`. By `~40 B/px` (`2.5 b/el`, `2.5×` smaller than `dClimate ADR-031 v2`), all five `LPCodec2` and `Chunk-PCA` columns (`RMSE 0.013–0.029`) match `512 B/px` `FP32` down to subtle within-field soil/moisture gradients and narrow strip-crop borders, whereas `FAISS PQ` (`RMSE 0.056–0.060`, `25.5%–26.8%` terracing) still shows visible quantization loss.

### 4.4 Zero-Shot `Tessera-VQ` vs. Learned Progressive `GeoRVQ` (`TESSERA v1.1` & Cross-Version Test)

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

---

## 5. Downstream Recompression, Zarr v3 Ecosystem Status & Practical Recommendations

### 5.1 Recompressing Already-Published `int8 + scale` Archives Without Upstream `float32`

Because published `int8 + scale` archives sit `~10×` below satellite revisit noise (`RMSE ≈ 0.0087`), secondary data processors who do not have raw GPU `float32` outputs can unpack `x = q_int8 * scale` and compress into a single `float32` `LPCodec2` array with negligible loss (`+0.001` RMSE vs. direct `float32` encoding):

| `LPCodec2` Operating Point (Scored vs. True `float32`) | `WI` from `float32` | `WI` from `int8 + scale` | `CA` from `float32` | `CA` from `int8 + scale` |
| :--- | :---: | :---: | :---: | :---: |
| **`0.5σ_obs` Dithered (`preserve_zero_in_lossy=False`)** | `40.38 B` (`RMSE 0.0281`) | **`40.53 B`** (`RMSE 0.0294`) | `44.23 B` (`RMSE 0.0236`) | **`44.40 B`** (`RMSE 0.0251`) |
| **`0.5σ_obs` Dithered (`preserve_zero_in_lossy=True`)** | `40.38 B` (`RMSE 0.0281`) | `43.55 B` (`RMSE 0.0291`) | `44.23 B` (`RMSE 0.0236`) | `48.89 B` (`RMSE 0.0248`) |
| **`1.0σ_obs` Dithered (`preserve_zero_in_lossy=False`)** | `29.52 B` (`RMSE 0.0561`) | **`29.61 B`** (`RMSE 0.0568`) | `32.82 B` (`RMSE 0.0471`) | **`32.91 B`** (`RMSE 0.0479`) |

*Note on coastal `int8 * scale` recompression:* Unpacking `q_int8 * scale` creates artificial exact `+0.0f` values wherever `q_int8 == 0`. Because `LPCodec2` separates `NaN` water masks from finite values, coastal `CA Delta` stays compact even with `preserve_zero_in_lossy=True` (`48.89 B/px`), and setting `preserve_zero_in_lossy=False` avoids pinning midpoint `q_int8 == 0` rounding artifacts (`44.40 B/px`, matching direct `float32` within `0.1 B/px`).

### 5.2 Zarr v3 Ecosystem Status: Single-Array Codecs vs. Multi-Array `zarr_conventions` Groups

Understanding how Zarr v3 (`ZEP0001`) layers codecs vs. Groups clarifies what works out of the box today for `TESSERA v2` and what requires a Group convention:

1. **Zarr v3 has single-array codecs (`ArrayToArray`, `ArrayToBytes`, `BytesToBytes`), no PCA filter, and no `ArraysToArrays` Group codec:**
   - Codec pipelines in Zarr v3 exist **only on individual `Array` nodes** (`1` chunk array ↔ `1` chunk array ↔ `1` byte sequence). `Group` nodes have no `codecs` field, so low-level Zarr drivers (`zarr-python`, `zarrs`, `zarrita.js`) cannot automatically split or fuse multiple child arrays.
   - Neither `zarr-developers/zarr-extensions` (`transpose`, `reshape`, `bitround`, `scale_offset`, `cast_value`, `packbits`) nor `numcodecs` (`Delta`, `FixedScaleOffset`, `Quantize`, `BitRound`, `PackBits`, `Categorize`, `AsType`, `Shuffle`) ships a PCA/KLT `ArrayToArray` filter—and even a custom `ArrayToArray` filter could only pass one homogeneous array with a single tolerance to `LPCodec2`, preventing separate `1e-3` protection for `pca_basis`, lossless protection for `pca_mean`, and `16`-channel score chunking.
2. **Single-array `LPCodec2` (`≥ 25–35 B/px`) needs zero conventions or client wrappers:**
   - Registering `"lpcodec"` as a standard Zarr v3 `ArrayToBytes` codec stores `TESSERA v2` as **one native `float32` Zarr array** (`[year, band, y, x]`), eliminating `dClimate`'s split `int8 + float32 scale` convention while supporting direct `arr[t, :16, y0:y1, x0:x1]` Matryoshka slicing, `40 kB` `64×64` parcel reads, and optional `zarr_view(out_dtype="bfloat16")` narrowing across Python, Rust, C, and WebAssembly.
3. **Multi-array representations (`dClimate`, `Chunk-Local PCA 128² + LPCodec2`, `Tessera-VQ`, `GeoRVQ`) all share the `zarr_conventions` Group pattern:**
   - Whenever one logical embedding cube is factored into multiple physical arrays (`2` arrays in `dClimate` `int8 + scale`; **`3` standard `LPCodec2` arrays** `scores + pca_basis + pca_mean` in `Chunk-Local PCA 1×128×128`; `4` codebook + index arrays in `Tessera-VQ`), Zarr v3 represents them as a **Group annotated via `zarr_conventions`** (`zarr-conventions-spec`, which requires no central approval—only an immutable UUID, JSON Schema URL, and spec URL) paired with a thin reader helper (such as [`lpcodec.chunk_pca`](../../crates/lpcodec-py/python/lpcodec/chunk_pca.py)).
   - **Exploratory `pca:` Zarr v3 research artifact (`v0.1-exp`) & interactive browser links:** Because multi-array PCA in Zarr is still an active area of exploration rather than a finalized standard, [`conventions/chunk-pca/`](../../conventions/chunk-pca/README.md) is published as a **living exploratory research artifact** ([`v0.1/schema.json`](../../conventions/chunk-pca/v0.1/schema.json), `uuid: 8c4f9b2a-7e31-4d86-9a52-1f0c6b3d8e41`, including Matryoshka `pca:channel_weights` and `pca:shells`) paired with a consolidated `51 KB` `WI Driftless` `float32` `TESSERA v2` example Zarr v3 Group, inspectable directly in **[STAC Schema Explorer](https://hamk-uas.github.io/stac-schema-explorer/)**:
     - [Explore the `pca:` `v0.1` schema alongside `geoemb:`, `proj`, and `spatial` (Tree View) ↗](https://hamk-uas.github.io/stac-schema-explorer/?core=zarr-v3&conv=proj@v0.1&conv=spatial@v0.1&conv=geoemb@v1-draft&conv=https://hamk-uas.github.io/LPCodec/conventions/chunk-pca/v0.1/schema.json&focus=https://hamk-uas.github.io/LPCodec/conventions/chunk-pca/v0.1/schema.json)
     - [Compare `pca:` field placements across Zarr v3 `group` & `array` nodes (Matrix View) ↗](https://hamk-uas.github.io/stac-schema-explorer/?core=zarr-v3&conv=proj@v0.1&conv=spatial@v0.1&conv=geoemb@v1-draft&conv=https://hamk-uas.github.io/LPCodec/conventions/chunk-pca/v0.1/schema.json&view=matrix)
     - [Inspect the live `TESSERA v2` `float32` example Zarr v3 Group (`scores` + `pca_basis` + `pca_mean`) ↗](https://hamk-uas.github.io/stac-schema-explorer/?mode=href&core=zarr-v3&href=https://hamk-uas.github.io/LPCodec/conventions/chunk-pca/examples/tessera_v2_wi_sample.zarr/zarr.json)
4. **Why `pca:` is a *lossy* (`2.5–35 B/px`) Group convention rather than a *lossless* `float32` transform or Revision-0 `LPCodec2` primitive:**
   - **Lossless `float32` embeddings gain `≤ 2.3%` from PCA:** In native `float32` `TESSERA v2` (`392.2 B/px` direct lossless `LPCodec2` on `128²` blocks), the lower `~18–20` mantissa bits of every channel are isotropic floating-point rounding noise; even pairing PCA with an exact IEEE-754 ordered-`int32` ULP residual reaches at best `383.1 B/px` (`-2.3%` at `τ = 0.01`, and *expands* to `405–461 B/px` at finer `τ`), whereas in the lossy `2.5–35 B/px` band PCA zeroes `60–110` trailing eigen-channels (`-28%` to `-60%` bytes).
   - **External `pca:` Group convention vs. potential future `LPCodec2` `has_ext = 1` revision:** `LPCodec2`'s chunk header reserves a `1`-bit `has_ext` gate ([`docs/format_spec.md`](../format_spec.md) §1.2) that *could* host an opt-in fixed-point integer `Q14` channel basis inside a future `min_reader_rev = 1` single-array chunk if wide multi-domain demand emerges. Prototyping as a `zarr_conventions` Group today preserves Revision-0's strict per-sample $`L_\infty`$ error contract ($`|\hat{x}_i - x_i| \le e_{\max,i}`$), keeps the formally verified `4,591`-item integer decoder and `12.4 KiB` `LPCodec-Micro` footprint minimal, and exposes `scores` + `pca_basis` directly for compressed-domain inner-product search.

### 5.3 Concise Method-Selection Guide

| Workflow & Goal | Zarr v3 Layout & Representation | `WI` Size (`B/px`) | Why Choose It |
| :--- | :--- | :---: | :--- |
| **Canonical TESSERA v2 Zarr v3 archive** | **`1` native `float32` Array + `LPCodec2` (`0.5σ_obs` or `Matryoshka-Graded`, dithered)** | **`36.9–40.4 B/px`** | Zero Group conventions; `2.5×–2.8×` smaller than `dClimate`; strict `\|e\| ≤ τ`; `0.000%` terracing; `40 kB` `64×64` parcel reads; on-demand `bfloat16`/`float16` views across Python, Rust, C, and JS/WASM; Verus-verified integer decoder. |
| **Drop-in lossless mirror of existing `int8 + scale` stores** | **`2`-Array Group (`int8 + scale`) + Lossless `LPCodec2`** | **`67.9 B/px`** | `100%` bit-for-bit identical to `int8 + scale` (`33%–39%` smaller than `dClimate` `Zstd + Pcodec`, `4.4×` smaller parcel I/O). |
| **White-error or high-recall 128-D archive (`1.3–30 B/px`)** | **`3`-Array Group (`Chunk-Local PCA 1×128² + LPCodec2`, exploratory `pca:` `v0.1-exp`)** | **`1.3–29.2 B/px`** | Standard `LPCodec2` on `scores + pca_basis + pca_mean`; cuts white-error `0.5σ_obs` storage by `28%` (`29.2 B/px` dithered, `1.01×` parcel pooling; `+1.2 B/px` with `pca:channel_weights` for `2.2×` finer `K=4` prefix RMSE), and in `(R, τ)` mode beats `RVQ` & `FAISS PQ` down to `1.3 B/px` `Recall@10` / `4.8 B/px` `RMSE`. |
| **Fast regional mapping / similarity search on leading Matryoshka prefixes** | **`1` native `float32` Array + `LPCodec2` on `K = 16` or `32` (`0.5σ–1.0σ`)** | **`4.3–5.9 B/px`** | Retains `0.71–0.84` `K = 16 Recall@10`, strict error bounds, and sub-chunk random access at `>700 MB/s` CPU decode. |
| **Sub-byte global preview, offline laptop/browser cache, or compressed-domain linear probes** | **`4`-Array Group (`Tessera-VQ` `p = 512` or trained `v1.1` `GeoRVQ`, `zarr_conventions`)** | **`0.12–0.95 B/px`** | `500×–4,000×` compression and tiny indexed RAM footprint for coarse land-cover mapping, trading away fine-grained similarity search (`Recall@10 ≤ 0.45`), rare-anomaly bounds, and (`GeoRVQ`) zero-shot cross-model generality. |
