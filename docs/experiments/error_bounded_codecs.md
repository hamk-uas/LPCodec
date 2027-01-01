# Comparison Against Earth-Observation & HPC Scientific Compressors (`OpenZL`, `GeoZL`, `Pcodec`, `Falcons`, `LERC`, `JPEG-LS`, `Quant+Pcodec`, `Safeguards`, `SPERR`, `SZ3`, `SZ2`, `ZFP` & `MGARD`)

Reproducible head-to-head evaluation of formally verified **`LPCodec2`** (`crates/lpcodec` `2.0.5`, `4,634` verified Verus items, `0` errors) on the **78-array development corpus** (`tmp/sample_data/`; for post-freeze unseen holdout evaluation across 600 external arrays, see [`heldout_v2_evaluation.md`](./heldout_v2_evaluation.md)) against both the codecs catalogued in [`earth-compress/benchmark`](https://github.com/earth-compress/benchmark) and canonical high-performance-computing (*HPC*) error-bounded compressors:

- **Structured & General-Purpose Lossless Codecs:**
  - **Meta `OpenZL 0.3.0`** (`openzl-generic` level 7, `openzl-delta-fieldlz`, and `openzl-delta-pivco`),
  - **Asterisk Labs `GeoZL 0.31.0`** (`geozl-med-entropy`, `geozl-med-pivco`, `geozl-planar-pivco`, and `geozl-planar-pfor` on `>= 2D` rasters),
  - **`Pcodec 1.1.0`** (`Pcodec-8`), **`Blosc-Zstd3-Bitshuffle`** (`numcodecs 0.16.6`, EOPF Sentinel Zarr baseline), **`ByteShuf+Zstd-3`**, **`Zstd-3`** (`zstandard 0.26.0`), and **`HDiff+Zstd-9`** (GDAL GeoTIFF horizontal predictor + `Zstd-9`).
- **Geospatial & Scientific Pointwise Bounded-Error (`|x̂_i - x_i| <= τ`) Codecs:**
  - **`GeoZL-Linear`** (`geozl-med-entropy-linear` and `geozl-planar-pivco-linear`, uniform `LINEAR` quantizer + `nodata` sentinel),
  - **`LERC 4.0`** (`imagecodecs`, Esri Limited Error Raster Compression with explicit `masks = valid`),
  - **`JPEG-LS Near`** (`CharLS 2.4`, `NEAR = ⌊τ⌋` on `uint8`/`uint16` planes) and **`Safeguarded JPEG-LS`** (`sg-jpegls-near` wrapped in **Compression Safeguards `1.0.0rc5`**, Tyree et al. 2026, to preserve `nodata` and exact zeros),
  - **`Quant + Pcodec-8`** (`quant-pco`, Reichelt et al. 2026 / `earth-compress` uniform `2τ` or `2k+1` pre-quantization followed by `Pcodec-8`),
  - **OpenSDC `Falcons 1.1.0`** (`opensdc-org/Falcons`, Lu et al. PPoPP '27 / `arXiv:2610.41209`, AVX2-vectorized adaptive spline interpolation + Lorenzo prediction + FSE/Zstd on `1D–4D` arrays),
  - **`SPERR 0.8`** (`imagecodecs.sperr_encode`, NCAR 2D/3D biorthogonal wavelet + SPECK pointwise error bound `mode='pwe'`),
  - **`SZ3 3.4.0`** (cubic-spline / Lorenzo prediction + uniform quantization + Huffman + Zstd), **`SZ2 2.1.6.2`**, **`ZFP 1.0.1`** ($4^d$ orthogonal block transform), and **`MGARD 1.7.0`** ($L^2$-projected multigrid hierarchical finite-element decomposition).

Host specifications: `Intel(R) Core(TM) Ultra 5 125H (18 logical CPUs, x86_64) | Ubuntu 26.04.1 LTS (kernel 7.0.0-43-generic) | 61 GiB RAM` (`OMP_NUM_THREADS=1` and `nthreads=1` for all single-threaded `1T` columns; `MT` / `18T` denotes 18-thread execution). Raw measurements are saved in [earthcompress_and_hpc_codecs.json](./earthcompress_and_hpc_codecs.json) and [error_bounded_codecs.json](./error_bounded_codecs.json) and reproduced by [scripts/exp_earthcompress_and_hpc_codecs.py](../../scripts/exp_earthcompress_and_hpc_codecs.py), [scripts/augment_dev_falcons_and_preproc.py](../../scripts/augment_dev_falcons_and_preproc.py), and [scripts/render_global_vol_summary.py](../../scripts/render_global_vol_summary.py).

---

## 1. Worldwide Archive-Volume-Weighted Compression (`GLOBAL-VOL`) & Speed Pareto

### 1.1 Archive-Volume-Weighted Storage Ratios Across Lossless & Calibrated Error Tiers

![Scalar lossless worldwide archive-volume-weighted compression ratio (GLOBAL-VOL)](../images/global_vol_summary_a_lossless-dark.png)

*Figure 1(a): Lossless `GLOBAL-VOL` storage compression across the 74 scalar arrays (`Effort::Default` on `LPCodec2`, default presets on external codecs). Fractions such as `(61/74)` denote supported array subsets; the vertical tick `\|` (and parenthetical ratio) shows lossless compression after raw-sensor calibration and timestamp hygiene on 8 datasets.*

![All 78 arrays across calibrated error tiers (13-stratum GLOBAL-VOL)](../images/global_vol_summary_b_tiers-dark.png)

*Figure 1(b): `LPCodec2` (`Effort::Default`) across all 78 arrays comparing exact **Lossless** (`0` error) alongside four calibrated error-bounded lossy tiers (dithered `DitherMode::Auto` vs. undithered `DitherMode::None`). At **`±0.25σ`**, **`±0.50σ`**, and **`±1.00σ`**, every continuous array enforces strict per-sample error $`|\hat{x}_i - x_i| \le c\,\sigma_i`$ relative to its instrument/calibrated standard error $`\sigma_i`$ (`+1.04%`, `+4.08%`, `+15.47%` RMS white noise, while the 10 discrete/categorical/segmentation/clock arrays stay **strictly lossless**); **`VQ Crossover`** sets $`e_{\max,i} = \max(2\sigma_i,\; 1.5\,\sigma_{\text{innov}}\cdot\sigma_i/\sigma_{\text{med}})`$ (`~1 bit/value`, median `+112%` noise).*

![Breakdown across all 13 worldwide scientific archive strata](../images/global_vol_summary_c_strata-dark.png)

*Figure 1(c): Within-stratum storage compression across all 13 worldwide scientific archive strata (ordered by percentage share of global regular-array storage, logarithmic horizontal axis), comparing exact **Lossless** against subtractively dithered **`±0.25σ`**, **`±1.00σ`**, and **`VQ Crossover`** (`Effort::Default`; discrete/categorical arrays kept lossless).*

### 1.2 Single-Threaded (`1 Thread`) & Multi-Threaded (`18 Threads`) Throughput vs. Ratio

![Lossless compression speed vs. archive-weighted ratio (74 scalar arrays)](../images/speed_pareto_a_lossless_encode-dark.png)

*Figure 2(a): Exact lossless compression speed (`MB/s`, log scale) vs. `GLOBAL-VOL` ratio across the 74 scalar arrays (`1 thread` = solid markers; `18 threads` = hollow markers and dashed `LPCodec2` curve across `Effort::Best`, `Default`, `Fast`).*

![Lossless decompression speed vs. archive-weighted ratio (74 scalar arrays)](../images/speed_pareto_b_lossless_decode-dark.png)

*Figure 2(b): Exact lossless decompression speed (`MB/s`, log scale) vs. `GLOBAL-VOL` ratio across the 74 scalar arrays (`1 thread` and `18 threads`).*

![Calibrated ±0.25σ error-bounded compression speed vs. archive-weighted ratio](../images/speed_pareto_c_lossy_encode-dark.png)

*Figure 2(c): Calibrated **`±0.25σ`** error-bounded compression speed vs. `GLOBAL-VOL` ratio across the 70 additive-tolerance and exact-discrete scalar arrays (strict per-sample bound $`|\hat{x}_i - x_i| \le 0.25\,\sigma_i`$, `+1.04%` RMS noise inflation; 10 discrete arrays kept lossless; external codecs run on `1 thread`).*

![Calibrated ±0.25σ error-bounded decompression speed vs. archive-weighted ratio](../images/speed_pareto_d_lossy_decode-dark.png)

*Figure 2(d): Calibrated **`±0.25σ`** error-bounded decompression speed vs. `GLOBAL-VOL` ratio under the same per-sample $`|\hat{x}_i - x_i| \le 0.25\,\sigma_i`$ setting (`1 thread` and `18 threads`).*

### 1.3 Lossless Mode Table Across All 74 Scalar Arrays (`603.3 MB`, 13-Stratum `GLOBAL-VOL`)

Because several competitor codecs restrict dimensionality (e.g., `GeoZL` requires `>= 2D`, `LERC` requires `2D/3D`, `ZFP` requires `1D–4D`) or data types (e.g., `Pcodec` excludes `8`-bit types, `JPEG-LS` supports `2D/3D` `uint8`/`uint16`), every row below reports **both** the codec's 13-stratum worldwide scientific archive storage compression (`GLOBAL-VOL`) on its eligible arrays **and** `LPCodec2`'s `GLOBAL-VOL` compression on **that exact same subset**:

| Codec | Eligible Arrays (`Raw MB`) | Codec `GLOBAL-VOL` | **`LPCodec2` Matched Subset** | Worldwide Bytes Saved (Codec vs. `LPCodec2`) | Throughput (`Enc / Dec MB/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`LPCodec2` Default (`MT`, 18 threads)** | **74 / 74 (`603.3 MB`)** | **`2.48x`** | **`2.48x`** | **`59.8%` vs. `59.8%`** | `169.1 / 966.2` *(Python; `174.5 / 1,034.8` native Rust; `219.9 / 956.4` Fast)* |
| **`LPCodec2` Default (`1T`)** | **74 / 74 (`603.3 MB`)** | **`2.48x`** | **`2.48x`** | **`59.8%` vs. `59.8%`** | `24.9 / 186.5` *(Python; `33.3 / 189.3` Fast)* |
| *(Retired `LPCodec1 v0.5.0`, historical baseline)* | *74 / 74 (`603.3 MB`)* | *`2.37x`* | *`2.48x`* | *`-13.24 MB` corpus savings in `LPCodec2`* | *`42.2 / 181.7` (`1T`), `271.1 / 1050.7` (`18T`)* |
| **Meta `OpenZL-Generic` (`0.3.0`, level 7)** | **74 / 74 (`603.3 MB`)** | `2.17x` | **`2.48x`** (`+14.3%`) | `54.0%` vs. **`59.8%`** | `47.3 / 859.2` (`1T`) |
| `ByteShuf + Zstd-3` | 74 / 74 (`603.3 MB`) | `1.92x` | **`2.48x`** (`+29.2%`) | `47.8%` vs. **`59.8%`** | `240.8 / 1661.5` (`1T`) |
| `Blosc-Zstd3-Bitshuffle` (EOPF Zarr std) | 74 / 74 (`603.3 MB`) | `1.83x` | **`2.48x`** (`+35.5%`) | `45.5%` vs. **`59.8%`** | `339.0 / 1408.0` (`1T`) |
| `Zstd-3` | 74 / 74 (`603.3 MB`) | `1.76x` | **`2.48x`** (`+40.9%`) | `43.2%` vs. **`59.8%`** | `346.7 / 1291.7` (`1T`) |
| **`Pcodec-8` (`1.1.0`)** | 66 / 74 (`558.4 MB`) | `2.05x` | **`2.34x`** (`+14.1%`) | `51.2%` vs. **`57.3%`** | `183.6 / 1650.3` (`1T`) |
| **`GeoZL-Med-Entropy` (`0.31.0`, `>= 2D`)** | 61 / 74 (`550.9 MB`) | `2.06x` | **`2.50x`** (`+21.4%`) | `51.4%` vs. **`60.0%`** | `608.8 / 619.4` (`1T`) |
| `GeoZL-Med-Pivco` (`>= 2D`) | 61 / 74 (`550.9 MB`) | `2.02x` | **`2.50x`** (`+23.8%`) | `50.5%` vs. **`60.0%`** | `296.6 / 1020.1` (`1T`) |
| `GeoZL-Planar-Pivco` (`>= 2D`) | 61 / 74 (`550.9 MB`) | `1.98x` | **`2.50x`** (`+26.3%`) | `49.5%` vs. **`60.0%`** | `312.6 / 1922.2` (`1T`) |
| `GeoZL-Planar-Pfor` (`>= 2D`) | 61 / 74 (`550.9 MB`) | `1.84x` | **`2.50x`** (`+35.9%`) | `45.6%` vs. **`60.0%`** | `606.2 / 3168.8` (`1T`) |
| `OpenZL-Delta-FieldLZ` (`integers`) | 41 / 74 (`365.1 MB`) | `2.39x` | **`3.13x`** (`+31.0%`) | `58.2%` vs. **`68.1%`** | `39.9 / 732.7` (`1T`) |
| `OpenZL-Delta-Pivco` (`>=16-bit ints`) | 33 / 74 (`320.2 MB`) | `2.05x` | **`2.73x`** (`+33.2%`) | `51.1%` vs. **`63.4%`** | `691.0 / 1614.1` (`1T`) |
| `HDiff + Zstd-9` (`>= 2D integers`) | 31 / 74 (`321.2 MB`) | `2.27x` | **`3.14x`** (`+38.3%`) | `55.9%` vs. **`68.2%`** | `68.9 / 500.8` (`1T`) |
| `Falcons 1.1.0` Lossless (`1D–4D i8..f64`) | 73 / 74 (`594.9 MB`) | `1.68x` | **`2.54x`** (`+51.2%`) | `40.5%` vs. **`60.6%`** | `227.8 / 914.0` (`1T`; `229.8 / 918.2` `MT`) |
| `LERC 4.0` lossless (`2D/3D`) | 42 / 74 (`389.4 MB`) | `1.65x` | **`2.73x`** (`+65.5%`) | `39.6%` vs. **`63.4%`** | `208.9 / 795.9` (`1T`) |
| `JPEG-LS / CharLS` lossless (`2D/3D u8/u16`) | 12 / 74 (`112.4 MB`) | `3.54x` | **`4.34x`** (`+22.6%`) | `71.7%` vs. **`77.0%`** | `115.6 / 122.1` (`1T`) |
| `ZFP 1.0.1` Reversible (`1D–4D i32..f64`) | 38 / 74 (`253.3 MB`) | `1.23x` | **`2.22x`** (`+80.5%`) | `18.8%` vs. **`55.0%`** | `143.6 / 105.7` (`1T`) |

*(\*Weighted corpus ratio on all 74 scalar arrays; `LPCodecD` beats every universal and domain-specialized lossless baseline on its own supported subset while remaining 100% integer-decoded and Verus-verified.)*

### 1.4 Where Dictionary (`OpenZL`) & Multi-Bin (`Pcodec`) Codecs Lead Losslessly — and Holistic Archive Design

Across all 78 datasets (`74` scalar + `4` complex), `LPCodecD` is #1 or within `< 10%` of the best lossless codec on **70 arrays** (including 12th-order linear-predictive `FLAC-8` on the 5 acoustic waveforms, `osisaf_ice_drift_4d` at `1.90` vs. `OpenZL` `2.16` and `Pcodec` `2.35` bits/element, and `argo_socean_temp_2d` at `5.26` vs. `Pcodec` `5.99` and `OpenZL` `5.03` bits/element via `±1 ULP` `DecimalScale` detection). The **remaining datasets** where `OpenZL` or `Pcodec` leads losslessly by `>= 10%` share a clear upstream structural cause—discrete low-bit-depth readings expanded onto irregular grids that inject empty binary gap bits between rungs:

1. **Non-linear lookup tables & stretched detector ladders (`goes18_abi_rrqpe_3d`: `LPCodecD` `3.76` vs. `OpenZL` `2.69` b/el; `cells3d_confocal_4d`: `11.29` vs. `10.28` b/el):** `goes18_abi_rrqpe_3d` uses only `1,720` discrete `uint16` Z–R rainfall lookup codes (`33 -> 596 ...`), and `cells3d_confocal_4d` stretches 13-bit photomultiplier counts (`8,563` levels) across `0..65535`. Monotone rank compaction (`x -> rank(x)`) ahead of `LPCodecD` reaches `2.49` and `10.22` b/el (#1 on both), but embedding a `1.5–2.5 KB` lookup table in every `32 KB` Zarr chunk header would cost `0.4–1.2` b/el of framing overhead; storing raw retrieval/detector integers with a dataset-wide Zarr or Climate-and-Forecast (`CF`) lookup/scale table achieves the full gain at `0 B/chunk`.
2. **Per-gate fractional calibration multipliers (`jason3_waveforms_2d`: `14.25` vs. `OpenZL` `10.01` b/el):** Ground SGDR processing multiplies `~8`-bit (`174–229` levels) Poseidon-3B radar counts by `104` distinct gate gains (`1001.8..1044.7`) and rounds to `int32` (`gcd = 1`). `OpenZL`'s `FieldLZ` matches repeated `int32` gate tokens (`10.01` b/el), whereas archiving uncalibrated gate counts + a `104`-float gate-gain attribute compresses to `~5.4` b/el.
3. **Discrete polar-to-Cartesian float expansion (`openneuro_mri_t2star_complex_3d`: `48.6` vs. `OpenZL` `31.3` b/complex):** Converting `11–13`-bit discrete NIfTI magnitude and phase images to `mag * exp(i * phase)` produces repeated 8-byte `complex64` pairs matched by `OpenZL`; at physical scanner noise (`±0.25σ`), `LPCodecD` compresses the complex volume `5.88×` (`10.9` b/complex) without phase-wrap cliffs.
4. **Redundant broker timestamps, variable sub-frame polling & sub-bit orbital curvature (`pco_airq_kafkats_1d` `8.54` vs. `OpenZL` `3.80`, `pco_airq_timestamp_1d` `18.86` vs. `Pcodec` `14.99`, and `jason3_altitude_1d` `2.45` vs. `OpenZL` `1.56` b/el):** In `pco_airq_*`, a single Plantower PMS5003 optical particle counter ticks every `~870.6 ms` while the host logger steps by `{1, 2, 3}` hardware sub-frames (`~871, 1741, 2612 ms`) and `KafkaTimestamp` duplicates the 64-bit sensor epoch plus `~15 ± 2 ms` network ingestion lag. Storing broker arrival lag as a millisecond integer offset (`kafkats_ms - timestamp_ms`) drops `LPCodec2` from `8.54 → 3.29 b/el` (`Pcodec` `4.29 → 2.95`, `OpenZL` `3.80 → 2.95`), separating the integer `870.6 ms` tick index from microsecond jitter drops `pco_airq_timestamp_1d` from `18.86 → 16.68 b/el` in `LPCodec2`, and across all 8 calibration-curve and clock-normalized datasets (marked by black vertical lines `|` on the lossless bars in Panel (a) above and Appendix A), 78-array `LPCodec2` lossless `GLOBAL-VOL` rises from **`2.28×` to `2.34×`**. Meanwhile, `jason3_altitude_1d` is already compressed `13.1×` (`96.5%` of 2nd differences in `{-1, 0, +1, +2}`, where `OpenZL` packs multi-sample `(0, 0, +1)` curvature runs below single-symbol `H₀ = 1.99` b/el).

---

## 2. Error Autocorrelation, Regional Averaging & Block Seams (`512 × 512` Smooth Geophysical Field, `τ = 0.005 K`)

Evaluating all bounded-error families at the same pointwise error ceiling $`|\hat{x}_i - x_i| \le 0.005\,\text{K}`$ (`Δ = 0.01 K`) reveals three distinct statistical regimes in the reconstruction error $e = \hat{x} - x$:

| Codec (`max_error = 0.005 K`) | Ratio | MaxErr | Mean Bias | Lag-1 `AC₁` | `16×16` Box-Mean Excess | Statistical Regime |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| **`LPCodecD` Subtractive Dither** | `40.31x` | `0.00497` | **`+8.8e-6`** | **`+0.0038`** | **`0.99×`** | **Unbiased white noise ($1/\sqrt{M}$ averaging, zero seams)** |
| **`LPCodecD` Near-Lossless (`0 -> 0`)** | `40.31x` | `0.00497` | **`+8.8e-6`** | **`+0.0038`** | **`0.99×`** | **Same + exact `0 -> 0` preservation (`earth-compress` contract)** |
| `LPCodecD` Undithered | `65.96x` | `0.00497` | `-7.8e-5` | `+0.6542` | `3.56×` | Scalar quantization plateaus (*terracing*) |
| `GeoZL-Med-Entropy-Linear` | `107.70x` | `0.00497` | `+6.7e-5` | `+0.6443` | `3.55×` | Scalar quantization plateaus (*terracing*) |
| `Quant + Pcodec-8` (`quant-pco`) | `52.32x` | `0.00497` | `-7.7e-5` | `+0.6538` | `3.56×` | Scalar quantization plateaus (*terracing*) |
| `LERC 4.0` | `19.76x` | `0.00500` | `-9.1e-4` | `+0.5118` | `6.18×` | Per-tile offset quantization plateaus |
| `ZFP 1.0.1` (`FIXED_ACCURACY`) | `8.30x` | `0.00073` | `-4.1e-5` | `+0.4814` | `4.55×` | $4\times 4$ block-transform correlation + `2.82×` border gradient spikes |
| `MGARD 1.7.0` ($L^\infty$ `ABS`) | `50.28x` | `0.00180` | — | **`+0.9709`** | `16.01×`* | Hierarchical tent-basis low-wavenumber error |
| `SZ3 3.4.0` (`ABS`) | `791.98x` | `0.00497` | — | **`+0.9839`** | `17.98×`* | Cubic-spline wave-mode approximation error |
| `SPERR 0.8` (`mode='pwe'`) | **`987.36x`** | `0.00299` | `-9.3e-6` | **`+0.9561`** | **`8.20×`** | Biorthogonal wavelet basis correlation |

*(\*`64×64` box-mean excess from [error_bounded_codecs.json](./error_bounded_codecs.json); `SPERR`, `SZ3`, and `MGARD` compress smooth noiseless synthetic waves very compactly because wavelets, splines, and multigrid finite elements fit smooth waves within $`\pm\tau`$, turning the error itself into a smooth wave that fails to average down as $`1/\sqrt{M}`$; undithered scalar quantizers `GeoZL-Linear`, `Quant+Pco`, and `LERC` create flat stair-step plateaus with `AC₁ = +0.51..+0.65` and `3.55×–6.18×` regional-averaging excess; **`LPCodecD` Subtractive Dither** is the only method achieving flat white error `AC₁ ≈ 0` and ideal `0.99×` $`1/\sqrt{256}`$ regional averaging while jumping from `LPCodec1`'s `21.87x` to `40.31x` via closed-loop `PIPE` dither conditioning.)*

---

## 3. Pointwise Bounded-Error Performance & `NaN`/`nodata` Safety on 15 Real Scientific & EO Arrays

| Dataset (`dtype`, `nodata`, `τ`) | **`LPCodec2` SubDith** (`CR` / `AC₁`) | `GeoZL-Linear` (`CR` / `AC₁`) | `LERC 4.0` (`CR` / `AC₁`) | `Quant+Pco` (`CR` / `AC₁`) | `SPERR` `PWE` (`CR` / `AC₁`) | `SZ3` / `JPEG-LS` (`CR` / `AC₁`) | `ZFP 1.0` (`CR` / `AC₁`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `era5_mslp_3d` (`f32`, `1.0 Pa`) | **`7.50x` / `-0.001`** | `5.59x` / `+0.000` | `3.40x` / `+0.000` | `4.93x` / `+0.000` | `6.95x` / `+0.040` | `5.71x` (`SZ3`) | `2.96x` / `+0.106` |
| `era5_u10_wind_3d` (`f32`, `0.02 m/s`) | **`6.51x` / `+0.000`** | `5.56x` / `-0.000` | `3.73x` / `-0.001` | `4.70x` / `-0.001` | `5.78x` / `+0.034` | `5.43x` (`SZ3`) | `2.91x` / `+0.127` |
| `era5_sst_3d` (`f32`, `NaN`, `0.01 K`) | **`26.36x` / `+0.000`** | `7.78x` / `+0.042` | `6.32x` / `+0.006` | `4.36x` / `+0.011` | `17.08x`* / `+0.201` | `15.19x` (`SZ3`) | `5.11x`* / `+0.102` |
| `cmip6_ocean_thetao_4d` (`f32`, `NaN`, `2 mK`) | **`12.49x` / `-0.001`** | `7.00x` / `+0.005` | `4.42x` / `+0.005` | `3.75x` / `+0.005` | *(no 4D)* | `5.44x` (`SZ3`) | `3.44x`* / `+0.127` |
| `jwst_smacs0723_nircam_3d` (`f32`, `NaN`, `5e-4`) | **`8.06x` / `-0.002`** | `7.85x` / `-0.002` | `5.63x` / `+0.000` | `7.41x` / `+0.001` | `7.42x`* / `+0.028` | `7.34x` (`SZ3`) | `2.31x`* / `+0.123` |
| `tropomi_co_qa_2d` (`f32`, `NaN`, `0.01`) | **`32.93x` / `-0.001`** | `20.84x` / `+0.176` | `20.78x` / `+0.159` | `5.34x` / `+0.176` | `339.3x`* / `+0.038` | `5.34x` (`SZ3`) | `10.28x`* / `+0.110` |
| `emdb_cryoem_map_3d` (`f32`, `0.012`) | `34.29x` / **`-0.000`** | `35.62x` / `+0.129` | `14.72x` / `+0.124` | `35.74x` / `+0.129` | `47.04x` / `+0.227` | **`50.64x`** (`SZ3`) | `5.96x` / `+0.124` |
| `nyx_baryon_density_3d` (`f32`, `0.05`) | `15.50x` / **`+0.000`** | `16.76x` / `+0.171` | `7.81x` / `+0.145` | `14.15x` / `+0.177` | `25.33x` / `+0.360` | **`32.02x`** (`SZ3`) | `6.80x` / `+0.143` |
| `porotomo_das_2d` (`f32`, `2e-4`) | **`8.32x` / `+0.001`** | `6.83x` / `-0.001` | `4.68x` / `+0.001` | `6.69x` / `-0.001` | `6.38x` / `+0.027` | `6.94x` (`SZ3`) | `3.38x` / `+0.122` |
| `silesia_xray_2d` (`u16`, `τ = 2`) | `3.55x` / **`+0.000`** | `3.19x` / `+0.000` | `2.54x` / `+0.000` | `3.36x` / `-0.000` | *(float only)* | **`3.58x`** (`JPEG-LS`) | *(no u16)* |
| `goes18_abi_limb_3d` (`u16`, `nd=65535`, `τ=16`) | **`2.76x` / `-0.001`** | `2.10x` / `+0.006` | `1.97x` / `+0.004` | `1.82x` / `+0.015` | *(float only)* | `2.34x`† / `2.21x` (`sg`) | *(no u16)* |
| `hsi_paviau_3d` (`u16`, `103` bands, `τ=6`) | **`4.90x` / `+0.000`** | `2.62x` / `-0.000` | `2.06x` / `-0.000` | `2.57x` / `-0.000` | *(float only)* | `2.86x` (`JPEG-LS`) | *(no u16)* |
| `sentinel2_l2a_4d` (`u16`, `nd=0`, `τ=5`) | **`3.44x` / `+0.002`** | `3.12x` / `+0.009` | `2.27x` / `+0.011` | `2.88x` / `+0.009` | *(float only)* | `3.21x`† / `3.21x` (`sg`) | *(no u16)* |
| `noaa_oisst_3d` (`i16`, `nd=-999`, `τ=2`) | **`9.76x` / `+0.000`** | `4.88x` / `+0.123` | `3.70x` / `+0.029` | `2.57x` / `+0.025` | *(float only)* | *(u8/u16 only)* | *(no i16)* |
| `medical_ct_abdo_3d` (`i16`, `nd=-1024`, `τ=8`) | **`10.61x` / `-0.001`** | `7.38x` / `+0.133` | `5.10x` / `+0.114` | `2.62x` / `+0.135` | *(float only)* | *(u8/u16 only)* | *(no i16)* |

Key findings across real datasets:
1. **`NaN` and in-band `nodata` mask safety (`*` and `†`):**
   - Passing any `NaN`-masked array directly to **`SPERR`**, **`ZFP`**, or **`MGARD`** fails outright (`sperr_comp_2d returned 'other error'`) or overwrites `NaN` masks with finite values (`*` entries therefore impute `NaN`s with the median before compression; wrapping `SPERR` in `Compression Safeguards` `sg-sperr-pwe` rescues exact `NaN`s at additional bit cost, e.g. `17.08x -> 14.3x` on `era5_sst_3d`).
   - Similarly, **`JPEG-LS Near`** (`†`) has no `nodata` mask and corrupts `nodata = 65535` space pixels on `goes18_abi_limb_3d` and `nodata = 0` swath edges on `sentinel2_l2a_4d`; wrapping it in **`Compression Safeguards` (`sg-jpegls-near`)** restores exact sentinel & zero safety (`2.34x -> 2.21x`), whereas **`LPCodecD`** guarantees bidirectional `nodata` & categorical preservation natively (`2.76x` and `3.44x`) via verified `pt_words` collision routing with zero external wrapper overhead.
2. **Multi-dimensional prediction vs. 2D plane-by-plane codecs:** On 3D/4D spatio-temporal and hyperspectral stacks (`hsi_paviau_3d` `4.90x` vs. `2.86x` `JPEG-LS` and `2.62x` `GeoZL-Linear`; `noaa_oisst_3d` `9.71x` vs. `4.88x` `GeoZL-Linear`; `cmip6_ocean_thetao_4d` `12.49x` vs. `7.00x` `GeoZL-Linear`), predicting across time, depth, and spectral bands in addition to 2D image planes yields `1.6×–2.0×` higher compression.
3. **Wavelet smoothness vs. uncorrelated white error:** On smooth cryo-EM and cosmological simulation density fields (`emdb_cryoem_map_3d` and `nyx_baryon_density_3d`), `SPERR`'s 3D biorthogonal wavelets achieve `1.37×–1.63×` higher ratios (`47.0x` vs. `34.3x` and `25.3x` vs. `15.5x`), at the direct cost of correlated wavelet errors (`AC₁ = +0.23..+0.36`), whereas **`LPCodecD` Subtractive Dither** holds `|AC₁| <= 0.002` across all `15/15` datasets.

---

## 4. Pointwise `Relative` Error vs. Value-Range `REL` (`SZ3` / `MGARD`)

`SZ3 3.4.0` and `MGARD` define `REL` relative to the **global array range** (`eb * (max - min)` or `eb * ||x||_∞`), which collapses to a uniform absolute step and **destroys small-amplitude signals in multi-decade fields**:

| Dataset | `keepbits` (`pw_rel` Bound) | **`LPCodecD` Relative** (`Viol%`) | `SZ2` `PW_REL` (`Viol%`) | `SZ3` `VR_REL` (`Viol%`) | `MGARD` `REL` (`Viol%`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cloudnet_lidar_beta_2d` ($10^{-11}\dots 10^{-3}$) | `7` (`0.389%`) | **`17.91x`** (`0.0%`) | `12.46x` (`0.0%`) | *`28.26x` (**`91.1%` viol**)* | *`42.67x`* (**`96.3%` viol**) |
| `cloudnet_lidar_beta_2d` ($10^{-11}\dots 10^{-3}$) | `10` (`0.049%`) | **`12.59x`** (`0.0%`) | `9.20x` (`0.0%`) | *`23.44x` (**`91.9%` viol**)* | *`23.54x`* (**`96.2%` viol**) |
| `sentinel1_rtc_4d` (SAR speckle) | `5` (`1.538%`) | **`5.62x`** (`0.0%`) | `5.46x` (`0.0%`) | *`2023x` (**`99.2%` viol**)* | N/A |
| `tessera_scales_3d` (positive scales) | `7` (`0.389%`) | **`5.18x`** (`0.0%`) | `4.81x` (`0.0%`) | *`5.50x` (**`2.5%` viol**)* | *`3.73x` (`0.1%` viol)* |
| `era5_mslp_3d` (`94–105 kPa`) | `10` (`0.049%`) | **`21.28x`** (`0.0%`) | `20.70x` (`0.0%`) | `11.06x` (`0.0%`) | `8.95x` (`0.0%`) |

---

## 5. Quarantined Post-Freeze External Holdout Protocol (`lpcodec_heldout_v2`)

To prevent any tuning bias during `LPCodecD` development, post-freeze `LPCodec2` evaluation (`lpcodec_heldout_v2`) will pair two strictly quarantined unseen benchmarks (**zero sample arrays downloaded or inspected prior to format freeze**):
1. **External Earth-observation & climate benchmark ([`earth-compress/benchmark`](https://github.com/earth-compress/benchmark), National Oceanography Centre & Asterisk Labs / ARIA, `585` samples across `27` corpora):** Evaluated both across **all 27 corpora** for direct leaderboard comparability (using fixed deterministic `DitherMode::Seeded` keys, `preserve_zero_in_lossy = true` in `near-lossless` mode where exact `0 -> 0` is checked, and `preserve_zero_in_lossy = false` in `lossy` mode) and across the **strictly mission-disjoint 21-corpus subset** (`Landsat 1–8 MSS/TM/ETM+/OLI/TIRS`, `Sentinel-2 L1C 10m/20m/60m`, `Sentinel-1 GRD IW`, `NASA EMIT 285-band L2A`, `Copernicus DEM GLO-30`, `GPM IMERG`, `ERA5 t2m/tcc` GRIB codes, `AlphaEarth v1`, `Clay v1.5`).
2. **Non-Earth unseen scientific holdout supplement:** Covering the non-Earth modalities of LPCodec's 10-domain scope (medical imaging, microscopy/crystallography, astrophysics, geophysics/acoustics, numerical simulations, biodiversity bioacoustics, and sensor logs).

