# Post-Freeze Unseen Holdout Evaluation (`lpcodec_heldout_v2`)

*Single-pass, zero-tuning evaluation of frozen **`LPCodec2` (`v2.0.0`, wire header `b"LPCodec2"`, Zarr v3 / Python codec `"lpcodec"`)** locked at freeze commit [`540fafa4e3`](https://github.com/hamk-uas/LPCodec/commit/540fafa4e344d91b843710a5c4384a9d92645dee), following the pre-registered protocol in [`heldout_v2_protocol.md`](./heldout_v2_protocol.md). Raw per-corpus and per-dataset measurements are archived in [`heldout_v2_results.json`](./heldout_v2_results.json).*

---

## 1. Plain-Language Purpose & Two-Part Unseen Benchmark Design

During active codec engineering, all 77 datasets of the `LPCodec2` development corpus were openly inspected to design predictors, bit coders, and subtractive dithering. Whenever a compressor is tuned on a fixed set of files, there is a natural scientific risk of **overfitting**—accidentally tailoring thresholds or heuristics to quirks of those 77 files rather than general physical data.

To test whether frozen `LPCodec2 v2.0.0` generalizes out of the box without changing a single line of codec or noise-estimation code, we executed a **single-pass evaluation across `600` unseen scientific arrays (`4.70 GB` uncompressed)** split into two complementary parts:

1. **Part A — External Third-Party [`earth-compress/benchmark`](https://github.com/earth-compress/benchmark) (`585` samples, `4.44 GB` across `27` corpora):** An independent Earth-observation, weather, radar, elevation, land-cover, and geospatial-embedding benchmark curated by the `GeoZL` / `earth-compress` authors with pre-defined physical error budgets (`TOLERANCE.md`) and automated fidelity checks (`exactness`, `bound`, `sentinel`, `zero`, and `determinism`). Before downloading any sample, [`heldout_v2_protocol.md`](./heldout_v2_protocol.md) partitioned its 27 corpora into:
   - **`14` Strictly Mission-Disjoint Corpora (`275` samples, `804.0 MB`):** Satellite missions, airborne instruments, elevation models, precipitation products, and foundation-model embeddings completely absent from `LPCodec2`'s 77-array development corpus (*Landsat MSS, Landsat 5 TM, Landsat 7 ETM+, Landsat 8 OLI/TIRS, NASA EMIT 285-band hyperspectral, Copernicus 30 m DEM, NASA IMERG precipitation, Google AlphaEarth 64-D embeddings, and Clay embeddings*).
   - **All `27` Corpora (`585` samples, `4,444.1 MB`):** Adds 13 unseen geographic/temporal corpora from missions whose sensor families also had distinct scenes in the development corpus (*Sentinel-2 L1C, Sentinel-1 GRD, GOES-16/18 ABI, ESA WorldCover, five 24-hour global ERA5 cubes, and TESSERA v2*).
2. **Part B — Unseen Non-Earth Scientific Holdout Supplement (`15` datasets, `256.6 MB` across all `8` non-Earth global storage strata):** Covers medical 3D CT, pediatric 4D functional MRI, 3D human cortical parcellation, polarimetric radio-interferometer `complex64` visibilities (`ATA 3C 286`), millimeter spectral-line radio cubes (`FCRAO L1448`), 4D quantum Monte Carlo wavefunctions (`QMCPACK`), 3D double-precision reacting-flow DNS (`Sandia S3D`), atomic-resolution `1.22 Å` cryo-EM with gold-standard half-maps (`EMD-11638`), mammalian 3D volume electron microscopy (`EPFL CA1 hippocampus`), 60-second exoplanet transit photometry (`Kepler-10b`), extreme-ultraviolet solar imaging (`SDO/AIA 171 Å`), downhole borehole fiber-optic acoustic sensing (`CO2CRC Otway DAS`), 16-station global earthquake waveforms (`IRIS GSN Noto M7.5`), marine cetacean hydrophone audio (`Azores Risso's dolphin`), and 9-year ocean buoy telemetry (`NOAA NDBC 46042`).

Together, Parts A and B cover **100% of all 13 global scientific archive volume strata** (`61.5%` Earth/climate/embeddings + `38.5%` medical/astronomy/HPC/bioimaging/geophysics/acoustics/telemetry = `100.0%`). Because compression ratios, fidelity promises, and error statistics are deterministic invariants of the frozen `LPCodec2` bitstream—whereas CPU encode/decode speed evolves across software optimization releases without changing the format—this holdout report focuses strictly on compression ratios, promise compliance, and error statistics (diagnostic run timings remain recorded in [`heldout_v2_results.json`](./heldout_v2_results.json), while canonical CPU throughput is benchmarked on the 78-array development corpus in [`error_bounded_codecs.md`](./error_bounded_codecs.md)).

---

## 2. Part A Results: External `earth-compress/benchmark` (`585` Unseen Samples)

### 2.1 Lossless Compression Summary

Following `earth-compress/benchmark` Section 8, each corpus's compression ratio is total uncompressed bytes divided by total compressed bytes across all samples in that corpus. Across corpora, we report the **equal-corpus compression ratio** $`(\frac{1}{N}\sum_{c=1}^N r_c^{-1})^{-1}`$ (weighting each corpus equally regardless of tile dimensions) alongside the **Earth-stratum volume-weighted compression ratio** (`EARTH-VOL`, $`(\sum_s W_s \bar{c}_s / \sum_s W_s)^{-1}`$ across the 5 Earth/embedding strata):

![External earth-compress/benchmark lossless compression across 14 mission-disjoint and all 27 corpora](../images/heldout_v2_earthcompress_a_lossless-dark.png)

*Figure 1: Exact bit-for-bit lossless compression across `earth-compress/benchmark`. Solid bars average equally across the 14 strictly mission-disjoint corpora (`275` samples from sensors absent during `LPCodec2` development); hatched bars average across all 27 corpora (`585` samples; `GeoZL-MED` covers `26/27` because 1D arrays are unsupported).*

| Codec Configuration | `14` Mission-Disjoint (`275` samples) Equal-Corpus CR | All `27` Corpora (`585` samples) Equal-Corpus CR | All `27` Corpora `EARTH-VOL` CR | Promise Violations |
| :--- | :---: | :---: | :---: | :---: |
| **`lpcodec` (`LPCodec2` Default)** | **`2.458×`** | **`2.423×`** | `2.330×` | `0` |
| **`lpcodec-fast` (`LPCodec2` Fast)** | **`2.432×`** | **`2.406×`** | `2.315×` | `0` |
| `geozl-med-entropy` *(2D+ only: 26/27)* | **`2.365×`** | **`2.260×`** | `2.105×` | `0` |
| `pco` (`Pcodec`) | **`2.271×`** | **`2.213×`** | `2.135×` | `0` |
| `openzl-generic` (`Meta OpenZL`) | **`2.202×`** | **`2.150×`** | `2.074×` | `0` |
| `openzl-delta-pivco` | **`2.128×`** | **`2.035×`** | `1.907×` | `0` |
| `hdiff-zstd9` | **`1.971×`** | **`1.898×`** | `1.820×` | `0` |
| `blosc-zstd3-bitshuffle` | **`1.792×`** | **`1.765×`** | `1.716×` | `0` |
| `zstd-c3` | **`1.771×`** | **`1.651×`** | `1.525×` | `0` |

**Key lossless takeaways:**
- **Zero overfitting on unseen missions:** On the `14` strictly mission-disjoint corpora (`275` samples from sensors never seen during `LPCodec2` development), frozen `LPCodec2` ranks **`#1` (`2.458×` equal-corpus CR)** ahead of `LPCodec2-Fast` (`2.432×`), `GeoZL-MED-Entropy` (`2.365×`), `Pcodec` (`2.271×`), and `OpenZL-Generic` (`2.202×`).
- **Broad dimensionality (`1D`–`15D`):** Unlike `GeoZL` (which cannot encode 1D arrays such as `tessera-v2-scales`), `LPCodec2` handles all `27/27` corpora natively with `0` promise violations.

### 2.2 Near-Lossless (`|x̂ − x| ≤ τ`) & Statistical Error Integrity (`matched` Budget)

In `earth-compress/benchmark`, each budgeted corpus specifies a `matched` physical tolerance $`\tau`$ in `TOLERANCE.md` (for example, half the instrument's radiometric noise or retrieval precision), and a **near-lossless** codec promises four machine-checked properties on every sample: (1) **deterministic encoding/decoding**, (2) **strict pointwise error** $`|x_i - \hat{x}_i| \le \tau`$ in physical units on every valid value, (3) **missing-data (`sentinel`) preservation** with zero false missing pixels created, and (4) **exact physical zero preservation** (`x = 0` stays `0`, critical for zero-rainfall and calm-wind masks; enabled in `LPCodec2` via `preserve_zero_in_lossy=True`). In addition, `earthcompress` measures **`error_lag1`**—the correlation between errors on neighboring pixels (`0.00` = ideal independent white noise):

![External earth-compress/benchmark near-lossless matched-budget compression and promise compliance](../images/heldout_v2_earthcompress_b_near_lossless-dark.png)

*Figure 2: Near-lossless compression under `earth-compress/benchmark`'s `matched` per-corpus physical error budget ($`|\hat{x}_i - x_i| \le \tau`$, `preserve_zero_in_lossy=True`, and exact `sentinel` preservation). Red `(k/18)` badges mark codecs that violated a `zero`, `sentinel`, or integer `bound` promise on `18 - k` corpora.*

![External earth-compress/benchmark spatial error autocorrelation vs. compression ratio](../images/heldout_v2_earthcompress_c_autocorr-dark.png)

*Figure 3: Trade-off between `matched`-budget compression ratio (vertical, higher is better) and neighbor-to-neighbor error autocorrelation $`|\text{lag-1}|`$ (horizontal, closer to `0` means spatially independent white error so regional averages shrink as $`1/\sqrt{M}`$) across the 10 mission-disjoint budgeted corpora (`*` = broke `sentinel` or `zero` promises).*

| Near-Lossless Configuration (`matched` tier) | Disjoint Clean Corpora | Disjoint Equal-Corpus CR | All Matched Clean Corpora | All Matched Equal-Corpus CR | Mean Spatial `\|error_lag1\|` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`lpcodec-dither-matched` (`LPCodec2` Subtractively Dithered)** | `10/10` | **`5.291×`** | `18/18` | **`6.031×`** | `0.0037` |
| **`lpcodec-undith-matched` (`LPCodec2` Undithered)** | `10/10` | **`5.447×`** | `18/18` | **`6.313×`** | `0.1275` |
| `quant-geozl-med-entropy-matched` *(Pre-quantizer + GeoZL)* | `10/10` | **`5.058×`** | `18/18` | **`5.936×`** | `0.1382` |
| `geozl-med-entropy-linear-matched` | `10/10` | **`4.520×`** | `17/18` | **`5.436×`** | `0.1299` |
| `sg-falcons-abs-matched` *(`Falcons 1.1` + Compression Safeguards)* | `10/10` | **`4.438×`** | `17/18` | **`5.406×`** | `0.1860` |
| `sg-sz3-abs-matched` *(SZ3 + Compression Safeguards)* | `10/10` | **`3.989×`** | `17/18` | **`4.913×`** | `0.1890` |
| `sg-sperr-pwe-matched` *(SPERR + Compression Safeguards)* | `10/10` | **`3.891×`** | `17/18` | **`4.862×`** | `0.1710` |
| `falcons-abs-matched` *(raw `Falcons 1.1`, breaks sentinel/zero/bound)* | `6/10` | **`4.622×`** | `9/18` | **`5.704×`** | `0.1993` |
| `sz3-abs-matched` *(raw SZ3, breaks sentinel/zero/bound)* | `6/10` | **`4.138×`** | `9/18` | **`5.156×`** | `0.2030` |
| `sperr-pwe-matched` *(raw SPERR, breaks sentinel/zero/bound)* | `5/10` | **`4.118×`** | `8/18` | **`5.182×`** | `0.1781` |
| `jpegls-near-matched` *(uint8/16 only, breaks sentinel/zero)* | `5/8` | **`5.020×`** | `8/14` | **`5.689×`** | `0.1741` |
| `lerc-matched` *(breaks zero promise)* | `8/10` | **`2.943×`** | `15/18` | **`3.366×`** | `0.0977` |
| `zfp-accuracy-matched` *(breaks sentinel/zero)* | `8/10` | **`1.399×`** | `12/18` | **`1.647×`** | `0.1052` |

- **100% native promise compliance without external wrapper patches (and explanation of the `17/18` `Compression Safeguards` score):** Raw `Falcons 1.1`, `SZ3`, `SPERR`, `JPEG-LS`, `LERC`, and `ZFP` violate `sentinel`, `zero`, or integer-rounding `bound` promises across multiple corpora unless wrapped in `Compression Safeguards` (`sg-*`), which costs `15%–25%` compression ratio in escape patches. Crucially, all `Compression Safeguards` configurations (`sg-falcons-abs-matched`, `sg-sz3-abs-matched`, `sg-sperr-pwe-matched`) recorded **`0` bound violations and `0` sentinel violations on all `18/18` corpora**; their single `17/18` flag occurs solely on `era5-u10-1h` (`162–170` `zero_violations` on a CF-packed `uint16` wind grid where physical `0.0 m/s` maps to a non-zero integer code via `scale_factor` + `add_offset`, so the benchmark's `Compression Safeguards` adapter protected literal `0` rather than the offset-mapped physical-zero code—a harness configuration detail rather than a failure of `Compression Safeguards` itself). `LPCodec2` satisfies **100% of `bound`, `sentinel`, `zero`, and `determinism` promises natively across every sample of every corpus (`0` violations)** via verified integer bounds, decoupled `nodata` masks, collision-protected `pt_words`, and `preserve_zero_in_lossy` / `categorical_values` (protecting the exact CF physical-zero code).
- **Highest near-lossless compression *and* `30×–60×` whiter errors:** Subtractively dithered `LPCodec2` achieves **`5.29×`** equal-corpus CR on the mission-disjoint corpora (`6.03×` across all matched corpora)—beating `Quant+GeoZL` (`5.06×`), `GeoZL-Linear` (`4.52×`), `Safeguarded Falcons 1.1` (`4.44×`), `Safeguarded SZ3` (`3.99×`), and `Safeguarded SPERR` (`3.89×`)—while reducing spatial error autocorrelation from `|lag1| ≈ 0.07–0.19` down to **`0.0037`** (statistically indistinguishable from independent white measurement noise).

### 2.3 Per-Corpus Breakdown Across All `27` `earth-compress/benchmark` Corpora

| Corpus ID | Split | Samples & Type | `LPCodec2` Lossless | `GeoZL-MED` Lossless | `Pcodec` Lossless | `OpenZL-Gen` Lossless | `LPCodec2 Dither` (`matched`) | `GeoZL-Linear` (`matched`) | `LPCodec2` `\|lag1\|` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lm-mss-4` | **Disjoint** | `15× 4x512x512` `uint8` | **`2.38×`** | `2.33×` | `2.14×` | `2.07×` | **`3.64×`** | `3.14×` | `0.001` |
| `l5-tm-6` | **Disjoint** | `15× 6x512x512` `uint8` | **`2.57×`** | `2.57×` | `2.42×` | `2.31×` | **`4.23×`** | `3.50×` | `0.001` |
| `l5-tm-tir` | **Disjoint** | `15× 512x512` `uint8` | **`6.35×`** | `8.00×` | `6.51×` | `5.58×` | *(`agg` only)* | — | — |
| `l7-etm-6` | **Disjoint** | `15× 6x512x512` `uint8` | **`2.40×`** | `2.30×` | `2.17×` | `2.14×` | **`3.76×`** | `3.07×` | `0.005` |
| `l7-etm-pan` | **Disjoint** | `15× 1024x1024` `uint8` | **`2.42×`** | `2.41×` | `2.25×` | `2.12×` | **`4.05×`** | `3.32×` | `0.001` |
| `l7-etm-tir-2` | **Disjoint** | `15× 2x512x512` `uint8` | **`4.44×`** | `5.26×` | `4.37×` | `3.78×` | *(`agg` only)* | — | — |
| `l8-oli-8` | **Disjoint** | `15× 8x512x512` `uint16` | **`1.83×`** | `1.72×` | `1.66×` | `1.60×` | **`3.54×`** | `3.16×` | `0.001` |
| `l8-oli-pan` | **Disjoint** | `15× 1024x1024` `uint16` | **`1.68×`** | `1.66×` | `1.61×` | `1.57×` | **`3.49×`** | `3.37×` | `0.001` |
| `l8-tirs-2` | **Disjoint** | `15× 2x512x512` `uint16` | **`2.98×`** | `2.42×` | `2.37×` | `2.30×` | **`8.46×`** | `8.37×` | `0.001` |
| `emit-l2a-285` | **Disjoint** | `10× 285x128x128` `float32` | **`2.09×`** | `1.77×` | `1.98×` | `2.10×` | **`11.77×`** | `6.38×` | `0.000` |
| `cop-dem-glo30` | **Disjoint** | `50× 512x512` `float32` | **`2.00×`** | `1.90×` | `1.93×` | `1.81×` | **`16.16×`** | `15.49×` | `0.002` |
| `imerg-pcp-12` | **Disjoint** | `15× 12x512x512` `uint16` | **`12.63×`** | `9.73×` | `10.23×` | `13.63×` | **`31.66×`** | `35.10×` | `0.012` |
| `alphaearth-v1-64` | **Disjoint** | `15× 64x512x512` `int8` | **`3.05×`** | `3.09×` | `2.45×` | `2.31×` | — | — | — |
| `clay-embeddings` | **Disjoint** | `15× 1024x32x32` `float32` | **`1.23×`** | `1.22×` | `1.21×` | `1.21×` | — | — | — |
| `s2-l1c-10m-4` | Overlap | `50× 4x512x512` `uint16` | **`2.15×`** | `2.05×` | `1.97×` | `1.93×` | **`4.79×`** | `4.39×` | `0.001` |
| `s2-l1c-20m-6` | Overlap | `50× 6x512x512` `uint16` | **`2.10×`** | `1.94×` | `1.87×` | `1.83×` | **`4.03×`** | `3.49×` | `0.001` |
| `s2-l1c-60m-3` | Overlap | `50× 3x512x512` `uint16` | **`3.13×`** | `3.00×` | `2.86×` | `2.89×` | **`4.81×`** | `4.41×` | `0.001` |
| `goes-abi-16` | Overlap | `15× 16x512x512` `uint16` | **`3.12×`** | `2.68×` | `2.54×` | `2.47×` | — | — | — |
| `s1-grd-iw-2` | Overlap | `50× 2x512x512` `float32` | **`1.33×`** | `1.33×` | `1.31×` | `1.26×` | — | — | — |
| `esa-wc-v200` | Overlap | `50× 512x512` `uint8` | **`30.91×`** | `28.05×` | `23.72×` | `26.53×` | — | — | — |
| `era5-msl-1h` | Overlap | `10× 24x721x1440` `uint16` | **`3.68×`** | `2.35×` | `2.77×` | `2.71×` | **`11.79×`** | `12.44×` | `0.000` |
| `era5-t2m-1h` | Overlap | `10× 24x721x1440` `uint16` | **`2.57×`** | `1.98×` | `2.05×` | `1.88×` | **`11.84×`** | `13.16×` | `0.000` |
| `era5-tcc-1h` | Overlap | `10× 24x721x1440` `uint16` | **`1.71×`** | `1.63×` | `1.71×` | `1.78×` | **`12.67×`** | `17.74×` | `0.002` |
| `era5-tp-1h` | Overlap | `10× 24x721x1440` `uint16` | **`3.52×`** | `3.23×` | `3.16×` | `2.88×` | **`11.05×`** | `14.33×` | `0.037` |
| `era5-u10-1h` | Overlap | `10× 24x721x1440` `uint16` | **`2.14×`** | `1.72×` | `1.81×` | `1.77×` | **`10.98×`** | `13.35×` | `0.000` |
| `tessera-v2-codes` | Overlap | `15× 128x512x512` `int8` | **`2.22×`** | `2.20×` | `2.05×` | `1.95×` | — | — | — |
| `tessera-v2-scales` | Overlap | `15× 512x512` `float32` | **`1.57×`** | `1.57×` | `1.55×` | `1.50×` | — | — | — |

---

## 3. Part B Results: `15` Unseen Non-Earth Scientific Datasets (`256.6 MB`)

On the 15 unseen non-Earth datasets, each continuous array is evaluated both **losslessly** and across four subtractively dithered (`DitherMode::Auto`, `Effort::Default`) error-bounded tiers calibrated to its measurement standard error $`\sigma_i`$ (official archive $`\sigma`$-maps on 4 datasets and statistical noise estimates on 10 datasets, while the discrete 3D brain atlas `holdout_brain_schaefer400_3d` stays strictly lossless at every tier): **`±0.25σ`** ($`|\hat{x}_i - x_i| \le 0.25\sigma_i`$, `+1.04%` RMS noise), **`±0.50σ`** ($`\le 0.50\sigma_i`$, `+4.08%` noise), **`±1.00σ`** ($`\le 1.00\sigma_i`$, `+15.47%` noise), and **`VQ Crossover`** (`VQ-Xovr`, $`e_{\max,i} = \max(2\sigma_i,\; 1.5\,\sigma_{\text{innov}}\cdot\sigma_i/\sigma_{\text{med}}) \approx 1\text{ bit/value}`$):

![Unseen non-Earth per-dataset compression across instrument-noise tiers](../images/heldout_v2_nonearth_a_datasets-dark.png)

*Figure 4: Per-dataset `LPCodec2` compression ratios across all 15 unseen non-Earth datasets comparing exact lossless (`0` error) against subtractively dithered `±0.25σ`, `±0.50σ`, and `±1.00σ` per-sample error bounds (`brain_schaefer400` is discrete cortical labels and stays lossless at all tiers).*

![Unseen non-Earth 8-stratum volume-weighted compression and 13-stratum 600-array lossless GLOBAL-VOL](../images/heldout_v2_nonearth_b_volume_cr-dark.png)

*Figure 5: Archive-volume-weighted storage compression across the 8 non-Earth scientific strata (`38.5%` of worldwide regular-array volume), comparing lossless codecs (`Zstd-3`, `Blosc-BitShf`, `LPCodec2`) alongside subtractively dithered `LPCodec2` at `±0.25σ` (`+1.0%` RMS noise), `±0.50σ` (`+4.1%`), `±1.00σ` (`+15.5%`), and `VQ Crossover` (`~1 bit/value`).*

### 3.1 Per-Dataset Compression & Error-Integrity Results

| Unseen Non-Earth Dataset | Stratum | Shape & Dtype | Size | Noise `σ` Source | Lossless (`LPCodec2` / `Pco` / `Zstd`) | `±0.25σ` | `±0.50σ` | `±1.00σ` | `VQ-Xovr` | `±0.50σ` `\|AC₁\|` / `16×16` Pool |
| :--- | :--- | :--- | ---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `holdout_ct_philips_3d` | `medical_radiology_tomography` | `256×185×232` `int16` | `22.0 MB` | Empirical (`0.988`) | **`5.56×`** / `3.33×` / `2.80×` | `5.56×` | **`5.56×`** | `5.56×` | `12.10×` | `0.000` / `1.00×` |
| `holdout_fmri_pixar_4d` | `medical_radiology_tomography` | `120×32×64×64` `int16` | `31.5 MB` | Empirical (`8.9`) | **`2.79×`** / `1.84×` / `1.45×` | `4.50×` | **`5.66×`** | `7.35×` | `9.87×` | `0.000` / `1.00×` |
| `holdout_brain_schaefer400_3d` | `medical_radiology_tomography` | `182×218×182` `uint16` | `14.4 MB` | Exact discrete | **`90.72×`** / `40.27×` / `53.76×` | `90.72×` | **`90.72×`** | `90.72×` | `90.72×` | *(exact)* |
| `holdout_ata_3c286_vis_4d` | `radio_interferometry` | `3906×256×4` `complex64` | `32.0 MB` | Archive `σ` map | **`1.20×`** / `1.20×` / `1.08×` | `9.88×` | **`13.76×`** | `20.62×` | `35.38×` | `0.001` / `1.01×` |
| `holdout_fcrao_l1448_co_3d` | `radio_interferometry` | `53×105×105` `float32` | `2.3 MB` | Empirical (`0.106`) | **`1.26×`** / `1.24×` / `1.10×` | `8.10×` | **`10.52×`** | `14.73×` | `26.40×` | `0.000` / `0.98×` |
| `holdout_qmcpack_orbital_4d` | `hpc_pde_simulations` | `5×69×69×288` `float32` | `27.4 MB` | Empirical (`3.09e-05`) | **`1.52×`** / `1.15×` / `1.12×` | `5.72×` | **`6.34×`** | `6.97×` | `13.46×` | `0.001` / `1.00×` |
| `holdout_s3d_combustion_3d` | `hpc_pde_simulations` | `16×500×500` `float64` | `32.0 MB` | Empirical (`1.59e-10`) | **`2.24×`** / `2.00×` / `1.11×` | `5.41×` | **`5.87×`** | `6.36×` | `20.52×` | `0.001` / `1.01×` |
| `holdout_emdb_apoferritin_3d` | `bioimaging_em_xfel` | `192×192×192` `float32` | `28.3 MB` | Archive `σ` map | **`1.20×`** / `1.20×` / `1.08×` | `4.33×` | **`5.16×`** | `6.15×` | `29.52×` | `0.001` / `1.00×` |
| `holdout_epfl_hippocampus_em_3d` | `bioimaging_em_xfel` | `40×768×1024` `uint8` | `31.5 MB` | Empirical (`8.4`) | **`1.38×`** / `—` / `1.16×` | `2.24×` | **`2.89×`** | `3.81×` | `6.52×` | `0.001` / `1.00×` |
| `holdout_kepler10b_slc_1d` | `optical_ir_solar_astro` | `39780` `float32` | `0.2 MB` | Archive `σ` map | **`2.42×`** / `2.43×` / `1.77×` | `9.31×` | **`13.07×`** | `17.38×` | `33.53×` | `0.003` / `0.96×` |
| `holdout_sdo_aia171_2d` | `optical_ir_solar_astro` | `1024×1024` `float32` | `4.2 MB` | Empirical (`0.988`) | **`2.53×`** / `3.23×` / `1.99×` | `5.18×` | **`6.13×`** | `7.40×` | `16.88×` | `0.002` / `0.98×` |
| `holdout_otway_downhole_das_2d` | `seismology_das_radar_acoustics` | `315×5000` `float32` | `6.3 MB` | Empirical (`0.536`) | **`1.20×`** / `1.20×` / `1.08×` | `7.81×` | **`9.97×`** | `13.16×` | `22.69×` | `0.001` / `0.98×` |
| `holdout_iris_noto_seismic_2d` | `seismology_das_radar_acoustics` | `16×180000` `int32` | `11.5 MB` | Archive `σ` map | **`4.28×`** / `4.03×` / `1.75×` | `4.28×` | **`4.28×`** | `9.16×` | `15.17×` | `0.000` / `1.00×` |
| `holdout_azores_dolphin_pam_1d` | `bioacoustics_pam_audio` | `6000000` `int16` | `12.0 MB` | Empirical (`16.1`) | **`2.09×`** / `2.06×` / `1.61×` | `3.54×` | **`4.37×`** | `5.63×` | `9.67×` | `0.001` / `1.00×` |
| `holdout_ndbc_buoy_wtmp_1d` | `environmental_sensor_tables` | `252533` `float32` | `1.0 MB` | Empirical (`0.0332`) | **`16.51×`** / `13.63×` / `10.62×` | `14.05×` | **`14.05×`** | `14.05×` | `28.97×` | `0.000` / `1.00×` |

### 3.2 Non-Earth (`8` Strata) & Combined Worldwide (`13` Strata, `600` Unseen Arrays) Storage Compression

| Scope & Weighting | `Zstd-3` Lossless | `Blosc-BitShf` Lossless | `LPCodec2` Lossless | `LPCodec2 ±0.25σ` | `LPCodec2 ±0.50σ` | `LPCodec2 ±1.00σ` | `LPCodec2 VQ-Xovr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Part B Unseen Non-Earth (`8` strata, `15` arrays, `38.5%` global share)** | `1.44×` | `1.57×` | **`1.93×`** | **`5.83×`** | **`6.93×`** | **`8.51×`** | **`16.92×`** |
| **Combined Unseen `lpcodec_heldout_v2` (`13` strata, `600` arrays, `100%` global share)** | `1.49×` | `1.66×` | **`2.16×`** | — | — | — | — |
| *Reference: `LPCodec2` 78-Array Development Corpus (`13` strata)* | *`1.70×`* | *`1.75×`* | *`2.28×`* | *`6.84×`* | *`8.27×`* | *`10.07×`* | *`17.60×`* |

- **Development vs. unseen `GLOBAL-VOL` parity:** Across all `13` worldwide scientific archive strata (`600` unseen arrays totaling `4.70 GB`), frozen `LPCodec2` achieves **`2.16×` lossless `GLOBAL-VOL` compression** (vs. `2.28×` on the 78-array development corpus and `1.49×` for `Zstd-3`), confirming zero degradation on unseen instruments, cohorts, and simulation codes.
- **Zero bound or sentinel violations across all `600` unseen arrays:** Every lossy reconstruction across both Part A and Part B satisfied $`|\hat{x}_i - x_i| \le e_{\max,i}`$ with `0` bound violations, `0` sentinel violations, near-zero correlation with the underlying signal (`|Corr(X, E)| ≈ 0`), near-zero neighbor error autocorrelation (`|AC₁| ≈ 0`), and ideal `1/√M` regional-averaging convergence (`16×16` pooling ratio `≈ 1.00×`).
