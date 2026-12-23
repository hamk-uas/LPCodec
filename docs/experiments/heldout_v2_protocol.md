# Pre-Registered Post-Freeze Evaluation Protocol (`lpcodec_heldout_v2`)

> **Quarantine Notice (`main` branch):** During active `LPCodecD` development prior to format freeze, **zero samples from `earth-compress/benchmark` or any candidate non-Earth holdout source may be downloaded, inspected, or profiled**. This document pre-registers the exact datasets, mission-disjoint split, cropping rules, noise-calibration rules, and metrics to be executed **once, without code or parameter changes**, immediately after the Revision-0 bitstream freezes as `"LPCodec2"`.

---

## 1. Purpose & Anti-Overfitting Rule

All 77 arrays (`636.6 MB`, 10 domains) in the LPCodec development corpus ([sample_datasets.md](../sample_datasets.md)) are open for algorithm design, heuristic tuning, and Callgrind optimization during `LPCodecD` development. To verify that the frozen Revision-0 codec generalizes cleanly without corpus-specific overfitting, post-freeze validation is strictly **single-pass and read-only on encoder logic**:

1. **Freeze prerequisite:** The 8-byte chunk header is switched to frozen `b"LPCodec2"`, `cargo verus verify` passes with `0` errors (`verify_verus_report.py`), and the freeze commit SHA is recorded before any holdout file is fetched.
2. **Zero post-fetch tuning:** No heuristic thresholds, predictor weights, tile-shaping constants, `Effort` presets, or noise-estimation formulas in `crates/lpcodec` or `scripts/noise_estimation.py` may be modified in response to holdout results. If any defect is discovered, it must be reported transparently alongside the unmodified freeze-commit numbers.

---

## 2. Part A — External Earth-Observation Benchmark (`earth-compress/benchmark`)

For gridded Earth observation, weather, and climate arrays, we evaluate against the independent third-party [`earth-compress/benchmark`](https://github.com/earth-compress/benchmark) suite (`585` samples across `27` public corpora) using default `Effort::Default` (`16,384`-element automatic sub-chunk target, zero per-corpus tuning):

1. **Full 27-corpus suite (`585` samples):** Reported across all 27 corpora without exclusions for direct 1-to-1 comparability against published `earth-compress` leaderboards (`Zstd`, `Blosc2`, `Pcodec`, `OpenZL`, `GeoZL`, `LERC`, `JPEG-LS`, `JPEG 2000`, `SZ3`, `ZFP`, `SPERR`).
2. **Mission-disjoint subset:** Because several major public Earth-observation missions appear in virtually every open benchmark—specifically **ERA5**, **CMIP6**, **Sentinel-1**, **Sentinel-2**, **GOES-16/18 ABI**, and **Sentinel-5P TROPOMI** in LPCodec's 77-array development corpus—we report a second aggregate strictly restricted to the `earth-compress/benchmark` corpora whose sensor/model family is **disjoint** from all 50 dataset groups in `scripts/download_samples.py`. Classification of each `earth-compress` corpus as *mission-overlapping* vs. *mission-disjoint* is determined purely from mission/instrument metadata prior to inspecting compression ratios.

---

## 3. Part B — Unseen Non-Earth Scientific Holdout Supplement

Because `earth-compress/benchmark` covers Earth observation and climate exclusively, we pair it with a compact, domain-balanced **non-Earth scientific holdout slice** (`12`–`16` unseen arrays across the non-Earth strata of [scripts/volume_weights.py](../../scripts/volume_weights.py)), selected under fixed objective rules:

### 3.1 Target Modalities & Open-Archive Sources (1–3 Unseen Arrays per Stratum)
Each array must come from an instrument, simulation code, or clinical/biological cohort **absent** from `scripts/download_samples.py`:

| Global Volume Stratum (`volume_weights.py`) | Holdout Modality Target (Strictly Disjoint Instrument / Cohort / Code) | Candidate Public Archive |
| :--- | :--- | :--- |
| `medical_radiology_tomography` (`11.0%`) | (a) Thoracic or cranial 3D clinical CT (`int16` Hounsfield units) from a non-TotalSegmentator cohort; (b) multi-coil knee or cardiac MRI (`float32` / `complex64`); (c) independent 3D anatomical label mask | NIH Imaging Data Commons (`IDC`) / fastMRI / OpenNeuro |
| `radio_interferometry` (`9.0%`) | Radio-interferometer visibilities (`complex64`) or pulsar/fast-transient dynamic spectrum from an observatory other than ALMA Cycle-0 & CHIME | LOFAR LTA / MWA / VLA / Zenodo open visibility releases |
| `hpc_pde_simulations` (`7.0%`) | 3D/4D Eulerian turbulence, magnetohydrodynamics, or combustion snapshot (`float32` or `float64`) from a code other than `NYX` and `Miranda` | Johns Hopkins Turbulence Database (`JHTDB`) / DOE `SDRBench` (`S3D`, `Hurricane ISABEL`, `CESM-ATM` excluded as climate) |
| `bioimaging_em_xfel` (`5.0%`) | (a) 3D volume electron microscopy (`uint8`) or cryo-ET tomogram (`float32`) from a non-Janelia-Hemibrain / non-EMD-2660 specimen; (b) synchrotron micro-CT or pixel-array X-ray detector stack (`uint16`) | EMBL-EBI `EMPIAR` / BioImage Archive (`BIA`) / TomoBank |
| `optical_ir_solar_astro` (`3.0%`) | Optical/IR integral-field spectrograph cube, astrometric/photometric time series, or solar EUV imager stack from a mission other than JWST NIRCam/MIRI, TESS, DESI, WMAP, and SDO/HMI | ESO MUSE / Kepler-K2 / SDO-AIA / STScI MAST |
| `seismology_das_radar_acoustics` (`2.0%`) | Broadband 3-component seismic array waveform or non-PoroTomo submarine/glacier fiber-optic DAS strain-rate gather | EarthScope (`IRIS`) / `PubDAS` |
| `bioacoustics_pam_audio` (`1.0%`) | Unseen terrestrial tropical/temperate passive acoustic soundscape (`int16`) and/or marine cetacean hydrophone recording (`int16`/`int24`) from sites absent from dev | Zenodo open ecoacoustics / NOAA NCEI passive acoustics |
| `geospatial_embeddings` & `environmental_sensor_tables` (`1.0%`) | (a) Non-TESSERA foundation-model geospatial feature tile (`float32` / `int8`, e.g. AlphaEarth or Clay open sample); (b) single-station eddy-covariance / meteorology sensor table (`AmeriFlux` / `ICOS` / `NEON`) | Source Cooperative / AmeriFlux / NEON |

### 3.2 Deterministic Cropping & Missing-Data Rules
To prevent cherry-picking spatial windows or time intervals:
1. **First-valid central window:** Take the **central** contiguous spatial/temporal window of the first qualifying public file in natural archive order, capped at **`8–32 MB`** uncompressed per array while preserving full spectral/channel/component axes.
2. **Native data types & sentinels:** Keep the archive's native stored `dtype` (`int8..uint64`, `float16..float64`, `complex64/128`) and official `fill_value` / `_FillValue` / `NaN` sentinel without manual rescaling or bit-stripping.
3. **Standard-error ($\sigma$) calibration:**
   - Use the archive's official per-sample or per-channel uncertainty variable whenever published alongside the array.
   - Otherwise, run the **unmodified** [scripts/noise_estimation.py](../../scripts/noise_estimation.py) estimator (preserving discrete/categorical/segmentation/clock arrays as strictly lossless at sensor-noise tiers).

---

## 4. Pre-Registered Evaluation Metrics

Every holdout array is evaluated with `Effort::Default` (`1T` and `MT`) alongside external lossless and error-bounded baselines (`Zstd-3`, `Blosc-Zstd3-Bitshuffle`, `Pcodec-8`, `OpenZL-Generic`, `GeoZL`, `LERC 4.0`, `JPEG-LS`, `FLAC-8`, `SZ3`, `ZFP`, `SPERR`) across five fixed operating points:

1. **Exact Lossless:** Compression ratio (`raw_bytes / compressed_bytes`) and bits per element, aggregated both equally across corpora $(\frac{1}{N}\sum_{c=1}^N r_c^{-1})^{-1}$ and by `GLOBAL-VOL` stratum weights $(\sum_i w_i c_i)^{-1}$. *(Diagnostic encode/decode timings are retained in `heldout_v2_results.json`, while user-facing throughput benchmarks are measured on the faster 77-array development corpus so future encoder/decoder speed optimizations do not require re-timing multi-gigabyte external holdout suites.)*
2. **Sensor-Noise Bounded-Error Tiers (`±0.25σ`, `±0.50σ`, `±1.00σ`) & `VQ-Xovr` (`~1 bit/value`):**
   - **Deterministic bound audit:** Verify `0` bound violations (`max_i |x̂_i - x_i| / τ_i <= 1.000000`) and bit-exact preservation of all `NaN`, `±Inf`, `nodata`, and declared `categorical_values` positions across `100%` of holdout elements.
   - **Statistical error integrity (`DitherMode::Auto` / `AutoWithRelative`):** Report normalized average error (`RMSE / σ`), normalized worst-case error (`max |E| / σ`), sample bias (`|mean(E)| / σ`), source-error correlation (`Corr(X, E)`), lag-1 spatial/temporal error autocorrelation (`AC₁`), `16×16` (or `256`-sample 1D) regional-averaging ratio vs. independent white noise ($\mathrm{RMSE}_{\text{block}} / (\mathrm{RMSE}/\sqrt{M}) \approx 1.00\times$), and sub-chunk boundary gradient excess ratio (`BGER ≈ 1.00`).
