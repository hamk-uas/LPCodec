# Comparing `LPCodec1` (`v0.5.0`) and `LPCodec2` (`v2.0.3`) & Migration Guide

This document compares the retired first-generation evaluation format **`LPCodec1`** (`b"LPCodec1"`, final release [`v0.5.0`](https://github.com/OlliNiemitalo/LPCodec/releases/tag/v0.5.0), commit [`7d9fe95fb8fd2be2cdaf255e55f33503fce1348f`](https://github.com/OlliNiemitalo/LPCodec/commit/7d9fe95fb8fd2be2cdaf255e55f33503fce1348f) in Olli Niemitalo's original repository) against the frozen, deductively verified second-generation format **`LPCodec2`** (`b"LPCodec2"`, `v2.0.3` on `main`), and provides cross-generation migration instructions.

---

## 1. Architecture & Feature Comparison

| Dimension | `LPCodec1` (`v0.5.0`, retired) | `LPCodec2` (`v2.0.3`, frozen Revision-0) |
| :--- | :--- | :--- |
| **Wire format & compatibility** | `b"LPCodec1"` (evaluation-only, retired on `main`) | `b"LPCodec2"`, permanent Revision-0 reader backward compatibility + 1-bit `has_ext` forward-extendability gate |
| **Supported integer bit depths** | Standard `8`–`64`-bit (`i8`–`u64`) | Standard `i8`–`u64` **plus** arbitrary `1`–`63`-bit LSB-packed integers (`IntBits(W)` / `UintBits(W)`, e.g. `int4`, `uint12`, `int24`) |
| **Worst-case `1 MiB` CSPRNG expansion** | `+43`–`+238 B` across 1D–4D | **`+14`–`+26 B`** (`<= 10 + 4d` B on standard chunk sizes, `<= 11 + 7d` B for all valid dimensions up to `2^32 - 1`) via 1-bit `CHUNK_MODE_RAW` bypass |
| **Sub-chunk directory & tile headers** | Fixed-width entries, per-tile step & RNG metadata | Adaptive `u8`/`u16`/`u32` directory entries, conditional mode flags, `c2`-first Schur–Cohn `(c1, c2)` coding, zero per-tile RNG offset bits (`0.03%–0.12%` framing on 16K audio) |
| **Heteroscedastic error maps** | Per-subchunk step headers (`6`–`592 B/tile`), sharp tile-border step jumps | Unified chunk-header **`ChunkLossySpec`** (`ExactSlices` + $C^0$ **`SmoothKnot`** with `Broadcast`/`ExactSlice`/`SmoothM8`/`SmoothM16`), `4` framing bits/tile, seamless borders, `0.000000`-drift decode-blind re-tiling |
| **Read + shot noise companding** | Raw 32-bit `shot_words` fallback | FPU-free single-ULP $C^0$ piecewise-dyadic **`Tolerance::AbsAndRel`** (`FloatShotCompand`), cutting bytes `-22%` to `-76%` |
| **Closed-loop lossy prediction & coding** | 1D/unconditioned integer cascades | Single-rounding `Q8` N-D product prediction, direct noisy-`y_tilde` OLS, shift-add **`EMA(1..3)`**, zero-table 3-band **`PIPE`** dither-distance conditional coding (`0.011–0.076` b/val from conditional Shannon entropy) |
| **Multi-band & spectral prediction** | Axis-order prediction only | Lossless **`ChannelRef`** (`0 <= ref_c < c`) + per-slice entropy parameters (`PerSliceK`) + per-slice DC centering |
| **Categorical & segmentation arrays** | Numeric prediction (poor on unordered class IDs) | Unified **`ChunkCategoricalDict`** (`1..=4,096` chunk symbols, `<= 256`/tile via sorted gap deltas + Lehmer permutation, 3D causal neighbor-match + carry-forward run masks) for both pure segmentation volumes and mixed `categorical_values` |
| **Physical domain bounds** | None (unclamped lossy outputs) | Single-pass FPU-free **`ValidRange`** (`NonNegative`, `StrictlyPositive`, `Bounds(min, max)`) with zero-drift re-tiling |
| **Sub-grid lossy protection** | Could exceed lossless size on pre-quantized archives | 1-bit **`lossy_is_exact`** chunk flag promotes to exact lossless whenever smaller while preserving `dither_chunk_key` and `ValidRange` |
| **Undithered `nodata` / category collisions** | Step-shrinking heuristics / dead-zone passthrough | Unified verified **1-unit foreground nudge** (`finalize_lossy_fg_elem_rev0`) preserving full step size and strict error bounds |
| **Reader-side `out_dtype` conversion** | Basic narrowing | Unclipped `i128` integer-dither widening + bidirectional `nodata` non-collision + deterministic per-tile `RoundingMode::Stochastic` |
| **Embedded microcontroller encoder** | Workstation/server only | Standalone `#![no_std]` Rust + single-header C99 **`LPCodec-Micro`** (`1..=32`-bit sensors, `12,685 B` full / `4,946 B` minimal `RV32IMAC` `.text`, zero heap / zero FPU) + zero-transcode gateway `mux_subchunk_frames` |
| **Formal verification (`Verus`)** | Earlier decoder/encoder subset | **Full-crate deductive verification (`4,505 verified, 0 errors`)**: constructive single-pass lossless encoder (`rev0_lossless_enc.rs`), parallel 16K-block lossy witness checkers, `143` zero-precondition public entry points, `19` independent `theorem_audit` sentinels, `0` `unsafe`/`assume`/`admit`, `0` decoder `external_body` |

---

## 2. Empirical Results on the 77-Array Development Corpus (`636.6 MB`)

### 2.1 Thirteen-Stratum Archive-Volume-Weighted Storage Compression (`GLOBAL-VOL`)

All ratios are size-normalized worldwide scientific archive storage compression $(\sum_i w_i c_i)^{-1}$ ($c_i = \text{comp}_i / \text{raw}_i$, `Effort::Default`, across all `77` arrays and `13` global storage strata in [`scripts/volume_weights.py`](../scripts/volume_weights.py)):

| Worldwide Scientific Archive Stratum | Share | Arrays | Lossless (`LPCodec2`) | Lossless (`LPCodec1`) | `±0.25σ` Dithered (`LPCodec2`) | `±0.25σ` Undith (`LPCodec2`) | `±0.25σ` (`LPCodec1`) | `±1.00σ` Dithered (`LPCodec2`) | `±1.00σ` Undith (`LPCodec2`) | `VQ-Xovr` Dithered (`LPCodec2`) | `VQ-Xovr` Undith (`LPCodec2`) | `VQ-Xovr` (`LPCodec1`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weather Forecasting, Climate Reanalysis & Ocean Grids | 27.5% | 11 | **2.97×** | 2.56× | **7.99×** | 8.31× | 7.69× | 10.90× | 11.63× | **20.43×** | 24.34× | 16.69× |
| Spaceborne & Airborne Radar (SAR, Ice Velocity) | 15.5% | 3 | 1.48× | 1.48× | **5.71×** | 5.77× | 4.24× | 9.06× | 9.29× | **15.55×** | 18.09× | 8.77× |
| Optical & Geostationary Earth Imagers | 15.0% | 10 | **3.41×** | 3.09× | **5.94×** | 6.05× | 4.31× | 8.44× | 8.81× | **12.57×** | 13.92× | 4.91× |
| Medical Volumetric Radiology (CT, MRI, X-ray) | 11.0% | 8 | **2.54×** | 2.51× | **6.34×** | 6.41× | 5.25× | 9.72× | 10.06× | **14.53×** | 16.80× | 7.14× |
| Radio Interferometry & Dynamic Spectra | 9.0% | 2 | **2.16×** | 2.15× | **19.14×** | 19.19× | 5.67× | 34.99× | 36.47× | **63.01×** | 91.49× | 6.98× |
| Direct Numerical Simulations (Hydro & Cosmo) | 7.0% | 2 | 1.52× | 1.52× | **6.39×** | 6.46× | 6.35× | 8.36× | 8.39× | 23.17× | 24.85× | **23.42×** |
| Bioimaging, Volume EM, Cryo-EM & XFEL | 5.0% | 6 | **2.30×** | 2.24× | **4.19×** | 4.19× | 3.93× | 6.64× | 6.66× | **12.04×** | 12.54× | 8.97× |
| Hyperspectral Imaging & Atmospheric Sounders | 3.0% | 9 | **2.22×** | 2.21× | **5.14×** | 5.15× | 4.76× | 8.27× | 8.38× | **14.30×** | 15.18× | 11.18× |
| Optical/IR/Solar Space Surveys & Sky Maps | 3.0% | 6 | 1.60× | 1.60× | **9.87×** | 9.90× | 8.68× | 17.65× | 18.41× | **25.81×** | 29.19× | 18.40× |
| Geophysics: Seismology, Fiber DAS & Altimetry | 2.0% | 7 | **2.46×** | 2.44× | 7.66× | 7.71× | **7.76×** | 10.10× | 10.17× | **20.22×** | 22.02× | 18.97× |
| Biodiversity Passive Acoustics & Studio Audio | 1.0% | 5 | 1.95× | 1.95× | **3.45×** | 3.46× | 3.41× | 5.33× | 5.40× | **12.03×** | 14.56× | 10.00× |
| Environmental Station & Telemetry Columns | 0.5% | 4 | **4.70×** | 2.83× | **4.99×** | 5.00× | 3.15× | 5.93× | 5.97× | **7.07×** | 7.27× | 3.68× |
| Geospatial Foundation-Model Embeddings | 0.5% | 4 | 1.54× | 1.54× | **2.81×** | 2.81× | 2.80× | 3.62× | 3.68× | **9.23×** | 10.22× | 7.05× |
| **Total `GLOBAL-VOL` Expected Archive Storage** | **100%** | **77** | **2.25×** | 2.15× | **6.72×** | 6.83× | 5.37× | 9.87× | 10.22× | **17.28×** | 19.70× | 9.09× |

- **Overall `±0.50σ` `GLOBAL-VOL`:** `LPCodec1` `6.14×` → `LPCodec2` **`8.12×`** dithered (`8.31×` undithered).
- **Overall `±0.25σ` storage reduction:** `LPCodec2` cuts expected worldwide storage bytes by **`-20.11%`** relative to `LPCodec1` (`68W / 9L`).
- **Overall `VQ-Xovr` storage reduction:** `LPCodec2` leads in `12/13` strata (`71W / 6L`, `17.28×` vs. `9.09×`).
- **Fine `512`-element partial-read tiles (`30` companion-`σ` datasets):** `ChunkLossySpec` wins **`30/30`** datasets at every tier (`5.21×` vs. `3.80×` at `±0.25σ`; `11.28×` vs. `6.31×` at `VQ-Xovr`).

### 2.2 Lossless Throughput Comparison (`73` Scalar Arrays, `598.0 MB`, Intel Core Ultra 5 125H)

| Configuration | Scalar `GLOBAL-VOL` | 1-Thread Enc / Dec | 18-Thread Enc / Dec | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `LPCodec1 v0.5.0` (retired, native Rust) | `2.33×` | `42.2 / 181.7 MB/s` | `271.1 / 1050.7 MB/s` | Narrower search (no `ChannelRef`, `Rice+Esc16`, `ChunkCategoricalDict`, `IntMult`, or `SmoothKnot`) |
| `LPCodec2 v2.0.3` (`Effort::Fast`, Python) | `2.44×` | `32.2 / 162.7 MB/s` | `214.3 / 833.6 MB/s` | Constructively verified lossless encoder (`4,505` Verus items) |
| `LPCodec2 v2.0.3` (`Effort::Default`, Python) | **`2.45×`** | `24.3 / 159.1 MB/s` | `164.6 / 850.5 MB/s` | Full multi-mode lossless search + constructive Verus proofs |
| `LPCodec2 v2.0.3` (`Effort::Default`, native Rust) | **`2.45×`** | — | `168.2 / 889.9 MB/s` | Native Rust without NumPy array allocation |

---

## 3. Cross-Generation Migration Instructions (`LPCodec1` → `LPCodec2` & Future Generations)

Package names on PyPI (`lpcodec`), crates.io (`lpcodec`), and npm (`lpcodec-wasm`) stay constant across format generations. Zarr/`numcodecs` metadata records `"format"` alongside the 8-byte chunk header magic (`b"LPCodec2"`), and `LPCodec2` decoders emit an explicit migration message pointing to [`scripts/transcode_archive.py`](../scripts/transcode_archive.py) if handed a retired `b"LPCodec1"` or pre-freeze `b"LPCodecD"` bitstream.

### 3.1 Python: `.lpc` Files & Zarr v2/v3 Stores (`scripts/transcode_archive.py`)

To inspect or transcode `.lpc` files and Zarr v2/v3 stores (unsharded or `sharding_indexed`) without installing two `lpcodec` versions in the same Python environment:

```sh
# Inspect existing format magic / Zarr codec metadata
python3 scripts/transcode_archive.py --inspect store.zarr

# Transcode an LPCodec1 (v0.5.0) Zarr store to frozen LPCodec2 (v2.0.3)
python3 scripts/transcode_archive.py old.zarr -o new.zarr --old-version 0.5.0
```

`scripts/transcode_archive.py` streams chunks through an isolated `uv` / virtualenv worker running `lpcodec==0.5.0` and automatically replays chunk-global `dither_chunk_key` seeds on lossy chunks so quantization error is never doubled.

### 3.2 Rust: Single-Binary Transcoding via Cargo Package Aliasing

For single-binary Rust pipelines that link both `lpcodec 0.5.0` and `lpcodec 2.0.x` simultaneously using Cargo's `package = "lpcodec"` aliasing, see [`crates/lpcodec-bench/examples/transcode_v1_to_dev.rs`](../crates/lpcodec-bench/examples/transcode_v1_to_dev.rs).

### 3.3 CLI Pipe (Standalone Binaries)

With separate `lpcodec-old` (`v0.5.0`) and `lpcodec` (`v2.0.3`) binaries:

```sh
lpcodec-old decode in.lpc -o - --format npy | lpcodec encode - -o out.lpc
```
