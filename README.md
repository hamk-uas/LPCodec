# LPCodec (`v2.1.0` — `LPCodec2`)

**Paper:** *LPCodec: Multi-Dimensional Array Compression with Unbiased White Lossy Error and Machine-Checked Correctness* — [**aiXiv (`aixiv.261209.000004`)**](https://aixiv.science/abs/aixiv.261209.000004) · [**Paper PDF (aiXiv)**](https://aixiv.science/pdf/aixiv.261209.000004.pdf) · [**Latest Repo PDF (`paper/main.pdf`)**](paper/main.pdf)

**LPCodec** (*Linear Prediction Codec*) is a compressor and decompressor (codec) for multi-dimensional numerical arrays — from 1D sensor time series and 2D images up to 3D, 4D, 5D, and beyond — stored in chunked formats such as [Zarr v3](https://zarr.dev/) or NumPy. It is designed for multidisciplinary scientific and engineering data across Earth observation, weather and climate modeling, oceanography, astronomy, medical and biological imaging, audio/telemetry streams, and machine-learning representations.

LPCodec supports both **exact lossless compression** (recovering every bit of the original `1`–`64`-bit integers—including sub-byte machine-learning formats such as `int4`/`uint4`/`int2` and `10`–`24`-bit sensor integers—or `16`/`32`/`64`-bit IEEE 754 floating-point numbers) and **error-bounded lossy compression**, where every reconstructed value is guaranteed to stay within a user-specified accuracy tolerance (and optional physical `[min, max]`, non-negative `≥ 0`, or strictly positive `> 0` bounds) while the compression error behaves like clean, independent measurement noise rather than artificial smoothing or blocky artifacts.

> [!NOTE]
> **Format Status (`"LPCodec2"` Frozen Wire Specification):**
> - [HAMK's LPCodec repository](https://github.com/hamk-uas/LPCodec) implements the frozen, deductively verified **`"LPCodec2"`** bitstream format (`b"LPCodec2"`, Zarr v3 / Python / `numcodecs` codec name `"lpcodec"`, URI `"https://github.com/hamk-uas/LPCodec#lpcodec-v2"`) with permanent reader backward compatibility.
> - `main` no longer supports the earlier **`LPCodec1` (`b"LPCodec1"`)** format. See [docs/lpcodec1_vs_lpcodec2.md](docs/lpcodec1_vs_lpcodec2.md) comparing the format versions and on migration instructions.

---

## Core Design Principles

![LPCodec 1D lossless linear prediction and exact mirror reconstruction signal flow](docs/images/lpcodec_signal_flow_lossless_vertical-dark.png)

*Figure 1(a) — 1D lossless signal flow: the encoder stores the initial anchor $`a = x[0]`$, takes one $`W`$-bit wrapping difference $`d[t] = x[t] \ominus_W x[t-1]`$, subtracts a fixed-point integer linear prediction $`\hat{d}[t]`$ (weights $`c_1, c_2`$ in sixteenths), and packs the remaining residuals $`r[t]`$ with a table-free prefix entropy coder of scale $`k`$. The decoder evaluates the exact mirror integer loop to recover $`x[t]`$ bit-for-bit.*

![LPCodec closed-loop subtractively dithered lossy signal flow](docs/images/lpcodec_signal_flow_lossy_vertical-dark.png)

*Figure 1(b) — Closed-loop subtractively dithered lossy signal flow (step size $`\Delta = 2 e_{\max}`$): both encoder and decoder generate the same pseudorandom dither $`u[i] \in [-\Delta/2, +\Delta/2)`$ from `chunk_key` and global element index $`i`$. Adding $`+u[i]`$ before uniform scalar quantization $`q[i] = \mathrm{round}((x[i] + u[i])/\Delta)`$ and subtracting $`-u[i]`$ on decode ($`\hat{x}[i] = q[i]\Delta - u[i]`$) keeps $`|\hat{x}[i] - x[i]| \le e_{\max}`$ strictly while eliminating bias and spatial error correlation; conditioning the linear predictor and entropy coder on $`u[i]`$ avoids spending bits on dither noise.*

1. **Multi-dimensional linear prediction and prefix entropy coding with fast partial reads (`0D`–`15D`):**
   Cloud storage chunks are often megabytes in size, which is convenient for object storage but too coarse when a user only needs a small geographic region, time window, or subset of wavelengths. LPCodec divides each chunk into small, independently addressable multi-dimensional tiles (*sub-chunks*, typically a few kilobytes each) listed in a compact byte-length directory. Within each tile, values are compressed using **linear prediction**—estimating each sample as a weighted sum of nearby already-seen neighbors along space, time, and spectral bands, while taking differences at most once along each path so random measurement noise is not amplified—and subtracting that estimate to leave small **prediction residuals** (the remaining prediction errors). Those residuals are then packed using table-free **entropy coding**, assigning shorter bit sequences to common small residuals and longer ones to rare spikes via instantaneous **prefix codes** (specifically Howard–Vitter subexponential and Golomb–Rice codes, where no codeword is the start of another so bits decode in a single pass without lookup tables). Missing values (`NaN` or fill values) and constant backgrounds are stored with run-length-compressed bitmasks, unordered **categorical** labels (such as land-cover or organ segmentation maps) use causal neighbor-match coding, and integer columns scaled by a constant factor (such as millisecond timestamps stored as nanoseconds) strip their common divisor automatically.

2. **Honest, unbiased errors in lossy mode (scalar quantization with subtractive dithering):**
   Scientific arrays are rarely just viewed as pictures: downstream workflows take spatial or temporal derivatives (for example, computing ocean currents from sea-surface height), average over fields, river basins, or multi-year stacks to extract faint signals (relying on independent errors shrinking as $1/\sqrt{M}$ across $M$ samples), and search for subtle anomalies. Many lossy compressors minimize average squared error via **transform coding** (projecting blocks onto smooth basis functions and discarding faint coefficients) or **vector quantization** (snapping groups of values to a fixed codebook of patterns); that damps real peaks, correlates errors with the signal and across neighboring pixels, and creates step artifacts at tile boundaries.
   LPCodec instead pairs **uniform scalar quantization** (rounding each value to a discrete step $\Delta = 2 e_{\max}$) with **subtractive dithering**: before quantizing each value, the encoder adds a reproducible pseudorandom offset (*dither*) drawn uniformly between $-\Delta/2$ and $+\Delta/2$, and the decoder subtracts that exact same offset back out. Because both encoder and decoder know the dither sequence, linear prediction and entropy coding condition on it (*entropy-constrained subtractively dithered quantization*) so no storage space is wasted on artificial noise, while reconstruction satisfies four simultaneous guarantees:
   - **Strict per-sample bound:** Every valid finite sample satisfies $`|\hat{x}_i - x_i| \le e_{\max,i}`$ deterministically.
   - **Zero bias and zero correlation with the signal:** Faint features and sharp peaks are neither damped nor distorted on average.
   - **Uncorrelated ("white") error across space, time, and channels:** Errors at neighboring points are statistically independent, eliminating flat stair-step plateaus (*terracing*) and preserving $1/\sqrt{M}$ error reduction when averaging over any region.
   - **Seamless tile boundaries:** Indexing the pseudorandom dither offsets by global position within the chunk eliminates noise jumps at tile edges and allows compressed chunks to be re-tiled later without adding further lossy error.

3. **Bit-identical fixed-point decoding everywhere & deductive formal verification:**
   Hardware floating-point instructions can round slightly differently depending on CPU settings, operating-system math libraries, or calling threads, and small low-power sensor microcontrollers often lack floating-point hardware altogether. LPCodec's file format, linear predictor, and decoder therefore use **only exact integer and fixed-point arithmetic** (representing fractional predictor weights as integers divided by a power of two, such as sixteenths), guaranteeing bit-for-bit identical output across servers, laptops, web browsers, and embedded devices. Rather than relying solely on finite sample tests, the core Rust crate (`crates/lpcodec`) undergoes **deductive formal verification** in [Verus](https://github.com/verus-lang/verus) (**<!-- m:verus.verified_plain -->`4,634` verified items, `0` errors**), an automated theorem-proving tool that checks mathematical proofs over **all possible inputs** for memory safety, absence of crashes or integer overflows on corrupted files, lossless round-trip exactness, and lossy error bounds. Meanwhile, workstation and cloud encoders remain free to use fast hardware floating-point calculations (such as least-squares predictor fitting) when choosing compression settings, because every setting is checked by verified integer bounds before data is written.

4. **Streaming and on-the-fly number-format conversion (including stochastic rounding):**
   Readers can fetch and decode only the tiles overlapping a query (for example, via HTTP byte-range requests from object storage), process tiles one by one in a few kilobytes of memory, and optionally convert values during decoding into smaller number formats (such as 16-bit floating-point numbers for machine-learning accelerators, with optional **stochastic rounding**—unbiased randomized rounding whose expected value equals the exact input so regional or batch averages do not drift) without storing duplicate copies of an archive.

---

## Development Dataset Corpus (`78` Arrays, `641.9 MB`, 10 Domains + Global Scientific Volume Weighting)

All algorithm design, tuning, and speed benchmarking on `main` use an open, checksum-verified **<!-- m:corpus.n_all -->78-array development corpus** (<!-- m:corpus.raw_mb -->`641.9 MB` / `612.2 MiB` across 1D–5D integer, real floating-point, and complex floating-point arrays, paired with `31` per-sample, per-band, or Matryoshka-weighted standard-error arrays under `sigma/`) managed by [scripts/download_samples.py](scripts/download_samples.py) and documented in [docs/sample_datasets.md](docs/sample_datasets.md). Nineteen datasets carry official instrument or dark-calibration standard errors ($\sigma$), two **TESSERA v2 Matryoshka** embedding cubes (`float32` and `int8`) carry nested-prefix-weighted channel tolerances across $`K \in \{4, 16, 32, 64, 128\}`$, forty-seven datasets missing archive error arrays have $\sigma$ estimated via outlier-resistant statistical noise estimators ([scripts/noise_estimation.py](scripts/noise_estimation.py)), and ten discrete/categorical/segmentation/clock arrays stay strictly lossless at sensor-noise tiers.

To prevent arbitrary local crop sizes from skewing aggregate metrics, [scripts/volume_weights.py](scripts/volume_weights.py) weights all 78 datasets across **13 modality strata calibrated to over one exabyte (`>1,000 PB`) of published worldwide scientific archive volumes** (`GLOBAL-VOL`: weather/climate grids `27.5%`, SAR `15.5%`, optical/geostationary EO `15.0%`, medical CT/MRI/segmentation `11.0%`, radio interferometry `9.0%`, HPC simulations `7.0%`, bioimaging/XFEL/segmentation `5.0%`, hyperspectral/sounders `3.0%`, optical/IR/solar astronomy `3.0%`, geophysics/DAS `2.0%`, biodiversity passive acoustic monitoring & ecoacoustics `1.0%`, geospatial embeddings `0.5%`, environmental telemetry `0.5%`). Across this worldwide archive mix, `LPCodec2` achieves **<!-- m:gvol77.lp2.ll -->`2.28×` lossless compression** (<!-- m:gvol77.lp2.ll_saved_pct -->`56.2%` raw volume reduction; **<!-- m:gvol77.lp2.ll_preproc -->`2.34×`** with raw-sensor and clock hygiene) and **<!-- m:gvol77.lp2.025s -->`6.84×` at `±0.25σ`** (`+1.04%` root-mean-square noise) — **cutting uncompressed archive volume by <!-- m:gvol77.lp2.025s_saved_pct -->`85.4%` and shrinking already `Blosc`/`Zstd`-compressed archives by `~23%–26%` losslessly and `~73%–75%` at `±0.25σ` (hundreds of petabytes per exabyte)**. Single-pass post-freeze generalization across **<!-- m:hv2.total_arrays -->600 unseen scientific arrays (<!-- m:hv2.total_gb -->`4.70 GB`)**—combining all 27 corpora of [`earth-compress/benchmark`](https://github.com/earth-compress/benchmark) (`585` samples) with 15 unseen non-Earth scientific datasets across all 8 non-Earth strata (<!-- m:hv2.comb13.lp2 -->`2.16×` combined 13-stratum lossless `GLOBAL-VOL`)—is documented in [docs/experiments/heldout_v2_evaluation.md](docs/experiments/heldout_v2_evaluation.md).

### Worldwide Archive-Volume-Weighted Storage Compression (`GLOBAL-VOL`)

![Scalar lossless worldwide archive-volume-weighted compression ratio (GLOBAL-VOL)](docs/images/global_vol_summary_a_lossless-dark.png)

*Figure 2(a) — Lossless compression across the 74 scalar development arrays weighted by worldwide scientific archive volume (`GLOBAL-VOL`, `Effort::Default` on `LPCodec2` and default presets on external codecs). Fractions such as `(61/74)` mark codecs restricted by dimensionality or data type (`LPCodec2`'s ratio on each matched subset is noted below the axis); the vertical tick `\|` and parenthetical ratio show lossless compression after raw-sensor calibration and timestamp hygiene on 8 datasets.*

![All 78 arrays across calibrated error tiers (13-stratum GLOBAL-VOL)](docs/images/global_vol_summary_b_tiers-dark.png)

*Figure 2(b) — `LPCodec2` (`Effort::Default`) across all 78 arrays comparing exact **Lossless** (`0` error) alongside four calibrated error-bounded lossy tiers (dithered `DitherMode::Auto` vs. undithered `DitherMode::None`). At **`±0.25σ`**, **`±0.50σ`**, and **`±1.00σ`**, every continuous array enforces strict per-sample error $`|\hat{x}_i - x_i| \le c\,\sigma_i`$ relative to its instrument or calibrated standard error $`\sigma_i`$ (adding `+1.04%`, `+4.08%`, or `+15.47%` root-mean-square white noise, while the 10 discrete/categorical/segmentation/clock arrays stay **strictly lossless**); **`VQ Crossover`** sets $`e_{\max,i} = \max(2\sigma_i,\; 1.5\,\sigma_{\text{innov}}\cdot\sigma_i/\sigma_{\text{med}})`$ (`~1 bit/value`, median `+112%` noise), where vector quantization begins to compete.*

![Breakdown across all 13 worldwide scientific archive strata](docs/images/global_vol_summary_c_strata-dark.png)

*Figure 2(c) — Within-stratum storage compression across all 13 worldwide scientific archive strata (ordered by percentage share of global regular-array storage, logarithmic horizontal scale), comparing exact **Lossless** against subtractively dithered **`±0.25σ`**, **`±1.00σ`**, and **`VQ Crossover`** (`Effort::Default`; discrete/categorical arrays kept lossless).*

### Compression & Decompression Speed vs. Archive-Weighted Ratio

The four Pareto charts below measure uncontended **single-threaded (`1 thread`)** and **multi-threaded (`18 threads`)** throughput (`MB/s` of uncompressed data, logarithmic horizontal scale) on an Intel Core Ultra 5 125H (`x86_64`), connecting `LPCodec2`'s three encoder search presets (`Effort::Best`, `Default`, `Fast` from left to right):

![Lossless compression speed vs. archive-weighted ratio (74 scalar arrays)](docs/images/speed_pareto_a_lossless_encode-dark.png)

*Figure 3(a) — Exact lossless compression throughput vs. `GLOBAL-VOL` compression ratio across the 74 scalar arrays (`1 thread` = solid markers; `18 threads` = hollow markers and dashed `LPCodec2` curve; numbers in parentheses indicate supported array counts out of 74).*

![Lossless decompression speed vs. archive-weighted ratio (74 scalar arrays)](docs/images/speed_pareto_b_lossless_decode-dark.png)

*Figure 3(b) — Exact lossless decompression throughput vs. `GLOBAL-VOL` compression ratio across the same 74 scalar arrays (`1 thread` and `18 threads`).*

![Calibrated ±0.25σ error-bounded compression speed vs. archive-weighted ratio](docs/images/speed_pareto_c_lossy_encode-dark.png)

*Figure 3(c) — Error-bounded compression throughput vs. `GLOBAL-VOL` ratio at **`±0.25σ`** (strict per-sample bound $`|\hat{x}_i - x_i| \le 0.25\,\sigma_i`$, `+1.04%` RMS noise inflation across the 70 additive-tolerance and exact-discrete scalar arrays, with the 10 discrete arrays kept lossless; filled markers = `1 thread`, hollow markers = `18 threads` for OpenMP-capable external codecs — `Falcons 1.1`, `Safeguard SZ3`, `Safeguard ZFP`, `Safeguard Falcons`, `Safeguard SPERR` with multi-threaded pointwise safeguards — and `LPCodec2`, which is shown both subtractively dithered and undithered).*

![Calibrated ±0.25σ error-bounded decompression speed vs. archive-weighted ratio](docs/images/speed_pareto_d_lossy_decode-dark.png)

*Figure 3(d) — Error-bounded decompression throughput vs. `GLOBAL-VOL` ratio under the same calibrated **`±0.25σ`** tolerance setting (`1 thread` and `18 threads`).*

---

## Quick Start Across Languages & Frameworks

### Python, NumPy, Zarr v3 & `numcodecs` (`lpcodec-py`)

```python
import numpy as np
import zarr
import lpcodec
from lpcodec import Dither, LpcodecCodec, Tolerance, ValidRange

# 1. Exact lossless NumPy compression (all 12 standard scalar types, complex64/128, and packed 1..64-bit ints)
data = np.linspace(270.0, 310.0, 32 * 64 * 64, dtype=np.float32).reshape(32, 64, 64)
data[0, :8, :8] = np.nan

buf = lpcodec.encode(data, nodata=np.nan)
restored = lpcodec.decode(buf)
assert np.array_equal(restored, data, equal_nan=True)

# 2. Error-bounded lossy modes (uniform absolute / sensor noise sigma, proportional relative, or read+shot noise):
rel_buf = lpcodec.encode(
    data,
    nodata=np.nan,
    tolerance=Tolerance.relative_max_error(5e-4),   # or Tolerance.abs_and_rel_max_error(0.02, 1e-3)
    valid_range=ValidRange.bounds(200.0, 350.0),    # optional physical [min, max] clamping
    dither=Dither.auto_with_relative(),
)

# 3. Zarr v3 array ("lpcodec") with sub-chunk partial reads & reader-side half-precision narrowing
store = zarr.storage.MemoryStore()
arr = zarr.create_array(
    store=store,
    shape=data.shape,
    chunks=data.shape,
    dtype="float32",
    fill_value=np.nan,
    serializer=LpcodecCodec(tolerance=Tolerance.from_noise_sigma(0.04, step_over_sigma=1.0)),
    compressors=None,
)
arr[:] = data
sub = zarr.open_array(store=store, mode="r")[4:8, 16:32, 16:32]  # decodes ONLY overlapping sub-chunks

# Reader-side view into float16/bfloat16 inside cache scratch (halves client/GPU RAM, zero archive changes):
f16_view = lpcodec.zarr_view(zarr.open_array(store=store, mode="r"), out_dtype="float16", saturate_overflow=True)
sub_f16 = f16_view[4:8, 16:32, 16:32]
```

`numcodecs` (`lpcodec.LPCodec`, `codec_id = "lpcodec"`) is registered automatically via Python entry points for Zarr v2 and direct buffer pipelines. For spatially or spectrally varying uncertainty fields (`noise_sigma_map` / `max_error_map`), cloud sharding (`lpcodec.sharded_codec` + `lpcodec.write_zarr`), zero-drift re-tiling (`lpcodec.reencode`), streaming frame concatenation (`encode_subchunk_frame_at_index`, `mux_subchunk_frames`), and `1`–`64`-bit packed integers (`encode_packed`, `decode_packed`), see [crates/lpcodec-py/README.md](crates/lpcodec-py/README.md).

### Browser / WebAssembly & `zarrita.js` (`lpcodec-wasm`)

```ts
import * as zarr from "zarrita";
import { registerLpcodec, get, getSubchunkBox, slice } from "lpcodec-wasm/zarrita";

registerLpcodec(zarr.registry);
const arr = await zarr.open(new zarr.FetchStore("https://example.org/data.zarr"), { kind: "array" });
const patch = await get(arr, [4, slice(16, 32), slice(16, 32)]); // HTTP byte-range sub-chunk read
const box = await getSubchunkBox(arr, [0, 0, 0], [4, 16, 16], [4, 16, 16], { outDtype: "float16" });
```

### Rust Core (`lpcodec`) & Rust Zarr v3 (`lpcodec-zarrs`)

```rust
use lpcodec::{Dtype, EncodeConfig, NodataValue, decode_array, encode_array};

let shape = [64, 64];
let values: Vec<i16> = (0..(64 * 64)).map(|i| (i % 1000) as i16).collect();
let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

let cfg = EncodeConfig {
    nodata: NodataValue::from_int(Dtype::I16, -9999),
    ..EncodeConfig::default()
};
let (encoded, _stats) = encode_array(&raw, Dtype::I16, &shape, &cfg)?;
let decoded = decode_array(&encoded, shape.iter().product())?;
assert_eq!(decoded.data, raw);
```

```rust
use std::sync::Arc;
use lpcodec_zarrs::LpcodecCodec;
use zarrs::array::{ArrayBuilder, FillValue, data_type};
use zarrs::storage::store::MemoryStore;

let store = Arc::new(MemoryStore::new());
let array = ArrayBuilder::new(vec![64, 64], vec![64, 64], data_type::float32(), FillValue::from(f32::NAN))
    .array_to_bytes_codec(Arc::new(LpcodecCodec::default()))
    .build(store.clone(), "/temperature")?;
array.store_metadata()?; // auto-discovered on reopen via `"lpcodec"` plugin registration
```

### Command-Line (`lpcodec-cli`), C99 / C++11 (`lpcodec-capi`) & Embedded Sensors (`lpcodec-micro`)

```sh
# Encode, inspect, slice a partial 3D sub-region, re-tile with zero extra error, and verify
lpcodec encode temperature.npy -o temperature.lpc --nodata nan --abs-error 0.01 --stats
lpcodec inspect temperature.lpc --json
lpcodec decode temperature.lpc -o subset.npy --box 4:8,16:32,16:32
lpcodec reencode temperature.lpc -o temperature_retiled.lpc --effort best --subchunk-shape 8,32,32
lpcodec verify temperature.lpc --expected temperature.npy
```

- **C99 / C++11 (`liblpcodec`):** Link against `liblpcodec` and include [`crates/lpcodec-capi/include/lpcodec.h`](crates/lpcodec-capi/include/lpcodec.h) (see [crates/lpcodec-capi/README.md](crates/lpcodec-capi/README.md)).
- **32-bit microcontrollers (`LPCodec-Micro`):** Use `#![no_std]` [`crates/lpcodec-micro`](crates/lpcodec-micro/README.md) or single-header C99 [`lpcodec_micro.h`](crates/lpcodec-micro/include/lpcodec_micro.h) on floating-point-free `RV32IMAC` / ESP32-C6 sensor nodes, and concatenate incoming packets into Zarr v3 chunks without re-encoding via `mux_subchunk_frames` / `lpcodec mux`.

---

## Development Corpus Domains (`78` Arrays, `641.9 MB`)

| Domain (`--domain` flag) | Arrays (`native σ`) | Uncompressed Size | Plain-Language Overview of Included Data |
| :--- | ---: | ---: | :--- |
| **Earth Observation** (`eo`) | 32 (`12`) | `293.3 MB` | Radar altimetry, ocean profiling floats, daily sea-surface temperature, polar sea-ice drift vectors (`OSI-435`), glacier ice-flow speed, vertical cloud radar and laser (*lidar*) curtains, global weather/climate grids, hyperspectral imagery, complex radar images, and categorical land-cover maps |
| **Medical Imaging** (`medical`) | 8 (`0`) | `89.6 MB` | 3D clinical abdominal X-ray computed tomography (*CT* in Hounsfield units), 3D 62-class multi-organ CT segmentation, 3D structural and 4D functional brain *MRI* scans, 2D medical X-rays, and raw complex-valued scanner measurements |
| **Microscopy, Cryo-EM & XFEL** (`microscopy`) | 6 (`2`) | `62.8 MB` | 4D X-ray free-electron laser crystallography detector frames (with dark-run noise map), 3D cryo-electron microscopy density maps, 3D `uint32` 671-region whole-brain atlas parcellation, 3D `uint8` 13-class subcellular organelle segmentation, 3D electron microscopy (`8`-bit), and 4D fluorescence microscopy (`16`-bit) |
| **Astrophysics** (`astrophysics`) | 9 (`5`) | `55.7 MB` | Exoplanet transit light curves, galaxy redshift spectra, gravitational-wave strain, cosmic microwave background sky maps, radio-burst spectra, space-telescope images and 3D spectral cubes, solar magnetic fields, and radio-interferometer visibilities |
| **Satellite Time Series** (`sits`) | 7 (`0`) | `36.2 MB` | Multi-season optical and radar satellite image stacks, 4-year 75-class agricultural crop-rotation maps, and orbital cloud/quality bitmasks |
| **Bioacoustics & Audio** (`audio`) | 4 (`0`) | `30.4 MB` | Biodiversity passive acoustic monitoring (*PAM*): `48 kHz` 16-bit `AudioMoth` forest avian soundscape (`1D`) and `375 kHz` 16-bit ultrasonic bat echolocation (`1D`), plus `48 kHz` 16-bit stereo (`2D`) and mono (`1D`) reference audio |
| **HPC Simulations** (`simulation`) | 2 (`0`) | `22.5 MB` | 3D cosmological hydrodynamics baryon density (`float32`, 5 orders of magnitude) and 3D double-precision Rayleigh–Taylor fluid turbulence (`float64`) from `SDRBench` |
| **Learned Embeddings** (`embeddings`) | 4 (`0`) | `20.2 MB` | Multi-year 128-channel `TESSERA v2` nested-prefix (*Matryoshka*) `float32` and `int8` feature cubes (with prefix-weighted error maps), `TESSERA v1` `int8` features, and `float32` per-pixel scale factors |
| **Tabular Sensor Logs** (`tabular`) | 4 (`0`) | `16.5 MB` | Long 1D air-quality sensor columns: event and server timestamps (`64`-bit integers) and particle-count series (`16`-bit integers) |
| **Geophysics & Ocean Acoustics** (`geophysics`) | 2 (`0`) | `14.7 MB` | 2D borehole fiber-optic Distributed Acoustic Sensing (*DAS*) seismic strain-rate array (`float32`) and 1D 256 kHz 24-bit deep-ocean hydrophone waveform (`int32`) |
| **Total (`74` real + `4` complex)** | **78 (`19`)** | **`641.9 MB` (`612.2 MiB`)** | **Signed/unsigned `8`–`64`-bit integers, `32`/`64`-bit floats, and `64`/`128`-bit complex numbers** |

```sh
# List all 50 dataset groups, download into ./tmp/sample_data/, and verify SHA-256 checksums
python3 scripts/download_samples.py --list
python3 scripts/download_samples.py
python3 scripts/download_samples.py --verify
```

---

## Supported Data Types, Modes & Guarantees

| Capability | Options | Exact Contract |
| :--- | :--- | :--- |
| **Integer & Float Types** | `i8`–`u64`, LSB-packed `IntBits(1..=63)` / `UintBits(1..=63)` (`int4`, `uint12`, `int24`, ...), `f16`, `bf16`, `f32`, `f64`, plus `complex64` / `complex128` (`[Re, Im]`) | Little-endian C-contiguous; `0D`–`15D` shapes; worst-case chunk expansion `<= 11 + 7 * ndim` bytes (`10 + 4 * ndim` on standard chunk sizes) via `CHUNK_MODE_RAW`. |
| **Missing Data, Categories & Physical Bounds** | `nodata` (`None`, `Bits`, `FloatNaN`), `categorical_values` (`<= 4,096` unordered classes/flags), `ValidRange` (`NonNegative`, `StrictlyPositive`, `Bounds(min, max)`) | Bidirectional collision protection (`is_nodata(out) == is_nodata(in)` and `out[i] in C <=> in[i] in C`); `NaN` payloads and `±Inf` preserved bit-for-bit; lossy continuous values clamped inside `ValidRange`. |
| **Lossless Modes** | `Lossless`, `LosslessUnsignedZero` | Exact bit-for-bit recovery (`LosslessUnsignedZero` canonicalizes only `-0.0` to `+0.0`). |
| **Error-Bounded Lossy Modes** | `Absolute`, `per_axis_absolute`, `Relative` (`keepbits`, `relative_max_error`, `relative_db`), `AbsAndRel` (`abs_and_rel`, `abs_and_rel_max_error`, `abs_and_rel_db`), `from_cf_physical_error`, `from_scale_offset_error`, `from_noise_sigma`, $C^0$ `SmoothKnot` `max_error_map` / `noise_sigma_map`, `InvalidMapEntryPolicy` (`Error` / `Lossless`), `preserve_zero_in_lossy`, `preserve_signed_zero` | Mathematically proved per-sample error bounds in integer arithmetic (`\|x_hat - x\| <= max_error`, `\|x_hat - x\| * (2^(p+1)+1) <= \|x\|`, or `max(abs_err, rel_err * \|x\|)`); automatic promotion to lossless (`lossy_is_exact`) whenever lossless is smaller; `InvalidMapEntryPolicy::Lossless` protects `NaN`/negative map pixels losslessly. |
| **Subtractive Dithering & Zero-Drift Re-Tiling** | `DitherMode::Auto`, `AutoWithRelative`, `Seeded(key)`, `SeededWithRelative(key)`, `None`, `derive_chunk_key`, `reencode_preserving_dither` | Chunk-global `Threefry-4x32-12` subtractive dithering gives unbiased, spatially uncorrelated error with seamless tile borders and **exact zero additional error** across arbitrary `subchunk_shape` and axis-order re-encoding. `Auto` dithers `Absolute`/`AbsAndRel` while leaving `Relative` bit-rounded (clean trailing mantissa zeros) unless `AutoWithRelative` is chosen; `preserve_zero_in_lossy` defaults to `false` so error stays unbiased across `0`. |
| **Reader-Side `out_dtype` & Streaming** | `NearestEven`, `Truncate`, `Stochastic { seed }`, `saturate_overflow`, `nodata_to_nan`, `zarr_view`, `iter_subchunks`, `mux_subchunk_frames` | Integer-only per-subchunk `Float -> Float`, `Int -> Float` (with unclipped dither widening), and saturating `Int -> Int` conversions inside `<= 16 MiB` scratch memory, matching full-chunk decode bit-for-bit (`Stochastic` derives deterministic per-tile `Threefry` keys from `seed` and `tile_id`). |
| **Search Effort Presets** | `Effort::Fast`, `Effort::Default`, `Effort::Best` | All presets emit standard `"LPCodec2"` bitstreams decoded by the exact same integer decoder and are byte-identical across CPU thread counts (single-threaded == multi-threaded). |

### Practitioner Guide

1. **Matching the lossy tolerance mode to your sensor or simulation:**
   - **Uniform additive measurement noise** (thermal brightness temperatures, weather/climate grids, clinical CT, audio/hydrophones): use `Tolerance::from_noise_sigma(sigma, step_over_sigma)` (`0.5` gives `±0.25σ` worst-case error and `+1.04%` root-mean-square noise inflation; `1.0` gives `±0.50σ` and `+4.1%` inflation) or `Tolerance::Absolute`.
   - **Proportional / wide-dynamic-range positive signals** (radar backscatter, laser `lidar` curtains spanning 8 orders of magnitude, cosmological density, or safe drop-in replacement for `float16` casting without overflow): use `Tolerance::relative_max_error` / `relative_keepbits(10)` / `relative_db` (+ `AutoWithRelative` when whitening spatial error matters).
   - **Read-plus-shot-noise detectors** (astronomy CCD/infrared frames, X-ray diffraction, fluorescence microscopy, where dark background has a constant read-noise floor $\sigma_{\text{read}}$ and bright peaks have photon shot noise proportional to signal): use `Tolerance::abs_and_rel_max_error(max_abs_error, max_rel_error)`, which applies smooth uniform-to-logarithmic step **companding** (varying the quantization step continuously with signal level).
   - **Spatially, spectrally, or channel-varying (*heteroscedastic*) uncertainty & reporting updated standard errors:** When noise spread $\sigma_i$ varies across pixels, bands, or time—known in statistics as *heteroscedastic* uncertainty—pass any zero-expansion NumPy-broadcastable `noise_sigma_map` or `max_error_map` (such as `()` scalars, `(B, 1, 1)` per-band vectors, or `(H, W, 1)` spatial grids), keeping subtractive dithering (`dither="auto"`) enabled so tile transitions stay free of step seams. Because subtractive dither errors are zero-mean and independent of both the signal and instrument noise across space and time, measurement and compression variances add cleanly in quadrature even after regional/temporal averaging: $\sigma_{\text{total},i} \le \sqrt{\sigma_i^2 + e_{\max,i}^2/3} = \sigma_i\sqrt{1 + c^2/3}$. At $c \le 0.25$ (`+1.04%` RMS noise), existing $\sigma$ metadata rarely needs changing; at $c \ge 0.50$ (`+4.08%` at `0.50σ`, `+15.47%` at `1.00σ`), producers should publish $\sigma_i\sqrt{1 + c^2/3}$ (or `np.hypot(sigma_map, max_error_map / np.sqrt(3))`, left unchanged on chunks promoted to lossless via `lossy_is_exact`), which preserves the exact compact broadcast shape of the original scalar or array map.
2. **Structuring upstream sensor, telemetry, and embedding archives for best compression:**
   - **Low-bit-depth digital sensors (`8`–`16`-bit detectors):** If you control upstream ingestion or have access to the raw binary sensor stream, store the **unmultiplied integer detector counts** (`uint8`, `uint16`, `int16`, or exact-width LSB-packed `UintBits(w)` / `IntBits(w)` via `encode_packed`) and attach physical calibration via **Zarr `scale_offset` / `cast_value` metadata or Climate-and-Forecast (`CF`) `scale_factor` and `add_offset` attributes** rather than multiplying raw counts into scaled integers or `float32`/`float64` arrays (which introduces uneven integer gaps or IEEE 754 mantissa rounding dust). When reading or recompressing existing `CF` integer archives, keep the stored integers untouched and pass `Tolerance::from_cf_physical_error(phys_max_error, scale_factor)` (or `from_scale_offset_error(inc_phys_error, scale)`); on pre-multiplied archives you cannot alter, LPCodec's integer greatest-common-divisor scaling (`ChunkIntMult`) and integer-emulated decimal float scaling still recover step spacing automatically.
   - **Floating-point model fields & foundation-model embeddings (`float32` / `float64`):** Store genuinely continuous physical fields—and unit-normalized geospatial embeddings such as **TESSERA**—directly as a **single `float32` array** rather than pre-casting to `float16` (which overflows above `65,504`, flushes `< 6e-8` to `0.0`, and triples worst-case error if non-subtractive dither is added before casting) or splitting values into separate `int8` + `float32` scale arrays. On 128-channel embeddings, direct `LPCodec2` (with Matryoshka `noise_sigma_map`) is optimal above `~1.5 bits/element`; across the intermediate `0.18–1.5 bits/element` crossover band, a composable Zarr Group storing a chunk-local principal-component basis (`[r, 128]`) and score cube (`[T, r, H, W]`) *both* compressed by `LPCodec2` beats both direct scalar coding and `Tessera-VQ`/`FAISS` (retaining white spatial error at full rank `r = 128` dithered, or lower `RMSE` at truncated `r < 128` / undithered at the cost of correlated trailing-component residuals); below `~0.15 bits/element`, vector quantizers (`Tessera-VQ`, `FAISS RQ`/`PQ`) take over and can store their discrete index rasters and float codebooks via `LPCodec2`.
   - **Multi-sensor timestamped telemetry:** De-multiplex interleaved multi-station event tables into **per-sensor channels with separate monotonic timestamp and measurement arrays**, keeping timestamps in their native sampling unit (e.g., whole seconds or milliseconds via `CF` `"seconds since ..."` metadata rather than multiplying by `1000` into synthetic microseconds or nanoseconds) and storing ingestion-lag offsets (`t_ingest - t_event`) when recording both event and arrival clocks.
3. **Cloud Zarr v3 sharding, zero-drift re-tiling, reader-side narrowing & when to pick another codec:**
   - In Python Zarr v3 on S3/GCS/Azure, prefer `lpcodec.sharded_codec(chunk_shape=..., max_subchunk_shape=...)` (`index_location="start"` avoids cloud suffix-range penalties, and `max_subchunk_shape` bounds time-axis tile length for fast single-timestep reads).
   - To re-compress or re-tile an existing lossy chunk (`subchunk_shape` or `Effort` change, or merging `LPCodec-Micro` sensor packets at a gateway), always call **`reencode` (`reencode_preserving_dither`)** rather than `decode` followed by a fresh `encode`, guaranteeing **zero additional error** across arbitrarily many generations.
   - Keep one full-precision canonical archive (`float32`, `float64`, or `int16`) on disk and let memory-constrained machine-learning or browser clients narrow at read time via `out_dtype="float16"` / `"bfloat16"` (`zarr_view`, `retrieve_subset_as`, `getSubchunkBox`; pairing write-time subtractive dithering with reader-side `Stochastic` rounding preserves exact end-to-end unbiased expectations $\mathbb{E}[\tilde{x}_i \mid x_i] = x_i$).
   - **Complementary external codecs:** Reach for `Blosc2` / `Zstd` or GPU-native `nvCOMP` / `Falcons` when multi-GB/s transient scratch speed matters more than archive size; `ZFP` when exact fixed-rate bit budgets are required; `SPERR` or `MGARD` when progressive multi-resolution previews or Sobolev/QoI functional bounds take priority over spatially white error; and `Pcodec` or `OpenZL` on uncurated 1D multi-modal tabular columns or custom record graphs.

---

## Repository Structure & Development Commands

**[crates/lpcodec](crates/lpcodec)** implements the formally verified **`"LPCodec2"` (`b"LPCodec2"`)** core (`4,634 verified, 0 errors` in Verus, zero dependencies, `0` `unsafe`), **[crates/lpcodec-lab](crates/lpcodec-lab)** hosts research ablations and algorithm experiments, and **[crates/lpcodec-bench](crates/lpcodec-bench)** benchmarks `LPCodec2` alongside external codecs (`OpenZL`, `GeoZL`, `Pcodec`, `Falcons`, `LERC`, `JPEG-LS`, `SPERR`, `Quant+Pcodec`, `Compression Safeguards`, `SZ3`, `ZFP`, `MGARD`; see [docs/experiments/error_bounded_codecs.md](docs/experiments/error_bounded_codecs.md), the post-freeze 600-array unseen holdout evaluation in [docs/experiments/heldout_v2_evaluation.md](docs/experiments/heldout_v2_evaluation.md), and the holistic geospatial foundation-model case study in [docs/experiments/tessera_v2_case_study.md](docs/experiments/tessera_v2_case_study.md)).

| Path | Purpose |
| :--- | :--- |
| [crates/lpcodec](crates/lpcodec) | Formally verified **`LPCodec2`** (`b"LPCodec2"`) core Rust crate (`4,634 verified, 0 errors` in Verus, zero runtime dependencies, `1`–`64`-bit integers + floats + partial reads + zero-transcode muxing). |
| [crates/lpcodec-lab](crates/lpcodec-lab) | Experimental research & ablation crate matching `LPCodec2` ([docs/format_spec.md](docs/format_spec.md)). |
| [crates/lpcodec-bench](crates/lpcodec-bench) | Command-line benchmark runner comparing verified `LPCodec2` and external codecs across the 78-array corpus (`Lossless`, `±0.25σ`/`±0.50σ`/`±1.00σ`, Matryoshka-weighted tiers, `VQ-Xovr`, and 13-stratum `GLOBAL-VOL` worldwide scientific archive weighting). |
| [crates/lpcodec-zarrs](crates/lpcodec-zarrs) | Plugin (`"lpcodec"`) for the Rust `zarrs` Zarr v3 library, including HTTP byte-range partial tile reads. |
| [crates/lpcodec-py](crates/lpcodec-py) | Python bindings (`"lpcodec"`) for NumPy, Zarr v3, and `numcodecs`. |
| [crates/lpcodec-wasm](crates/lpcodec-wasm) | Zero-dependency WebAssembly package (`~154 KiB` gzipped decode-only / `~550 KiB` full) and JavaScript/TypeScript `zarrita.js` Zarr v3 browser plugin (`"lpcodec"`). |
| [crates/lpcodec-cli](crates/lpcodec-cli) & [crates/lpcodec-capi](crates/lpcodec-capi) | Standalone `lpcodec` command-line tool (`mux`, `slice`, `inspect`) and C99/C++11 shared/static library (`include/lpcodec.h`). |
| [crates/lpcodec-micro](crates/lpcodec-micro) | Zero-allocation `b"LPCodec2"` Rust (`#![no_std]`) and single-header C99 (`lpcodec_micro.h`) encoder for low-power 32-bit `RV32IMAC` microcontrollers without floating-point hardware (`1..=32`-bit packed & `i32` ADC sensors, <!-- m:micro.rv32_full_plain -->`12,685 B` full / <!-- m:micro.rv32_min_plain -->`4,946 B` minimal `.text`). |
| [docs/](docs) | Design overview ([design.md](docs/design.md)), `b"LPCodec2"` wire specification & compatibility contract ([format_spec.md](docs/format_spec.md)), Verus verification architecture & TCB ([verification.md](docs/verification.md)), GPU acceleration roadmap ([gpu_roadmap.md](docs/gpu_roadmap.md)), research roadmap ([lpcodec2_guidance.md](docs/lpcodec2_guidance.md)), 78-dataset guide & global volume census ([sample_datasets.md](docs/sample_datasets.md)), and experiment reports. |
| [paper/](paper) | Standalone technical paper draft ([main.tex](paper/main.tex), [main.pdf](paper/main.pdf), [metadata.json](paper/metadata.json), [CHANGELOG.md](paper/CHANGELOG.md)), written from scratch for a multidisciplinary audience. |
| [AGENTS.md](AGENTS.md) | Contributor and AI-agent guide covering naming rules, plain-language documentation standards, mathematical invariants, and verification workflow. |

```sh
# Run version checks and the full Rust test suite
python3 scripts/check_release_versions.py
cargo test --workspace --locked

# Benchmark LPCodec2 lossless, standard-error (±0.25σ..±1.00σ, VQ-Xovr), and Effort presets
cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode prod
cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode tolerance
cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode efforts-d
cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode pipe-bound
cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode track-a --json-out docs/experiments/track_a_closure.json --markdown-out docs/experiments/track_a_closure.md
cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode categorical --json-out docs/experiments/categorical_values_study.json --markdown-out docs/experiments/categorical_values_study.md
cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode track-bd-ablation --json-out docs/experiments/track_b_d_and_ablation.json --markdown-out docs/experiments/track_b_d_and_ablation.md
cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode regimes --json-out docs/experiments/lpcodecd_regimes.json --markdown-out docs/experiments/lpcodecd_regimes.md

# Regenerate the 77-dataset Rate-RMSE appendix, 2x2-chunk visual figure, and paper PDF
cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode tolerance --json-out docs/experiments/corpus_tolerance_results.json
cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode appendix-rd --json-out tmp/lpcodec_appendix_rd_rust.json
python3 scripts/exp_corpus_appendix_rd.py
python3 scripts/render_paper_appendix.py
python3 scripts/render_2x2_chunk_visual.py
./scripts/build-paper
python3 scripts/check-paper
```

### Proof-Gated Speed Optimization Protocol

Because `LPCodec2` (`b"LPCodec2"`) is defined strictly by its verified decoder specification (`spec_decode_array`), encoder heuristics, SIMD kernels, and parallel paths can keep advancing in speed without breaking wire compatibility—provided every optimization cycle obeys four hard invariants:

1. **Frozen `LPCodec2` wire contract & golden fixtures:** Never alter `b"LPCodec2"` framing or `spec_decode_array` semantics ([docs/format_spec.md](docs/format_spec.md)); pinned golden wire fixtures must decode byte-for-byte.
2. **Zero-loophole Verus verification:** Every change in `crates/lpcodec` must pass `cargo verus verify` + `scripts/verify_verus_report.py` (`0` errors, zero `unsafe`/`assume`/`admit`, zero decoder-logic `external_body`). If the verified item count changes, update `EXPECTED_VERIFIED_COUNT` in `scripts/verify_verus_report.py` and sync every verified-count reference (`README.md`, `AGENTS.md`, `docs/verification.md`, `docs/lpcodec2_guidance.md`, `crates/lpcodec/README.md`, `crates/lpcodec-py/README.md`, `scripts/build_pages_docs.py`, `paper/main.tex`, `paper/metadata.json`) so `scripts/check_release_versions.py` passes.
3. **Cross-thread determinism & bounded memory:** Outputs must remain byte-for-byte identical across `num_threads` (`1`, `2`, `0`), keeping live tile scratch bounded by $O(\text{threads} \cdot n_{\text{tile}})$.
4. **Unseen-holdout isolation & dev-corpus profiling loop:** Benchmark and profile exclusively on the fast 78-array development corpus (never tuning against `lpcodec_heldout_v2`):
   - Measure uncontended single-threaded (`1`-thread) and multi-threaded (`18`-thread) baselines on an idle machine (`scripts/bench_dev_speed_pareto.py` and `lpcodec-bench --mode profile` / `--mode profile-lossy` with `--threads 1` / `--threads 0`).
   - Profile targeted subsets with Callgrind (`RUSTFLAGS="-C debuginfo=1" cargo build --release -p lpcodec-bench --target-dir target/prof` + `valgrind --tool=callgrind ... --mode profile --threads 1` / `--mode profile-lossy`) and verify vectorization via `objdump -d --demangle` before and after edits.
   - Rebuild the Python extension in `tmp/ec_venv` (`VIRTUAL_ENV=$PWD/tmp/ec_venv tmp/ec_venv/bin/maturin develop --release --locked --manifest-path crates/lpcodec-py/Cargo.toml`) before running any Python benchmark script.
   - Regenerate `docs/experiments/dev_speed_pareto.json` (`scripts/bench_dev_speed_pareto.py --skip-ec-refresh`) and re-render `scripts/render_speed_pareto.py` (visually checking `docs/images/speed_pareto_*.png` for label clarity and accurate callouts), and refresh the native-Rust `spd77.rust_mt.ll.{enc,dec}` entries in `scripts/check_numbers.py` from `lpcodec-bench --mode profile --threads 0`.
   - **Whenever any encoder heuristic changes compressed bytes** (even slightly):
     - Refresh `docs/experiments/corpus_tolerance_results.json` (`lpcodec-bench --mode tolerance --json-out ...`) and re-render `scripts/render_global_vol_summary.py` (`paper/fig_global_vol_summary.pdf` + `docs/images/global_vol_summary_*.{png,svg}`).
     - Refresh affected Appendix A datasets in `docs/experiments/corpus_appendix_rd.json` (`python3 scripts/refresh_appendix_rd_lpcodec.py --from-git-diff`) and re-render `scripts/render_paper_appendix.py` (`paper/appendix_rd/*.pdf` + `paper/appendix_corpus.tex`).
     - Re-run the affected `LPCodec2` config(s) on the post-freeze holdout suite (`earthcompress` Part A `--codec lpcodec` across all 27 corpora + `scripts/bench_heldout_v2_nonearth.py` for Part B, which preserves pre-existing external baselines such as `falcons`) and re-render `scripts/render_heldout_v2_report.py` (`paper/fig_heldout_v2.pdf`, `docs/images/heldout_v2_*`, and `docs/experiments/heldout_v2_evaluation.md`).
   - Sync any updated tags in `paper/main.tex` and docs, run `python3 scripts/check_numbers.py --write-manifest`, recompile `./scripts/build-paper`, and run `python3 scripts/check-paper` and `python3 scripts/check_release_versions.py` so every version-tagged number, figure, and PDF stays synchronized.

---

## Documentation & Standalone Paper

- **How LPCodec Works (Accessible Overview):** [docs/design.md](docs/design.md)
- **`LPCodec2` Bitstream Format, Compatibility & Extendability Specification:** [docs/format_spec.md](docs/format_spec.md)
- **Deductive Verus Verification Architecture & Trusted Computing Base:** [docs/verification.md](docs/verification.md)
- **Comparing `LPCodec1` vs. `LPCodec2` & Cross-Generation Migration Guide:** [docs/lpcodec1_vs_lpcodec2.md](docs/lpcodec1_vs_lpcodec2.md)
- **GPU Acceleration Architecture & Multi-Vendor Roadmap:** [docs/gpu_roadmap.md](docs/gpu_roadmap.md)
- **Research Roadmap & Design Trade-Offs:** [docs/lpcodec2_guidance.md](docs/lpcodec2_guidance.md)
- **78-Dataset Corpus Guide & Global Volume Weighting:** [docs/sample_datasets.md](docs/sample_datasets.md)
- **Post-Freeze 600-Array Unseen Holdout Evaluation (`lpcodec_heldout_v2`):** [docs/experiments/heldout_v2_evaluation.md](docs/experiments/heldout_v2_evaluation.md)
- **Standalone Technical Paper:** [**aiXiv (`aixiv.261209.000004`)**](https://aixiv.science/abs/aixiv.261209.000004) · [**Paper PDF (aiXiv)**](https://aixiv.science/pdf/aixiv.261209.000004.pdf) · [**Latest Repo PDF (`paper/main.pdf`)**](paper/main.pdf) · [LaTeX source (`paper/main.tex`)](paper/main.tex) · [Changelog (`paper/CHANGELOG.md`)](paper/CHANGELOG.md) — written from scratch for a broad scientific and engineering readership, with zero exposition dependencies on the earlier `LPCodec1` report (`aixiv.261209.000004 v1.7`).

---

## Provenance & License

- Evolved from the lossless mode of Olli Niemitalo's [MLAC](https://github.com/OlliNiemitalo/mlac) audio codec.
- Variable-length subexponential bit coding builds on P. G. Howard and J. S. Vitter, *Proc. IS&T/SPIE Vol. 2186* (1994).
- Reproducible counter-based random offsets use `Threefry-4x32-12` (J. K. Salmon et al., *SC '11*, 2011).
- Commits until [`7899d18`](https://github.com/hamk-uas/LPCodec/commit/7899d1896f76e55d5bdb7c23ee98ffd7d097c108) (16 December 2026) inclusive are in the public domain (CC0 1.0 Universal) and were produced by Olli Niemitalo on free time and personal AI expense (~2400 USD). Commits thereafter are owned by HAMK Häme University of Applied Sciences.
- Dataset sources and third-party data licenses are credited in [docs/sample_datasets.md](docs/sample_datasets.md).
- Licensed under the **Apache License, Version 2.0** ([LICENSE](LICENSE)).

## Copyright

2026 HAMK Häme University of Applied Sciences