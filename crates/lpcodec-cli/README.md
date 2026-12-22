# lpcodec-cli

Zero-`unsafe`, zero-external-dependency command-line interface (`lpcodec`) for encoding, decoding, partial-box slicing, zero-transcode frame muxing, inspecting, and verifying **`"LPCodecD"`** multi-dimensional array chunks.

> **Development Format Notice (`"LPCodecD"`):** On `main`, bitstreams carry the 8-byte development magic `b"LPCodecD"`. For an evaluation-only `LPCodec1` implementation, see commit [`7d9fe95fb8fd2be2cdaf255e55f33503fce1348f`](https://github.com/OlliNiemitalo/LPCodec/commit/7d9fe95fb8fd2be2cdaf255e55f33503fce1348f) on `lpcodec1`.

## Installation

```sh
cargo install --path crates/lpcodec-cli
```

For prebuilt standalone binaries for Linux, macOS, and Windows, see [HAMK's releases](https://github.com/hamk-uas/LPCodec/releases) for follow-up releases or the [original LPCodec1 v0.5.0 release](https://github.com/OlliNiemitalo/LPCodec/releases/tag/v0.5.0) for legacy binaries.

## Usage

```sh
# Lossless .npy -> .lpc compression and decompression
lpcodec encode temperature.npy -o temperature.lpc --nodata nan --stats
lpcodec decode temperature.lpc -o restored.npy

# Accuracy-bounded compression (Absolute, Relative fractional/dB/keepbits, read+shot Abs+Rel, or CF physical error)
lpcodec encode radiance.npy -o radiance.lpc --abs-error 0.01 --dither auto
lpcodec encode lidar_beta.npy -o lidar_beta.lpc --nodata nan --rel-error 1e-3 --dither auto-with-relative
lpcodec encode detector.npy -o detector.lpc --abs-and-rel-error 0.05,1e-3 --valid-range non-negative
lpcodec encode pressure.npy -o pressure.lpc --keepbits 10

# Zero-additional-error re-encoding / re-tiling & streaming frame muxing
lpcodec reencode radiance.lpc -o radiance_retiled.lpc --effort best --subchunk-shape 8,32,32
lpcodec mux frame0.lpc frame1.lpc frame2.lpc -o cube.lpc

# Packed narrow integer raw binary (`int1..int63` / `uint1..uint63`, e.g. ML int4 or 12-bit ADC)
lpcodec encode weights.i4 -o weights.lpc --dtype int4 --shape 1024,512

# Fast header/directory inspection without decoding payload bytes
lpcodec inspect temperature.lpc --json

# Sub-chunk partial box read + reader-side dtype conversion (L1/L3 scratch, zero full-chunk f64 buffer)
lpcodec decode temperature.lpc -o subset_f16.npy --box 0:4,16:48,16:48 --out-dtype bf16 --rounding stochastic
lpcodec decode dem_i16.lpc -o dem_f32.npy --out-dtype f32 --nodata-to-nan

# Raw little-endian binary stream pipeline
lpcodec encode raw.bin -o - --dtype i16 --shape 64,128,128 | lpcodec decode - -o out.raw --format raw

# Bit-exact verification against a reference file
lpcodec verify temperature.lpc --expected temperature.npy
```

## Reader-Side `--out-dtype` & `--rounding` Guidance

Encode-time flags (`--abs-error`, `--rel-error`, `--keepbits`) shrink compressed `.lpc` size, whereas `lpcodec decode --out-dtype <DTYPE>` converts inside L1/L3 sub-chunk scratch (`<= 16 MiB` live packed bytes, zero full-chunk source-dtype buffer) to shrink output file/memory footprint:
- `--rounding nearest-even` *(default)*: IEEE-754 `roundTiesToEven` (lowest pointwise MSE).
- `--rounding stochastic[:HEX128]`: Unbiased `Threefry-4x32-12` rounding — use before spatial/temporal averaging so `bf16`/`f16` rounding bias cancels.
- `--rounding truncate` & `--saturate-overflow`: Clamp finite overflow (e.g. `> 65504` on `f16`) to `±MAX_FINITE` while preserving stored `±Inf` and `NaN`.
- `--nodata-to-nan`: Maps stored integer/bit `nodata` sentinels directly to `NaN` when `--out-dtype` is `f16`, `bf16`, `f32`, or `f64`.

## License

Licensed under the [Apache License, Version 2.0](https://github.com/hamk-uas/LPCodec/blob/main/LICENSE).
