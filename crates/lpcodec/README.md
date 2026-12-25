# lpcodec

Formally verified, integer-only decoding, zero-dependency Rust core implementing the **`"LPCodec2"`** multi-dimensional linear-predictive array chunk codec.

> **Format Status (`"LPCodec2"`):** Bitstreams carry the frozen 8-byte magic `b"LPCodec2"` (`"lpcodec"` in Zarr v3 / Python). For an evaluation-only `LPCodec1` (`v0.5.0`) implementation, see commit [`7d9fe95fb8fd2be2cdaf255e55f33503fce1348f`](https://github.com/OlliNiemitalo/LPCodec/commit/7d9fe95fb8fd2be2cdaf255e55f33503fce1348f) on `lpcodec1`.

## Features

- **Multi-dimensional linear prediction (`0D`–`15D`):** Automatic axis ordering (`Effort::Fast`, `Default`, `Best`), outlier-resistant correlation-aware sub-chunking, single-differenced anchor peeling, division-free row-start adjustment, and native `NaN` / `±Inf` / `nodata` mask coding.
- **`1`–`64`-bit integers & IEEE 754 floating-point types:** All 12 standard NumPy/Zarr scalar types (`I8`..`U64`, `F16`, `BF16`, `F32`, `F64`) plus arbitrary `1`–`63`-bit packed integers (`Rev0Dtype::IntBits(1..=63)` / `UintBits(1..=63)` via `encode_packed_array_rev0` and `decode_array_rev0`) and `ChunkCategoricalDict` unordered category/label coding (`categorical_values`).
- **Lossless, white-error lossy, domain-clamped & zero-drift re-tiling modes:** Bit-exact `Lossless`, `Absolute`, `Relative` (`keepbits`, `relative_max_error`, `relative_db`), combined read-plus-shot-noise companding `AbsAndRel` (`abs_and_rel`, `abs_and_rel_max_error`, `abs_and_rel_db`), `from_cf_physical_error`, `from_scale_offset_error`, `from_noise_sigma`, continuous (C⁰) `SmoothKnot` heteroscedastic (spatially/spectrally varying) error/sigma maps (`encode_array_heteroscedastic*`, `encode_array_noise_sigma_map*`), optional `[min, max]` / `NonNegative` / `StrictlyPositive` `ValidRange` clamping, zero-transcode streaming frame concatenation (`encode_subchunk_frame_at_index`, `mux_subchunk_frames`), and chunk-global `Threefry-4x32-12` subtractive dither replay (`reencode_preserving_dither` with zero additional error across arbitrary `subchunk_shape` and axis-order changes).
- **Sub-chunk partial decoding, tile streaming & reader-side `out_dtype` rounding:** Byte-aligned sub-chunks with compact `u8`/`u16`/`u32` byte-length directories enable coordinate-list (`plan_partial_decode` / `gather_partial_decode*_as*`), axis-aligned box (`plan_box_partial_decode` / `gather_box_partial_decode*_as*`), single-tile streaming (`ChunkDirectory::{tile_meta, decode_tile_as_le, decode_box_slot_overlap_as_le}`), and integer-only reader-side `DecodeOutputSpec` conversion (`NearestEven`, `Truncate`, and `Threefry-4x32-12` `Stochastic` rounding, `saturate_overflow`, and `nodata_to_nan`) inside bounded L1/L3 scratch memory.
- **Deductively verified in Verus (`4,591 verified, 0 errors`):** Zero `unsafe`, zero `assume`/`admit`, zero decoder-logic `external_body`, zero runtime dependencies (`vstd` proof annotations erase completely under standard `rustc`). Proved crash-free, overflow-free, sound, and complete on arbitrary untrusted `&[u8]`.

## Quick Start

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

// Reader-side `out_dtype` conversion inside L1/L3 scratch (`int16` -> `float32` with `-9999 -> NaN`):
use lpcodec::{DecodeOutputSpec, decode_array_as};
let f32_spec = DecodeOutputSpec::new(Dtype::F32).with_nodata_to_nan(true);
let decoded_f32 = decode_array_as(&encoded, shape.iter().product(), f32_spec)?;
assert_eq!(decoded_f32.dtype, Dtype::F32);
```

## Ecosystem & Specifications

- **Zarr v3 (`zarrs`) plugin:** [`lpcodec-zarrs`](../lpcodec-zarrs/README.md) (`"lpcodec"`)
- **Python / NumPy / `numcodecs` / Zarr-Python v3:** [`lpcodec-py`](../lpcodec-py/README.md)
- **Wire specification (`"LPCodec2"`):** [`docs/format_spec.md`](../../docs/format_spec.md)
- **Verification & trust boundary:** [`docs/verification.md`](../../docs/verification.md)

## License

Licensed under the [Apache License, Version 2.0](../../LICENSE).
