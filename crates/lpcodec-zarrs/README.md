# lpcodec-zarrs

Zarr v3 ([`zarrs`](https://crates.io/crates/zarrs)) `ArrayToBytes` and sub-chunk partial-decode codec adapter for the formally verified **`"LPCodecD"`** array codec ([`lpcodec`](https://crates.io/crates/lpcodec)).

> **Development Format Notice (`"LPCodecD"` / `"lpcodec-dev"`):** On the `lpcodec2` branch, bitstreams carry the 8-byte development magic `b"LPCodecD"` and register in Zarr v3 under `"lpcodec-dev"` (`https://github.com/OlliNiemitalo/LPCodec#lpcodec-dev`). For an evaluation-only `LPCodec1` implementation, see commit [`7d9fe95fb8fd2be2cdaf255e55f33503fce1348f`](https://github.com/OlliNiemitalo/LPCodec/commit/7d9fe95fb8fd2be2cdaf255e55f33503fce1348f).

## Features

- **Automatic `zarrs` plugin registration:** Registers `"lpcodec-dev"` (and URI alias `"https://github.com/OlliNiemitalo/LPCodec#lpcodec-dev"`) via `inventory`, so `Array::open` automatically resolves `"LPCodecD"`-encoded Zarr v3 arrays — fully interoperable with the Python `lpcodec` Zarr v3 codec.
- **All 12 scalar dtypes + complex arrays:** `int8`..`uint64`, `float16`, `bfloat16`, `float32`, `float64`, plus zero-copy `complex64` and `complex128` via trailing `(..., 2)` `[Re, Im]` mapping.
- **Lossless, per-axis, heteroscedastic, domain bounds & subtractive dithering:** Full JSON metadata support for `lossless`, `absolute`, `per_axis_absolute` (e.g., Matryoshka-graded channels), `relative_keepbits`, `relative_max_error`, `relative_db`, combined read-plus-shot-noise `abs_and_rel_keepbits`, `abs_and_rel_max_error`, and `abs_and_rel_db`, `cf_physical_error`, `scale_offset_error`, and `noise_sigma` tolerances alongside chunk-global `Threefry-4x32-12` subtractive dithering (`auto`, `seeded`, `dataset_seeded`), `valid_range` (`non_negative`, `strictly_positive`, `bounds`), `categorical_values`, `fill_value` / `"nan"` `nodata` mapping, and `store_subset_heteroscedastic`.
- **Sub-chunk partial reads, streaming & reader-side `out_dtype` rounding:** Implements `ArrayPartialDecoderTraits` (`partial_read: true`, `partial_decode: true`), plus `retrieve_subset_as` (for both unsharded and `sharding_indexed` Zarr v3 arrays) and bounded-memory callback visitors `decode_chunk_subchunks_with` / `decode_chunk_subchunks_as_with` supporting FPU-free `NearestEven`, `Truncate`, and `Stochastic` rounding, `saturate_overflow`, and `nodata_to_nan`.

## Quick Start

```rust
use std::sync::Arc;
use lpcodec_zarrs::LpcodecCodec;
use zarrs::array::{ArrayBuilder, FillValue, data_type};
use zarrs::storage::store::MemoryStore;

let store = Arc::new(MemoryStore::new());
let array = ArrayBuilder::new(
    vec![64, 64],
    vec![64, 64],
    data_type::float32(),
    FillValue::from(f32::NAN),
)
.array_to_bytes_codec(Arc::new(LpcodecCodec::default()))
.build(store.clone(), "/temperature")?;
array.store_metadata()?;
```

## Reader-Side `out_dtype` Rounding & Sub-Chunk Streaming

Standard `zarrs::Array::retrieve_array_subset` enforces the array's declared `zarr.json` `data_type`. When one canonical `float32`/`float64`/`int16` archive serves memory-constrained ML (`BF16`/`F16`) or custom streaming pipelines:

- **`retrieve_subset_as(&array, &subset, out_spec, &CodecOptions::default())`:** Fetches only intersecting shards, chunks, and `"LPCodecD"` sub-chunks via byte-range requests and converts each sub-chunk in L1 scratch (`NearestEven` for minimum MSE, `Stochastic` via `Threefry-4x32-12` before spatial/temporal averaging, `Truncate`, `with_saturate_overflow(true)` to protect `±Inf` sentinels on `F16`, and `with_nodata_to_nan(true)` for integer sentinels).
- **`decode_chunk_subchunks_with` / `decode_chunk_subchunks_as_with`:** Streams decoded `(tile_idx, origin, shape, tile_le_bytes)` sub-chunks across worker threads in $O(\text{threads} \cdot n_{\text{tile}})$ RAM for custom reductions, pooling, or block quantization without materializing the full chunk.

## Links

- **Core crate:** [`lpcodec`](https://crates.io/crates/lpcodec)
- **Python / Zarr-Python v3 bindings:** [`lpcodec` on PyPI](https://pypi.org/project/lpcodec/)
- **Wire specification:** [`docs/format_spec.md`](../../docs/format_spec.md)

## License

Licensed under the [Apache License, Version 2.0](https://github.com/OlliNiemitalo/LPCodec/blob/main/LICENSE).
