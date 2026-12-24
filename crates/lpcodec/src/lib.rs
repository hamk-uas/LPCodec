//! Formally verified, integer-only decoding, zero-dependency Rust core implementing the
//! **`"LPCodec2"`** multi-dimensional linear-predictive array chunk codec.
//!
//! - **Multi-dimensional (`0D`–`15D`)** lossless and bounded-error lossy array compression with
//!   chunk-global `Threefry-4x32-12` subtractive dithering and optional `[min, max]` domain bounds.
//! - **All 12 standard scalar dtypes** (`I8`..`U64`, `F16`, `BF16`, `F32`, `F64`) plus arbitrary
//!   `1`–`63`-bit packed integers ([`Rev0Dtype`]) and unordered categorical dictionaries.
//! - **Sub-chunk partial decoding & reader-side `out_dtype` conversion** via [`ChunkDirectory`],
//!   [`plan_box_partial_decode`], [`gather_box_partial_decode_as`], and [`DecodeOutputSpec`].
//! - **Deductively verified in Verus** with zero `unsafe` code and integer-only decoding.

#![cfg_attr(not(verus_only), allow(unused_variables, unused_imports, unused_assignments, dead_code))]

#[cfg(verus_only)]
#[allow(unused_imports)]
use vstd::prelude::*;

pub(crate) mod bitstream;
pub(crate) mod cascade_exec;
pub(crate) mod cascade_proofs;
pub(crate) mod cast;
pub(crate) mod decode_as;
pub(crate) mod decoder;
pub(crate) mod dither;
pub(crate) mod dtype;
pub(crate) mod error;
pub(crate) mod float_map;
pub(crate) mod layer_entropy;
pub(crate) mod mask;
pub(crate) mod nd;
pub(crate) mod ols;
pub(crate) mod order;
pub(crate) mod par;
pub(crate) mod predictor;
pub(crate) mod quant;
pub(crate) mod rev0_categorical;
pub(crate) mod rev0_decoder;
pub(crate) mod rev0_dither_cond;
pub(crate) mod rev0_enc_engine;
pub(crate) mod rev0_encode;
pub(crate) mod rev0_framing;
pub(crate) mod rev0_lossless_enc;
pub(crate) mod rev0_lp_cascade;
pub(crate) mod rev0_prim;
pub(crate) mod rev0_step_map;
pub(crate) mod rev0_subchunk;
pub(crate) mod subexp;
pub(crate) mod theorem_audit;
pub(crate) mod tile_proof;

#[cfg(all(test, not(verus_only)))]
mod unit_tests;

pub use decoder::{
    BoxPartialDecodePlan, BoxTileOverlap, ChunkDirectory, DecodedArray, MAGIC,
    MAX_PARTIAL_DECODE_REQS, PartialDecodePlan, SubchunkTileMeta, decode_array, decode_array_as,
    decode_array_as_with_threads, decode_array_with_threads, decode_one_subchunk,
    gather_box_partial_decode, gather_box_partial_decode_as,
    gather_box_partial_decode_as_with_threads, gather_box_partial_decode_with_threads,
    gather_partial_decode, gather_partial_decode_as, gather_partial_decode_as_with_threads,
    gather_partial_decode_with_threads, parse_chunk_directory, parse_chunk_directory_prefix,
    plan_box_partial_decode, plan_partial_decode,
};
pub use dither::{
    DitherMode, SubchunkDither, derive_chunk_key, derive_subchunk_key, pack_key_u128,
    threefry4x32_12,
};
#[cfg(verus_only)]
pub use decoder::{
    box_plan_matches_spec, coord_to_flat_spec, dir_tile_byte_range_spec, dir_tile_slice_spec,
    elem_u64_at_spec, lemma_box_partial_decode_as_matches_full_decode_as,
    lemma_box_partial_decode_matches_full_decode,
    lemma_partial_decode_as_matches_full_decode_as,
    lemma_partial_decode_matches_full_decode, lemma_prefix_dir_agrees_with_full_chunk,
    lemma_spec_decode_array_as_identity, opt_range_total_bytes_spec,
    parse_chunk_header_prefix_spec, parse_chunk_header_spec,
    partial_plan_matches_spec, spec_decode_array, spec_decode_array_as,
};
pub use dtype::{
    DecodeOutputSpec, Dtype, NodataValue, RoundingMode, cast_raw_element, int_raw_to_signed,
    int_signed_to_raw, read_raw_element_checked, write_raw_element_checked,
};
pub use error::LpcodecError;
pub use nd::{
    Effort, EncodeConfig, EncodeStats, encode_array, encode_array_heteroscedastic,
    encode_array_heteroscedastic_with_policy, encode_array_noise_sigma_map,
    encode_array_noise_sigma_map_with_policy, encode_array_with_subchunk_dither,
    encode_packed_array_rev0, encode_subchunk_frame_at_index,
    encode_then_decode_lossless_verified, mux_subchunk_frames, reencode_preserving_dither,
};
#[cfg(verus_only)]
pub use nd::{
    lemma_encode_decode_lossless_roundtrip, valid_encode_input,
    valid_heteroscedastic_encode_input, valid_lossless_encode_input,
    valid_noise_sigma_map_encode_input, valid_reencode_input,
};
pub use order::{DimPlan, OrderStrategy, compute_strides_checked};
pub use quant::{
    InvalidMapEntryPolicy, Tolerance, bitround_buffer, bitround_raw, canonicalize_float_zero_raw,
    canonicalize_float_zeros_buffer, rel_db_ceil_f64_bits,
};
pub use rev0_decoder::{REV0_MAGIC, Rev0DecodedArray, decode_array_rev0};
pub use rev0_prim::{ResolvedValidRange, Rev0Dtype, ValidRange};
#[cfg(verus_only)]
pub use quant::{
    abs_tol_is_valid_f64_spec, bitround_raw_spec, bitround_rel_bound_ok,
    cf_scale_is_valid_f64_spec, f64_bits_nonneg_finite_spec, float_abs_elem_ok,
    float_abs_error_ok, float_hetero_elem_ok, float_rel_elem_ok, float_scaled_int_spec,
    hetero_abs_elem_ok, int_abs_elem_ok, int_hetero_elem_ok, int_raw_math_val_spec,
    int_step_from_f64_bits_spec, int_step_valid_for_dtype_spec, pos_finite_f64_spec,
    raw_elem_needs_abs_tol_spec, rel_db_ceil_f64_bits_spec,
};
