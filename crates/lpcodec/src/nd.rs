//! Formally verified `"LPCodecD"` Revision-0 multi-dimensional array chunk encoder,
//! heteroscedastic uncertainty-map encoders, zero-additional-error dither-preserving
//! re-tiling/re-ordering transcoder, arbitrary `1..=64`-bit packed encoder, and
//! zero-transcode streaming frame muxer (`b"LPCodecD"`).

pub use crate::decoder::{
    ChunkDirectory, DecodedArray, MAGIC, MAX_CHANNEL_SLICES, MAX_PER_SLICE_K, decode_array,
    decode_one_subchunk, parse_chunk_directory,
};
use crate::dither::{DitherMode, SubchunkDither};
use crate::dtype::{Dtype, NodataValue};
use crate::error::LpcodecError;
use crate::order::{DimPlan, OrderStrategy};
use crate::quant::{InvalidMapEntryPolicy, Tolerance};
use crate::rev0_prim::{Rev0Dtype, ValidRange};
use vstd::prelude::*;

pub(crate) fn select_sample_tile_indices(num_tiles: usize, max_samples: usize) -> Vec<usize> {
    if num_tiles == 0 {
        return vec![];
    }
    if max_samples == 0 || num_tiles <= max_samples {
        return (0..num_tiles).collect();
    }
    let mut out = Vec::with_capacity(max_samples);
    let mut i = 0;
    while i < max_samples {
        let idx = (((i as u128) * (num_tiles as u128) + ((num_tiles / 2) as u128))
            / (max_samples as u128)) as usize;
        if out.last().copied() != Some(idx) {
            out.push(idx);
        }
        i += 1;
    }
    out
}

verus! {

/// Encoder effort preset (all presets emit canonical `"LPCodecD"` Revision-0 bitstreams decoded by
/// the exact same FPU-free decoder).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    /// Fast O(n) correlation-based axis ordering (`GreedyCorr`).
    Fast,
    /// Default O(n^2) sequential residual greedy axis ordering (`GreedyForward`).
    Default,
    /// Exhaustive O(n!) permutation search (`Exhaustive`, up to 6D).
    Best,
}

/// Production encoder configuration for `"LPCodecD"` Revision-0 (defaults to 100% bit-exact lossless).
#[derive(Debug, Clone)]
pub struct EncodeConfig {
    pub nodata: NodataValue,
    pub order_strategy: OrderStrategy,
    /// Explicit sub-chunk shape in original coordinates, or `None` for correlation-aware auto-sizing.
    pub subchunk_shape: Option<Vec<usize>>,
    /// Optional per-axis upper bound (`>= 1` caps axis `d`) when `subchunk_shape` is `None`.
    pub max_subchunk_shape: Option<Vec<usize>>,
    /// Target element count per ND sub-chunk when `subchunk_shape` is `None`.
    pub subchunk_target_elems: usize,
    /// Number of representative sub-chunks sampled by automatic axis-order selectors (`0` = all).
    pub order_sample_subchunks: usize,
    /// Accuracy / bounded-error tolerance (defaults to `Tolerance::Lossless`, 100% bit-exact).
    pub tolerance: Tolerance,
    /// Enable bit-exact FPU-free decimal-scale detection on `f32`/`f64` sub-chunks.
    pub enable_decimal_float: bool,
    /// Enable bit-exact FPU-free `SignSplitCenteredMag` float mode on zero-crossing float sub-chunks.
    pub enable_sign_mag_float: bool,
    /// Enable correlation-aware ND sub-chunk shaping when `subchunk_shape` is `None`.
    pub enable_corr_aware_subchunk: bool,
    /// Enable per-layer `Rice(k)+Esc16` alongside `Subexp(k)`.
    pub enable_rice: bool,
    /// Enable reference-band scaling (`ChannelRef`) and per-slice delta-coded `k`.
    pub enable_slice_k: bool,
    /// Enable `sparse_zero`, `dominant_bg`, sub-50% `+0.0f` pre-masking, and `Palette` neighbor-match coding.
    pub enable_sparse_bg: bool,
    /// Chunk-global `Threefry-4x32-12` subtractive dithering mode for bounded-error tolerances.
    pub dither: DitherMode,
    /// Enable closed-loop `Q8` dither-conditioned prediction + `PIPE` 3-band zero-run coding.
    pub dither_cond: bool,
    /// Optional override for float signed-zero (`-0.0` vs `+0.0`) preservation in `Tolerance::Absolute`.
    pub preserve_signed_zero: Option<bool>,
    /// Keep exact `0` / `+0.0` values losslessly via background masking in bounded-error modes
    /// (defaults to `false` in `"LPCodecD"` so subtractive dithering remains unbiased white across `0`).
    pub preserve_zero_in_lossy: bool,
    /// Optional list of categorical / sentinel raw bit patterns (`1..=4096`) preserved bit-exact in lossy modes.
    pub categorical_values: Vec<u64>,
    /// Optional FPU-free `[min, max]` domain range enforced on valid finite outputs in lossy modes.
    pub valid_range: ValidRange,
    /// Encoder search-effort preset (`Fast`, `Default`, `Best`).
    pub effort: Effort,
    /// Number of worker threads (`0` = automatic `available_parallelism()`, `1` = single-threaded).
    pub num_threads: usize,
}

/// Summary metadata returned alongside encoded `"LPCodecD"` bytes.
#[derive(Debug, Clone)]
pub struct EncodeStats {
    pub chosen_plan: DimPlan,
    pub subchunk_shape: Vec<usize>,
    pub num_subchunks: usize,
    pub chunk_raw_bypass: bool,
    pub mode_all_nodata: usize,
    pub mode_constant: usize,
    pub mode_palette: usize,
    pub mode_raw: usize,
    pub mode_lp: usize,
    pub mode_dithered: usize,
    /// Chunk-level 128-bit `Threefry-4x32-12` dither key (`Some` when chunk-global subtractive dithering ran).
    pub dither_chunk_key: Option<[u32; 4]>,
}

impl EncodeStats {
    /// Return `dither_chunk_key` packed as a little-endian `u128`, if chunk-level dithering ran.
    #[inline]
    pub const fn dither_chunk_key_u128(&self) -> (res: Option<u128>) {
        match self.dither_chunk_key {
            Some(k) => Some(crate::dither::pack_key_u128(k)),
            None => None,
        }
    }
}

impl EncodeConfig {
    pub fn with_effort(effort: Effort) -> (res: Self)
        ensures
            res.nodata == NodataValue::None,
            res.subchunk_shape.is_none(),
            res.max_subchunk_shape.is_none(),
            res.subchunk_target_elems == 16384,
            res.tolerance == Tolerance::Lossless,
            res.preserve_signed_zero.is_none(),
            res.valid_range == ValidRange::None,
            res.categorical_values@.len() == 0,
            res.order_strategy == (match effort {
                Effort::Fast => OrderStrategy::GreedyCorr,
                Effort::Default => OrderStrategy::GreedyForward,
                Effort::Best => OrderStrategy::Exhaustive,
            }),
    {
        let order_strategy = match effort {
            Effort::Fast => OrderStrategy::GreedyCorr,
            Effort::Default => OrderStrategy::GreedyForward,
            Effort::Best => OrderStrategy::Exhaustive,
        };
        let empty_cat: Vec<u64> = Vec::new();
        proof { assert(empty_cat@.len() == 0); }
        Self {
            nodata: NodataValue::None,
            order_strategy,
            subchunk_shape: None,
            max_subchunk_shape: None,
            subchunk_target_elems: 16384,
            order_sample_subchunks: if matches!(effort, Effort::Best) { 4 } else { 8 },
            tolerance: Tolerance::Lossless,
            enable_decimal_float: true,
            enable_sign_mag_float: true,
            enable_corr_aware_subchunk: true,
            enable_rice: true,
            enable_slice_k: true,
            enable_sparse_bg: true,
            dither: DitherMode::Auto,
            dither_cond: true,
            preserve_signed_zero: None,
            preserve_zero_in_lossy: false,
            categorical_values: empty_cat,
            valid_range: ValidRange::None,
            effort,
            num_threads: 0,
        }
    }
}

impl Default for EncodeConfig {
    fn default() -> (res: Self)
        ensures
            res.nodata == NodataValue::None,
            res.subchunk_shape.is_none(),
            res.max_subchunk_shape.is_none(),
            res.subchunk_target_elems == 16384,
            res.tolerance == Tolerance::Lossless,
            res.preserve_signed_zero.is_none(),
            res.valid_range == ValidRange::None,
            res.categorical_values@.len() == 0,
    {
        Self::with_effort(Effort::Default)
    }
}

enum AbsTolBoundary {
    IntStep(u64),
    FloatBits(u64),
}

fn validate_abs_tolerance_boundary(
    dtype: Dtype,
    max_error: f64,
) -> (res: Result<AbsTolBoundary, LpcodecError>)
    ensures
        !crate::quant::abs_tol_is_valid_f64_spec(max_error) ==> res.is_err(),
        crate::quant::abs_tol_is_valid_f64_spec(max_error) ==> res.is_ok(),
        match res {
            Ok(AbsTolBoundary::IntStep(step)) => {
                let clean_bits = vstd::float::FloatBitsProperties::to_bits_abs_spec(&max_error);
                crate::quant::abs_tol_is_valid_f64_spec(max_error)
                && !dtype.is_float_spec()
                && step == crate::quant::int_step_from_f64_bits_spec(clean_bits, dtype)
                && crate::quant::int_step_valid_for_dtype_spec(dtype, step)
                && 1u64 <= step && step <= dtype.width_mask_spec()
                && ((step / 2) as int) * (vstd::arithmetic::power2::pow2(1074nat) as int)
                    <= crate::quant::float_scaled_int_spec(Dtype::F64, clean_bits)
            }
            Ok(AbsTolBoundary::FloatBits(bits)) => {
                let clean_bits = vstd::float::FloatBitsProperties::to_bits_abs_spec(&max_error);
                crate::quant::abs_tol_is_valid_f64_spec(max_error)
                && dtype.is_float_spec()
                && bits == clean_bits
                && crate::quant::float_is_finite_spec(Dtype::F64, bits)
                && !crate::quant::float_sign_bit_spec(Dtype::F64, bits)
            }
            Err(_) => !crate::quant::abs_tol_is_valid_f64_spec(max_error),
        },
{
    let bits = crate::quant::f64_to_bits_exec(max_error);
    let abs_b = bits & 0x7FFF_FFFF_FFFF_FFFFu64;
    let neg = (bits >> 63) != 0;
    proof {
        assert((bits & 0x7FFF_FFFF_FFFF_FFFFu64)
            == (if bits >= 0x8000_0000_0000_0000u64 { sub(bits, 0x8000_0000_0000_0000u64) } else { bits })
            && ((bits >> 63u32) != 0u64) == (bits >= 0x8000_0000_0000_0000u64))
            by (bit_vector);
    }
    if abs_b >= 0x7FF0_0000_0000_0000u64 || (neg && abs_b != 0) {
        return Err(LpcodecError::InvalidConfig(
            "Tolerance::Absolute requires finite max_error >= 0",
        ));
    }
    if dtype.is_float() {
        proof {
            assert(abs_b < 0x7FF0_0000_0000_0000u64
                ==> ((abs_b >> 52u32) & 0x7FFu64) < 0x7FFu64
                    && (abs_b & (1u64 << 63u32)) == 0u64)
                by (bit_vector);
        }
        Ok(AbsTolBoundary::FloatBits(abs_b))
    } else {
        let step = crate::quant::int_step_from_f64_bits(abs_b, dtype);
        proof {
            crate::quant::lemma_int_step_from_f64_bits_sound(abs_b, dtype);
        }
        Ok(AbsTolBoundary::IntStep(step))
    }
}

/// Shape, byte-length, subchunk-shape, and axis-plan preconditions (independent of `tolerance`,
/// `valid_range`, and `categorical_values`) checked by `validate_shape_and_config_std`.
pub open spec fn valid_shape_and_order_spec(
    data: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    config: EncodeConfig,
) -> bool {
    let ndim = shape.len();
    let num_elems = crate::dtype::shape_prod_spec(shape, ndim as int);
    let bw = dtype.byte_width_spec() as nat;
    ndim <= 15
        && config.subchunk_target_elems >= 1
        && crate::quant::nodata_wf_rev0_spec(
            config.nodata,
            Rev0Dtype::from_base_dtype_spec(dtype),
        )
        && (forall|d: int| 0 <= d < ndim ==> #[trigger] shape[d] <= u32::MAX as usize)
        && data.len() == num_elems * bw
        && data.len() <= (usize::MAX / 16) as nat
        && match config.subchunk_shape {
            None => true,
            Some(sc) => sc@.len() == ndim
                && forall|d: int| 0 <= d < ndim ==> (
                    #[trigger] sc@[d] <= u32::MAX as usize
                    && (num_elems > 0 ==> sc@[d] >= 1)
                ),
        }
        && match config.max_subchunk_shape {
            None => true,
            Some(msc) => msc@.len() == ndim,
        }
        && match config.order_strategy {
            crate::order::OrderStrategy::Fixed(p) => p.wf(ndim),
            _ => true,
        }
}

/// Shape, byte-length, subchunk-shape, and axis-plan preconditions (independent of `tolerance`)
/// under which `encode_array` is guaranteed to succeed.
pub open spec fn valid_encode_input_shape_spec(
    data: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    config: EncodeConfig,
) -> bool {
    valid_shape_and_order_spec(data, dtype, shape, config)
        && matches!(config.valid_range, crate::rev0_prim::ValidRange::None)
        && config.categorical_values@.len() == 0
}

/// Open specification predicate characterizing every valid input across ALL tolerance modes
/// (`Lossless`, `LosslessUnsignedZero`, `Relative`, `RelativeUnsignedZero`, `Absolute`, `AbsAndRel`)
/// for which `encode_array` is **mathematically guaranteed to succeed (`res.is_ok()`)**.
pub open spec fn valid_encode_input(
    data: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    config: EncodeConfig,
) -> bool {
    valid_encode_input_shape_spec(data, dtype, shape, config)
        && crate::quant::signed_zero_config_wf_rev0_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.tolerance,
            config.preserve_signed_zero,
        )
        && match config.tolerance {
            Tolerance::Lossless => true,
            Tolerance::LosslessUnsignedZero => dtype.is_float_spec(),
            Tolerance::Relative { .. } | Tolerance::RelativeUnsignedZero { .. } => dtype.is_float_spec(),
            Tolerance::Absolute { max_error } => crate::quant::abs_tol_is_valid_f64_spec(max_error),
            Tolerance::AbsAndRel { max_abs_error, .. } => {
                dtype.is_float_spec() && crate::quant::abs_tol_is_valid_f64_spec(max_abs_error)
            }
        }
}

/// Open specification predicate characterizing every valid lossless input for which
/// `encode_array` is **mathematically guaranteed to succeed (`res.is_ok()`)** and satisfy
/// the tight `"LPCodecD"` sub-chunk-independent size bound `<= 11 + 7 * ndim + data.len()`
/// and bit-exact round-trip theorem.
pub open spec fn valid_lossless_encode_input(
    data: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    config: EncodeConfig,
) -> bool {
    matches!(config.tolerance, Tolerance::Lossless)
        && crate::quant::signed_zero_config_wf_rev0_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.tolerance,
            config.preserve_signed_zero,
        )
        && valid_encode_input_shape_spec(data, dtype, shape, config)
}

/// Encode an arbitrary ND C-contiguous little-endian array into a self-describing `"LPCodecD"` Revision-0 chunk.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(40))]
pub fn encode_array(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        valid_encode_input(data@, dtype, shape@, *config) ==> res.is_ok(),
        valid_lossless_encode_input(data@, dtype, shape@, *config) ==> res.is_ok(),
        config.subchunk_target_elems == 0 ==> res.is_err(),
        !crate::quant::nodata_wf_rev0_spec(
            config.nodata,
            Rev0Dtype::from_base_dtype_spec(dtype),
        ) ==> res.is_err(),
        !crate::quant::valid_range_wf_rev0_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.valid_range,
        ) ==> res.is_err(),
        !crate::quant::categorical_values_wf_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.categorical_values@,
        ) ==> res.is_err(),
        !crate::quant::signed_zero_config_wf_rev0_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.tolerance,
            config.preserve_signed_zero,
        ) ==> res.is_err(),
        (!dtype.is_float_spec()
            && matches!(
                config.tolerance,
                Tolerance::LosslessUnsignedZero
                    | Tolerance::Relative { .. }
                    | Tolerance::RelativeUnsignedZero { .. }
                    | Tolerance::AbsAndRel { .. }
            )) ==> res.is_err(),
        match res {
            Ok((encoded, stats)) => {
                let num_elems_nat = crate::dtype::shape_prod_spec(shape@, shape@.len() as int);
                num_elems_nat <= usize::MAX as nat
                && encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                && (num_elems_nat == 0 ==> stats.num_subchunks == 0)
                && (num_elems_nat > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems_nat)
            }
            Err(_) => true,
        },
        match config.tolerance {
            Tolerance::Lossless => match res {
                Ok((encoded, stats)) => {
                    crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                    && ({
                        let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
                        let bw = dtype.byte_width_spec() as int;
                        let nd = config.nodata.normalize_for_dtype_spec(dtype);
                        encoded@.len() <= 11 + 7 * shape@.len() + data@.len()
                        && (num_elems == 0 ==> stats.num_subchunks == 0)
                        && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                        && crate::decoder::spec_decode_array(encoded@, num_elems)
                            == Some((dtype, shape@, data@))
                        && (forall|max_elems: usize|
                            #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                            max_elems >= num_elems ==>
                                crate::decoder::spec_decode_array(encoded@, max_elems)
                                    == Some((dtype, shape@, data@)))
                        && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw)]
                            0 <= i < num_elems as int ==> ({
                                let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                crate::quant::cat_and_valid_range_elem_ok(
                                    dtype, nd, config.valid_range, config.categorical_values@, r0, r0,
                                )
                            }))
                    })
                }
                Err(_) => true,
            },
            Tolerance::LosslessUnsignedZero => match res {
                Ok((encoded, _stats)) => {
                    dtype.is_float_spec()
                    && crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                    && ({
                        let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
                        let bw = dtype.byte_width_spec() as int;
                        let nd = config.nodata.normalize_for_dtype_spec(dtype);
                        encoded@.len() <= 11 + 7 * shape@.len() + data@.len()
                        && match crate::decoder::spec_decode_array(encoded@, num_elems) {
                            Some((d_dt, d_sh, dec_bytes)) => {
                                d_dt == dtype
                                && d_sh == shape@
                                && dec_bytes.len() == data@.len()
                                && (forall|max_elems: usize|
                                    #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                    max_elems >= num_elems ==>
                                        crate::decoder::spec_decode_array(encoded@, max_elems)
                                            == Some((dtype, shape@, dec_bytes)))
                                && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                    0 <= i < num_elems as int ==> ({
                                        let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                        let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                        r1 == crate::quant::canonicalize_float_zero_safe_spec(
                                            dtype, nd, config.categorical_values@, false, r0,
                                        )
                                        && crate::quant::cat_and_valid_range_elem_ok(
                                            dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
                                        )
                                    }))
                            }
                            None => false,
                        }
                    })
                }
                Err(_) => true,
            },
            Tolerance::Relative { keepbits } => match res {
                Ok((encoded, stats)) => {
                    dtype.is_float_spec()
                    && crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                    && ({
                        let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
                        let bw = dtype.byte_width_spec() as int;
                        let nd = config.nodata.normalize_for_dtype_spec(dtype);
                        let unclamped = matches!(config.valid_range, ValidRange::None)
                            && config.categorical_values@.len() == 0;
                        let keep_eff_sz = !crate::quant::valid_range_forbids_neg_zero_spec(dtype, config.valid_range);
                        match crate::decoder::spec_decode_array(encoded@, num_elems) {
                            Some((d_dt, d_sh, dec_bytes)) => {
                                d_dt == dtype
                                && d_sh == shape@
                                && dec_bytes.len() == data@.len()
                                && (forall|max_elems: usize|
                                    #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                    max_elems >= num_elems ==>
                                        crate::decoder::spec_decode_array(encoded@, max_elems)
                                            == Some((dtype, shape@, dec_bytes)))
                                && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                    0 <= i < num_elems as int ==> ({
                                        let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                        let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                        crate::quant::float_rel_elem_ok(
                                            dtype,
                                            nd,
                                            crate::quant::canonicalize_float_zero_safe_spec(
                                                dtype, nd, config.categorical_values@, keep_eff_sz, r0,
                                            ),
                                            r1,
                                            keepbits,
                                        )
                                        && crate::quant::cat_and_valid_range_elem_ok(
                                            dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
                                        )
                                        && crate::quant::zero_and_sign_elem_ok(
                                            dtype,
                                            nd,
                                            config.valid_range,
                                            config.categorical_values@,
                                            config.preserve_zero_in_lossy,
                                            false,
                                            config.preserve_signed_zero == Some(true),
                                            r0,
                                            r1,
                                        )
                                    }))
                                && (unclamped ==> crate::dither::chunk_rel_dither_integrity_spec(
                                    data@, dec_bytes, dtype, nd, shape@, stats.subchunk_shape@,
                                    keepbits, true, config.dither, stats.dither_chunk_key,
                                ))
                            }
                            None => false,
                        }
                    })
                }
                Err(_) => true,
            },
            Tolerance::RelativeUnsignedZero { keepbits } => match res {
                Ok((encoded, stats)) => {
                    dtype.is_float_spec()
                    && crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                    && ({
                        let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
                        let bw = dtype.byte_width_spec() as int;
                        let nd = config.nodata.normalize_for_dtype_spec(dtype);
                        let unclamped = matches!(config.valid_range, ValidRange::None)
                            && config.categorical_values@.len() == 0;
                        match crate::decoder::spec_decode_array(encoded@, num_elems) {
                            Some((d_dt, d_sh, dec_bytes)) => {
                                d_dt == dtype
                                && d_sh == shape@
                                && dec_bytes.len() == data@.len()
                                && (forall|max_elems: usize|
                                    #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                    max_elems >= num_elems ==>
                                        crate::decoder::spec_decode_array(encoded@, max_elems)
                                            == Some((dtype, shape@, dec_bytes)))
                                && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                    0 <= i < num_elems as int ==> ({
                                        let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                        let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                        crate::quant::float_rel_elem_ok(
                                            dtype,
                                            nd,
                                            crate::quant::canonicalize_float_zero_safe_spec(
                                                dtype, nd, config.categorical_values@, false, r0,
                                            ),
                                            r1,
                                            keepbits,
                                        )
                                        && crate::quant::cat_and_valid_range_elem_ok(
                                            dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
                                        )
                                        && crate::quant::zero_and_sign_elem_ok(
                                            dtype,
                                            nd,
                                            config.valid_range,
                                            config.categorical_values@,
                                            config.preserve_zero_in_lossy,
                                            true,
                                            false,
                                            r0,
                                            r1,
                                        )
                                    }))
                                && (unclamped ==> crate::dither::chunk_rel_dither_integrity_spec(
                                    data@, dec_bytes, dtype, nd, shape@, stats.subchunk_shape@,
                                    keepbits, false, config.dither, stats.dither_chunk_key,
                                ))
                            }
                            None => false,
                        }
                    })
                }
                Err(_) => true,
            },
            Tolerance::Absolute { max_error } => {
                (!crate::quant::abs_tol_is_valid_f64_spec(max_error) ==> res.is_err())
                && match res {
                    Ok((encoded, stats)) => {
                        let clean_bits = vstd::float::FloatBitsProperties::to_bits_abs_spec(&max_error);
                        crate::quant::abs_tol_is_valid_f64_spec(max_error)
                        && crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                        && ({
                            let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
                            let bw = dtype.byte_width_spec() as int;
                            let nd = config.nodata.normalize_for_dtype_spec(dtype);
                            match crate::decoder::spec_decode_array(encoded@, num_elems) {
                                Some((d_dt, d_sh, dec_bytes)) => {
                                    d_dt == dtype
                                    && d_sh == shape@
                                    && dec_bytes.len() == data@.len()
                                    && (forall|max_elems: usize|
                                        #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                        max_elems >= num_elems ==>
                                            crate::decoder::spec_decode_array(encoded@, max_elems)
                                                == Some((dtype, shape@, dec_bytes)))
                                    && (matches!(config.valid_range, ValidRange::None) ==>
                                        crate::dither::chunk_abs_dither_integrity_spec(
                                            data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                            config.dither, config.preserve_signed_zero, stats.dither_chunk_key,
                                        ))
                                    && (if dtype.is_float_spec() {
                                        crate::quant::float_is_finite_spec(Dtype::F64, clean_bits)
                                        && !crate::quant::float_sign_bit_spec(Dtype::F64, clean_bits)
                                        && forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                            0 <= i < num_elems as int ==> ({
                                                let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                                let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                                crate::quant::float_abs_elem_ok(dtype, nd, r0, r1, clean_bits)
                                                && crate::quant::cat_and_valid_range_elem_ok(
                                                    dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
                                                )
                                                && crate::quant::zero_and_sign_elem_ok(
                                                    dtype,
                                                    nd,
                                                    config.valid_range,
                                                    config.categorical_values@,
                                                    config.preserve_zero_in_lossy,
                                                    config.preserve_signed_zero == Some(false),
                                                    config.preserve_signed_zero == Some(true),
                                                    r0,
                                                    r1,
                                                )
                                            })
                                    } else {
                                        let step = crate::quant::int_step_from_f64_bits_spec(clean_bits, dtype);
                                        crate::quant::int_step_valid_for_dtype_spec(dtype, step)
                                        && 1u64 <= step && step <= dtype.width_mask_spec()
                                        && ((step / 2) as int) * (vstd::arithmetic::power2::pow2(1074nat) as int)
                                            <= crate::quant::float_scaled_int_spec(Dtype::F64, clean_bits)
                                        && forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                            0 <= i < num_elems as int ==> ({
                                                let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                                let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                                crate::quant::int_abs_elem_ok(dtype, nd, r0, r1, step)
                                                && crate::quant::cat_and_valid_range_elem_ok(
                                                    dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
                                                )
                                                && ((config.preserve_zero_in_lossy
                                                    && !nd.is_nodata_raw_spec(dtype, r0)
                                                    && r0 == 0u64) ==> r1 == 0u64)
                                            })
                                    })
                                }
                                None => false,
                            }
                        })
                    }
                    Err(_) => true,
                }
            },
            Tolerance::AbsAndRel {
                max_abs_error,
                keepbits,
            } => {
                ((!dtype.is_float_spec() || !crate::quant::abs_tol_is_valid_f64_spec(max_abs_error))
                    ==> res.is_err())
                && match res {
                    Ok((encoded, stats)) => {
                        let clean_bits = vstd::float::FloatBitsProperties::to_bits_abs_spec(&max_abs_error);
                        dtype.is_float_spec()
                        && crate::quant::abs_tol_is_valid_f64_spec(max_abs_error)
                        && crate::quant::float_is_finite_spec(Dtype::F64, clean_bits)
                        && !crate::quant::float_sign_bit_spec(Dtype::F64, clean_bits)
                        && crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                        && ({
                            let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
                            let bw = dtype.byte_width_spec() as int;
                            let nd = config.nodata.normalize_for_dtype_spec(dtype);
                            let keep_sz: bool = match config.preserve_signed_zero {
                                Some(b) => b,
                                None => true,
                            };
                            let keep_eff_sz = keep_sz
                                && !crate::quant::valid_range_forbids_neg_zero_spec(dtype, config.valid_range);
                            match crate::decoder::spec_decode_array(encoded@, num_elems) {
                                Some((d_dt, d_sh, dec_bytes)) => {
                                    d_dt == dtype
                                    && d_sh == shape@
                                    && dec_bytes.len() == data@.len()
                                    && (forall|max_elems: usize|
                                        #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                        max_elems >= num_elems ==>
                                            crate::decoder::spec_decode_array(encoded@, max_elems)
                                                == Some((dtype, shape@, dec_bytes)))
                                    && ((clean_bits > 0u64 && matches!(config.valid_range, ValidRange::None))
                                        ==> crate::dither::chunk_abs_dither_integrity_spec(
                                            data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                            config.dither, config.preserve_signed_zero, stats.dither_chunk_key,
                                        ))
                                    && forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                        0 <= i < num_elems as int ==> ({
                                            let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                            let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                            (crate::quant::float_abs_elem_ok(dtype, nd, r0, r1, clean_bits)
                                                || crate::quant::float_rel_elem_ok(
                                                    dtype,
                                                    nd,
                                                    crate::quant::canonicalize_float_zero_safe_spec(
                                                        dtype, nd, config.categorical_values@, keep_eff_sz, r0,
                                                    ),
                                                    r1,
                                                    keepbits,
                                                ))
                                            && crate::quant::cat_and_valid_range_elem_ok(
                                                dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
                                            )
                                            && crate::quant::zero_and_sign_elem_ok(
                                                dtype,
                                                nd,
                                                config.valid_range,
                                                config.categorical_values@,
                                                config.preserve_zero_in_lossy,
                                                config.preserve_signed_zero == Some(false),
                                                config.preserve_signed_zero == Some(true),
                                                r0,
                                                r1,
                                            )
                                        })
                                }
                                None => false,
                            }
                        })
                    }
                    Err(_) => true,
                }
            },
        },
{
    match config.tolerance {
        Tolerance::Lossless => crate::rev0_encode::encode_array_lossless_rev0(
            data, dtype, shape, config, None,
        ),
        Tolerance::LosslessUnsignedZero => crate::rev0_encode::encode_array_lossless_uz_rev0(
            data, dtype, shape, config, None,
        ),
        Tolerance::Relative { keepbits } => crate::rev0_encode::encode_array_relative_rev0(
            data, dtype, shape, config, keepbits, true, None,
        ),
        Tolerance::RelativeUnsignedZero { keepbits } => {
            crate::rev0_encode::encode_array_relative_rev0(
                data, dtype, shape, config, keepbits, false, None,
            )
        }
        Tolerance::Absolute { max_error } => {
            let b = validate_abs_tolerance_boundary(dtype, max_error)?;
            match b {
                AbsTolBoundary::IntStep(step) => crate::rev0_encode::encode_array_int_abs_rev0(
                    data, dtype, shape, config, step, None,
                ),
                AbsTolBoundary::FloatBits(bits) => crate::rev0_encode::encode_array_float_abs_rev0(
                    data, dtype, shape, config, bits, None,
                ),
            }
        }
        Tolerance::AbsAndRel {
            max_abs_error,
            keepbits,
        } => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidConfig(
                    "Tolerance::AbsAndRel requires a floating-point dtype",
                ));
            }
            let b = validate_abs_tolerance_boundary(dtype, max_abs_error)?;
            let AbsTolBoundary::FloatBits(bits) = b else {
                unreachable!()
            };
            if bits == 0 {
                let keep_sz: bool = match config.preserve_signed_zero {
                    Some(v) => v,
                    None => true,
                };
                crate::rev0_encode::encode_array_relative_rev0(
                    data, dtype, shape, config, keepbits, keep_sz, None,
                )
            } else {
                crate::rev0_encode::encode_array_float_abs_and_rel_rev0(
                    data, dtype, shape, config, bits, keepbits, None,
                )
            }
        }
    }
}

/// **PUBLIC END-TO-END DEDUCTIVE ROUND-TRIP THEOREM**:
/// Composes `encode_array`'s postcondition with `decode_array`'s two-sided soundness + completeness:
/// any chunk produced by lossless `encode_array` decodes via `decode_array` without error
/// (`dec_res.is_ok()`) to the exact original `(dtype, shape, data)` bit-for-bit.
pub proof fn lemma_encode_decode_lossless_roundtrip(
    encoded: Seq<u8>,
    dec_res: Result<DecodedArray, LpcodecError>,
    dtype: Dtype,
    shape: Seq<usize>,
    data: Seq<u8>,
    num_elems: usize,
    max_elements: usize,
)
    requires
        max_elements >= num_elems,
        crate::decoder::spec_decode_array(encoded, num_elems) == Some((dtype, shape, data)),
        match dec_res {
            Ok(arr) => crate::decoder::spec_decode_array(encoded, max_elements)
                == Some((arr.dtype, arr.shape@, arr.data@)),
            Err(_) => crate::decoder::spec_decode_array(encoded, max_elements).is_none(),
        },
    ensures
        dec_res.is_ok(),
        dec_res.unwrap().dtype == dtype,
        dec_res.unwrap().shape@ == shape,
        dec_res.unwrap().data@ == data,
{
    crate::decoder::lemma_spec_decode_array_max_elems_monotone(encoded, num_elems, max_elements);
}

/// Verified end-to-end `exec` composition of `encode_array` followed by `decode_array`.
pub fn encode_then_decode_lossless_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    max_elements: usize,
) -> (res: Result<(Vec<u8>, DecodedArray), LpcodecError>)
    ensures
        (valid_lossless_encode_input(data@, dtype, shape@, *config)
            && crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= max_elements as nat)
            ==> res.is_ok(),
        match res {
            Ok((encoded, dec)) => {
                matches!(config.tolerance, Tolerance::Lossless)
                && encoded@.len() <= 11 + 7 * shape@.len() + data@.len()
                && dec.dtype == dtype
                && dec.shape@ == shape@
                && dec.data@ == data@
            }
            Err(_) => true,
        },
{
    if !matches!(config.tolerance, Tolerance::Lossless) {
        return Err(LpcodecError::InvalidConfig(
            "encode_then_decode_lossless_verified requires Tolerance::Lossless",
        ));
    }
    if shape.len() > 15 {
        return Err(LpcodecError::InvalidConfig("ndim exceeds 15"));
    }
    let mut d: usize = 0;
    while d < shape.len()
        invariant
            0 <= d <= shape@.len(),
            forall|k: int| 0 <= k < d ==> #[trigger] shape@[k] <= u32::MAX as usize,
        decreases shape@.len() - d,
    {
        if shape[d] > u32::MAX as usize {
            return Err(LpcodecError::InvalidConfig("dimension exceeds u32::MAX"));
        }
        d += 1;
    }
    let num_elems = crate::dtype::checked_num_elements(shape)?;
    if num_elems > max_elements {
        return Err(LpcodecError::ElementLimitExceeded {
            requested: num_elems,
            limit: max_elements,
        });
    }
    let (encoded, _stats) = encode_array(data, dtype, shape, config)?;
    let dec_res = decode_array(encoded.as_slice(), max_elements);
    proof {
        lemma_encode_decode_lossless_roundtrip(
            encoded@, dec_res, dtype, shape@, data@, num_elems, max_elements,
        );
    }
    Ok((encoded, dec_res.unwrap()))
}

/// Encode an ND C-contiguous little-endian array using an explicit per-subchunk
/// [`SubchunkDither`] replay plan.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(40))]
pub fn encode_array_with_subchunk_dither(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    subchunk_dither: &[SubchunkDither],
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        config.subchunk_target_elems == 0 ==> res.is_err(),
        !crate::quant::nodata_wf_rev0_spec(
            config.nodata,
            Rev0Dtype::from_base_dtype_spec(dtype),
        ) ==> res.is_err(),
        !crate::quant::valid_range_wf_rev0_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.valid_range,
        ) ==> res.is_err(),
        !crate::quant::categorical_values_wf_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.categorical_values@,
        ) ==> res.is_err(),
        !crate::quant::signed_zero_config_wf_rev0_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.tolerance,
            config.preserve_signed_zero,
        ) ==> res.is_err(),
        !crate::quant::tolerance_scalar_wf_rev0_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.tolerance,
        ) ==> res.is_err(),
        match config.tolerance {
            Tolerance::Lossless => match res {
                Ok((encoded, stats)) => {
                    let num_elems_nat = crate::dtype::shape_prod_spec(shape@, shape@.len() as int);
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    num_elems_nat <= usize::MAX as nat
                    && subchunk_dither@.len() == stats.num_subchunks
                    && crate::decoder::spec_decode_array(encoded@, num_elems_nat as usize)
                        == Some((dtype, shape@, data@))
                    && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw)]
                        0 <= i < num_elems_nat as int ==> ({
                            let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                            crate::quant::cat_and_valid_range_elem_ok(
                                dtype, nd, config.valid_range, config.categorical_values@, r0, r0,
                            )
                        }))
                }
                Err(_) => true,
            },
            Tolerance::LosslessUnsignedZero => match res {
                Ok((encoded, stats)) => {
                    dtype.is_float_spec()
                    && subchunk_dither@.len() == stats.num_subchunks
                    && crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                    && ({
                        let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
                        let bw = dtype.byte_width_spec() as int;
                        let nd = config.nodata.normalize_for_dtype_spec(dtype);
                        match crate::decoder::spec_decode_array(encoded@, num_elems) {
                            Some((d_dt, d_sh, dec_bytes)) => {
                                d_dt == dtype
                                && d_sh == shape@
                                && dec_bytes.len() == data@.len()
                                && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                    0 <= i < num_elems as int ==> ({
                                        let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                        let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                        r1 == crate::quant::canonicalize_float_zero_safe_spec(
                                            dtype, nd, config.categorical_values@, false, r0,
                                        )
                                        && crate::quant::cat_and_valid_range_elem_ok(
                                            dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
                                        )
                                    }))
                            }
                            None => false,
                        }
                    })
                }
                Err(_) => true,
            },
            Tolerance::Relative { keepbits } => match res {
                Ok((encoded, stats)) => {
                    let keep_eff_sz = !crate::quant::valid_range_forbids_neg_zero_spec(dtype, config.valid_range);
                    dtype.is_float_spec()
                    && subchunk_dither@.len() == stats.num_subchunks
                    && crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                    && ({
                        let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
                        let bw = dtype.byte_width_spec() as int;
                        let nd = config.nodata.normalize_for_dtype_spec(dtype);
                        match crate::decoder::spec_decode_array(encoded@, num_elems) {
                            Some((d_dt, d_sh, dec_bytes)) => {
                                d_dt == dtype
                                && d_sh == shape@
                                && dec_bytes.len() == data@.len()
                                && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                    0 <= i < num_elems as int ==> ({
                                        let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                        let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                        crate::quant::float_rel_elem_ok(
                                            dtype,
                                            nd,
                                            crate::quant::canonicalize_float_zero_safe_spec(
                                                dtype, nd, config.categorical_values@, keep_eff_sz, r0,
                                            ),
                                            r1,
                                            keepbits,
                                        )
                                        && crate::quant::cat_and_valid_range_elem_ok(
                                            dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
                                        )
                                        && crate::quant::zero_and_sign_elem_ok(
                                            dtype,
                                            nd,
                                            config.valid_range,
                                            config.categorical_values@,
                                            config.preserve_zero_in_lossy,
                                            false,
                                            config.preserve_signed_zero == Some(true),
                                            r0,
                                            r1,
                                        )
                                    }))
                            }
                            None => false,
                        }
                    })
                }
                Err(_) => true,
            },
            Tolerance::RelativeUnsignedZero { keepbits } => match res {
                Ok((encoded, stats)) => {
                    dtype.is_float_spec()
                    && subchunk_dither@.len() == stats.num_subchunks
                    && crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                    && ({
                        let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
                        let bw = dtype.byte_width_spec() as int;
                        let nd = config.nodata.normalize_for_dtype_spec(dtype);
                        match crate::decoder::spec_decode_array(encoded@, num_elems) {
                            Some((d_dt, d_sh, dec_bytes)) => {
                                d_dt == dtype
                                && d_sh == shape@
                                && dec_bytes.len() == data@.len()
                                && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                    0 <= i < num_elems as int ==> ({
                                        let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                        let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                        crate::quant::float_rel_elem_ok(
                                            dtype,
                                            nd,
                                            crate::quant::canonicalize_float_zero_safe_spec(
                                                dtype, nd, config.categorical_values@, false, r0,
                                            ),
                                            r1,
                                            keepbits,
                                        )
                                        && crate::quant::cat_and_valid_range_elem_ok(
                                            dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
                                        )
                                        && crate::quant::zero_and_sign_elem_ok(
                                            dtype,
                                            nd,
                                            config.valid_range,
                                            config.categorical_values@,
                                            config.preserve_zero_in_lossy,
                                            true,
                                            false,
                                            r0,
                                            r1,
                                        )
                                    }))
                            }
                            None => false,
                        }
                    })
                }
                Err(_) => true,
            },
            Tolerance::Absolute { max_error } => {
                (!crate::quant::abs_tol_is_valid_f64_spec(max_error) ==> res.is_err())
                && match res {
                    Ok((encoded, stats)) => {
                        let clean_bits = vstd::float::FloatBitsProperties::to_bits_abs_spec(&max_error);
                        crate::quant::abs_tol_is_valid_f64_spec(max_error)
                        && subchunk_dither@.len() == stats.num_subchunks
                        && crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                        && ({
                            let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
                            let bw = dtype.byte_width_spec() as int;
                            let nd = config.nodata.normalize_for_dtype_spec(dtype);
                            match crate::decoder::spec_decode_array(encoded@, num_elems) {
                                Some((d_dt, d_sh, dec_bytes)) => {
                                    d_dt == dtype
                                    && d_sh == shape@
                                    && dec_bytes.len() == data@.len()
                                    && (if dtype.is_float_spec() {
                                        crate::quant::float_is_finite_spec(Dtype::F64, clean_bits)
                                        && !crate::quant::float_sign_bit_spec(Dtype::F64, clean_bits)
                                        && forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                            0 <= i < num_elems as int ==> ({
                                                let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                                let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                                crate::quant::float_abs_elem_ok(dtype, nd, r0, r1, clean_bits)
                                                && crate::quant::cat_and_valid_range_elem_ok(
                                                    dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
                                                )
                                                && crate::quant::zero_and_sign_elem_ok(
                                                    dtype,
                                                    nd,
                                                    config.valid_range,
                                                    config.categorical_values@,
                                                    config.preserve_zero_in_lossy,
                                                    config.preserve_signed_zero == Some(false),
                                                    config.preserve_signed_zero == Some(true),
                                                    r0,
                                                    r1,
                                                )
                                            })
                                    } else {
                                        let step = crate::quant::int_step_from_f64_bits_spec(clean_bits, dtype);
                                        crate::quant::int_step_valid_for_dtype_spec(dtype, step)
                                        && 1u64 <= step && step <= dtype.width_mask_spec()
                                        && ((step / 2) as int) * (vstd::arithmetic::power2::pow2(1074nat) as int)
                                            <= crate::quant::float_scaled_int_spec(Dtype::F64, clean_bits)
                                        && forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                            0 <= i < num_elems as int ==> ({
                                                let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                                let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                                crate::quant::int_abs_elem_ok(dtype, nd, r0, r1, step)
                                                && crate::quant::cat_and_valid_range_elem_ok(
                                                    dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
                                                )
                                                && ((config.preserve_zero_in_lossy
                                                    && !nd.is_nodata_raw_spec(dtype, r0)
                                                    && r0 == 0u64) ==> r1 == 0u64)
                                            })
                                    })
                                }
                                None => false,
                            }
                        })
                    }
                    Err(_) => true,
                }
            },
            Tolerance::AbsAndRel {
                max_abs_error,
                keepbits,
            } => {
                ((!dtype.is_float_spec() || !crate::quant::abs_tol_is_valid_f64_spec(max_abs_error))
                    ==> res.is_err())
                && match res {
                    Ok((encoded, stats)) => {
                        let clean_bits = vstd::float::FloatBitsProperties::to_bits_abs_spec(&max_abs_error);
                        dtype.is_float_spec()
                        && crate::quant::abs_tol_is_valid_f64_spec(max_abs_error)
                        && subchunk_dither@.len() == stats.num_subchunks
                        && crate::quant::float_is_finite_spec(Dtype::F64, clean_bits)
                        && !crate::quant::float_sign_bit_spec(Dtype::F64, clean_bits)
                        && crate::dtype::shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                        && ({
                            let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
                            let bw = dtype.byte_width_spec() as int;
                            let nd = config.nodata.normalize_for_dtype_spec(dtype);
                            let keep_sz: bool = match config.preserve_signed_zero {
                                Some(b) => b,
                                None => true,
                            };
                            let keep_eff_sz = keep_sz
                                && !crate::quant::valid_range_forbids_neg_zero_spec(dtype, config.valid_range);
                            match crate::decoder::spec_decode_array(encoded@, num_elems) {
                                Some((d_dt, d_sh, dec_bytes)) => {
                                    d_dt == dtype
                                    && d_sh == shape@
                                    && dec_bytes.len() == data@.len()
                                    && forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                        0 <= i < num_elems as int ==> ({
                                            let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                            let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                            (crate::quant::float_abs_elem_ok(dtype, nd, r0, r1, clean_bits)
                                                || crate::quant::float_rel_elem_ok(
                                                    dtype,
                                                    nd,
                                                    crate::quant::canonicalize_float_zero_safe_spec(
                                                        dtype, nd, config.categorical_values@, keep_eff_sz, r0,
                                                    ),
                                                    r1,
                                                    keepbits,
                                                ))
                                            && crate::quant::cat_and_valid_range_elem_ok(
                                                dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
                                            )
                                            && crate::quant::zero_and_sign_elem_ok(
                                                dtype,
                                                nd,
                                                config.valid_range,
                                                config.categorical_values@,
                                                config.preserve_zero_in_lossy,
                                                config.preserve_signed_zero == Some(false),
                                                config.preserve_signed_zero == Some(true),
                                                r0,
                                                r1,
                                            )
                                        })
                                }
                                None => false,
                            }
                        })
                    }
                    Err(_) => true,
                }
            },
        },
{
    match config.tolerance {
        Tolerance::Lossless => crate::rev0_encode::encode_array_lossless_rev0(
            data, dtype, shape, config, Some(subchunk_dither),
        ),
        Tolerance::LosslessUnsignedZero => crate::rev0_encode::encode_array_lossless_uz_rev0(
            data, dtype, shape, config, Some(subchunk_dither),
        ),
        Tolerance::Relative { keepbits } => crate::rev0_encode::encode_array_relative_rev0(
            data, dtype, shape, config, keepbits, true, Some(subchunk_dither),
        ),
        Tolerance::RelativeUnsignedZero { keepbits } => {
            crate::rev0_encode::encode_array_relative_rev0(
                data, dtype, shape, config, keepbits, false, Some(subchunk_dither),
            )
        }
        Tolerance::Absolute { max_error } => {
            let b = validate_abs_tolerance_boundary(dtype, max_error)?;
            match b {
                AbsTolBoundary::IntStep(step) => crate::rev0_encode::encode_array_int_abs_rev0(
                    data, dtype, shape, config, step, Some(subchunk_dither),
                ),
                AbsTolBoundary::FloatBits(bits) => crate::rev0_encode::encode_array_float_abs_rev0(
                    data, dtype, shape, config, bits, Some(subchunk_dither),
                ),
            }
        }
        Tolerance::AbsAndRel {
            max_abs_error,
            keepbits,
        } => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidConfig(
                    "Tolerance::AbsAndRel requires a floating-point dtype",
                ));
            }
            let b = validate_abs_tolerance_boundary(dtype, max_abs_error)?;
            let AbsTolBoundary::FloatBits(bits) = b else {
                unreachable!()
            };
            if bits == 0 {
                let keep_sz: bool = match config.preserve_signed_zero {
                    Some(v) => v,
                    None => true,
                };
                crate::rev0_encode::encode_array_relative_rev0(
                    data, dtype, shape, config, keepbits, keep_sz, Some(subchunk_dither),
                )
            } else {
                crate::rev0_encode::encode_array_float_abs_and_rel_rev0(
                    data, dtype, shape, config, bits, keepbits, Some(subchunk_dither),
                )
            }
        }
    }
}

/// Open specification predicate characterizing inputs on which [`reencode_preserving_dither`]
/// is deductively guaranteed to succeed (`res.is_ok()`) — including arbitrary changes in
/// `config.subchunk_shape` and `config.order_strategy`!
pub open spec fn valid_reencode_input(
    encoded: Seq<u8>,
    max_elements: usize,
    config: EncodeConfig,
) -> bool {
    matches!(config.tolerance, Tolerance::Lossless)
        && config.subchunk_target_elems >= 1
        && matches!(config.valid_range, ValidRange::None)
        && match crate::decoder::spec_decode_array(encoded, max_elements) {
            Some((dtype, shape_seq, orig_bytes)) => {
                let num_elems = crate::dtype::shape_prod_spec(shape_seq, shape_seq.len() as int);
                orig_bytes.len() <= (usize::MAX / 16) as nat
                    && crate::quant::nodata_wf_rev0_spec(
                        config.nodata,
                        Rev0Dtype::from_base_dtype_spec(dtype),
                    )
                    && crate::quant::signed_zero_config_wf_rev0_spec(
                        Rev0Dtype::from_base_dtype_spec(dtype),
                        config.tolerance,
                        config.preserve_signed_zero,
                    )
                    && (match config.subchunk_shape {
                        None => true,
                        Some(sc) => sc@.len() == shape_seq.len()
                            && forall|d: int| 0 <= d < shape_seq.len() ==> (
                                #[trigger] sc@[d] <= u32::MAX as usize
                                && (num_elems > 0 ==> sc@[d] >= 1)
                            ),
                    })
                    && (match config.max_subchunk_shape {
                        None => true,
                        Some(msc) => msc@.len() == shape_seq.len(),
                    })
                    && config.categorical_values@.len() == 0
                    && match config.order_strategy {
                        OrderStrategy::Fixed(p) => p.wf(shape_seq.len()),
                        _ => true,
                    }
            }
            None => false,
        }
}

/// Re-encode a valid `"LPCodecD"` Revision-0 chunk (including **arbitrary changes in
/// `subchunk_shape` and `order_strategy`** across dithered, heteroscedastic, `SmoothKnot`,
/// `ExactSlices`, `FloatShotCompand`, `ValidRange`, `1..=64`-bit packed `IntBits`/`UintBits`,
/// and lossless streams!) with deductively verified **zero additional quantization error**.
pub fn reencode_preserving_dither(
    encoded: &[u8],
    max_elements: usize,
    config: &EncodeConfig,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        valid_reencode_input(encoded@, max_elements, *config) ==> res.is_ok(),
        match res {
            Ok((reencoded, _stats)) => {
                if crate::decoder::spec_decode_array(encoded@, max_elements).is_some() {
                    let (dtype, shape_seq, orig_bytes) =
                        crate::decoder::spec_decode_array(encoded@, max_elements).unwrap();
                    let num_elems_nat = crate::dtype::shape_prod_spec(shape_seq, shape_seq.len() as int);
                    num_elems_nat <= usize::MAX as nat
                    && crate::decoder::spec_decode_array(reencoded@, num_elems_nat as usize)
                        == Some((dtype, shape_seq, orig_bytes))
                    && (forall|lim: usize|
                        #![trigger crate::decoder::spec_decode_array(reencoded@, lim)]
                        lim >= (num_elems_nat as usize) ==>
                            crate::decoder::spec_decode_array(reencoded@, lim)
                                == Some((dtype, shape_seq, orig_bytes)))
                } else {
                    match crate::rev0_decoder::spec_decode_array_rev0(encoded@, max_elements) {
                        Some((rdt, shape_seq, orig_bytes)) => {
                            let num_elems_nat = crate::rev0_framing::rev0_shape_prod_spec(
                                shape_seq, shape_seq.len() as int,
                            );
                            num_elems_nat <= usize::MAX as nat
                            && crate::rev0_decoder::spec_decode_array_rev0(reencoded@, num_elems_nat as usize)
                                == Some((rdt, shape_seq, orig_bytes))
                        }
                        None => false,
                    }
                }
            }
            Err(_) => true,
        },
{
    crate::rev0_encode::reencode_preserving_dither_rev0(encoded, max_elements, config)
}

/// Open specification predicate characterizing valid NumPy-broadcastable heteroscedastic `max_error`
/// map inputs for [`encode_array_heteroscedastic`].
pub open spec fn valid_heteroscedastic_encode_input(
    data: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    config: EncodeConfig,
    map_f64_le: Seq<u8>,
    map_shape: Seq<usize>,
) -> bool {
    let ndim = shape.len();
    let num_elems = crate::dtype::shape_prod_spec(shape, ndim as int);
    let map_elems = crate::dtype::shape_prod_spec(map_shape, map_shape.len() as int);
    let bw = dtype.byte_width_spec() as int;
    let nd = config.nodata.normalize_for_dtype_spec(dtype);
    valid_encode_input_shape_spec(data, dtype, shape, config)
        && crate::quant::hetero_tolerance_wf_spec(dtype, config.tolerance, config.preserve_signed_zero)
        && crate::tile_proof::broadcast_shape_compatible_spec(map_shape, shape)
        && map_elems <= (usize::MAX / 8) as nat
        && map_f64_le.len() == map_elems * 8
        && forall|g: int|
            #![trigger crate::dtype::le_bytes_to_u64_spec(data, dtype, g * bw)]
            0 <= g < num_elems as int ==> (
                crate::quant::raw_elem_needs_abs_tol_spec(
                    dtype,
                    nd,
                    crate::dtype::le_bytes_to_u64_spec(data, dtype, g * bw),
                ) ==> crate::quant::f64_bits_nonneg_finite_spec(
                    crate::dtype::le_bytes_to_u64_spec(
                        map_f64_le,
                        Dtype::F64,
                        (crate::tile_proof::broadcast_flat_idx_spec(map_shape, shape, g as nat) as int) * 8,
                    ),
                )
            )
}

/// Open specification predicate characterizing valid NumPy-broadcastable heteroscedastic
/// `(sigma_f64_le, sigma_shape, step_over_sigma)` inputs for [`encode_array_noise_sigma_map`].
pub open spec fn valid_noise_sigma_map_encode_input(
    data: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    config: EncodeConfig,
    sigma_f64_le: Seq<u8>,
    sigma_shape: Seq<usize>,
    step_over_sigma: f64,
) -> bool {
    let ndim = shape.len();
    let num_elems = crate::dtype::shape_prod_spec(shape, ndim as int);
    let map_elems = crate::dtype::shape_prod_spec(sigma_shape, sigma_shape.len() as int);
    let bw = dtype.byte_width_spec() as int;
    let nd = config.nodata.normalize_for_dtype_spec(dtype);
    valid_encode_input_shape_spec(data, dtype, shape, config)
        && crate::quant::hetero_tolerance_wf_spec(dtype, config.tolerance, config.preserve_signed_zero)
        && crate::quant::abs_tol_is_valid_f64_spec(step_over_sigma)
        && crate::tile_proof::broadcast_shape_compatible_spec(sigma_shape, shape)
        && map_elems <= ((isize::MAX as usize) / 8) as nat
        && sigma_f64_le.len() == map_elems * 8
        && forall|g: int|
            #![trigger crate::dtype::le_bytes_to_u64_spec(data, dtype, g * bw)]
            0 <= g < num_elems as int ==> (
                crate::quant::raw_elem_needs_abs_tol_spec(
                    dtype,
                    nd,
                    crate::dtype::le_bytes_to_u64_spec(data, dtype, g * bw),
                ) ==> crate::quant::f64_bits_nonneg_finite_spec(
                    crate::dtype::le_bytes_to_u64_spec(
                        sigma_f64_le,
                        Dtype::F64,
                        (crate::tile_proof::broadcast_flat_idx_spec(sigma_shape, shape, g as nat) as int) * 8,
                    ),
                )
            )
}

/// Encode an ND C-contiguous little-endian array into `"LPCodecD"` Revision-0 with a
/// NumPy-broadcastable heteroscedastic `max_error` map (`map_f64_le` of shape `map_shape`).
pub fn encode_array_heteroscedastic(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    map_f64_le: &[u8],
    map_shape: &[usize],
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        valid_heteroscedastic_encode_input(
            data@, dtype, shape@, *config, map_f64_le@, map_shape@,
        ) ==> res.is_ok(),
        !crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@) ==> res.is_err(),
        !crate::quant::hetero_tolerance_wf_spec(dtype, config.tolerance, config.preserve_signed_zero)
            ==> res.is_err(),
        config.subchunk_target_elems == 0 ==> res.is_err(),
        !crate::quant::nodata_wf_rev0_spec(
            config.nodata,
            Rev0Dtype::from_base_dtype_spec(dtype),
        ) ==> res.is_err(),
        !crate::quant::valid_range_wf_rev0_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.valid_range,
        ) ==> res.is_err(),
        !crate::quant::categorical_values_wf_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.categorical_values@,
        ) ==> res.is_err(),
        match res {
            Ok((encoded, stats)) => {
                let num_elems_nat = crate::dtype::shape_prod_spec(shape@, shape@.len() as int);
                let map_elems_nat = crate::dtype::shape_prod_spec(map_shape@, map_shape@.len() as int);
                let unclamped = matches!(config.valid_range, ValidRange::None)
                    && config.categorical_values@.len() == 0;
                crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@)
                && num_elems_nat <= usize::MAX as nat
                && map_elems_nat <= (usize::MAX / 8) as nat
                && map_f64_le@.len() == map_elems_nat * 8
                && ({
                    let num_elems = num_elems_nat as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    crate::decoder::spec_decode_array(encoded@, max_elems)
                                        == Some((dtype, shape@, dec_bytes)))
                            && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> ({
                                    let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                    let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                    let bi = crate::tile_proof::broadcast_flat_idx_spec(map_shape@, shape@, i as nat) as int;
                                    crate::quant::hetero_abs_elem_ok(
                                        dtype,
                                        nd,
                                        r0,
                                        r1,
                                        crate::dtype::le_bytes_to_u64_spec(map_f64_le@, Dtype::F64, bi * 8),
                                    )
                                    && crate::quant::cat_and_valid_range_elem_ok(
                                        dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
                                    )
                                    && crate::quant::zero_and_sign_elem_ok(
                                        dtype,
                                        nd,
                                        config.valid_range,
                                        config.categorical_values@,
                                        config.preserve_zero_in_lossy,
                                        crate::quant::hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero) == Some(false),
                                        crate::quant::hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero) == Some(true),
                                        r0,
                                        r1,
                                    )
                                    && ((!dtype.is_float_spec()
                                        && config.preserve_zero_in_lossy
                                        && !nd.is_nodata_raw_spec(dtype, r0)
                                        && r0 == 0u64) ==> r1 == 0u64)
                                }))
                            && (matches!(config.valid_range, ValidRange::None) ==> crate::dither::chunk_abs_dither_integrity_spec(
                                data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                config.dither,
                                crate::quant::hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero),
                                stats.dither_chunk_key,
                            ))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    encode_array_heteroscedastic_with_policy(
        data,
        dtype,
        shape,
        config,
        map_f64_le,
        map_shape,
        InvalidMapEntryPolicy::Error,
    )
}

/// Encode an ND C-contiguous little-endian array with a broadcastable `max_error` map and an
/// explicit [`InvalidMapEntryPolicy`] (`Error` vs. `Lossless` on `NaN`/`< 0` entries at valid elements).
pub fn encode_array_heteroscedastic_with_policy(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    map_f64_le: &[u8],
    map_shape: &[usize],
    policy: InvalidMapEntryPolicy,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        valid_heteroscedastic_encode_input(
            data@, dtype, shape@, *config, map_f64_le@, map_shape@,
        ) ==> res.is_ok(),
        (matches!(policy, InvalidMapEntryPolicy::Lossless)
            && crate::quant::hetero_tolerance_wf_spec(dtype, config.tolerance, config.preserve_signed_zero)
            && valid_encode_input_shape_spec(data@, dtype, shape@, *config)
            && crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@)
            && crate::dtype::shape_prod_spec(map_shape@, map_shape@.len() as int) <= (usize::MAX / 8) as nat
            && map_f64_le@.len() == crate::dtype::shape_prod_spec(map_shape@, map_shape@.len() as int) * 8) ==> res.is_ok(),
        !crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@) ==> res.is_err(),
        !crate::quant::hetero_tolerance_wf_spec(dtype, config.tolerance, config.preserve_signed_zero)
            ==> res.is_err(),
        config.subchunk_target_elems == 0 ==> res.is_err(),
        !crate::quant::nodata_wf_rev0_spec(
            config.nodata,
            Rev0Dtype::from_base_dtype_spec(dtype),
        ) ==> res.is_err(),
        !crate::quant::valid_range_wf_rev0_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.valid_range,
        ) ==> res.is_err(),
        !crate::quant::categorical_values_wf_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.categorical_values@,
        ) ==> res.is_err(),
        match res {
            Ok((encoded, stats)) => {
                let num_elems_nat = crate::dtype::shape_prod_spec(shape@, shape@.len() as int);
                let map_elems_nat = crate::dtype::shape_prod_spec(map_shape@, map_shape@.len() as int);
                crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@)
                && num_elems_nat <= usize::MAX as nat
                && map_elems_nat <= (usize::MAX / 8) as nat
                && map_f64_le@.len() == map_elems_nat * 8
                && ({
                    let num_elems = num_elems_nat as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    crate::decoder::spec_decode_array(encoded@, max_elems)
                                        == Some((dtype, shape@, dec_bytes)))
                            && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> ({
                                    let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                    let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                    let bi = crate::tile_proof::broadcast_flat_idx_spec(map_shape@, shape@, i as nat) as int;
                                    crate::quant::hetero_abs_elem_with_policy_ok(
                                        dtype,
                                        nd,
                                        r0,
                                        r1,
                                        crate::dtype::le_bytes_to_u64_spec(map_f64_le@, Dtype::F64, bi * 8),
                                        policy,
                                    )
                                    && crate::quant::cat_and_valid_range_elem_ok(
                                        dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
                                    )
                                    && crate::quant::zero_and_sign_elem_ok(
                                        dtype,
                                        nd,
                                        config.valid_range,
                                        config.categorical_values@,
                                        config.preserve_zero_in_lossy,
                                        crate::quant::hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero) == Some(false),
                                        crate::quant::hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero) == Some(true),
                                        r0,
                                        r1,
                                    )
                                    && ((!dtype.is_float_spec()
                                        && config.preserve_zero_in_lossy
                                        && !nd.is_nodata_raw_spec(dtype, r0)
                                        && r0 == 0u64) ==> r1 == 0u64)
                                }))
                            && (matches!(config.valid_range, ValidRange::None) ==> crate::dither::chunk_abs_dither_integrity_spec(
                                data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                config.dither,
                                crate::quant::hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero),
                                stats.dither_chunk_key,
                            ))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    crate::rev0_encode::encode_array_hetero_rev0(
        data, dtype, shape, config, map_f64_le, map_shape, policy,
    )
}

/// Encode an ND C-contiguous little-endian array into `"LPCodecD"` Revision-0 calibrated to a
/// NumPy-broadcastable uncertainty map `(sigma_f64_le, sigma_shape)` with step ratio `step_over_sigma`.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(60))]
pub fn encode_array_noise_sigma_map(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    sigma_f64_le: &[u8],
    sigma_shape: &[usize],
    step_over_sigma: f64,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        !crate::quant::abs_tol_is_valid_f64_spec(step_over_sigma) ==> res.is_err(),
        !crate::tile_proof::broadcast_shape_compatible_spec(sigma_shape@, shape@) ==> res.is_err(),
        !crate::quant::hetero_tolerance_wf_spec(dtype, config.tolerance, config.preserve_signed_zero)
            ==> res.is_err(),
        config.subchunk_target_elems == 0 ==> res.is_err(),
        !crate::quant::nodata_wf_rev0_spec(
            config.nodata,
            Rev0Dtype::from_base_dtype_spec(dtype),
        ) ==> res.is_err(),
        !crate::quant::valid_range_wf_rev0_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.valid_range,
        ) ==> res.is_err(),
        !crate::quant::categorical_values_wf_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.categorical_values@,
        ) ==> res.is_err(),
        valid_noise_sigma_map_encode_input(
            data@, dtype, shape@, *config, sigma_f64_le@, sigma_shape@, step_over_sigma,
        ) ==> res.is_ok(),
        match res {
            Ok((encoded, stats)) => {
                let num_elems_nat = crate::dtype::shape_prod_spec(shape@, shape@.len() as int);
                let map_elems_nat = crate::dtype::shape_prod_spec(sigma_shape@, sigma_shape@.len() as int);
                let f_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&step_over_sigma);
                let p1074 = vstd::arithmetic::power2::pow2(1074nat) as int;
                let unclamped = matches!(config.valid_range, ValidRange::None)
                    && config.categorical_values@.len() == 0;
                crate::quant::abs_tol_is_valid_f64_spec(step_over_sigma)
                && crate::tile_proof::broadcast_shape_compatible_spec(sigma_shape@, shape@)
                && num_elems_nat <= usize::MAX as nat
                && map_elems_nat <= (usize::MAX / 8) as nat
                && sigma_f64_le@.len() == map_elems_nat * 8
                && ({
                    let num_elems = num_elems_nat as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    crate::decoder::spec_decode_array(encoded@, max_elems)
                                        == Some((dtype, shape@, dec_bytes)))
                            && (matches!(config.valid_range, ValidRange::None) ==> crate::dither::chunk_abs_dither_integrity_spec(
                                data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                config.dither,
                                crate::quant::hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero),
                                stats.dither_chunk_key,
                            ))
                            && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> ({
                                    let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                    let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                    let bi = crate::tile_proof::broadcast_flat_idx_spec(sigma_shape@, shape@, i as nat) as int;
                                    let sb = crate::dtype::le_bytes_to_u64_spec(sigma_f64_le@, Dtype::F64, bi * 8);
                                    let sig_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, sb & 0x7FFF_FFFF_FFFF_FFFFu64);
                                    let fac_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, f_abs);
                                    (r1 & dtype.width_mask_spec()) == r1
                                    && crate::quant::cat_and_valid_range_elem_ok(
                                        dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
                                    )
                                    && crate::quant::zero_and_sign_elem_ok(
                                        dtype,
                                        nd,
                                        config.valid_range,
                                        config.categorical_values@,
                                        config.preserve_zero_in_lossy,
                                        crate::quant::hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero) == Some(false),
                                        crate::quant::hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero) == Some(true),
                                        r0,
                                        r1,
                                    )
                                    && if dtype.is_float_spec() {
                                        ((nd.is_nodata_raw_spec(dtype, r0) || !crate::quant::float_is_finite_spec(dtype, r0)) ==> r1 == r0)
                                        && ((!nd.is_nodata_raw_spec(dtype, r0) && crate::quant::float_is_finite_spec(dtype, r0)) ==> ({
                                            let diff = crate::quant::float_scaled_int_spec(dtype, r1)
                                                - crate::quant::float_scaled_int_spec(dtype, r0);
                                            !nd.is_nodata_raw_spec(dtype, r1)
                                            && crate::quant::f64_bits_nonneg_finite_spec(sb)
                                            && crate::quant::float_is_finite_spec(dtype, r1)
                                            && -(sig_1074 * fac_1074) <= 2 * diff * p1074
                                            && 2 * diff * p1074 <= sig_1074 * fac_1074
                                        }))
                                    } else {
                                        (nd.is_nodata_raw_spec(dtype, r0) ==> r1 == r0)
                                        && (!nd.is_nodata_raw_spec(dtype, r0) ==> ({
                                            let diff = crate::quant::int_raw_math_val_spec(dtype, r1)
                                                - crate::quant::int_raw_math_val_spec(dtype, r0);
                                            !nd.is_nodata_raw_spec(dtype, r1)
                                            && crate::quant::f64_bits_nonneg_finite_spec(sb)
                                            && ((config.preserve_zero_in_lossy && r0 == 0u64) ==> r1 == 0u64)
                                            && -(sig_1074 * fac_1074) <= (2 * diff * p1074) * p1074
                                            && (2 * diff * p1074) * p1074 <= sig_1074 * fac_1074
                                        }))
                                    }
                                }))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    let fb = crate::quant::f64_to_bits_exec(step_over_sigma);
    let f_abs = fb & 0x7FFF_FFFF_FFFF_FFFFu64;
    let f_neg = (fb >> 63u32) != 0u64;
    proof {
        assert((fb & 0x7FFF_FFFF_FFFF_FFFFu64)
            == (if fb >= 0x8000_0000_0000_0000u64 { sub(fb, 0x8000_0000_0000_0000u64) } else { fb })
            && ((fb >> 63u32) != 0u64) == (fb >= 0x8000_0000_0000_0000u64))
            by (bit_vector);
    }
    if f_abs >= 0x7FF0_0000_0000_0000u64 || (f_neg && f_abs != 0u64) {
        return Err(LpcodecError::InvalidConfig(
            "step_over_sigma must be finite and >= 0",
        ));
    }
    if shape.len() > 15 {
        return Err(LpcodecError::InvalidConfig("ndim must be <= 15"));
    }
    let mut shi: usize = 0;
    while shi < shape.len()
        invariant
            0 <= shi <= shape@.len(),
            forall|k: int| 0 <= k < shi ==> #[trigger] shape@[k] <= u32::MAX as usize,
        decreases shape@.len() - shi,
    {
        if shape[shi] > u32::MAX as usize {
            return Err(LpcodecError::InvalidConfig("dimension exceeds u32::MAX"));
        }
        shi += 1;
    }
    proof {
        if valid_noise_sigma_map_encode_input(
            data@, dtype, shape@, *config, sigma_f64_le@, sigma_shape@, step_over_sigma,
        ) {
            let ps = crate::tile_proof::padded_map_shape_spec(sigma_shape@, shape@.len());
            let pad: int = (shape@.len() as int) - (sigma_shape@.len() as int);
            assert forall|k: int| 0 <= k < sigma_shape@.len() implies #[trigger] sigma_shape@[k] <= u32::MAX as usize by {
                let d = k + pad;
                assert(ps[d] == sigma_shape@[k]);
                assert(ps[d] == shape@[d] || ps[d] == 1usize);
            };
        }
        assert(usize::MAX >= 0xffff_ffffusize);
    }
    let (_, _, map_elems) =
        crate::tile_proof::validate_broadcast_map_shape_verified(sigma_shape, shape, sigma_f64_le)?;
    if map_elems > (isize::MAX as usize) / 8 {
        return Err(LpcodecError::InvalidConfig("sigma_map exceeds isize::MAX bytes"));
    }
    proof {
        assert(usize::MAX >= 0xffff_ffffusize);
        assert((isize::MAX as usize) / 8 <= usize::MAX / 8);
        assert(map_elems <= usize::MAX / 8);
        assert((map_elems * 8) <= (isize::MAX as usize));
    }
    let max_err_buf =
        crate::quant::noise_sigma_le_to_max_error_le_verified(sigma_f64_le, step_over_sigma, map_elems)?;
    proof {
        if valid_noise_sigma_map_encode_input(
            data@, dtype, shape@, *config, sigma_f64_le@, sigma_shape@, step_over_sigma,
        ) {
            let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int);
            let bw = dtype.byte_width_spec() as int;
            let nd = config.nodata.normalize_for_dtype_spec(dtype);
            assert forall|g: int|
                #![trigger crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * bw)]
                0 <= g < num_elems as int
                    && crate::quant::raw_elem_needs_abs_tol_spec(
                        dtype,
                        nd,
                        crate::dtype::le_bytes_to_u64_spec(data@, dtype, g * bw),
                    )
            implies crate::quant::f64_bits_nonneg_finite_spec(
                crate::dtype::le_bytes_to_u64_spec(
                    max_err_buf@,
                    Dtype::F64,
                    (crate::tile_proof::broadcast_flat_idx_spec(sigma_shape@, shape@, g as nat) as int) * 8,
                ),
            ) by {
                crate::tile_proof::lemma_broadcast_flat_idx_lt_prod(sigma_shape@, shape@, g as nat);
                let bi = crate::tile_proof::broadcast_flat_idx_spec(sigma_shape@, shape@, g as nat) as int;
                let _ = crate::dtype::le_bytes_to_u64_spec(max_err_buf@, Dtype::F64, bi * 8);
            };
        }
    }
    let (encoded, stats) = encode_array_heteroscedastic(
        data, dtype, shape, config, max_err_buf.as_slice(), sigma_shape,
    )?;
    proof {
        let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
        let bw = dtype.byte_width_spec() as int;
        let nd = config.nodata.normalize_for_dtype_spec(dtype);
        vstd::arithmetic::power2::lemma_pow2_pos(1074nat);
        let p1074: int = vstd::arithmetic::power2::pow2(1074nat) as int;
        let (_, _, dec_bytes) = crate::decoder::spec_decode_array(encoded@, num_elems).unwrap();
        let fac_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, f_abs);
        assert forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
            0 <= i < num_elems as int
        implies ({
            let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
            let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
            let bi = crate::tile_proof::broadcast_flat_idx_spec(sigma_shape@, shape@, i as nat) as int;
            let sb = crate::dtype::le_bytes_to_u64_spec(sigma_f64_le@, Dtype::F64, bi * 8);
            let sig_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, sb & 0x7FFF_FFFF_FFFF_FFFFu64);
            (r1 & dtype.width_mask_spec()) == r1
            && crate::quant::cat_and_valid_range_elem_ok(
                dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
            )
            && crate::quant::zero_and_sign_elem_ok(
                dtype,
                nd,
                config.valid_range,
                config.categorical_values@,
                config.preserve_zero_in_lossy,
                crate::quant::hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero) == Some(false),
                crate::quant::hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero) == Some(true),
                r0,
                r1,
            )
            && if dtype.is_float_spec() {
                ((nd.is_nodata_raw_spec(dtype, r0) || !crate::quant::float_is_finite_spec(dtype, r0)) ==> r1 == r0)
                && ((!nd.is_nodata_raw_spec(dtype, r0) && crate::quant::float_is_finite_spec(dtype, r0)) ==> ({
                    let diff = crate::quant::float_scaled_int_spec(dtype, r1)
                        - crate::quant::float_scaled_int_spec(dtype, r0);
                    !nd.is_nodata_raw_spec(dtype, r1)
                    && crate::quant::f64_bits_nonneg_finite_spec(sb)
                    && crate::quant::float_is_finite_spec(dtype, r1)
                    && -(sig_1074 * fac_1074) <= 2 * diff * p1074
                    && 2 * diff * p1074 <= sig_1074 * fac_1074
                }))
            } else {
                (nd.is_nodata_raw_spec(dtype, r0) ==> r1 == r0)
                && (!nd.is_nodata_raw_spec(dtype, r0) ==> ({
                    let diff = crate::quant::int_raw_math_val_spec(dtype, r1)
                        - crate::quant::int_raw_math_val_spec(dtype, r0);
                    !nd.is_nodata_raw_spec(dtype, r1)
                    && crate::quant::f64_bits_nonneg_finite_spec(sb)
                    && ((config.preserve_zero_in_lossy && r0 == 0u64) ==> r1 == 0u64)
                    && -(sig_1074 * fac_1074) <= (2 * diff * p1074) * p1074
                    && (2 * diff * p1074) * p1074 <= sig_1074 * fac_1074
                }))
            }
        }) by {
            crate::tile_proof::lemma_broadcast_flat_idx_lt_prod(sigma_shape@, shape@, i as nat);
            let bi = crate::tile_proof::broadcast_flat_idx_spec(sigma_shape@, shape@, i as nat) as int;
            let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
            let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
            let sb = crate::dtype::le_bytes_to_u64_spec(sigma_f64_le@, Dtype::F64, bi * 8);
            let mb = crate::dtype::le_bytes_to_u64_spec(max_err_buf@, Dtype::F64, bi * 8);
            let _ = crate::dtype::le_bytes_to_u64_spec(max_err_buf@, Dtype::F64, bi * 8);
            assert(crate::quant::hetero_abs_elem_ok(dtype, nd, r0, r1, mb));
            let sig_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, sb & 0x7FFF_FFFF_FFFF_FFFFu64);
            let m_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, mb);
            if dtype.is_float_spec() {
                if !nd.is_nodata_raw_spec(dtype, r0) && crate::quant::float_is_finite_spec(dtype, r0) {
                    assert(crate::quant::f64_bits_nonneg_finite_spec(mb));
                    assert(crate::quant::f64_bits_nonneg_finite_spec(sb));
                    assert((mb & 0x7FFF_FFFF_FFFF_FFFFu64) == mb);
                    let diff = crate::quant::float_scaled_int_spec(dtype, r1)
                        - crate::quant::float_scaled_int_spec(dtype, r0);
                    assert(-m_1074 <= diff && diff <= m_1074);
                    assert(-(sig_1074 * fac_1074) <= 2 * diff * p1074
                        && 2 * diff * p1074 <= sig_1074 * fac_1074)
                        by (nonlinear_arith)
                        requires -m_1074 <= diff && diff <= m_1074,
                                 2 * m_1074 * p1074 <= sig_1074 * fac_1074,
                                 p1074 >= 1;
                }
            } else {
                if !nd.is_nodata_raw_spec(dtype, r0) {
                    assert(crate::quant::f64_bits_nonneg_finite_spec(mb));
                    assert(crate::quant::f64_bits_nonneg_finite_spec(sb));
                    assert((mb & 0x7FFF_FFFF_FFFF_FFFFu64) == mb);
                    let step = crate::quant::int_step_from_f64_bits_spec(mb, dtype);
                    let half_step: int = (step / 2u64) as int;
                    let diff = crate::quant::int_raw_math_val_spec(dtype, r1)
                        - crate::quant::int_raw_math_val_spec(dtype, r0);
                    assert(-half_step <= diff && diff <= half_step);
                    assert(half_step * p1074 <= m_1074);
                    assert(-(sig_1074 * fac_1074) <= (2 * diff * p1074) * p1074
                        && (2 * diff * p1074) * p1074 <= sig_1074 * fac_1074)
                        by (nonlinear_arith)
                        requires -half_step <= diff && diff <= half_step,
                                 half_step * p1074 <= m_1074,
                                 2 * m_1074 * p1074 <= sig_1074 * fac_1074,
                                 p1074 >= 1;
                }
            }
        };
    }
    Ok((encoded, stats))
}

/// Encode an ND C-contiguous little-endian array calibrated to a broadcastable uncertainty map
/// `(sigma_f64_le, sigma_shape)` with an explicit [`InvalidMapEntryPolicy`].
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(70))]
pub fn encode_array_noise_sigma_map_with_policy(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    sigma_f64_le: &[u8],
    sigma_shape: &[usize],
    step_over_sigma: f64,
    policy: InvalidMapEntryPolicy,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        !crate::quant::abs_tol_is_valid_f64_spec(step_over_sigma) ==> res.is_err(),
        !crate::tile_proof::broadcast_shape_compatible_spec(sigma_shape@, shape@) ==> res.is_err(),
        !crate::quant::hetero_tolerance_wf_spec(dtype, config.tolerance, config.preserve_signed_zero)
            ==> res.is_err(),
        config.subchunk_target_elems == 0 ==> res.is_err(),
        !crate::quant::nodata_wf_rev0_spec(
            config.nodata,
            Rev0Dtype::from_base_dtype_spec(dtype),
        ) ==> res.is_err(),
        !crate::quant::valid_range_wf_rev0_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.valid_range,
        ) ==> res.is_err(),
        !crate::quant::categorical_values_wf_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.categorical_values@,
        ) ==> res.is_err(),
        valid_noise_sigma_map_encode_input(
            data@, dtype, shape@, *config, sigma_f64_le@, sigma_shape@, step_over_sigma,
        ) ==> res.is_ok(),
        (matches!(policy, InvalidMapEntryPolicy::Lossless)
            && crate::quant::hetero_tolerance_wf_spec(dtype, config.tolerance, config.preserve_signed_zero)
            && crate::quant::abs_tol_is_valid_f64_spec(step_over_sigma)
            && valid_encode_input_shape_spec(data@, dtype, shape@, *config)
            && crate::tile_proof::broadcast_shape_compatible_spec(sigma_shape@, shape@)
            && crate::dtype::shape_prod_spec(sigma_shape@, sigma_shape@.len() as int) <= ((isize::MAX as usize) / 8) as nat
            && sigma_f64_le@.len() == crate::dtype::shape_prod_spec(sigma_shape@, sigma_shape@.len() as int) * 8) ==> res.is_ok(),
        match res {
            Ok((encoded, stats)) => {
                let num_elems_nat = crate::dtype::shape_prod_spec(shape@, shape@.len() as int);
                let map_elems_nat = crate::dtype::shape_prod_spec(sigma_shape@, sigma_shape@.len() as int);
                let f_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&step_over_sigma);
                let p1074 = vstd::arithmetic::power2::pow2(1074nat) as int;
                let unclamped = matches!(config.valid_range, ValidRange::None)
                    && config.categorical_values@.len() == 0;
                crate::quant::abs_tol_is_valid_f64_spec(step_over_sigma)
                && crate::tile_proof::broadcast_shape_compatible_spec(sigma_shape@, shape@)
                && num_elems_nat <= usize::MAX as nat
                && map_elems_nat <= (usize::MAX / 8) as nat
                && sigma_f64_le@.len() == map_elems_nat * 8
                && ({
                    let num_elems = num_elems_nat as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && (stats.num_subchunks as nat) <= num_elems as nat)
                    && match crate::decoder::spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger crate::decoder::spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    crate::decoder::spec_decode_array(encoded@, max_elems)
                                        == Some((dtype, shape@, dec_bytes)))
                            && (matches!(config.valid_range, ValidRange::None) ==> crate::dither::chunk_abs_dither_integrity_spec(
                                data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                config.dither,
                                crate::quant::hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero),
                                stats.dither_chunk_key,
                            ))
                            && (forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> ({
                                    let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                                    let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                    let bi = crate::tile_proof::broadcast_flat_idx_spec(sigma_shape@, shape@, i as nat) as int;
                                    let sb = crate::dtype::le_bytes_to_u64_spec(sigma_f64_le@, Dtype::F64, bi * 8);
                                    let sb_eff = crate::quant::effective_hetero_err_bits_spec(sb, policy);
                                    let sig_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, sb_eff & 0x7FFF_FFFF_FFFF_FFFFu64);
                                    let fac_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, f_abs);
                                    (r1 & dtype.width_mask_spec()) == r1
                                    && crate::quant::cat_and_valid_range_elem_ok(
                                        dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
                                    )
                                    && crate::quant::zero_and_sign_elem_ok(
                                        dtype,
                                        nd,
                                        config.valid_range,
                                        config.categorical_values@,
                                        config.preserve_zero_in_lossy,
                                        crate::quant::hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero) == Some(false),
                                        crate::quant::hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero) == Some(true),
                                        r0,
                                        r1,
                                    )
                                    && if dtype.is_float_spec() {
                                        ((nd.is_nodata_raw_spec(dtype, r0) || !crate::quant::float_is_finite_spec(dtype, r0)) ==> r1 == r0)
                                        && ((!nd.is_nodata_raw_spec(dtype, r0) && crate::quant::float_is_finite_spec(dtype, r0)) ==> ({
                                            let diff = crate::quant::float_scaled_int_spec(dtype, r1)
                                                - crate::quant::float_scaled_int_spec(dtype, r0);
                                            !nd.is_nodata_raw_spec(dtype, r1)
                                            && crate::quant::f64_bits_nonneg_finite_spec(sb_eff)
                                            && crate::quant::float_is_finite_spec(dtype, r1)
                                            && -(sig_1074 * fac_1074) <= 2 * diff * p1074
                                            && 2 * diff * p1074 <= sig_1074 * fac_1074
                                        }))
                                    } else {
                                        (nd.is_nodata_raw_spec(dtype, r0) ==> r1 == r0)
                                        && (!nd.is_nodata_raw_spec(dtype, r0) ==> ({
                                            let diff = crate::quant::int_raw_math_val_spec(dtype, r1)
                                                - crate::quant::int_raw_math_val_spec(dtype, r0);
                                            !nd.is_nodata_raw_spec(dtype, r1)
                                            && crate::quant::f64_bits_nonneg_finite_spec(sb_eff)
                                            && ((config.preserve_zero_in_lossy && r0 == 0u64) ==> r1 == 0u64)
                                            && -(sig_1074 * fac_1074) <= (2 * diff * p1074) * p1074
                                            && (2 * diff * p1074) * p1074 <= sig_1074 * fac_1074
                                        }))
                                    }
                                }))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    match policy {
        InvalidMapEntryPolicy::Error => {
            encode_array_noise_sigma_map(data, dtype, shape, config, sigma_f64_le, sigma_shape, step_over_sigma)
        }
        InvalidMapEntryPolicy::Lossless => {
            let fb = crate::quant::f64_to_bits_exec(step_over_sigma);
            let f_abs = fb & 0x7FFF_FFFF_FFFF_FFFFu64;
            let f_neg = (fb >> 63u32) != 0u64;
            proof {
                assert((fb & 0x7FFF_FFFF_FFFF_FFFFu64)
                    == (if fb >= 0x8000_0000_0000_0000u64 { sub(fb, 0x8000_0000_0000_0000u64) } else { fb })
                    && ((fb >> 63u32) != 0u64) == (fb >= 0x8000_0000_0000_0000u64))
                    by (bit_vector);
            }
            if f_abs >= 0x7FF0_0000_0000_0000u64 || (f_neg && f_abs != 0u64) {
                return Err(LpcodecError::InvalidConfig(
                    "step_over_sigma must be finite and >= 0",
                ));
            }
            if shape.len() > 15 {
                return Err(LpcodecError::InvalidConfig("ndim must be <= 15"));
            }
            let mut shi: usize = 0;
            while shi < shape.len()
                invariant
                    0 <= shi <= shape@.len(),
                    forall|k: int| 0 <= k < shi ==> #[trigger] shape@[k] <= u32::MAX as usize,
                decreases shape@.len() - shi,
            {
                if shape[shi] > u32::MAX as usize {
                    return Err(LpcodecError::InvalidConfig("dimension exceeds u32::MAX"));
                }
                shi += 1;
            }
            proof {
                if valid_encode_input_shape_spec(data@, dtype, shape@, *config)
                    && crate::tile_proof::broadcast_shape_compatible_spec(sigma_shape@, shape@)
                {
                    let ps = crate::tile_proof::padded_map_shape_spec(sigma_shape@, shape@.len());
                    let pad: int = (shape@.len() as int) - (sigma_shape@.len() as int);
                    assert forall|k: int| 0 <= k < sigma_shape@.len() implies #[trigger] sigma_shape@[k] <= u32::MAX as usize by {
                        let d = k + pad;
                        assert(ps[d] == sigma_shape@[k]);
                        assert(ps[d] == shape@[d] || ps[d] == 1usize);
                    };
                }
                assert(usize::MAX >= 0xffff_ffffusize);
            }
            let (_, _, map_elems) =
                crate::tile_proof::validate_broadcast_map_shape_verified(sigma_shape, shape, sigma_f64_le)?;
            if map_elems > (isize::MAX as usize) / 8 {
                return Err(LpcodecError::InvalidConfig("sigma_map exceeds isize::MAX bytes"));
            }
            proof {
                assert(usize::MAX >= 0xffff_ffffusize);
                assert((isize::MAX as usize) / 8 <= usize::MAX / 8);
                assert(map_elems <= usize::MAX / 8);
                assert((map_elems * 8) <= (isize::MAX as usize));
            }
            let max_err_buf =
                crate::quant::noise_sigma_le_to_max_error_le_verified(sigma_f64_le, step_over_sigma, map_elems)?;
            let (encoded, stats) = encode_array_heteroscedastic_with_policy(
                data, dtype, shape, config, max_err_buf.as_slice(), sigma_shape, policy,
            )?;
            proof {
                let num_elems = crate::dtype::shape_prod_spec(shape@, shape@.len() as int) as usize;
                let bw = dtype.byte_width_spec() as int;
                let nd = config.nodata.normalize_for_dtype_spec(dtype);
                vstd::arithmetic::power2::lemma_pow2_pos(1074nat);
                let p1074: int = vstd::arithmetic::power2::pow2(1074nat) as int;
                let (_, _, dec_bytes) = crate::decoder::spec_decode_array(encoded@, num_elems).unwrap();
                let fac_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, f_abs);
                assert((0u64 & 0x7FFF_FFFF_FFFF_FFFFu64) == 0u64
                    && ((0u64 >> 52u32) & 0x7FFu64) == 0u64
                    && (0u64 & 0x000F_FFFF_FFFF_FFFFu64) == 0u64
                    && (0u64 & (1u64 << 63u32)) == 0u64
                    && crate::quant::f64_bits_nonneg_finite_spec(0u64))
                    by (bit_vector);
                assert(0nat * vstd::arithmetic::power2::pow2(0nat) == 0nat) by (nonlinear_arith);
                assert(crate::quant::float_scaled_int_spec(Dtype::F64, 0u64) == 0);
                assert forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                    0 <= i < num_elems as int
                implies ({
                    let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                    let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                    let bi = crate::tile_proof::broadcast_flat_idx_spec(sigma_shape@, shape@, i as nat) as int;
                    let sb = crate::dtype::le_bytes_to_u64_spec(sigma_f64_le@, Dtype::F64, bi * 8);
                    let sb_eff = crate::quant::effective_hetero_err_bits_spec(sb, policy);
                    let sig_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, sb_eff & 0x7FFF_FFFF_FFFF_FFFFu64);
                    (r1 & dtype.width_mask_spec()) == r1
                    && crate::quant::cat_and_valid_range_elem_ok(
                        dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
                    )
                    && crate::quant::zero_and_sign_elem_ok(
                        dtype,
                        nd,
                        config.valid_range,
                        config.categorical_values@,
                        config.preserve_zero_in_lossy,
                        crate::quant::hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero) == Some(false),
                        crate::quant::hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero) == Some(true),
                        r0,
                        r1,
                    )
                    && if dtype.is_float_spec() {
                        ((nd.is_nodata_raw_spec(dtype, r0) || !crate::quant::float_is_finite_spec(dtype, r0)) ==> r1 == r0)
                        && ((!nd.is_nodata_raw_spec(dtype, r0) && crate::quant::float_is_finite_spec(dtype, r0)) ==> ({
                            let diff = crate::quant::float_scaled_int_spec(dtype, r1)
                                - crate::quant::float_scaled_int_spec(dtype, r0);
                            !nd.is_nodata_raw_spec(dtype, r1)
                            && crate::quant::f64_bits_nonneg_finite_spec(sb_eff)
                            && crate::quant::float_is_finite_spec(dtype, r1)
                            && -(sig_1074 * fac_1074) <= 2 * diff * p1074
                            && 2 * diff * p1074 <= sig_1074 * fac_1074
                        }))
                    } else {
                        (nd.is_nodata_raw_spec(dtype, r0) ==> r1 == r0)
                        && (!nd.is_nodata_raw_spec(dtype, r0) ==> ({
                            let diff = crate::quant::int_raw_math_val_spec(dtype, r1)
                                - crate::quant::int_raw_math_val_spec(dtype, r0);
                            !nd.is_nodata_raw_spec(dtype, r1)
                            && crate::quant::f64_bits_nonneg_finite_spec(sb_eff)
                            && ((config.preserve_zero_in_lossy && r0 == 0u64) ==> r1 == 0u64)
                            && -(sig_1074 * fac_1074) <= (2 * diff * p1074) * p1074
                            && (2 * diff * p1074) * p1074 <= sig_1074 * fac_1074
                        }))
                    }
                }) by {
                    crate::tile_proof::lemma_broadcast_flat_idx_lt_prod(sigma_shape@, shape@, i as nat);
                    let bi = crate::tile_proof::broadcast_flat_idx_spec(sigma_shape@, shape@, i as nat) as int;
                    let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                    let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                    let sb = crate::dtype::le_bytes_to_u64_spec(sigma_f64_le@, Dtype::F64, bi * 8);
                    let mb = crate::dtype::le_bytes_to_u64_spec(max_err_buf@, Dtype::F64, bi * 8);
                    let _ = crate::dtype::le_bytes_to_u64_spec(max_err_buf@, Dtype::F64, bi * 8);
                    assert(crate::quant::hetero_abs_elem_with_policy_ok(dtype, nd, r0, r1, mb, policy));
                    let sb_eff = crate::quant::effective_hetero_err_bits_spec(sb, policy);
                    let mb_eff = crate::quant::effective_hetero_err_bits_spec(mb, policy);
                    let sig_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, sb_eff & 0x7FFF_FFFF_FFFF_FFFFu64);
                    let m_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, mb_eff & 0x7FFF_FFFF_FFFF_FFFFu64);
                    if !crate::quant::f64_bits_nonneg_finite_spec(sb) {
                        assert(!crate::quant::f64_bits_nonneg_finite_spec(mb));
                        assert(sb_eff == 0u64 && mb_eff == 0u64);
                        assert(sig_1074 == 0 && m_1074 == 0);
                        assert(2 * m_1074 * p1074 <= sig_1074 * fac_1074) by (nonlinear_arith)
                            requires sig_1074 == 0, m_1074 == 0;
                    } else {
                        assert(sb_eff == sb && mb_eff == mb);
                        assert((mb & 0x7FFF_FFFF_FFFF_FFFFu64) == mb);
                    }
                    if dtype.is_float_spec() {
                        if !nd.is_nodata_raw_spec(dtype, r0) && crate::quant::float_is_finite_spec(dtype, r0) {
                            let diff = crate::quant::float_scaled_int_spec(dtype, r1)
                                - crate::quant::float_scaled_int_spec(dtype, r0);
                            assert(-m_1074 <= diff && diff <= m_1074);
                            assert(-(sig_1074 * fac_1074) <= 2 * diff * p1074
                                && 2 * diff * p1074 <= sig_1074 * fac_1074)
                                by (nonlinear_arith)
                                requires -m_1074 <= diff && diff <= m_1074,
                                         2 * m_1074 * p1074 <= sig_1074 * fac_1074,
                                         p1074 >= 1;
                        }
                    } else {
                        if !nd.is_nodata_raw_spec(dtype, r0) {
                            let step = crate::quant::int_step_from_f64_bits_spec(mb_eff & 0x7FFF_FFFF_FFFF_FFFFu64, dtype);
                            let half_step: int = (step / 2u64) as int;
                            let diff = crate::quant::int_raw_math_val_spec(dtype, r1)
                                - crate::quant::int_raw_math_val_spec(dtype, r0);
                            assert(-half_step <= diff && diff <= half_step);
                            assert(half_step * p1074 <= m_1074);
                            assert(-(sig_1074 * fac_1074) <= (2 * diff * p1074) * p1074
                                && (2 * diff * p1074) * p1074 <= sig_1074 * fac_1074)
                                by (nonlinear_arith)
                                requires -half_step <= diff && diff <= half_step,
                                         half_step * p1074 <= m_1074,
                                         2 * m_1074 * p1074 <= sig_1074 * fac_1074,
                                         p1074 >= 1;
                        }
                    }
                };
            }
            Ok((encoded, stats))
        }
    }
}

/// Encode an LSB-packed arbitrary-width (`1..=64`-bit integer or standard float) array into
/// `"LPCodecD"` Revision-0, deductively verified across both lossless and bounded-error modes
/// against [`crate::rev0_decoder::decode_array_rev0`].
pub fn encode_packed_array_rev0(
    data: &[u8],
    dt: Rev0Dtype,
    shape: &[usize],
    config: &EncodeConfig,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        (matches!(config.tolerance, Tolerance::Lossless)
            && matches!(config.valid_range, ValidRange::None)
            && config.categorical_values@.len() == 0
            && config.subchunk_target_elems >= 1
            && crate::quant::nodata_wf_rev0_spec(config.nodata, dt)
            && crate::quant::signed_zero_config_wf_rev0_spec(dt, config.tolerance, config.preserve_signed_zero)
            && config.subchunk_shape.is_none()
            && config.max_subchunk_shape.is_none()
            && !matches!(config.order_strategy, OrderStrategy::Fixed(_))
            && crate::rev0_framing::valid_raw_chunk_input_rev0(data@, dt, shape@)) ==> res.is_ok(),
        (!dt.is_float_spec()
            && matches!(
                config.tolerance,
                Tolerance::LosslessUnsignedZero
                    | Tolerance::Relative { .. }
                    | Tolerance::RelativeUnsignedZero { .. }
                    | Tolerance::AbsAndRel { .. }
            )) ==> res.is_err(),
        !crate::quant::tolerance_scalar_wf_rev0_spec(dt, config.tolerance) ==> res.is_err(),
        config.subchunk_target_elems == 0 ==> res.is_err(),
        !crate::quant::nodata_wf_rev0_spec(config.nodata, dt) ==> res.is_err(),
        !crate::quant::valid_range_wf_rev0_spec(dt, config.valid_range) ==> res.is_err(),
        !crate::quant::signed_zero_config_wf_rev0_spec(dt, config.tolerance, config.preserve_signed_zero)
            ==> res.is_err(),
        !crate::quant::categorical_values_wf_spec(dt, config.categorical_values@) ==> res.is_err(),
        match res {
            Ok((encoded, _stats)) => {
                let n_nat = crate::rev0_framing::rev0_shape_prod_spec(shape@, shape@.len() as int);
                let nd = crate::quant::normalize_nodata_rev0_spec(config.nodata, dt);
                n_nat <= usize::MAX as nat
                && crate::quant::categorical_values_wf_spec(dt, config.categorical_values@)
                && match crate::rev0_decoder::spec_decode_array_rev0(encoded@, n_nat as usize) {
                    Some((d_dt, d_sh, dec_bytes)) => {
                        d_dt == dt
                        && d_sh == shape@
                        && dec_bytes.len() == data@.len()
                        && (matches!(config.tolerance, Tolerance::Lossless) ==> (
                            encoded@.len() <= 11 + 7 * shape@.len() + data@.len()
                            && dec_bytes == data@
                        ))
                        && (forall|i: nat|
                            #![trigger crate::rev0_prim::read_packed_elem_spec(dec_bytes, dt, i)]
                            i < n_nat ==> crate::quant::rev0_elem_contract_ok(
                                dt,
                                nd,
                                config.tolerance,
                                config.valid_range,
                                config.categorical_values@,
                                config.preserve_zero_in_lossy,
                                config.preserve_signed_zero,
                                crate::rev0_prim::read_packed_elem_spec(data@, dt, i),
                                crate::rev0_prim::read_packed_elem_spec(dec_bytes, dt, i),
                            ))
                    }
                    None => false,
                }
            }
            Err(_) => true,
        },
{
    crate::rev0_encode::encode_packed_array_rev0_verified(data, dt, shape, config)
}

/// Concatenate `K >= 1` pre-encoded single-subchunk `[1, D_1, ..., D_{m-1}]` `"LPCodecD"` frames
/// (including `LPCodec-Micro` sensor frames or dithered streaming frames produced via
/// [`encode_subchunk_frame_at_index`]) into a single `[K, D_1, ..., D_{m-1}]` chunk **without
/// decompressing or re-encoding payload bits**.
pub fn mux_subchunk_frames(frames: &[&[u8]]) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        frames@.len() == 0 ==> res.is_err(),
        match res {
            Ok(encoded) => {
                let k_len = frames@.len();
                k_len >= 1
                && (k_len == 1 ==> (
                    !crate::rev0_encode::has_streaming_frame_envelope_spec(frames@[0]@)
                    && encoded@ == frames@[0]@
                ))
                && (k_len >= 2 ==> match crate::rev0_decoder::parse_ready_header_rev0_spec(
                    encoded@,
                    usize::MAX,
                ) {
                    Some(mhdr) => {
                        !mhdr.tile.chunk_is_raw
                        && mhdr.shape.len() >= 1
                        && mhdr.shape[0] == k_len
                        && mhdr.sc_shape.len() == mhdr.shape.len()
                        && mhdr.sc_shape[0] == 1usize
                        && mhdr.sc_shape.subrange(1, mhdr.sc_shape.len() as int)
                            == mhdr.shape.subrange(1, mhdr.shape.len() as int)
                        && match crate::rev0_decoder::parse_subchunk_directory_rev0_spec(
                            encoded@,
                            mhdr.payload_offset,
                            mhdr.dir_width,
                            mhdr.shape[0],
                        ) {
                            Some(mslices) => {
                                mslices.len() == k_len
                                && forall|fi: int| #![trigger frames@[fi]] 0 <= fi < k_len as int ==> ({
                                    let raw_f = frames@[fi]@;
                                    let has_env = crate::rev0_encode::has_streaming_frame_envelope_spec(raw_f);
                                    let env_ok = if mhdr.tile.chunk_key.is_some() && fi >= 1 {
                                        has_env
                                            && crate::rev0_encode::streaming_frame_envelope_idx_spec(raw_f)
                                                == (fi as u64)
                                    } else {
                                        !has_env
                                    };
                                    let inner_f = if has_env {
                                        raw_f.subrange(24, raw_f.len() as int)
                                    } else {
                                        raw_f
                                    };
                                    env_ok
                                    && match crate::rev0_decoder::parse_ready_header_rev0_spec(
                                        inner_f,
                                        usize::MAX,
                                    ) {
                                        Some(fhdr) => {
                                            !fhdr.tile.chunk_is_raw
                                            && fhdr.tile.dtype == mhdr.tile.dtype
                                            && fhdr.tile.nodata == mhdr.tile.nodata
                                            && fhdr.tile.allow_lossy_bg == mhdr.tile.allow_lossy_bg
                                            && fhdr.tile.chunk_int_mult == mhdr.tile.chunk_int_mult
                                            && fhdr.tile.chunk_key == mhdr.tile.chunk_key
                                            && fhdr.tile.valid_range == mhdr.tile.valid_range
                                            && fhdr.tile.perm == mhdr.tile.perm
                                            && fhdr.tile.groups == mhdr.tile.groups
                                            && fhdr.shape.len() == mhdr.shape.len()
                                            && fhdr.shape[0] == 1usize
                                            && fhdr.sc_shape == fhdr.shape
                                            && fhdr.shape.subrange(1, fhdr.shape.len() as int)
                                                == mhdr.shape.subrange(1, mhdr.shape.len() as int)
                                            && fhdr.payload_offset < inner_f.len()
                                            && mslices[fi].0 + mslices[fi].1 <= encoded@.len()
                                            && encoded@.subrange(
                                                mslices[fi].0 as int,
                                                (mslices[fi].0 + mslices[fi].1) as int,
                                            ) == inner_f.subrange(
                                                fhdr.payload_offset as int,
                                                inner_f.len() as int,
                                            )
                                        }
                                        None => false,
                                    }
                                })
                            }
                            None => false,
                        }
                    }
                    None => false,
                })
            }
            Err(_) => true,
        },
{
    crate::rev0_encode::mux_subchunk_frames_verified(frames)
}

/// Encode a single streaming C-order sensor frame `frame_data` of shape `[1, frame_tail_shape...]`
/// at leading frame index `frame_idx` (`origin = [frame_idx, 0, ..., 0]`) for zero-transcode
/// concatenation via [`mux_subchunk_frames`], deductively verified across both lossless and
/// bounded-error modes at `origin = [frame_idx, 0, ..., 0]`.
pub fn encode_subchunk_frame_at_index(
    frame_data: &[u8],
    dt: Rev0Dtype,
    frame_tail_shape: &[usize],
    frame_idx: usize,
    config: &EncodeConfig,
) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        (!dt.is_float_spec()
            && matches!(
                config.tolerance,
                Tolerance::LosslessUnsignedZero
                    | Tolerance::Relative { .. }
                    | Tolerance::RelativeUnsignedZero { .. }
                    | Tolerance::AbsAndRel { .. }
            )) ==> res.is_err(),
        !crate::quant::tolerance_scalar_wf_rev0_spec(dt, config.tolerance) ==> res.is_err(),
        config.subchunk_target_elems == 0 ==> res.is_err(),
        !crate::quant::nodata_wf_rev0_spec(config.nodata, dt) ==> res.is_err(),
        !crate::quant::valid_range_wf_rev0_spec(dt, config.valid_range) ==> res.is_err(),
        !crate::quant::signed_zero_config_wf_rev0_spec(dt, config.tolerance, config.preserve_signed_zero)
            ==> res.is_err(),
        !crate::quant::categorical_values_wf_spec(dt, config.categorical_values@) ==> res.is_err(),
        match res {
            Ok(encoded) => {
                frame_tail_shape@.len() <= 14
                && ({
                    let tail_elems_nat = crate::rev0_framing::rev0_shape_prod_spec(
                        frame_tail_shape@, frame_tail_shape@.len() as int,
                    );
                    let full_shape = seq![1usize] + frame_tail_shape@;
                    let nd = crate::quant::normalize_nodata_rev0_spec(config.nodata, dt);
                    1 <= tail_elems_nat && tail_elems_nat <= usize::MAX as nat
                    && crate::quant::categorical_values_wf_spec(dt, config.categorical_values@)
                    && match crate::rev0_encode::spec_decode_subchunk_frame_at_index_rev0(
                        encoded@,
                        frame_idx,
                        tail_elems_nat as usize,
                    ) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dt
                            && d_sh == full_shape
                            && dec_bytes.len() == frame_data@.len()
                            && (matches!(config.tolerance, Tolerance::Lossless) ==> dec_bytes == frame_data@)
                            && (forall|i: nat|
                                #![trigger crate::rev0_prim::read_packed_elem_spec(dec_bytes, dt, i)]
                                i < tail_elems_nat ==> crate::quant::rev0_elem_contract_ok(
                                    dt,
                                    nd,
                                    config.tolerance,
                                    config.valid_range,
                                    config.categorical_values@,
                                    config.preserve_zero_in_lossy,
                                    config.preserve_signed_zero,
                                    crate::rev0_prim::read_packed_elem_spec(frame_data@, dt, i),
                                    crate::rev0_prim::read_packed_elem_spec(dec_bytes, dt, i),
                                ))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    crate::rev0_encode::encode_subchunk_frame_at_index_verified(
        frame_data, dt, frame_tail_shape, frame_idx, config,
    )
}

} // verus!
