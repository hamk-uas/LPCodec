use crate::bitstream::{BitReader, BitWriter};
use crate::cast::{DecodeOutputSpec, RoundingMode, cast_raw_element, cast_wide_int_element};
use crate::categorical::{
    ChunkCategoricalDict, compute_equality_subchunk_shape, decode_palette_subchunk,
    decode_semantic_cat_overlay, encode_semantic_cat_overlay, resolve_chunk_categorical_dict,
    select_equality_axis_perm, try_encode_palette_subchunk,
};
use crate::dither::{DitherMode, derive_subchunk_key, dither_u64_x16, fill_subchunk_global_r64};
use crate::dtype::{
    Dtype, NodataValue, checked_num_elements, int_raw_to_signed, int_signed_to_raw,
    raw_float_is_finite, read_raw_element, verify_packed_padding_zero, write_raw_element,
    zero_packed_padding,
};
use crate::entropy_eval::{EntropyTotals, EvalAcc, PairTotals, PartitionTotals};
use crate::error::LpcodecError;
use crate::float_map::{
    FloatEncodingKind, FloatMode, FloatTransformMeta, SignMagGate, bitround_raw,
    canonical_nan_bits, float_forward, float_forward_sign_mag, float_inverse, read_nan_payloads,
    screen_sign_mag_gate, write_nan_payloads,
};
use crate::lossy_subchunk::{
    LossyExactPolicy, decode_lossy_subchunk_ext, extract_subchunk_max_err_perm,
    try_encode_lossy_subchunk,
};
use crate::step_map::{
    AxisKnotMode, ChunkLossySpec, resolve_chunk_lossy_spec_with_threads,
};
use crate::mask::{MaskCoding, decode_mask, encode_mask};
use crate::ols::{Ar1Gram, Ar2Gram, fit_arma2_fibers, fit_cross_gain_and_r2};
use crate::order::{
    DimPlan, OrderStrategy, compute_strides, permute_slice, select_order_greedy_corr,
    unpermute_slice_owned,
};
use crate::predictor::{
    Ar2Coefs, Ar2State, DeltaAr2State, Ma2Coefs, ShadowMode, StartupMode, predict_ar2,
    predict_gain, sanitize_ar1_1lag, sanitize_ar2, sanitize_ma2, stepdown_ar2_for_mode,
    stepdown_ar2_to_ar1,
};
use crate::pretransform::{
    detect_int_gcd_scale, find_sub50_float_zero_bg, find_sub50_int_zero_bg, invert_int_gcd_scale,
};
use crate::quant::{
    InvalidMapEntryPolicy, ResolvedValidRange, Tolerance, ValidRange, canonicalize_float_zero_raw,
    clamp_raw_to_valid_range, input_elem_in_valid_range,
};
use crate::subexp::{
    DualEntropyHist, best_signed_subexp_k, k_header_bits, read_rice_esc, read_signed_subexp,
    read_unsigned_subexp, sign_extend, signed_bit_depth, wrap_add, wrap_sub, write_rice_esc,
    write_signed_subexp, write_unsigned_subexp,
};

pub const MAGIC: [u8; 8] = *b"LPCodec2";
/// In-flight positional streaming frame envelope (`16`-byte prefix + `u64_le(frame_idx)`) emitted by
/// [`encode_subchunk_frame_at_index`] whenever `chunk_key.is_some() && frame_idx > 0`, ensuring
/// [`mux_subchunk_frames`] verifies exact `Threefry` frame offsets and standalone `decode_array`
/// rejects un-muxed non-zero-origin dithered frames instead of silently decoding at `origin = 0`.
pub const STREAMING_FRAME_ENVELOPE_PREFIX: [u8; 16] = *b"LPCodec2\xFFFRM\0\0\0\0";
/// Internal lab-only header magic used strictly when `lpcodec-bench` ablation modes override Phase-1A
/// research flags (`coef_shift != 4`, `kalman_ma != Off`, etc.), keeping `b"LPCodec2"` 100% pure Revision 0.
const LAB_ABLATION_MAGIC: [u8; 8] = *b"LPCodecA";
const MAX_CHANNEL_SLICES: usize = 32;
const MAX_PER_SLICE_K: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DirWidth {
    U8,
    U16,
    U32,
}

impl DirWidth {
    #[inline]
    const fn entry_bytes(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScMode {
    Lp,
    Constant,
    Palette,
    AllNodata,
    Raw,
}

#[inline]
fn write_sc_mode(writer: &mut BitWriter, mode: ScMode, chunk_has_nodata: bool) {
    match mode {
        ScMode::Lp => writer.write_bit(false),
        ScMode::Constant => {
            writer.write_bit(true);
            writer.write_bit(false);
        }
        ScMode::AllNodata => {
            debug_assert!(chunk_has_nodata);
            writer.write_bit(true);
            writer.write_bit(true);
            writer.write_bit(false);
        }
        ScMode::Palette => {
            writer.write_bit(true);
            writer.write_bit(true);
            if chunk_has_nodata {
                writer.write_bit(true);
                writer.write_bit(false);
            } else {
                writer.write_bit(false);
            }
        }
        ScMode::Raw => {
            writer.write_bit(true);
            writer.write_bit(true);
            if chunk_has_nodata {
                writer.write_bit(true);
                writer.write_bit(true);
            } else {
                writer.write_bit(true);
            }
        }
    }
}

#[inline]
fn read_sc_mode(reader: &mut BitReader<'_>, chunk_has_nodata: bool) -> Result<ScMode, LpcodecError> {
    if !reader.read_bit()? {
        Ok(ScMode::Lp)
    } else if !reader.read_bit()? {
        Ok(ScMode::Constant)
    } else if chunk_has_nodata {
        if !reader.read_bit()? {
            Ok(ScMode::AllNodata)
        } else if !reader.read_bit()? {
            Ok(ScMode::Palette)
        } else {
            Ok(ScMode::Raw)
        }
    } else if !reader.read_bit()? {
        Ok(ScMode::Palette)
    } else {
        Ok(ScMode::Raw)
    }
}

#[inline]
fn chunk_lp_uses_lossy_subchunk(
    lossy_spec: Option<&ChunkLossySpec>,
    dtype: Dtype,
    chunk_key: Option<[u32; 4]>,
) -> bool {
    match lossy_spec {
        None => false,
        Some(ChunkLossySpec::FloatRel { keepbits, .. }) => {
            *keepbits < dtype.mantissa_bits() && chunk_key.is_some()
        }
        Some(_) => true,
    }
}

/// Policy for applying first-order delta transform on undifferentiated anchor layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaPolicy {
    /// Always differentiate undifferentiated layers once (anchor peel), never re-differentiate residuals.
    DeltaOnce,
    /// Never differentiate (pure AR(2) from zero history).
    NoDelta,
    /// Choose `use_delta` per undifferentiated pass by minimizing residual bits.
    Auto,
}

/// Encoder search-effort preset (wire format and `decode_array` speed are identical across all presets).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Effort {
    /// Fast real-time / streaming preset: `GreedyCorr` axis ranking, unweighted OLS only, and single-pass
    /// closed-loop `dither_cond` on dithered lossy tiles without secondary cascade re-trials.
    Fast,
    /// Balanced default preset: `GreedyForward` on lossless, `GreedyCorr` + smart cascade gate on lossy.
    #[default]
    Default,
    /// Archival maximum-compression preset: exhaustive candidate search (`w_dc` + `w_casc`, `robust_ols`, etc.).
    Best,
}

/// Policy for heterogeneous per-slice ("channel") handling on the last effective axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelMode {
    Off,
    /// Allow per-slice `k[c]` entropy parameters, without `ChannelRef` cross-band prediction.
    PerSliceKOnly,
    /// Allow per-slice `k[c]` + adjacent-band (`ref_c = c - 1`) `ChannelRef` (`LPCodec1` parity).
    AdjacentOnly,
    Auto,
    Force,
}

/// Policy for sizing ND sub-chunks when `subchunk_shape` is `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubchunkPolicy {
    /// Halve the longest axis symmetrically until `prod(sc_shape) <= subchunk_target_elems`.
    Symmetric,
    /// Probe strided lag-1 correlations first, shrinking uncorrelated axes toward 1 and keeping
    /// highly correlated axes longer inside each sub-chunk.
    CorrelationAware,
}

/// Steady-state Kalman / ARMA innovation-feedback mode (models observation noise V > 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KalmanMaMode {
    /// Pure AR(2) (no MA / innovation feedback).
    Off,
    /// ARMA(2,1): adds 1 innovation-feedback tap `theta1 * r_{t-1}` (includes exact Local-Level Kalman).
    Ma1,
    /// ARMA(2,2): adds 2 innovation-feedback taps `theta1 * r_{t-1} + theta2 * r_{t-2}` (includes Local-Linear-Trend Kalman).
    Ma2,
}

impl KalmanMaMode {
    #[inline]
    pub const fn order(self) -> usize {
        match self {
            Self::Off => 0,
            Self::Ma1 => 1,
            Self::Ma2 => 2,
        }
    }

    #[inline]
    pub const fn from_id(id: u64) -> Option<Self> {
        match id {
            0 => Some(Self::Off),
            1 => Some(Self::Ma1),
            2 => Some(Self::Ma2),
            _ => None,
        }
    }
}

/// Full encoder configuration for research, ablations, and production evaluation.
#[derive(Debug, Clone)]
pub struct EncodeConfig {
    pub nodata: NodataValue,
    pub float_mode: FloatMode,
    pub order_strategy: OrderStrategy,
    /// Explicit sub-chunk shape in original coordinates, or `None` to auto-size to `subchunk_target_elems`.
    pub subchunk_shape: Option<Vec<usize>>,
    /// Optional per-axis maximum sub-chunk extents applied after automatic `subchunk_policy` sizing
    /// (prevents `CorrelationAware` from stretching one axis across the entire chunk when orthogonal partial reads matter).
    pub max_subchunk_shape: Option<Vec<usize>>,
    /// Automatic sub-chunk sizing strategy when `subchunk_shape` is `None`.
    pub subchunk_policy: SubchunkPolicy,
    /// Target element count per ND sub-chunk when `subchunk_shape` is `None`.
    pub subchunk_target_elems: usize,
    /// Fixed-point shift for LP coefficients (e.g., 4 = Q4, 6 = Q6, 8 = Q8; valid 1..=12).
    pub coef_shift: u32,
    /// Minimum subexponential parameter `k` (`0` allows down to 1 bit/sample).
    pub k_min: u32,
    /// Gap propagation mode for `nodata`.
    pub shadow_mode: ShadowMode,
    /// Steady-state Kalman / ARMA innovation-feedback mode (`Off`, `Ma1`, `Ma2`).
    pub kalman_ma: KalmanMaMode,
    /// Mask encoding strategy for partial `nodata`.
    pub mask_coding: MaskCoding,
    /// Delta policy along undifferentiated anchor passes.
    pub delta_policy: DeltaPolicy,
    /// Per-slice / channel mode on the last effective axis.
    pub channel_mode: ChannelMode,
    /// Enable table-free per-layer sparse-zero residual coding (< 1 bit/sample without V2V tables).
    pub sparse_zero: bool,
    /// Enable dominant-background sub-chunk pre-masking inside LP mode (eliminates background LP ringing).
    pub dominant_bg: bool,
    /// Enable 1-bit per-layer `Subexp(k)` / `Rice(k)+Esc16` hybrid (`LPCodec1` parity).
    pub enable_rice: bool,
    /// Enable log-magnitude correlation fallback during `CorrelationAware` sub-chunk sizing on zero-crossing floats.
    pub mag_corr_probe: bool,
    /// Enable 1-sample gap midpoint interpolation during OLS Gram accumulation.
    pub ols_interp_1gap: bool,
    /// Number of representative sub-chunks sampled by `GreedyCorr` / `GreedyForward` / `Exhaustive`.
    /// Set to `0` to evaluate on ALL sub-chunks.
    pub order_sample_subchunks: usize,
    /// `LPCodecD` 1-lag predictor startup / gap-reentry coefficient rule.
    pub startup_mode: StartupMode,
    /// Fit 1-tap AR(1) `(c1, 0)` on short axes (`axis_len == 2` body / `axis_len == 3` delta) or sparse triples.
    pub short_axis_ar1: bool,
    /// Evaluate Cauchy/directional outlier-robust OLS candidate alongside unweighted OLS (`LPCodec1` parity).
    pub robust_ols: bool,
    /// Separate 0-lag unpredicted boundary & post-gap margin residuals into an optional `(use_rice_m, k_m)` bin.
    pub warmup_margin_k: bool,
    /// Per-subchunk 1-bit adaptive toggle between `shadow_mode` (`ZeroReset`) and `ShortGapKalman` when `has_nodata`.
    pub adaptive_short_gap: bool,
    /// Low-cardinality (`<= 32` symbols) frequency-sorted palette (`Gray` vs causal `copy-left`/`copy-above`) sub-chunk mode.
    pub palette_subchunk: bool,
    /// Shift-only Stein binary-GCD integer factor scaling (`IntMult`: `x = base + q * mult`).
    pub int_gcd_scale: bool,
    /// Sub-50% exact `+0.0` float background pre-masking when separating `0.0` unlocks a large `E_min` exponent squeeze.
    pub sub50_float_zero_bg: bool,
    /// Pointwise lossless / bounded-error accuracy specification.
    pub tolerance: Tolerance,
    /// Chunk-global `Threefry-4x32-12` subtractive dithering policy in bounded-error modes.
    pub dither_mode: DitherMode,
    /// Enable closed-loop `Q8` N-D tensor-product dither-conditioned prediction on dithered sub-chunks.
    pub dither_cond: bool,
    /// Preserve exact `0` / `+0.0` values losslessly via the decoupled background mask in bounded-error modes.
    pub preserve_zero_in_lossy: bool,
    /// Optional list of unordered categorical / sentinel raw element bit patterns (`1..=4096`)
    /// preserved 100% bit-for-bit in both lossless and lossy modes, excluded from continuous linear
    /// prediction, and protected against lossy collisions (`out[i] in C <=> in[i] in C`).
    pub categorical_values: Vec<u64>,
    /// Optional explicit signed `-0.0` policy on floating-point dtypes (`Some(true)` preserves `-0.0` bit-exact
    /// even in dithered `Absolute` mode; `Some(false)` canonicalizes non-`nodata` `-0.0 -> +0.0`).
    pub preserve_signed_zero: Option<bool>,
    /// Optional physical or domain range `[min, max]` enforced on every valid finite output in lossy modes.
    pub valid_range: ValidRange,
    /// Encoder search-effort preset (`Fast`, `Default`, `Best`).
    pub effort: Effort,
    /// Number of worker threads (`1` = single-threaded; `> 1` = deterministic scoped thread pool, byte-identical to `1`).
    pub num_threads: usize,
}

impl Default for EncodeConfig {
    fn default() -> Self {
        Self {
            nodata: NodataValue::None,
            float_mode: FloatMode::TotalOrderDecimal,
            order_strategy: OrderStrategy::GreedyForward,
            subchunk_shape: None,
            max_subchunk_shape: None,
            subchunk_policy: SubchunkPolicy::CorrelationAware,
            subchunk_target_elems: 16384,
            coef_shift: 4,
            k_min: 0,
            shadow_mode: ShadowMode::ZeroReset,
            kalman_ma: KalmanMaMode::Off,
            mask_coding: MaskCoding::Auto,
            delta_policy: DeltaPolicy::Auto,
            channel_mode: ChannelMode::Auto,
            sparse_zero: true,
            dominant_bg: true,
            enable_rice: false,
            mag_corr_probe: false,
            ols_interp_1gap: true,
            order_sample_subchunks: 8,
            startup_mode: StartupMode::RawC1,
            short_axis_ar1: false,
            robust_ols: false,
            warmup_margin_k: false,
            adaptive_short_gap: false,
            palette_subchunk: false,
            int_gcd_scale: false,
            sub50_float_zero_bg: false,
            tolerance: Tolerance::Lossless,
            dither_mode: DitherMode::Auto,
            dither_cond: true,
            preserve_zero_in_lossy: false,
            categorical_values: Vec::new(),
            preserve_signed_zero: None,
            valid_range: ValidRange::None,
            effort: Effort::Default,
            num_threads: 1,
        }
    }
}

impl EncodeConfig {
    /// Recommended `LPCodecD` preset (`Effort::Default`) enabling all verified framing, startup, short-gap,
    /// `DualEntropyHist` Rice/Subexp hybrid, `AdaptiveSignMagFast`, `IntMult` binary-GCD, sub-50%
    /// `+0.0f` exponent-squeeze, neighbor-match `Palette`, and closed-loop dither-conditioned defaults.
    pub fn lpcodecd_default() -> Self {
        Self {
            float_mode: FloatMode::AdaptiveSignMagFast,
            enable_rice: true,
            mag_corr_probe: true,
            startup_mode: StartupMode::StepDownLut31B,
            short_axis_ar1: true,
            robust_ols: true,
            adaptive_short_gap: true,
            palette_subchunk: true,
            int_gcd_scale: true,
            sub50_float_zero_bg: true,
            dither_mode: DitherMode::Auto,
            dither_cond: true,
            effort: Effort::Default,
            ..Self::default()
        }
    }

    pub fn lpcodecd_fast() -> Self {
        Self {
            order_strategy: OrderStrategy::GreedyCorr,
            robust_ols: false,
            effort: Effort::Fast,
            ..Self::lpcodecd_default()
        }
    }

    pub fn lpcodecd_best() -> Self {
        Self {
            order_strategy: OrderStrategy::Exhaustive,
            order_sample_subchunks: 4,
            effort: Effort::Best,
            ..Self::lpcodecd_default()
        }
    }

    pub fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = effort;
        match effort {
            Effort::Fast => {
                self.order_strategy = OrderStrategy::GreedyCorr;
                self.robust_ols = false;
            }
            Effort::Default => {}
            Effort::Best => {
                self.order_strategy = OrderStrategy::Exhaustive;
                self.order_sample_subchunks = 4;
            }
        }
        self
    }

    pub fn lpcodecd_with_threads(num_threads: usize) -> Self {
        Self {
            num_threads: num_threads.max(1),
            ..Self::lpcodecd_default()
        }
    }

    /// Builder helper setting signed integer `categorical_values` for integer `dtype`.
    pub fn with_categorical_ints(mut self, dtype: Dtype, values: &[i64]) -> Self {
        self.categorical_values = values
            .iter()
            .map(|&v| int_signed_to_raw(dtype, v))
            .collect();
        self
    }

    /// Builder helper setting raw bit-pattern `categorical_values`.
    pub fn with_categorical_raw_bits(mut self, raw_bits: &[u64]) -> Self {
        self.categorical_values = raw_bits.to_vec();
        self
    }
}

/// Decoded array returned by `decode_array`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedArray {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

/// Exact bit-budget breakdown across header and payload categories.
#[derive(Debug, Clone, Default)]
pub struct BitBreakdown {
    pub chunk_hdr_bits: usize,
    pub sc_mode_bits: usize,
    pub mask_bits: usize,
    pub bg_meta_bits: usize,
    pub float_meta_bits: usize,
    pub pass_hdr_bits: usize,
    pub corner_bits: usize,
    pub k_hdr_bits: usize,
    pub residual_bits: usize,
    pub raw_bits: usize,
}

impl BitBreakdown {
    pub fn add_assign(&mut self, other: &Self) {
        self.chunk_hdr_bits += other.chunk_hdr_bits;
        self.sc_mode_bits += other.sc_mode_bits;
        self.mask_bits += other.mask_bits;
        self.bg_meta_bits += other.bg_meta_bits;
        self.float_meta_bits += other.float_meta_bits;
        self.pass_hdr_bits += other.pass_hdr_bits;
        self.corner_bits += other.corner_bits;
        self.k_hdr_bits += other.k_hdr_bits;
        self.residual_bits += other.residual_bits;
        self.raw_bits += other.raw_bits;
    }

    pub fn non_payload_header_bits(&self) -> usize {
        self.chunk_hdr_bits
            + self.sc_mode_bits
            + self.bg_meta_bits
            + self.float_meta_bits
            + self.pass_hdr_bits
            + self.corner_bits
            + self.k_hdr_bits
    }

    pub fn total_bits(&self) -> usize {
        self.non_payload_header_bits() + self.mask_bits + self.residual_bits + self.raw_bits
    }
}

/// Summary metadata returned alongside encoded bytes.
#[derive(Debug, Clone)]
pub struct EncodeStats {
    pub chosen_plan: DimPlan,
    pub subchunk_shape: Vec<usize>,
    pub num_subchunks: usize,
    pub chunk_raw_bypass: bool,
    pub dither_chunk_key: Option<[u32; 4]>,
    pub mode_all_nodata: usize,
    pub mode_constant: usize,
    pub mode_palette: usize,
    pub mode_raw: usize,
    pub mode_lp: usize,
    pub mode_lossy: usize,
    pub mode_sign_mag: usize,
    pub bits: BitBreakdown,
}

/// Compute a balanced ND sub-chunk shape fitting within `target_elems`.
pub fn compute_subchunk_shape(shape: &[usize], target_elems: usize) -> Vec<usize> {
    let mut sc = shape.to_vec();
    if sc.is_empty() || target_elems == usize::MAX {
        return sc;
    }
    let target = target_elems.max(1);
    loop {
        let mut prod: u128 = 1;
        for &d in &sc {
            prod = prod.saturating_mul(d as u128);
        }
        if prod <= target as u128 {
            break;
        }
        // Halve the largest dimension (keeping short axes <= 4 intact while larger axes exist).
        let mut best_axis = 0usize;
        let mut best_len = 0usize;
        for (i, &d) in sc.iter().enumerate() {
            if d > best_len {
                best_len = d;
                best_axis = i;
            }
        }
        if best_len <= 1 {
            break;
        }
        sc[best_axis] = best_len.div_ceil(2);
    }
    sc
}

fn mad_rho_from_samples(global_vals: &mut [f64], axis_diffs: &mut [Vec<f64>]) -> Vec<f64> {
    let ndim = axis_diffs.len();
    let mut rhos = vec![0.0f64; ndim];
    if global_vals.len() < 4 {
        return rhos;
    }
    global_vals.sort_by(|a, b| a.total_cmp(b));
    let med = global_vals[global_vals.len() / 2];
    let mut abs_dev: Vec<f64> = global_vals.iter().map(|&v| (v - med).abs()).collect();
    abs_dev.sort_by(|a, b| a.total_cmp(b));
    let mad_global = {
        let m = abs_dev[abs_dev.len() / 2];
        if m > 0.0 {
            m
        } else {
            let q75 = global_vals[(global_vals.len() * 3) / 4];
            let q25 = global_vals[global_vals.len() / 4];
            let iqr = (q75 - q25) * 0.5;
            if iqr > 0.0 {
                iqr
            } else {
                (global_vals[global_vals.len() - 1] - global_vals[0]) * 0.25
            }
        }
    };
    if !(mad_global > 0.0) || !mad_global.is_finite() {
        return vec![1.0; ndim];
    }
    for d in 0..ndim {
        let diffs = &mut axis_diffs[d];
        if diffs.len() < 4 {
            rhos[d] = 0.0;
            continue;
        }
        diffs.sort_by(|a, b| a.total_cmp(b));
        let diff_scale = diffs[(diffs.len() * 6) / 10];
        let ratio = diff_scale / mad_global;
        rhos[d] = (1.0 - 0.5 * ratio * ratio).clamp(0.0, 1.0);
    }
    rhos
}

fn gcd_usize_probe(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Deterministic golden-ratio coprime step so `k * step mod num_elems` visits `MAX_PROBES`
/// distinct indices uniformly across every axis without power-of-two / composite-stride aliasing.
fn coprime_golden_step(num_elems: usize) -> usize {
    if num_elems <= 2 {
        return 1;
    }
    let approx = ((num_elems as f64) * 0.618_033_988_749_894_9).round() as usize;
    let base = approx.clamp(1, num_elems - 1);
    if gcd_usize_probe(base, num_elems) == 1 {
        return base;
    }
    let mut delta = 1usize;
    while delta < num_elems {
        if base + delta < num_elems && gcd_usize_probe(base + delta, num_elems) == 1 {
            return base + delta;
        }
        if base > delta && gcd_usize_probe(base - delta, num_elems) == 1 {
            return base - delta;
        }
        delta += 1;
    }
    1
}

/// Fast strided robust lag-1 correlation probe (60th-percentile / MAD ratio) to guide
/// correlation-aware sub-chunk shaping without power-of-two stride aliasing.
fn probe_axis_correlations(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    strides: &[usize],
    nodata: NodataValue,
    mag_corr_probe: bool,
) -> Vec<f64> {
    let ndim = shape.len();
    let num_elems: usize = shape.iter().product();
    if ndim <= 1 || num_elems == 0 {
        return vec![0.0f64; ndim];
    }

    const MAX_PROBES: usize = 4096;
    let n_probes = MAX_PROBES.min(num_elems);
    let step = if num_elems <= MAX_PROBES {
        1
    } else {
        coprime_golden_step(num_elems)
    };

    let mut global_vals: Vec<f64> = Vec::with_capacity(n_probes);
    let mut axis_diffs: Vec<Vec<f64>> = (0..ndim)
        .map(|_| Vec::with_capacity(n_probes))
        .collect();

    let want_mag = mag_corr_probe && dtype.is_float();
    let mag_mask = if dtype.is_float() {
        (1u64 << (dtype.bit_width() - 1)) - 1
    } else {
        0
    };
    let mut global_mags: Vec<f64> = if want_mag {
        Vec::with_capacity(n_probes)
    } else {
        Vec::new()
    };
    let mut axis_mag_diffs: Vec<Vec<f64>> = if want_mag {
        (0..ndim)
            .map(|_| Vec::with_capacity(n_probes))
            .collect()
    } else {
        Vec::new()
    };
    let mut n_neg = 0usize;
    let mut n_pos = 0usize;

    let read_val_and_mag = |idx: usize| -> Option<(f64, f64)> {
        let raw = read_raw_element(data, dtype, idx);
        if nodata.is_nodata_raw(dtype, raw) {
            return None;
        }
        if dtype.is_float() {
            let f = crate::dtype::raw_float_to_f64(dtype, raw);
            if !f.is_finite() {
                return None;
            }
            Some((f, (raw & mag_mask) as f64))
        } else {
            Some((int_raw_to_signed(dtype, raw) as f64, 0.0))
        }
    };

    let mut coord = vec![0usize; ndim];
    let mut probe = 0usize;
    let mut idx = 0usize;
    while probe < n_probes {
        if let Some((x, mx)) = read_val_and_mag(idx) {
            global_vals.push(x);
            if want_mag {
                global_mags.push(mx);
                if x < 0.0 {
                    n_neg += 1;
                } else if x > 0.0 {
                    n_pos += 1;
                }
            }
            let mut rem = idx;
            for d in 0..ndim {
                coord[d] = rem / strides[d];
                rem %= strides[d];
            }
            for d in 0..ndim {
                if coord[d] + 1 < shape[d]
                    && let Some((y, my)) = read_val_and_mag(idx + strides[d])
                {
                    axis_diffs[d].push((y - x).abs());
                    if want_mag {
                        axis_mag_diffs[d].push((my - mx).abs());
                    }
                }
            }
        }
        probe += 1;
        idx += step;
        if idx >= num_elems {
            idx -= num_elems;
        }
    }

    let mut rhos = mad_rho_from_samples(&mut global_vals, &mut axis_diffs);
    if want_mag && n_neg * 10 >= global_mags.len() && n_pos * 10 >= global_mags.len() {
        let mag_rhos = mad_rho_from_samples(&mut global_mags, &mut axis_mag_diffs);
        for d in 0..ndim {
            rhos[d] = rhos[d].max(mag_rhos[d]);
        }
    }
    rhos
}

/// Correlation-aware ND sub-chunk sizing: shrinks uncorrelated axes toward 1 and preserves
/// highly correlated axes at longer lengths inside the `target_elems` L1 budget.
pub fn compute_subchunk_shape_corr_aware(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    target_elems: usize,
) -> Vec<usize> {
    compute_subchunk_shape_corr_aware_inner(data, dtype, shape, nodata, target_elems, false, None)
}

fn compute_subchunk_shape_corr_aware_inner(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    target_elems: usize,
    mag_corr_probe: bool,
    max_sc: Option<&[usize]>,
) -> Vec<usize> {
    let ndim = shape.len();
    let mut init_sc = shape.to_vec();
    if let Some(ms) = max_sc {
        for (d, slot) in init_sc.iter_mut().enumerate() {
            if d < ms.len() && ms[d] >= 1 && *slot > ms[d] {
                *slot = ms[d];
            }
        }
    }
    if ndim <= 1 || target_elems == usize::MAX || shape.contains(&0) {
        return compute_subchunk_shape(&init_sc, target_elems);
    }
    let total: u128 = init_sc.iter().map(|&d| d as u128).product();
    if total <= target_elems.max(1) as u128 {
        return init_sc;
    }

    let strides = compute_strides(shape);
    let rhos = probe_axis_correlations(data, dtype, shape, &strides, nodata, mag_corr_probe);

    // Compute per-axis desired relative length scale from |rho_d|.
    let mut weights = vec![1.0f64; ndim];
    for d in 0..ndim {
        let r = rhos[d].abs();
        if r < 0.15 {
            // Weakly correlated / noisy axis (e.g. embedding dims): shrink aggressively toward 1.
            weights[d] = 0.05;
        } else {
            let rc = r.clamp(0.15, 0.998);
            weights[d] = (1.0 / (1.0 - rc)).sqrt();
        }
    }

    let target = target_elems.max(1) as u128;
    let mut sc = init_sc;
    loop {
        let prod: u128 = sc.iter().map(|&d| d as u128).product();
        if prod <= target {
            break;
        }
        let mut best_axis = None;
        let mut best_score = -1.0f64;
        for d in 0..ndim {
            if sc[d] <= 1 {
                continue;
            }
            let mut score = (sc[d] as f64) / weights[d];
            if shape[d] <= 8 && rhos[d].abs() >= 0.20 {
                score *= 0.1;
            }
            if score > best_score {
                best_score = score;
                best_axis = Some(d);
            }
        }
        let Some(ax) = best_axis else {
            break;
        };
        sc[ax] = if sc[ax] == 2 { 1 } else { sc[ax].div_ceil(2) };
    }
    sc
}

#[derive(Debug, Clone)]
struct Layer {
    start_axis: usize,
    vals: Vec<i64>,
    valid: Vec<bool>,
}

#[derive(Debug, Clone)]
enum BodyPass {
    Identity,
    Homogeneous(Ar2Coefs, i32, Ma2Coefs),
    /// Per-slice reference-band linear prediction `(ref_c, g)` for `c in 1..axis_len` (`0 <= ref_c < c`).
    Channel(Vec<(usize, i32)>),
}

#[derive(Debug, Clone)]
struct PassHeader {
    axis_len: usize,
    has_undiff: bool,
    use_delta: bool,
    body: BodyPass,
    undiff_coefs: Option<Ar2Coefs>,
    undiff_a1: i32,
    undiff_ma: Ma2Coefs,
}

fn layer_counts(vals: &[i64], valid: &[bool], eff_width: u32) -> ([u64; 65], usize) {
    let mut counts = [0u64; 65];
    if valid.last() == Some(&true)
        && let Some(first_ok) = valid.iter().position(|&v| v)
        && valid[first_ok..].iter().all(|&v| v)
    {
        let slice = &vals[first_ok..];
        for &v in slice {
            let d = signed_bit_depth(v).min(eff_width) as usize;
            counts[d] += 1;
        }
        return (counts, slice.len());
    }
    let mut n_valid = 0usize;
    for (&v, &ok) in vals.iter().zip(valid.iter()) {
        if ok {
            let d = signed_bit_depth(v).min(eff_width) as usize;
            counts[d] += 1;
            n_valid += 1;
        }
    }
    (counts, n_valid)
}

#[inline]
fn score_layer_cand_bits(layer: &Layer, eff_width: u32, k_min_eff: u32, allow_rice: bool) -> u64 {
    let (counts, n_valid) = layer_counts(&layer.vals, &layer.valid, eff_width);
    if n_valid == 0 {
        return 0;
    }
    let (_, body) = best_signed_subexp_k(&counts, eff_width, k_min_eff);
    let rice_hdr = if allow_rice { 1u64 } else { 0u64 };
    rice_hdr + (k_header_bits(eff_width, k_min_eff) as u64) + body
}

/// Returns `true` iff `valid` (shape `eff_shape`) contains at least one isolated invalid gap of
/// length `1` or `2` bounded by valid samples along any axis (`eff_shape[p] >= 3`), which is the
/// exact condition under which `ShortGapKalman` can differ from `ZeroReset`.
fn has_short_gap_1_or_2(valid: &[bool], eff_shape: &[usize]) -> bool {
    let n = valid.len();
    if n < 3 {
        return false;
    }
    for p in 0..eff_shape.len() {
        let axis_len = eff_shape[p];
        if axis_len < 3 {
            continue;
        }
        let inner: usize = eff_shape[p + 1..].iter().product();
        let block = axis_len * inner;
        let outer = n / block;
        for o in 0..outer {
            let base = o * block;
            let v_blk = &valid[base..base + block];
            if (v_blk[0] && v_blk.iter().all(|&v| v)) || (!v_blk[0] && !v_blk.iter().any(|&v| v)) {
                continue;
            }
            for i in 0..inner {
                let mut t = 1usize;
                while t + 1 < axis_len {
                    let idx = base + t * inner + i;
                    if !valid[idx] && valid[idx - inner] {
                        if valid[idx + inner]
                            || (t + 2 < axis_len && !valid[idx + inner] && valid[idx + 2 * inner])
                        {
                            return true;
                        }
                    }
                    t += 1;
                }
            }
        }
    }
    false
}

fn coef_bit_cost(coefs: Ar2Coefs, shift: u32) -> u64 {
    if coefs.c1 == 0 && coefs.c2 == 0 {
        return 1;
    }
    if shift == 4 {
        let dc2 = signed_bit_depth(coefs.c2 as i64).min(5);
        let b2 = crate::subexp::signed_subexp_len(dc2, 3, 5) as u64;
        if coefs.c2 == 15 {
            return 1 + b2;
        }
        let w1 = (33 - ((15 - coefs.c2) as u32).leading_zeros()).clamp(2, 6);
        let k1 = (w1 - 1).min(4);
        let d1 = signed_bit_depth((coefs.c1 - 1) as i64).min(w1);
        return 1 + b2 + (crate::subexp::signed_subexp_len(d1, k1, w1) as u64);
    }
    let k = shift.saturating_sub(1);
    let w1 = shift + 2;
    let w2 = shift + 1;
    let d1 = signed_bit_depth(coefs.c1 as i64).min(w1);
    let d2 = signed_bit_depth(coefs.c2 as i64).min(w2);
    1 + crate::subexp::signed_subexp_len(d1, k, w1) as u64
        + crate::subexp::signed_subexp_len(d2, k, w2) as u64
}

fn write_ar2_coefs(writer: &mut BitWriter, coefs: Option<Ar2Coefs>, shift: u32) {
    match coefs {
        None => writer.write_bit(false),
        Some(c) if c.c1 == 0 && c.c2 == 0 => writer.write_bit(false),
        Some(c) if shift == 4 => {
            writer.write_bit(true);
            write_signed_subexp(writer, c.c2 as i64, 3, 5);
            if c.c2 != 15 {
                let w1 = (33 - ((15 - c.c2) as u32).leading_zeros()).clamp(2, 6);
                let k1 = (w1 - 1).min(4);
                write_signed_subexp(writer, (c.c1 - 1) as i64, k1, w1);
            }
        }
        Some(c) => {
            writer.write_bit(true);
            let k = shift.saturating_sub(1);
            write_signed_subexp(writer, c.c1 as i64, k, shift + 2);
            write_signed_subexp(writer, c.c2 as i64, k, shift + 1);
        }
    }
}

fn read_ar2_coefs(reader: &mut BitReader<'_>, shift: u32) -> Result<Ar2Coefs, LpcodecError> {
    if !reader.read_bit()? {
        return Ok(Ar2Coefs::default());
    }
    if shift == 4 {
        let c2 = read_signed_subexp(reader, 3, 5)? as i32;
        if c2 == -16 {
            return Err(LpcodecError::InvalidHeader("c2 = -16 out of lossless Q4 triangle"));
        }
        let c1 = if c2 == 15 {
            0
        } else {
            let w1 = (33 - ((15 - c2) as u32).leading_zeros()).clamp(2, 6);
            let k1 = (w1 - 1).min(4);
            (read_signed_subexp(reader, k1, w1)? as i32) + 1
        };
        let s = sanitize_ar2(c1, c2, 4);
        if s.c1 != c1 || s.c2 != c2 {
            return Err(LpcodecError::InvalidHeader("unstable lossless Q4 AR(2) coefs"));
        }
        return Ok(s);
    }
    let k = shift.saturating_sub(1);
    let c1 = read_signed_subexp(reader, k, shift + 2)? as i32;
    let c2 = read_signed_subexp(reader, k, shift + 1)? as i32;
    Ok(sanitize_ar2(c1, c2, shift))
}

fn ma_bit_cost(ma: Ma2Coefs, ma_order: usize, shift: u32) -> u64 {
    if ma_order == 0 {
        return 0;
    }
    if ma.is_zero() {
        return 1;
    }
    let k = shift.saturating_sub(1);
    let w1 = shift + 2;
    let d1 = signed_bit_depth(ma.t1 as i64).min(w1);
    if ma_order == 1 {
        1 + crate::subexp::signed_subexp_len(d1, k, w1) as u64
    } else {
        let w2 = shift + 1;
        let d2 = signed_bit_depth(ma.t2 as i64).min(w2);
        1 + crate::subexp::signed_subexp_len(d1, k, w1) as u64
            + crate::subexp::signed_subexp_len(d2, k, w2) as u64
    }
}

fn write_ma_coefs(writer: &mut BitWriter, ma: Ma2Coefs, ma_order: usize, shift: u32) {
    if ma_order == 0 {
        return;
    }
    if ma.is_zero() {
        writer.write_bit(false);
        return;
    }
    writer.write_bit(true);
    let k = shift.saturating_sub(1);
    write_signed_subexp(writer, ma.t1 as i64, k, shift + 2);
    if ma_order >= 2 {
        write_signed_subexp(writer, ma.t2 as i64, k, shift + 1);
    }
}

fn read_ma_coefs(
    reader: &mut BitReader<'_>,
    ma_order: usize,
    shift: u32,
) -> Result<Ma2Coefs, LpcodecError> {
    if ma_order == 0 || !reader.read_bit()? {
        return Ok(Ma2Coefs::default());
    }
    let k = shift.saturating_sub(1);
    let t1 = read_signed_subexp(reader, k, shift + 2)? as i32;
    let t2 = if ma_order >= 2 {
        read_signed_subexp(reader, k, shift + 1)? as i32
    } else {
        0
    };
    Ok(sanitize_ma2(t1, t2, shift))
}

fn explicit_a1_bit_cost(coefs: Ar2Coefs, a1: i32, startup: StartupMode, shift: u32) -> u64 {
    if startup != StartupMode::Explicit1Lag || (coefs.c1 == 0 && coefs.c2 == 0) {
        return 0;
    }
    let sd = stepdown_ar2_to_ar1(coefs, shift);
    let da1 = sanitize_ar1_1lag(a1, shift) - sd;
    if da1 == 0 {
        1
    } else {
        let w = shift + 2;
        let k = 2.min(w - 1);
        let d = signed_bit_depth(da1 as i64).min(w);
        1 + crate::subexp::signed_subexp_len(d, k, w) as u64
    }
}

fn write_explicit_a1(
    writer: &mut BitWriter,
    coefs: Option<Ar2Coefs>,
    a1: i32,
    startup: StartupMode,
    shift: u32,
) {
    if startup != StartupMode::Explicit1Lag {
        return;
    }
    let Some(c) = coefs else {
        return;
    };
    if c.c1 == 0 && c.c2 == 0 {
        return;
    }
    let sd = stepdown_ar2_to_ar1(c, shift);
    let da1 = sanitize_ar1_1lag(a1, shift) - sd;
    if da1 == 0 {
        writer.write_bit(false);
    } else {
        writer.write_bit(true);
        let w = shift + 2;
        let k = 2.min(w - 1);
        write_signed_subexp(writer, da1 as i64, k, w);
    }
}

fn read_explicit_a1(
    reader: &mut BitReader<'_>,
    coefs: Ar2Coefs,
    startup: StartupMode,
    shift: u32,
) -> Result<i32, LpcodecError> {
    let sd = stepdown_ar2_to_ar1(coefs, shift);
    if startup != StartupMode::Explicit1Lag || (coefs.c1 == 0 && coefs.c2 == 0) {
        return Ok(sd);
    }
    if !reader.read_bit()? {
        return Ok(sd);
    }
    let w = shift + 2;
    let k = 2.min(w - 1);
    let da1 = read_signed_subexp(reader, k, w)? as i32;
    Ok(sanitize_ar1_1lag(sd.saturating_add(da1), shift))
}

/// Apply forward pure AR(2) / ARMA(2,2) pass in-place on `layer` along axis `p` of `eff_shape`.
#[allow(clippy::too_many_arguments)]
fn apply_ar2_forward_layer(
    layer: &mut Layer,
    eff_shape: &[usize],
    p: usize,
    coefs: Ar2Coefs,
    a1: i32,
    startup: StartupMode,
    ma: Ma2Coefs,
    shift: u32,
    eff_width: u32,
    shadow: ShadowMode,
) {
    if coefs.c1 == 0 && coefs.c2 == 0 && ma.is_zero() {
        return;
    }
    let axis_len = eff_shape[p];
    let inner: usize = eff_shape[p + 1..].iter().product();
    let block = axis_len * inner;
    let outer = layer.vals.len() / block;
    let a1_san = sanitize_ar1_1lag(a1, shift);
    for o in 0..outer {
        let base = o * block;
        let v_blk = &layer.valid[base..base + block];
        if !v_blk[0] && !v_blk.iter().any(|&v| v) {
            continue;
        }
        if ma.is_zero() && v_blk[0] && v_blk.iter().all(|&v| v) {
            let vals = &mut layer.vals[base..base + block];
            if inner >= 2 {
                for t in (2..axis_len).rev() {
                    let t_off = t * inner;
                    let p1_off = (t - 1) * inner;
                    let p2_off = (t - 2) * inner;
                    for i in 0..inner {
                        let pred =
                            predict_ar2(vals[p1_off + i], vals[p2_off + i], coefs, shift, eff_width);
                        vals[t_off + i] = wrap_sub(vals[t_off + i], pred, eff_width);
                    }
                }
                if axis_len >= 2 {
                    if startup == StartupMode::RawC1 {
                        for i in 0..inner {
                            let pred = predict_ar2(vals[i], 0, coefs, shift, eff_width);
                            vals[inner + i] = wrap_sub(vals[inner + i], pred, eff_width);
                        }
                    } else {
                        for i in 0..inner {
                            let pred = predict_gain(vals[i], a1_san, shift, eff_width);
                            vals[inner + i] = wrap_sub(vals[inner + i], pred, eff_width);
                        }
                    }
                }
            } else {
                // `inner == 1`: branchless register recurrence.
                if axis_len >= 2 {
                    let mut x2 = vals[0];
                    let s1 = vals[1];
                    let p1 = if startup == StartupMode::RawC1 {
                        predict_ar2(x2, 0, coefs, shift, eff_width)
                    } else {
                        predict_gain(x2, a1_san, shift, eff_width)
                    };
                    vals[1] = wrap_sub(s1, p1, eff_width);
                    let mut x1 = s1;
                    for item in vals.iter_mut().take(axis_len).skip(2) {
                        let s = *item;
                        let pred = predict_ar2(x1, x2, coefs, shift, eff_width);
                        *item = wrap_sub(s, pred, eff_width);
                        x2 = x1;
                        x1 = s;
                    }
                }
            }
            continue;
        }
        for i in 0..inner {
            let mut st =
                Ar2State::with_startup(coefs, a1, startup, ma, shift, eff_width, shadow);
            for t in 0..axis_len {
                let idx = base + t * inner + i;
                if layer.valid[idx] {
                    layer.vals[idx] = st.encode_valid(layer.vals[idx]);
                } else {
                    st.on_nodata();
                }
            }
        }
    }
}

/// Apply inverse pure AR(2) / ARMA(2,2) pass in-place on `layer` along axis `p` of `eff_shape`.
#[allow(clippy::too_many_arguments)]
fn apply_ar2_inverse_layer(
    layer: &mut Layer,
    eff_shape: &[usize],
    p: usize,
    coefs: Ar2Coefs,
    a1: i32,
    startup: StartupMode,
    ma: Ma2Coefs,
    shift: u32,
    eff_width: u32,
    shadow: ShadowMode,
) {
    if coefs.c1 == 0 && coefs.c2 == 0 && ma.is_zero() {
        return;
    }
    let axis_len = eff_shape[p];
    let inner: usize = eff_shape[p + 1..].iter().product();
    let block = axis_len * inner;
    let outer = layer.vals.len() / block;
    let a1_san = sanitize_ar1_1lag(a1, shift);
    for o in 0..outer {
        let base = o * block;
        let v_blk = &layer.valid[base..base + block];
        if !v_blk[0] && !v_blk.iter().any(|&v| v) {
            continue;
        }
        if ma.is_zero() && v_blk[0] && v_blk.iter().all(|&v| v) {
            let vals = &mut layer.vals[base..base + block];
            if inner >= 2 {
                if axis_len >= 2 {
                    if startup == StartupMode::RawC1 {
                        for i in 0..inner {
                            let pred = predict_ar2(vals[i], 0, coefs, shift, eff_width);
                            vals[inner + i] = wrap_add(pred, vals[inner + i], eff_width);
                        }
                    } else {
                        for i in 0..inner {
                            let pred = predict_gain(vals[i], a1_san, shift, eff_width);
                            vals[inner + i] = wrap_add(pred, vals[inner + i], eff_width);
                        }
                    }
                }
                for t in 2..axis_len {
                    let t_off = t * inner;
                    let p1_off = (t - 1) * inner;
                    let p2_off = (t - 2) * inner;
                    for i in 0..inner {
                        let pred =
                            predict_ar2(vals[p1_off + i], vals[p2_off + i], coefs, shift, eff_width);
                        vals[t_off + i] = wrap_add(pred, vals[t_off + i], eff_width);
                    }
                }
            } else if axis_len >= 2 {
                let mut x2 = vals[0];
                let p1 = if startup == StartupMode::RawC1 {
                    predict_ar2(x2, 0, coefs, shift, eff_width)
                } else {
                    predict_gain(x2, a1_san, shift, eff_width)
                };
                let mut x1 = wrap_add(p1, vals[1], eff_width);
                vals[1] = x1;
                for item in vals.iter_mut().take(axis_len).skip(2) {
                    let pred = predict_ar2(x1, x2, coefs, shift, eff_width);
                    let s = wrap_add(pred, *item, eff_width);
                    *item = s;
                    x2 = x1;
                    x1 = s;
                }
            }
            continue;
        }
        for i in 0..inner {
            let mut st =
                Ar2State::with_startup(coefs, a1, startup, ma, shift, eff_width, shadow);
            for t in 0..axis_len {
                let idx = base + t * inner + i;
                if layer.valid[idx] {
                    layer.vals[idx] = st.decode_valid(layer.vals[idx]);
                } else {
                    st.on_nodata();
                }
            }
        }
    }
}

/// Collect fibers from `layers` along axis `p` for ARMA fitting (capped to keep fitting fast).
fn collect_body_fibers(
    layers: &[Layer],
    eff_shape: &[usize],
    p: usize,
) -> Vec<(Vec<i64>, Vec<bool>)> {
    let axis_len = eff_shape[p];
    let inner: usize = eff_shape[p + 1..].iter().product();
    let block = axis_len * inner;
    let mut fibers = Vec::new();
    for layer in layers {
        let outer = layer.vals.len() / block;
        for o in 0..outer {
            let base = o * block;
            for i in 0..inner {
                let mut fv = Vec::with_capacity(axis_len);
                let mut fm = Vec::with_capacity(axis_len);
                for t in 0..axis_len {
                    let idx = base + t * inner + i;
                    fv.push(layer.vals[idx]);
                    fm.push(layer.valid[idx]);
                }
                fibers.push((fv, fm));
            }
        }
    }
    fibers
}

/// Collect first-order delta fibers from `undiff` along its leading axis for ARMA fitting.
fn collect_delta_fibers(
    undiff: &Layer,
    axis_len: usize,
    tail_len: usize,
    eff_width: u32,
) -> Vec<(Vec<i64>, Vec<bool>)> {
    let mut fibers = Vec::with_capacity(tail_len);
    for i in 0..tail_len {
        let mut dv = Vec::with_capacity(axis_len.saturating_sub(1));
        let mut dm = Vec::with_capacity(axis_len.saturating_sub(1));
        let mut prev: Option<(usize, i64)> = None;
        for t in 0..axis_len {
            let idx = t * tail_len + i;
            if undiff.valid[idx] {
                if let Some((pt, pv)) = prev {
                    if t == pt + 1 {
                        dv.push(wrap_sub(undiff.vals[idx], pv, eff_width));
                        dm.push(true);
                    } else {
                        dv.push(0);
                        dm.push(false);
                    }
                }
                prev = Some((t, undiff.vals[idx]));
            } else if prev.is_some() {
                dv.push(0);
                dm.push(false);
            }
        }
        if dv.len() >= 4 {
            fibers.push((dv, dm));
        }
    }
    fibers
}

/// Fit shared pure AR(2) candidate coefficients across all layers along axis `p` of `eff_shape`.
fn fit_body_ar2_cands(
    layers: &[Layer],
    eff_shape: &[usize],
    p: usize,
    shift: u32,
    interp_1gap: bool,
    short_axis_ar1: bool,
    robust_ols: bool,
) -> Vec<Ar2Coefs> {
    let axis_len = eff_shape[p];
    if axis_len < 2 || (axis_len < 3 && !short_axis_ar1) {
        return vec![Ar2Coefs::default()];
    }
    let inner: usize = eff_shape[p + 1..].iter().product();
    let block = axis_len * inner;
    let mut gram = Ar2Gram::new();
    let mut g1 = Ar1Gram::new();
    let mut fvals = vec![0i64; axis_len];
    let mut fvalid = vec![false; axis_len];
    for layer in layers {
        let outer = layer.vals.len() / block;
        for o in 0..outer {
            let base = o * block;
            let v_blk = &layer.valid[base..base + block];
            if !v_blk[0] && !v_blk.iter().any(|&v| v) {
                continue;
            }
            if axis_len >= 3 && v_blk[0] && v_blk.iter().all(|&v| v) {
                gram.push_block_all_valid(&layer.vals, base, axis_len, inner, robust_ols);
                continue;
            }
            for i in 0..inner {
                for t in 0..axis_len {
                    let idx = base + t * inner + i;
                    fvals[t] = layer.vals[idx];
                    fvalid[t] = layer.valid[idx];
                }
                if axis_len >= 3 {
                    gram.push_fiber(&fvals, &fvalid, interp_1gap);
                }
                if short_axis_ar1 {
                    g1.push_fiber_all_pairs(&fvals, &fvalid);
                }
            }
        }
    }
    let mut cands = Vec::with_capacity(3);
    if axis_len >= 3 && gram.count() >= 2 {
        let c_ols = gram.solve(shift);
        cands.push(c_ols);
        if robust_ols {
            let c_rob = gram.solve_robust(shift);
            if c_rob != c_ols {
                cands.push(c_rob);
            }
        }
    } else if short_axis_ar1 && g1.count() >= 2 {
        let c_ols = Ar2Coefs {
            c1: g1.solve(shift, false),
            c2: 0,
        };
        cands.push(c_ols);
        if robust_ols {
            let c_rob = Ar2Coefs {
                c1: g1.solve_robust(shift, false),
                c2: 0,
            };
            if c_rob != c_ols {
                cands.push(c_rob);
            }
        }
    } else {
        cands.push(Ar2Coefs::default());
    }
    if cands.iter().all(|c| c.c1 != 0 || c.c2 != 0) {
        cands.push(Ar2Coefs::default());
    }
    cands
}

/// Fit explicit 1-lag `a1` on strictly 1-lag body transitions along axis `p`.
fn fit_body_1lag_a1(layers: &[Layer], eff_shape: &[usize], p: usize, shift: u32) -> Option<i32> {
    let axis_len = eff_shape[p];
    if axis_len < 2 {
        return None;
    }
    let inner: usize = eff_shape[p + 1..].iter().product();
    let block = axis_len * inner;
    let mut g1 = Ar1Gram::new();
    let mut fvals = vec![0i64; axis_len];
    let mut fvalid = vec![false; axis_len];
    for layer in layers {
        let outer = layer.vals.len() / block;
        for o in 0..outer {
            let base = o * block;
            for i in 0..inner {
                for t in 0..axis_len {
                    let idx = base + t * inner + i;
                    fvals[t] = layer.vals[idx];
                    fvalid[t] = layer.valid[idx];
                }
                g1.push_fiber_1lag_only(&fvals, &fvalid);
            }
        }
    }
    if g1.count() >= 4 {
        Some(g1.solve(shift, false))
    } else {
        None
    }
}

#[inline]
fn channel_ref_idx_bits(c: usize) -> u32 {
    // Number of bits to index `0..(c - 1)` when `ref_c != c - 1` (`c >= 2`).
    if c <= 2 {
        0
    } else {
        usize::BITS - (c - 2).leading_zeros()
    }
}

pub(crate) fn channel_hdr_bit_cost(refs: &[(usize, i32)], c_len: usize, shift: u32) -> u64 {
    let has_non_adj = c_len >= 3
        && refs
            .iter()
            .enumerate()
            .any(|(idx, &(rc, g))| g != 0 && rc != idx);
    let mut bits = if c_len >= 3 { 1u64 } else { 0u64 };
    for (idx, &(rc, g)) in refs.iter().enumerate() {
        let c = idx + 1;
        if g == 0 {
            bits += 1;
        } else {
            let d = signed_bit_depth(g as i64).min(shift + 3);
            bits += 1 + crate::subexp::signed_subexp_len(d, shift, shift + 3) as u64;
            if has_non_adj && c >= 2 {
                bits += 1;
                if rc != c - 1 {
                    bits += channel_ref_idx_bits(c) as u64;
                }
            }
        }
    }
    bits
}

pub(crate) fn write_channel_refs(
    writer: &mut BitWriter,
    refs: &[(usize, i32)],
    c_len: usize,
    shift: u32,
) {
    let has_non_adj = c_len >= 3
        && refs
            .iter()
            .enumerate()
            .any(|(idx, &(rc, g))| g != 0 && rc != idx);
    if c_len >= 3 {
        writer.write_bit(has_non_adj);
    }
    for (idx, &(rc, g)) in refs.iter().enumerate() {
        let c = idx + 1;
        if g == 0 {
            writer.write_bit(false);
        } else {
            writer.write_bit(true);
            write_signed_subexp(writer, g as i64, shift, shift + 3);
            if has_non_adj && c >= 2 {
                let is_adj = rc == c - 1;
                writer.write_bit(is_adj);
                if !is_adj {
                    let nbits = channel_ref_idx_bits(c);
                    if nbits > 0 {
                        writer.write_bits(rc as u64, nbits);
                    }
                }
            }
        }
    }
}

pub(crate) fn read_channel_refs(
    reader: &mut BitReader<'_>,
    c_len: usize,
    shift: u32,
) -> Result<Vec<(usize, i32)>, LpcodecError> {
    let has_non_adj = if c_len >= 3 {
        reader.read_bit()?
    } else {
        false
    };
    let mut refs = Vec::with_capacity(c_len.saturating_sub(1));
    for c in 1..c_len {
        if !reader.read_bit()? {
            refs.push((c - 1, 0));
        } else {
            let g = read_signed_subexp(reader, shift, shift + 3)? as i32;
            let rc = if has_non_adj && c >= 2 {
                if reader.read_bit()? {
                    c - 1
                } else {
                    let nbits = channel_ref_idx_bits(c);
                    let r = if nbits > 0 {
                        reader.read_bits(nbits)? as usize
                    } else {
                        0
                    };
                    if r >= c - 1 {
                        return Err(LpcodecError::InvalidHeader(
                            "non-canonical or out-of-range channel ref_c",
                        ));
                    }
                    r
                }
            } else {
                c - 1
            };
            refs.push((rc, g));
        }
    }
    Ok(refs)
}

/// Fit per-slice reference-band cross-gain `(ref_c, g)` (`0 <= ref_c < c`, or `ref_c = c - 1` when `adj_only`) on the last axis `p == m - 1`.
fn fit_channel_gains(
    layers: &[Layer],
    c_len: usize,
    shift: u32,
    adj_only: bool,
) -> Vec<(usize, i32)> {
    debug_assert!(c_len <= MAX_CHANNEL_SLICES);
    let mut diag = [0.0f64; MAX_CHANNEL_SLICES];
    let mut cross = [0.0f64; MAX_CHANNEL_SLICES * MAX_CHANNEL_SLICES];
    let mut all_rows_uniform = true;
    let mut valid_rows = 0u64;

    'scan: for layer in layers {
        let outer = layer.vals.len() / c_len;
        for o in 0..outer {
            let base = o * c_len;
            let v_row = &layer.valid[base..base + c_len];
            let first = v_row[0];
            if !v_row.iter().all(|&v| v == first) {
                all_rows_uniform = false;
                break 'scan;
            }
            if !first {
                continue;
            }
            valid_rows += 1;
            let vals = &layer.vals[base..base + c_len];
            let mut vf = [0.0f64; MAX_CHANNEL_SLICES];
            for c in 0..c_len {
                let x = vals[c] as f64;
                vf[c] = x;
                diag[c] += x * x;
            }
            for r in 0..c_len {
                let xr = vf[r];
                let row_off = r * MAX_CHANNEL_SLICES;
                for c in (r + 1)..c_len {
                    cross[row_off + c] += xr * vf[c];
                }
            }
        }
    }

    if all_rows_uniform {
        let scale = (1u32 << shift) as f64;
        let max_g = (1i32 << (shift + 2)) - 1;
        let mut refs = Vec::with_capacity(c_len.saturating_sub(1));
        for c in 1..c_len {
            let eval_pair = |r: usize| -> (i32, f64) {
                let xx = diag[r];
                let yy = diag[c];
                let xy = cross[r * MAX_CHANNEL_SLICES + c];
                if valid_rows < 2 || !(xx > 0.0) || !xx.is_finite() {
                    return (0, 0.0);
                }
                let ratio = (xy / xx) * scale;
                let g = if !ratio.is_finite() {
                    0
                } else {
                    ratio
                        .round()
                        .clamp(i32::MIN as f64 + 1.0, i32::MAX as f64 - 1.0) as i32
                }
                .clamp(-max_g, max_g);
                let r2 = if yy > 0.0 && yy.is_finite() {
                    ((xy * xy) / (xx * yy)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (g, r2)
            };
            let (mut best_g, mut best_r2) = eval_pair(c - 1);
            let mut best_rc = c - 1;
            if !adj_only {
                for r in 0..(c - 1) {
                    let (gr, r2r) = eval_pair(r);
                    if gr != 0 && r2r > best_r2 + 0.03 {
                        best_rc = r;
                        best_g = gr;
                        best_r2 = r2r;
                    }
                }
            }
            refs.push((best_rc, best_g));
        }
        return refs;
    }

    let total_outer: usize = layers.iter().map(|l| l.vals.len() / c_len).sum();
    let mut slice_v = vec![Vec::with_capacity(total_outer); c_len];
    let mut slice_m = vec![Vec::with_capacity(total_outer); c_len];
    for layer in layers {
        let outer = layer.vals.len() / c_len;
        for o in 0..outer {
            let base = o * c_len;
            for c in 0..c_len {
                slice_v[c].push(layer.vals[base + c]);
                slice_m[c].push(layer.valid[base + c]);
            }
        }
    }

    let mut refs = Vec::with_capacity(c_len.saturating_sub(1));
    for c in 1..c_len {
        let (mut best_g, mut best_r2) =
            fit_cross_gain_and_r2(&slice_v[c - 1], &slice_m[c - 1], &slice_v[c], &slice_m[c], shift);
        let mut best_rc = c - 1;
        if !adj_only {
            for r in 0..(c - 1) {
                let (gr, r2r) = fit_cross_gain_and_r2(
                    &slice_v[r],
                    &slice_m[r],
                    &slice_v[c],
                    &slice_m[c],
                    shift,
                );
                if gr != 0 && r2r > best_r2 + 0.03 {
                    best_rc = r;
                    best_g = gr;
                    best_r2 = r2r;
                }
            }
        }
        refs.push((best_rc, best_g));
    }
    refs
}

fn apply_channel_forward_layer(
    layer: &mut Layer,
    c_len: usize,
    refs: &[(usize, i32)],
    shift: u32,
    eff_width: u32,
) {
    let outer = layer.vals.len() / c_len;
    for o in 0..outer {
        let base = o * c_len;
        let v_row = &layer.valid[base..base + c_len];
        if !v_row[0] && !v_row.iter().any(|&v| v) {
            continue;
        }
        if v_row[0] && v_row.iter().all(|&v| v) {
            let row = &mut layer.vals[base..base + c_len];
            for c in (1..c_len).rev() {
                let (rc, g) = refs[c - 1];
                if g != 0 {
                    let pred = predict_gain(row[rc], g, shift, eff_width);
                    row[c] = wrap_sub(row[c], pred, eff_width);
                }
            }
        } else {
            for c in (1..c_len).rev() {
                let (rc, g) = refs[c - 1];
                if g != 0 && layer.valid[base + c] && layer.valid[base + rc] {
                    let pred = predict_gain(layer.vals[base + rc], g, shift, eff_width);
                    layer.vals[base + c] = wrap_sub(layer.vals[base + c], pred, eff_width);
                }
            }
        }
    }
}

fn apply_channel_inverse_layer(
    layer: &mut Layer,
    c_len: usize,
    refs: &[(usize, i32)],
    shift: u32,
    eff_width: u32,
) {
    let outer = layer.vals.len() / c_len;
    for o in 0..outer {
        let base = o * c_len;
        let v_row = &layer.valid[base..base + c_len];
        if !v_row[0] && !v_row.iter().any(|&v| v) {
            continue;
        }
        if v_row[0] && v_row.iter().all(|&v| v) {
            let row = &mut layer.vals[base..base + c_len];
            for c in 1..c_len {
                let (rc, g) = refs[c - 1];
                if g != 0 {
                    let pred = predict_gain(row[rc], g, shift, eff_width);
                    row[c] = wrap_add(row[c], pred, eff_width);
                }
            }
        } else {
            for c in 1..c_len {
                let (rc, g) = refs[c - 1];
                if g != 0 && layer.valid[base + c] && layer.valid[base + rc] {
                    let pred = predict_gain(layer.vals[base + rc], g, shift, eff_width);
                    layer.vals[base + c] = wrap_add(layer.vals[base + c], pred, eff_width);
                }
            }
        }
    }
}

/// Fit delta-domain AR(2) candidate coefficients for `undiff` along its leading axis `eff_shape[p]`.
fn fit_undiff_delta_ar2_cands(
    undiff: &Layer,
    axis_len: usize,
    tail_len: usize,
    shift: u32,
    eff_width: u32,
    interp_1gap: bool,
    short_axis_ar1: bool,
    robust_ols: bool,
) -> Vec<Ar2Coefs> {
    if axis_len < 3 || (axis_len < 4 && !short_axis_ar1) {
        return vec![Ar2Coefs::default()];
    }
    let min_elems = if short_axis_ar1 && axis_len == 3 { 9 } else { 16 };
    if axis_len * tail_len < min_elems {
        return vec![Ar2Coefs::default()];
    }
    let mut gram = Ar2Gram::new();
    let mut g1 = Ar1Gram::new();
    if axis_len >= 4 && undiff.valid.first() == Some(&true) && undiff.valid.iter().all(|&v| v) {
        gram.push_delta_block_all_valid(&undiff.vals, axis_len, tail_len, eff_width, robust_ols);
    } else {
        let mut fvals = vec![0i64; axis_len];
        let mut fvalid = vec![false; axis_len];
        for i in 0..tail_len {
            for t in 0..axis_len {
                let idx = t * tail_len + i;
                fvals[t] = undiff.vals[idx];
                fvalid[t] = undiff.valid[idx];
            }
            if axis_len >= 4 {
                gram.push_delta_fiber(&fvals, &fvalid, eff_width, interp_1gap);
            }
            if short_axis_ar1 {
                g1.push_delta_fiber_all_pairs(&fvals, &fvalid, eff_width);
            }
        }
    }
    let mut cands = Vec::with_capacity(3);
    if axis_len >= 4 && gram.count() >= 2 {
        let c_ols = gram.solve(shift);
        cands.push(c_ols);
        if robust_ols {
            let c_rob = gram.solve_robust(shift);
            if c_rob != c_ols {
                cands.push(c_rob);
            }
        }
    } else if short_axis_ar1 && g1.count() >= 2 {
        let c_ols = Ar2Coefs {
            c1: g1.solve(shift, true),
            c2: 0,
        };
        cands.push(c_ols);
        if robust_ols {
            let c_rob = Ar2Coefs {
                c1: g1.solve_robust(shift, true),
                c2: 0,
            };
            if c_rob != c_ols {
                cands.push(c_rob);
            }
        }
    } else {
        cands.push(Ar2Coefs::default());
    }
    cands
}

/// Fit explicit 1-lag delta `a1` on strictly 1-lag delta transitions.
fn fit_delta_1lag_a1(
    undiff: &Layer,
    axis_len: usize,
    tail_len: usize,
    shift: u32,
    eff_width: u32,
) -> Option<i32> {
    if axis_len < 3 {
        return None;
    }
    let mut g1 = Ar1Gram::new();
    let mut fvals = vec![0i64; axis_len];
    let mut fvalid = vec![false; axis_len];
    for i in 0..tail_len {
        for t in 0..axis_len {
            let idx = t * tail_len + i;
            fvals[t] = undiff.vals[idx];
            fvalid[t] = undiff.valid[idx];
        }
        g1.push_delta_fiber_1lag_only(&fvals, &fvalid, eff_width);
    }
    if g1.count() >= 4 {
        Some(g1.solve(shift, true))
    } else {
        None
    }
}

/// Peel `undiff` (leading axis length `axis_len`, inner stride `tail_len`) into
/// `(next_undiff, body_p)` using Anchor + Delta + ARMA(2,2) / AR(2).
#[allow(clippy::too_many_arguments)]
fn peel_undiff_forward(
    undiff: &Layer,
    p: usize,
    axis_len: usize,
    tail_len: usize,
    coefs: Ar2Coefs,
    a1: i32,
    startup: StartupMode,
    ma: Ma2Coefs,
    shift: u32,
    eff_width: u32,
    shadow: ShadowMode,
) -> (Layer, Layer) {
    let mut next_vals = vec![0i64; tail_len];
    let mut next_valid = vec![false; tail_len];
    let mut body_vals = vec![0i64; axis_len * tail_len];
    let mut body_valid = vec![false; axis_len * tail_len];

    if ma.is_zero()
        && axis_len >= 1
        && tail_len >= 1
        && undiff.valid[0]
        && undiff.valid.iter().all(|&v| v)
    {
        let a1_san = sanitize_ar1_1lag(a1, shift);
        next_vals.copy_from_slice(&undiff.vals[..tail_len]);
        next_valid.fill(true);
        if axis_len >= 2 {
            body_valid[tail_len..].fill(true);
            let src = &undiff.vals;
            for i in 0..tail_len {
                body_vals[tail_len + i] = wrap_sub(src[tail_len + i], src[i], eff_width);
            }
            if axis_len >= 3 {
                if startup == StartupMode::RawC1 {
                    for i in 0..tail_len {
                        let d1 = body_vals[tail_len + i];
                        let pd = predict_ar2(d1, 0, coefs, shift, eff_width);
                        let pl = wrap_add(src[tail_len + i], pd, eff_width);
                        body_vals[2 * tail_len + i] =
                            wrap_sub(src[2 * tail_len + i], pl, eff_width);
                    }
                } else {
                    for i in 0..tail_len {
                        let d1 = body_vals[tail_len + i];
                        let pd = predict_gain(d1, a1_san, shift, eff_width);
                        let pl = wrap_add(src[tail_len + i], pd, eff_width);
                        body_vals[2 * tail_len + i] =
                            wrap_sub(src[2 * tail_len + i], pl, eff_width);
                    }
                }
            }
            for t in 3..axis_len {
                let t0 = t * tail_len;
                let t1 = (t - 1) * tail_len;
                let t2 = (t - 2) * tail_len;
                let t3 = (t - 3) * tail_len;
                let dst_row = &mut body_vals[t0..t0 + tail_len];
                for i in 0..tail_len {
                    let d1 = wrap_sub(src[t1 + i], src[t2 + i], eff_width);
                    let d2 = wrap_sub(src[t2 + i], src[t3 + i], eff_width);
                    let pd = predict_ar2(d1, d2, coefs, shift, eff_width);
                    let pl = wrap_add(src[t1 + i], pd, eff_width);
                    dst_row[i] = wrap_sub(src[t0 + i], pl, eff_width);
                }
            }
        }
        return (
            Layer {
                start_axis: p + 1,
                vals: next_vals,
                valid: next_valid,
            },
            Layer {
                start_axis: p,
                vals: body_vals,
                valid: body_valid,
            },
        );
    }

    for i in 0..tail_len {
        let mut first_t = None;
        for t in 0..axis_len {
            if undiff.valid[t * tail_len + i] {
                first_t = Some(t);
                break;
            }
        }
        let Some(t0) = first_t else {
            continue;
        };
        let anchor = undiff.vals[t0 * tail_len + i];
        next_vals[i] = anchor;
        next_valid[i] = true;
        let mut st =
            DeltaAr2State::with_startup(anchor, coefs, a1, startup, ma, shift, eff_width, shadow);
        for t in (t0 + 1)..axis_len {
            let idx = t * tail_len + i;
            if undiff.valid[idx] {
                body_vals[idx] = st.encode_valid(undiff.vals[idx]);
                body_valid[idx] = true;
            } else {
                st.on_nodata();
            }
        }
    }

    let next_undiff = Layer {
        start_axis: p + 1,
        vals: next_vals,
        valid: next_valid,
    };
    let body_p = Layer {
        start_axis: p,
        vals: body_vals,
        valid: body_valid,
    };
    (next_undiff, body_p)
}

/// Invert `peel_undiff_forward`, reconstructing `prev_undiff` from `(next_undiff, body_p)`
/// using the known validity mask `prev_valid`.
#[allow(clippy::too_many_arguments)]
fn peel_undiff_inverse(
    next_undiff: &Layer,
    body_p: &Layer,
    prev_valid: Vec<bool>,
    p: usize,
    axis_len: usize,
    tail_len: usize,
    coefs: Ar2Coefs,
    a1: i32,
    startup: StartupMode,
    ma: Ma2Coefs,
    shift: u32,
    eff_width: u32,
    shadow: ShadowMode,
) -> Layer {
    let mut prev_vals = vec![0i64; axis_len * tail_len];
    if ma.is_zero()
        && axis_len >= 1
        && tail_len >= 1
        && prev_valid[0]
        && prev_valid.iter().all(|&v| v)
        && next_undiff.valid.iter().all(|&v| v)
    {
        let a1_san = sanitize_ar1_1lag(a1, shift);
        prev_vals[..tail_len].copy_from_slice(&next_undiff.vals[..tail_len]);
        let bvals = &body_p.vals;
        if axis_len >= 2 {
            for i in 0..tail_len {
                prev_vals[tail_len + i] =
                    wrap_add(prev_vals[i], bvals[tail_len + i], eff_width);
            }
        }
        if axis_len >= 3 {
            if startup == StartupMode::RawC1 {
                for i in 0..tail_len {
                    let d1 = bvals[tail_len + i];
                    let pd = predict_ar2(d1, 0, coefs, shift, eff_width);
                    let pl = wrap_add(prev_vals[tail_len + i], pd, eff_width);
                    prev_vals[2 * tail_len + i] =
                        wrap_add(pl, bvals[2 * tail_len + i], eff_width);
                }
            } else {
                for i in 0..tail_len {
                    let d1 = bvals[tail_len + i];
                    let pd = predict_gain(d1, a1_san, shift, eff_width);
                    let pl = wrap_add(prev_vals[tail_len + i], pd, eff_width);
                    prev_vals[2 * tail_len + i] =
                        wrap_add(pl, bvals[2 * tail_len + i], eff_width);
                }
            }
        }
        for t in 3..axis_len {
            let t0 = t * tail_len;
            let t1 = (t - 1) * tail_len;
            let t2 = (t - 2) * tail_len;
            let t3 = (t - 3) * tail_len;
            for i in 0..tail_len {
                let d1 = wrap_sub(prev_vals[t1 + i], prev_vals[t2 + i], eff_width);
                let d2 = wrap_sub(prev_vals[t2 + i], prev_vals[t3 + i], eff_width);
                let pd = predict_ar2(d1, d2, coefs, shift, eff_width);
                let pl = wrap_add(prev_vals[t1 + i], pd, eff_width);
                prev_vals[t0 + i] = wrap_add(pl, bvals[t0 + i], eff_width);
            }
        }
        return Layer {
            start_axis: p,
            vals: prev_vals,
            valid: prev_valid,
        };
    }

    for i in 0..tail_len {
        if !next_undiff.valid[i] {
            continue;
        }
        let mut first_t = None;
        for t in 0..axis_len {
            if prev_valid[t * tail_len + i] {
                first_t = Some(t);
                break;
            }
        }
        let Some(t0) = first_t else {
            continue;
        };
        let anchor = next_undiff.vals[i];
        prev_vals[t0 * tail_len + i] = anchor;
        let mut st =
            DeltaAr2State::with_startup(anchor, coefs, a1, startup, ma, shift, eff_width, shadow);
        for t in (t0 + 1)..axis_len {
            let idx = t * tail_len + i;
            if prev_valid[idx] {
                prev_vals[idx] = st.decode_valid(body_p.vals[idx]);
            } else {
                st.on_nodata();
            }
        }
    }
    Layer {
        start_axis: p,
        vals: prev_vals,
        valid: prev_valid,
    }
}

/// Deterministic multi-axis 0-lag boundary / gap-jump mask over `layer_valid` (shape `eff_shape[start_axis..]`).
/// Returns `Some(margin)` iff both margin (`true`) and interior (`false`) have sufficient valid samples.
fn compute_layer_margin_mask(
    layer_valid: &[bool],
    start_axis: usize,
    eff_shape: &[usize],
    headers: &[PassHeader],
) -> Option<Vec<bool>> {
    let lshape = &eff_shape[start_axis..];
    if lshape.is_empty() || layer_valid.len() < 32 {
        return None;
    }
    let d_len = lshape.len();
    let mut active = vec![false; d_len];
    for lp in 0..d_len {
        let p = start_axis + lp;
        let hdr = &headers[p];
        if hdr.axis_len <= 1 {
            continue;
        }
        if lp == 0 {
            active[lp] = hdr.use_delta
                || hdr
                    .undiff_coefs
                    .is_some_and(|c| c.c1 != 0 || c.c2 != 0)
                || !hdr.undiff_ma.is_zero();
        } else {
            active[lp] = matches!(
                hdr.body,
                BodyPass::Homogeneous(c, _, ma) if c.c1 != 0 || c.c2 != 0 || !ma.is_zero()
            );
        }
    }
    if !active.iter().any(|&a| a) {
        return None;
    }
    let strides = compute_strides(lshape);
    let mut margin = vec![false; layer_valid.len()];
    let mut coord = vec![0usize; d_len];
    let mut n_margin = 0usize;
    let mut n_interior = 0usize;
    for (idx, &ok) in layer_valid.iter().enumerate() {
        if ok {
            let mut is_m = false;
            for lp in 0..d_len {
                if active[lp] && (coord[lp] == 0 || !layer_valid[idx - strides[lp]]) {
                    is_m = true;
                    break;
                }
            }
            if is_m {
                margin[idx] = true;
                n_margin += 1;
            } else {
                n_interior += 1;
            }
        }
        for lp in (0..d_len).rev() {
            coord[lp] += 1;
            if coord[lp] < lshape[lp] {
                break;
            }
            coord[lp] = 0;
        }
    }
    if n_margin >= 4 && n_interior >= 16 {
        Some(margin)
    } else {
        None
    }
}

/// Bit cost of delta-coding `dk = k_cur - k_prev` for per-slice `k[c]` (`0` -> 1 bit).
#[inline]
fn slice_k_delta_len(dk: i64, k_hdr_bits: u32) -> u64 {
    if dk == 0 {
        1
    } else {
        let w = (k_hdr_bits + 1).max(2);
        let sv = if dk > 0 { dk - 1 } else { dk };
        let d = signed_bit_depth(sv).min(w);
        1 + crate::subexp::signed_subexp_len(d, 1.min(w - 1), w) as u64
    }
}

#[inline]
fn write_slice_k_delta(writer: &mut BitWriter, dk: i64, k_delta_param: u32, k_delta_w: u32) {
    if dk == 0 {
        writer.write_bit(false);
    } else {
        writer.write_bit(true);
        let sv = if dk > 0 { dk - 1 } else { dk };
        write_signed_subexp(writer, sv, k_delta_param, k_delta_w);
    }
}

#[inline]
fn read_slice_k_delta(
    reader: &mut BitReader<'_>,
    k_delta_param: u32,
    k_delta_w: u32,
) -> Result<i64, LpcodecError> {
    if !reader.read_bit()? {
        Ok(0)
    } else {
        let sv = read_signed_subexp(reader, k_delta_param, k_delta_w)?;
        if sv >= 0 {
            sv.checked_add(1)
                .ok_or(LpcodecError::InvalidHeader("slice k delta overflow"))
        } else {
            Ok(sv)
        }
    }
}

/// Layer residual `k`-grouping mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SliceKMode {
    Single,
    LastAxis,
    FirstAxis,
}

/// Evaluate the bit cost of encoding one layer with single `k`, per-slice `k` on the last axis,
/// or per-slice `k` on the layer's leading axis (`layer.start_axis`), and (when `allow_rice`)
/// `Subexp(k)` vs `Rice(k)+Esc16`.
fn choose_layer_entropy(
    layer: &Layer,
    eff_shape: &[usize],
    eff_width: u32,
    k_min_eff: u32,
    allow_per_slice_k: bool,
    allow_rice: bool,
) -> (bool, SliceKMode, Vec<u32>, u64) {
    let k_hdr = k_header_bits(eff_width, k_min_eff);
    let rice_hdr_bits: u64 = if allow_rice { 1 } else { 0 };
    let layer_shape = &eff_shape[layer.start_axis..];
    let first_len = layer_shape.first().copied().unwrap_or(1);
    let last_len = layer_shape.last().copied().unwrap_or(1);
    let can_last = allow_per_slice_k && last_len >= 2 && last_len <= MAX_PER_SLICE_K;
    let can_first =
        allow_per_slice_k && layer_shape.len() >= 2 && first_len >= 2 && first_len <= MAX_PER_SLICE_K;
    let mode_hdr_bits: u64 = rice_hdr_bits
        + if can_last && can_first {
            2
        } else if can_last || can_first {
            1
        } else {
            0
        };

    if !allow_rice {
        let (counts, n_valid) = layer_counts(&layer.vals, &layer.valid, eff_width);
        if n_valid == 0 {
            return (false, SliceKMode::Single, vec![k_min_eff], 0);
        }
        let (single_k, single_body) = best_signed_subexp_k(&counts, eff_width, k_min_eff);
        let mut best_mode = SliceKMode::Single;
        let mut best_ks = vec![single_k];
        let mut best_total = mode_hdr_bits + k_hdr as u64 + single_body;

        let mut s_counts = [0u64; 65];
        if can_last {
            let outer = layer.vals.len() / last_len;
            let mut slice_ks = vec![k_min_eff; last_len];
            let mut total = mode_hdr_bits;
            let mut prev_k: Option<u32> = None;
            for c in 0..last_len {
                s_counts.fill(0);
                let mut s_valid = 0usize;
                for o in 0..outer {
                    let idx = o * last_len + c;
                    if layer.valid[idx] {
                        let d = signed_bit_depth(layer.vals[idx]).min(eff_width) as usize;
                        s_counts[d] += 1;
                        s_valid += 1;
                    }
                }
                if s_valid > 0 {
                    let (kc, bc) = best_signed_subexp_k(&s_counts, eff_width, k_min_eff);
                    slice_ks[c] = kc;
                    let hdr_cost = match prev_k {
                        None => k_hdr as u64,
                        Some(pk) => slice_k_delta_len(kc as i64 - pk as i64, k_hdr),
                    };
                    prev_k = Some(kc);
                    total += hdr_cost + bc;
                }
            }
            if total < best_total {
                best_mode = SliceKMode::LastAxis;
                best_ks = slice_ks;
                best_total = total;
            }
        }

        if can_first {
            let inner = layer.vals.len() / first_len;
            let mut slice_ks = vec![k_min_eff; first_len];
            let mut total = mode_hdr_bits;
            let mut prev_k: Option<u32> = None;
            for s in 0..first_len {
                s_counts.fill(0);
                let mut s_valid = 0usize;
                let base = s * inner;
                for i in 0..inner {
                    let idx = base + i;
                    if layer.valid[idx] {
                        let d = signed_bit_depth(layer.vals[idx]).min(eff_width) as usize;
                        s_counts[d] += 1;
                        s_valid += 1;
                    }
                }
                if s_valid > 0 {
                    let (kc, bc) = best_signed_subexp_k(&s_counts, eff_width, k_min_eff);
                    slice_ks[s] = kc;
                    let hdr_cost = match prev_k {
                        None => k_hdr as u64,
                        Some(pk) => slice_k_delta_len(kc as i64 - pk as i64, k_hdr),
                    };
                    prev_k = Some(kc);
                    total += hdr_cost + bc;
                }
            }
            if total < best_total {
                best_mode = SliceKMode::FirstAxis;
                best_ks = slice_ks;
                best_total = total;
            }
        }

        return (false, best_mode, best_ks, best_total);
    }

    // `allow_rice == true`: evaluate both Subexp(k) and Rice(k)+Esc16 via DualEntropyHist.
    let mut hist = DualEntropyHist::new(eff_width);
    if layer.valid.last() == Some(&true)
        && let Some(first_ok) = layer.valid.iter().position(|&v| v)
        && layer.valid[first_ok..].iter().all(|&v| v)
    {
        hist.push_slice(&layer.vals[first_ok..]);
    } else {
        for (&v, &ok) in layer.vals.iter().zip(layer.valid.iter()) {
            if ok {
                hist.push(v);
            }
        }
    }
    if hist.total() == 0 {
        return (false, SliceKMode::Single, vec![k_min_eff], 0);
    }
    let ((sk, sb), (rk, rb)) = hist.solve_both(k_min_eff);
    let mut best_rice = rb < sb;
    let mut best_mode = SliceKMode::Single;
    let mut best_ks = vec![if best_rice { rk } else { sk }];
    let mut best_total = mode_hdr_bits + k_hdr as u64 + sb.min(rb);

    if can_last {
        let outer = layer.vals.len() / last_len;
        let mut slice_hists = vec![DualEntropyHist::new(eff_width); last_len];
        for o in 0..outer {
            let base = o * last_len;
            let v_row = &layer.valid[base..base + last_len];
            if !v_row[0] && !v_row.iter().any(|&v| v) {
                continue;
            }
            let vals_row = &layer.vals[base..base + last_len];
            if v_row[0] && v_row.iter().all(|&v| v) {
                for c in 0..last_len {
                    slice_hists[c].push(vals_row[c]);
                }
            } else {
                for c in 0..last_len {
                    if v_row[c] {
                        slice_hists[c].push(vals_row[c]);
                    }
                }
            }
        }
        let mut sub_ks = vec![k_min_eff; last_len];
        let mut rice_ks = vec![k_min_eff; last_len];
        let mut sub_tot = mode_hdr_bits;
        let mut rice_tot = mode_hdr_bits;
        let mut prev_sk: Option<u32> = None;
        let mut prev_rk: Option<u32> = None;
        for (c, shist) in slice_hists.iter().enumerate() {
            if shist.total() > 0 {
                let ((ck_s, cb_s), (ck_r, cb_r)) = shist.solve_both(k_min_eff);
                sub_ks[c] = ck_s;
                rice_ks[c] = ck_r;
                let sh = match prev_sk {
                    None => k_hdr as u64,
                    Some(pk) => slice_k_delta_len(ck_s as i64 - pk as i64, k_hdr),
                };
                let rh = match prev_rk {
                    None => k_hdr as u64,
                    Some(pk) => slice_k_delta_len(ck_r as i64 - pk as i64, k_hdr),
                };
                prev_sk = Some(ck_s);
                prev_rk = Some(ck_r);
                sub_tot += sh + cb_s;
                rice_tot += rh + cb_r;
            }
        }
        if sub_tot < best_total {
            best_rice = false;
            best_mode = SliceKMode::LastAxis;
            best_ks = sub_ks;
            best_total = sub_tot;
        }
        if rice_tot < best_total {
            best_rice = true;
            best_mode = SliceKMode::LastAxis;
            best_ks = rice_ks;
            best_total = rice_tot;
        }
    }

    if can_first {
        let inner = layer.vals.len() / first_len;
        let mut sub_ks = vec![k_min_eff; first_len];
        let mut rice_ks = vec![k_min_eff; first_len];
        let mut sub_tot = mode_hdr_bits;
        let mut rice_tot = mode_hdr_bits;
        let mut prev_sk: Option<u32> = None;
        let mut prev_rk: Option<u32> = None;
        for s in 0..first_len {
            hist.reset(eff_width);
            let base = s * inner;
            for i in 0..inner {
                let idx = base + i;
                if layer.valid[idx] {
                    hist.push(layer.vals[idx]);
                }
            }
            if hist.total() > 0 {
                let ((ck_s, cb_s), (ck_r, cb_r)) = hist.solve_both(k_min_eff);
                sub_ks[s] = ck_s;
                rice_ks[s] = ck_r;
                let sh = match prev_sk {
                    None => k_hdr as u64,
                    Some(pk) => slice_k_delta_len(ck_s as i64 - pk as i64, k_hdr),
                };
                let rh = match prev_rk {
                    None => k_hdr as u64,
                    Some(pk) => slice_k_delta_len(ck_r as i64 - pk as i64, k_hdr),
                };
                prev_sk = Some(ck_s);
                prev_rk = Some(ck_r);
                sub_tot += sh + cb_s;
                rice_tot += rh + cb_r;
            }
        }
        if sub_tot < best_total {
            best_rice = false;
            best_mode = SliceKMode::FirstAxis;
            best_ks = sub_ks;
            best_total = sub_tot;
        }
        if rice_tot < best_total {
            best_rice = true;
            best_mode = SliceKMode::FirstAxis;
            best_ks = rice_ks;
            best_total = rice_tot;
        }
    }

    (best_rice, best_mode, best_ks, best_total)
}

/// Helper to copy all bits written to `src` into `dst`.
fn copy_bitwriter(dst: &mut BitWriter, src: BitWriter) {
    let bit_len = src.bit_len();
    let bytes = src.finish();
    let full_bytes = bit_len / 8;
    let rem_bits = (bit_len % 8) as u32;
    let mut i = 0;
    while i + 4 <= full_bytes {
        let word = u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        dst.write_bits(word as u64, 32);
        i += 4;
    }
    while i < full_bytes {
        dst.write_bits(bytes[i] as u64, 8);
        i += 1;
    }
    if rem_bits > 0 {
        dst.write_bits(bytes[full_bytes] as u64, rem_bits);
    }
}

/// Boyer-Moore majority vote over valid elements: returns `Some((bg_raw, bg_count))` if a single
/// raw bit pattern accounts for strictly more than 50% (and < 100%) of valid elements.
fn find_dominant_background(raw: &[u64], valid: &[bool]) -> Option<(u64, usize)> {
    let mut cand = 0u64;
    let mut vote = 0usize;
    let mut n_valid = 0usize;
    for (&r, &ok) in raw.iter().zip(valid.iter()) {
        if !ok {
            continue;
        }
        n_valid += 1;
        if vote == 0 {
            cand = r;
            vote = 1;
        } else if r == cand {
            vote += 1;
        } else {
            vote -= 1;
        }
    }
    if n_valid < 32 || vote == 0 {
        return None;
    }
    let mut count = 0usize;
    for (&r, &ok) in raw.iter().zip(valid.iter()) {
        if ok && r == cand {
            count += 1;
        }
    }
    if count * 2 > n_valid && count < n_valid {
        Some((cand, count))
    } else {
        None
    }
}

/// Encode the LP payload for one sub-chunk (already mapped to `vals`/`valid` in `eff_shape`)
/// into `writer` (starting after the 2-bit `SC_MODE_LP` flag).
#[allow(clippy::too_many_arguments)]
fn encode_subchunk_lp_body(
    writer: &mut BitWriter,
    vals: Vec<i64>,
    nodata_valid: &[bool],
    sem_cat_bits: Option<(&BitWriter, bool)>,
    eff_valid: Vec<bool>,
    bg_raw: Option<u64>,
    eff_shape: &[usize],
    dtype: Dtype,
    eff_width: u32,
    float_meta: Option<FloatTransformMeta>,
    nan_payloads: &[u64],
    ulp_errs: &[i64],
    float_signs: &[bool],
    has_nodata: bool,
    chunk_int_mult: Option<u64>,
    config: &EncodeConfig,
    bd: &mut BitBreakdown,
    entropy_acc: Option<&mut EvalAcc>,
) {
    if !matches!(config.nodata, NodataValue::None) {
        let b0 = writer.bit_len();
        writer.write_bit(has_nodata);
        bd.sc_mode_bits += writer.bit_len() - b0;
        if has_nodata {
            let bm = writer.bit_len();
            encode_mask(writer, nodata_valid, eff_shape, config.mask_coding);
            bd.mask_bits += writer.bit_len() - bm;
        }
    }

    let mut has_any_cat_overlay = false;
    if let Some((sw, any_cat)) = sem_cat_bits {
        let bm = writer.bit_len();
        writer.append_bitwriter(sw);
        bd.mask_bits += writer.bit_len() - bm;
        has_any_cat_overlay = any_cat;
    }
    let has_nodata_or_cat = has_nodata || has_any_cat_overlay;

    if config.dominant_bg {
        let bbg = writer.bit_len();
        if let Some(bg) = bg_raw {
            writer.write_bit(true);
            writer.write_bits(bg, dtype.bit_width());
            bd.bg_meta_bits += writer.bit_len() - bbg;
            let bm = writer.bit_len();
            encode_mask(writer, &eff_valid, eff_shape, config.mask_coding);
            bd.mask_bits += writer.bit_len() - bm;
        } else {
            writer.write_bit(false);
            bd.bg_meta_bits += writer.bit_len() - bbg;
        }
    }

    if let Some(fmeta) = float_meta {
        let bf = writer.bit_len();
        let has_nan_nodata = has_nodata && matches!(config.nodata, NodataValue::FloatNaN);
        fmeta.write(writer, dtype, has_nan_nodata);
        bd.float_meta_bits += writer.bit_len() - bf;
        if has_nan_nodata && !fmeta.all_nans_canonical {
            let br = writer.bit_len();
            write_nan_payloads(writer, nan_payloads, dtype.bit_width());
            bd.residual_bits += writer.bit_len() - br;
        }
        if fmeta.kind == FloatEncodingKind::DecimalScale && !fmeta.all_ulp_zero {
            let w = dtype.bit_width();
            let mut ucounts = [0u64; 65];
            for (&e, &ok) in ulp_errs.iter().zip(eff_valid.iter()) {
                if ok {
                    let d = signed_bit_depth(e).min(w) as usize;
                    ucounts[d] += 1;
                }
            }
            let (k_ulp, _) = best_signed_subexp_k(&ucounts, w, 0);
            let bk = writer.bit_len();
            writer.write_bits(k_ulp as u64, k_header_bits(w, 0));
            bd.k_hdr_bits += writer.bit_len() - bk;
            let br = writer.bit_len();
            for (&e, &ok) in ulp_errs.iter().zip(eff_valid.iter()) {
                if ok {
                    write_signed_subexp(writer, e, k_ulp, w);
                }
            }
            bd.residual_bits += writer.bit_len() - br;
        }
        if fmeta.kind == FloatEncodingKind::SignSplitCenteredMag {
            let bs = writer.bit_len();
            let n_fg_valid = eff_valid.iter().filter(|&&v| v).count();
            if n_fg_valid == eff_valid.len() {
                encode_mask(writer, float_signs, eff_shape, config.mask_coding);
            } else if n_fg_valid > 0 {
                encode_mask(writer, float_signs, &[n_fg_valid], config.mask_coding);
            }
            bd.mask_bits += writer.bit_len() - bs;
        }
    }

    let mut active_vals = vals;
    let mut active_eff_width = eff_width;
    if config.int_gcd_scale && !dtype.is_float() {
        if let Some((base, mult, q_vals, q_width)) =
            detect_int_gcd_scale(&active_vals, &eff_valid, eff_width)
        {
            // Compete `IntMult + LP` against plain `LP` so `IntMult` never expands small blocks.
            let mut w_plain = BitWriter::new();
            let mut bd_plain = BitBreakdown::default();
            w_plain.write_bit(false);
            bd_plain.bg_meta_bits += 1;
            encode_subchunk_lp_shadow_and_cascade(
                &mut w_plain,
                active_vals.clone(),
                eff_valid.clone(),
                eff_shape,
                eff_width,
                has_nodata_or_cat,
                false,
                config,
                &mut bd_plain,
                None,
            );

            let mut w_gcd = BitWriter::new();
            let mut bd_gcd = BitBreakdown::default();
            let b0_g = w_gcd.bit_len();
            w_gcd.write_bit(true);
            w_gcd.write_bits((base as u64) & dtype.width_mask(), eff_width);
            write_unsigned_subexp(&mut w_gcd, (q_width - 2) as u64, 3, 6);
            if let Some(cm) = chunk_int_mult {
                if mult == cm {
                    w_gcd.write_bit(true);
                } else {
                    w_gcd.write_bit(false);
                    write_unsigned_subexp(&mut w_gcd, mult - 2, 4, 64);
                }
            } else {
                write_unsigned_subexp(&mut w_gcd, mult - 2, 4, 64);
            }
            bd_gcd.bg_meta_bits += w_gcd.bit_len() - b0_g;
            let skip_zero_corner = eff_valid.first() == Some(&true);
            let mut ent_gcd = entropy_acc.as_deref().map(EvalAcc::empty_like);
            encode_subchunk_lp_shadow_and_cascade(
                &mut w_gcd,
                q_vals,
                eff_valid.clone(),
                eff_shape,
                q_width,
                has_nodata_or_cat,
                skip_zero_corner,
                config,
                &mut bd_gcd,
                ent_gcd.as_mut(),
            );
            if w_gcd.bit_len() < w_plain.bit_len() {
                bd.add_assign(&bd_gcd);
                if let (Some(acc), Some(ref e)) = (entropy_acc, ent_gcd) {
                    acc.add_assign(e);
                }
                copy_bitwriter(writer, w_gcd);
                return;
            }
            if entropy_acc.is_none() {
                bd.add_assign(&bd_plain);
                copy_bitwriter(writer, w_plain);
                return;
            }
            // Fall through with `has_gcd = false` only when `entropy_acc` is requested.
        }
        writer.write_bit(false);
        bd.bg_meta_bits += 1;
    }

    let _ = (&mut active_vals, &mut active_eff_width);
    encode_subchunk_lp_shadow_and_cascade(
        writer,
        active_vals,
        eff_valid,
        eff_shape,
        active_eff_width,
        has_nodata_or_cat,
        false,
        config,
        bd,
        entropy_acc,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_subchunk_lp_shadow_and_cascade(
    writer: &mut BitWriter,
    vals: Vec<i64>,
    eff_valid: Vec<bool>,
    eff_shape: &[usize],
    eff_width: u32,
    has_nodata: bool,
    skip_zero_corner_anchor: bool,
    config: &EncodeConfig,
    bd: &mut BitBreakdown,
    entropy_acc: Option<&mut EvalAcc>,
) {
    let has_any_invalid = eff_valid.iter().any(|&v| !v);
    if config.adaptive_short_gap && has_nodata {
        if has_any_invalid
            && config.shadow_mode != ShadowMode::ShortGapKalman
            && config.effort != Effort::Fast
            && has_short_gap_1_or_2(&eff_valid, eff_shape)
        {
            let mut w_zero = BitWriter::new();
            let mut bd_zero = BitBreakdown::default();
            let mut ent_zero = entropy_acc.as_deref().map(EvalAcc::empty_like);
            encode_subchunk_lp_cascade_tail(
                &mut w_zero,
                vals.clone(),
                eff_valid.clone(),
                eff_shape,
                eff_width,
                config.shadow_mode,
                skip_zero_corner_anchor,
                config,
                &mut bd_zero,
                ent_zero.as_mut(),
            );
            let mut w_sg = BitWriter::new();
            let mut bd_sg = BitBreakdown::default();
            let mut ent_sg = entropy_acc.as_deref().map(EvalAcc::empty_like);
            encode_subchunk_lp_cascade_tail(
                &mut w_sg,
                vals,
                eff_valid,
                eff_shape,
                eff_width,
                ShadowMode::ShortGapKalman,
                skip_zero_corner_anchor,
                config,
                &mut bd_sg,
                ent_sg.as_mut(),
            );
            if w_sg.bit_len() < w_zero.bit_len() {
                writer.write_bit(true);
                bd.sc_mode_bits += 1;
                bd.add_assign(&bd_sg);
                if let (Some(acc), Some(ref e)) = (entropy_acc, ent_sg) {
                    acc.add_assign(e);
                }
                copy_bitwriter(writer, w_sg);
            } else {
                writer.write_bit(false);
                bd.sc_mode_bits += 1;
                bd.add_assign(&bd_zero);
                if let (Some(acc), Some(ref e)) = (entropy_acc, ent_zero) {
                    acc.add_assign(e);
                }
                copy_bitwriter(writer, w_zero);
            }
            return;
        }
        writer.write_bit(false);
        bd.sc_mode_bits += 1;
    }

    encode_subchunk_lp_cascade_tail(
        writer,
        vals,
        eff_valid,
        eff_shape,
        eff_width,
        config.shadow_mode,
        skip_zero_corner_anchor,
        config,
        bd,
        entropy_acc,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_subchunk_lp_cascade_tail(
    writer: &mut BitWriter,
    vals: Vec<i64>,
    eff_valid: Vec<bool>,
    eff_shape: &[usize],
    eff_width: u32,
    eff_shadow: ShadowMode,
    skip_zero_corner_anchor: bool,
    config: &EncodeConfig,
    bd: &mut BitBreakdown,
    mut entropy_acc: Option<&mut EvalAcc>,
) {
    let m = eff_shape.len();
    let shift = config.coef_shift;
    let ma_order = config.kalman_ma.order();
    let startup = config.startup_mode;
    let k_min_eff = config.k_min.min(eff_width - 1);
    let k_hdr_bits = k_header_bits(eff_width, k_min_eff);

    let mut undiff: Option<Layer> = Some(Layer {
        start_axis: 0,
        vals,
        valid: eff_valid,
    });
    let mut diff_layers: Vec<Layer> = Vec::new();
    let mut headers: Vec<PassHeader> = Vec::with_capacity(m);

    for p in 0..m {
        let axis_len = eff_shape[p];
        let tail_len: usize = eff_shape[p + 1..].iter().product();
        if axis_len <= 1 {
            if let Some(ref mut u) = undiff {
                u.start_axis = p + 1;
            }
            headers.push(PassHeader {
                axis_len,
                has_undiff: undiff.is_some(),
                use_delta: false,
                body: BodyPass::Identity,
                undiff_coefs: None,
                undiff_a1: 0,
                undiff_ma: Ma2Coefs::default(),
            });
            continue;
        }

        // Helper to fit homogeneous AR(2) vs steady-state Kalman ARMA(2, ma_order) on `diff_layers`.
        let fit_best_body_homo = |layers: &[Layer]| -> (Ar2Coefs, i32, Ma2Coefs, Vec<Layer>, u64) {
            let score_layers = |ls: &[Layer]| -> u64 {
                if config.effort == Effort::Best {
                    ls.iter()
                        .map(|l| {
                            choose_layer_entropy(
                                l,
                                eff_shape,
                                eff_width,
                                k_min_eff,
                                false,
                                config.enable_rice,
                            )
                            .3
                        })
                        .sum()
                } else {
                    ls.iter()
                        .map(|l| score_layer_cand_bits(l, eff_width, k_min_eff, config.enable_rice))
                        .sum()
                }
            };
            let eval_homo = |c: Ar2Coefs, a1: i32, ma: Ma2Coefs| -> (Vec<Layer>, u64) {
                if c.c1 == 0 && c.c2 == 0 && ma.is_zero() {
                    let cost = coef_bit_cost(c, shift)
                        + explicit_a1_bit_cost(c, a1, startup, shift)
                        + ma_bit_cost(ma, ma_order, shift)
                        + score_layers(layers);
                    return (Vec::new(), cost);
                }
                let mut trial = layers.to_vec();
                for l in &mut trial {
                    apply_ar2_forward_layer(
                        l,
                        eff_shape,
                        p,
                        c,
                        a1,
                        startup,
                        ma,
                        shift,
                        eff_width,
                        eff_shadow,
                    );
                }
                let cost: u64 = coef_bit_cost(c, shift)
                    + explicit_a1_bit_cost(c, a1, startup, shift)
                    + ma_bit_cost(ma, ma_order, shift)
                    + score_layers(&trial);
                (trial, cost)
            };

            let eff_robust = config.robust_ols && config.effort != Effort::Fast;
            let cands = fit_body_ar2_cands(
                layers,
                eff_shape,
                p,
                shift,
                config.ols_interp_1gap,
                config.short_axis_ar1,
                eff_robust,
            );
            let a1_sd0 = stepdown_ar2_for_mode(cands[0], shift, startup);
            let (mut best_layers, mut best_cost) =
                eval_homo(cands[0], a1_sd0, Ma2Coefs::default());
            let mut best_ar = cands[0];
            let mut best_a1 = a1_sd0;
            let mut best_ma = Ma2Coefs::default();

            for &c in &cands[1..] {
                let a1_sd = stepdown_ar2_for_mode(c, shift, startup);
                let (trial, cost) = eval_homo(c, a1_sd, Ma2Coefs::default());
                let better = if c.c1 == 0 && c.c2 == 0 {
                    cost <= best_cost
                } else {
                    cost < best_cost
                };
                if better {
                    best_ar = c;
                    best_a1 = a1_sd;
                    best_ma = Ma2Coefs::default();
                    best_layers = trial;
                    best_cost = cost;
                }
            }

            if startup == StartupMode::Explicit1Lag
                && (best_ar.c1 != 0 || best_ar.c2 != 0)
                && let Some(a1_fit) = fit_body_1lag_a1(layers, eff_shape, p, shift)
                && a1_fit != best_a1
            {
                let (trial, cost) = eval_homo(best_ar, a1_fit, Ma2Coefs::default());
                if cost < best_cost {
                    best_a1 = a1_fit;
                    best_layers = trial;
                    best_cost = cost;
                }
            }

            if ma_order > 0 && axis_len >= 4 {
                let fibers = collect_body_fibers(layers, eff_shape, p);
                let (c_arma, ma_arma) = fit_arma2_fibers(&fibers, ma_order, shift);
                if !ma_arma.is_zero() {
                    let a1_sd = stepdown_ar2_for_mode(c_arma, shift, startup);
                    let (trial, cost) = eval_homo(c_arma, a1_sd, ma_arma);
                    if cost < best_cost {
                        best_ar = c_arma;
                        best_a1 = a1_sd;
                        best_ma = ma_arma;
                        best_layers = trial;
                        best_cost = cost;
                    }
                }
            }
            if best_layers.is_empty() && !layers.is_empty() {
                best_layers = layers.to_vec();
            }
            (best_ar, best_a1, best_ma, best_layers, best_cost)
        };

        // 1. Transform already-differentiated layers along axis p.
        let can_channel = p + 1 == m
            && axis_len <= MAX_CHANNEL_SLICES
            && !diff_layers.is_empty()
            && !matches!(
                config.channel_mode,
                ChannelMode::Off | ChannelMode::PerSliceKOnly
            );
        let ch_adj_only = matches!(config.channel_mode, ChannelMode::AdjacentOnly);

        let body_pass = if diff_layers.is_empty() {
            BodyPass::Identity
        } else if !can_channel {
            let (coefs, a1, ma, transformed, _) = fit_best_body_homo(&diff_layers);
            diff_layers = transformed;
            if coefs.c1 == 0 && coefs.c2 == 0 && ma.is_zero() {
                BodyPass::Identity
            } else {
                BodyPass::Homogeneous(coefs, a1, ma)
            }
        } else if matches!(config.channel_mode, ChannelMode::Force) {
            let gains = fit_channel_gains(&diff_layers, axis_len, shift, ch_adj_only);
            for layer in &mut diff_layers {
                apply_channel_forward_layer(layer, axis_len, &gains, shift, eff_width);
            }
            BodyPass::Channel(gains)
        } else {
            // Auto / AdjacentOnly: compare homogeneous AR(2)/ARMA vs per-slice cross-gain on `diff_layers`.
            let (coefs_h, a1_h, ma_h, trial_h, _) = fit_best_body_homo(&diff_layers);
            let cost_h: u64 = coef_bit_cost(coefs_h, shift)
                + explicit_a1_bit_cost(coefs_h, a1_h, startup, shift)
                + ma_bit_cost(ma_h, ma_order, shift)
                + trial_h
                    .iter()
                    .map(|l| {
                        choose_layer_entropy(
                            l,
                            eff_shape,
                            eff_width,
                            k_min_eff,
                            true,
                            config.enable_rice,
                        )
                        .3
                    })
                    .sum::<u64>();

            let gains = fit_channel_gains(&diff_layers, axis_len, shift, ch_adj_only);
            let mut trial_c = diff_layers.clone();
            for layer in &mut trial_c {
                apply_channel_forward_layer(layer, axis_len, &gains, shift, eff_width);
            }
            let gain_hdr = channel_hdr_bit_cost(&gains, axis_len, shift);
            let cost_c: u64 = gain_hdr
                + trial_c
                    .iter()
                    .map(|l| {
                        choose_layer_entropy(
                            l,
                            eff_shape,
                            eff_width,
                            k_min_eff,
                            true,
                            config.enable_rice,
                        )
                        .3
                    })
                    .sum::<u64>();

            if cost_c < cost_h {
                diff_layers = trial_c;
                BodyPass::Channel(gains)
            } else {
                diff_layers = trial_h;
                if coefs_h.c1 == 0 && coefs_h.c2 == 0 && ma_h.is_zero() {
                    BodyPass::Identity
                } else {
                    BodyPass::Homogeneous(coefs_h, a1_h, ma_h)
                }
            }
        };

        // 2. Transform undifferentiated anchor layer along axis p.
        let mut has_undiff_here = false;
        let mut use_delta = false;
        let mut undiff_coefs = None;
        let mut undiff_a1 = 0i32;
        let mut undiff_ma = Ma2Coefs::default();

        if let Some(u) = undiff.take() {
            has_undiff_here = true;
            // Fit OLS delta-domain AR(2), exact 2nd-order difference (c1 = D, c2 = 0),
            // and (when kalman_ma != Off) ARMA(2, ma_order) + Local-Level Kalman candidates.
            let best_delta_coefs =
                |u_layer: &Layer| -> (Ar2Coefs, i32, Ma2Coefs, Layer, Layer, u64) {
                    let eval_cand = |c: Ar2Coefs, a1: i32, ma: Ma2Coefs| -> (Layer, Layer, u64) {
                        let (nu, b) = peel_undiff_forward(
                            u_layer,
                            p,
                            axis_len,
                            tail_len,
                            c,
                            a1,
                            startup,
                            ma,
                            shift,
                            eff_width,
                            eff_shadow,
                        );
                        let body_bits = if config.effort == Effort::Best {
                            choose_layer_entropy(
                                &b,
                                eff_shape,
                                eff_width,
                                k_min_eff,
                                false,
                                config.enable_rice,
                            )
                            .3
                        } else {
                            score_layer_cand_bits(&b, eff_width, k_min_eff, config.enable_rice)
                        };
                        let bits = coef_bit_cost(c, shift)
                            + explicit_a1_bit_cost(c, a1, startup, shift)
                            + ma_bit_cost(ma, ma_order, shift)
                            + body_bits;
                        (nu, b, bits)
                    };

                    let eff_robust = config.robust_ols && config.effort != Effort::Fast;
                    let mut cands = fit_undiff_delta_ar2_cands(
                        u_layer,
                        axis_len,
                        tail_len,
                        shift,
                        eff_width,
                        config.ols_interp_1gap,
                        config.short_axis_ar1,
                        eff_robust,
                    );
                    let c_d2 = Ar2Coefs {
                        c1: 1i32 << shift,
                        c2: 0,
                    };
                    let min_d2_len = if config.short_axis_ar1 { 3 } else { 4 };
                    if axis_len >= min_d2_len && !cands.contains(&c_d2) {
                        cands.push(c_d2);
                    }

                    let a1_0 = stepdown_ar2_for_mode(cands[0], shift, startup);
                    let (mut best_nu, mut best_b, mut best_bits) =
                        eval_cand(cands[0], a1_0, Ma2Coefs::default());
                    let mut best_c = cands[0];
                    let mut best_a1 = a1_0;
                    let mut best_ma = Ma2Coefs::default();

                    for &c in &cands[1..] {
                        let a1_sd = stepdown_ar2_for_mode(c, shift, startup);
                        let (nu2, b2, bits2) = eval_cand(c, a1_sd, Ma2Coefs::default());
                        if bits2 < best_bits {
                            best_c = c;
                            best_a1 = a1_sd;
                            best_ma = Ma2Coefs::default();
                            best_nu = nu2;
                            best_b = b2;
                            best_bits = bits2;
                        }
                    }

                    if startup == StartupMode::Explicit1Lag
                        && (best_c.c1 != 0 || best_c.c2 != 0)
                        && let Some(a1_fit) =
                            fit_delta_1lag_a1(u_layer, axis_len, tail_len, shift, eff_width)
                        && a1_fit != best_a1
                    {
                        let (nu_e, b_e, bits_e) = eval_cand(best_c, a1_fit, Ma2Coefs::default());
                        if bits_e < best_bits {
                            best_a1 = a1_fit;
                            best_nu = nu_e;
                            best_b = b_e;
                            best_bits = bits_e;
                        }
                    }

                    if ma_order > 0 && axis_len >= 4 && axis_len * tail_len >= 16 {
                        let dfibers = collect_delta_fibers(u_layer, axis_len, tail_len, eff_width);
                        let (c_arma, ma_arma) = fit_arma2_fibers(&dfibers, ma_order, shift);
                        if !ma_arma.is_zero() {
                            let a1_sd = stepdown_ar2_for_mode(c_arma, shift, startup);
                            let (nu_a, b_a, bits_a) = eval_cand(c_arma, a1_sd, ma_arma);
                            if bits_a < best_bits {
                                best_c = c_arma;
                                best_a1 = a1_sd;
                                best_ma = ma_arma;
                                best_nu = nu_a;
                                best_b = b_a;
                                best_bits = bits_a;
                            }
                        }

                        let d = 1i32 << shift;
                        for frac_num in [1, 2, 3, 4, 5, 6, 7] {
                            let t1 = -((d * frac_num) / 8).clamp(1, d - 1);
                            let ma_ll = Ma2Coefs { t1, t2: 0 };
                            let (nu_l, b_l, bits_l) = eval_cand(Ar2Coefs::default(), 0, ma_ll);
                            if bits_l < best_bits {
                                best_c = Ar2Coefs::default();
                                best_a1 = 0;
                                best_ma = ma_ll;
                                best_nu = nu_l;
                                best_b = b_l;
                                best_bits = bits_l;
                            }
                        }
                    }

                    (best_c, best_a1, best_ma, best_nu, best_b, best_bits)
                };

            let (c_delta, a1_delta, ma_delta, next_u_d, body_d, bits_d_total) =
                if !matches!(config.delta_policy, DeltaPolicy::NoDelta) {
                    let res = best_delta_coefs(&u);
                    (res.0, res.1, res.2, Some(res.3), Some(res.4), res.5)
                } else {
                    (
                        Ar2Coefs::default(),
                        0,
                        Ma2Coefs::default(),
                        None,
                        None,
                        u64::MAX,
                    )
                };

            let choose_delta = match config.delta_policy {
                DeltaPolicy::DeltaOnce => true,
                DeltaPolicy::NoDelta => false,
                DeltaPolicy::Auto => {
                    let next_u = next_u_d.as_ref().unwrap();
                    let anchor_valid = next_u.valid.iter().filter(|&&v| v).count() as u64;
                    let anchor_est = if p + 1 < m {
                        let next_axis_len = eff_shape[p + 1];
                        let next_tail: usize = eff_shape[p + 2..].iter().product();
                        let mut dcounts = [0u64; 65];
                        let mut n_anchors_next = 0u64;
                        for j in 0..next_tail {
                            let mut prev: Option<i64> = None;
                            for t in 0..next_axis_len {
                                let idx = t * next_tail + j;
                                if next_u.valid[idx] {
                                    let v = next_u.vals[idx];
                                    if let Some(pv) = prev {
                                        let diff = wrap_sub(v, pv, eff_width);
                                        let d = signed_bit_depth(diff).min(eff_width) as usize;
                                        dcounts[d] += 1;
                                    } else {
                                        n_anchors_next += 1;
                                    }
                                    prev = Some(v);
                                }
                            }
                        }
                        let (_, bits_d) = best_signed_subexp_k(&dcounts, eff_width, k_min_eff);
                        let est = bits_d + n_anchors_next * (eff_width as u64);
                        est.min(anchor_valid * (eff_width as u64))
                    } else {
                        anchor_valid * (eff_width as u64)
                    };
                    let cost_delta = bits_d_total + anchor_est;

                    let (_, _, _, _, cost_nodelta) = fit_best_body_homo(core::slice::from_ref(&u));

                    cost_delta <= cost_nodelta
                }
            };

            use_delta = choose_delta;
            if use_delta {
                undiff_coefs = Some(c_delta);
                undiff_a1 = a1_delta;
                undiff_ma = ma_delta;
                diff_layers.push(body_d.unwrap());
                undiff = next_u_d;
            } else {
                let (c_nd, a1_nd, ma_nd, mut transformed, _) =
                    fit_best_body_homo(core::slice::from_ref(&u));
                undiff_coefs = Some(c_nd);
                undiff_a1 = a1_nd;
                undiff_ma = ma_nd;
                diff_layers.push(transformed.pop().unwrap());
                undiff = None;
            }
        }

        headers.push(PassHeader {
            axis_len,
            has_undiff: has_undiff_here,
            use_delta,
            body: body_pass,
            undiff_coefs,
            undiff_a1,
            undiff_ma,
        });
    }

    // Write pass headers.
    let bp = writer.bit_len();
    let mut had_diff_before = false;
    for (p, hdr) in headers.iter().enumerate() {
        if hdr.axis_len <= 1 {
            continue;
        }
        let is_last = p + 1 == m;
        let can_channel = is_last && hdr.axis_len <= MAX_CHANNEL_SLICES && had_diff_before;
        if can_channel {
            let is_ch = matches!(hdr.body, BodyPass::Channel(_));
            writer.write_bit(is_ch);
        }
        if hdr.has_undiff {
            writer.write_bit(hdr.use_delta);
        }
        if had_diff_before {
            match &hdr.body {
                BodyPass::Identity => {
                    writer.write_bit(false);
                    write_ma_coefs(writer, Ma2Coefs::default(), ma_order, shift);
                }
                BodyPass::Homogeneous(c, a1, ma) => {
                    write_ar2_coefs(writer, Some(*c), shift);
                    write_explicit_a1(writer, Some(*c), *a1, startup, shift);
                    write_ma_coefs(writer, *ma, ma_order, shift);
                }
                BodyPass::Channel(gains) => {
                    write_channel_refs(writer, gains, hdr.axis_len, shift);
                }
            }
        }
        if hdr.has_undiff {
            write_ar2_coefs(writer, hdr.undiff_coefs, shift);
            write_explicit_a1(writer, hdr.undiff_coefs, hdr.undiff_a1, startup, shift);
            write_ma_coefs(writer, hdr.undiff_ma, ma_order, shift);
            had_diff_before = true;
        }
    }
    bd.pass_hdr_bits += writer.bit_len() - bp;

    // Write corner scalar U_m if present and valid (unless `skip_zero_corner_anchor`, where `U_m[0] == 0` identically).
    if let Some(ref u) = undiff
        && !u.vals.is_empty()
        && u.valid[0]
    {
        if skip_zero_corner_anchor {
            debug_assert_eq!(u.vals[0], 0);
        } else {
            let bc = writer.bit_len();
            writer.write_bits(u.vals[0] as u64, eff_width);
            bd.corner_bits += writer.bit_len() - bc;
        }
    }

    // Write residuals for every layer in diff_layers.
    let allow_per_slice_k = !matches!(config.channel_mode, ChannelMode::Off);
    let k_delta_w = (k_hdr_bits + 1).max(2);
    let k_delta_param = 1.min(k_delta_w - 1);

    for layer in &diff_layers {
        let any_valid = layer.valid.iter().any(|&v| v);
        if !any_valid {
            continue;
        }
        let layer_b0 = writer.bit_len();
        let mut sparse_bits_opt: Option<u64> = None;
        let layer_shape = &eff_shape[layer.start_axis..];
        let first_len = layer_shape.first().copied().unwrap_or(1);
        let last_len = layer_shape.last().copied().unwrap_or(1);
        let can_last = allow_per_slice_k && last_len >= 2 && last_len <= MAX_PER_SLICE_K;
        let can_first = allow_per_slice_k
            && layer_shape.len() >= 2
            && first_len >= 2
            && first_len <= MAX_PER_SLICE_K;

        let (use_rice, slice_mode, ks, dense_bits) = choose_layer_entropy(
            layer,
            eff_shape,
            eff_width,
            k_min_eff,
            allow_per_slice_k,
            config.enable_rice,
        );

        if config.sparse_zero {
            let mut n_valid = 0usize;
            let mut n_zero = 0usize;
            for (&v, &ok) in layer.vals.iter().zip(layer.valid.iter()) {
                if ok {
                    n_valid += 1;
                    if v == 0 {
                        n_zero += 1;
                    }
                }
            }
            if n_zero == n_valid {
                // Entire layer is exact zero residuals: 2 bits total!
                writer.write_bit(true);
                writer.write_bit(true);
                bd.k_hdr_bits += 2;
                if let Some(ref mut acc) = entropy_acc {
                    acc.record_layer(
                        &layer.vals,
                        &layer.valid,
                        layer_shape,
                        eff_width,
                        (writer.bit_len() - layer_b0) as u64,
                        Some(2),
                    );
                }
                continue;
            }
            if n_zero * 2 > n_valid && n_valid >= 16 {
                let nz_mask: Vec<bool> = layer
                    .vals
                    .iter()
                    .zip(layer.valid.iter())
                    .map(|(&v, &ok)| ok && v != 0)
                    .collect();
                let mut nz_counts = [0u64; 65];
                for (&v, &is_nz) in layer.vals.iter().zip(nz_mask.iter()) {
                    if is_nz {
                        let enc_v = if v > 0 { v - 1 } else { v };
                        let d = signed_bit_depth(enc_v).min(eff_width) as usize;
                        nz_counts[d] += 1;
                    }
                }
                let (k_nz, nz_body_bits) = best_signed_subexp_k(&nz_counts, eff_width, k_min_eff);
                let mut mask_trial = BitWriter::new();
                encode_mask(&mut mask_trial, &nz_mask, layer_shape, config.mask_coding);
                let sparse_bits =
                    2u64 + mask_trial.bit_len() as u64 + k_hdr_bits as u64 + nz_body_bits;
                sparse_bits_opt = Some(sparse_bits);
                if sparse_bits < 1u64 + dense_bits {
                    writer.write_bit(true);
                    writer.write_bit(false);
                    bd.k_hdr_bits += 2;
                    let bm = writer.bit_len();
                    copy_bitwriter(writer, mask_trial);
                    bd.mask_bits += writer.bit_len() - bm;
                    let bk = writer.bit_len();
                    writer.write_bits((k_nz - k_min_eff) as u64, k_hdr_bits);
                    bd.k_hdr_bits += writer.bit_len() - bk;
                    let br = writer.bit_len();
                    let mut group_vals = Vec::new();
                    for (&v, &is_nz) in layer.vals.iter().zip(nz_mask.iter()) {
                        if is_nz {
                            let enc_v = if v > 0 { v - 1 } else { v };
                            write_signed_subexp(writer, enc_v, k_nz, eff_width);
                            if entropy_acc.is_some() {
                                group_vals.push(enc_v);
                            }
                        }
                    }
                    bd.residual_bits += writer.bit_len() - br;
                    if let Some(ref mut acc) = entropy_acc {
                        acc.record_group(&group_vals, eff_width);
                        acc.record_layer(
                            &layer.vals,
                            &layer.valid,
                            layer_shape,
                            eff_width,
                            (writer.bit_len() - layer_b0) as u64,
                            sparse_bits_opt,
                        );
                    }
                    continue;
                }
            }
            writer.write_bit(false);
            bd.k_hdr_bits += 1;
        }

        // Optional 2-bin 0-lag unpredicted margin vs steady-state interior `k` split.
        if config.warmup_margin_k
            && let Some(margin) =
                compute_layer_margin_mask(&layer.valid, layer.start_axis, eff_shape, &headers)
        {
            let mut int_layer = Layer {
                start_axis: layer.start_axis,
                vals: layer.vals.clone(),
                valid: layer
                    .valid
                    .iter()
                    .zip(margin.iter())
                    .map(|(&ok, &is_m)| ok && !is_m)
                    .collect(),
            };
            let (i_rice, i_mode, i_ks, i_bits) = choose_layer_entropy(
                &int_layer,
                eff_shape,
                eff_width,
                k_min_eff,
                allow_per_slice_k,
                config.enable_rice,
            );
            let (m_rice, m_k, m_body) = if config.enable_rice {
                let mut mhist = DualEntropyHist::new(eff_width);
                for (idx, &v) in layer.vals.iter().enumerate() {
                    if layer.valid[idx] && margin[idx] {
                        mhist.push(v);
                    }
                }
                let ((sk, sb), (rk, rb)) = mhist.solve_both(k_min_eff);
                if rb < sb {
                    (true, rk, rb)
                } else {
                    (false, sk, sb)
                }
            } else {
                let mut mcnt = [0u64; 65];
                for (idx, &v) in layer.vals.iter().enumerate() {
                    if layer.valid[idx] && margin[idx] {
                        mcnt[signed_bit_depth(v).min(eff_width) as usize] += 1;
                    }
                }
                let (sk, sb) = best_signed_subexp_k(&mcnt, eff_width, k_min_eff);
                (false, sk, sb)
            };
            let m_hdr_bits = (if config.enable_rice { 1u64 } else { 0u64 }) + k_hdr_bits as u64;
            let split_total = 1u64 + m_hdr_bits + m_body + i_bits;
            if split_total < 1u64 + dense_bits {
                writer.write_bit(true);
                bd.k_hdr_bits += 1;
                if config.enable_rice {
                    writer.write_bit(m_rice);
                    bd.k_hdr_bits += 1;
                }
                writer.write_bits((m_k - k_min_eff) as u64, k_hdr_bits);
                bd.k_hdr_bits += k_hdr_bits as usize;
                let br_m = writer.bit_len();
                for (idx, &v) in layer.vals.iter().enumerate() {
                    if layer.valid[idx] && margin[idx] {
                        if m_rice {
                            write_rice_esc(writer, v, m_k, eff_width);
                        } else {
                            write_signed_subexp(writer, v, m_k, eff_width);
                        }
                    }
                }
                bd.residual_bits += writer.bit_len() - br_m;

                // Now emit interior using `(i_rice, i_mode, i_ks)` on `int_layer.valid`!
                if can_last && can_first {
                    let code = match i_mode {
                        SliceKMode::Single => 0u64,
                        SliceKMode::LastAxis => 1u64,
                        SliceKMode::FirstAxis => 2u64,
                    };
                    writer.write_bits(code, 2);
                    bd.k_hdr_bits += 2;
                } else if can_last || can_first {
                    writer.write_bit(i_mode != SliceKMode::Single);
                    bd.k_hdr_bits += 1;
                }
                if config.enable_rice {
                    writer.write_bit(i_rice);
                    bd.k_hdr_bits += 1;
                }
                let write_isym = |w: &mut BitWriter, val: i64, k: u32| {
                    if i_rice {
                        write_rice_esc(w, val, k, eff_width);
                    } else {
                        write_signed_subexp(w, val, k, eff_width);
                    }
                };
                match i_mode {
                    SliceKMode::LastAxis => {
                        let outer = int_layer.vals.len() / last_len;
                        let mut prev_k: Option<u32> = None;
                        for c in 0..last_len {
                            let s_has_valid = (0..outer).any(|o| int_layer.valid[o * last_len + c]);
                            if !s_has_valid {
                                continue;
                            }
                            let kc = i_ks[c];
                            let bk = writer.bit_len();
                            match prev_k {
                                None => writer.write_bits((kc - k_min_eff) as u64, k_hdr_bits),
                                Some(pk) => write_slice_k_delta(
                                    writer,
                                    kc as i64 - pk as i64,
                                    k_delta_param,
                                    k_delta_w,
                                ),
                            }
                            prev_k = Some(kc);
                            bd.k_hdr_bits += writer.bit_len() - bk;
                            let br = writer.bit_len();
                            for o in 0..outer {
                                let idx = o * last_len + c;
                                if int_layer.valid[idx] {
                                    write_isym(writer, int_layer.vals[idx], kc);
                                }
                            }
                            bd.residual_bits += writer.bit_len() - br;
                        }
                    }
                    SliceKMode::FirstAxis => {
                        let inner = int_layer.vals.len() / first_len;
                        let mut prev_k: Option<u32> = None;
                        for s in 0..first_len {
                            let base = s * inner;
                            let s_has_valid = (0..inner).any(|i| int_layer.valid[base + i]);
                            if !s_has_valid {
                                continue;
                            }
                            let kc = i_ks[s];
                            let bk = writer.bit_len();
                            match prev_k {
                                None => writer.write_bits((kc - k_min_eff) as u64, k_hdr_bits),
                                Some(pk) => write_slice_k_delta(
                                    writer,
                                    kc as i64 - pk as i64,
                                    k_delta_param,
                                    k_delta_w,
                                ),
                            }
                            prev_k = Some(kc);
                            bd.k_hdr_bits += writer.bit_len() - bk;
                            let br = writer.bit_len();
                            for i in 0..inner {
                                let idx = base + i;
                                if int_layer.valid[idx] {
                                    write_isym(writer, int_layer.vals[idx], kc);
                                }
                            }
                            bd.residual_bits += writer.bit_len() - br;
                        }
                    }
                    SliceKMode::Single => {
                        let k = i_ks[0];
                        writer.write_bits((k - k_min_eff) as u64, k_hdr_bits);
                        bd.k_hdr_bits += k_hdr_bits as usize;
                        let br = writer.bit_len();
                        for (&v, &ok) in int_layer.vals.iter().zip(int_layer.valid.iter()) {
                            if ok {
                                write_isym(writer, v, k);
                            }
                        }
                        bd.residual_bits += writer.bit_len() - br;
                    }
                }
                let _ = &mut int_layer;
                continue;
            }
            writer.write_bit(false);
            bd.k_hdr_bits += 1;
        }

        if can_last && can_first {
            let code = match slice_mode {
                SliceKMode::Single => 0u64,
                SliceKMode::LastAxis => 1u64,
                SliceKMode::FirstAxis => 2u64,
            };
            writer.write_bits(code, 2);
            bd.k_hdr_bits += 2;
        } else if can_last || can_first {
            writer.write_bit(slice_mode != SliceKMode::Single);
            bd.k_hdr_bits += 1;
        }
        if config.enable_rice {
            writer.write_bit(use_rice);
            bd.k_hdr_bits += 1;
        }

        let write_sym = |w: &mut BitWriter, val: i64, k: u32| {
            if use_rice {
                write_rice_esc(w, val, k, eff_width);
            } else {
                write_signed_subexp(w, val, k, eff_width);
            }
        };

        match slice_mode {
            SliceKMode::LastAxis => {
                let outer = layer.vals.len() / last_len;
                let mut prev_k: Option<u32> = None;
                for c in 0..last_len {
                    let mut s_has_valid = false;
                    for o in 0..outer {
                        if layer.valid[o * last_len + c] {
                            s_has_valid = true;
                            break;
                        }
                    }
                    if !s_has_valid {
                        continue;
                    }
                    let kc = ks[c];
                    let bk = writer.bit_len();
                    match prev_k {
                        None => writer.write_bits((kc - k_min_eff) as u64, k_hdr_bits),
                        Some(pk) => write_slice_k_delta(
                            writer,
                            kc as i64 - pk as i64,
                            k_delta_param,
                            k_delta_w,
                        ),
                    }
                    prev_k = Some(kc);
                    bd.k_hdr_bits += writer.bit_len() - bk;
                    let br = writer.bit_len();
                    let mut group_vals = Vec::new();
                    for o in 0..outer {
                        let idx = o * last_len + c;
                        if layer.valid[idx] {
                            write_sym(writer, layer.vals[idx], kc);
                            if entropy_acc.is_some() {
                                group_vals.push(layer.vals[idx]);
                            }
                        }
                    }
                    bd.residual_bits += writer.bit_len() - br;
                    if let Some(ref mut acc) = entropy_acc {
                        acc.record_group(&group_vals, eff_width);
                    }
                }
            }
            SliceKMode::FirstAxis => {
                let inner = layer.vals.len() / first_len;
                let mut prev_k: Option<u32> = None;
                for s in 0..first_len {
                    let base = s * inner;
                    let mut s_has_valid = false;
                    for i in 0..inner {
                        if layer.valid[base + i] {
                            s_has_valid = true;
                            break;
                        }
                    }
                    if !s_has_valid {
                        continue;
                    }
                    let kc = ks[s];
                    let bk = writer.bit_len();
                    match prev_k {
                        None => writer.write_bits((kc - k_min_eff) as u64, k_hdr_bits),
                        Some(pk) => write_slice_k_delta(
                            writer,
                            kc as i64 - pk as i64,
                            k_delta_param,
                            k_delta_w,
                        ),
                    }
                    prev_k = Some(kc);
                    bd.k_hdr_bits += writer.bit_len() - bk;
                    let br = writer.bit_len();
                    let mut group_vals = Vec::new();
                    for i in 0..inner {
                        let idx = base + i;
                        if layer.valid[idx] {
                            write_sym(writer, layer.vals[idx], kc);
                            if entropy_acc.is_some() {
                                group_vals.push(layer.vals[idx]);
                            }
                        }
                    }
                    bd.residual_bits += writer.bit_len() - br;
                    if let Some(ref mut acc) = entropy_acc {
                        acc.record_group(&group_vals, eff_width);
                    }
                }
            }
            SliceKMode::Single => {
                let k = ks[0];
                let bk = writer.bit_len();
                writer.write_bits((k - k_min_eff) as u64, k_hdr_bits);
                bd.k_hdr_bits += writer.bit_len() - bk;
                let br = writer.bit_len();
                let mut group_vals = Vec::new();
                for (&v, &ok) in layer.vals.iter().zip(layer.valid.iter()) {
                    if ok {
                        write_sym(writer, v, k);
                        if entropy_acc.is_some() {
                            group_vals.push(v);
                        }
                    }
                }
                bd.residual_bits += writer.bit_len() - br;
                if let Some(ref mut acc) = entropy_acc {
                    acc.record_group(&group_vals, eff_width);
                }
            }
        }
        if let Some(ref mut acc) = entropy_acc {
            acc.record_layer(
                &layer.vals,
                &layer.valid,
                layer_shape,
                eff_width,
                (writer.bit_len() - layer_b0) as u64,
                sparse_bits_opt,
            );
        }
    }
}

/// Decode one LP sub-chunk body, returning raw little-endian element bits in `eff_shape` order.
#[allow(clippy::too_many_arguments)]
fn decode_subchunk_lp_body(
    reader: &mut BitReader<'_>,
    eff_shape: &[usize],
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
    sem_cat_dict: Option<&ChunkCategoricalDict>,
    chunk_int_mult: Option<u64>,
    shift: u32,
    k_min: u32,
    shadow: ShadowMode,
    startup: StartupMode,
    ma_order: usize,
    allow_per_slice_k: bool,
    allow_sparse_zero: bool,
    allow_dominant_bg: bool,
    allow_rice: bool,
    allow_warmup_margin_k: bool,
    allow_adaptive_short_gap: bool,
    allow_int_gcd_scale: bool,
) -> Result<Vec<u64>, LpcodecError> {
    let has_nodata = if matches!(nodata, NodataValue::None) {
        false
    } else {
        let b = reader.read_bit()?;
        crate::header_audit::with_audit_mut(|a| {
            a.sc_mode_and_flags_bits += 1;
            a.nodata_chunk_tile_has_nodata[b as usize] += 1;
        });
        b
    };
    let bm0 = reader.bits_read();
    let nodata_valid = if has_nodata {
        decode_mask(reader, n, eff_shape)?
    } else {
        vec![true; n]
    };

    let cat_overlay = if let Some(sd) = sem_cat_dict.filter(|d| d.is_semantic_protected) {
        decode_semantic_cat_overlay(reader, n, &nodata_valid, eff_shape, sd)?
    } else {
        vec![None; n]
    };
    crate::header_audit::with_audit_mut(|a| {
        a.sc_mask_and_dict_bits += (reader.bits_read() - bm0) as u64;
    });
    let has_any_cat_overlay = cat_overlay.iter().any(Option::is_some);
    let cont_valid: Vec<bool> = (0..n)
        .map(|i| nodata_valid[i] && cat_overlay[i].is_none())
        .collect();

    let (bg_raw, valid) = if allow_dominant_bg {
        let has_bg = reader.read_bit()?;
        crate::header_audit::with_audit_mut(|a| {
            a.sc_mode_and_flags_bits += 1;
            a.lossless_dom_bg_hist[has_bg as usize] += 1;
        });
        if has_bg {
            let bbg0 = reader.bits_read();
            let bg = reader.read_bits(dtype.bit_width())?;
            let fg_mask = decode_mask(reader, n, eff_shape)?;
            crate::header_audit::with_audit_mut(|a| {
                a.sc_mask_and_dict_bits += (reader.bits_read() - bbg0) as u64;
            });
            for (&fg, &cv) in fg_mask.iter().zip(cont_valid.iter()) {
                if fg && !cv {
                    return Err(LpcodecError::InvalidHeader(
                        "foreground mask set on nodata or categorical element",
                    ));
                }
            }
            (Some(bg), fg_mask)
        } else {
            (None, cont_valid)
        }
    } else {
        (None, cont_valid)
    };

    let (orig_eff_width, float_meta, nan_payloads, ulp_errs, float_signs) = if dtype.is_float() {
        let has_nan_nodata = has_nodata && matches!(nodata, NodataValue::FloatNaN);
        let bf0 = reader.bits_read();
        let fmeta = FloatTransformMeta::read(reader, dtype, has_nan_nodata)?;
        let fm_bits = (reader.bits_read() - bf0) as u64;
        crate::header_audit::with_audit_mut(|a| {
            a.sc_transform_meta_bits += fm_bits;
            let kid = match fmeta.kind {
                FloatEncodingKind::TotalOrderTzSqueeze => 0u8,
                FloatEncodingKind::UniformQuant => 1u8,
                FloatEncodingKind::DecimalScale => 2u8,
                FloatEncodingKind::SignSplitCenteredMag => 3u8,
            };
            let entry = a
                .float_meta_hist
                .entry((dtype.bit_width(), kid, fmeta.tz > 0, fmeta.e_min > 0))
                .or_insert((0, 0));
            entry.0 += 1;
            entry.1 += fm_bits;
        });
        let mut payloads = Vec::new();
        if has_nan_nodata && !fmeta.all_nans_canonical {
            let bn0 = reader.bits_read();
            let n_invalid = nodata_valid.iter().filter(|&&v| !v).count();
            payloads = read_nan_payloads(reader, n_invalid, dtype.bit_width())?;
            crate::header_audit::with_audit_mut(|a| {
                a.sc_mask_and_dict_bits += (reader.bits_read() - bn0) as u64;
            });
        }
        let mut uerrs = Vec::new();
        if fmeta.kind == FloatEncodingKind::DecimalScale && !fmeta.all_ulp_zero {
            let w = dtype.bit_width();
            let kh = k_header_bits(w, 0);
            let k_ulp = reader.read_bits(kh)? as u32;
            crate::header_audit::with_audit_mut(|a| a.sc_entropy_hdr_bits += kh as u64);
            if k_ulp >= w {
                return Err(LpcodecError::InvalidHeader("ulp k out of range"));
            }
            let bu0 = reader.bits_read();
            uerrs.resize(n, 0);
            for i in 0..n {
                if valid[i] {
                    uerrs[i] = read_signed_subexp(reader, k_ulp, w)?;
                }
            }
            crate::header_audit::with_audit_mut(|a| {
                a.sc_payload_bits += (reader.bits_read() - bu0) as u64;
            });
        }
        let fsigns = if fmeta.kind == FloatEncodingKind::SignSplitCenteredMag {
            let bs0 = reader.bits_read();
            let n_fg_valid = valid.iter().filter(|&&v| v).count();
            let s = if n_fg_valid == n {
                decode_mask(reader, n, eff_shape)?
            } else if n_fg_valid > 0 {
                decode_mask(reader, n_fg_valid, &[n_fg_valid])?
            } else {
                Vec::new()
            };
            crate::header_audit::with_audit_mut(|a| {
                a.sc_mask_and_dict_bits += (reader.bits_read() - bs0) as u64;
            });
            s
        } else {
            Vec::new()
        };
        (fmeta.eff_width, Some(fmeta), payloads, uerrs, fsigns)
    } else {
        (dtype.bit_width(), None, Vec::new(), Vec::new(), Vec::new())
    };

    let gcd_meta = if allow_int_gcd_scale && !dtype.is_float() {
        let has_gcd = reader.read_bit()?;
        crate::header_audit::with_audit_mut(|a| {
            a.sc_mode_and_flags_bits += 1;
            a.lossless_int_gcd_hist[has_gcd as usize] += 1;
        });
        if has_gcd {
            let bg0 = reader.bits_read();
            let base_raw = reader.read_bits(orig_eff_width)?;
            let base = sign_extend(base_raw, orig_eff_width);
            let q_width = (read_unsigned_subexp(reader, 3, 6)? as u32) + 2;
            if q_width > orig_eff_width {
                return Err(LpcodecError::InvalidHeader("gcd q_width exceeds eff_width"));
            }
            let mult = if let Some(cm) = chunk_int_mult {
                if reader.read_bit()? {
                    cm
                } else {
                    let mult_off = read_unsigned_subexp(reader, 4, 64)?;
                    mult_off
                        .checked_add(2)
                        .ok_or(LpcodecError::InvalidHeader("gcd multiplier overflow"))?
                }
            } else {
                let mult_off = read_unsigned_subexp(reader, 4, 64)?;
                mult_off
                    .checked_add(2)
                    .ok_or(LpcodecError::InvalidHeader("gcd multiplier overflow"))?
            };
            crate::header_audit::with_audit_mut(|a| {
                a.sc_transform_meta_bits += (reader.bits_read() - bg0) as u64;
            });
            Some((base, mult, q_width))
        } else {
            None
        }
    } else {
        None
    };

    let eff_width = gcd_meta.map_or(orig_eff_width, |(_, _, qw)| qw);
    let skip_zero_corner = gcd_meta.is_some() && valid.first() == Some(&true);
    let eff_shadow = if allow_adaptive_short_gap && (has_nodata || has_any_cat_overlay) {
        let b = reader.read_bit()?;
        crate::header_audit::with_audit_mut(|a| a.sc_mode_and_flags_bits += 1);
        if b {
            ShadowMode::ShortGapKalman
        } else {
            shadow
        }
    } else {
        shadow
    };

    let mut reconstructed_vals = decode_subchunk_lp_cascade_tail(
        reader,
        eff_shape,
        n,
        &valid,
        eff_width,
        shift,
        k_min,
        eff_shadow,
        startup,
        ma_order,
        allow_per_slice_k,
        allow_sparse_zero,
        allow_rice,
        allow_warmup_margin_k,
        skip_zero_corner,
    )?;
    if let Some((base, mult, _)) = gcd_meta {
        reconstructed_vals =
            invert_int_gcd_scale(&reconstructed_vals, &valid, base, mult, orig_eff_width);
    }

    let mut out = if let Some(fmeta) = float_meta {
        if bg_raw.is_some() || has_any_cat_overlay {
            let fg_vals = float_inverse(
                &reconstructed_vals,
                &valid,
                dtype,
                NodataValue::None,
                fmeta,
                &[],
                &ulp_errs,
                &float_signs,
            )?;
            let canonical = canonical_nan_bits(dtype);
            let default_nd = match nodata {
                NodataValue::Bits(b) => b,
                NodataValue::FloatNaN => canonical,
                NodataValue::None => 0,
            };
            let bg = bg_raw.unwrap_or(default_nd);
            let mut full = Vec::with_capacity(n);
            let mut ni = 0usize;
            for i in 0..n {
                if !nodata_valid[i] {
                    if matches!(nodata, NodataValue::FloatNaN) && !fmeta.all_nans_canonical {
                        full.push(*nan_payloads.get(ni).ok_or(LpcodecError::TruncatedInput)?);
                        ni += 1;
                    } else {
                        full.push(default_nd);
                    }
                } else if let Some(cr) = cat_overlay[i] {
                    full.push(cr & dtype.width_mask());
                } else if !valid[i] {
                    full.push(bg);
                } else {
                    full.push(fg_vals[i]);
                }
            }
            full
        } else {
            float_inverse(
                &reconstructed_vals,
                &valid,
                dtype,
                nodata,
                fmeta,
                &nan_payloads,
                &ulp_errs,
                &float_signs,
            )?
        }
    } else {
        let nodata_bits = match nodata {
            NodataValue::Bits(b) => b,
            _ => 0,
        };
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            if !nodata_valid[i] {
                out.push(nodata_bits);
            } else if let Some(cr) = cat_overlay[i] {
                out.push(cr & dtype.width_mask());
            } else if !valid[i] {
                out.push(bg_raw.unwrap_or(nodata_bits));
            } else {
                out.push(int_signed_to_raw(dtype, reconstructed_vals[i]));
            }
        }
        out
    };
    let _ = &mut out;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn decode_subchunk_lp_cascade_tail(
    reader: &mut BitReader<'_>,
    eff_shape: &[usize],
    n: usize,
    valid: &[bool],
    eff_width: u32,
    shift: u32,
    k_min: u32,
    eff_shadow: ShadowMode,
    startup: StartupMode,
    ma_order: usize,
    allow_per_slice_k: bool,
    allow_sparse_zero: bool,
    allow_rice: bool,
    allow_warmup_margin_k: bool,
    skip_zero_corner_anchor: bool,
) -> Result<Vec<i64>, LpcodecError> {
    let m = eff_shape.len();
    let k_min_eff = k_min.min(eff_width - 1);
    let k_hdr_bits = k_header_bits(eff_width, k_min_eff);

    // 1. Read pass headers and reconstruct deterministic layer validity masks.
    let bp_hdr0 = reader.bits_read();
    let mut headers = Vec::with_capacity(m);
    let mut cur_undiff_valid: Option<Vec<bool>> = Some(valid.to_vec());
    let mut saved_undiff_valids: Vec<Option<Vec<bool>>> = Vec::with_capacity(m);
    let mut diff_layers: Vec<Layer> = Vec::new();

    for p in 0..m {
        let axis_len = eff_shape[p];
        let tail_len: usize = eff_shape[p + 1..].iter().product();
        if axis_len <= 1 {
            saved_undiff_valids.push(None);
            headers.push(PassHeader {
                axis_len,
                has_undiff: cur_undiff_valid.is_some(),
                use_delta: false,
                body: BodyPass::Identity,
                undiff_coefs: None,
                undiff_a1: 0,
                undiff_ma: Ma2Coefs::default(),
            });
            continue;
        }

        let is_last = p + 1 == m;
        let had_diff_before = !diff_layers.is_empty();
        let can_channel = is_last && axis_len <= MAX_CHANNEL_SLICES && had_diff_before;
        let is_ch = if can_channel { reader.read_bit()? } else { false };

        let has_undiff = cur_undiff_valid.is_some();
        let use_delta = if has_undiff { reader.read_bit()? } else { false };

        let body = if had_diff_before {
            if is_ch {
                let gains = read_channel_refs(reader, axis_len, shift)?;
                BodyPass::Channel(gains)
            } else {
                let c = read_ar2_coefs(reader, shift)?;
                let a1 = if startup == StartupMode::Explicit1Lag {
                    read_explicit_a1(reader, c, startup, shift)?
                } else {
                    stepdown_ar2_for_mode(c, shift, startup)
                };
                let ma = read_ma_coefs(reader, ma_order, shift)?;
                if c.c1 == 0 && c.c2 == 0 && ma.is_zero() {
                    BodyPass::Identity
                } else {
                    BodyPass::Homogeneous(c, a1, ma)
                }
            }
        } else {
            BodyPass::Identity
        };

        let (undiff_coefs, undiff_a1, undiff_ma) = if has_undiff {
            let c = read_ar2_coefs(reader, shift)?;
            let a1 = if startup == StartupMode::Explicit1Lag {
                read_explicit_a1(reader, c, startup, shift)?
            } else {
                stepdown_ar2_for_mode(c, shift, startup)
            };
            let ma = read_ma_coefs(reader, ma_order, shift)?;
            (Some(c), a1, ma)
        } else {
            (None, 0, Ma2Coefs::default())
        };

        if let Some(u_valid) = cur_undiff_valid.take() {
            if use_delta {
                let mut next_valid = vec![false; tail_len];
                let mut body_valid = vec![false; axis_len * tail_len];
                for i in 0..tail_len {
                    let mut first_t = None;
                    for t in 0..axis_len {
                        if u_valid[t * tail_len + i] {
                            first_t = Some(t);
                            break;
                        }
                    }
                    if let Some(t0) = first_t {
                        next_valid[i] = true;
                        for t in (t0 + 1)..axis_len {
                            let idx = t * tail_len + i;
                            if u_valid[idx] {
                                body_valid[idx] = true;
                            }
                        }
                    }
                }
                saved_undiff_valids.push(Some(u_valid));
                diff_layers.push(Layer {
                    start_axis: p,
                    vals: vec![0i64; axis_len * tail_len],
                    valid: body_valid,
                });
                cur_undiff_valid = Some(next_valid);
            } else {
                saved_undiff_valids.push(None);
                diff_layers.push(Layer {
                    start_axis: p,
                    vals: vec![0i64; u_valid.len()],
                    valid: u_valid,
                });
                cur_undiff_valid = None;
            }
        } else {
            saved_undiff_valids.push(None);
        }

        headers.push(PassHeader {
            axis_len,
            has_undiff,
            use_delta,
            body,
            undiff_coefs,
            undiff_a1,
            undiff_ma,
        });
    }
    crate::header_audit::with_audit_mut(|a| {
        a.sc_pred_param_bits += (reader.bits_read() - bp_hdr0) as u64;
        for h in &headers {
            if h.axis_len <= 1 {
                continue;
            }
            if h.has_undiff {
                a.lossless_use_delta_hist[h.use_delta as usize] += 1;
                if let Some(c) = h.undiff_coefs {
                    if h.use_delta {
                        *a.lossless_ar2_undiff_delta.entry((c.c1, c.c2)).or_insert(0) += 1;
                    } else {
                        *a.lossless_ar2_undiff_nodelta.entry((c.c1, c.c2)).or_insert(0) += 1;
                    }
                }
            }
            match &h.body {
                BodyPass::Identity => {
                    if !h.has_undiff {
                        a.lossless_body_identity_count += 1;
                    }
                }
                BodyPass::Homogeneous(c, _, _) => {
                    *a.lossless_ar2_body.entry((c.c1, c.c2)).or_insert(0) += 1;
                }
                BodyPass::Channel(_) => {
                    a.lossless_body_channel_count += 1;
                }
            }
        }
    });

    // 2. Read scalar corner U_m if present and valid (0 bits when `skip_zero_corner_anchor`, since `U_m[0] == 0`).
    let mut undiff: Option<Layer> = if let Some(u_valid) = cur_undiff_valid {
        let mut vals = vec![0i64; u_valid.len()];
        if !u_valid.is_empty() && u_valid[0] && !skip_zero_corner_anchor {
            let raw = reader.read_bits(eff_width)?;
            crate::header_audit::with_audit_mut(|a| a.sc_payload_bits += eff_width as u64);
            vals[0] = sign_extend(raw, eff_width);
        }
        Some(Layer {
            start_axis: m,
            vals,
            valid: u_valid,
        })
    } else {
        None
    };

    // 3. Read residuals for every layer in diff_layers.
    let k_delta_w = (k_hdr_bits + 1).max(2);
    let k_delta_param = 1.min(k_delta_w - 1);
    let max_signed = if eff_width == 64 {
        i64::MAX
    } else {
        (1i64 << (eff_width - 1)) - 1
    };
    for layer in &mut diff_layers {
        let any_valid = layer.valid.iter().any(|&v| v);
        if !any_valid {
            continue;
        }
        let layer_shape = &eff_shape[layer.start_axis..];
        let first_len = layer_shape.first().copied().unwrap_or(1);
        let last_len = layer_shape.last().copied().unwrap_or(1);
        let can_last = allow_per_slice_k && last_len >= 2 && last_len <= MAX_PER_SLICE_K;
        let can_first = allow_per_slice_k
            && layer_shape.len() >= 2
            && first_len >= 2
            && first_len <= MAX_PER_SLICE_K;

        if allow_sparse_zero {
            let is_sp = reader.read_bit()?;
            crate::header_audit::with_audit_mut(|a| a.sc_entropy_hdr_bits += 1);
            if is_sp {
                let all_zero = reader.read_bit()?;
                crate::header_audit::with_audit_mut(|a| {
                    a.sc_entropy_hdr_bits += 1;
                    a.lossless_layer_mode_hist[if all_zero { 0 } else { 1 }] += 1;
                });
                if all_zero {
                    continue;
                }
                let bsp_m0 = reader.bits_read();
                let nz_mask = decode_mask(reader, layer.vals.len(), layer_shape)?;
                crate::header_audit::with_audit_mut(|a| {
                    a.sc_mask_and_dict_bits += (reader.bits_read() - bsp_m0) as u64;
                    a.sc_entropy_hdr_bits += k_hdr_bits as u64;
                });
                let k_nz = k_min_eff + reader.read_bits(k_hdr_bits)? as u32;
                if k_nz >= eff_width {
                    return Err(LpcodecError::InvalidHeader("sparse layer k out of range"));
                }
                let bsp_r0 = reader.bits_read();
                for i in 0..layer.vals.len() {
                    if nz_mask[i] {
                        if !layer.valid[i] {
                            return Err(LpcodecError::InvalidHeader(
                                "sparse residual on invalid position",
                            ));
                        }
                        let u = read_signed_subexp(reader, k_nz, eff_width)?;
                        if u == max_signed {
                            return Err(LpcodecError::InvalidHeader("sparse residual overflow"));
                        }
                        layer.vals[i] = if u >= 0 { u + 1 } else { u };
                    }
                }
                crate::header_audit::with_audit_mut(|a| {
                    a.sc_payload_bits += (reader.bits_read() - bsp_r0) as u64;
                });
                continue;
            }
        }

        let active_valid: std::borrow::Cow<'_, [bool]> = if allow_warmup_margin_k
            && let Some(margin) =
                compute_layer_margin_mask(&layer.valid, layer.start_axis, eff_shape, &headers)
            && reader.read_bit()?
        {
            let m_rice = if allow_rice {
                reader.read_bit()?
            } else {
                false
            };
            let m_k = k_min_eff + reader.read_bits(k_hdr_bits)? as u32;
            if m_k >= eff_width {
                return Err(LpcodecError::InvalidHeader("margin k out of range"));
            }
            for i in 0..layer.vals.len() {
                if layer.valid[i] && margin[i] {
                    layer.vals[i] = if m_rice {
                        read_rice_esc(reader, m_k, eff_width)?
                    } else {
                        read_signed_subexp(reader, m_k, eff_width)?
                    };
                }
            }
            std::borrow::Cow::Owned(
                layer
                    .valid
                    .iter()
                    .zip(margin.iter())
                    .map(|(&ok, &is_m)| ok && !is_m)
                    .collect(),
            )
        } else {
            std::borrow::Cow::Borrowed(layer.valid.as_slice())
        };

        let b_sm0 = reader.bits_read();
        let slice_mode = if can_last && can_first {
            match reader.read_bits(2)? {
                0 => SliceKMode::Single,
                1 => SliceKMode::LastAxis,
                2 => SliceKMode::FirstAxis,
                _ => return Err(LpcodecError::InvalidHeader("invalid slice_k mode")),
            }
        } else if can_last {
            if reader.read_bit()? {
                SliceKMode::LastAxis
            } else {
                SliceKMode::Single
            }
        } else if can_first {
            if reader.read_bit()? {
                SliceKMode::FirstAxis
            } else {
                SliceKMode::Single
            }
        } else {
            SliceKMode::Single
        };

        let use_rice = if allow_rice {
            reader.read_bit()?
        } else {
            false
        };
        crate::header_audit::with_audit_mut(|a| {
            a.sc_entropy_hdr_bits += (reader.bits_read() - b_sm0) as u64;
            let idx = match (slice_mode, use_rice) {
                (SliceKMode::Single, false) => 2,
                (SliceKMode::Single, true) => 3,
                (SliceKMode::LastAxis, false) => 4,
                (SliceKMode::LastAxis, true) => 5,
                (SliceKMode::FirstAxis, false) => 6,
                (SliceKMode::FirstAxis, true) => 7,
            };
            a.lossless_layer_mode_hist[idx] += 1;
        });
        let read_sym = |r: &mut BitReader<'_>, k: u32| -> Result<i64, LpcodecError> {
            if use_rice {
                read_rice_esc(r, k, eff_width)
            } else {
                read_signed_subexp(r, k, eff_width)
            }
        };

        match slice_mode {
            SliceKMode::LastAxis => {
                let outer = layer.vals.len() / last_len;
                let mut prev_k: Option<u32> = None;
                for c in 0..last_len {
                    let mut s_has_valid = false;
                    for o in 0..outer {
                        if active_valid[o * last_len + c] {
                            s_has_valid = true;
                            break;
                        }
                    }
                    if !s_has_valid {
                        continue;
                    }
                    let bk0 = reader.bits_read();
                    let kc = match prev_k {
                        None => k_min_eff + reader.read_bits(k_hdr_bits)? as u32,
                        Some(pk) => {
                            let bdk0 = reader.bits_read();
                            let dk = read_slice_k_delta(reader, k_delta_param, k_delta_w)?;
                            let bdk = (reader.bits_read() - bdk0) as u64;
                            crate::header_audit::with_audit_mut(|a| {
                                let e = a.lossless_dk_hist.entry(dk).or_insert((0, 0));
                                e.0 += 1;
                                e.1 += bdk;
                            });
                            let next_k = pk as i64 + dk;
                            if next_k < k_min_eff as i64 || next_k >= eff_width as i64 {
                                return Err(LpcodecError::InvalidHeader(
                                    "delta slice k out of range",
                                ));
                            }
                            next_k as u32
                        }
                    };
                    crate::header_audit::with_audit_mut(|a| {
                        a.sc_entropy_hdr_bits += (reader.bits_read() - bk0) as u64;
                    });
                    if kc >= eff_width {
                        return Err(LpcodecError::InvalidHeader("slice k out of range"));
                    }
                    prev_k = Some(kc);
                    let br0 = reader.bits_read();
                    for o in 0..outer {
                        let idx = o * last_len + c;
                        if active_valid[idx] {
                            layer.vals[idx] = read_sym(reader, kc)?;
                        }
                    }
                    crate::header_audit::with_audit_mut(|a| {
                        a.sc_payload_bits += (reader.bits_read() - br0) as u64;
                    });
                }
            }
            SliceKMode::FirstAxis => {
                let inner = layer.vals.len() / first_len;
                let mut prev_k: Option<u32> = None;
                for s in 0..first_len {
                    let base = s * inner;
                    let mut s_has_valid = false;
                    for i in 0..inner {
                        if active_valid[base + i] {
                            s_has_valid = true;
                            break;
                        }
                    }
                    if !s_has_valid {
                        continue;
                    }
                    let bk0 = reader.bits_read();
                    let kc = match prev_k {
                        None => k_min_eff + reader.read_bits(k_hdr_bits)? as u32,
                        Some(pk) => {
                            let bdk0 = reader.bits_read();
                            let dk = read_slice_k_delta(reader, k_delta_param, k_delta_w)?;
                            let bdk = (reader.bits_read() - bdk0) as u64;
                            crate::header_audit::with_audit_mut(|a| {
                                let e = a.lossless_dk_hist.entry(dk).or_insert((0, 0));
                                e.0 += 1;
                                e.1 += bdk;
                            });
                            let next_k = pk as i64 + dk;
                            if next_k < k_min_eff as i64 || next_k >= eff_width as i64 {
                                return Err(LpcodecError::InvalidHeader(
                                    "delta first-axis slice k out of range",
                                ));
                            }
                            next_k as u32
                        }
                    };
                    crate::header_audit::with_audit_mut(|a| {
                        a.sc_entropy_hdr_bits += (reader.bits_read() - bk0) as u64;
                    });
                    if kc >= eff_width {
                        return Err(LpcodecError::InvalidHeader("first-axis slice k out of range"));
                    }
                    prev_k = Some(kc);
                    let br0 = reader.bits_read();
                    for i in 0..inner {
                        let idx = base + i;
                        if active_valid[idx] {
                            layer.vals[idx] = read_sym(reader, kc)?;
                        }
                    }
                    crate::header_audit::with_audit_mut(|a| {
                        a.sc_payload_bits += (reader.bits_read() - br0) as u64;
                    });
                }
            }
            SliceKMode::Single => {
                let k = k_min_eff + reader.read_bits(k_hdr_bits)? as u32;
                crate::header_audit::with_audit_mut(|a| {
                    a.sc_entropy_hdr_bits += k_hdr_bits as u64;
                });
                if k >= eff_width {
                    return Err(LpcodecError::InvalidHeader("layer k out of range"));
                }
                let br0 = reader.bits_read();
                for i in 0..layer.vals.len() {
                    if active_valid[i] {
                        layer.vals[i] = read_sym(reader, k)?;
                    }
                }
                crate::header_audit::with_audit_mut(|a| {
                    a.sc_payload_bits += (reader.bits_read() - br0) as u64;
                });
            }
        }
    }

    // 4. Invert cascade passes p = m-1 down to 0.
    for p in (0..m).rev() {
        let hdr = &headers[p];
        let axis_len = hdr.axis_len;
        let tail_len: usize = eff_shape[p + 1..].iter().product();
        if axis_len <= 1 {
            if let Some(ref mut u) = undiff {
                u.start_axis = p;
            }
            continue;
        }

        // First reconstruct undiff at pass p (popping its body_p from diff_layers).
        if hdr.has_undiff {
            let body_p = diff_layers
                .pop()
                .ok_or(LpcodecError::InvalidHeader("missing layer during decode"))?;
            let coefs = hdr.undiff_coefs.unwrap_or_default();
            if hdr.use_delta {
                let next_u = undiff
                    .take()
                    .ok_or(LpcodecError::InvalidHeader("missing undiff during decode"))?;
                let prev_valid = saved_undiff_valids[p]
                    .take()
                    .ok_or(LpcodecError::InvalidHeader("missing saved valid mask"))?;
                undiff = Some(peel_undiff_inverse(
                    &next_u,
                    &body_p,
                    prev_valid,
                    p,
                    axis_len,
                    tail_len,
                    coefs,
                    hdr.undiff_a1,
                    startup,
                    hdr.undiff_ma,
                    shift,
                    eff_width,
                    eff_shadow,
                ));
            } else {
                let mut u = body_p;
                apply_ar2_inverse_layer(
                    &mut u,
                    eff_shape,
                    p,
                    coefs,
                    hdr.undiff_a1,
                    startup,
                    hdr.undiff_ma,
                    shift,
                    eff_width,
                    eff_shadow,
                );
                undiff = Some(u);
            }
        }

        // Second invert body transform on all remaining diff_layers.
        match &hdr.body {
            BodyPass::Identity => {}
            BodyPass::Homogeneous(c, a1, ma) => {
                for layer in &mut diff_layers {
                    apply_ar2_inverse_layer(
                        layer,
                        eff_shape,
                        p,
                        *c,
                        *a1,
                        startup,
                        *ma,
                        shift,
                        eff_width,
                        eff_shadow,
                    );
                }
            }
            BodyPass::Channel(gains) => {
                for layer in &mut diff_layers {
                    apply_channel_inverse_layer(layer, axis_len, gains, shift, eff_width);
                }
            }
        }
    }

    let reconstructed = undiff
        .ok_or(LpcodecError::InvalidHeader("no output layer reconstructed"))?;
    debug_assert_eq!(reconstructed.vals.len(), n);
    Ok(reconstructed.vals)
}

/// Extract a sub-chunk's raw elements from the full array into a C-contiguous Vec<u64>.
fn extract_subchunk_raw(
    data: &[u8],
    dtype: Dtype,
    full_shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    sc_shape: &[usize],
) -> Vec<u64> {
    let ndim = full_shape.len();
    let n: usize = sc_shape.iter().product();
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    let mut base_off = 0usize;
    for d in 0..ndim {
        base_off += origin[d] * full_strides[d];
    }

    if ndim >= 1 && !dtype.is_sub_byte_or_non_byte_aligned() {
        let row_len = sc_shape[ndim - 1];
        let outer_rows = n / row_len;
        let outer_ndim = ndim - 1;
        let elem_b = dtype.byte_width();
        let mut coord = [0usize; 16];
        let mut cur_off = base_off;
        for _ in 0..outer_rows {
            let b0 = cur_off * elem_b;
            let row_bytes = &data[b0..b0 + row_len * elem_b];
            match elem_b {
                1 => {
                    for &b in row_bytes {
                        out.push(b as u64);
                    }
                }
                2 => {
                    for ch in row_bytes.chunks_exact(2) {
                        out.push(u16::from_le_bytes([ch[0], ch[1]]) as u64);
                    }
                }
                4 => {
                    for ch in row_bytes.chunks_exact(4) {
                        out.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as u64);
                    }
                }
                8 => {
                    for ch in row_bytes.chunks_exact(8) {
                        out.push(u64::from_le_bytes([
                            ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                        ]));
                    }
                }
                _ => {
                    for c in 0..row_len {
                        out.push(read_raw_element(data, dtype, cur_off + c));
                    }
                }
            }
            for d in (0..outer_ndim).rev() {
                coord[d] += 1;
                cur_off += full_strides[d];
                if coord[d] < sc_shape[d] {
                    break;
                }
                cur_off -= coord[d] * full_strides[d];
                coord[d] = 0;
            }
        }
        return out;
    }

    let mut coord = vec![0usize; ndim];
    let mut cur_off = base_off;
    for _ in 0..n {
        out.push(read_raw_element(data, dtype, cur_off));
        for d in (0..ndim).rev() {
            coord[d] += 1;
            cur_off += full_strides[d];
            if coord[d] < sc_shape[d] {
                break;
            }
            cur_off -= coord[d] * full_strides[d];
            coord[d] = 0;
        }
    }
    out
}

/// Write a sub-chunk's raw elements back into the full output array buffer.
fn scatter_subchunk_raw(
    dst: &mut [u8],
    dtype: Dtype,
    full_shape: &[usize],
    full_strides: &[usize],
    origin: &[usize],
    sc_shape: &[usize],
    raw: &[u64],
) {
    let ndim = full_shape.len();
    let n = raw.len();
    if n == 0 {
        return;
    }
    let mut cur_off = 0usize;
    for d in 0..ndim {
        cur_off += origin[d] * full_strides[d];
    }

    if ndim >= 1 && !dtype.is_sub_byte_or_non_byte_aligned() {
        let row_len = sc_shape[ndim - 1];
        let outer_rows = n / row_len;
        let outer_ndim = ndim - 1;
        let elem_b = dtype.byte_width();
        let mut coord = [0usize; 16];
        for r in 0..outer_rows {
            let b0 = cur_off * elem_b;
            let row_dst = &mut dst[b0..b0 + row_len * elem_b];
            let src_row = &raw[r * row_len..(r + 1) * row_len];
            match elem_b {
                1 => {
                    for (d_b, &v) in row_dst.iter_mut().zip(src_row.iter()) {
                        *d_b = v as u8;
                    }
                }
                2 => {
                    for (ch, &v) in row_dst.chunks_exact_mut(2).zip(src_row.iter()) {
                        ch.copy_from_slice(&(v as u16).to_le_bytes());
                    }
                }
                4 => {
                    for (ch, &v) in row_dst.chunks_exact_mut(4).zip(src_row.iter()) {
                        ch.copy_from_slice(&(v as u32).to_le_bytes());
                    }
                }
                8 => {
                    for (ch, &v) in row_dst.chunks_exact_mut(8).zip(src_row.iter()) {
                        ch.copy_from_slice(&v.to_le_bytes());
                    }
                }
                _ => {
                    for (c, &v) in src_row.iter().enumerate() {
                        write_raw_element(dst, dtype, cur_off + c, v);
                    }
                }
            }
            for d in (0..outer_ndim).rev() {
                coord[d] += 1;
                cur_off += full_strides[d];
                if coord[d] < sc_shape[d] {
                    break;
                }
                cur_off -= coord[d] * full_strides[d];
                coord[d] = 0;
            }
        }
        return;
    }

    let mut coord = vec![0usize; ndim];
    for &elem in raw {
        write_raw_element(dst, dtype, cur_off, elem);
        for d in (0..ndim).rev() {
            coord[d] += 1;
            cur_off += full_strides[d];
            if coord[d] < sc_shape[d] {
                break;
            }
            cur_off -= coord[d] * full_strides[d];
            coord[d] = 0;
        }
    }
}

/// Lazy ND sub-chunk tile stepper (avoids eager O(num_tiles) heap allocation on untrusted headers).
struct SubchunkGrid<'a> {
    full_shape: &'a [usize],
    sc_shape: Vec<usize>,
    grid: Vec<usize>,
    total_tiles: usize,
}

impl<'a> SubchunkGrid<'a> {
    fn new(full_shape: &'a [usize], sc_shape: &[usize]) -> Result<Self, LpcodecError> {
        let ndim = full_shape.len();
        if ndim == 0 {
            return Ok(Self {
                full_shape,
                sc_shape: Vec::new(),
                grid: Vec::new(),
                total_tiles: 1,
            });
        }
        let mut clamped_sc = Vec::with_capacity(ndim);
        let mut grid = Vec::with_capacity(ndim);
        let mut total_tiles = 1usize;
        for d in 0..ndim {
            let f = full_shape[d];
            if f == 0 {
                return Ok(Self {
                    full_shape,
                    sc_shape: vec![0; ndim],
                    grid: vec![0; ndim],
                    total_tiles: 0,
                });
            }
            let s = sc_shape[d].max(1).min(f);
            let g = f.div_ceil(s);
            clamped_sc.push(s);
            grid.push(g);
            total_tiles = total_tiles
                .checked_mul(g)
                .ok_or(LpcodecError::InvalidHeader("subchunk grid overflow"))?;
        }
        Ok(Self {
            full_shape,
            sc_shape: clamped_sc,
            grid,
            total_tiles,
        })
    }

    fn total_tiles(&self) -> usize {
        self.total_tiles
    }

    fn tile_at(&self, mut flat_idx: usize) -> (Vec<usize>, Vec<usize>) {
        let ndim = self.full_shape.len();
        let mut origin = vec![0usize; ndim];
        let mut clipped = vec![0usize; ndim];
        for d in (0..ndim).rev() {
            let g = self.grid[d];
            let c = flat_idx % g;
            flat_idx /= g;
            let o = c * self.sc_shape[d];
            origin[d] = o;
            clipped[d] = (self.full_shape[d] - o).min(self.sc_shape[d]);
        }
        (origin, clipped)
    }
}

/// Prepare a sub-chunk's `(vals, valid, eff_width, float_meta, nan_payloads, ulp_errs, float_signs)` in order.
#[allow(clippy::type_complexity)]
fn map_subchunk_values(
    raw: &[u64],
    dtype: Dtype,
    nodata: NodataValue,
    float_mode: FloatMode,
) -> (
    Vec<i64>,
    Vec<bool>,
    u32,
    Option<FloatTransformMeta>,
    Vec<u64>,
    Vec<i64>,
    Vec<bool>,
) {
    let valid: Vec<bool> = raw
        .iter()
        .map(|&r| !nodata.is_nodata_raw(dtype, r))
        .collect();
    if dtype.is_float() {
        let (meta, vals, nan_payloads, ulp_errs, float_signs) =
            float_forward(raw, &valid, dtype, nodata, float_mode);
        let eff_width = meta.eff_width;
        (
            vals,
            valid,
            eff_width,
            Some(meta),
            nan_payloads,
            ulp_errs,
            float_signs,
        )
    } else {
        let vals: Vec<i64> = raw
            .iter()
            .zip(valid.iter())
            .map(|(&r, &ok)| if ok { int_raw_to_signed(dtype, r) } else { 0 })
            .collect();
        (vals, valid, dtype.bit_width(), None, Vec::new(), Vec::new(), Vec::new())
    }
}

/// Map a sub-chunk specifically for `GreedyCorr` / `GreedyForward` axis-order probing so
/// zero-crossing sub-chunks under `AdaptiveSignMag` / `AdaptiveSignMagFast` order axes on centered magnitudes.
fn map_subchunk_for_order_probe(
    raw: &[u64],
    dtype: Dtype,
    nodata: NodataValue,
    float_mode: FloatMode,
) -> (Vec<i64>, Vec<bool>, u32) {
    if dtype.is_float()
        && matches!(
            float_mode,
            FloatMode::AdaptiveSignMag | FloatMode::AdaptiveSignMagFast
        )
    {
        let valid: Vec<bool> = raw
            .iter()
            .map(|&r| !nodata.is_nodata_raw(dtype, r))
            .collect();
        if screen_sign_mag_gate(raw, &valid, dtype) != SignMagGate::OnlyTotalOrder {
            let (_, vals, _, _, _) =
                float_forward(raw, &valid, dtype, nodata, FloatMode::SignSplitCenteredMag);
            let or_mag = raw
                .iter()
                .zip(valid.iter())
                .fold(0u64, |acc, (&r, &ok)| {
                    if ok {
                        acc | (r & ((1u64 << (dtype.bit_width() - 1)) - 1))
                    } else {
                        acc
                    }
                });
            let m = dtype.mantissa_bits();
            let tz = if or_mag == 0 {
                m
            } else {
                or_mag.trailing_zeros().min(m)
            };
            return (vals, valid, dtype.bit_width() - 1 - tz);
        }
    }
    let (vals, valid, eff_w, _, _, _, _) = map_subchunk_values(raw, dtype, nodata, float_mode);
    (vals, valid, eff_w)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SubchunkModeStat {
    AllNodata,
    Constant,
    Palette,
    Raw,
    LpLossless,
    LpLossy,
}

#[derive(Clone, Copy)]
struct ErrorMapSpec<'a> {
    le_bytes: &'a [u8],
    shape: &'a [usize],
    scale: f64,
}

/// Encode one sub-chunk into its own byte-aligned `BitWriter`, returning `(sc_bytes, mode_stat, used_sign_mag, bd)`.
#[allow(clippy::too_many_arguments)]
fn encode_one_subchunk(
    raw_orig: &[u64],
    origin: &[usize],
    sc_shape: &[usize],
    full_shape: &[usize],
    full_strides: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    config: &EncodeConfig,
    chunk_key: Option<[u32; 4]>,
    chunk_int_mult: Option<u64>,
    lossy_spec: Option<&ChunkLossySpec>,
    cat_dict: Option<&ChunkCategoricalDict>,
    reencode_exact: bool,
    valid_range: ResolvedValidRange,
    err_map: Option<ErrorMapSpec<'_>>,
    mut entropy_acc: Option<&mut EvalAcc>,
) -> (Vec<u8>, SubchunkModeStat, bool, BitBreakdown) {
    let lossy_enabled = lossy_spec.is_some();
    let chunk_has_nodata = !matches!(config.nodata, NodataValue::None);
    let sem_cat_dict = cat_dict.filter(|d| d.is_semantic_protected);
    let raw_payload_bytes = dtype
        .packed_byte_len(raw_orig.len())
        .unwrap_or_else(|| raw_orig.len().saturating_mul(dtype.byte_width()));
    let mut writer = BitWriter::with_capacity_bytes(raw_payload_bytes + 32);
    let mut bd = BitBreakdown::default();
    let n = raw_orig.len();
    let eff_shape = plan.effective_shape(sc_shape);
    let mut raw_perm = permute_slice(raw_orig, sc_shape, &plan.perm);

    let exact_policy = LossyExactPolicy {
        preserve_signed_zero: config.preserve_signed_zero,
        preserve_zero_in_lossy: config.preserve_zero_in_lossy,
        valid_range_forbids_neg_zero: dtype.is_float() && valid_range.min_raw == Some(0),
        sem_cat_dict,
    };

    // Canonicalize `-0.0` -> `+0.0` in non-bit-exact modes (when unsigned-zero, `preserve_signed_zero == Some(false)`,
    // or `valid_range` lower-bounds at `+0.0`) and/or pre-apply deterministic `BitRound` (+ `valid_range` clamp)
    // when undithered `Relative*` is requested.
    if dtype.is_float() {
        let is_strict_lossless =
            !lossy_enabled && matches!(config.tolerance, Tolerance::Lossless);
        let allow_psz_canon =
            !matches!(config.tolerance, Tolerance::Lossless | Tolerance::Relative { .. });
        let plus_zero_is_nodata = config.nodata.is_nodata_raw(dtype, 0);
        let canon_neg_zero_for_vr = !is_strict_lossless
            && !plus_zero_is_nodata
            && (valid_range.min_raw == Some(0)
                || (allow_psz_canon && config.preserve_signed_zero == Some(false)));
        if let Some(ChunkLossySpec::FloatRel {
            keepbits,
            unsigned_zero,
        }) = lossy_spec
            && chunk_key.is_none()
        {
            let uz = (*unsigned_zero || canon_neg_zero_for_vr)
                && !exact_policy.is_forbidden_recon(dtype, config.nodata, 0);
            for r in &mut raw_perm {
                if !config.nodata.is_nodata_raw(dtype, *r)
                    && !exact_policy.must_passthrough(dtype, *r)
                {
                    let rc = if uz {
                        canonicalize_float_zero_raw(dtype, *r)
                    } else {
                        *r & dtype.width_mask()
                    };
                    let cand = clamp_raw_to_valid_range(dtype, bitround_raw(dtype, rc, *keepbits), valid_range)
                        & dtype.width_mask();
                    *r = if !exact_policy.is_forbidden_recon(dtype, config.nodata, cand) {
                        cand
                    } else {
                        clamp_raw_to_valid_range(dtype, rc, valid_range) & dtype.width_mask()
                    };
                }
            }
        } else if (matches!(config.tolerance, Tolerance::LosslessUnsignedZero)
            || canon_neg_zero_for_vr)
            && !exact_policy.is_forbidden_recon(dtype, config.nodata, 0)
        {
            for r in &mut raw_perm {
                if !config.nodata.is_nodata_raw(dtype, *r)
                    && !exact_policy.must_passthrough(dtype, *r)
                {
                    *r = canonicalize_float_zero_raw(dtype, *r);
                }
            }
        }
    }

    let valid: Vec<bool> = raw_perm
        .iter()
        .map(|&r| !config.nodata.is_nodata_raw(dtype, r))
        .collect();
    let num_valid = valid.iter().filter(|&&v| v).count();
    let has_nodata = num_valid < n;
    let raw_bytes_cost = 1 + raw_payload_bytes;
    let raw_bits_cost = raw_bytes_cost * 8;

    let nan_payloads_fast = if dtype.is_float() && has_nodata && matches!(config.nodata, NodataValue::FloatNaN) {
        let canon = canonical_nan_bits(dtype);
        let all_canon = raw_perm
            .iter()
            .zip(valid.iter())
            .all(|(&r, &ok)| ok || r == canon);
        if all_canon {
            Vec::new()
        } else {
            raw_perm
                .iter()
                .zip(valid.iter())
                .filter(|&(_, &ok)| !ok)
                .map(|(&r, _)| r)
                .collect()
        }
    } else {
        Vec::new()
    };

    let mut mapped_cache: Option<(
        Vec<i64>,
        u32,
        Option<FloatTransformMeta>,
        Vec<u64>,
        Vec<i64>,
        Vec<bool>,
    )> = if !lossy_enabled && dtype.is_float() && !config.float_mode.is_bit_exact() {
        let (vals, _, ew, fm, np, ue, fs) =
            map_subchunk_values(&raw_perm, dtype, config.nodata, config.float_mode);
        Some((vals, ew, fm, np, ue, fs))
    } else {
        None
    };

    let emit_raw_fallback = |raw_o: &[u64]| -> (Vec<u8>, SubchunkModeStat, bool, BitBreakdown) {
        let mut rw = BitWriter::with_capacity_bytes(raw_bytes_cost);
        write_sc_mode(&mut rw, ScMode::Raw, chunk_has_nodata);
        let mut raw_bytes = vec![0u8; raw_payload_bytes];
        let is_strict_lossless =
            !lossy_enabled && matches!(config.tolerance, Tolerance::Lossless);
        let allow_psz_canon =
            !matches!(config.tolerance, Tolerance::Lossless | Tolerance::Relative { .. });
        let canon_zero = dtype.is_float()
            && !is_strict_lossless
            && (matches!(
                config.tolerance,
                Tolerance::LosslessUnsignedZero | Tolerance::RelativeUnsignedZero { .. }
            ) || valid_range.min_raw == Some(0)
                || (allow_psz_canon && config.preserve_signed_zero == Some(false)));
        for (i, &r) in raw_o.iter().enumerate() {
            let rc = if config.nodata.is_nodata_raw(dtype, r)
                || exact_policy.must_passthrough(dtype, r)
            {
                r
            } else {
                let r1 = if canon_zero {
                    canonicalize_float_zero_raw(dtype, r)
                } else {
                    r
                };
                if !valid_range.is_none() {
                    clamp_raw_to_valid_range(dtype, r1, valid_range)
                } else {
                    r1
                }
            };
            write_raw_element(&mut raw_bytes, dtype, i, rc);
        }
        rw.write_aligned_bytes(&raw_bytes);
        let bytes = rw.finish();
        let mut rbd = BitBreakdown::default();
        rbd.raw_bits = bytes.len() * 8;
        (bytes, SubchunkModeStat::Raw, false, rbd)
    };

    // 1. ALL_NODATA mode (`chunk_has_nodata` is guaranteed true whenever `num_valid == 0 && n > 0`).
    if num_valid == 0 && chunk_has_nodata {
        let mut trial = BitWriter::new();
        write_sc_mode(&mut trial, ScMode::AllNodata, true);
        if matches!(config.nodata, NodataValue::FloatNaN) && dtype.is_float() {
            let all_canon = nan_payloads_fast.is_empty();
            trial.write_bit(all_canon);
            if !all_canon {
                write_nan_payloads(&mut trial, &nan_payloads_fast, dtype.bit_width());
            }
        }
        if trial.byte_len() <= raw_bytes_cost {
            bd.sc_mode_bits = trial.bit_len();
            return (trial.finish(), SubchunkModeStat::AllNodata, false, bd);
        }
    }

    // 2. CONSTANT mode (allowed when lossless/undithered, when `preserve_zero_in_lossy` holds on an
    // all-zero tile, or when the constant value is a protected semantic categorical value!).
    if num_valid > 0 {
        let first_idx = valid.iter().position(|&v| v).unwrap();
        let first_raw_masked = raw_perm[first_idx] & dtype.width_mask();
        let first_is_zero = if dtype.is_float() {
            canonicalize_float_zero_raw(dtype, first_raw_masked) == 0
        } else {
            first_raw_masked == 0
        };
        let first_is_sem_cat = sem_cat_dict.is_some_and(|sd| sd.contains(dtype, first_raw_masked));
        let allow_const = chunk_key.is_none()
            || (config.preserve_zero_in_lossy && first_is_zero)
            || first_is_sem_cat;
        let is_const = allow_const
            && if !first_is_sem_cat
                && let Some((ref c_vals, _, _, _, _, _)) = mapped_cache
            {
                let first_val = c_vals[first_idx];
                c_vals
                    .iter()
                    .zip(valid.iter())
                    .all(|(&v, &ok)| !ok || v == first_val)
            } else {
                raw_perm
                    .iter()
                    .zip(valid.iter())
                    .all(|(&r, &ok)| !ok || (r & dtype.width_mask()) == first_raw_masked)
            };
        if is_const {
            let const_raw = if let Some((ref c_vals, _, Some(fmeta), _, _, _)) = mapped_cache {
                float_inverse(
                    &[c_vals[first_idx]],
                    &[true],
                    dtype,
                    config.nodata,
                    fmeta,
                    &[],
                    &[],
                    &[false],
                )
                .map(|v| v[0])
                .unwrap_or(raw_perm[first_idx] & dtype.width_mask())
            } else {
                raw_perm[first_idx] & dtype.width_mask()
            };
            let mut trial = BitWriter::new();
            write_sc_mode(&mut trial, ScMode::Constant, chunk_has_nodata);
            if chunk_has_nodata {
                trial.write_bit(has_nodata);
            }
            bd.sc_mode_bits += trial.bit_len();
            if has_nodata {
                let bm = trial.bit_len();
                encode_mask(&mut trial, &valid, &eff_shape, config.mask_coding);
                bd.mask_bits += trial.bit_len() - bm;
            }
            if dtype.is_float() && has_nodata && matches!(config.nodata, NodataValue::FloatNaN) {
                let all_canon = nan_payloads_fast.is_empty();
                trial.write_bit(all_canon);
                bd.float_meta_bits += 1;
                if !all_canon {
                    let bn = trial.bit_len();
                    write_nan_payloads(&mut trial, &nan_payloads_fast, dtype.bit_width());
                    bd.residual_bits += trial.bit_len() - bn;
                }
            }
            trial.write_bits(const_raw, dtype.bit_width());
            bd.corner_bits += dtype.bit_width() as usize;
            if trial.byte_len() <= raw_bytes_cost {
                return (trial.finish(), SubchunkModeStat::Constant, false, bd);
            }
            bd = BitBreakdown::default();
        }
    }

    // 2b. If every valid element in this sub-chunk is a protected semantic categorical value (`>= 2` symbols),
    // encode the sub-chunk directly as a lossless `Palette` tile even when `lossy_enabled` is true!
    if config.palette_subchunk
        && let Some(sd) = sem_cat_dict
        && num_valid >= 16
        && raw_perm
            .iter()
            .zip(valid.iter())
            .all(|(&r, &ok)| !ok || sd.contains(dtype, r))
        && let Some((pal_w, pal_sc_b, pal_m_b, pal_f_b, pal_c_b)) = try_encode_palette_subchunk(
            &raw_perm,
            &valid,
            &eff_shape,
            dtype,
            config.nodata,
            has_nodata,
            &nan_payloads_fast,
            config.mask_coding,
            cat_dict,
        )
        && pal_w.byte_len() <= raw_bytes_cost
    {
        bd.sc_mode_bits += pal_sc_b;
        bd.mask_bits += pal_m_b;
        bd.float_meta_bits += pal_f_b;
        bd.corner_bits += pal_c_b;
        return (pal_w.finish(), SubchunkModeStat::Palette, false, bd);
    }

    // 2c. On auto-discovered pure categorical chunks (`!is_semantic_protected`) under `Effort::Fast`,
    // try `Palette` directly and skip wasted `AR(2)` linear-prediction cascades when `Palette` wins!
    if config.palette_subchunk
        && config.effort == Effort::Fast
        && !lossy_enabled
        && entropy_acc.is_none()
        && cat_dict.is_some_and(|cd| !cd.is_semantic_protected)
        && (!dtype.is_float() || config.float_mode.is_bit_exact())
        && let Some((pal_w, pal_sc_b, pal_m_b, pal_f_b, pal_c_b)) = try_encode_palette_subchunk(
            &raw_perm,
            &valid,
            &eff_shape,
            dtype,
            config.nodata,
            has_nodata,
            &nan_payloads_fast,
            config.mask_coding,
            cat_dict,
        )
        && pal_w.byte_len() <= raw_bytes_cost
    {
        bd.sc_mode_bits += pal_sc_b;
        bd.mask_bits += pal_m_b;
        bd.float_meta_bits += pal_f_b;
        bd.corner_bits += pal_c_b;
        return (pal_w.finish(), SubchunkModeStat::Palette, false, bd);
    }

    // 3. Bounded-error Lossy Sub-Chunk Mode (`lossy_spec.is_some()`).
    if let Some(lspec) = lossy_spec {
        if num_valid == 0 {
            return emit_raw_fallback(raw_orig);
        }
        let r64_perm = chunk_key.map(|ck| {
            let r64_orig = fill_subchunk_global_r64(ck, full_strides, origin, sc_shape);
            permute_slice(&r64_orig, sc_shape, &plan.perm)
        });
        let err_perm = err_map.map(|em| {
            extract_subchunk_max_err_perm(
                em.le_bytes,
                em.shape,
                em.scale,
                full_shape,
                origin,
                sc_shape,
                &plan.perm,
            )
        });
        let cascade_fn = |w_q: &mut BitWriter, q_vals: &[i64], q_valid: &[bool], q_width: u32| {
            let mut tmp_bd = BitBreakdown::default();
            let q_has_invalid = q_valid.iter().any(|&v| !v);
            encode_subchunk_lp_shadow_and_cascade(
                w_q,
                q_vals.to_vec(),
                q_valid.to_vec(),
                &eff_shape,
                q_width,
                q_has_invalid,
                false,
                config,
                &mut tmp_bd,
                None,
            );
        };
        let scalar_max_abs_err = match config.tolerance {
            Tolerance::Absolute { max_error } => Some(max_error),
            Tolerance::AbsAndRel { max_abs_error, .. } if max_abs_error > 0.0 => {
                Some(max_abs_error)
            }
            _ => None,
        };
        if let Some((lossy_body, recon_perm)) = try_encode_lossy_subchunk(
            &raw_perm,
            &valid,
            &nan_payloads_fast,
            r64_perm.as_deref(),
            origin,
            sc_shape,
            &plan.perm,
            &eff_shape,
            dtype,
            config.nodata,
            lspec,
            valid_range,
            exact_policy,
            err_perm.as_deref(),
            scalar_max_abs_err,
            reencode_exact,
            config.mask_coding,
            config.dominant_bg,
            config.preserve_zero_in_lossy,
            config.dither_cond,
            config.effort,
            &cascade_fn,
        ) {
            let mut lw = BitWriter::with_capacity_bytes(lossy_body.byte_len() + 4);
            write_sc_mode(&mut lw, ScMode::Lp, chunk_has_nodata);
            lw.append_bitwriter(&lossy_body);
            if lw.byte_len() <= raw_bytes_cost {
                bd.sc_mode_bits = 1;
                bd.residual_bits = lossy_body.bit_len();
                return (lw.finish(), SubchunkModeStat::LpLossy, false, bd);
            } else {
                let recon_orig = unpermute_slice_owned(recon_perm, sc_shape, &plan.perm);
                return emit_raw_fallback(&recon_orig);
            }
        }
    }

    // Optional semantic categorical overlay for lossless LP sub-chunks (`sem_cat_dict.is_some()`):
    let mut sem_lp_w: Option<(BitWriter, bool)> = None;
    let cont_valid: Vec<bool> = if let Some(sd) = sem_cat_dict {
        let mut sw = BitWriter::new();
        let ov = encode_semantic_cat_overlay(
            &mut sw,
            &raw_perm,
            &valid,
            &eff_shape,
            dtype,
            sd,
            config.mask_coding,
        );
        let any_cat = ov.iter().any(Option::is_some);
        sem_lp_w = Some((sw, any_cat));
        (0..n).map(|i| valid[i] && ov[i].is_none()).collect()
    } else {
        valid.clone()
    };
    let sem_lp_ref = sem_lp_w.as_ref().map(|(sw, ac)| (sw, *ac));

    let (vals, eff_width, float_meta, nan_payloads, ulp_errs, float_signs) =
        if sem_lp_ref.is_none_or(|(_, ac)| !ac) {
            if let Some(mc) = mapped_cache.take() {
                mc
            } else {
                let (vals, _, ew, fm, np, ue, fs) =
                    map_subchunk_values(&raw_perm, dtype, config.nodata, config.float_mode);
                (vals, ew, fm, np, ue, fs)
            }
        } else if dtype.is_float() {
            let (mut fm, fv, _, fu, fs) = float_forward(
                &raw_perm,
                &cont_valid,
                dtype,
                NodataValue::None,
                config.float_mode,
            );
            fm.all_nans_canonical = nan_payloads_fast.is_empty();
            let ew = fm.eff_width;
            (fv, ew, Some(fm), nan_payloads_fast.clone(), fu, fs)
        } else {
            let fv: Vec<i64> = raw_perm
                .iter()
                .zip(cont_valid.iter())
                .map(|(&r, &ok)| if ok { int_raw_to_signed(dtype, r) } else { 0 })
                .collect();
            (fv, dtype.bit_width(), None, Vec::new(), Vec::new(), Vec::new())
        };

    // 4. Lossless LP mode (plus AdaptiveSignMag, >50% dominant_bg, sub-50% zero bg, and Palette).
    let lp_prefix_bits = 1usize;
    let mut best_lp = BitWriter::with_capacity_bytes(raw_payload_bytes + 32);
    let mut best_bd = BitBreakdown::default();
    let mut best_ent = entropy_acc.as_deref().map(EvalAcc::empty_like);
    let mut best_is_sign_mag =
        float_meta.is_some_and(|m| m.kind == FloatEncodingKind::SignSplitCenteredMag);
    encode_subchunk_lp_body(
        &mut best_lp,
        vals,
        &valid,
        sem_lp_ref,
        cont_valid.clone(),
        None,
        &eff_shape,
        dtype,
        eff_width,
        float_meta,
        &nan_payloads,
        &ulp_errs,
        &float_signs,
        has_nodata,
        chunk_int_mult,
        config,
        &mut best_bd,
        best_ent.as_mut(),
    );

    if dtype.is_float()
        && float_meta.is_some_and(|m| m.kind == FloatEncodingKind::DecimalScale && !m.all_ulp_zero)
    {
        let (mut tz_fm, tz_vals, _, _, _) = float_forward(
            &raw_perm,
            &cont_valid,
            dtype,
            NodataValue::None,
            FloatMode::TotalOrderTzSqueeze,
        );
        tz_fm.all_nans_canonical = float_meta.map_or(true, |m| m.all_nans_canonical);
        let mut tz_trial = BitWriter::with_capacity_bytes(best_lp.byte_len() + 32);
        let mut tz_bd = BitBreakdown::default();
        let mut tz_ent = entropy_acc.as_deref().map(EvalAcc::empty_like);
        encode_subchunk_lp_body(
            &mut tz_trial,
            tz_vals,
            &valid,
            sem_lp_ref,
            cont_valid.clone(),
            None,
            &eff_shape,
            dtype,
            tz_fm.eff_width,
            Some(tz_fm),
            &nan_payloads,
            &[],
            &[],
            has_nodata,
            chunk_int_mult,
            config,
            &mut tz_bd,
            tz_ent.as_mut(),
        );
        if tz_trial.bit_len() < best_lp.bit_len() {
            best_lp = tz_trial;
            best_bd = tz_bd;
            best_ent = tz_ent;
        }
    }

    let try_sign_mag = dtype.is_float()
        && float_meta.is_some_and(|m| {
            m.kind == FloatEncodingKind::TotalOrderTzSqueeze
                || (m.kind == FloatEncodingKind::DecimalScale && !m.all_ulp_zero)
        })
        && match config.float_mode {
            FloatMode::AdaptiveSignMag => true,
            FloatMode::AdaptiveSignMagFast => {
                let g = screen_sign_mag_gate(&raw_perm, &cont_valid, dtype);
                g == SignMagGate::TryBoth
                    || (g == SignMagGate::OnlySignMag
                        && float_meta.is_some_and(|m| m.kind == FloatEncodingKind::DecimalScale))
            }
            _ => false,
        };
    if try_sign_mag {
        let all_canon = float_meta.map_or(true, |m| m.all_nans_canonical);
        let (sm_meta, sm_vals, sm_signs) =
            float_forward_sign_mag(&raw_perm, &cont_valid, dtype, all_canon);
        let mut sm_trial = BitWriter::with_capacity_bytes(best_lp.byte_len() + 32);
        let mut sm_bd = BitBreakdown::default();
        let mut sm_ent = entropy_acc.as_deref().map(EvalAcc::empty_like);
        encode_subchunk_lp_body(
            &mut sm_trial,
            sm_vals,
            &valid,
            sem_lp_ref,
            cont_valid.clone(),
            None,
            &eff_shape,
            dtype,
            sm_meta.eff_width,
            Some(sm_meta),
            &nan_payloads,
            &[],
            &sm_signs,
            has_nodata,
            chunk_int_mult,
            config,
            &mut sm_bd,
            sm_ent.as_mut(),
        );
        if sm_trial.bit_len() < best_lp.bit_len() {
            best_lp = sm_trial;
            best_bd = sm_bd;
            best_ent = sm_ent;
            best_is_sign_mag = true;
        }
    }

    let bg_candidate = if config.dominant_bg && (config.float_mode.is_bit_exact() || !dtype.is_float())
    {
        find_dominant_background(&raw_perm, &cont_valid)
            .map(|(bg, _)| bg)
            .or_else(|| {
                if config.sub50_float_zero_bg {
                    if dtype.is_float() {
                        find_sub50_float_zero_bg(&raw_perm, &cont_valid, dtype)
                    } else {
                        find_sub50_int_zero_bg(&raw_perm, &cont_valid, dtype)
                    }
                } else {
                    None
                }
            })
    } else {
        None
    };

    if let Some(bg_raw) = bg_candidate {
        let fg_valid: Vec<bool> = raw_perm
            .iter()
            .zip(cont_valid.iter())
            .map(|(&r, &ok)| ok && (r & dtype.width_mask()) != (bg_raw & dtype.width_mask()))
            .collect();
        let (fg_vals, fg_eff_w, fg_fmeta, fg_ulps, fg_signs) = if dtype.is_float() {
            let (mut fm, fv, _, fu, fs) =
                float_forward(&raw_perm, &fg_valid, dtype, NodataValue::None, config.float_mode);
            fm.all_nans_canonical = float_meta.map_or(true, |m| m.all_nans_canonical);
            let ew = fm.eff_width;
            (fv, ew, Some(fm), fu, fs)
        } else {
            let fv: Vec<i64> = raw_perm
                .iter()
                .zip(fg_valid.iter())
                .map(|(&r, &ok)| if ok { int_raw_to_signed(dtype, r) } else { 0 })
                .collect();
            (fv, dtype.bit_width(), None, Vec::new(), Vec::new())
        };
        let mut bg_trial = BitWriter::with_capacity_bytes(best_lp.byte_len() + 32);
        let mut bg_bd = BitBreakdown::default();
        let mut bg_ent = entropy_acc.as_deref().map(EvalAcc::empty_like);
        encode_subchunk_lp_body(
            &mut bg_trial,
            fg_vals,
            &valid,
            sem_lp_ref,
            fg_valid.clone(),
            Some(bg_raw),
            &eff_shape,
            dtype,
            fg_eff_w,
            fg_fmeta,
            &nan_payloads,
            &fg_ulps,
            &fg_signs,
            has_nodata,
            chunk_int_mult,
            config,
            &mut bg_bd,
            bg_ent.as_mut(),
        );
        if bg_trial.bit_len() < best_lp.bit_len() {
            best_lp = bg_trial;
            best_bd = bg_bd;
            best_ent = bg_ent;
            best_is_sign_mag =
                fg_fmeta.is_some_and(|m| m.kind == FloatEncodingKind::SignSplitCenteredMag);
        }

        if dtype.is_float()
            && fg_fmeta
                .is_some_and(|m| m.kind == FloatEncodingKind::DecimalScale && !m.all_ulp_zero)
        {
            let (mut tz_fm, tz_vals, _, _, _) = float_forward(
                &raw_perm,
                &fg_valid,
                dtype,
                NodataValue::None,
                FloatMode::TotalOrderTzSqueeze,
            );
            tz_fm.all_nans_canonical = float_meta.map_or(true, |m| m.all_nans_canonical);
            let mut bg_tz_trial = BitWriter::with_capacity_bytes(best_lp.byte_len() + 32);
            let mut bg_tz_bd = BitBreakdown::default();
            let mut bg_tz_ent = entropy_acc.as_deref().map(EvalAcc::empty_like);
            encode_subchunk_lp_body(
                &mut bg_tz_trial,
                tz_vals,
                &valid,
                sem_lp_ref,
                fg_valid.clone(),
                Some(bg_raw),
                &eff_shape,
                dtype,
                tz_fm.eff_width,
                Some(tz_fm),
                &nan_payloads,
                &[],
                &[],
                has_nodata,
                chunk_int_mult,
                config,
                &mut bg_tz_bd,
                bg_tz_ent.as_mut(),
            );
            if bg_tz_trial.bit_len() < best_lp.bit_len() {
                best_lp = bg_tz_trial;
                best_bd = bg_tz_bd;
                best_ent = bg_tz_ent;
                best_is_sign_mag = false;
            }
        }

        let try_fg_sm = dtype.is_float()
            && fg_fmeta.is_some_and(|m| {
                m.kind == FloatEncodingKind::TotalOrderTzSqueeze
                    || (m.kind == FloatEncodingKind::DecimalScale && !m.all_ulp_zero)
            })
            && match config.float_mode {
                FloatMode::AdaptiveSignMag => true,
                FloatMode::AdaptiveSignMagFast => {
                    let g = screen_sign_mag_gate(&raw_perm, &fg_valid, dtype);
                    g == SignMagGate::TryBoth
                        || (g == SignMagGate::OnlySignMag
                            && fg_fmeta
                                .is_some_and(|m| m.kind == FloatEncodingKind::DecimalScale))
                }
                _ => false,
            };
        if try_fg_sm {
            let all_canon = float_meta.map_or(true, |m| m.all_nans_canonical);
            let (sm_meta, sm_vals, sm_signs) =
                float_forward_sign_mag(&raw_perm, &fg_valid, dtype, all_canon);
            let mut sm_bg_trial = BitWriter::with_capacity_bytes(best_lp.byte_len() + 32);
            let mut sm_bg_bd = BitBreakdown::default();
            let mut sm_bg_ent = entropy_acc.as_deref().map(EvalAcc::empty_like);
            encode_subchunk_lp_body(
                &mut sm_bg_trial,
                sm_vals,
                &valid,
                sem_lp_ref,
                fg_valid,
                Some(bg_raw),
                &eff_shape,
                dtype,
                sm_meta.eff_width,
                Some(sm_meta),
                &nan_payloads,
                &[],
                &sm_signs,
                has_nodata,
                chunk_int_mult,
                config,
                &mut sm_bg_bd,
                sm_bg_ent.as_mut(),
            );
            if sm_bg_trial.bit_len() < best_lp.bit_len() {
                best_lp = sm_bg_trial;
                best_bd = sm_bg_bd;
                best_ent = sm_bg_ent;
                best_is_sign_mag = true;
            }
        }
    }

    // 5. Categorical `Palette` mode (`2..=256` distinct valid raw symbols: Gray vs 3D neighbor-match + Dual).
    if config.palette_subchunk
        && !lossy_enabled
        && (!dtype.is_float() || config.float_mode.is_bit_exact())
        && let Some((pal_w, pal_sc_b, pal_m_b, pal_f_b, pal_c_b)) = try_encode_palette_subchunk(
            &raw_perm,
            &valid,
            &eff_shape,
            dtype,
            config.nodata,
            has_nodata,
            &nan_payloads,
            config.mask_coding,
            cat_dict,
        )
    {
        let lp_bits_cur = lp_prefix_bits + best_lp.bit_len();
        if pal_w.bit_len() < lp_bits_cur && pal_w.byte_len() <= raw_bytes_cost {
            bd.sc_mode_bits += pal_sc_b;
            bd.mask_bits += pal_m_b;
            bd.float_meta_bits += pal_f_b;
            bd.corner_bits += pal_c_b;
            return (pal_w.finish(), SubchunkModeStat::Palette, false, bd);
        }
    }

    let lp_bits = lp_prefix_bits + best_lp.bit_len();
    if lp_bits <= raw_bits_cost {
        write_sc_mode(&mut writer, ScMode::Lp, chunk_has_nodata);
        bd.sc_mode_bits += lp_prefix_bits;
        bd.add_assign(&best_bd);
        if let (Some(acc), Some(ref ent)) = (entropy_acc.as_deref_mut(), best_ent) {
            acc.add_assign(ent);
        }
        writer.append_bitwriter(&best_lp);
        let out_bytes = writer.finish();
        if out_bytes.len() <= raw_bytes_cost {
            return (out_bytes, SubchunkModeStat::LpLossless, best_is_sign_mag, bd);
        }
    }

    emit_raw_fallback(raw_orig)
}

/// Select representative sub-chunk indices evenly spaced across `tiles`.
fn select_sample_tile_indices(num_tiles: usize, max_samples: usize) -> Vec<usize> {
    if num_tiles == 0 {
        return vec![];
    }
    if max_samples == 0 || num_tiles <= max_samples {
        return (0..num_tiles).collect();
    }
    let mut out = Vec::with_capacity(max_samples);
    for i in 0..max_samples {
        let idx = (i * num_tiles + num_tiles / 2) / max_samples;
        if out.last().copied() != Some(idx) {
            out.push(idx);
        }
    }
    out
}

/// Apply one forward pass along arbitrary axis `a` of an `n`-D tensor `(vals, valid, shape)`,
/// returning `(next_undiff, body_layer)` (both in their respective shapes).
/// Used exclusively by `select_order_greedy_forward` to evaluate candidate next axes in O(n^2).
fn greedy_step_pass(
    undiff: &Option<(Vec<i64>, Vec<bool>, Vec<usize>)>,
    diff_layers: &[(Vec<i64>, Vec<bool>, Vec<usize>)],
    chosen_so_far: usize,
    rem_axis_idx: usize,
    eff_width: u32,
    config: &EncodeConfig,
) -> (
    Option<(Vec<i64>, Vec<bool>, Vec<usize>)>,
    Vec<(Vec<i64>, Vec<bool>, Vec<usize>)>,
    u64,
) {
    let shift = config.coef_shift;
    let k_min_eff = config.k_min.min(eff_width - 1);
    let mut new_diffs = Vec::with_capacity(diff_layers.len() + 1);
    let mut extra_bits = 0u64;

    // 1. Transform all existing diff_layers along axis `chosen_so_far + rem_axis_idx`.
    let axis_in_diff = chosen_so_far + rem_axis_idx;
    if !diff_layers.is_empty() {
        let mut gram = Ar2Gram::new();
        let mut g1 = Ar1Gram::new();
        for (vals, valid, shape) in diff_layers {
            let axis_len = shape[axis_in_diff];
            if axis_len < 2 || (axis_len < 3 && !config.short_axis_ar1) {
                continue;
            }
            let inner: usize = shape[axis_in_diff + 1..].iter().product();
            let block = axis_len * inner;
            let outer = vals.len() / block;
            let mut fv = vec![0i64; axis_len];
            let mut fm = vec![false; axis_len];
            for o in 0..outer {
                let base = o * block;
                for i in 0..inner {
                    for t in 0..axis_len {
                        let idx = base + t * inner + i;
                        fv[t] = vals[idx];
                        fm[t] = valid[idx];
                    }
                    if axis_len >= 3 {
                        gram.push_fiber(&fv, &fm, config.ols_interp_1gap);
                    }
                    if config.short_axis_ar1 {
                        g1.push_fiber_all_pairs(&fv, &fm);
                    }
                }
            }
        }
        let coefs = if gram.count() >= 2 {
            gram.solve(shift)
        } else if config.short_axis_ar1 && g1.count() >= 2 {
            Ar2Coefs {
                c1: g1.solve(shift, false),
                c2: 0,
            }
        } else {
            Ar2Coefs::default()
        };
        let a1_sd = stepdown_ar2_for_mode(coefs, shift, config.startup_mode);
        extra_bits += coef_bit_cost(coefs, shift);
        for (vals, valid, shape) in diff_layers {
            let mut v = vals.clone();
            let axis_len = shape[axis_in_diff];
            if axis_len >= 2 && (coefs.c1 != 0 || coefs.c2 != 0) {
                let inner: usize = shape[axis_in_diff + 1..].iter().product();
                let block = axis_len * inner;
                let outer = v.len() / block;
                for o in 0..outer {
                    let base = o * block;
                    for i in 0..inner {
                        let mut st = Ar2State::with_startup(
                            coefs,
                            a1_sd,
                            config.startup_mode,
                            Ma2Coefs::default(),
                            shift,
                            eff_width,
                            config.shadow_mode,
                        );
                        for t in 0..axis_len {
                            let idx = base + t * inner + i;
                            if valid[idx] {
                                v[idx] = st.encode_valid(v[idx]);
                            } else {
                                st.on_nodata();
                            }
                        }
                    }
                }
            }
            // Permute `axis_in_diff` into slot `chosen_so_far` so remaining axes stay aligned!
            let mut perm: Vec<usize> = (0..shape.len()).collect();
            let ax = perm.remove(axis_in_diff);
            perm.insert(chosen_so_far, ax);
            let p_vals = permute_slice(&v, shape, &perm);
            let p_valid = permute_slice(valid, shape, &perm);
            let p_shape: Vec<usize> = perm.iter().map(|&d| shape[d]).collect();
            new_diffs.push((p_vals, p_valid, p_shape));
        }
    }

    // 2. Transform `undiff` along axis `rem_axis_idx` (peeling it into `next_undiff` + `body_p`).
    let mut next_undiff = None;
    if let Some((u_vals, u_valid, u_shape)) = undiff {
        let axis_len = u_shape[rem_axis_idx];
        let mut perm: Vec<usize> = (0..u_shape.len()).collect();
        let ax = perm.remove(rem_axis_idx);
        perm.insert(0, ax);
        let p_vals = permute_slice(u_vals, u_shape, &perm);
        let p_valid = permute_slice(u_valid, u_shape, &perm);
        let p_shape: Vec<usize> = perm.iter().map(|&d| u_shape[d]).collect();
        let tail_len: usize = p_shape[1..].iter().product();

        if axis_len <= 1 {
            next_undiff = Some((p_vals, p_valid, p_shape[1..].to_vec()));
        } else {
            let layer_u = Layer {
                start_axis: 0,
                vals: p_vals,
                valid: p_valid,
            };
            let use_delta = !matches!(config.delta_policy, DeltaPolicy::NoDelta);
            if use_delta {
                let cands = fit_undiff_delta_ar2_cands(
                    &layer_u,
                    axis_len,
                    tail_len,
                    shift,
                    eff_width,
                    config.ols_interp_1gap,
                    config.short_axis_ar1,
                    config.robust_ols,
                );
                let coefs = cands[0];
                let a1_sd = stepdown_ar2_for_mode(coefs, shift, config.startup_mode);
                extra_bits += coef_bit_cost(coefs, shift);
                let (nu, body_p) = peel_undiff_forward(
                    &layer_u,
                    0,
                    axis_len,
                    tail_len,
                    coefs,
                    a1_sd,
                    config.startup_mode,
                    Ma2Coefs::default(),
                    shift,
                    eff_width,
                    config.shadow_mode,
                );
                // Pad body_p shape to match diff_layers' coordinate system (`chosen_so_far` leading dims of 1).
                let mut full_b_shape = vec![1usize; chosen_so_far];
                full_b_shape.extend_from_slice(&p_shape);
                new_diffs.push((body_p.vals, body_p.valid, full_b_shape));
                next_undiff = Some((nu.vals, nu.valid, p_shape[1..].to_vec()));
            } else {
                let cands = fit_body_ar2_cands(
                    core::slice::from_ref(&layer_u),
                    &p_shape,
                    0,
                    shift,
                    config.ols_interp_1gap,
                    config.short_axis_ar1,
                    config.robust_ols,
                );
                let coefs = cands[0];
                let a1_sd = stepdown_ar2_for_mode(coefs, shift, config.startup_mode);
                extra_bits += coef_bit_cost(coefs, shift);
                let mut body_p = layer_u;
                apply_ar2_forward_layer(
                    &mut body_p,
                    &p_shape,
                    0,
                    coefs,
                    a1_sd,
                    config.startup_mode,
                    Ma2Coefs::default(),
                    shift,
                    eff_width,
                    config.shadow_mode,
                );
                let mut full_b_shape = vec![1usize; chosen_so_far];
                full_b_shape.extend_from_slice(&p_shape);
                new_diffs.push((body_p.vals, body_p.valid, full_b_shape));
                next_undiff = None;
            }
        }
    }

    // Estimate total bit cost across all diff_layers + remaining undiff.
    let mut est_bits = extra_bits;
    for (vals, valid, _) in &new_diffs {
        let (cnt, nv) = layer_counts(vals, valid, eff_width);
        if nv > 0 {
            est_bits += best_signed_subexp_k(&cnt, eff_width, k_min_eff).1;
        }
    }
    if let Some((vals, valid, _)) = &next_undiff {
        let (cnt, nv) = layer_counts(vals, valid, eff_width);
        if nv > 0 {
            est_bits += best_signed_subexp_k(&cnt, eff_width, k_min_eff).1;
        }
    }

    (next_undiff, new_diffs, est_bits)
}

/// O(n^2) sequential residual greedy axis-order selector.
///
/// Uses single-axis greedy steps for steps `0..ndim-2`, then evaluates the final 2 remaining axes
/// in both orders with the exact sub-chunk encoder so trailing channel-mode, per-slice `k[c]`, and
/// mask XOR-stride interactions are captured exactly.
fn select_order_greedy_forward(
    raw_samples: &[(Vec<u64>, Vec<usize>)],
    mapped_samples: &[(Vec<i64>, Vec<bool>, Vec<usize>, u32)],
    ndim: usize,
    dtype: Dtype,
    config: &EncodeConfig,
) -> DimPlan {
    if ndim <= 1 || mapped_samples.is_empty() {
        return DimPlan::identity(ndim);
    }

    let mut remaining: Vec<usize> = (0..ndim).collect();
    let mut chosen: Vec<usize> = Vec::with_capacity(ndim);

    // Maintain working cascade state per sampled sub-chunk.
    let mut states: Vec<(
        Option<(Vec<i64>, Vec<bool>, Vec<usize>)>,
        Vec<(Vec<i64>, Vec<bool>, Vec<usize>)>,
        u32,
    )> = mapped_samples
        .iter()
        .map(|(v, m, s, w)| (Some((v.clone(), m.clone(), s.clone())), Vec::new(), *w))
        .collect();

    for step in 0..ndim {
        if remaining.len() == 1 {
            chosen.push(remaining.pop().unwrap());
            break;
        }
        if remaining.len() == 2 {
            // Exact evaluation of the 2 remaining orders (a, b) vs (b, a).
            let mut p1 = chosen.clone();
            p1.push(remaining[0]);
            p1.push(remaining[1]);
            let mut p2 = chosen.clone();
            p2.push(remaining[1]);
            p2.push(remaining[0]);
            let plan1 = DimPlan {
                perm: p1,
                groups: vec![1; ndim],
            };
            let plan2 = DimPlan {
                perm: p2,
                groups: vec![1; ndim],
            };
            let mut bytes1 = 0usize;
            let mut bytes2 = 0usize;
            for (raw, sc_shape) in raw_samples {
                let sc_strides = compute_strides(sc_shape);
                let z_orig = vec![0usize; ndim];
                let (b1, _, _, _) = encode_one_subchunk(
                    raw,
                    &z_orig,
                    sc_shape,
                    sc_shape,
                    &sc_strides,
                    &plan1,
                    dtype,
                    config,
                    None,
                    None,
                    None,
                    None,
                    false,
                    ResolvedValidRange::default(),
                    None,
                    None,
                );
                bytes1 += b1.len();
                let (b2, _, _, _) = encode_one_subchunk(
                    raw,
                    &z_orig,
                    sc_shape,
                    sc_shape,
                    &sc_strides,
                    &plan2,
                    dtype,
                    config,
                    None,
                    None,
                    None,
                    None,
                    false,
                    ResolvedValidRange::default(),
                    None,
                    None,
                );
                bytes2 += b2.len();
            }
            return if bytes2 < bytes1 { plan2 } else { plan1 };
        }

        let mut best_ci = 0usize;
        let mut best_cost = u64::MAX;
        let mut best_next_states = None;

        for ci in 0..remaining.len() {
            let mut total_cost = 0u64;
            let mut trial_states = Vec::with_capacity(states.len());
            for (u, diffs, w) in &states {
                let (nu, nd, cost) = greedy_step_pass(u, diffs, step, ci, *w, config);
                total_cost = total_cost.saturating_add(cost);
                trial_states.push((nu, nd, *w));
            }
            if total_cost < best_cost {
                best_cost = total_cost;
                best_ci = ci;
                best_next_states = Some(trial_states);
            }
        }

        chosen.push(remaining.remove(best_ci));
        if let Some(ns) = best_next_states {
            states = ns;
        }
    }

    DimPlan {
        perm: chosen,
        groups: vec![1; ndim],
    }
}

/// O(n!) exhaustive permutation selector over sampled sub-chunks.
fn select_order_exhaustive(
    raw_samples: &[(Vec<u64>, Vec<usize>)],
    ndim: usize,
    dtype: Dtype,
    config: &EncodeConfig,
) -> DimPlan {
    if ndim <= 1 || raw_samples.is_empty() {
        return DimPlan::identity(ndim);
    }
    if ndim > 4 {
        let mapped: Vec<_> = raw_samples
            .iter()
            .map(|(r, s)| {
                let (v, m, w) =
                    map_subchunk_for_order_probe(r, dtype, config.nodata, config.float_mode);
                (v, m, s.clone(), w)
            })
            .collect();
        return select_order_greedy_forward(raw_samples, &mapped, ndim, dtype, config);
    }

    let perms = DimPlan::all_permutations(ndim);
    let mut best_plan = DimPlan::identity(ndim);
    let mut best_bytes = usize::MAX;
    let z_orig = vec![0usize; ndim];

    for plan in perms {
        let mut total_bytes = 0usize;
        for (raw, sc_shape) in raw_samples {
            let sc_strides = compute_strides(sc_shape);
            let (b, _, _, _) = encode_one_subchunk(
                raw,
                &z_orig,
                sc_shape,
                sc_shape,
                &sc_strides,
                &plan,
                dtype,
                config,
                None,
                None,
                None,
                None,
                false,
                ResolvedValidRange::default(),
                None,
                None,
            );
            total_bytes += b.len();
        }
        if total_bytes < best_bytes {
            best_bytes = total_bytes;
            best_plan = plan;
        }
    }
    best_plan
}

/// Encode an arbitrary ND C-contiguous little-endian byte buffer into a self-describing `LPCodecD` chunk.
pub fn encode_array(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
) -> Result<(Vec<u8>, EncodeStats), LpcodecError> {
    encode_array_inner(data, dtype, shape, config, None, None, None)
}

fn validate_nodata_for_dtype(nodata: NodataValue, dtype: Dtype) -> Result<(), LpcodecError> {
    match nodata {
        NodataValue::None => Ok(()),
        NodataValue::Bits(b) => {
            if (b & dtype.width_mask()) == b {
                Ok(())
            } else {
                Err(LpcodecError::InvalidConfig(
                    "nodata sentinel bit pattern exceeds dtype width",
                ))
            }
        }
        NodataValue::FloatNaN => {
            if dtype.is_float() {
                Ok(())
            } else {
                Err(LpcodecError::InvalidConfig(
                    "FloatNaN nodata requires floating-point dtype",
                ))
            }
        }
    }
}

fn validate_scalar_tolerance_and_signed_zero(
    dtype: Dtype,
    tol: Tolerance,
    preserve_signed_zero: Option<bool>,
) -> Result<(), LpcodecError> {
    match tol {
        Tolerance::Lossless => {
            if dtype.is_float() && matches!(preserve_signed_zero, Some(false)) {
                return Err(LpcodecError::InvalidConfig(
                    "Tolerance::Lossless on float contradicts preserve_signed_zero=Some(false); use Tolerance::LosslessUnsignedZero",
                ));
            }
        }
        Tolerance::LosslessUnsignedZero => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidConfig(
                    "LosslessUnsignedZero requires floating-point dtype",
                ));
            }
            if matches!(preserve_signed_zero, Some(true)) {
                return Err(LpcodecError::InvalidConfig(
                    "Tolerance::LosslessUnsignedZero contradicts preserve_signed_zero=Some(true)",
                ));
            }
        }
        Tolerance::Relative { .. } => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidConfig(
                    "Relative tolerance requires floating-point dtype",
                ));
            }
            if matches!(preserve_signed_zero, Some(false)) {
                return Err(LpcodecError::InvalidConfig(
                    "Tolerance::Relative contradicts preserve_signed_zero=Some(false); use Tolerance::RelativeUnsignedZero",
                ));
            }
        }
        Tolerance::RelativeUnsignedZero { .. } => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidConfig(
                    "RelativeUnsignedZero tolerance requires floating-point dtype",
                ));
            }
            if matches!(preserve_signed_zero, Some(true)) {
                return Err(LpcodecError::InvalidConfig(
                    "Tolerance::RelativeUnsignedZero contradicts preserve_signed_zero=Some(true)",
                ));
            }
        }
        Tolerance::Absolute { max_error } => {
            if !max_error.is_finite() || max_error < 0.0 {
                return Err(LpcodecError::InvalidConfig(
                    "Absolute max_error must be finite and >= 0",
                ));
            }
        }
        Tolerance::AbsAndRel { max_abs_error, .. } => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidConfig(
                    "AbsAndRel tolerance requires floating-point dtype",
                ));
            }
            if !max_abs_error.is_finite() || max_abs_error < 0.0 {
                return Err(LpcodecError::InvalidConfig(
                    "AbsAndRel max_abs_error must be finite and >= 0",
                ));
            }
        }
    }
    Ok(())
}

fn prepare_hetero_encode_config<'a>(
    dtype: Dtype,
    config: &'a EncodeConfig,
    for_zero_scale_lossless: bool,
) -> Result<std::borrow::Cow<'a, EncodeConfig>, LpcodecError> {
    let dt = dtype.canonicalize()?;
    match config.tolerance {
        Tolerance::Lossless => {}
        Tolerance::LosslessUnsignedZero
            if dt.is_float() && !matches!(config.preserve_signed_zero, Some(true)) => {}
        _ => {
            return Err(LpcodecError::InvalidConfig(
                "heteroscedastic/sigma-map encoder requires default Tolerance::Lossless (or LosslessUnsignedZero on float); pass per-element bounds via the map",
            ));
        }
    }
    if dt.is_float()
        && (matches!(config.tolerance, Tolerance::LosslessUnsignedZero)
            || matches!(config.preserve_signed_zero, Some(false)))
    {
        let mut c = config.clone();
        c.preserve_signed_zero = Some(false);
        if for_zero_scale_lossless {
            c.tolerance = Tolerance::LosslessUnsignedZero;
        }
        return Ok(std::borrow::Cow::Owned(c));
    }
    Ok(std::borrow::Cow::Borrowed(config))
}

/// Encode with a broadcastable little-endian `f64` pointwise `max_error` map `(max_err_f64_le, map_shape)`.
pub fn encode_array_max_error_map_with_policy(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    max_err_f64_le: &[u8],
    map_shape: &[usize],
    policy: InvalidMapEntryPolicy,
) -> Result<(Vec<u8>, EncodeStats), LpcodecError> {
    let eff_cfg = prepare_hetero_encode_config(dtype, config, false)?;
    validate_nodata_for_dtype(eff_cfg.nodata, dtype.canonicalize()?)?;
    validate_broadcast_error_map(
        data,
        dtype,
        shape,
        eff_cfg.nodata,
        max_err_f64_le,
        map_shape,
        1.0,
        policy,
    )?;
    let em = ErrorMapSpec {
        le_bytes: max_err_f64_le,
        shape: map_shape,
        scale: 1.0,
    };
    encode_array_inner(data, dtype, shape, &eff_cfg, Some(em), None, None)
}

/// Encode with a broadcastable little-endian `f64` standard-error (`sigma`) map `(sigma_f64_le, sigma_shape)`
/// calibrated at `step_over_sigma = Δ / σ` (`max_error_i = 0.5 * step_over_sigma * sigma_i`).
pub fn encode_array_noise_sigma_map_with_policy(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    sigma_f64_le: &[u8],
    sigma_shape: &[usize],
    step_over_sigma: f64,
    policy: InvalidMapEntryPolicy,
) -> Result<(Vec<u8>, EncodeStats), LpcodecError> {
    if !(step_over_sigma >= 0.0) || !step_over_sigma.is_finite() {
        return Err(LpcodecError::InvalidConfig(
            "step_over_sigma must be finite and >= 0",
        ));
    }
    let scale = 0.5 * step_over_sigma;
    let eff_cfg = prepare_hetero_encode_config(dtype, config, scale == 0.0)?;
    validate_nodata_for_dtype(eff_cfg.nodata, dtype.canonicalize()?)?;
    validate_broadcast_error_map(
        data,
        dtype,
        shape,
        eff_cfg.nodata,
        sigma_f64_le,
        sigma_shape,
        scale,
        policy,
    )?;
    if scale == 0.0 {
        return encode_array_inner(data, dtype, shape, &eff_cfg, None, None, None);
    }
    let em = ErrorMapSpec {
        le_bytes: sigma_f64_le,
        shape: sigma_shape,
        scale,
    };
    encode_array_inner(data, dtype, shape, &eff_cfg, Some(em), None, None)
}

fn validate_broadcast_error_map(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    map_le: &[u8],
    map_shape: &[usize],
    scale: f64,
    policy: InvalidMapEntryPolicy,
) -> Result<(), LpcodecError> {
    if map_shape.len() > shape.len() {
        return Err(LpcodecError::InvalidConfig(
            "map_shape rank exceeds data shape rank",
        ));
    }
    let offset = shape.len() - map_shape.len();
    for (m_ax, &ms) in map_shape.iter().enumerate() {
        let ds = shape[offset + m_ax];
        if ms != ds && ms != 1 {
            return Err(LpcodecError::InvalidConfig(
                "map_shape is not NumPy-broadcast-compatible with data shape",
            ));
        }
    }
    let map_elems = checked_num_elements(map_shape)?;
    let expected_map_bytes = map_elems
        .checked_mul(8)
        .ok_or(LpcodecError::InvalidConfig("map byte count overflow"))?;
    let num_elems = checked_num_elements(shape)?;
    let dtype = dtype.canonicalize()?;
    let expected_data_bytes = dtype
        .packed_byte_len(num_elems)
        .ok_or(LpcodecError::InvalidConfig("data byte length overflow"))?;
    if map_le.len() != expected_map_bytes {
        return Err(LpcodecError::ShapeMismatch {
            expected: expected_map_bytes,
            actual: map_le.len(),
        });
    }
    if data.len() != expected_data_bytes {
        return Err(LpcodecError::ShapeMismatch {
            expected: expected_data_bytes,
            actual: data.len(),
        });
    }

    if policy == InvalidMapEntryPolicy::Error && num_elems > 0 {
        let ndim = shape.len();
        let m_rank = map_shape.len();
        let mut data_strides = vec![1usize; ndim];
        for a in (0..ndim.saturating_sub(1)).rev() {
            data_strides[a] = data_strides[a + 1] * shape[a + 1];
        }
        let mut map_strides = vec![1usize; m_rank];
        for a in (0..m_rank.saturating_sub(1)).rev() {
            map_strides[a] = map_strides[a + 1] * map_shape[a + 1];
        }
        let same_shape = map_shape == shape;
        for i in 0..num_elems {
            let r = read_raw_element(data, dtype, i);
            if nodata.is_nodata_raw(dtype, r) || (dtype.is_float() && !raw_float_is_finite(dtype, r))
            {
                continue;
            }
            let m_idx = if same_shape {
                i
            } else {
                let mut rem = i;
                let mut acc = 0usize;
                for d in 0..ndim {
                    let c = rem / data_strides[d];
                    rem %= data_strides[d];
                    if d >= offset && map_shape[d - offset] > 1 {
                        acc += c * map_strides[d - offset];
                    }
                }
                acc
            };
            let b_off = m_idx * 8;
            let mv = f64::from_le_bytes([
                map_le[b_off],
                map_le[b_off + 1],
                map_le[b_off + 2],
                map_le[b_off + 3],
                map_le[b_off + 4],
                map_le[b_off + 5],
                map_le[b_off + 6],
                map_le[b_off + 7],
            ]) * scale;
            if !mv.is_finite() || mv < 0.0 {
                return Err(LpcodecError::InvalidConfig(
                    "non-finite or negative map entry on valid finite element under Policy::Error",
                ));
            }
        }
    }
    Ok(())
}

/// Evaluate alternative entropy coders (`Subexp`, `EG_k`, `Rice+Esc`, `Golomb+Esc`, `DepthHuff`,
/// `DepthH0`, `FullH0`) on the exact residual groups produced by `encode_array`.
pub fn evaluate_entropy_coders(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
) -> Result<(usize, EntropyTotals), LpcodecError> {
    let mut acc = EvalAcc::Entropy(EntropyTotals::default());
    let (enc, _stats) = encode_array_inner(data, dtype, shape, config, None, None, Some(&mut acc))?;
    match acc {
        EvalAcc::Entropy(t) => Ok((enc.len(), t)),
        _ => unreachable!(),
    }
}

/// Evaluate pair-coding schemes & 1D/2D information-theoretic bounds on the exact residual groups.
pub fn evaluate_pair_coders(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
) -> Result<(usize, PairTotals), LpcodecError> {
    let mut acc = EvalAcc::Pairs(PairTotals::default());
    let (enc, _stats) = encode_array_inner(data, dtype, shape, config, None, None, Some(&mut acc))?;
    match acc {
        EvalAcc::Pairs(t) => Ok((enc.len(), t)),
        _ => unreachable!(),
    }
}

/// Evaluate partitioned-k ("sub-sub-chunks for k") schemes on all ND residual layers.
pub fn evaluate_partition_coders(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
) -> Result<(usize, PartitionTotals), LpcodecError> {
    let mut acc = EvalAcc::Partition(PartitionTotals::default());
    let (enc, _stats) = encode_array_inner(data, dtype, shape, config, None, None, Some(&mut acc))?;
    match acc {
        EvalAcc::Partition(t) => Ok((enc.len(), t)),
        _ => unreachable!(),
    }
}

/// Build the minimal `CHUNK_MODE_RAW` bypass packet (`10 + 4 * ndim + data.len()` bytes total).
fn build_chunk_raw_packet(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    num_elems: usize,
    nodata: NodataValue,
    tol: Tolerance,
    valid_range: ResolvedValidRange,
) -> Result<Vec<u8>, LpcodecError> {
    let hdr_bytes = 12 + 5 * shape.len();
    let mut w = BitWriter::with_capacity_bytes(hdr_bytes + data.len());
    w.write_aligned_bytes(&MAGIC);
    dtype.write_header(&mut w)?;
    w.write_bits(shape.len() as u64, 4);
    w.write_bit(true); // chunk_is_raw = 1
    w.write_bit(false); // has_ext = 0 (reserved for future revisions)
    for &d in shape {
        if d > u32::MAX as usize {
            return Err(LpcodecError::InvalidConfig("dimension exceeds u32::MAX"));
        }
        write_unsigned_subexp(&mut w, d as u64, 10, 32);
    }
    let canon_zero = dtype.is_float()
        && (matches!(
            tol,
            Tolerance::LosslessUnsignedZero | Tolerance::RelativeUnsignedZero { .. }
        ) || valid_range.min_raw == Some(0));
    if canon_zero || !valid_range.is_none() {
        let mut norm = vec![0u8; data.len()];
        for i in 0..num_elems {
            let r = read_raw_element(data, dtype, i);
            let rc = if nodata.is_nodata_raw(dtype, r) {
                r
            } else {
                let r1 = if canon_zero {
                    canonicalize_float_zero_raw(dtype, r)
                } else {
                    r
                };
                clamp_raw_to_valid_range(dtype, r1, valid_range)
            };
            write_raw_element(&mut norm, dtype, i, rc);
        }
        w.write_aligned_bytes(&norm);
    } else if dtype.is_sub_byte_or_non_byte_aligned() {
        let mut norm = data.to_vec();
        zero_packed_padding(&mut norm, dtype, num_elems);
        w.write_aligned_bytes(&norm);
    } else {
        w.write_aligned_bytes(data);
    }
    Ok(w.finish())
}

fn chunk_has_at_least_8_distinct_nonzero_values(
    data: &[u8],
    dtype: Dtype,
    num_elems: usize,
    nodata: NodataValue,
    sem_cat_dict: Option<&ChunkCategoricalDict>,
) -> bool {
    if num_elems < 8 {
        return false;
    }
    let width_mask = dtype.width_mask();
    let flt_mag_mask = width_mask >> 1;
    let is_flt = dtype.is_float();
    let mut seen = [0u64; 8];
    let mut n_seen = 0usize;
    for i in 0..num_elems {
        let r = read_raw_element(data, dtype, i) & width_mask;
        if nodata.is_nodata_raw(dtype, r)
            || sem_cat_dict.is_some_and(|sd| sd.contains(dtype, r))
        {
            continue;
        }
        if is_flt {
            if (r & flt_mag_mask) == 0 || !crate::dtype::raw_float_is_finite(dtype, r) {
                continue;
            }
        } else if r == 0 {
            continue;
        }
        if !seen[..n_seen].contains(&r) {
            seen[n_seen] = r;
            n_seen += 1;
            if n_seen >= 8 {
                return true;
            }
        }
    }
    false
}

fn encode_array_inner(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    err_map: Option<ErrorMapSpec<'_>>,
    forced_lossy_spec: Option<(Option<ChunkLossySpec>, bool, Option<[u32; 4]>)>,
    mut entropy_acc: Option<&mut EvalAcc>,
) -> Result<(Vec<u8>, EncodeStats), LpcodecError> {
    let dtype = dtype.canonicalize()?;
    validate_nodata_for_dtype(config.nodata, dtype)?;
    if config.subchunk_target_elems == 0 {
        return Err(LpcodecError::InvalidConfig(
            "subchunk_target_elems must be >= 1",
        ));
    }
    if !(1..=12).contains(&config.coef_shift) {
        return Err(LpcodecError::InvalidConfig("coef_shift must be in 1..=12"));
    }
    if shape.len() > 15 {
        return Err(LpcodecError::InvalidConfig("ndim must be <= 15"));
    }
    if err_map.is_none() && forced_lossy_spec.is_none() {
        validate_scalar_tolerance_and_signed_zero(
            dtype,
            config.tolerance,
            config.preserve_signed_zero,
        )?;
    } else {
        match config.tolerance {
            Tolerance::LosslessUnsignedZero
            | Tolerance::Relative { .. }
            | Tolerance::RelativeUnsignedZero { .. }
            | Tolerance::AbsAndRel { .. }
                if !dtype.is_float() =>
            {
                return Err(LpcodecError::InvalidConfig(
                    "floating-point tolerance requires a floating-point dtype",
                ));
            }
            _ => {}
        }
        if let Tolerance::Absolute { max_error } = config.tolerance
            && (!max_error.is_finite() || max_error < 0.0)
        {
            return Err(LpcodecError::InvalidConfig(
                "Absolute max_error must be finite and >= 0",
            ));
        }
        if let Tolerance::AbsAndRel { max_abs_error, .. } = config.tolerance
            && (!max_abs_error.is_finite() || max_abs_error < 0.0)
        {
            return Err(LpcodecError::InvalidConfig(
                "AbsAndRel max_abs_error must be finite and >= 0",
            ));
        }
    }

    let num_elems = checked_num_elements(shape)?;
    let expected_bytes = dtype
        .packed_byte_len(num_elems)
        .ok_or(LpcodecError::InvalidConfig("byte length overflow"))?;
    if data.len() != expected_bytes {
        return Err(LpcodecError::ShapeMismatch {
            expected: expected_bytes,
            actual: data.len(),
        });
    }

    let prelim_lossy_requested = forced_lossy_spec.is_some()
        || err_map.is_some()
        || !matches!(
            config.tolerance,
            Tolerance::Lossless | Tolerance::LosslessUnsignedZero
        );
    let (cat_dict, is_pure_cat_chunk, cat_p_eq) = resolve_chunk_categorical_dict(
        data,
        dtype,
        shape,
        config.nodata,
        &config.categorical_values,
        config.preserve_signed_zero,
        prelim_lossy_requested,
        config.palette_subchunk,
        config.float_mode.is_bit_exact(),
        config.num_threads,
    )?;
    let sem_cat_dict = cat_dict.as_ref().filter(|d| d.is_semantic_protected);

    let resolved_valid_range = config.valid_range.resolve(dtype)?;
    if !resolved_valid_range.is_none() {
        let vr_forbids_neg_zero = dtype.is_float() && resolved_valid_range.min_raw == Some(0);
        let plus_zero_forbidden = config.nodata.is_nodata_raw(dtype, 0)
            || sem_cat_dict.is_some_and(|sd| sd.contains(dtype, 0));
        let neg_zero_unclampable = (!prelim_lossy_requested
            && matches!(config.tolerance, Tolerance::Lossless))
            || plus_zero_forbidden;
        for i in 0..num_elems {
            let r = read_raw_element(data, dtype, i);
            if !config.nodata.is_nodata_raw(dtype, r)
                && !sem_cat_dict.is_some_and(|sd| sd.contains(dtype, r))
                && (!input_elem_in_valid_range(dtype, r, resolved_valid_range)
                    || (vr_forbids_neg_zero
                        && neg_zero_unclampable
                        && (r & dtype.width_mask()) == (1u64 << (dtype.bit_width() - 1))))
            {
                return Err(LpcodecError::InvalidConfig(
                    "valid finite input element lies outside config.valid_range",
                ));
            }
        }
    }

    let ndim = shape.len();
    if let Some(max_sc) = &config.max_subchunk_shape
        && max_sc.len() != ndim
    {
        return Err(LpcodecError::InvalidConfig("invalid max_subchunk_shape"));
    }
    let mut sc_shape = match &config.subchunk_shape {
        Some(s) => {
            if s.len() != ndim || (num_elems > 0 && s.iter().any(|&d| d == 0)) {
                return Err(LpcodecError::InvalidConfig("invalid explicit subchunk_shape"));
            }
            s.clone()
        }
        None => match config.subchunk_policy {
            SubchunkPolicy::Symmetric => {
                let mut capped = shape.to_vec();
                if let Some(max_sc) = &config.max_subchunk_shape {
                    for d in 0..ndim {
                        if max_sc[d] >= 1 {
                            capped[d] = capped[d].min(max_sc[d]);
                        }
                    }
                }
                compute_subchunk_shape(&capped, config.subchunk_target_elems)
            }
            SubchunkPolicy::CorrelationAware => {
                if is_pure_cat_chunk && !cat_p_eq.is_empty() {
                    compute_equality_subchunk_shape(
                        shape,
                        &cat_p_eq,
                        config.subchunk_target_elems,
                        config.max_subchunk_shape.as_deref(),
                    )
                } else {
                    compute_subchunk_shape_corr_aware_inner(
                        data,
                        dtype,
                        shape,
                        config.nodata,
                        config.subchunk_target_elems,
                        config.mag_corr_probe,
                        config.max_subchunk_shape.as_deref(),
                    )
                }
            }
        },
    };
    if let Some(max_sc) = &config.max_subchunk_shape
        && config.subchunk_shape.is_none()
    {
        for d in 0..ndim {
            if max_sc[d] >= 1 {
                sc_shape[d] = sc_shape[d].min(max_sc[d]);
            }
        }
    }

    let full_strides = if num_elems > 0 {
        compute_strides(shape)
    } else {
        vec![0usize; ndim]
    };
    let grid = SubchunkGrid::new(shape, &sc_shape)?;
    let num_tiles = grid.total_tiles();

    let (mut lossy_spec, reencode_exact, forced_env_key): (
        Option<ChunkLossySpec>,
        bool,
        Option<Option<[u32; 4]>>,
    ) = if let Some((sp_opt, rex, fk)) = forced_lossy_spec {
        (sp_opt, rex, Some(fk))
    } else if is_pure_cat_chunk && sem_cat_dict.is_some() {
        (None, false, None)
    } else {
        let sp = resolve_chunk_lossy_spec_with_threads(
            data,
            dtype,
            shape,
            config.nodata,
            sem_cat_dict,
            config.tolerance,
            err_map.map(|em| (em.le_bytes, em.shape, em.scale)),
            config.num_threads,
        )?;
        (sp, false, None)
    };
    let rel_dither_requested = matches!(
        config.dither_mode,
        DitherMode::AutoWithRelative | DitherMode::SeededWithRelative(_)
    );
    let mut stats_rel_dither_passthrough_key: Option<[u32; 4]> = None;
    if !reencode_exact && rel_dither_requested {
        match lossy_spec {
            Some(ChunkLossySpec::FloatRel {
                keepbits,
                unsigned_zero,
            }) => {
                let m = dtype.mantissa_bits();
                if keepbits <= 50 && keepbits + 2 <= m {
                    let k_wire = if keepbits == 0 { 2 } else { keepbits + 1 };
                    lossy_spec = Some(ChunkLossySpec::FloatRel {
                        keepbits: k_wire,
                        unsigned_zero,
                    });
                } else {
                    if num_elems > 0 {
                        stats_rel_dither_passthrough_key = match config.dither_mode {
                            DitherMode::AutoWithRelative => {
                                Some(crate::dither::auto_chunk_key_independent())
                            }
                            DitherMode::SeededWithRelative(k) => Some(k),
                            _ => None,
                        };
                    }
                    lossy_spec = None;
                }
            }
            None if matches!(
                config.tolerance,
                Tolerance::Relative { .. } | Tolerance::RelativeUnsignedZero { .. }
            ) && num_elems > 0 =>
            {
                stats_rel_dither_passthrough_key = match config.dither_mode {
                    DitherMode::AutoWithRelative => {
                        Some(crate::dither::auto_chunk_key_independent())
                    }
                    DitherMode::SeededWithRelative(k) => Some(k),
                    _ => None,
                };
            }
            _ => {}
        }
    }
    let lossy_enabled = lossy_spec.is_some();

    let chosen_plan = if num_elems == 0 {
        match &config.order_strategy {
            OrderStrategy::Fixed(p) => {
                p.validate(ndim)?;
                p.clone()
            }
            _ => DimPlan::identity(ndim),
        }
    } else if is_pure_cat_chunk
        && !cat_p_eq.is_empty()
        && !matches!(config.order_strategy, OrderStrategy::Fixed(_))
    {
        DimPlan::from_perm(select_equality_axis_perm(shape, &cat_p_eq))?
    } else {
        let use_fast_corr = matches!(config.order_strategy, OrderStrategy::GreedyCorr)
            || (matches!(config.order_strategy, OrderStrategy::GreedyForward)
                && (config.effort == Effort::Fast
                    || (lossy_enabled && config.effort == Effort::Default)));
        if use_fast_corr {
            let idxs = select_sample_tile_indices(num_tiles, config.order_sample_subchunks);
            let mut samples = Vec::with_capacity(idxs.len());
            for idx in idxs {
                let (origin, clipped) = grid.tile_at(idx);
                let raw =
                    extract_subchunk_raw(data, dtype, shape, &full_strides, &origin, &clipped);
                let (vals, valid, _) =
                    map_subchunk_for_order_probe(&raw, dtype, config.nodata, config.float_mode);
                if valid.iter().any(|&v| v) {
                    samples.push((vals, valid, clipped));
                }
            }
            select_order_greedy_corr(&samples, ndim)
        } else {
            match &config.order_strategy {
                OrderStrategy::Fixed(p) => {
                    p.validate(ndim)?;
                    p.clone()
                }
                OrderStrategy::GreedyCorr => unreachable!(),
                OrderStrategy::GreedyForward => {
                    let cap_samples = if config.effort == Effort::Best {
                        config.order_sample_subchunks
                    } else {
                        config.order_sample_subchunks.min(4)
                    };
                    let idxs = select_sample_tile_indices(num_tiles, cap_samples);
                    let mut raw_samples = Vec::with_capacity(idxs.len());
                    let mut mapped_samples = Vec::with_capacity(idxs.len());
                    for idx in idxs {
                        let (origin, clipped) = grid.tile_at(idx);
                        let raw = extract_subchunk_raw(
                            data,
                            dtype,
                            shape,
                            &full_strides,
                            &origin,
                            &clipped,
                        );
                        let (vals, valid, eff_w) = map_subchunk_for_order_probe(
                            &raw,
                            dtype,
                            config.nodata,
                            config.float_mode,
                        );
                        if valid.iter().any(|&v| v) {
                            raw_samples.push((raw, clipped.clone()));
                            mapped_samples.push((vals, valid, clipped, eff_w));
                        }
                    }
                    select_order_greedy_forward(&raw_samples, &mapped_samples, ndim, dtype, config)
                }
                OrderStrategy::Exhaustive => {
                    let idxs = select_sample_tile_indices(num_tiles, config.order_sample_subchunks);
                    let mut samples = Vec::with_capacity(idxs.len());
                    for idx in idxs {
                        let (origin, clipped) = grid.tile_at(idx);
                        let raw = extract_subchunk_raw(
                            data,
                            dtype,
                            shape,
                            &full_strides,
                            &origin,
                            &clipped,
                        );
                        samples.push((raw, clipped));
                    }
                    select_order_exhaustive(&samples, ndim, dtype, config)
                }
            }
        }
    };
    chosen_plan.validate(ndim)?;

    let is_rel_tol_or_spec = matches!(lossy_spec, Some(ChunkLossySpec::FloatRel { .. }))
        || (lossy_spec.is_none()
            && err_map.is_none()
            && matches!(
                config.tolerance,
                Tolerance::Relative { .. } | Tolerance::RelativeUnsignedZero { .. }
            ));
    let requested_dither_key = if prelim_lossy_requested && num_elems > 0 {
        match config.dither_mode {
            DitherMode::None => None,
            DitherMode::Auto => (!is_rel_tol_or_spec).then(crate::dither::auto_chunk_key_independent),
            DitherMode::Seeded(k) => (!is_rel_tol_or_spec).then_some(k),
            DitherMode::AutoWithRelative => {
                stats_rel_dither_passthrough_key.or_else(|| Some(crate::dither::auto_chunk_key_independent()))
            }
            DitherMode::SeededWithRelative(k) => Some(k),
        }
    } else {
        None
    };
    let lossy_envelope = lossy_enabled
        || forced_env_key.is_some()
        || (prelim_lossy_requested && !resolved_valid_range.is_none());
    let chunk_key = if let Some(fk) = forced_env_key {
        if num_elems > 0 { fk } else { None }
    } else if lossy_envelope {
        requested_dither_key
    } else {
        None
    };
    let active_valid_range = if lossy_envelope {
        resolved_valid_range
    } else {
        ResolvedValidRange::default()
    };

    let chunk_int_mult: Option<u64> = if !lossy_enabled
        && !dtype.is_float()
        && config.int_gcd_scale
        && dtype.bit_width() >= 2
        && num_elems >= 8
    {
        probe_chunk_int_mult(data, dtype, num_elems, config.nodata, sem_cat_dict)
    } else {
        None
    };

    // Encode all sub-chunks independently (sequentially or deterministically across worker threads).
    let encoded_tiles: Vec<(Vec<u8>, SubchunkModeStat, bool, BitBreakdown)> = if num_elems == 0 {
        Vec::new()
    } else if config.num_threads <= 1 || num_tiles <= 1 || entropy_acc.is_some() {
        let mut out_tiles = Vec::with_capacity(num_tiles);
        for ti in 0..num_tiles {
            let (origin, clipped) = grid.tile_at(ti);
            let raw = extract_subchunk_raw(data, dtype, shape, &full_strides, &origin, &clipped);
            out_tiles.push(encode_one_subchunk(
                &raw,
                &origin,
                &clipped,
                shape,
                &full_strides,
                &chosen_plan,
                dtype,
                config,
                chunk_key,
                chunk_int_mult,
                lossy_spec.as_ref(),
                cat_dict.as_ref(),
                reencode_exact,
                active_valid_range,
                err_map,
                entropy_acc.as_deref_mut(),
            ));
        }
        out_tiles
    } else {
        let n_workers = config.num_threads.min(num_tiles).min(256);
        let chunk_sz = num_tiles.div_ceil(n_workers);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_workers);
            for w_idx in 0..n_workers {
                let t0 = w_idx * chunk_sz;
                let t1 = ((w_idx + 1) * chunk_sz).min(num_tiles);
                if t0 >= t1 {
                    break;
                }
                let grid_ref = &grid;
                let strides_ref = &full_strides;
                let plan_ref = &chosen_plan;
                let lspec_ref = lossy_spec.as_ref();
                let cdict_ref = cat_dict.as_ref();
                let h_res = std::thread::Builder::new().spawn_scoped(s, move || {
                    let mut part = Vec::with_capacity(t1 - t0);
                    for ti in t0..t1 {
                        let (origin, clipped) = grid_ref.tile_at(ti);
                        let raw = extract_subchunk_raw(
                            data,
                            dtype,
                            shape,
                            strides_ref,
                            &origin,
                            &clipped,
                        );
                        part.push(encode_one_subchunk(
                            &raw,
                            &origin,
                            &clipped,
                            shape,
                            strides_ref,
                            plan_ref,
                            dtype,
                            config,
                            chunk_key,
                            chunk_int_mult,
                            lspec_ref,
                            cdict_ref,
                            reencode_exact,
                            active_valid_range,
                            err_map,
                            None,
                        ));
                    }
                    part
                });
                handles.push((t0, t1, h_res));
            }
            let mut merged = Vec::with_capacity(num_tiles);
            for (t0, t1, h_res) in handles {
                if let Ok(h) = h_res
                    && let Ok(part) = h.join()
                {
                    merged.extend(part);
                } else {
                    for ti in t0..t1 {
                        let (origin, clipped) = grid.tile_at(ti);
                        let raw = extract_subchunk_raw(
                            data,
                            dtype,
                            shape,
                            &full_strides,
                            &origin,
                            &clipped,
                        );
                        merged.push(encode_one_subchunk(
                            &raw,
                            &origin,
                            &clipped,
                            shape,
                            &full_strides,
                            &chosen_plan,
                            dtype,
                            config,
                            chunk_key,
                            chunk_int_mult,
                            lossy_spec.as_ref(),
                            cat_dict.as_ref(),
                            reencode_exact,
                            resolved_valid_range,
                            err_map,
                            None,
                        ));
                    }
                }
            }
            merged
        })
    };

    let dir_width = choose_dir_width(encoded_tiles.iter().map(|(b, _, _, _)| b.len()));
    let payload_bytes: usize = encoded_tiles.iter().map(|(b, _, _, _)| b.len()).sum();
    let dir_bytes = if num_tiles >= 2 {
        num_tiles * dir_width.entry_bytes()
    } else {
        0
    };
    let allow_lossy_bg = chunk_key.is_none() || config.preserve_zero_in_lossy;
    let lab_ovr = LabResearchOverrides::from_config(config);

    let mut out_bytes = write_chunk_header_and_knot(
        dtype,
        shape,
        &sc_shape,
        &chosen_plan,
        config.nodata,
        lab_ovr,
        lossy_envelope,
        lossy_spec.as_ref(),
        chunk_key,
        allow_lossy_bg,
        active_valid_range,
        chunk_int_mult,
        cat_dict.as_ref(),
        num_tiles,
        dir_width,
        dir_bytes + payload_bytes,
    )?;
    let hdr_bits_before_tiles = (out_bytes.len() + dir_bytes) * 8;
    append_tile_directory(
        &mut out_bytes,
        num_tiles,
        dir_width,
        encoded_tiles.iter().map(|(b, _, _, _)| b.len()),
    );
    for (b, _, _, _) in &encoded_tiles {
        out_bytes.extend_from_slice(b);
    }

    // Universal lossless-size cap: whenever lossless tile coding produces a strictly smaller
    // chunk than the lossy candidate (e.g. when requested tolerance is finer than the source's
    // native quantization grid or sub-ULP), emit the exact lossless payload (`lossy_is_exact = 1`
    // when `chunk_key` or `valid_range` is active, else standard lossless) with `0` error.
    let is_active_rel_dith =
        rel_dither_requested && matches!(lossy_spec, Some(ChunkLossySpec::FloatRel { .. }));
    if !reencode_exact
        && forced_env_key.is_none()
        && lossy_enabled
        && !is_active_rel_dith
        && entropy_acc.is_none()
        && lab_ovr.is_none()
        && num_elems > 0
        && out_bytes.len() > 16
        && (chunk_key.is_none()
            || chunk_has_at_least_8_distinct_nonzero_values(
                data,
                dtype,
                num_elems,
                config.nodata,
                sem_cat_dict,
            ))
    {
        let mut ll_cfg = config.clone();
        if matches!(
            config.tolerance,
            Tolerance::LosslessUnsignedZero | Tolerance::RelativeUnsignedZero { .. }
        ) || config.preserve_signed_zero == Some(false)
        {
            ll_cfg.tolerance = Tolerance::LosslessUnsignedZero;
        } else {
            ll_cfg.tolerance = Tolerance::Lossless;
        }
        let forced_ll_env = if !resolved_valid_range.is_none() {
            Some((None, false, chunk_key))
        } else {
            ll_cfg.dither_mode = DitherMode::None;
            None
        };
        if let Ok((ll_bytes, mut ll_stats)) =
            encode_array_inner(data, dtype, shape, &ll_cfg, None, forced_ll_env, None)
            && ll_bytes.len() < out_bytes.len()
        {
            if ll_stats.dither_chunk_key.is_none() {
                ll_stats.dither_chunk_key = requested_dither_key;
            }
            return Ok((ll_bytes, ll_stats));
        }
    }

    // Chunk-level `CHUNK_MODE_RAW` worst-case expansion guard!
    if num_elems > 0
        && chunk_key.is_none()
        && (!lossy_envelope || active_valid_range.is_none())
        && sem_cat_dict.is_none()
        && lab_ovr.is_none()
        && out_bytes.len() > 8 + data.len()
    {
        let raw_pkt = build_chunk_raw_packet(
            data,
            dtype,
            shape,
            num_elems,
            config.nodata,
            config.tolerance,
            active_valid_range,
        )?;
        let prefer_raw = if matches!(config.nodata, NodataValue::None) {
            raw_pkt.len() < out_bytes.len()
        } else {
            out_bytes.len() > (11 + 7 * ndim).saturating_add(data.len()) && raw_pkt.len() < out_bytes.len()
        };
        if prefer_raw {
            let raw_hdr_bytes = raw_pkt.len().saturating_sub(data.len());
            let stats = EncodeStats {
                chosen_plan,
                subchunk_shape: sc_shape,
                num_subchunks: 1,
                chunk_raw_bypass: true,
                dither_chunk_key: stats_rel_dither_passthrough_key,
                mode_all_nodata: 0,
                mode_constant: 0,
                mode_palette: 0,
                mode_raw: 1,
                mode_lp: 0,
                mode_lossy: 0,
                mode_sign_mag: 0,
                bits: BitBreakdown {
                    chunk_hdr_bits: raw_hdr_bytes * 8,
                    raw_bits: data.len() * 8,
                    ..BitBreakdown::default()
                },
            };
            return Ok((raw_pkt, stats));
        }
    }

    let mut stats = EncodeStats {
        chosen_plan,
        subchunk_shape: sc_shape,
        num_subchunks: num_tiles,
        chunk_raw_bypass: false,
        dither_chunk_key: chunk_key
            .or(requested_dither_key)
            .or(stats_rel_dither_passthrough_key),
        mode_all_nodata: 0,
        mode_constant: 0,
        mode_palette: 0,
        mode_raw: 0,
        mode_lp: 0,
        mode_lossy: 0,
        mode_sign_mag: 0,
        bits: BitBreakdown {
            chunk_hdr_bits: hdr_bits_before_tiles,
            ..BitBreakdown::default()
        },
    };
    for (_, mstat, used_sm, bd) in &encoded_tiles {
        stats.bits.add_assign(bd);
        if *used_sm {
            stats.mode_sign_mag += 1;
        }
        match mstat {
            SubchunkModeStat::AllNodata => stats.mode_all_nodata += 1,
            SubchunkModeStat::Constant => stats.mode_constant += 1,
            SubchunkModeStat::Palette => stats.mode_palette += 1,
            SubchunkModeStat::Raw => stats.mode_raw += 1,
            SubchunkModeStat::LpLossless => stats.mode_lp += 1,
            SubchunkModeStat::LpLossy => {
                stats.mode_lp += 1;
                stats.mode_lossy += 1;
            }
        }
    }

    Ok((out_bytes, stats))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LabResearchOverrides {
    coef_shift: u32,
    k_min: u32,
    shadow_mode: ShadowMode,
    kalman_ma: KalmanMaMode,
    startup_mode: StartupMode,
    allow_warmup_margin_k: bool,
    allow_adaptive_short_gap: bool,
    allow_palette: bool,
    allow_int_gcd_scale: bool,
    allow_per_slice_k: bool,
    allow_sparse_zero: bool,
    allow_dominant_bg: bool,
    allow_rice: bool,
}

impl Default for LabResearchOverrides {
    fn default() -> Self {
        Self {
            coef_shift: 4,
            k_min: 0,
            shadow_mode: ShadowMode::ZeroReset,
            kalman_ma: KalmanMaMode::Off,
            startup_mode: StartupMode::StepDownLut31B,
            allow_warmup_margin_k: false,
            allow_adaptive_short_gap: true,
            allow_palette: true,
            allow_int_gcd_scale: true,
            allow_per_slice_k: true,
            allow_sparse_zero: true,
            allow_dominant_bg: true,
            allow_rice: true,
        }
    }
}

impl LabResearchOverrides {
    fn from_config(c: &EncodeConfig) -> Option<Self> {
        let cand = Self {
            coef_shift: c.coef_shift,
            k_min: c.k_min.min(63),
            shadow_mode: c.shadow_mode,
            kalman_ma: c.kalman_ma,
            startup_mode: c.startup_mode,
            allow_warmup_margin_k: c.warmup_margin_k,
            allow_adaptive_short_gap: c.adaptive_short_gap,
            allow_palette: c.palette_subchunk,
            allow_int_gcd_scale: c.int_gcd_scale,
            allow_per_slice_k: !matches!(c.channel_mode, ChannelMode::Off),
            allow_sparse_zero: c.sparse_zero,
            allow_dominant_bg: c.dominant_bg,
            allow_rice: c.enable_rice,
        };
        (cand != Self::default()).then_some(cand)
    }

    fn to_bytes(self) -> [u8; 4] {
        let b0 = ((self.coef_shift - 1) as u8 & 0x0F) | (((self.k_min as u8) & 0x0F) << 4);
        let b1 = (((self.k_min as u8) >> 4) & 0x03)
            | (((self.shadow_mode.to_id() as u8) & 0x07) << 2)
            | (((self.kalman_ma.order() as u8) & 0x03) << 5);
        let b2 = ((self.startup_mode.to_id() as u8) & 0x0F)
            | ((self.allow_warmup_margin_k as u8) << 4)
            | ((self.allow_adaptive_short_gap as u8) << 5)
            | ((self.allow_palette as u8) << 6)
            | ((self.allow_int_gcd_scale as u8) << 7);
        let b3 = (self.allow_per_slice_k as u8)
            | ((self.allow_sparse_zero as u8) << 1)
            | ((self.allow_dominant_bg as u8) << 2)
            | ((self.allow_rice as u8) << 3);
        [b0, b1, b2, b3]
    }

    fn from_bytes(b: &[u8]) -> Result<Self, LpcodecError> {
        if b.len() != 4 {
            return Err(LpcodecError::InvalidHeader("invalid lab research ext length"));
        }
        let coef_shift = ((b[0] & 0x0F) as u32) + 1;
        if !(1..=12).contains(&coef_shift) {
            return Err(LpcodecError::InvalidHeader("invalid coef_shift"));
        }
        let k_min = (((b[0] >> 4) & 0x0F) | ((b[1] & 0x03) << 4)) as u32;
        let shadow_mode = ShadowMode::from_id(((b[1] >> 2) & 0x07) as u64)
            .ok_or(LpcodecError::InvalidHeader("invalid shadow mode"))?;
        let kalman_ma = KalmanMaMode::from_id(((b[1] >> 5) & 0x03) as u64)
            .ok_or(LpcodecError::InvalidHeader("invalid kalman_ma mode"))?;
        let startup_mode = StartupMode::from_id((b[2] & 0x0F) as u64)
            .ok_or(LpcodecError::InvalidHeader("invalid startup mode"))?;
        Ok(Self {
            coef_shift,
            k_min,
            shadow_mode,
            kalman_ma,
            startup_mode,
            allow_warmup_margin_k: (b[2] & 0x10) != 0,
            allow_adaptive_short_gap: (b[2] & 0x20) != 0,
            allow_palette: (b[2] & 0x40) != 0,
            allow_int_gcd_scale: (b[2] & 0x80) != 0,
            allow_per_slice_k: (b[3] & 0x01) != 0,
            allow_sparse_zero: (b[3] & 0x02) != 0,
            allow_dominant_bg: (b[3] & 0x04) != 0,
            allow_rice: (b[3] & 0x08) != 0,
        })
    }
}

fn probe_chunk_int_mult(
    data: &[u8],
    dtype: Dtype,
    num_elems: usize,
    nodata: NodataValue,
    sem_cat_dict: Option<&ChunkCategoricalDict>,
) -> Option<u64> {
    let sample_cnt = num_elems.min(64);
    let mut first_base: Option<i64> = None;
    let mut gcd: u128 = 0;
    let mut n_valid = 0usize;
    for s in 0..sample_cnt {
        let idx = if num_elems <= 64 {
            s
        } else {
            ((s as u128 * (num_elems as u128)) / (sample_cnt as u128)) as usize
        };
        let r = read_raw_element(data, dtype, idx);
        if nodata.is_nodata_raw(dtype, r) || sem_cat_dict.is_some_and(|sd| sd.contains(dtype, r)) {
            continue;
        }
        let v = int_raw_to_signed(dtype, r);
        n_valid += 1;
        match first_base {
            None => first_base = Some(v),
            Some(b) => {
                let diff = ((v as i128) - (b as i128)).unsigned_abs();
                if diff > 0 {
                    gcd = crate::pretransform::binary_gcd_u128(gcd, diff);
                    if gcd <= 1 {
                        return None;
                    }
                }
            }
        }
    }
    if n_valid >= 4 && (2..=(u64::MAX as u128)).contains(&gcd) {
        Some(gcd as u64)
    } else {
        None
    }
}

fn choose_dir_width<I: IntoIterator<Item = usize>>(lens: I) -> DirWidth {
    let mut all_u8 = true;
    let mut any_u32 = false;
    for l in lens {
        if l == 0 || l > 256 {
            all_u8 = false;
        }
        if l > u16::MAX as usize {
            any_u32 = true;
        }
    }
    if any_u32 {
        DirWidth::U32
    } else if all_u8 {
        DirWidth::U8
    } else {
        DirWidth::U16
    }
}

fn write_dir_width(writer: &mut BitWriter, dw: DirWidth) {
    match dw {
        DirWidth::U16 => writer.write_bit(false),
        DirWidth::U8 => {
            writer.write_bit(true);
            writer.write_bit(false);
        }
        DirWidth::U32 => {
            writer.write_bit(true);
            writer.write_bit(true);
        }
    }
}

fn read_dir_width(reader: &mut BitReader<'_>) -> Result<DirWidth, LpcodecError> {
    if !reader.read_bit()? {
        Ok(DirWidth::U16)
    } else if !reader.read_bit()? {
        Ok(DirWidth::U8)
    } else {
        Ok(DirWidth::U32)
    }
}

fn append_tile_directory<I: IntoIterator<Item = usize>>(
    out: &mut Vec<u8>,
    num_tiles: usize,
    dw: DirWidth,
    lens: I,
) {
    if num_tiles < 2 {
        return;
    }
    match dw {
        DirWidth::U8 => {
            for l in lens {
                debug_assert!((1..=256).contains(&l));
                out.push((l - 1) as u8);
            }
        }
        DirWidth::U16 => {
            for l in lens {
                out.extend_from_slice(&(l as u16).to_le_bytes());
            }
        }
        DirWidth::U32 => {
            for l in lens {
                out.extend_from_slice(&(l as u32).to_le_bytes());
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_chunk_header_and_knot(
    dtype: Dtype,
    shape: &[usize],
    sc_shape: &[usize],
    plan: &DimPlan,
    nodata: NodataValue,
    lab_ovr: Option<LabResearchOverrides>,
    lossy_envelope: bool,
    lossy_spec: Option<&ChunkLossySpec>,
    chunk_key: Option<[u32; 4]>,
    allow_lossy_bg: bool,
    valid_range: ResolvedValidRange,
    chunk_int_mult: Option<u64>,
    cat_dict: Option<&ChunkCategoricalDict>,
    num_tiles: usize,
    dir_width: DirWidth,
    extra_cap_bytes: usize,
) -> Result<Vec<u8>, LpcodecError> {
    let ndim = shape.len();
    let lossy_enabled = lossy_envelope || lossy_spec.is_some();
    let lossy_is_exact = lossy_enabled && lossy_spec.is_none();
    let mut hdr = BitWriter::with_capacity_bytes(32 + extra_cap_bytes);
    if let Some(ovr) = lab_ovr {
        hdr.write_aligned_bytes(&LAB_ABLATION_MAGIC);
        hdr.write_aligned_bytes(&ovr.to_bytes());
    } else {
        hdr.write_aligned_bytes(&MAGIC);
    }
    dtype.write_header(&mut hdr)?;
    hdr.write_bits(ndim as u64, 4);
    hdr.write_bit(false); // chunk_is_raw = 0
    hdr.write_bit(false); // has_ext = 0 (reserved for future revisions)

    match nodata {
        NodataValue::None => hdr.write_bits(0, 2),
        NodataValue::Bits(b) => {
            hdr.write_bits(1, 2);
            hdr.write_bits(b & dtype.width_mask(), dtype.bit_width());
        }
        NodataValue::FloatNaN => hdr.write_bits(2, 2),
    }

    hdr.write_bit(lossy_enabled);
    if lossy_enabled {
        if let Some(ck) = chunk_key {
            hdr.write_bit(true);
            for word in ck {
                hdr.write_bits(word as u64, 32);
            }
            hdr.write_bit(allow_lossy_bg);
        } else {
            hdr.write_bit(false);
        }
        valid_range.write(&mut hdr, dtype);
        hdr.write_bit(lossy_is_exact);
        if lossy_is_exact && !dtype.is_float() {
            if let Some(cm) = chunk_int_mult {
                hdr.write_bit(true);
                write_unsigned_subexp(&mut hdr, cm - 2, 4, 64);
            } else {
                hdr.write_bit(false);
            }
        }
    } else if !dtype.is_float() {
        if let Some(cm) = chunk_int_mult {
            hdr.write_bit(true);
            write_unsigned_subexp(&mut hdr, cm - 2, 4, 64);
        } else {
            hdr.write_bit(false);
        }
    }

    for &d in shape {
        if d > u32::MAX as usize {
            return Err(LpcodecError::InvalidConfig("dimension exceeds u32::MAX"));
        }
        write_unsigned_subexp(&mut hdr, d as u64, 10, 32);
    }
    let single_tile = sc_shape == shape;
    hdr.write_bit(single_tile);
    if !single_tile {
        for &s in sc_shape {
            write_unsigned_subexp(&mut hdr, s.saturating_sub(1) as u64, 8, 32);
        }
    }
    if ndim >= 2 {
        let is_canon = plan.perm.iter().copied().eq(0..ndim) && plan.groups.iter().all(|&g| g == 1);
        hdr.write_bit(is_canon);
        if !is_canon {
            for &p in &plan.perm {
                hdr.write_bits(p as u64, 4);
            }
            hdr.write_bits(plan.groups.len() as u64, 4);
            for &g in &plan.groups {
                hdr.write_bits(g as u64, 4);
            }
        }
    }

    let knot_pkt_opt = if let Some(lspec) = lossy_spec {
        lspec.write(&mut hdr, dtype)?
    } else {
        None
    };
    ChunkCategoricalDict::write_opt(cat_dict, &mut hdr, dtype);
    if num_tiles >= 2 {
        write_dir_width(&mut hdr, dir_width);
    }

    let mut out = hdr.finish();
    if let Some(ref kp) = knot_pkt_opt {
        out.extend_from_slice(kp);
    }
    Ok(out)
}

#[derive(Debug, Clone)]
struct ParsedChunkHeader {
    dtype: Dtype,
    ndim: usize,
    chunk_is_raw: bool,
    lab_ovr: Option<LabResearchOverrides>,
    nodata: NodataValue,
    coef_shift: u32,
    k_min: u32,
    shadow_mode: ShadowMode,
    kalman_ma: KalmanMaMode,
    startup_mode: StartupMode,
    allow_warmup_margin_k: bool,
    allow_adaptive_short_gap: bool,
    allow_palette: bool,
    allow_int_gcd_scale: bool,
    allow_per_slice_k: bool,
    allow_sparse_zero: bool,
    allow_dominant_bg: bool,
    allow_rice: bool,
    lossy_enabled: bool,
    allow_lossy_bg: bool,
    chunk_int_mult: Option<u64>,
    lossy_spec: Option<ChunkLossySpec>,
    cat_dict: Option<ChunkCategoricalDict>,
    chunk_key: Option<[u32; 4]>,
    valid_range: ResolvedValidRange,
    shape: Vec<usize>,
    num_elems: usize,
    sc_shape: Vec<usize>,
    plan: DimPlan,
    dir_width: DirWidth,
    payload_offset: usize,
}

impl ParsedChunkHeader {
    #[inline]
    fn sem_cat_dict(&self) -> Option<&ChunkCategoricalDict> {
        self.cat_dict.as_ref().filter(|d| d.is_semantic_protected)
    }

    #[inline]
    fn is_semantic_categorical_raw(&self, raw: u64) -> bool {
        self.sem_cat_dict()
            .is_some_and(|sd| sd.contains(self.dtype, raw))
    }
}

fn parse_chunk_header(
    encoded: &[u8],
    max_elements: usize,
) -> Result<ParsedChunkHeader, LpcodecError> {
    parse_chunk_header_ext(encoded, max_elements, None, true)
}

fn parse_chunk_header_ext(
    encoded: &[u8],
    max_elements: usize,
    prefix_total_bytes: Option<usize>,
    allow_lossy_spec: bool,
) -> Result<ParsedChunkHeader, LpcodecError> {
    if encoded.len() >= 16 && encoded[..16] == STREAMING_FRAME_ENVELOPE_PREFIX {
        return Err(LpcodecError::InvalidHeader(
            "dithered streaming frame at frame_index > 0 must be concatenated via mux_subchunk_frames before decoding",
        ));
    }
    let mut reader = BitReader::new(encoded);
    let magic = reader.read_aligned_bytes(8)?;
    let (ovr, lab_ovr) = if magic == MAGIC {
        (LabResearchOverrides::default(), None)
    } else if magic == LAB_ABLATION_MAGIC {
        let raw_ovr = reader.read_aligned_bytes(4)?;
        let parsed = LabResearchOverrides::from_bytes(raw_ovr)?;
        (parsed, Some(parsed))
    } else if &magic[..7] == b"LPCodec" && magic[7] == b'1' {
        return Err(LpcodecError::InvalidHeader(
            "LPCodec1 bitstream is retired in lpcodec >= 2.0; decode with lpcodec==0.5.0 or transcode via scripts/transcode_archive.py",
        ));
    } else if &magic[..7] == b"LPCodec" && magic[7] == b'D' {
        return Err(LpcodecError::InvalidHeader(
            "pre-freeze LPCodecD bitstream is retired in lpcodec >= 2.0; transcode via scripts/transcode_archive.py",
        ));
    } else {
        return Err(LpcodecError::InvalidHeader("bad LPCodec2 magic"));
    };
    let dtype = Dtype::read_header(&mut reader)?;
    let ndim = reader.read_bits(4)? as usize;
    let chunk_is_raw = reader.read_bit()?;
    let b_before_ext = reader.bits_read();
    if reader.read_bit()? {
        return Err(LpcodecError::UnsupportedExtension);
    }
    let b_after_ext = reader.bits_read();

    if chunk_is_raw {
        let b_sh0 = reader.bits_read();
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(read_unsigned_subexp(&mut reader, 10, 32)? as usize);
        }
        let num_elems = checked_num_elements(&shape)?;
        if num_elems > max_elements {
            return Err(LpcodecError::ElementLimitExceeded {
                requested: num_elems,
                limit: max_elements,
            });
        }
        let b_pad0 = reader.bits_read();
        let payload_offset = reader.align_zero_padded()?;
        if allow_lossy_spec && prefix_total_bytes.is_none() {
            crate::header_audit::with_audit_mut(|a| {
                a.num_chunks += 1;
                a.num_raw_chunks += 1;
                a.total_encoded_bits += (encoded.len() as u64) * 8;
                a.total_raw_data_bits += (num_elems as u64) * (dtype.bit_width() as u64);
                a.chunk_magic_dtype_ndim_bits += b_before_ext as u64;
                a.chunk_legacy_flags_bits += (b_after_ext - b_before_ext) as u64;
                a.chunk_shape_scshape_bits += (b_pad0 - b_sh0) as u64;
                a.chunk_hdr_pad_bits += ((payload_offset * 8) - b_pad0) as u64;
                a.sc_payload_bits += ((encoded.len() - payload_offset) as u64) * 8;
            });
        }
        return Ok(ParsedChunkHeader {
            dtype,
            ndim,
            chunk_is_raw: true,
            lab_ovr,
            nodata: NodataValue::None,
            coef_shift: 4,
            k_min: 0,
            shadow_mode: ShadowMode::ZeroReset,
            kalman_ma: KalmanMaMode::Off,
            startup_mode: StartupMode::StepDownLut31B,
            allow_warmup_margin_k: false,
            allow_adaptive_short_gap: false,
            allow_palette: false,
            allow_int_gcd_scale: false,
            allow_per_slice_k: false,
            allow_sparse_zero: false,
            allow_dominant_bg: false,
            allow_rice: false,
            lossy_enabled: false,
            allow_lossy_bg: false,
            chunk_int_mult: None,
            lossy_spec: None,
            cat_dict: None,
            chunk_key: None,
            valid_range: ResolvedValidRange::default(),
            shape: shape.clone(),
            num_elems,
            sc_shape: shape,
            plan: DimPlan::identity(ndim),
            dir_width: DirWidth::U16,
            payload_offset,
        });
    }

    let nodata_kind = reader.read_bits(2)?;
    let nodata = match nodata_kind {
        0 => NodataValue::None,
        1 => NodataValue::Bits(reader.read_bits(dtype.bit_width())? & dtype.width_mask()),
        2 => NodataValue::FloatNaN,
        _ => return Err(LpcodecError::InvalidHeader("invalid nodata kind")),
    };
    let lossy_enabled = reader.read_bit()?;
    if lossy_enabled && !allow_lossy_spec {
        return Err(LpcodecError::InvalidHeader(
            "nested SmoothKnot packet cannot enable lossy mode",
        ));
    }
    let b_after_nodata_lossy = reader.bits_read();

    let (chunk_key, allow_lossy_bg, valid_range, lossy_is_exact, chunk_int_mult) = if lossy_enabled
    {
        let (ck, allow_bg) = if reader.read_bit()? {
            let k0 = reader.read_bits(32)? as u32;
            let k1 = reader.read_bits(32)? as u32;
            let k2 = reader.read_bits(32)? as u32;
            let k3 = reader.read_bits(32)? as u32;
            let abg = reader.read_bit()?;
            (Some([k0, k1, k2, k3]), abg)
        } else {
            (None, true)
        };
        let vr = ResolvedValidRange::read(&mut reader, dtype)?;
        let is_exact = reader.read_bit()?;
        let cm = if is_exact && !dtype.is_float() && reader.read_bit()? {
            let m_off = read_unsigned_subexp(&mut reader, 4, 64)?;
            Some(
                m_off
                    .checked_add(2)
                    .ok_or(LpcodecError::InvalidHeader("chunk int_mult overflow"))?,
            )
        } else {
            None
        };
        (ck, allow_bg, vr, is_exact, cm)
    } else {
        let cm = if !dtype.is_float() && reader.read_bit()? {
            let m_off = read_unsigned_subexp(&mut reader, 4, 64)?;
            Some(
                m_off
                    .checked_add(2)
                    .ok_or(LpcodecError::InvalidHeader("chunk int_mult overflow"))?,
            )
        } else {
            None
        };
        (None, false, ResolvedValidRange::default(), false, cm)
    };
    let b_after_key_vr = reader.bits_read();

    let mut shape = Vec::with_capacity(ndim);
    for _ in 0..ndim {
        shape.push(read_unsigned_subexp(&mut reader, 10, 32)? as usize);
    }
    let num_elems = checked_num_elements(&shape)?;
    if num_elems > max_elements {
        return Err(LpcodecError::ElementLimitExceeded {
            requested: num_elems,
            limit: max_elements,
        });
    }

    let single_tile = reader.read_bit()?;
    let sc_shape = if single_tile {
        shape.clone()
    } else {
        let mut sc = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            let s_m1 = read_unsigned_subexp(&mut reader, 8, 32)? as usize;
            let s = if shape.contains(&0) && s_m1 == 0 {
                0
            } else {
                s_m1.checked_add(1)
                    .ok_or(LpcodecError::InvalidHeader("subchunk dim overflow"))?
            };
            if s == 0 && !shape.contains(&0) {
                return Err(LpcodecError::InvalidHeader("zero subchunk dimension"));
            }
            sc.push(s);
        }
        sc
    };
    let b_after_shapes = reader.bits_read();

    let plan = if ndim < 2 || reader.read_bit()? {
        DimPlan::identity(ndim)
    } else {
        let mut perm = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            perm.push(reader.read_bits(4)? as usize);
        }
        let num_groups = reader.read_bits(4)? as usize;
        let mut groups = Vec::with_capacity(num_groups);
        for _ in 0..num_groups {
            groups.push(reader.read_bits(4)? as usize);
        }
        DimPlan::new(perm, groups).map_err(|_| LpcodecError::InvalidHeader("invalid dim plan"))?
    };
    let b_after_plan = reader.bits_read();
    let grid = SubchunkGrid::new(&shape, &sc_shape)?;
    let num_tiles = grid.total_tiles();

    let (mut lossy_spec, knot_pkt_len_opt) = if lossy_enabled && !lossy_is_exact {
        let (sp, klen) = ChunkLossySpec::read_header_meta(&mut reader, dtype, &shape)?;
        (Some(sp), klen)
    } else {
        (None, None)
    };
    let cat_dict = ChunkCategoricalDict::read_opt(&mut reader, dtype, nodata)?;
    let b_after_specs = reader.bits_read();

    let dir_width = if num_tiles >= 2 {
        read_dir_width(&mut reader)?
    } else {
        DirWidth::U16
    };
    let b_after_dirflag = reader.bits_read();
    let mut payload_offset = reader.align_zero_padded()?;
    let hdr_pad_bits = (payload_offset * 8) - b_after_dirflag;

    if let Some(klen) = knot_pkt_len_opt {
        let knot_end = payload_offset
            .checked_add(klen)
            .ok_or(LpcodecError::InvalidHeader("knot packet offset overflow"))?;
        if encoded.len() < knot_end {
            if let Some(tot) = prefix_total_bytes
                && encoded.len() < tot
            {
                let dir_bytes = if num_tiles >= 2 {
                    num_tiles.checked_mul(dir_width.entry_bytes()).unwrap_or(0)
                } else {
                    0
                };
                let needed = knot_end.saturating_add(dir_bytes).min(tot);
                return Err(LpcodecError::DirectoryPrefixTooShort {
                    needed_bytes: needed.max(encoded.len() + 1),
                });
            }
            return Err(LpcodecError::TruncatedInput);
        }
        if let Some(ref mut sp) = lossy_spec {
            let prev_audit = crate::header_audit::HEADER_AUDIT_ACTIVE
                .swap(false, std::sync::atomic::Ordering::Relaxed);
            let attach_res = sp.attach_knot_packet(&encoded[payload_offset..knot_end]);
            crate::header_audit::HEADER_AUDIT_ACTIVE
                .store(prev_audit, std::sync::atomic::Ordering::Relaxed);
            attach_res?;
        }
        payload_offset = knot_end;
    }

    if allow_lossy_spec && prefix_total_bytes.is_none() {
        crate::header_audit::with_audit_mut(|a| {
            a.num_chunks += 1;
            a.num_tiles += num_tiles as u64;
            a.total_encoded_bits += (encoded.len() as u64) * 8;
            a.total_raw_data_bits += (num_elems as u64) * (dtype.bit_width() as u64);
            let ext_bits = b_after_ext - b_before_ext;
            a.chunk_magic_dtype_ndim_bits += (b_after_nodata_lossy - ext_bits) as u64;
            a.chunk_legacy_flags_bits += ext_bits as u64;
            a.chunk_key_vrange_bits += (b_after_key_vr - b_after_nodata_lossy) as u64;
            a.chunk_shape_scshape_bits += (b_after_shapes - b_after_key_vr) as u64;
            a.chunk_plan_bits += (b_after_plan - b_after_shapes) as u64;
            a.chunk_lossy_cat_spec_bits += (b_after_specs - b_after_plan) as u64;
            a.chunk_hdr_pad_bits += hdr_pad_bits as u64;
            if let Some(kl) = knot_pkt_len_opt {
                a.chunk_knot_pkt_bits += (kl as u64) * 8;
            }
            let dir_flag_bits = (b_after_dirflag - b_after_specs) as u64;
            let dir_entry_bits = if num_tiles >= 2 {
                (num_tiles as u64) * ((dir_width.entry_bytes() as u64) * 8)
            } else {
                0
            };
            a.tile_dir_bits += dir_flag_bits + dir_entry_bits;
            if shape == sc_shape {
                a.chunks_single_tile_shape_eq += 1;
            }
            let is_canon = plan.perm.iter().copied().eq(0..ndim)
                && plan.groups.iter().all(|&g| g == 1);
            if is_canon {
                a.chunks_canonical_plan += 1;
            }
            a.shape_compact_hyp_bits += (b_after_shapes - b_after_key_vr) as u64;
        });
    }

    Ok(ParsedChunkHeader {
        dtype,
        ndim,
        chunk_is_raw: false,
        lab_ovr,
        nodata,
        coef_shift: ovr.coef_shift,
        k_min: ovr.k_min,
        shadow_mode: ovr.shadow_mode,
        kalman_ma: ovr.kalman_ma,
        startup_mode: ovr.startup_mode,
        allow_warmup_margin_k: ovr.allow_warmup_margin_k,
        allow_adaptive_short_gap: ovr.allow_adaptive_short_gap,
        allow_palette: ovr.allow_palette,
        allow_int_gcd_scale: ovr.allow_int_gcd_scale,
        allow_per_slice_k: ovr.allow_per_slice_k,
        allow_sparse_zero: ovr.allow_sparse_zero,
        allow_dominant_bg: ovr.allow_dominant_bg,
        allow_rice: ovr.allow_rice,
        lossy_enabled,
        allow_lossy_bg,
        chunk_int_mult,
        lossy_spec,
        cat_dict,
        chunk_key,
        valid_range,
        shape,
        num_elems,
        sc_shape,
        plan,
        dir_width,
        payload_offset,
    })
}

pub(crate) fn decode_lossless_u8_knot_packet(
    knot_pkt: &[u8],
    expected_knots: usize,
) -> Result<Vec<u8>, LpcodecError> {
    let hdr = parse_chunk_header_ext(knot_pkt, expected_knots, None, false)?;
    if hdr.dtype != Dtype::U8 || hdr.lossy_enabled {
        return Err(LpcodecError::InvalidHeader(
            "SmoothKnot packet must be lossless U8 LPCodecD chunk",
        ));
    }
    let dec = decode_array_from_parsed_header(knot_pkt, hdr, 1)?;
    Ok(dec.data)
}

fn parse_subchunk_directory(
    encoded: &[u8],
    hdr: &ParsedChunkHeader,
    num_tiles: usize,
) -> Result<Vec<(usize, usize)>, LpcodecError> {
    if num_tiles == 0 {
        if hdr.payload_offset != encoded.len() {
            return Err(LpcodecError::InvalidHeader("trailing bytes on empty chunk"));
        }
        return Ok(Vec::new());
    }
    if num_tiles == 1 {
        if hdr.payload_offset > encoded.len() {
            return Err(LpcodecError::TruncatedInput);
        }
        return Ok(vec![(hdr.payload_offset, encoded.len() - hdr.payload_offset)]);
    }

    let entry_sz = hdr.dir_width.entry_bytes();
    let dir_bytes = num_tiles
        .checked_mul(entry_sz)
        .ok_or(LpcodecError::InvalidHeader("directory byte overflow"))?;
    let data_start = hdr
        .payload_offset
        .checked_add(dir_bytes)
        .ok_or(LpcodecError::InvalidHeader("directory offset overflow"))?;
    if data_start > encoded.len() {
        return Err(LpcodecError::TruncatedInput);
    }

    let mut slices = Vec::with_capacity(num_tiles);
    let mut cur = data_start;
    for ti in 0..num_tiles {
        let d_off = hdr.payload_offset + ti * entry_sz;
        let len = match hdr.dir_width {
            DirWidth::U8 => (encoded[d_off] as usize) + 1,
            DirWidth::U16 => u16::from_le_bytes([encoded[d_off], encoded[d_off + 1]]) as usize,
            DirWidth::U32 => u32::from_le_bytes([
                encoded[d_off],
                encoded[d_off + 1],
                encoded[d_off + 2],
                encoded[d_off + 3],
            ]) as usize,
        };
        let next = cur.checked_add(len).ok_or(LpcodecError::TruncatedInput)?;
        if next > encoded.len() {
            return Err(LpcodecError::TruncatedInput);
        }
        slices.push((cur, len));
        cur = next;
    }
    if cur != encoded.len() {
        return Err(LpcodecError::InvalidHeader(
            "trailing bytes after subchunk directory payload",
        ));
    }
    Ok(slices)
}

fn decode_one_subchunk_slice(
    sc_bytes: &[u8],
    origin: &[usize],
    clipped: &[usize],
    full_strides: &[usize],
    hdr: &ParsedChunkHeader,
) -> Result<Vec<u64>, LpcodecError> {
    Ok(decode_one_subchunk_slice_ext(sc_bytes, origin, clipped, full_strides, hdr, false)?.0)
}

#[allow(clippy::type_complexity)]
fn decode_one_subchunk_slice_ext(
    sc_bytes: &[u8],
    origin: &[usize],
    clipped: &[usize],
    full_strides: &[usize],
    hdr: &ParsedChunkHeader,
    want_wide_int: bool,
) -> Result<(Vec<u64>, Option<Vec<Option<i128>>>), LpcodecError> {
    let n: usize = clipped.iter().product();
    let eff_shape = hdr.plan.effective_shape(clipped);
    let dtype = hdr.dtype;
    let nodata = hdr.nodata;
    let default_nodata_bits = match nodata {
        NodataValue::Bits(b) => b & dtype.width_mask(),
        NodataValue::FloatNaN => canonical_nan_bits(dtype),
        NodataValue::None => 0,
    };

    let mut reader = BitReader::new(sc_bytes);
    let chunk_has_nd = !matches!(nodata, NodataValue::None);
        let sc_mode = read_sc_mode(&mut reader, chunk_has_nd)?;
        let mode_bits_read = reader.bits_read() as u64;
    crate::header_audit::with_audit_mut(|a| {
            a.sc_mode_and_flags_bits += mode_bits_read;
        if sc_bytes.len() <= 256 && !sc_bytes.is_empty() {
            a.dir_tiles_fit_u8 += 1;
        } else if sc_bytes.len() <= 65535 {
            a.dir_tiles_fit_u16 += 1;
        } else {
            a.dir_tiles_u32 += 1;
        }
    });

    let (out_orig, wide_orig) = match sc_mode {
            ScMode::AllNodata => {
            crate::header_audit::with_audit_mut(|a| {
                a.sc_mode_hist[hdr.lossy_enabled as usize][chunk_has_nd as usize][4] += 1;
            });
            let v = if matches!(nodata, NodataValue::FloatNaN) && dtype.is_float() {
                let all_canon = reader.read_bit()?;
                crate::header_audit::with_audit_mut(|a| a.sc_mode_and_flags_bits += 1);
                if all_canon {
                    vec![default_nodata_bits; n]
                } else {
                    let bn0 = reader.bits_read();
                    let perm_raw = read_nan_payloads(&mut reader, n, dtype.bit_width())?;
                    crate::header_audit::with_audit_mut(|a| {
                        a.sc_mask_and_dict_bits += (reader.bits_read() - bn0) as u64;
                    });
                    unpermute_slice_owned(perm_raw, clipped, &hdr.plan.perm)
                }
            } else {
                vec![default_nodata_bits; n]
            };
            (v, None)
        }
            ScMode::Palette => {
                if !hdr.allow_palette {
                    return Err(LpcodecError::InvalidHeader("palette mode disabled in lab override"));
                }
                crate::header_audit::with_audit_mut(|a| {
                    a.sc_mode_hist[hdr.lossy_enabled as usize][chunk_has_nd as usize][3] += 1;
                });
                let bp0 = reader.bits_read();
                let perm_raw = decode_palette_subchunk(
                    &mut reader,
                    n,
                    &eff_shape,
                    dtype,
                    nodata,
                    hdr.cat_dict.as_ref(),
                )?;
                let pal_nd_bit = usize::from(chunk_has_nd);
                crate::header_audit::with_audit_mut(|a| {
                    a.sc_payload_bits += (reader.bits_read() - bp0 - pal_nd_bit) as u64;
                });
                (unpermute_slice_owned(perm_raw, clipped, &hdr.plan.perm), None)
            }
            ScMode::Constant => {
                crate::header_audit::with_audit_mut(|a| {
                    a.sc_mode_hist[hdr.lossy_enabled as usize][chunk_has_nd as usize][2] += 1;
                });
                let has_nodata = if !chunk_has_nd {
                false
            } else {
                    let b = reader.read_bit()?;
                crate::header_audit::with_audit_mut(|a| {
                    a.sc_mode_and_flags_bits += 1;
                        a.nodata_chunk_tile_has_nodata[b as usize] += 1;
                });
                    b
                };
                let bc0 = reader.bits_read();
                let valid = if has_nodata {
                    decode_mask(&mut reader, n, &eff_shape)?
                } else {
                    vec![true; n]
                };
                let mut nan_payloads = Vec::new();
                let mut all_canon = true;
                if dtype.is_float() && has_nodata && matches!(nodata, NodataValue::FloatNaN) {
                    all_canon = reader.read_bit()?;
                    if !all_canon {
                        let n_inv = valid.iter().filter(|&&v| !v).count();
                        nan_payloads = read_nan_payloads(&mut reader, n_inv, dtype.bit_width())?;
                }
                }
                let val_raw = reader.read_bits(dtype.bit_width())? & dtype.width_mask();
                crate::header_audit::with_audit_mut(|a| {
                    a.sc_mask_and_dict_bits += (reader.bits_read() - bc0) as u64;
                });
                let mut perm_raw = Vec::with_capacity(n);
                let mut ni = 0usize;
                for &ok in &valid {
                    if ok {
                        perm_raw.push(val_raw);
                    } else if !all_canon {
                        perm_raw.push(*nan_payloads.get(ni).ok_or(LpcodecError::TruncatedInput)?);
                        ni += 1;
                    } else {
                        perm_raw.push(default_nodata_bits);
                    }
                }
                (unpermute_slice_owned(perm_raw, clipped, &hdr.plan.perm), None)
            }
            ScMode::Raw => {
                let req = dtype
                    .packed_byte_len(n)
                    .ok_or(LpcodecError::InvalidHeader("raw subchunk overflow"))?;
                let b_pre_align = reader.bits_read();
                let off = reader.align_zero_padded()?;
                if off + req != sc_bytes.len() {
                    return Err(if off + req > sc_bytes.len() {
                        LpcodecError::TruncatedInput
                    } else {
                        LpcodecError::InvalidHeader("trailing bytes in raw subchunk")
                    });
                }
                crate::header_audit::with_audit_mut(|a| {
                    a.sc_mode_hist[hdr.lossy_enabled as usize][chunk_has_nd as usize][5] += 1;
                    a.sc_byte_pad_bits += ((off * 8) - b_pre_align) as u64;
                    a.sc_payload_bits += (req as u64) * 8;
                });
                let slice = &sc_bytes[off..off + req];
                verify_packed_padding_zero(slice, dtype, n)?;
                let mut orig = Vec::with_capacity(n);
                for i in 0..n {
                    let mut r = read_raw_element(slice, dtype, i);
                    if !hdr.valid_range.is_none()
                        && !nodata.is_nodata_raw(dtype, r)
                        && !hdr.is_semantic_categorical_raw(r)
                    {
                        r = clamp_raw_to_valid_range(dtype, r, hdr.valid_range);
                    }
                    orig.push(r);
                }
                return Ok((orig, None));
            }
            ScMode::Lp => {
                let is_lossy = chunk_lp_uses_lossy_subchunk(
                    hdr.lossy_spec.as_ref(),
                    dtype,
                    hdr.chunk_key,
                );
                crate::header_audit::with_audit_mut(|a| {
                    a.sc_mode_hist[hdr.lossy_enabled as usize][chunk_has_nd as usize]
                        [if is_lossy { 1 } else { 0 }] += 1;
                });
                if is_lossy {
                    let lspec = hdr.lossy_spec.as_ref().ok_or(LpcodecError::InvalidHeader(
                        "missing ChunkLossySpec on lossy subchunk",
                    ))?;
                    let r64_perm = hdr.chunk_key.map(|ck| {
                        let r64_orig = fill_subchunk_global_r64(ck, full_strides, origin, clipped);
                        permute_slice(&r64_orig, clipped, &hdr.plan.perm)
                    });
                    let decode_cascade_fn =
                        |r: &mut BitReader<'_>, fg_valid: &[bool], q_width: u32| {
                            let has_any_inv = fg_valid.iter().any(|&v| !v);
                            let eff_sh = if hdr.allow_adaptive_short_gap && has_any_inv {
                                let b = r.read_bit()?;
                                crate::header_audit::with_audit_mut(|a| a.sc_mode_and_flags_bits += 1);
                                if b {
                                    ShadowMode::ShortGapKalman
                                } else {
                                    hdr.shadow_mode
                                }
                            } else {
                                hdr.shadow_mode
                            };
                            decode_subchunk_lp_cascade_tail(
                                r,
                                &eff_shape,
                                n,
                                fg_valid,
                                q_width,
                                hdr.coef_shift,
                                hdr.k_min,
                                eff_sh,
                                hdr.startup_mode,
                                hdr.kalman_ma.order(),
                                hdr.allow_per_slice_k,
                                hdr.allow_sparse_zero,
                                hdr.allow_rice,
                                hdr.allow_warmup_margin_k,
                                false,
                            )
                        };
                    let (perm_raw, perm_wide) = decode_lossy_subchunk_ext(
                        &mut reader,
                        n,
                        origin,
                        clipped,
                        &hdr.plan.perm,
                        &eff_shape,
                        dtype,
                        nodata,
                        lspec,
                        hdr.valid_range,
                        hdr.allow_lossy_bg,
                        hdr.sem_cat_dict(),
                        r64_perm.as_deref(),
                        want_wide_int,
                        &decode_cascade_fn,
                    )?;
                    let u_raw = unpermute_slice_owned(perm_raw, clipped, &hdr.plan.perm);
                    let u_wide =
                        perm_wide.map(|pw| unpermute_slice_owned(pw, clipped, &hdr.plan.perm));
                    (u_raw, u_wide)
                } else {
                    let perm_raw = decode_subchunk_lp_body(
                        &mut reader,
                        &eff_shape,
                        n,
                        dtype,
                        nodata,
                        hdr.sem_cat_dict(),
                        hdr.chunk_int_mult,
                        hdr.coef_shift,
                        hdr.k_min,
                        hdr.shadow_mode,
                        hdr.startup_mode,
                        hdr.kalman_ma.order(),
                        hdr.allow_per_slice_k,
                        hdr.allow_sparse_zero,
                        hdr.allow_dominant_bg,
                        hdr.allow_rice,
                        hdr.allow_warmup_margin_k,
                        hdr.allow_adaptive_short_gap,
                        hdr.allow_int_gcd_scale,
                    )?;
                    (
                        unpermute_slice_owned(perm_raw, clipped, &hdr.plan.perm),
                        None,
                    )
                }
            }
        };

    let used_bits = reader.bits_read();
    reader.finish_exact()?;
    crate::header_audit::with_audit_mut(|a| {
        a.sc_byte_pad_bits += ((sc_bytes.len() * 8) - used_bits) as u64;
    });
    let mut out_orig = out_orig;
    if !hdr.valid_range.is_none() {
        for r in &mut out_orig {
            if !nodata.is_nodata_raw(dtype, *r) && !hdr.is_semantic_categorical_raw(*r) {
                *r = clamp_raw_to_valid_range(dtype, *r, hdr.valid_range);
            }
        }
    }
    Ok((out_orig, wide_orig))
}

/// Decode an `LPCodecD` chunk buffer (`1` thread), enforcing `max_elements` before allocating output memory.
pub fn decode_array(encoded: &[u8], max_elements: usize) -> Result<DecodedArray, LpcodecError> {
    decode_array_with_threads(encoded, max_elements, 1)
}

/// Decode an `LPCodecD` chunk buffer across `num_threads` worker threads (`100%` byte-identical to `1` thread).
pub fn decode_array_with_threads(
    encoded: &[u8],
    max_elements: usize,
    num_threads: usize,
) -> Result<DecodedArray, LpcodecError> {
    let hdr = parse_chunk_header(encoded, max_elements)?;
    decode_array_from_parsed_header(encoded, hdr, num_threads)
}

fn decode_array_from_parsed_header(
    encoded: &[u8],
    hdr: ParsedChunkHeader,
    num_threads: usize,
) -> Result<DecodedArray, LpcodecError> {
    let total_bytes = hdr
        .dtype
        .packed_byte_len(hdr.num_elems)
        .ok_or(LpcodecError::InvalidHeader("output byte count overflow"))?;

    if hdr.chunk_is_raw {
        let end = hdr
            .payload_offset
            .checked_add(total_bytes)
            .ok_or(LpcodecError::TruncatedInput)?;
        if end != encoded.len() {
            return Err(if end > encoded.len() {
                LpcodecError::TruncatedInput
            } else {
                LpcodecError::InvalidHeader("trailing bytes in raw chunk")
            });
        }
        let raw_payload = &encoded[hdr.payload_offset..end];
        verify_packed_padding_zero(raw_payload, hdr.dtype, hdr.num_elems)?;
        return Ok(DecodedArray {
            dtype: hdr.dtype,
            shape: hdr.shape,
            data: raw_payload.to_vec(),
        });
    }

    if hdr.num_elems == 0 {
        if hdr.payload_offset != encoded.len() {
            return Err(LpcodecError::InvalidHeader("trailing bytes on empty chunk"));
        }
        return Ok(DecodedArray {
            dtype: hdr.dtype,
            shape: hdr.shape,
            data: Vec::new(),
        });
    }

    let grid = SubchunkGrid::new(&hdr.shape, &hdr.sc_shape)?;
    let num_tiles = grid.total_tiles();
    let dir = parse_subchunk_directory(encoded, &hdr, num_tiles)?;
    let full_strides = compute_strides(&hdr.shape);
    let mut out = vec![0u8; total_bytes];

    if num_threads <= 1 || num_tiles <= 1 {
        for (ti, &(off, len)) in dir.iter().enumerate() {
            let (origin, clipped) = grid.tile_at(ti);
            let raw_orig =
                decode_one_subchunk_slice(&encoded[off..off + len], &origin, &clipped, &full_strides, &hdr)?;
            scatter_subchunk_raw(
                &mut out,
                hdr.dtype,
                &hdr.shape,
                &full_strides,
                &origin,
                &clipped,
                &raw_orig,
            );
        }
    } else {
        let n_workers = num_threads.min(num_tiles).min(256);
        let chunk_sz = num_tiles.div_ceil(n_workers);
        let decoded_tiles: Result<Vec<Vec<u64>>, LpcodecError> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_workers);
            let mut serial_from: Option<usize> = None;
            for w_idx in 0..n_workers {
                let t0 = w_idx * chunk_sz;
                let t1 = ((w_idx + 1) * chunk_sz).min(num_tiles);
                if t0 >= t1 {
                    break;
                }
                let dir_ref = &dir;
                let grid_ref = &grid;
                let strides_ref = &full_strides;
                let hdr_ref = &hdr;
                match std::thread::Builder::new().spawn_scoped(
                    s,
                    move || -> Result<Vec<Vec<u64>>, LpcodecError> {
                        let mut part = Vec::with_capacity(t1 - t0);
                        for ti in t0..t1 {
                            let (off, len) = dir_ref[ti];
                            let (origin, clipped) = grid_ref.tile_at(ti);
                            part.push(decode_one_subchunk_slice(
                                &encoded[off..off + len],
                                &origin,
                                &clipped,
                                strides_ref,
                                hdr_ref,
                            )?);
                        }
                        Ok(part)
                    },
                ) {
                    Ok(h) => handles.push(h),
                    Err(_) => {
                        serial_from = Some(t0);
                        break;
                    }
                }
            }
            let mut all = Vec::with_capacity(num_tiles);
            for h in handles {
                let part = h.join().map_err(|_| {
                    LpcodecError::InvalidHeader("LPCodecD decode worker panicked")
                })??;
                all.extend(part);
            }
            if let Some(start_ti) = serial_from {
                for ti in start_ti..num_tiles {
                    let (off, len) = dir[ti];
                    let (origin, clipped) = grid.tile_at(ti);
                    all.push(decode_one_subchunk_slice(
                        &encoded[off..off + len],
                        &origin,
                        &clipped,
                        &full_strides,
                        &hdr,
                    )?);
                }
            }
            Ok(all)
        });
        for (ti, raw_orig) in decoded_tiles?.iter().enumerate() {
            let (origin, clipped) = grid.tile_at(ti);
            scatter_subchunk_raw(
                &mut out,
                hdr.dtype,
                &hdr.shape,
                &full_strides,
                &origin,
                &clipped,
                raw_orig,
            );
        }
    }

    Ok(DecodedArray {
        dtype: hdr.dtype,
        shape: hdr.shape,
        data: out,
    })
}

/// Metadata for a single sub-chunk tile inside a parsed [`ChunkDirectory`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubchunkTileMeta {
    pub tile_id: usize,
    pub origin: Vec<usize>,
    pub shape: Vec<usize>,
    pub byte_offset: usize,
    pub byte_len: usize,
}

/// Parsed `LPCodecD` chunk header and byte-offset directory (usable from an HTTP `Range` prefix).
#[derive(Debug, Clone)]
pub struct ChunkDirectory {
    hdr: ParsedChunkHeader,
    grid_dims: Vec<usize>,
    num_tiles: usize,
    tile_ranges: Vec<(usize, usize)>,
    total_chunk_bytes: usize,
}

/// Overlap descriptor for one intersecting tile inside a [`BoxPartialDecodePlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoxTileOverlap {
    pub tile_id: usize,
    pub range_idx: usize,
    pub offset_in_range: usize,
    pub byte_len: usize,
    pub origin: Vec<usize>,
    pub clipped: Vec<usize>,
}

/// Planned HTTP byte-range fetch & gather schedule for an N-D bounding box `[box_start .. box_end)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoxPartialDecodePlan {
    pub box_start: Vec<usize>,
    pub box_end: Vec<usize>,
    pub box_shape: Vec<usize>,
    /// Coalesced `(byte_offset, byte_len)` slices to fetch from storage.
    pub byte_ranges: Vec<(usize, usize)>,
    /// Total compressed bytes across `byte_ranges`.
    pub total_bytes: usize,
    pub tiles: Vec<BoxTileOverlap>,
}

#[inline]
fn cast_tile_elements(
    src_dtype: Dtype,
    nodata: NodataValue,
    dst_spec: DecodeOutputSpec,
    tile_id: usize,
    raw_orig: &[u64],
    wide_orig: Option<&[Option<i128>]>,
) -> Result<Vec<u64>, LpcodecError> {
    let dst = dst_spec.out_dtype.canonicalize()?;
    let src = src_dtype.canonicalize()?;
    if src == dst && !dst_spec.nodata_to_nan && !src.is_float() {
        return Ok(raw_orig.to_vec());
    }
    let n = raw_orig.len();
    let mut out = Vec::with_capacity(n);
    match dst_spec.rounding {
        RoundingMode::Stochastic { seed } => {
            let sub_key = derive_subchunk_key(seed, tile_id as u64);
            let mut i = 0usize;
            while i + 16 <= n {
                let r16 = dither_u64_x16(sub_key, i as u64);
                for l in 0..16 {
                    let idx = i + l;
                    if let Some(v_wide) = wide_orig.and_then(|w| w[idx]) {
                        out.push(cast_wide_int_element(src, nodata, v_wide, dst_spec, r16[l])?);
                    } else {
                        out.push(cast_raw_element(
                            src,
                            dst_spec,
                            nodata,
                            raw_orig[idx],
                            r16[l],
                        )?);
                    }
                }
                i += 16;
            }
            if i < n {
                let r16 = dither_u64_x16(sub_key, i as u64);
                for l in 0..(n - i) {
                    let idx = i + l;
                    if let Some(v_wide) = wide_orig.and_then(|w| w[idx]) {
                        out.push(cast_wide_int_element(src, nodata, v_wide, dst_spec, r16[l])?);
                    } else {
                        out.push(cast_raw_element(
                            src,
                            dst_spec,
                            nodata,
                            raw_orig[idx],
                            r16[l],
                        )?);
                    }
                }
            }
        }
        _ => {
            for (idx, &r) in raw_orig.iter().enumerate() {
                if let Some(v_wide) = wide_orig.and_then(|w| w[idx]) {
                    out.push(cast_wide_int_element(src, nodata, v_wide, dst_spec, 0)?);
                } else {
                    out.push(cast_raw_element(src, dst_spec, nodata, r, 0)?);
                }
            }
        }
    }
    Ok(out)
}

impl ChunkDirectory {
    #[inline]
    pub fn dtype(&self) -> Dtype {
        self.hdr.dtype
    }

    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.hdr.shape
    }

    #[inline]
    pub fn subchunk_shape(&self) -> &[usize] {
        &self.hdr.sc_shape
    }

    #[inline]
    pub fn nodata(&self) -> NodataValue {
        self.hdr.nodata
    }

    #[inline]
    pub fn num_tiles(&self) -> usize {
        self.num_tiles
    }

    #[inline]
    pub fn total_chunk_bytes(&self) -> usize {
        self.total_chunk_bytes
    }

    pub fn tile_meta(&self, tile_id: usize) -> Option<SubchunkTileMeta> {
        if tile_id >= self.num_tiles {
            return None;
        }
        let (byte_offset, byte_len) = self.tile_ranges[tile_id];
        if self.hdr.chunk_is_raw {
            return Some(SubchunkTileMeta {
                tile_id,
                origin: vec![0; self.hdr.ndim],
                shape: self.hdr.shape.clone(),
                byte_offset,
                byte_len,
            });
        }
        let grid = SubchunkGrid {
            full_shape: &self.hdr.shape,
            sc_shape: self.hdr.sc_shape.clone(),
            grid: self.grid_dims.clone(),
            total_tiles: self.num_tiles,
        };
        let (origin, shape) = grid.tile_at(tile_id);
        Some(SubchunkTileMeta {
            tile_id,
            origin,
            shape,
            byte_offset,
            byte_len,
        })
    }

    /// Bounded-memory single-tile decode (`<= L1/L2` tile footprint, zero full-chunk allocation)
    /// with optional FPU-free reader-side `dst_spec` conversion.
    pub fn decode_tile_as(
        &self,
        tile_id: usize,
        tile_bytes: &[u8],
        dst_spec: DecodeOutputSpec,
    ) -> Result<DecodedArray, LpcodecError> {
        let out_dt = dst_spec.out_dtype.canonicalize()?;
        if !dst_spec.is_supported_from(self.hdr.dtype) {
            return Err(LpcodecError::InvalidConfig(
                "unsupported reader-side out_dtype conversion",
            ));
        }
        let meta = self
            .tile_meta(tile_id)
            .ok_or(LpcodecError::InvalidConfig("tile_id out of range"))?;
        if tile_bytes.len() != meta.byte_len {
            return Err(LpcodecError::ShapeMismatch {
                expected: meta.byte_len,
                actual: tile_bytes.len(),
            });
        }
        let tile_elems: usize = meta.shape.iter().product();
        let want_wide = !self.hdr.dtype.is_float()
            && self.hdr.valid_range.is_none()
            && out_dt != self.hdr.dtype;
        let (raw_orig, wide_orig) = if self.hdr.chunk_is_raw {
            verify_packed_padding_zero(tile_bytes, self.hdr.dtype, tile_elems)?;
            (
                (0..tile_elems)
                    .map(|i| read_raw_element(tile_bytes, self.hdr.dtype, i))
                    .collect(),
                None,
            )
        } else {
            let full_strides = compute_strides(&self.hdr.shape);
            decode_one_subchunk_slice_ext(
                tile_bytes,
                &meta.origin,
                &meta.shape,
                &full_strides,
                &self.hdr,
                want_wide,
            )?
        };
        let casted = cast_tile_elements(
            self.hdr.dtype,
            self.hdr.nodata,
            dst_spec,
            tile_id,
            &raw_orig,
            wide_orig.as_deref(),
        )?;
        let out_len = out_dt
            .packed_byte_len(tile_elems)
            .ok_or(LpcodecError::InvalidHeader("tile output byte overflow"))?;
        let mut data = vec![0u8; out_len];
        for (i, &v) in casted.iter().enumerate() {
            write_raw_element(&mut data, out_dt, i, v);
        }
        Ok(DecodedArray {
            dtype: out_dt,
            shape: meta.shape,
            data,
        })
    }
}

/// Parse an `LPCodecD` chunk directory from an initial prefix window `prefix_bytes`
/// (such as the first `16 KiB` fetched via HTTP `Range`).
///
/// If `prefix_bytes` ends inside the header or sub-chunk directory, returns
/// `Err(LpcodecError::DirectoryPrefixTooShort { needed_bytes })` with the exact byte length
/// required to cover the complete header + directory.
pub fn parse_chunk_directory_prefix(
    prefix_bytes: &[u8],
    total_chunk_bytes: Option<usize>,
    max_elements: usize,
) -> Result<ChunkDirectory, LpcodecError> {
    let hdr = match parse_chunk_header_ext(prefix_bytes, max_elements, total_chunk_bytes, true) {
        Ok(h) => h,
        Err(LpcodecError::TruncatedInput)
            if total_chunk_bytes.is_some_and(|tot| prefix_bytes.len() < tot) =>
        {
            let tot = total_chunk_bytes.unwrap();
            let step_up = prefix_bytes.len().saturating_mul(2).max(512).min(tot);
            return Err(LpcodecError::DirectoryPrefixTooShort {
                needed_bytes: step_up,
            });
        }
        Err(e) => return Err(e),
    };
    if hdr.chunk_is_raw {
        let raw_bytes = hdr
            .dtype
            .packed_byte_len(hdr.num_elems)
            .ok_or(LpcodecError::InvalidHeader("raw byte count overflow"))?;
        let end = hdr
            .payload_offset
            .checked_add(raw_bytes)
            .ok_or(LpcodecError::InvalidHeader("raw chunk offset overflow"))?;
        if let Some(tot) = total_chunk_bytes
            && tot != end
        {
            return Err(if tot < end {
                LpcodecError::TruncatedInput
            } else {
                LpcodecError::InvalidHeader("trailing bytes in raw chunk")
            });
        }
        let tile_ranges = if hdr.num_elems == 0 {
            Vec::new()
        } else {
            vec![(hdr.payload_offset, raw_bytes)]
        };
        return Ok(ChunkDirectory {
            grid_dims: vec![1; hdr.ndim],
            num_tiles: tile_ranges.len(),
            tile_ranges,
            total_chunk_bytes: end,
            hdr,
        });
    }

    if hdr.num_elems == 0 {
        if let Some(tot) = total_chunk_bytes
            && tot != hdr.payload_offset
        {
            return Err(LpcodecError::InvalidHeader("trailing bytes on empty chunk"));
        }
        return Ok(ChunkDirectory {
            grid_dims: vec![0; hdr.ndim],
            num_tiles: 0,
            tile_ranges: Vec::new(),
            total_chunk_bytes: hdr.payload_offset,
            hdr,
        });
    }

    let grid = SubchunkGrid::new(&hdr.shape, &hdr.sc_shape)?;
    let num_tiles = grid.total_tiles();
    if num_tiles == 1 {
        let tot = total_chunk_bytes.unwrap_or(prefix_bytes.len());
        if tot < hdr.payload_offset {
            return Err(LpcodecError::TruncatedInput);
        }
        return Ok(ChunkDirectory {
            grid_dims: grid.grid,
            num_tiles: 1,
            tile_ranges: vec![(hdr.payload_offset, tot - hdr.payload_offset)],
            total_chunk_bytes: tot,
            hdr,
        });
    }

    let entry_sz = hdr.dir_width.entry_bytes();
    let dir_bytes = num_tiles
        .checked_mul(entry_sz)
        .ok_or(LpcodecError::InvalidHeader("directory byte overflow"))?;
    let data_start = hdr
        .payload_offset
        .checked_add(dir_bytes)
        .ok_or(LpcodecError::InvalidHeader("directory offset overflow"))?;
    if prefix_bytes.len() < data_start {
        return Err(LpcodecError::DirectoryPrefixTooShort {
            needed_bytes: data_start,
        });
    }

    let mut tile_ranges = Vec::with_capacity(num_tiles);
    let mut cur = data_start;
    for ti in 0..num_tiles {
        let d_off = hdr.payload_offset + ti * entry_sz;
        let len = match hdr.dir_width {
            DirWidth::U8 => (prefix_bytes[d_off] as usize) + 1,
            DirWidth::U16 => {
                u16::from_le_bytes([prefix_bytes[d_off], prefix_bytes[d_off + 1]]) as usize
            }
            DirWidth::U32 => u32::from_le_bytes([
                prefix_bytes[d_off],
                prefix_bytes[d_off + 1],
                prefix_bytes[d_off + 2],
                prefix_bytes[d_off + 3],
            ]) as usize,
        };
        let next = cur.checked_add(len).ok_or(LpcodecError::InvalidHeader("tile offset overflow"))?;
        tile_ranges.push((cur, len));
        cur = next;
    }
    if let Some(tot) = total_chunk_bytes
        && cur != tot
    {
        return Err(if tot < cur {
            LpcodecError::TruncatedInput
        } else {
            LpcodecError::InvalidHeader("trailing bytes after subchunk directory payload")
        });
    }
    Ok(ChunkDirectory {
        grid_dims: grid.grid,
        num_tiles,
        tile_ranges,
        total_chunk_bytes: cur,
        hdr,
    })
}

/// Parse an `LPCodecD` chunk directory from a complete encoded chunk buffer.
pub fn parse_chunk_directory(
    encoded: &[u8],
    max_elements: usize,
) -> Result<ChunkDirectory, LpcodecError> {
    match parse_chunk_directory_prefix(encoded, Some(encoded.len()), max_elements) {
        Err(LpcodecError::DirectoryPrefixTooShort { .. }) => Err(LpcodecError::TruncatedInput),
        other => other,
    }
}

/// Plan an $O(\text{intersecting tiles})$ bounding-box partial decode (`[box_start .. box_end)`),
/// coalescing adjacent tile byte slices into minimal HTTP `Range` spans without scanning non-overlapping tiles.
pub fn plan_box_partial_decode(
    dir: &ChunkDirectory,
    box_start: &[usize],
    box_end: &[usize],
    max_elements: usize,
) -> Result<BoxPartialDecodePlan, LpcodecError> {
    let ndim = dir.hdr.ndim;
    if box_start.len() != ndim || box_end.len() != ndim {
        return Err(LpcodecError::InvalidConfig(
            "box_start / box_end rank mismatch",
        ));
    }
    let mut box_shape = Vec::with_capacity(ndim);
    for d in 0..ndim {
        if box_start[d] > box_end[d] || box_end[d] > dir.hdr.shape[d] {
            return Err(LpcodecError::InvalidConfig("box bounds out of range"));
        }
        box_shape.push(box_end[d] - box_start[d]);
    }
    let box_elems = checked_num_elements(&box_shape)?;
    if box_elems > max_elements {
        return Err(LpcodecError::ElementLimitExceeded {
            requested: box_elems,
            limit: max_elements,
        });
    }
    if box_elems == 0 {
        return Ok(BoxPartialDecodePlan {
            box_start: box_start.to_vec(),
            box_end: box_end.to_vec(),
            box_shape,
            byte_ranges: Vec::new(),
            total_bytes: 0,
            tiles: Vec::new(),
        });
    }

    if dir.hdr.chunk_is_raw {
        let (off, len) = dir.tile_ranges[0];
        return Ok(BoxPartialDecodePlan {
            box_start: box_start.to_vec(),
            box_end: box_end.to_vec(),
            box_shape,
            byte_ranges: vec![(off, len)],
            total_bytes: len,
            tiles: vec![BoxTileOverlap {
                tile_id: 0,
                range_idx: 0,
                offset_in_range: 0,
                byte_len: len,
                origin: vec![0; ndim],
                clipped: dir.hdr.shape.clone(),
            }],
        });
    }

    // Compute exact intersecting tile grid bounds `[g_lo[d] .. g_hi[d])` in O(ndim):
    let mut g_lo = vec![0usize; ndim];
    let mut g_hi = vec![1usize; ndim];
    let mut g_strides = vec![1usize; ndim];
    for d in (0..ndim.saturating_sub(1)).rev() {
        g_strides[d] = g_strides[d + 1] * dir.grid_dims[d + 1];
    }
    let mut n_inter_tiles = 1usize;
    for d in 0..ndim {
        let s = dir.hdr.sc_shape[d].max(1).min(dir.hdr.shape[d]);
        g_lo[d] = box_start[d] / s;
        g_hi[d] = box_end[d].div_ceil(s).min(dir.grid_dims[d]);
        n_inter_tiles = n_inter_tiles
            .checked_mul(g_hi[d] - g_lo[d])
            .ok_or(LpcodecError::InvalidConfig("box tile count overflow"))?;
    }

    let mut byte_ranges: Vec<(usize, usize)> = Vec::new();
    let mut total_bytes = 0usize;
    let mut tiles = Vec::with_capacity(n_inter_tiles);
    let mut g_coord = g_lo.clone();

    for _ in 0..n_inter_tiles {
        let mut ti = 0usize;
        let mut origin = Vec::with_capacity(ndim);
        let mut clipped = Vec::with_capacity(ndim);
        for d in 0..ndim {
            let s = dir.hdr.sc_shape[d].max(1).min(dir.hdr.shape[d]);
            ti += g_coord[d] * g_strides[d];
            let o = g_coord[d] * s;
            origin.push(o);
            clipped.push((dir.hdr.shape[d] - o).min(s));
        }
        let (off, len) = dir.tile_ranges[ti];
        let (range_idx, offset_in_range) = if let Some(last) = byte_ranges.last_mut()
            && last.0 + last.1 == off
        {
            let oir = last.1;
            last.1 += len;
            (byte_ranges.len() - 1, oir)
        } else {
            byte_ranges.push((off, len));
            (byte_ranges.len() - 1, 0)
        };
        total_bytes = total_bytes
            .checked_add(len)
            .ok_or(LpcodecError::InvalidHeader("partial total_bytes overflow"))?;
        tiles.push(BoxTileOverlap {
            tile_id: ti,
            range_idx,
            offset_in_range,
            byte_len: len,
            origin,
            clipped,
        });

        for d in (0..ndim).rev() {
            g_coord[d] += 1;
            if g_coord[d] < g_hi[d] {
                break;
            }
            g_coord[d] = g_lo[d];
        }
    }

    Ok(BoxPartialDecodePlan {
        box_start: box_start.to_vec(),
        box_end: box_end.to_vec(),
        box_shape,
        byte_ranges,
        total_bytes,
        tiles,
    })
}

/// Assemble a planned bounding-box partial decode from the fetched `range_slices`
/// (`range_slices[r].len() == plan.byte_ranges[r].1`), converting on-the-fly to `dst_spec`
/// across `num_threads` worker threads (`100%` byte-identical to slicing `decode_array_as_with_threads`).
pub fn gather_box_partial_decode_as_with_threads(
    dir: &ChunkDirectory,
    plan: &BoxPartialDecodePlan,
    range_slices: &[&[u8]],
    dst_spec: DecodeOutputSpec,
    num_threads: usize,
) -> Result<DecodedArray, LpcodecError> {
    let out_dt = dst_spec.out_dtype.canonicalize()?;
    if !dst_spec.is_supported_from(dir.hdr.dtype) {
        return Err(LpcodecError::InvalidConfig(
            "unsupported reader-side out_dtype conversion",
        ));
    }
    if range_slices.len() != plan.byte_ranges.len() {
        return Err(LpcodecError::ShapeMismatch {
            expected: plan.byte_ranges.len(),
            actual: range_slices.len(),
        });
    }
    for (r, &(_, req_len)) in plan.byte_ranges.iter().enumerate() {
        if range_slices[r].len() != req_len {
            return Err(LpcodecError::ShapeMismatch {
                expected: req_len,
                actual: range_slices[r].len(),
            });
        }
    }

    let box_elems = checked_num_elements(&plan.box_shape)?;
    let box_bytes = out_dt
        .packed_byte_len(box_elems)
        .ok_or(LpcodecError::InvalidHeader("box byte count overflow"))?;
    if box_elems == 0 {
        return Ok(DecodedArray {
            dtype: out_dt,
            shape: plan.box_shape.clone(),
            data: Vec::new(),
        });
    }

    let full_strides = compute_strides(&dir.hdr.shape);
    let box_strides = compute_strides(&plan.box_shape);
    let mut out = vec![0u8; box_bytes];

    if dir.hdr.chunk_is_raw {
        let raw_payload = range_slices[0];
        verify_packed_padding_zero(raw_payload, dir.hdr.dtype, dir.hdr.num_elems)?;
        let raw_all: Vec<u64> = (0..dir.hdr.num_elems)
            .map(|i| read_raw_element(raw_payload, dir.hdr.dtype, i))
            .collect();
        let casted_all =
            cast_tile_elements(dir.hdr.dtype, dir.hdr.nodata, dst_spec, 0, &raw_all, None)?;
        let mut coord = vec![0usize; dir.hdr.ndim];
        for dst_i in 0..box_elems {
            let mut src_i = 0usize;
            for d in 0..dir.hdr.ndim {
                src_i += (plan.box_start[d] + coord[d]) * full_strides[d];
            }
            write_raw_element(&mut out, out_dt, dst_i, casted_all[src_i]);
            for d in (0..dir.hdr.ndim).rev() {
                coord[d] += 1;
                if coord[d] < plan.box_shape[d] {
                    break;
                }
                coord[d] = 0;
            }
        }
        return Ok(DecodedArray {
            dtype: out_dt,
            shape: plan.box_shape.clone(),
            data: out,
        });
    }

    let want_wide = !dir.hdr.dtype.is_float()
        && dir.hdr.valid_range.is_none()
        && out_dt != dir.hdr.dtype;
    let n_tiles = plan.tiles.len();
    let decoded_tiles: Vec<Vec<u64>> = if num_threads <= 1 || n_tiles <= 1 {
        let mut vecs = Vec::with_capacity(n_tiles);
        for t in &plan.tiles {
            let slice =
                &range_slices[t.range_idx][t.offset_in_range..t.offset_in_range + t.byte_len];
            let (raw_orig, wide_orig) = decode_one_subchunk_slice_ext(
                slice,
                &t.origin,
                &t.clipped,
                &full_strides,
                &dir.hdr,
                want_wide,
            )?;
            vecs.push(cast_tile_elements(
                dir.hdr.dtype,
                dir.hdr.nodata,
                dst_spec,
                t.tile_id,
                &raw_orig,
                wide_orig.as_deref(),
            )?);
        }
        vecs
    } else {
        let n_workers = num_threads.min(n_tiles).min(256);
        let chunk_sz = n_tiles.div_ceil(n_workers);
        let res: Result<Vec<Vec<u64>>, LpcodecError> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_workers);
            let mut serial_from: Option<usize> = None;
            for w_idx in 0..n_workers {
                let i0 = w_idx * chunk_sz;
                let i1 = ((w_idx + 1) * chunk_sz).min(n_tiles);
                if i0 >= i1 {
                    break;
                }
                let tiles_slice = &plan.tiles[i0..i1];
                let strides_ref = &full_strides;
                let hdr_ref = &dir.hdr;
                match std::thread::Builder::new().spawn_scoped(
                    s,
                    move || -> Result<Vec<Vec<u64>>, LpcodecError> {
                        let mut part = Vec::with_capacity(tiles_slice.len());
                        for t in tiles_slice {
                            let slice = &range_slices[t.range_idx]
                                [t.offset_in_range..t.offset_in_range + t.byte_len];
                            let (raw_orig, wide_orig) = decode_one_subchunk_slice_ext(
                                slice,
                                &t.origin,
                                &t.clipped,
                                strides_ref,
                                hdr_ref,
                                want_wide,
                            )?;
                            part.push(cast_tile_elements(
                                hdr_ref.dtype,
                                hdr_ref.nodata,
                                dst_spec,
                                t.tile_id,
                                &raw_orig,
                                wide_orig.as_deref(),
                            )?);
                        }
                        Ok(part)
                    },
                ) {
                    Ok(h) => handles.push(h),
                    Err(_) => {
                        serial_from = Some(i0);
                        break;
                    }
                }
            }
            let mut merged = Vec::with_capacity(n_tiles);
            for h in handles {
                let part = h.join().map_err(|_| {
                    LpcodecError::InvalidHeader("LPCodecD partial decode worker panicked")
                })??;
                merged.extend(part);
            }
            if let Some(start_i) = serial_from {
                for t in &plan.tiles[start_i..] {
                    let slice = &range_slices[t.range_idx]
                        [t.offset_in_range..t.offset_in_range + t.byte_len];
                    let (raw_orig, wide_orig) = decode_one_subchunk_slice_ext(
                        slice,
                        &t.origin,
                        &t.clipped,
                        &full_strides,
                        &dir.hdr,
                        want_wide,
                    )?;
                    merged.push(cast_tile_elements(
                        dir.hdr.dtype,
                        dir.hdr.nodata,
                        dst_spec,
                        t.tile_id,
                        &raw_orig,
                        wide_orig.as_deref(),
                    )?);
                }
            }
            Ok(merged)
        });
        res?
    };

    for (t, tile_cast) in plan.tiles.iter().zip(decoded_tiles.iter()) {
        let tile_strides = compute_strides(&t.clipped);
        let mut inter_lo = vec![0usize; dir.hdr.ndim];
        let mut inter_len = vec![0usize; dir.hdr.ndim];
        for d in 0..dir.hdr.ndim {
            let lo = t.origin[d].max(plan.box_start[d]);
            let hi = (t.origin[d] + t.clipped[d]).min(plan.box_end[d]);
            inter_lo[d] = lo;
            inter_len[d] = hi - lo;
        }
        let inter_elems: usize = inter_len.iter().product();
        let mut ic = vec![0usize; dir.hdr.ndim];
        for _ in 0..inter_elems {
            let mut tile_i = 0usize;
            let mut dst_i = 0usize;
            for d in 0..dir.hdr.ndim {
                let g = inter_lo[d] + ic[d];
                tile_i += (g - t.origin[d]) * tile_strides[d];
                dst_i += (g - plan.box_start[d]) * box_strides[d];
            }
            write_raw_element(&mut out, out_dt, dst_i, tile_cast[tile_i]);
            for d in (0..dir.hdr.ndim).rev() {
                ic[d] += 1;
                if ic[d] < inter_len[d] {
                    break;
                }
                ic[d] = 0;
            }
        }
    }

    Ok(DecodedArray {
        dtype: out_dt,
        shape: plan.box_shape.clone(),
        data: out,
    })
}

pub fn gather_box_partial_decode(
    dir: &ChunkDirectory,
    plan: &BoxPartialDecodePlan,
    range_slices: &[&[u8]],
) -> Result<DecodedArray, LpcodecError> {
    gather_box_partial_decode_as_with_threads(
        dir,
        plan,
        range_slices,
        DecodeOutputSpec::new(dir.dtype()),
        1,
    )
}

/// Decode an `LPCodecD` chunk directly into `dst_spec.out_dtype` (`1` thread), converting per tile
/// in L1 scratch without allocating an intermediate source-dtype chunk buffer.
pub fn decode_array_as(
    encoded: &[u8],
    dst_spec: DecodeOutputSpec,
    max_elements: usize,
) -> Result<DecodedArray, LpcodecError> {
    decode_array_as_with_threads(encoded, dst_spec, max_elements, 1)
}

/// Multi-threaded FPU-free reader-side `out_dtype` decode (`100%` byte-identical across thread counts,
/// including under `RoundingMode::Stochastic`).
pub fn decode_array_as_with_threads(
    encoded: &[u8],
    dst_spec: DecodeOutputSpec,
    max_elements: usize,
    num_threads: usize,
) -> Result<DecodedArray, LpcodecError> {
    let out_dt = dst_spec.out_dtype.canonicalize()?;
    let dir = parse_chunk_directory(encoded, max_elements)?;
    if !dst_spec.is_supported_from(dir.hdr.dtype) {
        return Err(LpcodecError::InvalidConfig(
            "unsupported reader-side out_dtype conversion",
        ));
    }
    let total_bytes = out_dt
        .packed_byte_len(dir.hdr.num_elems)
        .ok_or(LpcodecError::InvalidHeader("output byte count overflow"))?;
    if dir.hdr.num_elems == 0 {
        return Ok(DecodedArray {
            dtype: out_dt,
            shape: dir.hdr.shape,
            data: Vec::new(),
        });
    }
    if dir.hdr.chunk_is_raw {
        let (off, len) = dir.tile_ranges[0];
        return dir.decode_tile_as(0, &encoded[off..off + len], dst_spec);
    }

    let grid = SubchunkGrid {
        full_shape: &dir.hdr.shape,
        sc_shape: dir.hdr.sc_shape.clone(),
        grid: dir.grid_dims.clone(),
        total_tiles: dir.num_tiles,
    };
    let full_strides = compute_strides(&dir.hdr.shape);
    let mut out = vec![0u8; total_bytes];
    let want_wide = !dir.hdr.dtype.is_float()
        && dir.hdr.valid_range.is_none()
        && out_dt != dir.hdr.dtype;

    if num_threads <= 1 || dir.num_tiles <= 1 {
        for (ti, &(off, len)) in dir.tile_ranges.iter().enumerate() {
            let (origin, clipped) = grid.tile_at(ti);
            let (raw_orig, wide_orig) = decode_one_subchunk_slice_ext(
                &encoded[off..off + len],
                &origin,
                &clipped,
                &full_strides,
                &dir.hdr,
                want_wide,
            )?;
            let casted = cast_tile_elements(
                dir.hdr.dtype,
                dir.hdr.nodata,
                dst_spec,
                ti,
                &raw_orig,
                wide_orig.as_deref(),
            )?;
            scatter_subchunk_raw(
                &mut out,
                out_dt,
                &dir.hdr.shape,
                &full_strides,
                &origin,
                &clipped,
                &casted,
            );
        }
    } else {
        let n_workers = num_threads.min(dir.num_tiles).min(256);
        let chunk_sz = dir.num_tiles.div_ceil(n_workers);
        let decoded_tiles: Result<Vec<Vec<u64>>, LpcodecError> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_workers);
            let mut serial_from: Option<usize> = None;
            for w_idx in 0..n_workers {
                let t0 = w_idx * chunk_sz;
                let t1 = ((w_idx + 1) * chunk_sz).min(dir.num_tiles);
                if t0 >= t1 {
                    break;
                }
                let ranges_ref = &dir.tile_ranges;
                let grid_ref = &grid;
                let strides_ref = &full_strides;
                let hdr_ref = &dir.hdr;
                match std::thread::Builder::new().spawn_scoped(
                    s,
                    move || -> Result<Vec<Vec<u64>>, LpcodecError> {
                        let mut part = Vec::with_capacity(t1 - t0);
                        for ti in t0..t1 {
                            let (off, len) = ranges_ref[ti];
                            let (origin, clipped) = grid_ref.tile_at(ti);
                            let (raw_orig, wide_orig) = decode_one_subchunk_slice_ext(
                                &encoded[off..off + len],
                                &origin,
                                &clipped,
                                strides_ref,
                                hdr_ref,
                                want_wide,
                            )?;
                            part.push(cast_tile_elements(
                                hdr_ref.dtype,
                                hdr_ref.nodata,
                                dst_spec,
                                ti,
                                &raw_orig,
                                wide_orig.as_deref(),
                            )?);
                        }
                        Ok(part)
                    },
                ) {
                    Ok(h) => handles.push(h),
                    Err(_) => {
                        serial_from = Some(t0);
                        break;
                    }
                }
            }
            let mut all = Vec::with_capacity(dir.num_tiles);
            for h in handles {
                let part = h.join().map_err(|_| {
                    LpcodecError::InvalidHeader("LPCodecD decode_as worker panicked")
                })??;
                all.extend(part);
            }
            if let Some(start_ti) = serial_from {
                for ti in start_ti..dir.num_tiles {
                    let (off, len) = dir.tile_ranges[ti];
                    let (origin, clipped) = grid.tile_at(ti);
                    let (raw_orig, wide_orig) = decode_one_subchunk_slice_ext(
                        &encoded[off..off + len],
                        &origin,
                        &clipped,
                        &full_strides,
                        &dir.hdr,
                        want_wide,
                    )?;
                    all.push(cast_tile_elements(
                        dir.hdr.dtype,
                        dir.hdr.nodata,
                        dst_spec,
                        ti,
                        &raw_orig,
                        wide_orig.as_deref(),
                    )?);
                }
            }
            Ok(all)
        });
        for (ti, casted) in decoded_tiles?.iter().enumerate() {
            let (origin, clipped) = grid.tile_at(ti);
            scatter_subchunk_raw(
                &mut out,
                out_dt,
                &dir.hdr.shape,
                &full_strides,
                &origin,
                &clipped,
                casted,
            );
        }
    }

    Ok(DecodedArray {
        dtype: out_dt,
        shape: dir.hdr.shape,
        data: out,
    })
}

/// Decode only the N-D bounding box `[box_start[d] .. box_end[d])`, visiting ONLY the intersecting
/// sub-chunks in $O(\text{intersecting tiles})$ via [`parse_chunk_directory`] + [`plan_box_partial_decode`].
pub fn decode_subchunks_box(
    encoded: &[u8],
    box_start: &[usize],
    box_end: &[usize],
    max_elements: usize,
) -> Result<DecodedArray, LpcodecError> {
    let dir = parse_chunk_directory(encoded, usize::MAX)?;
    let plan = plan_box_partial_decode(&dir, box_start, box_end, max_elements)?;
    let slices: Vec<&[u8]> = plan
        .byte_ranges
        .iter()
        .map(|&(off, len)| &encoded[off..off + len])
        .collect();
    gather_box_partial_decode(&dir, &plan, &slices)
}

/// Encode a single streaming C-order sensor frame `frame_data` of shape `[1, frame_tail_shape...]`
/// at leading frame index `frame_idx` (`origin = [frame_idx, 0, ..., 0]`) so `K` consecutive frames
/// (including **dithered** frames sharing deterministic `chunk_key`) can later be concatenated via
/// [`mux_subchunk_frames`] into a `[K, frame_tail_shape...]` Zarr v3 chunk with **zero decompression
/// and zero additional quantization error**.
pub fn encode_subchunk_frame_at_index(
    frame_data: &[u8],
    dtype: Dtype,
    frame_tail_shape: &[usize],
    frame_idx: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, LpcodecError> {
    let dtype = dtype.canonicalize()?;
    if config.subchunk_target_elems == 0 {
        return Err(LpcodecError::InvalidConfig(
            "subchunk_target_elems must be >= 1",
        ));
    }
    validate_nodata_for_dtype(config.nodata, dtype)?;
    validate_scalar_tolerance_and_signed_zero(
        dtype,
        config.tolerance,
        config.preserve_signed_zero,
    )?;
    if frame_tail_shape.len() >= 15 {
        return Err(LpcodecError::InvalidConfig(
            "frame_tail_shape rank must be <= 14",
        ));
    }
    for &d in frame_tail_shape {
        if d > u32::MAX as usize {
            return Err(LpcodecError::InvalidConfig(
                "frame_tail_shape dimension exceeds u32::MAX",
            ));
        }
    }

    let mut frame_shape = Vec::with_capacity(1 + frame_tail_shape.len());
    frame_shape.push(1);
    frame_shape.extend_from_slice(frame_tail_shape);
    let ndim = frame_shape.len();
    if let Some(max_sc) = &config.max_subchunk_shape
        && max_sc.len() != ndim
    {
        return Err(LpcodecError::InvalidConfig("invalid max_subchunk_shape"));
    }
    if let Some(sc) = &config.subchunk_shape
        && sc.as_slice() != frame_shape.as_slice()
    {
        return Err(LpcodecError::InvalidConfig(
            "subchunk_shape on single streaming frame must equal [1, frame_tail_shape...]",
        ));
    }
    if let OrderStrategy::Fixed(ref p) = config.order_strategy {
        p.validate(ndim)?;
    }
    let frame_elems = checked_num_elements(&frame_shape)?;
    let expected_bytes = dtype
        .packed_byte_len(frame_elems)
        .ok_or(LpcodecError::InvalidConfig("frame byte count overflow"))?;
    if frame_data.len() != expected_bytes {
        return Err(LpcodecError::ShapeMismatch {
            expected: expected_bytes,
            actual: frame_data.len(),
        });
    }
    if frame_elems == 0 {
        return Err(LpcodecError::InvalidConfig(
            "encode_subchunk_frame_at_index requires non-empty frame (frame_elems >= 1)",
        ));
    }

    let prelim_lossy_requested = !matches!(
        config.tolerance,
        Tolerance::Lossless | Tolerance::LosslessUnsignedZero
    );
    let frame_cat_dict: Option<ChunkCategoricalDict> = {
        let mask = dtype.width_mask();
        let mut decl = Vec::new();
        for &v in &config.categorical_values {
            if (v & mask) != v {
                return Err(LpcodecError::InvalidConfig(
                    "categorical_values bit pattern exceeds dtype width",
                ));
            }
            if dtype.is_float() && NodataValue::FloatNaN.is_nodata_raw(dtype, v) {
                return Err(LpcodecError::InvalidConfig(
                    "categorical_values cannot contain NaN; use nodata = FloatNaN",
                ));
            }
            if !config.nodata.is_nodata_raw(dtype, v) && !decl.contains(&v) {
                decl.push(v);
            }
        }
        if decl.is_empty() {
            None
        } else {
            Some(ChunkCategoricalDict::from_ordered_symbols(decl, dtype, true)?)
        }
    };

    let resolved_vr = config.valid_range.resolve(dtype)?;
    if !resolved_vr.is_none() {
        let vr_forbids_neg_zero = dtype.is_float() && resolved_vr.min_raw == Some(0);
        let plus_zero_forbidden = config.nodata.is_nodata_raw(dtype, 0)
            || frame_cat_dict.as_ref().is_some_and(|sd| sd.contains(dtype, 0));
        let neg_zero_unclampable = (!prelim_lossy_requested
            && matches!(config.tolerance, Tolerance::Lossless))
            || plus_zero_forbidden;
        for i in 0..frame_elems {
            let r = read_raw_element(frame_data, dtype, i);
            if !config.nodata.is_nodata_raw(dtype, r)
                && !frame_cat_dict.as_ref().is_some_and(|sd| sd.contains(dtype, r))
                && (!input_elem_in_valid_range(dtype, r, resolved_vr)
                    || (vr_forbids_neg_zero
                        && neg_zero_unclampable
                        && (r & dtype.width_mask()) == (1u64 << (dtype.bit_width() - 1))))
            {
                return Err(LpcodecError::InvalidConfig(
                    "valid finite frame element lies outside config.valid_range",
                ));
            }
        }
    }

    let mut lossy_spec = resolve_chunk_lossy_spec_with_threads(
        frame_data,
        dtype,
        &frame_shape,
        config.nodata,
        frame_cat_dict.as_ref(),
        config.tolerance,
        None,
        1,
    )?;
    if matches!(
        config.dither_mode,
        DitherMode::AutoWithRelative | DitherMode::SeededWithRelative(_)
    ) && let Some(ChunkLossySpec::FloatRel {
        keepbits,
        unsigned_zero,
    }) = lossy_spec
    {
        let m = dtype.mantissa_bits();
        if keepbits <= 50 && keepbits + 2 <= m {
            let k_wire = if keepbits == 0 { 2 } else { keepbits + 1 };
            lossy_spec = Some(ChunkLossySpec::FloatRel {
                keepbits: k_wire,
                unsigned_zero,
            });
        } else {
            lossy_spec = None;
        }
    }
    let lossy_enabled = lossy_spec.is_some();
    let chunk_key = if lossy_enabled {
        match config.dither_mode {
            DitherMode::Auto | DitherMode::AutoWithRelative => {
                return Err(LpcodecError::InvalidConfig(
                    "streaming frame encoding requires DitherMode::Seeded(chunk_key) or DitherMode::None so all frames share one chunk_key",
                ));
            }
            other => other.resolve_chunk_key(dtype, config.tolerance, false),
        }
    } else {
        None
    };

    let plan = match &config.order_strategy {
        OrderStrategy::Fixed(p) => {
            p.validate(ndim)?;
            p.clone()
        }
        _ => DimPlan::identity(ndim),
    };
    let virtual_shape = {
        let mut vs = frame_shape.clone();
        vs[0] = frame_idx.checked_add(1).ok_or(LpcodecError::InvalidConfig("frame_idx overflow"))?;
        vs
    };
    let _ = checked_num_elements(&virtual_shape)?;
    let full_strides = compute_strides(&virtual_shape);
    let mut origin = vec![0usize; ndim];
    origin[0] = frame_idx;
    let frame_strides = compute_strides(&frame_shape);
    let zero_orig = vec![0usize; ndim];
    let raw = extract_subchunk_raw(
        frame_data,
        dtype,
        &frame_shape,
        &frame_strides,
        &zero_orig,
        &frame_shape,
    );
    let (tile_bytes, _, _, _) = encode_one_subchunk(
        &raw,
        &origin,
        &frame_shape,
        &virtual_shape,
        &full_strides,
        &plan,
        dtype,
        config,
        chunk_key,
        None,
        lossy_spec.as_ref(),
        frame_cat_dict.as_ref(),
        false,
        resolved_vr,
        None,
        None,
    );

    let allow_lossy_bg = chunk_key.is_none() || config.preserve_zero_in_lossy;
    let lab_ovr = LabResearchOverrides::from_config(config);
    let inner_hdr = write_chunk_header_and_knot(
        dtype,
        &frame_shape,
        &frame_shape,
        &plan,
        config.nodata,
        lab_ovr,
        lossy_enabled,
        lossy_spec.as_ref(),
        chunk_key,
        allow_lossy_bg,
        resolved_vr,
        None,
        frame_cat_dict.as_ref(),
        1,
        DirWidth::U16,
        tile_bytes.len(),
    )?;
    if chunk_key.is_some() && frame_idx > 0 {
        let mut out = Vec::with_capacity(24 + inner_hdr.len() + tile_bytes.len());
        out.extend_from_slice(&STREAMING_FRAME_ENVELOPE_PREFIX);
        out.extend_from_slice(&(frame_idx as u64).to_le_bytes());
        out.extend_from_slice(&inner_hdr);
        out.extend_from_slice(&tile_bytes);
        Ok(out)
    } else {
        let mut out = inner_hdr;
        out.extend_from_slice(&tile_bytes);
        Ok(out)
    }
}

/// Concatenate `K >= 1` pre-encoded single-subchunk `[1, D_1, ..., D_{m-1}]` `LPCodecD` frames
/// into a single `[K, D_1, ..., D_{m-1}]` `LPCodecD` Zarr v3 chunk **without decompressing or
/// re-encoding a single payload bit**.
pub fn mux_subchunk_frames(frames: &[&[u8]]) -> Result<Vec<u8>, LpcodecError> {
    if frames.is_empty() {
        return Err(LpcodecError::InvalidConfig("mux_subchunk_frames requires >= 1 frame"));
    }
    if frames[0].len() >= 16 && frames[0][..16] == STREAMING_FRAME_ENVELOPE_PREFIX {
        return Err(LpcodecError::InvalidHeader(
            "first frame in mux_subchunk_frames must have frame_index == 0",
        ));
    }
    let h0 = parse_chunk_header(frames[0], usize::MAX)?;
    if h0.chunk_is_raw || h0.ndim == 0 || h0.shape[0] != 1 || h0.sc_shape != h0.shape {
        return Err(LpcodecError::InvalidHeader(
            "mux_subchunk_frames requires non-raw [1, ...] single-subchunk frames",
        ));
    }
    if let Some(ref lspec) = h0.lossy_spec {
        match lspec {
            ChunkLossySpec::ExactSlicesInt { axis: 0, .. }
            | ChunkLossySpec::ExactSlicesFloat { axis: 0, .. } => {
                return Err(LpcodecError::InvalidHeader(
                    "cannot mux axis-0 ExactSlices single-frame headers without full axis-0 table",
                ));
            }
            ChunkLossySpec::SmoothKnotInt { axis_modes, .. }
            | ChunkLossySpec::SmoothKnotFloat { axis_modes, .. }
                if axis_modes.first().copied() != Some(AxisKnotMode::Broadcast) =>
            {
                return Err(LpcodecError::InvalidHeader(
                    "cannot mux non-broadcast axis-0 SmoothKnot single-frame headers",
                ));
            }
            _ => {}
        }
    }

    let mut tile_slices: Vec<&[u8]> = Vec::with_capacity(frames.len());
    let mut payload_bytes = 0usize;

    for (fi, &f) in frames.iter().enumerate() {
        let (inner_f, env_idx) =
            if f.len() >= 24 && f[..16] == STREAMING_FRAME_ENVELOPE_PREFIX {
                let idx = u64::from_le_bytes(f[16..24].try_into().unwrap());
                (&f[24..], Some(idx))
            } else {
                (f, None)
            };
        if h0.chunk_key.is_some() {
            if fi == 0 {
                if env_idx.is_some() {
                    return Err(LpcodecError::InvalidHeader(
                        "first frame in mux_subchunk_frames must have frame_index == 0",
                    ));
                }
            } else {
                match env_idx {
                    None => {
                        return Err(LpcodecError::InvalidConfig(
                            "cannot mux multiple standalone dithered chunks encoded at origin 0; use encode_subchunk_frame_at_index(..., frame_idx) or DitherMode::None",
                        ));
                    }
                    Some(idx) if idx != (fi as u64) => {
                        return Err(LpcodecError::InvalidHeader(
                            "dithered frame_index mismatch in mux_subchunk_frames",
                        ));
                    }
                    Some(_) => {}
                }
            }
        } else if env_idx.is_some() {
            return Err(LpcodecError::InvalidHeader(
                "unexpected dithered frame envelope on undithered stream in mux_subchunk_frames",
            ));
        }

        let hf = parse_chunk_header(inner_f, usize::MAX)?;
        if hf.chunk_is_raw
            || hf.dtype != h0.dtype
            || hf.shape != h0.shape
            || hf.sc_shape != h0.sc_shape
            || hf.nodata != h0.nodata
            || hf.lab_ovr != h0.lab_ovr
            || hf.lossy_enabled != h0.lossy_enabled
            || hf.allow_lossy_bg != h0.allow_lossy_bg
            || hf.chunk_int_mult != h0.chunk_int_mult
            || hf.lossy_spec != h0.lossy_spec
            || hf.cat_dict != h0.cat_dict
            || hf.chunk_key != h0.chunk_key
            || hf.valid_range != h0.valid_range
            || hf.plan != h0.plan
        {
            return Err(LpcodecError::InvalidHeader(
                "incompatible frame headers in mux_subchunk_frames",
            ));
        }
        let slice = &inner_f[hf.payload_offset..];
        payload_bytes = payload_bytes
            .checked_add(slice.len())
            .ok_or(LpcodecError::InvalidHeader("mux payload overflow"))?;
        tile_slices.push(slice);
    }

    if frames.len() == 1 {
        return Ok(frames[0].to_vec());
    }

    let mut full_shape = h0.shape.clone();
    full_shape[0] = frames.len();
    let _ = checked_num_elements(&full_shape)?;
    let dir_width = choose_dir_width(tile_slices.iter().map(|s| s.len()));
    let dir_bytes = frames.len() * dir_width.entry_bytes();

    let mut out = write_chunk_header_and_knot(
        h0.dtype,
        &full_shape,
        &h0.sc_shape,
        &h0.plan,
        h0.nodata,
        h0.lab_ovr,
        h0.lossy_enabled,
        h0.lossy_spec.as_ref(),
        h0.chunk_key,
        h0.allow_lossy_bg,
        h0.valid_range,
        h0.chunk_int_mult,
        h0.cat_dict.as_ref(),
        frames.len(),
        dir_width,
        dir_bytes + payload_bytes,
    )?;
    append_tile_directory(
        &mut out,
        frames.len(),
        dir_width,
        tile_slices.iter().map(|s| s.len()),
    );
    for s in &tile_slices {
        out.extend_from_slice(s);
    }
    Ok(out)
}

/// Read the 128-bit `chunk_key` stored in an `LPCodecD` chunk header (`None` for lossless/undithered chunks).
pub fn inspect_chunk_dither_key(encoded: &[u8]) -> Result<Option<[u32; 4]>, LpcodecError> {
    let hdr = parse_chunk_header(encoded, usize::MAX)?;
    Ok(hdr.chunk_key)
}

/// Read the `ValidRange` stored in an `LPCodecD` chunk header (`ValidRange::None` when unbounded).
pub fn inspect_chunk_valid_range(encoded: &[u8]) -> Result<ValidRange, LpcodecError> {
    let hdr = parse_chunk_header(encoded, usize::MAX)?;
    Ok(hdr.valid_range.to_valid_range())
}

/// Inspect any chunk-header `ChunkCategoricalDict` stored in an `LPCodecD` packet.
pub fn inspect_chunk_categorical_dict(
    encoded: &[u8],
) -> Result<Option<ChunkCategoricalDict>, LpcodecError> {
    let hdr = parse_chunk_header(encoded, usize::MAX)?;
    Ok(hdr.cat_dict)
}

/// Re-encode an existing `LPCodecD` chunk under `new_config` (including **arbitrary changes in
/// `subchunk_shape`, `order_strategy`, and `effort`**, and even without re-supplying `tolerance`,
/// `sigma_map`, or `categorical_values`!), replaying the original chunk's 128-bit `chunk_key`,
/// `valid_range`, semantic `ChunkCategoricalDict`, and `ChunkLossySpec` with self-detecting
/// passthrough projection (`r_hat == r0`) so chunk-global `Threefry-4x32-12` coordinates yield
/// **zero additional quantization error**.
pub fn reencode_preserving_dither(
    encoded: &[u8],
    new_config: &EncodeConfig,
    max_elements: usize,
) -> Result<(Vec<u8>, EncodeStats), LpcodecError> {
    if new_config.subchunk_target_elems == 0 {
        return Err(LpcodecError::InvalidConfig(
            "subchunk_target_elems must be >= 1",
        ));
    }
    let orig_hdr = parse_chunk_header(encoded, max_elements)?;
    let dec = decode_array_with_threads(encoded, max_elements, new_config.num_threads)?;
    validate_nodata_for_dtype(new_config.nodata, dec.dtype)?;
    let _ = new_config.valid_range.resolve(dec.dtype)?;
    validate_scalar_tolerance_and_signed_zero(
        dec.dtype,
        new_config.tolerance,
        new_config.preserve_signed_zero,
    )?;
    let mut cfg = new_config.clone();
    if cfg.nodata == NodataValue::None && orig_hdr.nodata != NodataValue::None {
        cfg.nodata = orig_hdr.nodata;
    }
    if let Some(ck) = orig_hdr.chunk_key {
        cfg.dither_mode = DitherMode::SeededWithRelative(ck);
        if orig_hdr.allow_lossy_bg {
            cfg.preserve_zero_in_lossy = true;
        }
    } else if orig_hdr.lossy_enabled {
        cfg.dither_mode = DitherMode::None;
    }
    if cfg.valid_range.is_none() && !orig_hdr.valid_range.is_none() {
        cfg.valid_range = orig_hdr.valid_range.to_valid_range();
    }
    if cfg.categorical_values.is_empty()
        && let Some(ref cd) = orig_hdr.cat_dict
        && cd.is_semantic_protected
    {
        cfg.categorical_values = cd.symbols.clone();
    }
    if let Some(orig_spec) = orig_hdr.lossy_spec {
        encode_array_inner(
            &dec.data,
            dec.dtype,
            &dec.shape,
            &cfg,
            None,
            Some((Some(orig_spec), true, orig_hdr.chunk_key)),
            None,
        )
    } else if orig_hdr.lossy_enabled {
        cfg.tolerance = Tolerance::Lossless;
        encode_array_inner(
            &dec.data,
            dec.dtype,
            &dec.shape,
            &cfg,
            None,
            Some((None, true, orig_hdr.chunk_key)),
            None,
        )
    } else {
        encode_array(&dec.data, dec.dtype, &dec.shape, &cfg)
    }
}

