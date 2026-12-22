use crate::bitstream::{BitReader, BitWriter};
use crate::dtype::{
    Dtype, f64_to_raw_float_rne, int_signed_to_raw, raw_elem_cmp, raw_float_is_finite,
    raw_float_to_f64,
};
use crate::error::LpcodecError;

/// Optional user-specified physical or domain range constraint `[min, max]` enforced on every
/// valid finite reconstructed element in bounded-error lossy (including dithered) modes.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ValidRange {
    /// No additional clamp beyond the native `dtype` representable range.
    #[default]
    None,
    /// Non-negative domain `x_hat >= 0` (`+0.0` on IEEE-754 floats so `-0.0` is never emitted).
    NonNegative,
    /// Strictly positive domain `x_hat > 0` (`>= +min_subnormal` on floats, `>= 1` on integers).
    StrictlyPositive,
    /// One-sided or two-sided real-valued bounds `[min, max]` (`min = Some(0.0)` normalizes to `+0.0`).
    Bounds {
        min: Option<f64>,
        max: Option<f64>,
    },
    /// Exact target-`dtype` raw bit bounds `(min_raw, max_raw)`.
    Raw {
        min_raw: Option<u64>,
        max_raw: Option<u64>,
    },
}

impl ValidRange {
    #[inline]
    pub const fn is_none(self) -> bool {
        matches!(self, Self::None)
    }

    /// Lower-bounded range `[min, +∞)`.
    #[inline]
    pub const fn at_least(min: f64) -> Self {
        Self::Bounds {
            min: Some(min),
            max: None,
        }
    }

    /// Upper-bounded range `(-∞, max]`.
    #[inline]
    pub const fn at_most(max: f64) -> Self {
        Self::Bounds {
            min: None,
            max: Some(max),
        }
    }

    /// Closed bounded interval `[min, max]`.
    #[inline]
    pub const fn between(min: f64, max: f64) -> Self {
        Self::Bounds {
            min: Some(min),
            max: Some(max),
        }
    }

    /// Exact integer bounds `[min, max]` on an integer `dtype` (lossless on full 64-bit `i64`/`u64` bounds).
    pub fn int_bounds(
        min: Option<i128>,
        max: Option<i128>,
        dtype: Dtype,
    ) -> Result<Self, LpcodecError> {
        let dt = dtype.canonicalize()?;
        if dt.is_float() {
            return Err(LpcodecError::InvalidConfig(
                "ValidRange::int_bounds requires an integer dtype",
            ));
        }
        let w = dt.bit_width();
        let (dom_lo, dom_hi): (i128, i128) = if dt.is_unsigned_int() {
            (0, dt.width_mask() as i128)
        } else {
            let half = 1i128 << (w - 1);
            (-half, half - 1)
        };
        if let (Some(lo), Some(hi)) = (min, max)
            && lo > hi
        {
            return Err(LpcodecError::InvalidConfig("valid_range min > max"));
        }
        let min_raw = match min {
            None => None,
            Some(lo) => {
                if lo > dom_hi {
                    return Err(LpcodecError::InvalidConfig(
                        "valid_range min exceeds integer dtype maximum",
                    ));
                }
                let c = lo.max(dom_lo);
                Some(if dt.is_unsigned_int() {
                    c as u64
                } else {
                    int_signed_to_raw(dt, c as i64)
                })
            }
        };
        let max_raw = match max {
            None => None,
            Some(hi) => {
                if hi < dom_lo {
                    return Err(LpcodecError::InvalidConfig(
                        "valid_range max is below integer dtype minimum",
                    ));
                }
                let c = hi.min(dom_hi);
                Some(if dt.is_unsigned_int() {
                    c as u64
                } else {
                    int_signed_to_raw(dt, c as i64)
                })
            }
        };
        if let (Some(lo_r), Some(hi_r)) = (min_raw, max_raw)
            && raw_elem_cmp(dt, lo_r, hi_r).is_gt()
        {
            return Err(LpcodecError::InvalidConfig("valid_range min > max"));
        }
        Ok(Self::Raw { min_raw, max_raw })
    }

    /// Resolve user `ValidRange` into canonical, validated `dtype` raw bit bounds (`FPU`-free on decode).
    pub fn resolve(self, dtype: Dtype) -> Result<ResolvedValidRange, LpcodecError> {
        let dt = dtype.canonicalize()?;
        match self {
            Self::None => Ok(ResolvedValidRange::default()),
            Self::NonNegative => Ok(ResolvedValidRange {
                min_raw: Some(0),
                max_raw: None,
            }),
            Self::StrictlyPositive => {
                if dt == Dtype::I1 {
                    return Err(LpcodecError::InvalidConfig(
                        "int1 (-1..=0) cannot represent strictly positive values",
                    ));
                }
                Ok(ResolvedValidRange {
                    min_raw: Some(1),
                    max_raw: None,
                })
            }
            Self::Raw { min_raw, max_raw } => {
                if min_raw.is_none() && max_raw.is_none() {
                    return Err(LpcodecError::InvalidConfig(
                        "valid_range Raw requires at least one of min_raw or max_raw",
                    ));
                }
                let wm = dt.width_mask();
                let lo_norm = match min_raw {
                    None => None,
                    Some(r) => {
                        if (r & wm) != r {
                            return Err(LpcodecError::InvalidConfig(
                                "raw valid_range min exceeds dtype width",
                            ));
                        }
                        if dt.is_float() && !raw_float_is_finite(dt, r) {
                            return Err(LpcodecError::InvalidConfig(
                                "non-finite raw valid_range min",
                            ));
                        }
                        Some(r)
                    }
                };
                let hi_norm = match max_raw {
                    None => None,
                    Some(r) => {
                        if (r & wm) != r {
                            return Err(LpcodecError::InvalidConfig(
                                "raw valid_range max exceeds dtype width",
                            ));
                        }
                        if dt.is_float() && !raw_float_is_finite(dt, r) {
                            return Err(LpcodecError::InvalidConfig(
                                "non-finite raw valid_range max",
                            ));
                        }
                        Some(r)
                    }
                };
                if let (Some(lo), Some(hi)) = (lo_norm, hi_norm)
                    && raw_elem_cmp(dt, lo, hi).is_gt()
                {
                    return Err(LpcodecError::InvalidConfig("raw valid_range min > max"));
                }
                Ok(ResolvedValidRange {
                    min_raw: lo_norm,
                    max_raw: hi_norm,
                })
            }
            Self::Bounds { min, max } => {
                if let Some(lo) = min
                    && !lo.is_finite()
                {
                    return Err(LpcodecError::InvalidConfig(
                        "valid_range min must be finite",
                    ));
                }
                if let Some(hi) = max
                    && !hi.is_finite()
                {
                    return Err(LpcodecError::InvalidConfig(
                        "valid_range max must be finite",
                    ));
                }
                if let (Some(lo), Some(hi)) = (min, max)
                    && lo > hi
                {
                    return Err(LpcodecError::InvalidConfig("valid_range min > max"));
                }
                if min.is_none() && max.is_none() {
                    return Err(LpcodecError::InvalidConfig(
                        "valid_range Bounds requires at least one of min or max",
                    ));
                }

                if dt.is_float() {
                    let min_raw = match min {
                        None => None,
                        Some(lo) => Some(float_bound_ceil_raw(dt, lo)?),
                    };
                    let max_raw = match max {
                        None => None,
                        Some(hi) => Some(float_bound_floor_raw(dt, hi)?),
                    };
                    if let (Some(lo_r), Some(hi_r)) = (min_raw, max_raw)
                        && raw_elem_cmp(dt, lo_r, hi_r).is_gt()
                    {
                        return Err(LpcodecError::InvalidConfig(
                            "no representable float value lies inside valid_range",
                        ));
                    }
                    Ok(ResolvedValidRange { min_raw, max_raw })
                } else {
                    let w = dt.bit_width();
                    let (dom_lo, dom_hi): (i128, i128) = if dt.is_unsigned_int() {
                        (0, dt.width_mask() as i128)
                    } else {
                        let half = 1i128 << (w - 1);
                        (-half, half - 1)
                    };
                    // `dom_lo` is `0` or `-2^(w-1)` and `dom_hi + 1` is `2^w` or `2^(w-1)` —
                    // BOTH are exact powers of two in IEEE-754 `f64` with zero rounding!
                    let dom_lo_f64 = dom_lo as f64;
                    let dom_hi_plus_1_f64 = ((dom_hi as u128) + 1) as f64;
                    let min_i = match min {
                        None => None,
                        Some(lo) => {
                            let c = lo.ceil();
                            if c >= dom_hi_plus_1_f64 {
                                return Err(LpcodecError::InvalidConfig(
                                    "valid_range min exceeds integer dtype maximum",
                                ));
                            }
                            Some(if c <= dom_lo_f64 {
                                dom_lo
                            } else {
                                (c as i128).clamp(dom_lo, dom_hi)
                            })
                        }
                    };
                    let max_i = match max {
                        None => None,
                        Some(hi) => {
                            let f = hi.floor();
                            if f < dom_lo_f64 {
                                return Err(LpcodecError::InvalidConfig(
                                    "valid_range max is below integer dtype minimum",
                                ));
                            }
                            Some(if f >= dom_hi_plus_1_f64 {
                                dom_hi
                            } else {
                                (f as i128).clamp(dom_lo, dom_hi)
                            })
                        }
                    };
                    if let (Some(lo_i), Some(hi_i)) = (min_i, max_i)
                        && lo_i > hi_i
                    {
                        return Err(LpcodecError::InvalidConfig(
                            "no integer lies inside valid_range",
                        ));
                    }
                    let to_raw = |v: i128| -> u64 {
                        if dt.is_unsigned_int() {
                            v as u64
                        } else {
                            int_signed_to_raw(dt, v as i64)
                        }
                    };
                    Ok(ResolvedValidRange {
                        min_raw: min_i.map(to_raw),
                        max_raw: max_i.map(to_raw),
                    })
                }
            }
        }
    }
}

#[inline]
fn max_finite_pos_float_raw(dtype: Dtype) -> u64 {
    let eb = dtype.exp_bits();
    let mb = dtype.mantissa_bits();
    (((1u64 << eb) - 2) << mb) | ((1u64 << mb) - 1)
}

#[inline]
fn next_up_finite_float_raw(dtype: Dtype, raw: u64) -> Option<u64> {
    let w = dtype.bit_width();
    let sign_bit = 1u64 << (w - 1);
    let max_pos = max_finite_pos_float_raw(dtype);
    let rc = raw & dtype.width_mask();
    if rc == max_pos {
        return None;
    }
    if rc == sign_bit || rc == 0 {
        return Some(1);
    }
    if (rc & sign_bit) == 0 {
        Some(rc + 1)
    } else if rc == (sign_bit | 1) {
        Some(0)
    } else {
        Some(rc - 1)
    }
}

#[inline]
fn next_down_finite_float_raw(dtype: Dtype, raw: u64) -> Option<u64> {
    let w = dtype.bit_width();
    let sign_bit = 1u64 << (w - 1);
    let max_neg = sign_bit | max_finite_pos_float_raw(dtype);
    let rc = raw & dtype.width_mask();
    if rc == max_neg {
        return None;
    }
    if rc == 0 || rc == sign_bit {
        return Some(sign_bit | 1);
    }
    if (rc & sign_bit) == 0 {
        if rc == 1 {
            Some(0)
        } else {
            Some(rc - 1)
        }
    } else {
        Some(rc + 1)
    }
}

fn float_bound_ceil_raw(dtype: Dtype, lo: f64) -> Result<u64, LpcodecError> {
    if lo == 0.0 {
        return Ok(0);
    }
    let w = dtype.bit_width();
    let sign_bit = 1u64 << (w - 1);
    let max_pos = max_finite_pos_float_raw(dtype);
    let max_val = raw_float_to_f64(dtype, max_pos);
    if lo > max_val {
        return Err(LpcodecError::InvalidConfig(
            "valid_range min exceeds float dtype MAX_FINITE",
        ));
    }
    if lo <= -max_val {
        return Ok(sign_bit | max_pos);
    }
    let mut r = f64_to_raw_float_rne(dtype, lo) & dtype.width_mask();
    if !raw_float_is_finite(dtype, r) {
        r = if lo > 0.0 {
            max_pos
        } else {
            sign_bit | max_pos
        };
    }
    if (r & (sign_bit - 1)) == 0 {
        r = 0;
    }
    if raw_float_to_f64(dtype, r) < lo {
        r = next_up_finite_float_raw(dtype, r).ok_or(LpcodecError::InvalidConfig(
            "valid_range min exceeds float dtype MAX_FINITE",
        ))?;
    }
    Ok(r)
}

fn float_bound_floor_raw(dtype: Dtype, hi: f64) -> Result<u64, LpcodecError> {
    let w = dtype.bit_width();
    let sign_bit = 1u64 << (w - 1);
    if hi == 0.0 {
        return Ok(0);
    }
    let max_pos = max_finite_pos_float_raw(dtype);
    let max_val = raw_float_to_f64(dtype, max_pos);
    if hi < -max_val {
        return Err(LpcodecError::InvalidConfig(
            "valid_range max is below float dtype -MAX_FINITE",
        ));
    }
    if hi >= max_val {
        return Ok(max_pos);
    }
    let mut r = f64_to_raw_float_rne(dtype, hi) & dtype.width_mask();
    if !raw_float_is_finite(dtype, r) {
        r = if hi > 0.0 {
            max_pos
        } else {
            sign_bit | max_pos
        };
    }
    if (r & (sign_bit - 1)) == 0 && !hi.is_sign_negative() {
        r = 0;
    }
    if raw_float_to_f64(dtype, r) > hi {
        r = next_down_finite_float_raw(dtype, r).ok_or(LpcodecError::InvalidConfig(
            "valid_range max is below float dtype -MAX_FINITE",
        ))?;
    }
    Ok(r)
}

/// Canonical validated raw bit bounds `(min_raw, max_raw)` stored in `LPCodecD` lossy chunk headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ResolvedValidRange {
    pub min_raw: Option<u64>,
    pub max_raw: Option<u64>,
}

impl ResolvedValidRange {
    #[inline]
    pub const fn is_none(self) -> bool {
        self.min_raw.is_none() && self.max_raw.is_none()
    }

    #[inline]
    pub const fn to_valid_range(self) -> ValidRange {
        if self.is_none() {
            ValidRange::None
        } else {
            ValidRange::Raw {
                min_raw: self.min_raw,
                max_raw: self.max_raw,
            }
        }
    }

    pub fn write(self, writer: &mut BitWriter, dtype: Dtype) {
        if self.is_none() {
            writer.write_bit(false);
            return;
        }
        writer.write_bit(true);
        let mask = (self.min_raw.is_some() as u64) | ((self.max_raw.is_some() as u64) << 1);
        writer.write_bits(mask, 2);
        let w = dtype.bit_width();
        if let Some(lo) = self.min_raw {
            writer.write_bits(lo & dtype.width_mask(), w);
        }
        if let Some(hi) = self.max_raw {
            writer.write_bits(hi & dtype.width_mask(), w);
        }
    }

    pub fn read(reader: &mut BitReader<'_>, dtype: Dtype) -> Result<Self, LpcodecError> {
        if !reader.read_bit()? {
            return Ok(Self::default());
        }
        let mask = reader.read_bits(2)?;
        if mask == 0 {
            return Err(LpcodecError::InvalidHeader("zero valid_range bounds mask"));
        }
        let w = dtype.bit_width();
        let min_raw = if (mask & 1) != 0 {
            let lo = reader.read_bits(w)? & dtype.width_mask();
            if dtype.is_float() && !raw_float_is_finite(dtype, lo) {
                return Err(LpcodecError::InvalidHeader("non-finite valid_range min"));
            }
            Some(lo)
        } else {
            None
        };
        let max_raw = if (mask & 2) != 0 {
            let hi = reader.read_bits(w)? & dtype.width_mask();
            if dtype.is_float() && !raw_float_is_finite(dtype, hi) {
                return Err(LpcodecError::InvalidHeader("non-finite valid_range max"));
            }
            Some(hi)
        } else {
            None
        };
        if let (Some(lo), Some(hi)) = (min_raw, max_raw)
            && raw_elem_cmp(dtype, lo, hi).is_gt()
        {
            return Err(LpcodecError::InvalidHeader("valid_range min > max"));
        }
        Ok(Self { min_raw, max_raw })
    }
}

/// Pure-integer `FPU`-free clamp of a valid finite `dtype` element `raw` into `range`.
/// Non-finite IEEE 754 values (`±Inf`, `NaN`) pass through unchanged.
#[inline]
pub fn clamp_raw_to_valid_range(dtype: Dtype, raw: u64, range: ResolvedValidRange) -> u64 {
    let mut cur = raw & dtype.width_mask();
    if range.is_none() || (dtype.is_float() && !raw_float_is_finite(dtype, cur)) {
        return cur;
    }
    if let Some(lo) = range.min_raw
        && raw_elem_cmp(dtype, cur, lo).is_lt()
    {
        cur = lo;
    }
    if let Some(hi) = range.max_raw
        && raw_elem_cmp(dtype, cur, hi).is_gt()
    {
        cur = hi;
    }
    cur
}

/// Check whether width-masked `raw` lies inside `range` (rejecting non-finite floats and `-0.0`
/// when `range.min_raw == Some(+0.0)`), matching `raw_within_valid_range_rev0` bit-for-bit.
#[inline]
pub fn raw_within_valid_range(dtype: Dtype, raw: u64, range: ResolvedValidRange) -> bool {
    let rc = raw & dtype.width_mask();
    if dtype.is_float() && !raw_float_is_finite(dtype, rc) {
        return false;
    }
    if range.is_none() {
        return true;
    }
    if let Some(lo) = range.min_raw
        && raw_elem_cmp(dtype, rc, lo).is_lt()
    {
        return false;
    }
    if let Some(hi) = range.max_raw
        && raw_elem_cmp(dtype, rc, hi).is_gt()
    {
        return false;
    }
    true
}

/// Step 1 representable finite unit upward (`+1` on integers, `+1 ULP` in real value on floats,
/// stepping `±0.0 -> +min_subnormal` and `-min_subnormal -> +0.0` so `-0.0` is never emitted).
#[inline]
pub fn raw_step_next_up(dtype: Dtype, raw: u64) -> Option<u64> {
    let wm = dtype.width_mask();
    let rc = raw & wm;
    if dtype.is_float() {
        let (sign_bit, mag_mask, inf_bits): (u64, u64, u64) = match dtype {
            Dtype::F16 => (0x8000, 0x7FFF, 0x7C00),
            Dtype::BF16 => (0x8000, 0x7FFF, 0x7F80),
            Dtype::F32 => (0x8000_0000, 0x7FFF_FFFF, 0x7F80_0000),
            _ => (0x8000_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF, 0x7FF0_0000_0000_0000),
        };
        let mag = rc & mag_mask;
        let neg = (rc & sign_bit) != 0;
        if mag >= inf_bits {
            None
        } else if !neg {
            (mag < inf_bits - 1).then_some((mag + 1) & wm)
        } else if mag == 0 {
            Some(1)
        } else if mag == 1 {
            Some(0)
        } else {
            Some((sign_bit | (mag - 1)) & wm)
        }
    } else if dtype.is_unsigned_int() {
        (rc < wm).then_some((rc + 1) & wm)
    } else {
        let w = dtype.bit_width();
        let max_pos = (1u64 << (w - 1)) - 1;
        (rc != max_pos).then_some(rc.wrapping_add(1) & wm)
    }
}

/// Step 1 representable finite unit downward (`-1` on integers, `-1 ULP` in real value on floats,
/// stepping `±0.0 -> -min_subnormal` and `+min_subnormal -> +0.0`).
#[inline]
pub fn raw_step_next_down(dtype: Dtype, raw: u64) -> Option<u64> {
    let wm = dtype.width_mask();
    let rc = raw & wm;
    if dtype.is_float() {
        let (sign_bit, mag_mask, inf_bits): (u64, u64, u64) = match dtype {
            Dtype::F16 => (0x8000, 0x7FFF, 0x7C00),
            Dtype::BF16 => (0x8000, 0x7FFF, 0x7F80),
            Dtype::F32 => (0x8000_0000, 0x7FFF_FFFF, 0x7F80_0000),
            _ => (0x8000_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF, 0x7FF0_0000_0000_0000),
        };
        let mag = rc & mag_mask;
        let neg = (rc & sign_bit) != 0;
        if mag >= inf_bits {
            None
        } else if neg {
            (mag < inf_bits - 1).then_some((sign_bit | (mag + 1)) & wm)
        } else if mag == 0 {
            Some((sign_bit | 1) & wm)
        } else if mag == 1 {
            Some(0)
        } else {
            Some((mag - 1) & wm)
        }
    } else if dtype.is_unsigned_int() {
        (rc > 0).then_some((rc - 1) & wm)
    } else {
        let w = dtype.bit_width();
        let min_neg = 1u64 << (w - 1);
        (rc != min_neg).then_some(rc.wrapping_sub(1) & wm)
    }
}

/// Check whether a valid finite input element `raw` lies inside `range` (treating IEEE-754 `-0.0`
/// as mathematically equal to `+0.0` when `0.0` lies in `range`).
#[inline]
pub fn input_elem_in_valid_range(dtype: Dtype, raw: u64, range: ResolvedValidRange) -> bool {
    if range.is_none() {
        return true;
    }
    let mut rc = raw & dtype.width_mask();
    if dtype.is_float() {
        if !raw_float_is_finite(dtype, rc) {
            return true;
        }
        // Treat `-0.0` input as equal to `0.0` when checking mathematical input validity against `lo == +0.0`.
        if canonicalize_float_zero_raw(dtype, rc) == 0 && range.min_raw == Some(0) {
            rc = 0;
        }
    }
    if let Some(lo) = range.min_raw
        && raw_elem_cmp(dtype, rc, lo).is_lt()
    {
        return false;
    }
    if let Some(hi) = range.max_raw
        && raw_elem_cmp(dtype, rc, hi).is_gt()
    {
        return false;
    }
    true
}

/// Policy when a valid finite data element has a non-finite (`NaN`/`±Inf`) or non-positive
/// (`<= 0.0`) entry in `max_error_map` or `noise_sigma_map`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InvalidMapEntryPolicy {
    /// Return `Err(LpcodecError::InvalidConfig(...))` so accidental unit/sign bugs fail fast.
    #[default]
    Error,
    /// Preserve valid finite pixels whose map entry is `NaN`, `±Inf`, or `<= 0.0` losslessly
    /// via `LPCodecD`'s decoupled finite-outlier passthrough (`pt_words`) without forcing the
    /// surrounding sub-chunk lossless.
    Lossless,
}

/// Pointwise accuracy specification for lossless and bounded-error lossy compression.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tolerance {
    /// Bit-for-bit lossless reconstruction (including `-0.0` and non-canonical `NaN` payloads).
    Lossless,
    /// Lossless on all non-zero values, canonicalizing `-0.0` to `+0.0` on float arrays.
    LosslessUnsignedZero,
    /// Pointwise absolute error bound `|x_hat - x| <= max_error` on every valid finite sample.
    Absolute { max_error: f64 },
    /// Pointwise relative error bound (`keepbits` IEEE 754 significand bits retained;
    /// `|x_hat - x| <= 2^{-(keepbits + 1)} * |x|` on normal floats), preserving `±0.0` signs.
    Relative { keepbits: u32 },
    /// Same as `Relative`, canonicalizing `-0.0` to `+0.0`.
    RelativeUnsignedZero { keepbits: u32 },
    /// Seam-free read-plus-shot-noise companded bound:
    /// `|x_hat - x| <= max(max_abs_error, 2^{-(keepbits + 1)} * |x|)` on every valid finite sample.
    AbsAndRel { max_abs_error: f64, keepbits: u32 },
}

impl Default for Tolerance {
    #[inline]
    fn default() -> Self {
        Self::Lossless
    }
}

/// Exact 1-ULP IEEE-754 `f64` ceilings `ceil_f64(10 * log10(1 + 2^(-p - 1)))` for `p in 0..=52`.
#[inline]
pub const fn rel_db_ceil_f64_bits(p: u32) -> u64 {
    match p {
        0 => 0x3FFC2CB2AE38E5FC,
        1 => 0x3FEF02DE46A7DA10,
        2 => 0x3FE05E6A25C635F3,
        3 => 0x3FD0D9BBBAE08FCA,
        4 => 0x3FC11B1A592EC2BB,
        5 => 0x3FB13CCA271E02AA,
        6 => 0x3FA14DE4C7553438,
        7 => 0x3F9156831CD1AD66,
        8 => 0x3F815AD6940B52F3,
        9 => 0x3F715D01642F915C,
        10 => 0x3F615E171190E133,
        11 => 0x3F515EA1F99B043D,
        12 => 0x3F415EE771F72AAD,
        13 => 0x3F315F0A2F3B19E8,
        14 => 0x3F215F1B8E228B60,
        15 => 0x3F115F243DA7A2ED,
        16 => 0x3F015F28956E8674,
        17 => 0x3EF15F2AC1530E29,
        18 => 0x3EE15F2BD745977F,
        19 => 0x3ED15F2C623EED8A,
        20 => 0x3EC15F2CA7BB9CE7,
        21 => 0x3EB15F2CCA79F5AC,
        22 => 0x3EA15F2CDBD92253,
        23 => 0x3E915F2CE488B8B9,
        24 => 0x3E815F2CE8E083F0,
        25 => 0x3E715F2CEB0C698C,
        26 => 0x3E615F2CEC225C5B,
        27 => 0x3E515F2CECAD55C2,
        28 => 0x3E415F2CECF2D276,
        29 => 0x3E315F2CED1590D0,
        30 => 0x3E215F2CED26EFFC,
        31 => 0x3E115F2CED2F9F93,
        32 => 0x3E015F2CED33F75E,
        33 => 0x3DF15F2CED362344,
        34 => 0x3DE15F2CED373937,
        35 => 0x3DD15F2CED37C430,
        36 => 0x3DC15F2CED3809AD,
        37 => 0x3DB15F2CED382C6B,
        38 => 0x3DA15F2CED383DCA,
        39 => 0x3D915F2CED38467A,
        40 => 0x3D815F2CED384AD2,
        41 => 0x3D715F2CED384CFD,
        42 => 0x3D615F2CED384E13,
        43 => 0x3D515F2CED384E9E,
        44 => 0x3D415F2CED384EE4,
        45 => 0x3D315F2CED384F07,
        46 => 0x3D215F2CED384F18,
        47 => 0x3D115F2CED384F21,
        48 => 0x3D015F2CED384F25,
        49 => 0x3CF15F2CED384F27,
        50 => 0x3CE15F2CED384F28,
        51 => 0x3CD15F2CED384F29,
        _ => 0x3CC15F2CED384F29,
    }
}

#[inline]
fn normalize_pos_f64_bits(abs_b: u64) -> (u64, u32, u32) {
    let exp = (abs_b >> 52) & 0x7FF;
    let mant = abs_b & 0x000F_FFFF_FFFF_FFFF;
    if exp == 0 {
        let la = mant.leading_zeros() - 11;
        (mant << la, 0, la)
    } else {
        (0x0010_0000_0000_0000 | mant, (exp - 1) as u32, 0)
    }
}

#[inline]
fn pack_f64_floor_dyadic(sig53: u64, plus_exp: u32, minus_exp: u32) -> u64 {
    if plus_exp >= minus_exp + 2046 {
        0x7FEF_FFFF_FFFF_FFFF
    } else if plus_exp >= minus_exp {
        let e = plus_exp - minus_exp;
        let exp_raw = (e + 1) as u64;
        (exp_raw << 52) | (sig53 & 0x000F_FFFF_FFFF_FFFF)
    } else if minus_exp - plus_exp <= 52 {
        sig53 >> (minus_exp - plus_exp)
    } else {
        0
    }
}

#[inline]
fn f64_div_floor_nonneg(p_abs: u64, s_abs: u64) -> u64 {
    if p_abs == 0 {
        return 0;
    }
    let (na, sh_a, la) = normalize_pos_f64_bits(p_abs);
    let (nb, sh_b, lb) = normalize_pos_f64_bits(s_abs);
    let q = ((na as u128) << 53) / (nb as u128);
    if q >= 0x0020_0000_0000_0000 {
        pack_f64_floor_dyadic((q >> 1) as u64, sh_a + lb + 1022, sh_b + la)
    } else {
        pack_f64_floor_dyadic(q as u64, sh_a + lb + 1021, sh_b + la)
    }
}

#[inline]
fn f64_mul_floor_nonneg(a_abs: u64, b_abs: u64) -> u64 {
    if a_abs == 0 || b_abs == 0 {
        return 0;
    }
    let (na, sh_a, la) = normalize_pos_f64_bits(a_abs);
    let (nb, sh_b, lb) = normalize_pos_f64_bits(b_abs);
    let prod = (na as u128) * (nb as u128);
    if prod >= 0x200_0000_0000_0000_0000_0000_0000u128 {
        pack_f64_floor_dyadic((prod >> 53) as u64, sh_a + sh_b + 1, la + lb + 1022)
    } else {
        pack_f64_floor_dyadic((prod >> 52) as u64, sh_a + sh_b, la + lb + 1022)
    }
}

#[inline]
fn f64_half_mul_floor_nonneg(a_abs: u64, b_abs: u64) -> u64 {
    if a_abs == 0 || b_abs == 0 {
        return 0;
    }
    let (na, sh_a, la) = normalize_pos_f64_bits(a_abs);
    let (nb, sh_b, lb) = normalize_pos_f64_bits(b_abs);
    let prod = (na as u128) * (nb as u128);
    if prod >= 0x200_0000_0000_0000_0000_0000_0000u128 {
        pack_f64_floor_dyadic((prod >> 53) as u64, sh_a + sh_b, la + lb + 1022)
    } else {
        pack_f64_floor_dyadic((prod >> 52) as u64, sh_a + sh_b, la + lb + 1023)
    }
}

impl Tolerance {
    #[inline]
    pub const fn is_lossless(self) -> bool {
        matches!(self, Self::Lossless | Self::LosslessUnsignedZero)
    }

    /// Calibrate an additive absolute error bound from standard error `sigma` and quantization
    /// step ratio `step_over_sigma = Δ / σ` (`max_error = floor_f64(0.5 * step_over_sigma * sigma)`,
    /// 100% FPU-free; negative, `NaN`, or infinite arguments return an invalid `Absolute` rejected by `encode_array`).
    #[inline]
    pub fn from_noise_sigma(sigma: f64, step_over_sigma: f64) -> Self {
        let sb = sigma.to_bits();
        let rb = step_over_sigma.to_bits();
        let s_abs = sb & 0x7FFF_FFFF_FFFF_FFFF;
        let s_neg = (sb >> 63) != 0;
        let r_abs = rb & 0x7FFF_FFFF_FFFF_FFFF;
        let r_neg = (rb >> 63) != 0;
        if s_abs >= 0x7FF0_0000_0000_0000
            || (s_neg && s_abs != 0)
            || r_abs >= 0x7FF0_0000_0000_0000
            || (r_neg && r_abs != 0)
        {
            return Self::Absolute {
                max_error: f64::from_bits(0x7FF8_0000_0000_0000),
            };
        }
        Self::Absolute {
            max_error: f64::from_bits(f64_half_mul_floor_nonneg(s_abs, r_abs)),
        }
    }

    /// Convert a physical error bound `phys_max_error` into raw stored units for CF `scale_factor`
    /// (`physical = stored * scale_factor + add_offset`), downward-rounded FPU-free (`floor_f64(phys / |scale_factor|)`).
    #[inline]
    pub fn from_cf_physical_error(phys_max_error: f64, scale_factor: f64) -> Self {
        let pb = phys_max_error.to_bits();
        let sb = scale_factor.to_bits();
        let p_abs = pb & 0x7FFF_FFFF_FFFF_FFFF;
        let p_neg = (pb >> 63) != 0;
        let s_abs = sb & 0x7FFF_FFFF_FFFF_FFFF;
        if p_abs >= 0x7FF0_0000_0000_0000
            || (p_neg && p_abs != 0)
            || s_abs == 0
            || s_abs > 0x7FF0_0000_0000_0000
        {
            return Self::Absolute {
                max_error: f64::from_bits(0x7FF8_0000_0000_0000),
            };
        }
        if s_abs == 0x7FF0_0000_0000_0000 {
            return Self::Absolute { max_error: 0.0 };
        }
        Self::Absolute {
            max_error: f64::from_bits(f64_div_floor_nonneg(p_abs, s_abs)),
        }
    }

    /// Convert a physical error bound into stored units for Zarr `scale_offset` (`numcodecs.fixedscaleoffset`),
    /// where `stored = (physical - offset) * scale` (reciprocal of CF `scale_factor`), downward-rounded FPU-free
    /// (`floor_f64(phys_max_error * |scale|)`).
    #[inline]
    pub fn from_scale_offset_error(phys_max_error: f64, scale: f64) -> Self {
        let pb = phys_max_error.to_bits();
        let sb = scale.to_bits();
        let p_abs = pb & 0x7FFF_FFFF_FFFF_FFFF;
        let p_neg = (pb >> 63) != 0;
        let s_abs = sb & 0x7FFF_FFFF_FFFF_FFFF;
        if p_abs >= 0x7FF0_0000_0000_0000
            || (p_neg && p_abs != 0)
            || s_abs == 0
            || s_abs >= 0x7FF0_0000_0000_0000
        {
            return Self::Absolute {
                max_error: f64::from_bits(0x7FF8_0000_0000_0000),
            };
        }
        Self::Absolute {
            max_error: f64::from_bits(f64_mul_floor_nonneg(p_abs, s_abs)),
        }
    }

    /// Construct the coarsest `Relative { keepbits }` guaranteeing `1 / (2^{keepbits + 1} + 1) <= max_rel_error`
    /// via exact dyadic `u128` comparison (zero FPU, zero `log2` rounding inaccuracy).
    #[inline]
    pub fn relative_max_error(max_rel_error: f64) -> Self {
        let bits = max_rel_error.to_bits();
        let abs_b = bits & 0x7FFF_FFFF_FFFF_FFFF;
        let neg = (bits >> 63) != 0;
        if neg || abs_b == 0 || abs_b >= 0x7FF0_0000_0000_0000 {
            return Self::Lossless;
        }
        let exp = ((bits >> 52) & 0x7FF) as u32;
        let mant = bits & 0x000F_FFFF_FFFF_FFFF;
        let (sig, sh): (u128, u32) = if exp == 0 {
            (mant as u128, 0)
        } else {
            (((1u64 << 52) | mant) as u128, exp - 1)
        };
        if sh >= 1074 {
            return Self::Relative { keepbits: 0 };
        }
        let need = 1074 - sh;
        if need >= 128 {
            return Self::Lossless;
        }
        let lhs = 1u128 << need;
        for p in 0u32..=52 {
            let denom = (1u128 << (p + 1)) + 1;
            if sig * denom >= lhs {
                return Self::Relative { keepbits: p };
            }
        }
        Self::Lossless
    }

    /// Construct `Relative { keepbits }` from a symmetric decibel error bound `max_db_error > 0`
    /// (`|10 * log10(x_hat / x)| <= max_db_error`) using the exact 1-ULP ceiling table `rel_db_ceil_f64_bits`.
    #[inline]
    pub fn relative_db(max_db_error: f64) -> Self {
        let bits = max_db_error.to_bits();
        let abs_b = bits & 0x7FFF_FFFF_FFFF_FFFF;
        let neg = (bits >> 63) != 0;
        if neg || abs_b == 0 || abs_b >= 0x7FF0_0000_0000_0000 {
            return Self::Lossless;
        }
        for p in 0u32..=52 {
            if rel_db_ceil_f64_bits(p) <= bits {
                return Self::Relative { keepbits: p };
            }
        }
        Self::Lossless
    }

    /// Return the active mantissa `keepbits` (`Some(0..M)` when `< M` mantissa bits of `dtype`
    /// are retained, or `None` when lossless / non-float / `Absolute` or `keepbits >= M`).
    #[inline]
    pub const fn resolved_keepbits(&self, dtype: Dtype) -> Option<u32> {
        if !dtype.is_float() {
            return None;
        }
        let m = dtype.mantissa_bits();
        match *self {
            Self::Relative { keepbits } | Self::RelativeUnsignedZero { keepbits } => {
                if keepbits < m {
                    Some(keepbits)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Construct a seam-free read-plus-shot-noise tolerance `max(0.5 * step_over_sigma * read_sigma, rel_err * |x|)`.
    pub fn shot_noise(read_sigma: f64, max_rel_error: f64, step_over_sigma: f64) -> Self {
        let abs_part = Self::from_noise_sigma(read_sigma, step_over_sigma);
        let rel_part = Self::relative_max_error(max_rel_error);
        match (abs_part, rel_part) {
            (Self::Absolute { max_error }, Self::Relative { keepbits }) => Self::AbsAndRel {
                max_abs_error: max_error,
                keepbits,
            },
            (Self::Absolute { max_error }, _) => Self::Absolute { max_error },
            (_, Self::Relative { keepbits }) => Self::Relative { keepbits },
            _ => Self::Lossless,
        }
    }

    /// Effective worst-case RNE relative error bound `1 / (2^{keepbits + 1} + 1)` for `Relative*` tolerances on `dtype`.
    pub fn effective_max_rel_error(&self, dtype: Dtype) -> Option<f64> {
        if !dtype.is_float() {
            return None;
        }
        let m = dtype.mantissa_bits();
        match *self {
            Self::Relative { keepbits } | Self::RelativeUnsignedZero { keepbits } => {
                if keepbits >= m {
                    Some(0.0)
                } else {
                    Some(1.0 / (2.0_f64.powi((keepbits as i32) + 1) + 1.0))
                }
            }
            _ => None,
        }
    }
}

/// Odd integer step `step = 2 * floor(max_error) + 1 >= 3` guaranteeing `step / 2 <= max_error`,
/// or `1` when `max_error < 1.0` (lossless on integer lattices).
#[inline]
pub fn int_odd_step_for_max_error(max_error: f64, dtype: Dtype) -> u64 {
    if dtype.is_float() || !max_error.is_finite() || max_error < 1.0 {
        return 1;
    }
    let wm = dtype.width_mask();
    let max_k = (wm - 1) / 2;
    let k = if max_error >= max_k as f64 {
        max_k
    } else {
        max_error.floor() as u64
    };
    if k == 0 {
        1
    } else {
        (2 * k + 1).min(wm)
    }
}

/// Canonicalize `-0.0` to `+0.0` for float raw bit patterns while leaving all non-zero/NaN bits intact.
#[inline]
pub const fn canonicalize_float_zero_raw(dtype: Dtype, raw: u64) -> u64 {
    if !dtype.is_float() {
        return raw;
    }
    let w = dtype.bit_width();
    let mag_mask = (1u64 << (w - 1)) - 1;
    if (raw & mag_mask) == 0 {
        0
    } else {
        raw & dtype.width_mask()
    }
}

/// Check whether a reconstructed float bit pattern `r_hat` satisfies `|x_hat - x| <= max_error`
/// against finite input `r_orig`.
#[inline]
pub fn float_abs_elem_within_bound(dtype: Dtype, r_orig: u64, r_hat: u64, max_error: f64) -> bool {
    if !raw_float_is_finite(dtype, r_orig) {
        return r_orig == r_hat;
    }
    if !raw_float_is_finite(dtype, r_hat) {
        return false;
    }
    let v0 = raw_float_to_f64(dtype, r_orig);
    let v1 = raw_float_to_f64(dtype, r_hat);
    (v1 - v0).abs() <= max_error
}
