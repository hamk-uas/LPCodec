//! 100% FPU-free reader-side `out_dtype` conversion and rounding for `LPCodecD`
//! (covering all 12 standard scalar dtypes plus arbitrary `1..=64`-bit `IntBits(W)` / `UintBits(W)`).
//!
//! Supports deterministic `NearestEven` (IEEE-754 `roundTiesToEven`), `Truncate` (`roundTowardZero`,
//! which never overflows finite values to `±Inf`), and unbiased `Stochastic` rounding keyed via
//! `Threefry-4x32-12(derive_subchunk_key(seed, tile_id), [blk_lo, blk_hi, 0, 0])`, plus optional
//! `saturate_overflow` (`±MAX_FINITE` instead of `±Inf` on finite overflow) and `nodata_to_nan`.

use crate::dtype::{
    Dtype, NodataValue, int_raw_to_signed, int_signed_to_raw, raw_float_is_nan,
};
use crate::error::LpcodecError;

/// Deterministic FPU-free rounding mode for reader-side `out_dtype` conversions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RoundingMode {
    /// IEEE-754 `roundTiesToEven` (default).
    #[default]
    NearestEven,
    /// Round toward zero (`roundTowardZero`; never overflows finite values to `±Inf`).
    Truncate,
    /// Unbiased stochastic rounding using `Threefry-4x32-12` keyed by `seed`.
    Stochastic { seed: [u32; 4] },
}

impl RoundingMode {
    #[inline]
    pub const fn nearest_even() -> Self {
        Self::NearestEven
    }

    #[inline]
    pub const fn truncate() -> Self {
        Self::Truncate
    }

    #[inline]
    pub const fn stochastic(seed: [u32; 4]) -> Self {
        Self::Stochastic { seed }
    }

    #[inline]
    pub const fn stochastic_u128(seed: u128) -> Self {
        Self::Stochastic {
            seed: [
                seed as u32,
                (seed >> 32) as u32,
                (seed >> 64) as u32,
                (seed >> 96) as u32,
            ],
        }
    }
}

/// Reader-side target dtype and rounding specification for `decode_array_as*` and partial decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeOutputSpec {
    pub out_dtype: Dtype,
    pub rounding: RoundingMode,
    /// When `true`, finite inputs whose rounded magnitude exceeds `out_dtype`'s finite maximum
    /// (e.g. `> 65504.0` for `F16`) clamp to `±MAX_FINITE` instead of becoming `±Inf`,
    /// while true stored `±Inf` and `NaN` remain `±Inf` and canonical quiet `NaN`.
    pub saturate_overflow: bool,
    /// When `true` and `out_dtype` is floating-point, map stored `nodata` sentinels
    /// (such as integer fill values or float `NodataValue::Bits`) to canonical quiet `NaN`.
    pub nodata_to_nan: bool,
}

impl DecodeOutputSpec {
    #[inline]
    pub const fn new(out_dtype: Dtype) -> Self {
        Self {
            out_dtype,
            rounding: RoundingMode::NearestEven,
            saturate_overflow: false,
            nodata_to_nan: false,
        }
    }

    #[inline]
    pub const fn with_rounding(mut self, rounding: RoundingMode) -> Self {
        self.rounding = rounding;
        self
    }

    #[inline]
    pub const fn with_saturate_overflow(mut self, saturate_overflow: bool) -> Self {
        self.saturate_overflow = saturate_overflow;
        self
    }

    #[inline]
    pub const fn with_nodata_to_nan(mut self, nodata_to_nan: bool) -> Self {
        self.nodata_to_nan = nodata_to_nan;
        self
    }

    /// Returns `true` iff reader-side conversion `src_dtype -> self.out_dtype` is supported
    /// (`Float -> Float`, `Int -> Float`, and `Int -> Int`; `Float -> Int` returns `false`).
    #[inline]
    pub const fn is_supported_from(self, src_dtype: Dtype) -> bool {
        !(src_dtype.is_float() && !self.out_dtype.is_float())
    }
}

#[inline]
pub(crate) const fn canonical_qnan_bits(dtype: Dtype) -> u64 {
    match dtype {
        Dtype::F16 => 0x7E00,
        Dtype::BF16 => 0x7FC0,
        Dtype::F32 => 0x7FC0_0000,
        Dtype::F64 => 0x7FF8_0000_0000_0000,
        _ => 0,
    }
}

#[inline]
fn widen_f32_to_f64_bits_canon(r32: u64) -> u64 {
    let r = r32 & 0xFFFF_FFFF;
    let sign64 = ((r >> 31) & 1) << 63;
    let exp = (r >> 23) & 0xFF;
    let mant = r & 0x007F_FFFF;
    if exp == 0xFF {
        if mant == 0 {
            sign64 | (0x7FFu64 << 52)
        } else {
            0x7FF8_0000_0000_0000
        }
    } else if exp == 0 {
        if mant == 0 {
            sign64
        } else {
            let b = 63 - mant.leading_zeros();
            let exp64 = (b as u64) + 874;
            let lsh = 52 - b;
            let mant64 = (mant << lsh) & 0x000F_FFFF_FFFF_FFFF;
            sign64 | (exp64 << 52) | mant64
        }
    } else {
        let exp64 = exp + 896;
        sign64 | (exp64 << 52) | (mant << 29)
    }
}

#[inline]
fn widen_f16_to_f64_bits_canon(r16: u64) -> u64 {
    let r = r16 & 0xFFFF;
    let sign64 = ((r >> 15) & 1) << 63;
    let exp = (r >> 10) & 0x1F;
    let mant = r & 0x03FF;
    if exp == 0x1F {
        if mant == 0 {
            sign64 | (0x7FFu64 << 52)
        } else {
            0x7FF8_0000_0000_0000
        }
    } else if exp == 0 {
        if mant == 0 {
            sign64
        } else {
            let b = 63 - mant.leading_zeros();
            let exp64 = (b as u64) + 999;
            let lsh = 52 - b;
            let mant64 = (mant << lsh) & 0x000F_FFFF_FFFF_FFFF;
            sign64 | (exp64 << 52) | mant64
        }
    } else {
        let exp64 = exp + 1008;
        sign64 | (exp64 << 52) | (mant << 42)
    }
}

#[inline]
pub(crate) fn widen_float_to_f64_bits(src: Dtype, raw: u64) -> u64 {
    match src {
        Dtype::F16 => widen_f16_to_f64_bits_canon(raw),
        Dtype::BF16 => widen_f32_to_f64_bits_canon((raw & 0xFFFF) << 16),
        Dtype::F32 => widen_f32_to_f64_bits_canon(raw),
        Dtype::F64 => {
            if raw_float_is_nan(Dtype::F64, raw) {
                0x7FF8_0000_0000_0000
            } else {
                raw
            }
        }
        _ => 0,
    }
}

#[inline]
fn round_carry_le63(
    shifted: u64,
    rem: u64,
    shift: u32,
    rounding: RoundingMode,
    rand_u64: u64,
) -> u64 {
    match rounding {
        RoundingMode::NearestEven => {
            let half = 1u64 << (shift - 1);
            if rem > half || (rem == half && (shifted & 1) == 1) {
                1
            } else {
                0
            }
        }
        RoundingMode::Truncate => 0,
        RoundingMode::Stochastic { .. } => {
            let u_rand = rand_u64 >> (64 - shift);
            if u_rand < rem { 1 } else { 0 }
        }
    }
}

#[inline]
pub(crate) fn f64_bits_to_float_cast(
    bits: u64,
    dst: Dtype,
    rounding: RoundingMode,
    rand_u64: u64,
    saturate_overflow: bool,
) -> u64 {
    if matches!(dst, Dtype::F64) {
        return if raw_float_is_nan(Dtype::F64, bits) {
            0x7FF8_0000_0000_0000
        } else {
            bits
        };
    }
    let (w, emax_raw, mbits, bias_u): (u32, u64, u32, u64) = match dst {
        Dtype::F16 => (16, 0x1F, 10, 15),
        Dtype::BF16 => (16, 0xFF, 7, 127),
        _ => (32, 0xFF, 23, 127),
    };
    let wm = dst.width_mask();
    let sign_bit = (bits >> 63) & 1;
    let exp64 = (bits >> 52) & 0x7FF;
    let mant64 = bits & 0x000F_FFFF_FFFF_FFFF;
    let sign_out = sign_bit << (w - 1);
    let inf_mag = emax_raw << mbits;
    let max_fin_mag = inf_mag - 1;
    let qnan_out = inf_mag | (1u64 << (mbits - 1));
    let clamp_fin = saturate_overflow || matches!(rounding, RoundingMode::Truncate);
    let ovf_out = sign_out | (if clamp_fin { max_fin_mag } else { inf_mag });

    let raw_unmasked = if exp64 == 0x7FF {
        if mant64 == 0 {
            sign_out | inf_mag
        } else {
            qnan_out
        }
    } else if exp64 == 0 {
        sign_out
    } else {
        let full_m = 0x0010_0000_0000_0000 | mant64;
        let exp_max_f64 = 1023 + bias_u;
        let exp_min_norm_f64 = 1024 - bias_u;
        if exp64 > exp_max_f64 {
            ovf_out
        } else if exp64 >= exp_min_norm_f64 {
            let e_out = exp64 + bias_u - 1023;
            let shift = 52 - mbits;
            let shifted = mant64 >> shift;
            let rem = mant64 & ((1u64 << shift) - 1);
            let round_up = round_carry_le63(shifted, rem, shift, rounding, rand_u64);
            let m_out = shifted + round_up;
            if m_out >= (1u64 << mbits) {
                let e_next = e_out + 1;
                if e_next >= emax_raw {
                    ovf_out
                } else {
                    sign_out | (e_next << mbits)
                }
            } else {
                sign_out | (e_out << mbits) | m_out
            }
        } else {
            let sub_m = 52 - mbits;
            let shift_u = (exp_min_norm_f64 - exp64) + (sub_m as u64);
            if shift_u <= 63 {
                let shift = shift_u as u32;
                let shifted = full_m >> shift;
                let rem = full_m & ((1u64 << shift) - 1);
                let round_up = round_carry_le63(shifted, rem, shift, rounding, rand_u64);
                sign_out | (shifted + round_up)
            } else if shift_u == 64 {
                let round_up = match rounding {
                    RoundingMode::Stochastic { .. } if rand_u64 < full_m => 1,
                    _ => 0,
                };
                sign_out | round_up
            } else if shift_u <= 116 {
                let rsh = (shift_u - 64) as u32;
                let thresh = full_m >> rsh;
                let round_up = match rounding {
                    RoundingMode::Stochastic { .. } if rand_u64 < thresh => 1,
                    _ => 0,
                };
                sign_out | round_up
            } else {
                sign_out
            }
        }
    };
    raw_unmasked & wm
}

/// Pure single-step `(sign_bit, mag)` integer-to-float conversion (`mag in 0..=u64::MAX`,
/// zero double-rounding even on 64-bit `I64`/`U64`).
#[inline]
pub(crate) fn sign_mag_to_float_cast(
    sign_bit: u64,
    mag: u64,
    dst: Dtype,
    rounding: RoundingMode,
    rand_u64: u64,
    saturate_overflow: bool,
) -> u64 {
    let wm = dst.width_mask();
    if mag == 0 {
        return 0;
    }
    let b = 63 - mag.leading_zeros();
    let (w, emax_raw, mbits, bias): (u32, u64, u32, u32) = match dst {
        Dtype::F16 => (16, 0x1F, 10, 15),
        Dtype::BF16 => (16, 0xFF, 7, 127),
        Dtype::F32 => (32, 0xFF, 23, 127),
        _ => (64, 0x7FF, 52, 1023),
    };
    let sign_out = (sign_bit & 1) << (w - 1);
    let inf_mag = emax_raw << mbits;
    let max_fin_mag = inf_mag - 1;
    let clamp_fin = saturate_overflow || matches!(rounding, RoundingMode::Truncate);
    let ovf_out = sign_out | (if clamp_fin { max_fin_mag } else { inf_mag });
    if b > bias {
        return ovf_out & wm;
    }
    let exp_out = (bias + b) as u64;
    let mbits_mask = (1u64 << mbits) - 1;
    let raw_unmasked = if b <= mbits {
        let lsh = mbits - b;
        let mant = (mag << lsh) & mbits_mask;
        sign_out | (exp_out << mbits) | mant
    } else {
        let rsh = b - mbits;
        let shifted = mag >> rsh;
        let rem = mag & ((1u64 << rsh) - 1);
        let round_up = round_carry_le63(shifted, rem, rsh, rounding, rand_u64);
        let m_full = shifted + round_up;
        if m_full >= (1u64 << (mbits + 1)) {
            let e_next = exp_out + 1;
            if e_next >= emax_raw {
                ovf_out
            } else {
                sign_out | (e_next << mbits)
            }
        } else {
            sign_out | (exp_out << mbits) | (m_full & mbits_mask)
        }
    };
    raw_unmasked & wm
}

#[inline]
pub(crate) fn int_to_float_cast(
    src: Dtype,
    raw: u64,
    dst: Dtype,
    rounding: RoundingMode,
    rand_u64: u64,
    saturate_overflow: bool,
) -> u64 {
    let r = raw & src.width_mask();
    if src.is_unsigned_int() {
        sign_mag_to_float_cast(0, r, dst, rounding, rand_u64, saturate_overflow)
    } else {
        let sval = int_raw_to_signed(src, r);
        let sign_bit = if sval < 0 { 1 } else { 0 };
        let mag = sval.unsigned_abs();
        sign_mag_to_float_cast(sign_bit, mag, dst, rounding, rand_u64, saturate_overflow)
    }
}

/// Pure saturating integer-to-integer conversion across all `1..=64`-bit signed/unsigned dtypes.
#[inline]
pub(crate) fn int_to_int_cast(src: Dtype, raw: u64, dst: Dtype) -> u64 {
    let r = raw & src.width_mask();
    let dst_wm = dst.width_mask();
    let dst_w = dst.bit_width();
    if src == dst {
        return r;
    }
    if src.is_unsigned_int() {
        if dst.is_unsigned_int() {
            r.min(dst_wm)
        } else if dst_w == 1 {
            0
        } else {
            let max_pos = (1u64 << (dst_w - 1)) - 1;
            r.min(max_pos)
        }
    } else {
        let sval = int_raw_to_signed(src, r);
        if dst.is_unsigned_int() {
            if sval <= 0 {
                0
            } else {
                (sval as u64).min(dst_wm)
            }
        } else if dst_w == 64 {
            sval as u64
        } else {
            let lim = (1u64 << (dst_w - 1)) as i64;
            let clamped = sval.clamp(-lim, lim - 1);
            int_signed_to_raw(dst, clamped) & dst_wm
        }
    }
}

/// Pure-integer saturating float-to-integer conversion from `f64` raw bits (supporting full `U64` up to `2^64 - 1`).
#[inline]
pub(crate) fn f64_bits_to_int_raw(bits: u64, dtype: Dtype) -> u64 {
    let wm = dtype.width_mask();
    let w = dtype.bit_width();
    let neg = (bits >> 63) != 0;
    let exp = ((bits >> 52) & 0x7FF) as u32;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF;

    let raw_unmasked = if exp == 0x7FF {
        if mant != 0 {
            0
        } else if dtype.is_unsigned_int() {
            if neg { 0 } else { wm }
        } else {
            let half = 1u64 << (w - 1);
            if neg { half } else { half - 1 }
        }
    } else if exp < 1023 {
        0
    } else {
        let e = exp - 1023;
        let sig = 0x0010_0000_0000_0000 | mant;
        if dtype.is_unsigned_int() {
            if neg {
                0
            } else if e >= 64 {
                wm
            } else if e <= 52 {
                (sig >> (52 - e)).min(wm)
            } else {
                let m128 = (sig as u128) << (e - 52);
                if m128 > (wm as u128) { wm } else { m128 as u64 }
            }
        } else {
            let half = 1u64 << (w - 1);
            let m0 = if e >= 64 {
                half
            } else if e <= 52 {
                (sig >> (52 - e)).min(half)
            } else {
                let m128 = (sig as u128) << (e - 52);
                if m128 > (half as u128) { half } else { m128 as u64 }
            };
            if neg {
                0u64.wrapping_sub(m0)
            } else {
                m0.min(half - 1)
            }
        }
    };
    raw_unmasked & wm
}

#[inline]
fn nudge_dst_dtype_1unit(dst_dtype: Dtype, c0: u64) -> u64 {
    let wm = dst_dtype.width_mask();
    let r = c0 & wm;
    if dst_dtype.is_float() {
        let (sign_bit, mag_mask, inf_bits): (u64, u64, u64) = match dst_dtype {
            Dtype::F16 => (0x8000, 0x7FFF, 0x7C00),
            Dtype::BF16 => (0x8000, 0x7FFF, 0x7F80),
            Dtype::F32 => (0x8000_0000, 0x7FFF_FFFF, 0x7F80_0000),
            _ => (0x8000_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF, 0x7FF0_0000_0000_0000),
        };
        let mag = r & mag_mask;
        let sb = r & sign_bit;
        if mag == 0 {
            (sb | 1) & wm
        } else if mag == 1 {
            (sb | 2) & wm
        } else if mag >= inf_bits {
            (sb | (inf_bits - 1)) & wm
        } else {
            (sb | (mag - 1)) & wm
        }
    } else if dst_dtype.is_unsigned_int() {
        if r < wm { (r + 1) & wm } else { wm - 1 }
    } else {
        let max_pos: u64 = match dst_dtype {
            Dtype::I8 => 0x7F,
            Dtype::I16 => 0x7FFF,
            Dtype::I32 => 0x7FFF_FFFF,
            _ => 0x7FFF_FFFF_FFFF_FFFF,
        };
        if r != max_pos {
            r.wrapping_add(1) & wm
        } else {
            max_pos - 1
        }
    }
}

#[inline]
fn cast_raw_unprotected(
    src: Dtype,
    dst_spec: DecodeOutputSpec,
    r: u64,
    rand_u64: u64,
) -> u64 {
    let dst = dst_spec.out_dtype;
    if src == dst {
        r & src.width_mask()
    } else if src.is_float() {
        let f64_b = widen_float_to_f64_bits(src, r);
        f64_bits_to_float_cast(
            f64_b,
            dst,
            dst_spec.rounding,
            rand_u64,
            dst_spec.saturate_overflow,
        )
    } else if dst.is_float() {
        int_to_float_cast(
            src,
            r,
            dst,
            dst_spec.rounding,
            rand_u64,
            dst_spec.saturate_overflow,
        )
    } else {
        int_to_int_cast(src, r, dst)
    }
}

#[inline]
fn cast_dst_nodata_sentinel(src: Dtype, dst_spec: DecodeOutputSpec, nd_raw: u64) -> u64 {
    let det_rounding = match dst_spec.rounding {
        RoundingMode::Truncate => RoundingMode::Truncate,
        _ => RoundingMode::NearestEven,
    };
    let det_spec = DecodeOutputSpec {
        out_dtype: dst_spec.out_dtype,
        rounding: det_rounding,
        saturate_overflow: dst_spec.saturate_overflow,
        nodata_to_nan: false,
    };
    cast_raw_unprotected(src, det_spec, nd_raw & src.width_mask(), 0)
}

#[inline]
fn cast_collides_dst_nd(dst: Dtype, c0: u64, dst_nd: u64) -> bool {
    if dst.is_float() && raw_float_is_nan(dst, dst_nd) {
        return false;
    }
    if c0 == dst_nd {
        return true;
    }
    if dst.is_float() && dst_nd == 0 {
        let mag_mask = (1u64 << (dst.bit_width() - 1)) - 1;
        return (c0 & mag_mask) == 0;
    }
    false
}

/// Convert a single raw `src_dtype` element to `dst_spec` using 100% FPU-free integer arithmetic.
#[inline]
pub fn cast_raw_element(
    src_dtype: Dtype,
    dst_spec: DecodeOutputSpec,
    nodata: NodataValue,
    raw_bits: u64,
    rand_u64: u64,
) -> Result<u64, LpcodecError> {
    let src = src_dtype.canonicalize()?;
    let dst = dst_spec.out_dtype.canonicalize()?;
    let dst_spec = DecodeOutputSpec {
        out_dtype: dst,
        ..dst_spec
    };
    if !dst_spec.is_supported_from(src) {
        return Err(LpcodecError::InvalidConfig(
            "float-to-integer reader-side out_dtype conversion is not supported",
        ));
    }
    let r = raw_bits & src.width_mask();
    if dst_spec.nodata_to_nan && dst.is_float() && nodata.is_nodata_raw(src, r) {
        return Ok(canonical_qnan_bits(dst));
    }
    if src == dst {
        return Ok(r);
    }
    match nodata {
        NodataValue::Bits(nd_raw) if !(dst_spec.nodata_to_nan && dst.is_float()) => {
            let nd_m = nd_raw & src.width_mask();
            let dst_nd = cast_dst_nodata_sentinel(src, dst_spec, nd_m);
            if r == nd_m {
                return Ok(dst_nd);
            }
            let c0 = cast_raw_unprotected(src, dst_spec, r, rand_u64);
            let src_ok = !src.is_float() || crate::dtype::raw_float_is_finite(src, r);
            if src_ok && cast_collides_dst_nd(dst, c0, dst_nd) {
                Ok(nudge_dst_dtype_1unit(dst, c0))
            } else {
                Ok(c0)
            }
        }
        _ => Ok(cast_raw_unprotected(src, dst_spec, r, rand_u64)),
    }
}

#[inline]
fn cast_wide_int_raw_unprotected(val: i128, dst_spec: DecodeOutputSpec, rand_u64: u64) -> u64 {
    let dst = dst_spec.out_dtype;
    if dst.is_float() {
        if val == 0 {
            return 0;
        }
        let sign_bit = if val < 0 { 1u64 } else { 0u64 };
        let mag = val.unsigned_abs();
        if mag <= (u64::MAX as u128) {
            return sign_mag_to_float_cast(
                sign_bit,
                mag as u64,
                dst,
                dst_spec.rounding,
                rand_u64,
                dst_spec.saturate_overflow,
            );
        }
        // `mag in [2^64, 2^65)`: shift by `b - mbits` directly in `u128`.
        let b = 127 - mag.leading_zeros();
        let (w, emax_raw, mbits, bias): (u32, u64, u32, u32) = match dst {
            Dtype::F16 => (16, 0x1F, 10, 15),
            Dtype::BF16 => (16, 0xFF, 7, 127),
            Dtype::F32 => (32, 0xFF, 23, 127),
            _ => (64, 0x7FF, 52, 1023),
        };
        let wm = dst.width_mask();
        let sign_out = sign_bit << (w - 1);
        let inf_mag = emax_raw << mbits;
        let max_fin_mag = inf_mag - 1;
        let clamp_fin = dst_spec.saturate_overflow || matches!(dst_spec.rounding, RoundingMode::Truncate);
        let ovf_out = sign_out | (if clamp_fin { max_fin_mag } else { inf_mag });
        if b > bias {
            return ovf_out & wm;
        }
        let exp_out = (bias + b) as u64;
        let rsh = b - mbits;
        let shifted = (mag >> rsh) as u64;
        let rem128 = mag & ((1u128 << rsh) - 1);
        let (rem64, eff_sh) = if rsh <= 63 {
            (rem128 as u64, rsh)
        } else {
            let drop = rsh - 63;
            let sticky = u64::from((rem128 & ((1u128 << drop) - 1)) != 0);
            (((rem128 >> drop) as u64) | sticky, 63)
        };
        let round_up = round_carry_le63(shifted, rem64, eff_sh, dst_spec.rounding, rand_u64);
        let m_full = shifted + round_up;
        let mbits_mask = (1u64 << mbits) - 1;
        let raw_unmasked = if m_full >= (1u64 << (mbits + 1)) {
            let e_next = exp_out + 1;
            if e_next >= emax_raw {
                ovf_out
            } else {
                sign_out | (e_next << mbits)
            }
        } else {
            sign_out | (exp_out << mbits) | (m_full & mbits_mask)
        };
        raw_unmasked & wm
    } else if dst.is_unsigned_int() {
        let max_u = dst.width_mask() as i128;
        val.clamp(0, max_u) as u64
    } else {
        let dst_w = dst.bit_width();
        if dst_w == 64 {
            (val.clamp(i64::MIN as i128, i64::MAX as i128) as i64) as u64
        } else {
            let lim = 1i128 << (dst_w - 1);
            let clamped = val.clamp(-lim, lim - 1) as i64;
            int_signed_to_raw(dst, clamped) & dst.width_mask()
        }
    }
}

/// Convert an unclipped wide signed integer `val` (`i128`, e.g. from `int_dither_recon_wide`
/// near native `[T_min, T_max]` rails) directly into `dst_spec` using 100% FPU-free integer arithmetic.
#[inline]
pub fn cast_wide_int_element(
    src_dtype: Dtype,
    nodata: NodataValue,
    val: i128,
    dst_spec: DecodeOutputSpec,
    rand_u64: u64,
) -> Result<u64, LpcodecError> {
    let src = src_dtype.canonicalize()?;
    let dst = dst_spec.out_dtype.canonicalize()?;
    let dst_spec = DecodeOutputSpec {
        out_dtype: dst,
        ..dst_spec
    };
    if src.is_float() || !dst_spec.is_supported_from(src) {
        return Err(LpcodecError::InvalidConfig(
            "invalid source/destination dtype for wide-integer conversion",
        ));
    }
    let c0 = cast_wide_int_raw_unprotected(val, dst_spec, rand_u64);
    match nodata {
        NodataValue::Bits(nd_raw) if !(dst_spec.nodata_to_nan && dst.is_float()) => {
            let dst_nd = cast_dst_nodata_sentinel(src, dst_spec, nd_raw);
            if cast_collides_dst_nd(dst, c0, dst_nd) {
                Ok(nudge_dst_dtype_1unit(dst, c0))
            } else {
                Ok(c0)
            }
        }
        _ => Ok(c0),
    }
}

