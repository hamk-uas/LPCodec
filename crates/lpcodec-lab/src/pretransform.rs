//! Pillar-5 pre-transforms for `LPCodecD`:
//! 1. Shift-only Stein binary `GCD` integer factor scaling (`IntMult`: `x = base + q * mult`).
//! 2. Sub-50% exact-`+0.0` float & discontinuous-`0` integer background pre-masking.
//! (Categorical / `Palette` coding lives in `crate::categorical`.)

use crate::dtype::{Dtype, int_raw_to_signed, raw_float_is_finite};
use crate::subexp::sign_extend;

/// Division-free Stein binary greatest common divisor (`0` integer divisions).
#[inline]
pub fn binary_gcd_u128(mut u: u128, mut v: u128) -> u128 {
    if u == 0 {
        return v;
    }
    if v == 0 {
        return u;
    }
    let shift = (u | v).trailing_zeros();
    u >>= u.trailing_zeros();
    loop {
        v >>= v.trailing_zeros();
        if u > v {
            core::mem::swap(&mut u, &mut v);
        }
        v -= u;
        if v == 0 {
            return u << shift;
        }
    }
}

/// Detect a common integer factor `mult >= 2` across all valid signed elements `vals`:
/// `vals[i] = base + q[i] * (mult as i128)` with `mult` found via Stein's binary GCD (`0` divisions
/// during the scan; aborts in ~2-4 iterations on ordinary unit-spaced data).
///
/// Returns `Some((base, mult, q_vals, q_eff_width))`.
pub fn detect_int_gcd_scale(
    vals: &[i64],
    valid: &[bool],
    eff_width: u32,
) -> Option<(i64, u64, Vec<i64>, u32)> {
    if eff_width < 2 {
        return None;
    }
    let mut first_base: Option<i64> = None;
    let mut gcd: u128 = 0;
    let mut n_valid = 0usize;

    for (&v, &ok) in vals.iter().zip(valid.iter()) {
        if !ok {
            continue;
        }
        n_valid += 1;
        let b = match first_base {
            None => {
                first_base = Some(v);
                continue;
            }
            Some(b) => b,
        };
        let diff = ((v as i128) - (b as i128)).unsigned_abs();
        if diff == 0 {
            continue;
        }
        gcd = binary_gcd_u128(gcd, diff);
        if gcd <= 1 {
            return None;
        }
    }

    let base = first_base?;
    if n_valid < 8 || gcd < 2 || gcd > (u64::MAX as u128) {
        return None;
    }
    let mult = gcd as u64;
    let mult_i128 = gcd as i128;

    let mut q_vals = vec![0i64; vals.len()];
    let mut max_abs_q = 0u64;
    for (i, (&v, &ok)) in vals.iter().zip(valid.iter()).enumerate() {
        if ok {
            let diff = (v as i128) - (base as i128);
            let q_i128 = diff / mult_i128;
            if q_i128 < (i64::MIN as i128) || q_i128 > (i64::MAX as i128) {
                return None;
            }
            let qi = q_i128 as i64;
            q_vals[i] = qi;
            max_abs_q = max_abs_q.max(qi.unsigned_abs());
        }
    }

    let q_width = if max_abs_q == 0 {
        2
    } else {
        (66 - max_abs_q.leading_zeros()).clamp(2, eff_width)
    };
    Some((base, mult, q_vals, q_width))
}

/// Division-free inverse of `detect_int_gcd_scale`: `base + q * mult` wrapped to `eff_width` signed bits.
pub fn invert_int_gcd_scale(
    q_vals: &[i64],
    valid: &[bool],
    base: i64,
    mult: u64,
    eff_width: u32,
) -> Vec<i64> {
    let b128 = base as i128;
    let m128 = mult as i128;
    let mut out = vec![0i64; q_vals.len()];
    for (i, (&q, &ok)) in q_vals.iter().zip(valid.iter()).enumerate() {
        if ok {
            let v128 = b128.wrapping_add((q as i128).wrapping_mul(m128));
            out[i] = sign_extend(v128 as u64, eff_width);
        }
    }
    out
}

/// Detect whether pre-masking sub-50% exact `+0.0` (`2% <= zero_frac <= 50%`) on a float sub-chunk
/// unlocks a large single-sign `E_min` IEEE 754 exponent dead-zone squeeze (`min_nonzero_exp >= 16`,
/// e.g., dry `0.0` pixels in precipitation or flux rasters).
pub fn find_sub50_float_zero_bg(raw: &[u64], valid: &[bool], dtype: Dtype) -> Option<u64> {
    if !dtype.is_float() {
        return None;
    }
    let w = dtype.bit_width();
    let m = dtype.mantissa_bits();
    let exp_mask = (1u64 << dtype.exp_bits()) - 1;
    let sign_bit = 1u64 << (w - 1);

    let mut n_valid = 0usize;
    let mut n_pos_zero = 0usize;
    let mut fg_sign: Option<u64> = None;
    let mut min_exp = u32::MAX;

    for (&r, &ok) in raw.iter().zip(valid.iter()) {
        if !ok {
            continue;
        }
        n_valid += 1;
        let rc = r & dtype.width_mask();
        if rc == 0 {
            n_pos_zero += 1;
            continue;
        }
        if !raw_float_is_finite(dtype, rc) {
            return None;
        }
        let s = rc & sign_bit;
        match fg_sign {
            None => fg_sign = Some(s),
            Some(ps) if ps != s => return None,
            _ => {}
        }
        let e = ((rc >> m) & exp_mask) as u32;
        if e < 8 {
            return None;
        }
        min_exp = min_exp.min(e);
    }

    let min_exp_thresh = match dtype {
        Dtype::F16 => 4,
        Dtype::BF16 | Dtype::F32 => 16,
        Dtype::F64 => 64,
        _ => return None,
    };
    if n_valid >= 64
        && n_pos_zero >= 16
        && n_pos_zero * 50 >= n_valid
        && n_pos_zero * 2 <= n_valid
        && min_exp < u32::MAX
        && min_exp >= min_exp_thresh
    {
        Some(0u64)
    } else {
        None
    }
}

/// Detect whether pre-masking sub-50% exact `0` (`8% <= zero_frac <= 50%`) on an integer sub-chunk
/// separates a discontinuous `0` floor (`min_nonzero_abs >= 16`, such as dry `0` pixels below a
/// `1.0 mm/hr` retrieval threshold in `goes18_abi_rrqpe_3d`).
pub fn find_sub50_int_zero_bg(raw: &[u64], valid: &[bool], dtype: Dtype) -> Option<u64> {
    if dtype.is_float() || dtype.bit_width() < 8 {
        return None;
    }
    let mask = dtype.width_mask();
    let mut n_valid = 0usize;
    let mut n_zero = 0usize;
    let mut min_nz_abs = u64::MAX;

    for (&r, &ok) in raw.iter().zip(valid.iter()) {
        if !ok {
            continue;
        }
        n_valid += 1;
        let rc = r & mask;
        if rc == 0 {
            n_zero += 1;
        } else {
            let av = if dtype.is_unsigned_int() {
                rc
            } else {
                int_raw_to_signed(dtype, rc).unsigned_abs()
            };
            if av < 16 {
                return None;
            }
            min_nz_abs = min_nz_abs.min(av);
        }
    }

    if n_valid >= 64
        && n_zero * 25 >= n_valid * 2
        && n_zero * 2 <= n_valid
        && min_nz_abs < u64::MAX
        && min_nz_abs >= 16
    {
        Some(0u64)
    } else {
        None
    }
}
