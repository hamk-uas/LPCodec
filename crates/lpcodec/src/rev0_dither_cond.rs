//! Deductively verified Revision-0 (`b"LPCodec2"`) closed-loop `Q8` N-D dither-conditioned
//! predictor, `EMA(1..=3)` smoother, and `PIPE` 3-band dither-distance conditional residual
//! decoder in Verus.
//!
//! Key verified guarantees:
//! 1. Total panic-freedom, overflow-freedom, and memory-bounds safety across `scalar_dc`,
//!    `PerSliceDC`, `Zero` / Schur-Cohn `AR(2)` / `EMA(1..=3)` axis predictors, `Dense`, `PIPE`
//!    3-band RLC/dense substreams, `PerSliceK`, `SparseMask`, and `AllZero`.
//! 2. Exact modular wrapping inverse identity (`lemma_dither_cond_wrapping_step_inverse`):
//!    `(q.wrapping_sub(q_hat)).wrapping_add(q_hat) == q`, guaranteeing bit-for-bit quantized
//!    index recovery regardless of predictor rounding or `EMA` feedback.

use crate::bitstream::BitReader;
#[cfg(verus_only)]
use crate::bitstream::{
    bytes_bits, lemma_bytes_bits, lemma_pow2_eq_u64_shift, lemma_wbits_bound, wbits,
};
use crate::error::LpcodecError;
use crate::mask::decode_mask;
#[cfg(verus_only)]
use crate::mask::decode_mask_spec;
use crate::predictor::{Ar2Coefs, sat_signed};
#[cfg(verus_only)]
use crate::predictor::sat_signed_spec;
use crate::rev0_categorical::ceil_log2_small;
#[cfg(verus_only)]
use crate::rev0_categorical::ceil_log2_small_spec;
use crate::rev0_prim::{
    int_raw_to_signed_rev0, int_signed_to_raw_rev0, read_dither_ar2_q4, stepdown_ar2_lut31b,
    Rev0Dtype,
};
#[cfg(verus_only)]
use crate::rev0_prim::{
    decode_dither_ar2_q4_spec, int_raw_to_signed_rev0_spec, int_signed_to_raw_rev0_spec,
    stepdown_ar2_lut31b_spec,
};
use crate::subexp::{
    read_rice_esc, read_rice_esc_pair, read_signed_subexp, read_signed_subexp_pair,
    read_unsigned_subexp,
};
#[cfg(verus_only)]
use crate::subexp::{
    decode_rice_esc_spec, decode_signed_subexp_spec, decode_unsigned_subexp_spec,
};
use vstd::prelude::*;

verus! {

pub const PIPE_RUN_WIDTH: u32 = 20;

/// Exact 64-bit wrapping inverse theorem for `dither_cond` quantized indices:
/// `q_hat.wrapping_add(q_true.wrapping_sub(q_hat)) == q_true`.
pub proof fn lemma_dither_cond_wrapping_step_inverse(q_true: i64, q_hat: i64)
    ensures
        ({
            let r_u: u64 = sub(q_true as u64, q_hat as u64);
            let recon_u: u64 = add(q_hat as u64, r_u);
            (recon_u as i64) == q_true
        }),
{
    assert((add(q_hat as u64, sub(q_true as u64, q_hat as u64)) as i64) == q_true)
        by (bit_vector);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DitherAxisPred {
    Zero,
    Ar2(Ar2Coefs),
    Ema(u8),
}

#[verifier::opaque]
pub open spec fn stepdown_dither_ar2_q4_spec(coefs: Ar2Coefs) -> i32 {
    if coefs.c2 <= 0 && coefs.c1 + coefs.c2 == 16 {
        16i32
    } else {
        stepdown_ar2_lut31b_spec(coefs)
    }
}

#[inline]
pub(crate) fn stepdown_dither_ar2_q4(coefs: Ar2Coefs) -> (a1: i32)
    requires
        -32 <= coefs.c1 <= 32,
        -16 <= coefs.c2 <= 16,
    ensures
        -15 <= a1 <= 16,
        a1 == stepdown_dither_ar2_q4_spec(coefs),
{
    proof { reveal(stepdown_dither_ar2_q4_spec); }
    if coefs.c2 <= 0 && coefs.c1 + coefs.c2 == 16 {
        return 16;
    }
    stepdown_ar2_lut31b(coefs)
}

#[verifier::opaque]
pub open spec fn eval_q4_pair_sat64_spec(s1: i64, s2: i64, c1: i32, c2: i32) -> i64 {
    let num: i128 = ((c1 as int) * (s1 as int) + (c2 as int) * (s2 as int) + 8) as i128;
    sat_signed_spec(num >> 4u32, 64)
}

#[inline(always)]
pub(crate) fn eval_q4_pair_sat64(s1: i64, s2: i64, c1: i32, c2: i32) -> (res: i64)
    requires
        -32 <= c1 <= 32,
        -16 <= c2 <= 16,
    ensures
        res == eval_q4_pair_sat64_spec(s1, s2, c1, c2),
{
    proof { reveal(eval_q4_pair_sat64_spec); }
    if s1 >= -0x00FF_FFFF_FFFF_FFFFi64
        && s1 <= 0x00FF_FFFF_FFFF_FFFFi64
        && s2 >= -0x00FF_FFFF_FFFF_FFFFi64
        && s2 <= 0x00FF_FFFF_FFFF_FFFFi64
    {
        proof {
            assert(
                -0x2000_0000_0000_0000i128 <= (c1 as i128) * (s1 as i128)
                    && (c1 as i128) * (s1 as i128) <= 0x2000_0000_0000_0000i128
                    && -0x1000_0000_0000_0000i128 <= (c2 as i128) * (s2 as i128)
                    && (c2 as i128) * (s2 as i128) <= 0x1000_0000_0000_0000i128
            ) by (nonlinear_arith)
                requires
                    -32 <= c1 <= 32,
                    -16 <= c2 <= 16,
                    -0x00FF_FFFF_FFFF_FFFFi64 <= s1 <= 0x00FF_FFFF_FFFF_FFFFi64,
                    -0x00FF_FFFF_FFFF_FFFFi64 <= s2 <= 0x00FF_FFFF_FFFF_FFFFi64;
        }
        let num64: i64 = (c1 as i64) * s1 + (c2 as i64) * s2 + 8i64;
        let q64: i64 = num64 >> 4u32;
        proof {
            reveal(crate::predictor::sat_signed_spec);
            assert(num64 as i128 == (c1 as i128) * (s1 as i128) + (c2 as i128) * (s2 as i128) + 8i128);
            assert((num64 >> 4u32) as i128 == ((num64 as i128) >> 4u32)) by (bit_vector);
        }
        return q64;
    }
    proof {
        assert(
            -0x40_0000_0000_0000_0000i128 <= (c1 as i128) * (s1 as i128)
                && (c1 as i128) * (s1 as i128) <= 0x40_0000_0000_0000_0000i128
                && -0x20_0000_0000_0000_0000i128 <= (c2 as i128) * (s2 as i128)
                && (c2 as i128) * (s2 as i128) <= 0x20_0000_0000_0000_0000i128
        ) by (nonlinear_arith)
            requires
                -32 <= c1 <= 32,
                -16 <= c2 <= 16,
                i64::MIN <= s1 <= i64::MAX,
                i64::MIN <= s2 <= i64::MAX;
    }
    let num: i128 = (c1 as i128) * (s1 as i128) + (c2 as i128) * (s2 as i128) + 8i128;
    sat_signed(num >> 4u32, 64)
}

#[verifier::opaque]
pub open spec fn eval_q4_1lag_sat64_spec(s1: i64, a1: i32) -> i64 {
    let num: i128 = ((a1 as int) * (s1 as int) + 8) as i128;
    sat_signed_spec(num >> 4u32, 64)
}

#[inline(always)]
pub(crate) fn eval_q4_1lag_sat64(s1: i64, a1: i32) -> (res: i64)
    requires
        -32 <= a1 <= 32,
    ensures
        res == eval_q4_1lag_sat64_spec(s1, a1),
{
    proof { reveal(eval_q4_1lag_sat64_spec); }
    if s1 >= -0x00FF_FFFF_FFFF_FFFFi64 && s1 <= 0x00FF_FFFF_FFFF_FFFFi64 {
        proof {
            assert(
                -0x2000_0000_0000_0000i128 <= (a1 as i128) * (s1 as i128)
                    && (a1 as i128) * (s1 as i128) <= 0x2000_0000_0000_0000i128
            ) by (nonlinear_arith)
                requires
                    -32 <= a1 <= 32,
                    -0x00FF_FFFF_FFFF_FFFFi64 <= s1 <= 0x00FF_FFFF_FFFF_FFFFi64;
        }
        let num64: i64 = (a1 as i64) * s1 + 8i64;
        let q64: i64 = num64 >> 4u32;
        proof {
            reveal(crate::predictor::sat_signed_spec);
            assert(num64 as i128 == (a1 as i128) * (s1 as i128) + 8i128);
            assert((num64 >> 4u32) as i128 == ((num64 as i128) >> 4u32)) by (bit_vector);
        }
        return q64;
    }
    proof {
        assert(
            -0x40_0000_0000_0000_0000i128 <= (a1 as i128) * (s1 as i128)
                && (a1 as i128) * (s1 as i128) <= 0x40_0000_0000_0000_0000i128
        ) by (nonlinear_arith)
            requires -32 <= a1 <= 32, i64::MIN <= s1 <= i64::MAX;
    }
    let num: i128 = (a1 as i128) * (s1 as i128) + 8i128;
    sat_signed(num >> 4u32, 64)
}

pub open spec fn sat_add_i64_spec(a: i64, b: i64) -> i64 {
    sat_signed_spec(((a as int) + (b as int)) as i128, 64)
}

#[inline(always)]
pub(crate) fn sat_add_i64(a: i64, b: i64) -> (res: i64)
    ensures
        res == sat_add_i64_spec(a, b),
{
    proof { reveal(crate::predictor::sat_signed_spec); }
    if b >= 0 {
        if a > i64::MAX - b { i64::MAX } else { a + b }
    } else {
        if a < i64::MIN - b { i64::MIN } else { a + b }
    }
}

pub open spec fn sat_sub_i64_spec(a: i64, b: i64) -> i64 {
    sat_signed_spec(((a as int) - (b as int)) as i128, 64)
}

#[inline(always)]
pub(crate) fn sat_sub_i64(a: i64, b: i64) -> (res: i64)
    ensures
        res == sat_sub_i64_spec(a, b),
{
    proof { reveal(crate::predictor::sat_signed_spec); }
    if b >= 0 {
        if a < i64::MIN + b { i64::MIN } else { a - b }
    } else {
        if a > i64::MAX + b { i64::MAX } else { a - b }
    }
}

pub open spec fn sat_mul_256_i64_spec(a: i64) -> i64 {
    sat_signed_spec(((a as int) * 256) as i128, 64)
}

#[inline]
pub(crate) fn sat_mul_256_i64(a: i64) -> (res: i64)
    ensures
        res == sat_mul_256_i64_spec(a),
{
    proof {
        assert(
            -0x100_0000_0000_0000_0000i128 <= (a as i128) * 256i128
                && (a as i128) * 256i128 <= 0x100_0000_0000_0000_0000i128
        ) by (nonlinear_arith)
            requires i64::MIN <= a <= i64::MAX;
    }
    sat_signed((a as i128) * 256i128, 64)
}

#[verifier::opaque]
pub open spec fn ema_round_step_sat64_spec(prev_s: i64, cur_r: i64, m_sh: u8) -> i64 {
    let sh: u32 = m_sh as u32;
    let round_half: i64 = 1i64 << ((sh - 1) as u32);
    let diff = sat_sub_i64_spec(cur_r, prev_s);
    let rounded = sat_add_i64_spec(diff, round_half);
    sat_add_i64_spec(prev_s, rounded >> sh)
}

#[inline]
pub(crate) fn ema_round_step_sat64(prev_s: i64, cur_r: i64, m_sh: u8) -> (res: i64)
    requires
        1 <= m_sh <= 3,
    ensures
        res == ema_round_step_sat64_spec(prev_s, cur_r, m_sh),
{
    proof { reveal(ema_round_step_sat64_spec); }
    let sh: u32 = m_sh as u32;
    let round_half: i64 = 1i64 << (sh - 1);
    let diff = sat_sub_i64(cur_r, prev_s);
    let rounded = sat_add_i64(diff, round_half);
    sat_add_i64(prev_s, rounded >> sh)
}

#[verifier::opaque]
pub open spec fn uniform_q8_predict_q_spec(y_hat_q8: i64, u_q8_i: i64) -> (i64, u8, bool) {
    let s_q8: i64 = sat_add_i64_spec(y_hat_q8, u_q8_i);
    let q_hat: i64 = sat_add_i64_spec(s_q8, 128) >> 8u32;
    let rem: int = (s_q8 as int) - ((q_hat as int) * 256);
    let f_q8: i64 = if rem < -128 {
        -128i64
    } else if rem > 127 {
        127i64
    } else {
        rem as i64
    };
    let abs_f: i64 = if f_q8 < 0 { (-f_q8 as int) as i64 } else { f_q8 };
    let d_b: u8 = (128 - (abs_f as int)) as u8;
    (q_hat, d_b, f_q8 < 0)
}

/// Predict `(q_hat, d_bound in 0..=128, flip_neg)` under uniform `Q8` step scaling.
#[inline]
pub(crate) fn uniform_q8_predict_q(y_hat_q8: i64, u_q8_i: i64) -> (res: (i64, u8, bool))
    ensures
        res.1 <= 128u8,
        res == uniform_q8_predict_q_spec(y_hat_q8, u_q8_i),
{
    proof { reveal(uniform_q8_predict_q_spec); }
    let s_q8: i64 = sat_add_i64(y_hat_q8, u_q8_i);
    let q_hat: i64 = sat_add_i64(s_q8, 128) >> 8u32;
    let rem128: i128 = (s_q8 as i128) - ((q_hat as i128) * 256i128);
    let f_q8: i64 = if rem128 < -128i128 {
        -128i64
    } else if rem128 > 127i128 {
        127i64
    } else {
        rem128 as i64
    };
    let abs_f: i64 = if f_q8 < 0 { -f_q8 } else { f_q8 };
    let d_b: u8 = (128 - abs_f) as u8;
    (q_hat, d_b, f_q8 < 0)
}

pub open spec fn inv_16_plus_r_q24_spec(r: usize) -> i128 {
    match r {
        0 => 16_777_216,
        1 => 15_790_321,
        2 => 14_913_081,
        3 => 14_128_182,
        4 => 13_421_773,
        5 => 12_782_641,
        6 => 12_201_612,
        7 => 11_671_107,
        8 => 11_184_811,
        9 => 10_737_418,
        10 => 10_324_441,
        11 => 9_942_054,
        12 => 9_586_981,
        13 => 9_256_395,
        14 => 8_947_849,
        _ => 8_659_208,
    }
}

#[inline]
pub(crate) const fn inv_16_plus_r_q24(r: usize) -> (inv: i128)
    requires
        r < 16,
    ensures
        0 <= inv <= 0x0100_0000i128,
        inv == inv_16_plus_r_q24_spec(r),
{
    match r {
        0 => 16_777_216,
        1 => 15_790_321,
        2 => 14_913_081,
        3 => 14_128_182,
        4 => 13_421_773,
        5 => 12_782_641,
        6 => 12_201_612,
        7 => 11_671_107,
        8 => 11_184_811,
        9 => 10_737_418,
        10 => 10_324_441,
        11 => 9_942_054,
        12 => 9_586_981,
        13 => 9_256_395,
        14 => 8_947_849,
        _ => 8_659_208,
    }
}

#[verifier::opaque]
pub open spec fn float_q4_elem_predict_q_spec(
    y_hat_q8: i64,
    u_q8_i: i64,
    f_dc: i64,
    r0: u8,
    q4_level: u8,
) -> (i64, u8, bool) {
    let u: u32 = ((r0 as int) + (q4_level as int)) as u32;
    let k: u32 = u >> 4u32;
    let r: usize = (u & 15u32) as usize;
    let fine_q8: int = (f_dc as int) * 256 + (y_hat_q8 as int);
    let sh: u32 = (24 + (k as int)) as u32;
    let half: i128 = 1i128 << ((sh - 1) as u32);
    let inv: int = inv_16_plus_r_q24_spec(r) as int;
    let y_loc_128: i128 = if fine_q8 >= 0 {
        (((fine_q8 * inv + (half as int)) as i128) >> sh)
    } else {
        let neg_f: int = -fine_q8;
        let mag: i128 = (((neg_f * inv + (half as int)) as i128) >> sh);
        (-(mag as int)) as i128
    };
    let lo_c: i128 = -0x4000_0000_0000_0000i128;
    let hi_c: i128 = 0x3fff_ffff_ffff_ffffi128;
    let y_loc: i64 = if y_loc_128 < lo_c {
        lo_c as i64
    } else if y_loc_128 > hi_c {
        hi_c as i64
    } else {
        y_loc_128 as i64
    };
    uniform_q8_predict_q_spec(y_loc, u_q8_i)
}

#[inline]
pub(crate) fn float_q4_elem_predict_q(
    y_hat_q8: i64,
    u_q8_i: i64,
    f_dc: i64,
    r0: u8,
    q4_level: u8,
) -> (res: (i64, u8, bool))
    ensures
        res.1 <= 128u8,
        res == float_q4_elem_predict_q_spec(y_hat_q8, u_q8_i, f_dc, r0, q4_level),
{
    proof { reveal(float_q4_elem_predict_q_spec); }
    let u: u32 = (r0 as u32) + (q4_level as u32);
    proof {
        assert(u <= 510u32 ==> (u >> 4u32) <= 31u32 && ((u & 15u32) < 16u32)) by (bit_vector);
    }
    let k: u32 = u >> 4;
    let r: usize = (u & 15) as usize;
    let fine_q8: i128 = (f_dc as i128) * 256i128 + (y_hat_q8 as i128);
    let sh: u32 = 24 + k;
    let half: i128 = 1i128 << (sh - 1);
    let inv: i128 = inv_16_plus_r_q24(r);
    proof {
        assert(-0x101_0000_0000_0000_0000i128 <= fine_q8
            && fine_q8 <= 0x101_0000_0000_0000_0000i128)
            by (nonlinear_arith)
            requires i64::MIN <= f_dc <= i64::MAX, i64::MIN <= y_hat_q8 <= i64::MAX,
                     fine_q8 == (f_dc as i128) * 256i128 + (y_hat_q8 as i128);
        assert(24u32 <= sh && sh <= 55u32
            ==> 0i128 <= (1i128 << sub(sh, 1u32))
                && (1i128 << sub(sh, 1u32)) <= (1i128 << 54u32))
            by (bit_vector);
        assert((1i128 << 54u32) == 0x0040_0000_0000_0000i128) by (bit_vector);
        assert(
            -0x200_0000_0000_0000_0000_0000_0000i128 <= fine_q8 * inv
                && fine_q8 * inv <= 0x200_0000_0000_0000_0000_0000_0000i128
        ) by (nonlinear_arith)
            requires
                -0x101_0000_0000_0000_0000i128 <= fine_q8 <= 0x101_0000_0000_0000_0000i128,
                0 <= inv <= 0x0100_0000i128;
    }
    let y_loc_128: i128 = if fine_q8 >= 0 {
        (fine_q8 * inv + half) >> sh
    } else {
        let neg_f: i128 = -fine_q8;
        proof {
            assert(0 <= neg_f * inv <= 0x200_0000_0000_0000_0000_0000_0000i128) by (nonlinear_arith)
                requires
                    0 <= neg_f <= 0x101_0000_0000_0000_0000i128,
                    0 <= inv <= 0x0100_0000i128;
        }
        let num_pos: i128 = neg_f * inv + half;
        let mag: i128 = num_pos >> sh;
        proof {
            assert(0 <= num_pos);
            assert(0i128 <= num_pos && 24u32 <= sh && sh <= 55u32 && mag == (num_pos >> sh)
                ==> 0i128 <= mag && mag <= (1i128 << 104u32))
                by (bit_vector);
            assert((1i128 << 104u32) == 0x100_0000_0000_0000_0000_0000_0000i128) by (bit_vector);
        }
        0i128 - mag
    };
    let lo_c: i128 = -0x4000_0000_0000_0000i128;
    let hi_c: i128 = 0x3fff_ffff_ffff_ffffi128;
    let y_loc: i64 = if y_loc_128 < lo_c {
        lo_c as i64
    } else if y_loc_128 > hi_c {
        hi_c as i64
    } else {
        y_loc_128 as i64
    };
    uniform_q8_predict_q(y_loc, u_q8_i)
}

#[verifier::opaque]
pub open spec fn float_q4_elem_recon_y_q8_spec(
    qi: i64,
    u_q8_i: i64,
    f_dc: i64,
    r0: u8,
    q4_level: u8,
) -> i64 {
    let u: u32 = ((r0 as int) + (q4_level as int)) as u32;
    let k: u32 = u >> 4u32;
    let r: int = (u & 15u32) as int;
    let loc_q8: int = (qi as int) * 256 - (u_q8_i as int);
    let factor: int = 16 + r;
    let prod_f: i128 = (loc_q8 * factor) as i128;
    let shifted: int = ((prod_f << k) >> 4u32) as int;
    let dc_q8: int = (f_dc as int) * 256;
    let lo_c: int = ((i64::MIN as i128) / 2) as int;
    let hi_c: int = ((i64::MAX as i128) / 2) as int;
    if shifted < lo_c + dc_q8 {
        lo_c as i64
    } else if shifted > hi_c + dc_q8 {
        hi_c as i64
    } else {
        (shifted - dc_q8) as i64
    }
}

#[inline]
pub(crate) fn float_q4_elem_recon_y_q8(
    qi: i64,
    u_q8_i: i64,
    f_dc: i64,
    r0: u8,
    q4_level: u8,
) -> (res: i64)
    ensures
        res == float_q4_elem_recon_y_q8_spec(qi, u_q8_i, f_dc, r0, q4_level),
{
    proof { reveal(float_q4_elem_recon_y_q8_spec); }
    let u: u32 = (r0 as u32) + (q4_level as u32);
    proof {
        assert(u <= 510u32 ==> (u >> 4u32) <= 31u32 && ((u & 15u32) < 16u32)) by (bit_vector);
    }
    let k: u32 = u >> 4;
    let r: i128 = (u & 15) as i128;
    let loc_q8: i128 = (qi as i128) * 256i128 - (u_q8_i as i128);
    let factor: i128 = 16i128 + r;
    proof {
        assert(
            -0x101_0000_0000_0000_0000i128 <= loc_q8
                && loc_q8 <= 0x101_0000_0000_0000_0000i128
        ) by (nonlinear_arith)
            requires i64::MIN <= qi <= i64::MAX, i64::MIN <= u_q8_i <= i64::MAX,
                     loc_q8 == (qi as i128) * 256i128 - (u_q8_i as i128);
        assert(
            -0x2000_0000_0000_0000_0000i128 <= loc_q8 * factor
                && loc_q8 * factor <= 0x2000_0000_0000_0000_0000i128
        ) by (nonlinear_arith)
            requires
                -0x101_0000_0000_0000_0000i128 <= loc_q8 <= 0x101_0000_0000_0000_0000i128,
                16 <= factor <= 31;
        assert(
            -0x2000_0000_0000_0000_0000i128 <= (loc_q8 * factor)
                && (loc_q8 * factor) <= 0x2000_0000_0000_0000_0000i128
                && k <= 31u32
            ==> (
                -0x1000_0000_0000_0000_0000_0000_0000i128 <= ((mul(loc_q8, factor)) << k)
                && ((mul(loc_q8, factor)) << k) <= 0x1000_0000_0000_0000_0000_0000_0000i128
            )
        ) by (bit_vector);
    }
    let prod_f: i128 = loc_q8 * factor;
    let shifted: i128 = (prod_f << k) >> 4u32;
    let dc_q8: i128 = (f_dc as i128) * 256i128;
    let lo_c: i128 = (i64::MIN as i128) / 2;
    let hi_c: i128 = (i64::MAX as i128) / 2;
    if shifted < lo_c + dc_q8 {
        lo_c as i64
    } else if shifted > hi_c + dc_q8 {
        hi_c as i64
    } else {
        (shifted - dc_q8) as i64
    }
}

#[verifier::opaque]
pub open spec fn int_dither_recon_wide_rev0_spec(dt: Rev0Dtype, q: i64, step: u64, d: i64) -> i128 {
    let w = dt.bit_width_spec();
    let s_int: int = step as int;
    if dt.is_unsigned_int_spec() {
        let max_u: int = dt.width_mask_spec() as int;
        let max_qu: int = (max_u + (s_int / 2)) / s_int;
        let mid: int = max_qu / 2;
        let hi_q: int = max_qu + 2;
        let raw_qu: int = (q as int) + mid;
        let qu: int = if raw_qu < -2 {
            -2
        } else if raw_qu > hi_q {
            hi_q
        } else {
            raw_qu
        };
        (qu * s_int - (d as int)) as i128
    } else {
        let w1: u32 = (w - 1) as u32;
        let half_u: int = (1u128 << w1) as int;
        let hq_u: int = half_u / s_int;
        let q_cap: int = hq_u + 2;
        let qi: int = q as int;
        let qc: int = if qi < -q_cap {
            -q_cap
        } else if qi > q_cap {
            q_cap
        } else {
            qi
        };
        (qc * s_int - (d as int)) as i128
    }
}

/// Unclipped `i128` signed reconstruction for arbitrary `1..=64`-bit integer odd-step dither.
/// Guards `u128` software divisions behind native `u64` fast paths (`<= 62`-bit unsigned and all `1..=64`-bit signed).
#[cfg_attr(verus_only, verifier::rlimit(50))]
#[inline(always)]
pub(crate) fn int_dither_recon_wide_rev0(dt: Rev0Dtype, q: i64, step: u64, d: i64) -> (res: i128)
    requires
        dt.is_canonical_spec(),
        !dt.is_float_spec(),
        step >= 1,
    ensures
        res == int_dither_recon_wide_rev0_spec(dt, q, step, d),
{
    proof { reveal(int_dither_recon_wide_rev0_spec); }
    let w = dt.bit_width();
    let s128: i128 = step as i128;
    if dt.is_unsigned_int() {
        let wm = dt.width_mask();
        let step_u: u128 = step as u128;
        let num_u: u128 = (wm as u128) + (step_u / 2);
        let max_qu: u128 = if w <= 62 {
            proof {
                assert(
                    wm <= 0x3FFF_FFFF_FFFF_FFFFu64
                    && (step >> 1u64) <= 0x7FFF_FFFF_FFFF_FFFFu64
                ) by (bit_vector)
                    requires
                        1u32 <= w && w <= 62u32,
                        wm == if w == 64u32 { u64::MAX } else { sub(1u64 << w, 1u64) };
                assert((wm as nat) + ((step >> 1u64) as nat) <= u64::MAX as nat);
                assert(((step >> 1u64) as int) == (step as int) / 2) by (bit_vector);
            }
            let num64: u64 = wm + (step >> 1);
            let mq64: u64 = num64 / step;
            proof {
                assert((num64 as int) == (num_u as int));
                assert((mq64 as int) == (num_u as int) / (step_u as int));
            }
            mq64 as u128
        } else {
            num_u / step_u
        };
        proof {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(num_u as int, step_u as int);
            assert((max_qu as int) * (step_u as int) <= (num_u as int)) by (nonlinear_arith)
                requires
                    max_qu as int == (num_u as int) / (step_u as int),
                    num_u as int == (step_u as int) * (max_qu as int) + ((num_u as int) % (step_u as int)),
                    ((num_u as int) % (step_u as int)) >= 0;
            vstd::arithmetic::div_mod::lemma_div_is_ordered(
                num_u as int,
                0x1_8000_0000_0000_0000int,
                step_u as int,
            );
            vstd::arithmetic::div_mod::lemma_div_nonincreasing(
                0x1_8000_0000_0000_0000int,
                step_u as int,
            );
            assert(max_qu <= 0x1_8000_0000_0000_0000u128);
        }
        let mid: i128 = (max_qu >> 1u32) as i128;
        proof {
            assert((max_qu >> 1u32) == max_qu / 2u128) by (bit_vector);
        }
        let hi_q: i128 = (max_qu as i128) + 2;
        let raw_qu: i128 = (q as i128) + mid;
        let qu: i128 = if raw_qu < -2 {
            -2
        } else if raw_qu > hi_q {
            hi_q
        } else {
            raw_qu
        };
        proof {
            assert(
                -0x2_0000_0000_0000_0000i128 <= qu * s128
                && qu * s128 <= 0x4_0000_0000_0000_0000i128
            ) by (nonlinear_arith)
                requires
                    -2 <= qu <= (max_qu as int) + 2,
                    1 <= s128 <= 0x1_0000_0000_0000_0000i128,
                    (max_qu as int) * (s128 as int) <= 0x1_8000_0000_0000_0000int;
        }
        (qu * s128) - (d as i128)
    } else {
        let w1: u32 = w - 1;
        let half64: u64 = 1u64 << w1;
        proof {
            assert((1u64 << w1) as u128 == (1u128 << w1) && half64 <= 0x8000_0000_0000_0000u64)
                by (bit_vector)
                requires w1 <= 63u32, half64 == (1u64 << w1);
        }
        // Division-free signed fast path: whenever `|q| * step <= half64`, mathematically
        // `|q| <= half64 / step < q_cap`, so `qc == q` without executing a 64-bit division!
        if q >= -0xFFFF_FFFFi64 && q <= 0xFFFF_FFFFi64 && step <= 0xFFFF_FFFFu64 {
            let q_abs: u64 = if q >= 0 { q as u64 } else { (0i64 - q) as u64 };
            proof {
                assert((q_abs as nat) * (step as nat) <= (u64::MAX as nat)) by (nonlinear_arith)
                    requires q_abs <= 0xFFFF_FFFFu64, step <= 0xFFFF_FFFFu64;
            }
            let prod64: u64 = q_abs * step;
            if prod64 <= half64 {
                proof {
                    let half_u: u128 = half64 as u128;
                    let step_u: u128 = step as u128;
                    let hq_u: u128 = half_u / step_u;
                    assert(((q_abs as int) * (step as int)) / (step as int) == q_abs as int) by (nonlinear_arith)
                        requires step >= 1, q_abs >= 0;
                    vstd::arithmetic::div_mod::lemma_div_is_ordered(
                        (q_abs as int) * (step as int),
                        half_u as int,
                        step_u as int,
                    );
                    assert((q_abs as int) <= (hq_u as int));
                    assert(-((hq_u as int) + 2) <= (q as int) && (q as int) <= (hq_u as int) + 2);
                    assert(
                        -0x1_0000_0000_0000_0000i128 <= (q as i128) * s128
                        && (q as i128) * s128 <= 0x1_0000_0000_0000_0000i128
                    ) by (nonlinear_arith)
                        requires -0xFFFF_FFFFi64 <= q <= 0xFFFF_FFFFi64, 1 <= s128 <= 0xFFFF_FFFFi128;
                }
                return ((q as i128) * s128) - (d as i128);
            }
        }
        let hq64: u64 = half64 / step;
        let hq_u: u128 = hq64 as u128;
        let q_cap_u: u128 = hq_u + 2;
        proof {
            let half_u: u128 = half64 as u128;
            let step_u: u128 = step as u128;
            assert((hq_u as int) == (half_u as int) / (step_u as int));
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(half_u as int, step_u as int);
            assert((hq_u as int) * (step_u as int) <= (half_u as int)) by (nonlinear_arith)
                requires
                    hq_u as int == (half_u as int) / (step_u as int),
                    half_u as int == (step_u as int) * (hq_u as int) + ((half_u as int) % (step_u as int)),
                    ((half_u as int) % (step_u as int)) >= 0;
            vstd::arithmetic::div_mod::lemma_div_nonincreasing(half_u as int, step_u as int);
            assert(q_cap_u <= 0x8000_0000_0000_0002u128);
        }
        let q_cap: i128 = q_cap_u as i128;
        let q128: i128 = q as i128;
        let qc: i128 = if q128 < -q_cap {
            -q_cap
        } else if q128 > q_cap {
            q_cap
        } else {
            q128
        };
        proof {
            assert(
                -0x3_0000_0000_0000_0000i128 <= qc * s128
                && qc * s128 <= 0x3_0000_0000_0000_0000i128
            ) by (nonlinear_arith)
                requires
                    -((hq_u as int) + 2) <= qc <= (hq_u as int) + 2,
                    1 <= s128 <= 0x1_0000_0000_0000_0000i128,
                    (hq_u as int) * (s128 as int) <= 0x8000_0000_0000_0000int;
        }
        (qc * s128) - (d as i128)
    }
}

#[verifier::opaque]
pub open spec fn int_dither_recon_rev0_spec(dt: Rev0Dtype, q: i64, step: u64, d: i64) -> u64 {
    if step <= 1 {
        int_signed_to_raw_rev0_spec(dt, q)
    } else {
        let v = int_dither_recon_wide_rev0_spec(dt, q, step, d);
        if dt.is_unsigned_int_spec() {
            let wm = dt.width_mask_spec();
            if v <= 0 {
                0u64
            } else if v >= (wm as i128) {
                wm
            } else {
                (v as u64) & wm
            }
        } else {
            let w1: u32 = (dt.bit_width_spec() - 1) as u32;
            let half: int = (1u128 << w1) as int;
            let lo_s: int = -half;
            let hi_s: int = half - 1;
            let clamped_s: i64 = if (v as int) <= lo_s {
                lo_s as i64
            } else if (v as int) >= hi_s {
                hi_s as i64
            } else {
                v as i64
            };
            int_signed_to_raw_rev0_spec(dt, clamped_s)
        }
    }
}

/// Clamped native-`Rev0Dtype` (`1..=64`-bit) integer odd-step subtractive dither reconstruction.
#[inline(always)]
pub(crate) fn int_dither_recon_rev0(dt: Rev0Dtype, q: i64, step: u64, d: i64) -> (res: u64)
    requires
        dt.is_canonical_spec(),
        !dt.is_float_spec(),
    ensures
        (res & dt.width_mask_spec()) == res,
        res == int_dither_recon_rev0_spec(dt, q, step, d),
{
    proof { reveal(int_dither_recon_rev0_spec); }
    if step <= 1 {
        return int_signed_to_raw_rev0(dt, q);
    }
    let v = int_dither_recon_wide_rev0(dt, q, step, d);
    if dt.is_unsigned_int() {
        let wm = dt.width_mask();
        let max_u: i128 = wm as i128;
        let clamped_u: u64 = if v <= 0 {
            0u64
        } else if v >= max_u {
            wm
        } else {
            #[cfg_attr(verus_only, verifier::truncate)]
            let vu = v as u64;
            vu & wm
        };
        proof {
            assert((0u64 & wm) == 0u64 && (wm & wm) == wm && (((v as u64) & wm) & wm) == ((v as u64) & wm))
                by (bit_vector);
        }
        clamped_u
    } else {
        let w = dt.bit_width();
        let w1: u32 = w - 1;
        proof {
            assert((1u128 << w1) >= 1u128 && (1u128 << w1) <= 0x8000_0000_0000_0000u128)
                by (bit_vector)
                requires w1 <= 63u32;
        }
        let half: i128 = (1u128 << w1) as i128;
        let lo_s: i128 = 0i128 - half;
        let hi_s: i128 = half - 1;
        let clamped_s: i64 = if v <= lo_s {
            #[cfg_attr(verus_only, verifier::truncate)]
            let r = lo_s as i64;
            r
        } else if v >= hi_s {
            #[cfg_attr(verus_only, verifier::truncate)]
            let r = hi_s as i64;
            r
        } else {
            #[cfg_attr(verus_only, verifier::truncate)]
            let r = v as i64;
            r
        };
        int_signed_to_raw_rev0(dt, clamped_s)
    }
}

pub open spec fn int_dither_step_qcap_rev0_spec(dt: Rev0Dtype, step: u64) -> u64 {
    if step <= 1 || dt.bit_width_spec() > 32 || step > 0xFFFF_FFFFu64 {
        0u64
    } else if dt.is_unsigned_int_spec() {
        let wm = dt.width_mask_spec();
        (((wm as int) + ((step / 2u64) as int)) / (step as int)) as u64
    } else {
        let w1: u32 = (dt.bit_width_spec() - 1) as u32;
        ((1u64 << w1) / step) as u64
    }
}

/// Precompute the division quotient `max_qu` (unsigned) or `hq` (signed) once per tile/slice
/// for `<= 32`-bit integers (`2 <= step <= 0xFFFF_FFFF`), eliminating per-pixel hardware divisions.
#[inline]
pub(crate) fn int_dither_step_qcap_rev0(dt: Rev0Dtype, step: u64) -> (qcap: u64)
    requires
        dt.is_canonical_spec(),
        !dt.is_float_spec(),
    ensures
        qcap == int_dither_step_qcap_rev0_spec(dt, step),
{
    let w = dt.bit_width();
    if step <= 1 || w > 32 || step > 0xFFFF_FFFFu64 {
        return 0u64;
    }
    if dt.is_unsigned_int() {
        let wm = dt.width_mask();
        proof {
            assert(wm <= 0xFFFF_FFFFu64) by (bit_vector)
                requires 1 <= w <= 32, wm == sub(1u64 << w, 1u64);
        }
        (wm + (step / 2)) / step
    } else {
        let w1: u32 = w - 1;
        proof {
            assert((1u64 << w1) <= 0x8000_0000u64) by (bit_vector)
                requires w1 <= 31u32;
        }
        (1u64 << w1) / step
    }
}

/// Division-free, pure-`i64` integer odd-step subtractive dither reconstruction for `<= 32`-bit
/// integers using a hoisted `qcap = int_dither_step_qcap_rev0(dt, step)`.
#[inline(always)]
pub(crate) fn int_dither_recon_precomp_rev0(
    dt: Rev0Dtype,
    q: i64,
    step: u64,
    d: i64,
    qcap: u64,
) -> (res: u64)
    requires
        dt.is_canonical_spec(),
        !dt.is_float_spec(),
        dt.bit_width_spec() <= 32,
        2 <= step <= 0xFFFF_FFFFu64,
        -0x1_0000_0000i64 <= d <= 0x1_0000_0000i64,
        qcap == int_dither_step_qcap_rev0_spec(dt, step),
    ensures
        (res & dt.width_mask_spec()) == res,
        res == int_dither_recon_rev0_spec(dt, q, step, d),
{
    proof {
        reveal(int_dither_recon_rev0_spec);
        reveal(int_dither_recon_wide_rev0_spec);
    }
    let w = dt.bit_width();
    let wm = dt.width_mask();
    let s64: i64 = step as i64;
    if dt.is_unsigned_int() {
        proof {
            assert(wm <= 0xFFFF_FFFFu64) by (bit_vector)
                requires 1 <= w <= 32, wm == sub(1u64 << w, 1u64);
            assert(qcap <= 0xFFFF_FFFFu64 && (qcap as int) * (step as int) <= (wm as int) + (step as int))
                by (nonlinear_arith)
                requires wm <= 0xFFFF_FFFFu64, 2 <= step <= 0xFFFF_FFFFu64,
                         qcap as int == ((wm as int) + ((step / 2u64) as int)) / (step as int);
            assert((qcap >> 1u32) == qcap / 2u64 && ((qcap as u128) / 2u128) == ((qcap / 2u64) as u128))
                by (bit_vector);
        }
        let mid: i64 = (qcap >> 1u32) as i64;
        let hi_q: i64 = (qcap as i64) + 2;
        let lo_in: i64 = -2 - mid;
        let hi_in: i64 = hi_q - mid;
        let qu: i64 = if q < lo_in {
            -2
        } else if q > hi_in {
            hi_q
        } else {
            q + mid
        };
        proof {
            assert(-0x2_0000_0000i64 <= qu * s64 && qu * s64 <= 0x4_0000_0000i64) by (nonlinear_arith)
                requires -2 <= qu <= hi_q, hi_q == (qcap as i64) + 2,
                         (qcap as int) * (s64 as int) <= 0x2_0000_0000int,
                         2 <= s64 <= 0xFFFF_FFFFi64;
        }
        let v64: i64 = qu * s64 - d;
        let wm64: i64 = wm as i64;
        let clamped_u: u64 = if v64 <= 0 {
            0u64
        } else if v64 >= wm64 {
            wm
        } else {
            (v64 as u64) & wm
        };
        proof {
            assert((0u64 & wm) == 0u64 && (wm & wm) == wm && (((v64 as u64) & wm) & wm) == ((v64 as u64) & wm))
                by (bit_vector);
        }
        clamped_u
    } else {
        let w1: u32 = w - 1;
        proof {
            assert((1u64 << w1) >= 1u64 && (1u64 << w1) <= 0x8000_0000u64
                && ((1u64 << w1) as u128) == (1u128 << w1)) by (bit_vector)
                requires w1 <= 31u32;
            assert(qcap <= 0x4000_0000u64 && (qcap as int) * (step as int) <= 0x8000_0000int)
                by (nonlinear_arith)
                requires 2 <= step <= 0xFFFF_FFFFu64, qcap == (1u64 << w1) / step, (1u64 << w1) <= 0x8000_0000u64;
        }
        let q_cap: i64 = (qcap as i64) + 2;
        let qc: i64 = if q < -q_cap {
            -q_cap
        } else if q > q_cap {
            q_cap
        } else {
            q
        };
        proof {
            assert(-0x3_0000_0000i64 <= qc * s64 && qc * s64 <= 0x3_0000_0000i64) by (nonlinear_arith)
                requires -q_cap <= qc <= q_cap, q_cap == (qcap as i64) + 2,
                         (qcap as int) * (s64 as int) <= 0x8000_0000int,
                         2 <= s64 <= 0xFFFF_FFFFi64;
        }
        let v64: i64 = qc * s64 - d;
        let half: i64 = (1u64 << w1) as i64;
        let lo_s: i64 = -half;
        let hi_s: i64 = half - 1;
        let clamped_s: i64 = if v64 <= lo_s {
            lo_s
        } else if v64 >= hi_s {
            hi_s
        } else {
            v64
        };
        int_signed_to_raw_rev0(dt, clamped_s)
    }
}

pub open spec fn round_div_odd_i128_rev0_spec(num: int, odd_step: int) -> int {
    let half = odd_step / 2;
    if num >= 0 {
        (num + half) / odd_step
    } else {
        -((-num + half) / odd_step)
    }
}

#[inline]
fn round_div_odd_i128_rev0(num: i128, odd_step: i128) -> (q: i128)
    requires
        1 <= odd_step <= (u64::MAX as i128),
        -0x4_0000_0000_0000_0000i128 <= num <= 0x4_0000_0000_0000_0000i128,
    ensures
        -0x5_0000_0000_0000_0000i128 <= q <= 0x5_0000_0000_0000_0000i128,
        q as int == round_div_odd_i128_rev0_spec(num as int, odd_step as int),
{
    let step64: u64 = odd_step as u64;
    let half = (step64 >> 1) as i128;
    proof {
        assert(((step64 >> 1u64) as int) == (odd_step as int) / 2) by (bit_vector)
            requires step64 as int == odd_step as int;
    }
    if num >= 0 {
        let sum = num + half;
        proof {
            vstd::arithmetic::div_mod::lemma_div_nonincreasing(sum as int, odd_step as int);
        }
        if sum <= (u64::MAX as i128) {
            let sum64: u64 = sum as u64;
            let q64: u64 = sum64 / step64;
            proof {
                assert((q64 as int) == (sum as int) / (odd_step as int));
            }
            q64 as i128
        } else {
            sum / odd_step
        }
    } else {
        let neg_num = 0i128 - num;
        let sum = neg_num + half;
        proof {
            vstd::arithmetic::div_mod::lemma_div_nonincreasing(sum as int, odd_step as int);
        }
        if sum <= (u64::MAX as i128) {
            let sum64: u64 = sum as u64;
            let q64: u64 = sum64 / step64;
            proof {
                assert((q64 as int) == (sum as int) / (odd_step as int));
            }
            0i128 - (q64 as i128)
        } else {
            0i128 - (sum / odd_step)
        }
    }
}

#[verifier::opaque]
pub open spec fn quantize_int_odd_step_rev0_spec(dt: Rev0Dtype, raw: u64, step: u64, d: i64) -> i64 {
    if step <= 1 {
        int_raw_to_signed_rev0_spec(dt, raw)
    } else {
        let s_int: int = step as int;
        if dt.is_unsigned_int_spec() {
            let wm = dt.width_mask_spec();
            let max_u: int = wm as int;
            let max_qu: int = (max_u + (s_int / 2)) / s_int;
            let mid: int = max_qu / 2;
            let shifted: int = ((raw & wm) as int) + (d as int);
            let qu = round_div_odd_i128_rev0_spec(shifted, s_int);
            ((qu - mid) as i128) as i64
        } else {
            let x: int = int_raw_to_signed_rev0_spec(dt, raw) as int;
            let q128 = round_div_odd_i128_rev0_spec(x + (d as int), s_int);
            (q128 as i128) as i64
        }
    }
}

#[inline]
pub(crate) fn quantize_int_odd_step_rev0(dt: Rev0Dtype, raw: u64, step: u64, d: i64) -> (res: i64)
    requires
        dt.is_canonical_spec(),
        !dt.is_float_spec(),
    ensures
        res == quantize_int_odd_step_rev0_spec(dt, raw, step, d),
{
    proof { reveal(quantize_int_odd_step_rev0_spec); }
    if step <= 1 {
        return int_raw_to_signed_rev0(dt, raw);
    }
    let s128: i128 = step as i128;
    if dt.is_unsigned_int() {
        let w = dt.bit_width();
        let wm = dt.width_mask();
        let max_u: u128 = wm as u128;
        let step_u: u128 = step as u128;
        let max_qu: u128 = if w <= 62 {
            proof {
                assert(
                    wm <= 0x3FFF_FFFF_FFFF_FFFFu64
                    && (step >> 1u64) <= 0x7FFF_FFFF_FFFF_FFFFu64
                ) by (bit_vector)
                    requires
                        1u32 <= w && w <= 62u32,
                        wm == if w == 64u32 { u64::MAX } else { sub(1u64 << w, 1u64) };
                assert((wm as nat) + ((step >> 1u64) as nat) <= u64::MAX as nat);
                assert(((step >> 1u64) as int) == (step as int) / 2) by (bit_vector);
            }
            let num64: u64 = wm + (step >> 1);
            let mq64: u64 = num64 / step;
            proof {
                assert((mq64 as int) == ((max_u + (step_u / 2)) as int) / (step_u as int));
            }
            mq64 as u128
        } else {
            (max_u + (step_u / 2)) / step_u
        };
        proof {
            vstd::arithmetic::div_mod::lemma_div_nonincreasing((max_u + (step_u / 2)) as int, step_u as int);
            assert((max_qu >> 1u32) == max_qu / 2u128) by (bit_vector);
        }
        let mid: i128 = (max_qu >> 1u32) as i128;
        let shifted: i128 = ((raw & wm) as i128) + (d as i128);
        let qu = round_div_odd_i128_rev0(shifted, s128);
        let diff = qu - mid;
        #[cfg_attr(verus_only, verifier::truncate)]
        let res = diff as i64;
        res
    } else {
        let x: i128 = int_raw_to_signed_rev0(dt, raw) as i128;
        let q128 = round_div_odd_i128_rev0(x + (d as i128), s128);
        #[cfg_attr(verus_only, verifier::truncate)]
        let res = q128 as i64;
        res
    }
}

#[verifier::opaque]
pub open spec fn int_step_elem_predict_q_spec(
    dt: Rev0Dtype,
    y_hat_q8: i64,
    x_dc: i64,
    step: u64,
    d: i64,
) -> (i64, u8, bool) {
    let w = dt.bit_width_spec();
    let x_cont_q8: int = (x_dc as int) * 256 + (y_hat_q8 as int);
    let dom_pair: (int, int) = if dt.is_unsigned_int_spec() {
        (0, dt.width_mask_spec() as int)
    } else {
        let w1: u32 = (w - 1) as u32;
        let half: int = (1u128 << w1) as int;
        (-half, half - 1)
    };
    let dom_lo: int = dom_pair.0;
    let dom_hi: int = dom_pair.1;
    let x_num: i128 = (x_cont_q8 + 128) as i128;
    let x_sh: int = (x_num >> 8u32) as int;
    let x_hat: int = if x_sh < dom_lo {
        dom_lo
    } else if x_sh > dom_hi {
        dom_hi
    } else {
        x_sh
    };
    let raw_pred: u64 = if dt.is_unsigned_int_spec() {
        (x_hat as i128) as u64
    } else {
        int_signed_to_raw_rev0_spec(dt, (x_hat as i128) as i64)
    };
    let q_hat = quantize_int_odd_step_rev0_spec(dt, raw_pred, step, d);
    if step <= 1 {
        (q_hat, 128u8, false)
    } else {
        let center_math: int = int_dither_recon_wide_rev0_spec(dt, q_hat, step, d) as int;
        let cm_safe: int = if center_math < -0x4_0000_0000_0000_0000int {
            -0x4_0000_0000_0000_0000int
        } else if center_math > 0x4_0000_0000_0000_0000int {
            0x4_0000_0000_0000_0000int
        } else {
            center_math
        };
        let diff_q8: int = x_cont_q8 - cm_safe * 256;
        let fq_raw: int = if diff_q8 >= 0 {
            ((diff_q8 as nat) / (step as nat)) as int
        } else {
            -((((0 - diff_q8) as nat) / (step as nat)) as int)
        };
        let f_q8: i64 = if fq_raw < -128 {
            -128i64
        } else if fq_raw > 127 {
            127i64
        } else {
            fq_raw as i64
        };
        let abs_f: i64 = if f_q8 < 0 { (0 - (f_q8 as int)) as i64 } else { f_q8 };
        let d_b: u8 = (128 - (abs_f as int)) as u8;
        (q_hat, d_b, f_q8 < 0)
    }
}

pub(crate) fn int_step_elem_predict_q(
    dt: Rev0Dtype,
    y_hat_q8: i64,
    x_dc: i64,
    step: u64,
    d: i64,
) -> (res: (i64, u8, bool))
    requires
        dt.is_canonical_spec(),
        !dt.is_float_spec(),
    ensures
        res.1 <= 128u8,
        res == int_step_elem_predict_q_spec(dt, y_hat_q8, x_dc, step, d),
{
    proof { reveal(int_step_elem_predict_q_spec); }
    let w = dt.bit_width();
    let x_cont_q8: i128 = (x_dc as i128) * 256i128 + (y_hat_q8 as i128);
    let (dom_lo, dom_hi): (i128, i128) = if dt.is_unsigned_int() {
        (0i128, dt.width_mask() as i128)
    } else {
        let w1: u32 = w - 1;
        proof {
            assert((1u128 << w1) >= 1u128 && (1u128 << w1) <= 0x8000_0000_0000_0000u128)
                by (bit_vector)
                requires w1 <= 63u32;
        }
        let half: i128 = (1u128 << w1) as i128;
        (0i128 - half, half - 1)
    };
    proof {
        assert(-0x101_0000_0000_0000_0000i128 <= x_cont_q8 <= 0x101_0000_0000_0000_0000i128)
            by (nonlinear_arith)
            requires x_cont_q8 == (x_dc as i128) * 256i128 + (y_hat_q8 as i128);
    }
    let x_num: i128 = x_cont_q8 + 128i128;
    let x_sh: i128 = x_num >> 8u32;
    let x_hat: i128 = if x_sh < dom_lo {
        dom_lo
    } else if x_sh > dom_hi {
        dom_hi
    } else {
        x_sh
    };
    let raw_pred: u64 = if dt.is_unsigned_int() {
        #[cfg_attr(verus_only, verifier::truncate)]
        let rp = x_hat as u64;
        rp
    } else {
        #[cfg_attr(verus_only, verifier::truncate)]
        let xs = x_hat as i64;
        int_signed_to_raw_rev0(dt, xs)
    };
    let q_hat = quantize_int_odd_step_rev0(dt, raw_pred, step, d);
    if step <= 1 {
        return (q_hat, 128u8, false);
    }
    let center_math = int_dither_recon_wide_rev0(dt, q_hat, step, d);
    let cm_safe: i128 = if center_math < -0x4_0000_0000_0000_0000i128 {
        -0x4_0000_0000_0000_0000i128
    } else if center_math > 0x4_0000_0000_0000_0000i128 {
        0x4_0000_0000_0000_0000i128
    } else {
        center_math
    };
    proof {
        assert(-0x400_0000_0000_0000_0000i128 <= cm_safe * 256i128 <= 0x400_0000_0000_0000_0000i128)
            by (nonlinear_arith)
            requires -0x4_0000_0000_0000_0000i128 <= cm_safe <= 0x4_0000_0000_0000_0000i128;
    }
    let diff_q8: i128 = x_cont_q8 - (cm_safe * 256i128);
    let step_u128: u128 = step as u128;
    let fq_raw: i128 = if diff_q8 >= 0 {
        let q_pos: u128 = if diff_q8 <= (u64::MAX as i128) {
            let d64: u64 = diff_q8 as u64;
            let q64: u64 = d64 / step;
            proof {
                assert((q64 as int) == (diff_q8 as int) / (step_u128 as int));
            }
            q64 as u128
        } else {
            (diff_q8 as u128) / step_u128
        };
        q_pos as i128
    } else {
        proof {
            assert(0i128 <= 0i128 - diff_q8 <= 0x600_0000_0000_0000_0000i128) by (nonlinear_arith)
                requires -0x101_0000_0000_0000_0000i128 <= x_cont_q8 <= 0x101_0000_0000_0000_0000i128,
                         -0x400_0000_0000_0000_0000i128 <= cm_safe * 256i128 <= 0x400_0000_0000_0000_0000i128,
                         diff_q8 == x_cont_q8 - (cm_safe * 256i128),
                         diff_q8 < 0;
        }
        let neg_d: u128 = (0i128 - diff_q8) as u128;
        let q_mag: u128 = if neg_d <= (u64::MAX as u128) {
            let d64: u64 = neg_d as u64;
            let q64: u64 = d64 / step;
            proof {
                assert((q64 as int) == (neg_d as int) / (step_u128 as int));
            }
            q64 as u128
        } else {
            neg_d / step_u128
        };
        proof {
            assert(q_mag <= neg_d) by (nonlinear_arith)
                requires step_u128 >= 2u128, q_mag as int == (neg_d as int) / (step_u128 as int);
        }
        0i128 - (q_mag as i128)
    };
    let f_q8: i64 = if fq_raw < -128 {
        -128i64
    } else if fq_raw > 127 {
        127i64
    } else {
        fq_raw as i64
    };
    let abs_f: i64 = if f_q8 < 0 { 0i64 - f_q8 } else { f_q8 };
    let d_b: u8 = (128i64 - abs_f) as u8;
    (q_hat, d_b, f_q8 < 0)
}

#[verifier::opaque]
pub open spec fn int_step_elem_recon_y_q8_spec(
    dt: Rev0Dtype,
    qi: i64,
    x_dc: i64,
    step: u64,
    d: i64,
) -> i64 {
    let xm: i64 = if step <= 1 {
        if dt.is_unsigned_int_spec() {
            int_signed_to_raw_rev0_spec(dt, qi) as i64
        } else {
            qi
        }
    } else {
        let r = int_dither_recon_rev0_spec(dt, qi, step, d);
        if dt.is_unsigned_int_spec() {
            r as i64
        } else {
            int_raw_to_signed_rev0_spec(dt, r)
        }
    };
    sat_mul_256_i64_spec(sat_sub_i64_spec(xm, x_dc))
}

#[inline]
pub(crate) fn int_step_elem_recon_y_q8(
    dt: Rev0Dtype,
    qi: i64,
    x_dc: i64,
    step: u64,
    d: i64,
) -> (res: i64)
    requires
        dt.is_canonical_spec(),
        !dt.is_float_spec(),
    ensures
        res == int_step_elem_recon_y_q8_spec(dt, qi, x_dc, step, d),
{
    proof { reveal(int_step_elem_recon_y_q8_spec); }
    let xm: i64 = if step <= 1 {
        if dt.is_unsigned_int() {
            #[cfg_attr(verus_only, verifier::truncate)]
            let ru = int_signed_to_raw_rev0(dt, qi) as i64;
            ru
        } else {
            qi
        }
    } else {
        let r = int_dither_recon_rev0(dt, qi, step, d);
        if dt.is_unsigned_int() {
            #[cfg_attr(verus_only, verifier::truncate)]
            let ru = r as i64;
            ru
        } else {
            int_raw_to_signed_rev0(dt, r)
        }
    };
    sat_mul_256_i64(sat_sub_i64(xm, x_dc))
}

pub enum Rev0DitherScaleSpec {
    Uniform,
    FloatQ4 {
        q4_levels: Seq<u8>,
        r0: u8,
    },
    IntStep {
        dt: Rev0Dtype,
        steps: Seq<u64>,
        d_vec: Seq<i64>,
    },
}

pub enum Rev0DitherScale<'a> {
    Uniform,
    FloatQ4 {
        q4_levels: &'a [u8],
        r0: u8,
    },
    IntStep {
        dt: Rev0Dtype,
        steps: &'a [u64],
        d_vec: &'a [i64],
    },
}

impl<'a> Copy for Rev0DitherScale<'a> {}
impl<'a> Clone for Rev0DitherScale<'a> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a> Rev0DitherScale<'a> {
    pub open spec fn spec_view(self) -> Rev0DitherScaleSpec {
        match self {
            Self::Uniform => Rev0DitherScaleSpec::Uniform,
            Self::FloatQ4 { q4_levels, r0 } => Rev0DitherScaleSpec::FloatQ4 {
                q4_levels: q4_levels@,
                r0,
            },
            Self::IntStep { dt, steps, d_vec } => Rev0DitherScaleSpec::IntStep {
                dt,
                steps: steps@,
                d_vec: d_vec@,
            },
        }
    }

    pub open spec fn wf(self, n: nat) -> bool {
        match self {
            Self::Uniform => true,
            Self::FloatQ4 { q4_levels, .. } => q4_levels@.len() == n,
            Self::IntStep { dt, steps, d_vec } => {
                dt.is_canonical_spec()
                    && !dt.is_float_spec()
                    && steps@.len() == n
                    && d_vec@.len() == n
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn eval_scale_predict_q_rev0_spec(
    scale: Rev0DitherScaleSpec,
    idx: int,
    y_hat_q8: i64,
    u_q8_i: i64,
    elem_dc: i64,
) -> (i64, u8, bool) {
    match scale {
        Rev0DitherScaleSpec::Uniform => uniform_q8_predict_q_spec(y_hat_q8, u_q8_i),
        Rev0DitherScaleSpec::FloatQ4 { q4_levels, r0 } => {
            float_q4_elem_predict_q_spec(y_hat_q8, u_q8_i, elem_dc, r0, q4_levels[idx])
        }
        Rev0DitherScaleSpec::IntStep { dt, steps, d_vec } => {
            int_step_elem_predict_q_spec(dt, y_hat_q8, elem_dc, steps[idx], d_vec[idx])
        }
    }
}

#[inline(always)]
fn eval_scale_predict_q_rev0<'a>(
    scale: Rev0DitherScale<'a>,
    idx: usize,
    n: usize,
    y_hat_q8: i64,
    u_q8_i: i64,
    elem_dc: i64,
) -> (res: (i64, u8, bool))
    requires
        idx < n,
        scale.wf(n as nat),
    ensures
        res.1 <= 128u8,
        res == eval_scale_predict_q_rev0_spec(scale.spec_view(), idx as int, y_hat_q8, u_q8_i, elem_dc),
{
    proof { reveal(eval_scale_predict_q_rev0_spec); }
    match scale {
        Rev0DitherScale::Uniform => uniform_q8_predict_q(y_hat_q8, u_q8_i),
        Rev0DitherScale::FloatQ4 { q4_levels, r0 } => {
            float_q4_elem_predict_q(y_hat_q8, u_q8_i, elem_dc, r0, q4_levels[idx])
        }
        Rev0DitherScale::IntStep { dt, steps, d_vec } => {
            int_step_elem_predict_q(dt, y_hat_q8, elem_dc, steps[idx], d_vec[idx])
        }
    }
}

#[verifier::opaque]
pub open spec fn eval_scale_recon_y_q8_rev0_spec(
    scale: Rev0DitherScaleSpec,
    idx: int,
    qi: i64,
    u_q8_i: i64,
    elem_dc: i64,
) -> i64 {
    match scale {
        Rev0DitherScaleSpec::Uniform => sat_sub_i64_spec(sat_mul_256_i64_spec(qi), u_q8_i),
        Rev0DitherScaleSpec::FloatQ4 { q4_levels, r0 } => {
            float_q4_elem_recon_y_q8_spec(qi, u_q8_i, elem_dc, r0, q4_levels[idx])
        }
        Rev0DitherScaleSpec::IntStep { dt, steps, d_vec } => {
            int_step_elem_recon_y_q8_spec(dt, qi, elem_dc, steps[idx], d_vec[idx])
        }
    }
}

#[inline(always)]
fn eval_scale_recon_y_q8_rev0<'a>(
    scale: Rev0DitherScale<'a>,
    idx: usize,
    n: usize,
    qi: i64,
    u_q8_i: i64,
    elem_dc: i64,
) -> (res: i64)
    requires
        idx < n,
        scale.wf(n as nat),
    ensures
        res == eval_scale_recon_y_q8_rev0_spec(scale.spec_view(), idx as int, qi, u_q8_i, elem_dc),
{
    proof { reveal(eval_scale_recon_y_q8_rev0_spec); }
    match scale {
        Rev0DitherScale::Uniform => sat_sub_i64(sat_mul_256_i64(qi), u_q8_i),
        Rev0DitherScale::FloatQ4 { q4_levels, r0 } => {
            float_q4_elem_recon_y_q8(qi, u_q8_i, elem_dc, r0, q4_levels[idx])
        }
        Rev0DitherScale::IntStep { dt, steps, d_vec } => {
            int_step_elem_recon_y_q8(dt, qi, elem_dc, steps[idx], d_vec[idx])
        }
    }
}

pub open spec fn pipe_band_index_spec(d_bound: u8) -> usize {
    if d_bound <= 8 {
        0
    } else if d_bound <= 32 {
        1
    } else {
        2
    }
}

#[inline]
pub(crate) fn pipe_band_index(d_bound: u8) -> (b: usize)
    ensures
        b < 3,
        b == pipe_band_index_spec(d_bound),
{
    if d_bound <= 8 {
        0
    } else if d_bound <= 32 {
        1
    } else {
        2
    }
}

#[verifier::opaque]
pub open spec fn decode_dither_scalar_dc_spec(bb: Seq<nat>, pos: int) -> Option<(i64, int)> {
    if pos < 0 || pos + 1 > bb.len() {
        None
    } else if bb[pos] == 0 {
        Some((0i64, pos + 1))
    } else {
        match decode_signed_subexp_spec(bb, pos + 1, 4, 64) {
            Some((sv, p1)) => {
                if sv == i64::MAX {
                    None
                } else {
                    let v: i64 = if sv >= 0 { (sv + 1) as i64 } else { sv };
                    Some((v, p1))
                }
            }
            None => None,
        }
    }
}

#[inline]
pub(crate) fn read_dither_scalar_dc(
    reader: &mut BitReader<'_>,
) -> (res: Result<i64, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(v) => {
                decode_dither_scalar_dc_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                ) == Some((v, final(reader).pos() as int))
            }
            Err(_) => {
                decode_dither_scalar_dc_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_dither_scalar_dc_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    if !reader.read_bit()? {
        Ok(0)
    } else {
        let sv = read_signed_subexp(reader, 4, 64)?;
        if sv >= 0 {
            match sv.checked_add(1) {
                Some(v) => Ok(v),
                None => Err(LpcodecError::InvalidHeader("scalar_dc overflow")),
            }
        } else {
            Ok(sv)
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_dither_eff_w_spec(bb: Seq<nat>, pos: int) -> Option<(u32, int)> {
    match decode_unsigned_subexp_spec(bb, pos, 2, 6) {
        Some((ew_m2, p1)) => {
            let ew: u32 = ((ew_m2 as int) + 2) as u32;
            if ew > 64 {
                None
            } else {
                Some((ew, p1))
            }
        }
        None => None,
    }
}

#[inline]
pub(crate) fn read_dither_eff_w(reader: &mut BitReader<'_>) -> (res: Result<u32, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(ew) => {
                2 <= ew <= 64
                && decode_dither_eff_w_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                ) == Some((ew, final(reader).pos() as int))
            }
            Err(_) => {
                decode_dither_eff_w_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_dither_eff_w_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let ew_m2 = read_unsigned_subexp(reader, 2, 6)?;
    proof {
        lemma_pow2_eq_u64_shift(6);
        assert((1u64 << 6u32) == 64u64) by (bit_vector);
    }
    let ew: u32 = (ew_m2 as u32) + 2;
    if ew > 64 {
        return Err(LpcodecError::InvalidHeader("invalid dither residual width"));
    }
    Ok(ew)
}

pub open spec fn k_hdr_bits_rev0_spec(eff_w: u32) -> u32 {
    ceil_log2_small_spec(eff_w as usize)
}

#[inline]
pub(crate) fn k_hdr_bits_rev0(eff_w: u32) -> (kh: u32)
    requires
        2 <= eff_w <= 64,
    ensures
        1 <= kh <= 6,
        kh == k_hdr_bits_rev0_spec(eff_w),
{
    ceil_log2_small(eff_w as usize)
}

pub open spec fn pipe_len_k_for_n_rev0_spec(n: usize) -> u32 {
    if n < 32 { 3 }
    else if n < 64 { 3 }
    else if n < 128 { 4 }
    else if n < 256 { 5 }
    else if n < 512 { 6 }
    else if n < 1024 { 7 }
    else if n < 2048 { 8 }
    else if n < 4096 { 9 }
    else if n < 8192 { 10 }
    else if n < 16384 { 11 }
    else { 12 }
}

#[inline]
pub(crate) fn pipe_len_k_for_n_rev0(n: usize) -> (kl: u32)
    ensures
        3 <= kl <= 12,
        kl == pipe_len_k_for_n_rev0_spec(n),
{
    if n < 32 { 3 }
    else if n < 64 { 3 }
    else if n < 128 { 4 }
    else if n < 256 { 5 }
    else if n < 512 { 6 }
    else if n < 1024 { 7 }
    else if n < 2048 { 8 }
    else if n < 4096 { 9 }
    else if n < 8192 { 10 }
    else if n < 16384 { 11 }
    else { 12 }
}

#[verifier::opaque]
pub open spec fn decode_pipe_band_len_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    k_len: u32,
) -> Option<(usize, int)> {
    if pos < 0 || pos + 1 > bb.len() {
        None
    } else if bb[pos] == 0 {
        Some((0usize, pos + 1))
    } else {
        match decode_unsigned_subexp_spec(bb, pos + 1, k_len, 28) {
            Some((m1, p1)) => Some((((m1 as nat) + 1) as usize, p1)),
            None => None,
        }
    }
}

#[inline]
pub(crate) fn read_pipe_band_len_rev0(
    reader: &mut BitReader<'_>,
    k_len: u32,
) -> (res: Result<usize, LpcodecError>)
    requires
        old(reader).wf(),
        3 <= k_len <= 12,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(bl) => {
                bl <= 0x1000_0000usize
                && decode_pipe_band_len_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    k_len,
                ) == Some((bl, final(reader).pos() as int))
            }
            Err(_) => {
                decode_pipe_band_len_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    k_len,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_pipe_band_len_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    if !reader.read_bit()? {
        Ok(0)
    } else {
        let m1 = read_unsigned_subexp(reader, k_len, 28)?;
        proof {
            lemma_pow2_eq_u64_shift(28);
            assert((1u64 << 28u32) == 0x1000_0000u64) by (bit_vector);
        }
        Ok((m1 as usize) + 1)
    }
}

pub enum PipeBandSpec {
    AllZero,
    Rlc {
        pos: int,
        end_pos: int,
        rem_after_pending: usize,
        zero_rem: u64,
        has_pending: bool,
        pending_nz: i64,
        k_run: u32,
        all_plus_one: bool,
        k_mag: u32,
        eff_w: u32,
    },
    Dense {
        pos: int,
        end_pos: int,
        orient: bool,
        use_rice: bool,
        k_dense: u32,
        eff_w: u32,
    },
}

#[verifier::opaque]
pub open spec fn pipe_wrap_neg_i64_spec(v: i64) -> i64 {
    (sub(0u64, v as u64)) as i64
}

#[inline]
fn pipe_wrap_neg_i64(v: i64) -> (res: i64)
    ensures
        res == pipe_wrap_neg_i64_spec(v),
{
    proof { reveal(pipe_wrap_neg_i64_spec); }
    #[cfg_attr(verus_only, verifier::truncate)]
    let vu = v as u64;
    let ru = 0u64.wrapping_sub(vu);
    #[cfg_attr(verus_only, verifier::truncate)]
    let r = ru as i64;
    proof {
        assert((sub(0u64, vu) as int) == (((0int - (vu as int)) % 0x1_0000_0000_0000_0000int + 0x1_0000_0000_0000_0000int) % 0x1_0000_0000_0000_0000int))
            by (bit_vector);
    }
    r
}

#[verifier::opaque]
pub open spec fn pipe_band_init_spec(
    bb: Seq<nat>,
    start_pos: int,
    bit_len: usize,
    end_pos: usize,
    eff_w: u32,
    k_hdr: u32,
) -> Option<PipeBandSpec> {
    if bit_len == 0 {
        Some(PipeBandSpec::AllZero)
    } else if start_pos < 0 || start_pos + 1 > bb.len() {
        None
    } else if bb[start_pos] != 0 {
        match decode_unsigned_subexp_spec(bb, start_pos + 1, 3, 24) {
            None => None,
            Some((num_nz_m1_u64, p1)) => {
                let num_nz_m1: usize = num_nz_m1_u64 as usize;
                match decode_unsigned_subexp_spec(bb, p1, 2, 5) {
                    None => None,
                    Some((kr_u64, p2)) => {
                        let k_run: u32 = kr_u64 as u32;
                        if k_run >= PIPE_RUN_WIDTH || p2 < 0 || p2 + 1 > bb.len() {
                            None
                        } else {
                            let all_plus_one = bb[p2] != 0;
                            let km_opt: Option<(u32, int)> = if all_plus_one {
                                Some((0u32, p2 + 1))
                            } else if p2 + 1 + (k_hdr as int) > bb.len() {
                                None
                            } else {
                                let km = wbits(bb, p2 + 1, k_hdr as nat) as u32;
                                if km >= eff_w {
                                    None
                                } else {
                                    Some((km, p2 + 1 + (k_hdr as int)))
                                }
                            };
                            match km_opt {
                                None => None,
                                Some((k_mag, p3)) => {
                                    match decode_unsigned_subexp_spec(bb, p3, k_run, PIPE_RUN_WIDTH) {
                                        None => None,
                                        Some((first_run, p4)) => {
                                            let fv_opt: Option<(i64, int)> = if all_plus_one {
                                                Some((1i64, p4))
                                            } else {
                                                match decode_signed_subexp_spec(bb, p4, k_mag, eff_w) {
                                                    None => None,
                                                    Some((ev, p5)) => {
                                                        if ev == i64::MAX {
                                                            None
                                                        } else {
                                                            let fv: i64 = if ev >= 0 { (ev + 1) as i64 } else { ev };
                                                            Some((fv, p5))
                                                        }
                                                    }
                                                }
                                            };
                                            match fv_opt {
                                                None => None,
                                                Some((first_val, p5)) => {
                                                    if p5 > (end_pos as int) {
                                                        None
                                                    } else {
                                                        Some(PipeBandSpec::Rlc {
                                                            pos: p5,
                                                            end_pos: end_pos as int,
                                                            rem_after_pending: num_nz_m1,
                                                            zero_rem: first_run,
                                                            has_pending: true,
                                                            pending_nz: first_val,
                                                            k_run,
                                                            all_plus_one,
                                                            k_mag,
                                                            eff_w,
                                                        })
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    } else if start_pos + 3 + (k_hdr as int) > bb.len() {
        None
    } else {
        let orient = bb[start_pos + 1] != 0;
        let use_rice = bb[start_pos + 2] != 0;
        let k_dense = wbits(bb, start_pos + 3, k_hdr as nat) as u32;
        let p_end = start_pos + 3 + (k_hdr as int);
        if k_dense >= eff_w || p_end > (end_pos as int) {
            None
        } else {
            Some(PipeBandSpec::Dense {
                pos: p_end,
                end_pos: end_pos as int,
                orient,
                use_rice,
                k_dense,
                eff_w,
            })
        }
    }
}

#[verifier::opaque]
pub open spec fn pipe_band_next_spec(
    bb: Seq<nat>,
    st: PipeBandSpec,
    flip_neg: bool,
) -> Option<(i64, PipeBandSpec)> {
    match st {
        PipeBandSpec::AllZero => Some((0i64, PipeBandSpec::AllZero)),
        PipeBandSpec::Rlc {
            pos,
            end_pos,
            rem_after_pending,
            zero_rem,
            has_pending,
            pending_nz,
            k_run,
            all_plus_one,
            k_mag,
            eff_w,
        } => {
            if !has_pending {
                Some((0i64, st))
            } else if zero_rem > 0 {
                Some((
                    0i64,
                    PipeBandSpec::Rlc {
                        pos,
                        end_pos,
                        rem_after_pending,
                        zero_rem: (zero_rem - 1) as u64,
                        has_pending,
                        pending_nz,
                        k_run,
                        all_plus_one,
                        k_mag,
                        eff_w,
                    },
                ))
            } else {
                let v_out: i64 = if flip_neg { pipe_wrap_neg_i64_spec(pending_nz) } else { pending_nz };
                if rem_after_pending > 0 {
                    let next_rem: usize = (rem_after_pending - 1) as usize;
                    match decode_unsigned_subexp_spec(bb, pos, k_run, PIPE_RUN_WIDTH) {
                        None => None,
                        Some((zr, p1)) => {
                            let pnz_opt: Option<(i64, int)> = if all_plus_one {
                                Some((1i64, p1))
                            } else {
                                match decode_signed_subexp_spec(bb, p1, k_mag, eff_w) {
                                    None => None,
                                    Some((ev, p2)) => {
                                        if ev == i64::MAX {
                                            None
                                        } else {
                                            let nv: i64 = if ev >= 0 { (ev + 1) as i64 } else { ev };
                                            Some((nv, p2))
                                        }
                                    }
                                }
                            };
                            match pnz_opt {
                                None => None,
                                Some((pnz, p2)) => {
                                    if p2 > end_pos {
                                        None
                                    } else {
                                        Some((
                                            v_out,
                                            PipeBandSpec::Rlc {
                                                pos: p2,
                                                end_pos,
                                                rem_after_pending: next_rem,
                                                zero_rem: zr,
                                                has_pending: true,
                                                pending_nz: pnz,
                                                k_run,
                                                all_plus_one,
                                                k_mag,
                                                eff_w,
                                            },
                                        ))
                                    }
                                }
                            }
                        }
                    }
                } else {
                    Some((
                        v_out,
                        PipeBandSpec::Rlc {
                            pos,
                            end_pos,
                            rem_after_pending: 0usize,
                            zero_rem: 0u64,
                            has_pending: false,
                            pending_nz,
                            k_run,
                            all_plus_one,
                            k_mag,
                            eff_w,
                        },
                    ))
                }
            }
        }
        PipeBandSpec::Dense {
            pos,
            end_pos,
            orient,
            use_rice,
            k_dense,
            eff_w,
        } => {
            let sym_opt = if use_rice {
                decode_rice_esc_spec(bb, pos, k_dense, eff_w)
            } else {
                decode_signed_subexp_spec(bb, pos, k_dense, eff_w)
            };
            match sym_opt {
                None => None,
                Some((v, p1)) => {
                    if p1 > end_pos {
                        None
                    } else {
                        let v_out: i64 = if orient && flip_neg { pipe_wrap_neg_i64_spec(v) } else { v };
                        Some((
                            v_out,
                            PipeBandSpec::Dense {
                                pos: p1,
                                end_pos,
                                orient,
                                use_rice,
                                k_dense,
                                eff_w,
                            },
                        ))
                    }
                }
            }
        }
    }
}

pub open spec fn pipe_band_finish_ok_spec(st: PipeBandSpec) -> bool {
    match st {
        PipeBandSpec::AllZero => true,
        PipeBandSpec::Rlc {
            pos,
            end_pos,
            rem_after_pending,
            zero_rem,
            has_pending,
            ..
        } => !has_pending && rem_after_pending == 0 && zero_rem == 0 && pos == end_pos,
        PipeBandSpec::Dense { pos, end_pos, .. } => pos == end_pos,
    }
}

pub struct PipeBandDecoderRev0<'a> {
    mode: u8, // 0 = AllZero, 1 = Rlc, 2 = Dense
    reader: BitReader<'a>,
    end_pos: usize,
    rem_after_pending: usize,
    zero_rem: u64,
    has_pending: bool,
    pending_nz: i64,
    k_run: u32,
    all_plus_one: bool,
    k_mag: u32,
    orient: bool,
    use_rice: bool,
    k_dense: u32,
    eff_w: u32,
}

impl<'a> PipeBandDecoderRev0<'a> {
    pub closed spec fn spec_view(&self) -> PipeBandSpec {
        if self.mode == 0 {
            PipeBandSpec::AllZero
        } else if self.mode == 1 {
            PipeBandSpec::Rlc {
                pos: self.reader.pos() as int,
                end_pos: self.end_pos as int,
                rem_after_pending: self.rem_after_pending,
                zero_rem: self.zero_rem,
                has_pending: self.has_pending,
                pending_nz: self.pending_nz,
                k_run: self.k_run,
                all_plus_one: self.all_plus_one,
                k_mag: self.k_mag,
                eff_w: self.eff_w,
            }
        } else {
            PipeBandSpec::Dense {
                pos: self.reader.pos() as int,
                end_pos: self.end_pos as int,
                orient: self.orient,
                use_rice: self.use_rice,
                k_dense: self.k_dense,
                eff_w: self.eff_w,
            }
        }
    }

    pub closed spec fn wf_for(&self, data: Seq<u8>) -> bool {
        self.mode <= 2
            && self.reader.wf()
            && self.reader.data_spec() == data
            && 2 <= self.eff_w <= 64
            && (self.mode == 1
                ==> self.k_run < PIPE_RUN_WIDTH && (!self.all_plus_one ==> self.k_mag < self.eff_w))
            && (self.mode == 2 ==> self.k_dense < self.eff_w)
    }

    pub(crate) fn new(
        reader_in: BitReader<'a>,
        bit_len: usize,
        end_pos: usize,
        eff_w: u32,
        k_hdr: u32,
    ) -> (res: Result<Self, LpcodecError>)
        requires
            reader_in.wf(),
            2 <= eff_w <= 64,
            1 <= k_hdr <= 6,
        ensures
            match res {
                Ok(d) => {
                    d.wf_for(reader_in.data_spec())
                    && pipe_band_init_spec(
                        bytes_bits(reader_in.data_spec()),
                        reader_in.pos() as int,
                        bit_len,
                        end_pos,
                        eff_w,
                        k_hdr,
                    ) == Some(d.spec_view())
                }
                Err(_) => {
                    pipe_band_init_spec(
                        bytes_bits(reader_in.data_spec()),
                        reader_in.pos() as int,
                        bit_len,
                        end_pos,
                        eff_w,
                        k_hdr,
                    ).is_none()
                }
            },
    {
        let mut reader = reader_in;
        proof {
            reveal(pipe_band_init_spec);
            lemma_bytes_bits(reader.data_spec());
        }
        let ghost orig_data = reader.data_spec();
        if bit_len == 0 {
            return Ok(Self {
                mode: 0,
                reader,
                end_pos,
                rem_after_pending: 0,
                zero_rem: 0,
                has_pending: false,
                pending_nz: 0,
                k_run: 0,
                all_plus_one: false,
                k_mag: 0,
                orient: false,
                use_rice: false,
                k_dense: 0,
                eff_w,
            });
        }
        let is_rlc = reader.read_bit()?;
        if is_rlc {
            let num_nz_m1_u64 = read_unsigned_subexp(&mut reader, 3, 24)?;
            proof {
                lemma_pow2_eq_u64_shift(24);
                assert((1u64 << 24u32) == 0x0100_0000u64) by (bit_vector);
            }
            let num_nz_m1: usize = num_nz_m1_u64 as usize;
            let kr_u64 = read_unsigned_subexp(&mut reader, 2, 5)?;
            proof {
                lemma_pow2_eq_u64_shift(5);
                assert((1u64 << 5u32) == 32u64) by (bit_vector);
            }
            let k_run: u32 = kr_u64 as u32;
            if k_run >= PIPE_RUN_WIDTH {
                return Err(LpcodecError::InvalidHeader("pipe k_run out of range"));
            }
            let all_plus_one = reader.read_bit()?;
            let k_mag: u32 = if all_plus_one {
                0
            } else {
                let ghost p0 = reader.pos() as int;
                let km_u64 = reader.read_bits(k_hdr)?;
                proof {
                    lemma_wbits_bound(bytes_bits(orig_data), p0, k_hdr as nat);
                    lemma_pow2_eq_u64_shift(k_hdr);
                    assert(1u32 <= k_hdr && k_hdr <= 6u32 && km_u64 < (1u64 << k_hdr)
                        ==> km_u64 < 64u64)
                        by (bit_vector);
                }
                let km: u32 = km_u64 as u32;
                if km >= eff_w {
                    return Err(LpcodecError::InvalidHeader("pipe k_mag out of range"));
                }
                km
            };
            let first_run = read_unsigned_subexp(&mut reader, k_run, PIPE_RUN_WIDTH)?;
            let first_val: i64 = if all_plus_one {
                1
            } else {
                let ev = read_signed_subexp(&mut reader, k_mag, eff_w)?;
                if ev >= 0 {
                    match ev.checked_add(1) {
                        Some(v) => v,
                        None => return Err(LpcodecError::InvalidHeader("pipe nonzero overflow")),
                    }
                } else {
                    ev
                }
            };
            if reader.bits_read() > end_pos {
                return Err(LpcodecError::TruncatedInput);
            }
            Ok(Self {
                mode: 1,
                reader,
                end_pos,
                rem_after_pending: num_nz_m1,
                zero_rem: first_run,
                has_pending: true,
                pending_nz: first_val,
                k_run,
                all_plus_one,
                k_mag,
                orient: false,
                use_rice: false,
                k_dense: 0,
                eff_w,
            })
        } else {
            let orient = reader.read_bit()?;
            let use_rice = reader.read_bit()?;
            let ghost p0 = reader.pos() as int;
            let kd_u64 = reader.read_bits(k_hdr)?;
            proof {
                lemma_wbits_bound(bytes_bits(orig_data), p0, k_hdr as nat);
                lemma_pow2_eq_u64_shift(k_hdr);
                assert(1u32 <= k_hdr && k_hdr <= 6u32 && kd_u64 < (1u64 << k_hdr)
                    ==> kd_u64 < 64u64)
                    by (bit_vector);
            }
            let k_dense: u32 = kd_u64 as u32;
            if k_dense >= eff_w {
                return Err(LpcodecError::InvalidHeader("pipe k_dense out of range"));
            }
            if reader.bits_read() > end_pos {
                return Err(LpcodecError::TruncatedInput);
            }
            Ok(Self {
                mode: 2,
                reader,
                end_pos,
                rem_after_pending: 0,
                zero_rem: 0,
                has_pending: false,
                pending_nz: 0,
                k_run: 0,
                all_plus_one: false,
                k_mag: 0,
                orient,
                use_rice,
                k_dense,
                eff_w,
            })
        }
    }

    #[inline]
    pub(crate) fn next_residual(
        &mut self,
        flip_neg: bool,
        Ghost(data): Ghost<Seq<u8>>,
    ) -> (res: Result<i64, LpcodecError>)
        requires
            old(self).wf_for(data),
        ensures
            final(self).wf_for(data),
            match res {
                Ok(v) => {
                    pipe_band_next_spec(bytes_bits(data), old(self).spec_view(), flip_neg)
                        == Some((v, final(self).spec_view()))
                }
                Err(_) => {
                    pipe_band_next_spec(bytes_bits(data), old(self).spec_view(), flip_neg).is_none()
                }
            },
    {
        proof { reveal(pipe_band_next_spec); }
        if self.mode == 0 {
            return Ok(0);
        }
        if self.mode == 1 {
            if !self.has_pending {
                return Ok(0);
            }
            if self.zero_rem > 0 {
                self.zero_rem -= 1;
                return Ok(0);
            }
            let v_ori: i64 = self.pending_nz;
            let v_out = if flip_neg { pipe_wrap_neg_i64(v_ori) } else { v_ori };
            if self.rem_after_pending > 0 {
                self.rem_after_pending -= 1;
                let kr = self.k_run;
                let apo = self.all_plus_one;
                let km = self.k_mag;
                let ew = self.eff_w;
                let zr = read_unsigned_subexp(&mut self.reader, kr, PIPE_RUN_WIDTH)?;
                let pnz: i64 = if apo {
                    1
                } else {
                    let ev = read_signed_subexp(&mut self.reader, km, ew)?;
                    if ev >= 0 {
                        match ev.checked_add(1) {
                            Some(v) => v,
                            None => {
                                return Err(LpcodecError::InvalidHeader(
                                    "pipe nonzero overflow",
                                ));
                            }
                        }
                    } else {
                        ev
                    }
                };
                self.zero_rem = zr;
                self.pending_nz = pnz;
                if self.reader.bits_read() > self.end_pos {
                    return Err(LpcodecError::TruncatedInput);
                }
            } else {
                self.zero_rem = 0;
                self.has_pending = false;
            }
            return Ok(v_out);
        }
        let ur = self.use_rice;
        let kd = self.k_dense;
        let ew = self.eff_w;
        let ori = self.orient;
        let v = if ur {
            read_rice_esc(&mut self.reader, kd, ew)?
        } else {
            read_signed_subexp(&mut self.reader, kd, ew)?
        };
        if self.reader.bits_read() > self.end_pos {
            return Err(LpcodecError::TruncatedInput);
        }
        Ok(if ori && flip_neg {
            pipe_wrap_neg_i64(v)
        } else {
            v
        })
    }

    #[inline]
    pub(crate) fn finish_exact(self, Ghost(data): Ghost<Seq<u8>>) -> (res: Result<(), LpcodecError>)
        requires
            self.wf_for(data),
        ensures
            res.is_ok() <==> pipe_band_finish_ok_spec(self.spec_view()),
    {
        if self.mode == 0 {
            return Ok(());
        }
        if self.mode == 1 {
            if self.has_pending || self.rem_after_pending != 0 || self.zero_rem != 0 {
                return Err(LpcodecError::InvalidHeader(
                    "unconsumed non-zero symbols in PIPE band stream",
                ));
            }
            if self.reader.bits_read() != self.end_pos {
                return Err(LpcodecError::InvalidHeader(
                    "trailing bits in PIPE RLC band stream",
                ));
            }
            return Ok(());
        }
        if self.reader.bits_read() != self.end_pos {
            return Err(LpcodecError::InvalidHeader(
                "trailing bits in PIPE dense band stream",
            ));
        }
        Ok(())
    }
}

#[inline]
fn stage_offset(a: usize, pos: usize, n: usize, m: usize) -> (off: usize)
    requires
        a < m,
        pos < n,
        m <= 15,
        n <= (usize::MAX / 32),
    ensures
        off as nat == (a as nat) * (n as nat) + (pos as nat),
        (off as nat) < (n as nat) * (m as nat),
{
    proof {
        assert((a as nat) * (n as nat) + (pos as nat) < (m as nat) * (n as nat)
            && (m as nat) * (n as nat) <= usize::MAX as nat)
            by (nonlinear_arith)
            requires a < m, pos < n, m <= 15, n <= (usize::MAX / 32);
    }
    a * n + pos
}

#[verifier::opaque]
pub open spec fn wrapping_add_i64_spec(a: i64, b: i64) -> i64 {
    (add(a as u64, b as u64)) as i64
}

#[inline]
fn wrapping_add_i64_exec(a: i64, b: i64) -> (res: i64)
    ensures
        res == wrapping_add_i64_spec(a, b),
{
    proof { reveal(wrapping_add_i64_spec); }
    #[cfg_attr(verus_only, verifier::truncate)]
    let au = a as u64;
    #[cfg_attr(verus_only, verifier::truncate)]
    let bu = b as u64;
    let su = au.wrapping_add(bu);
    #[cfg_attr(verus_only, verifier::truncate)]
    let r = su as i64;
    proof {
        assert((add(au, bu) as int)
            == ((((au as int) + (bu as int)) % 0x1_0000_0000_0000_0000int
                + 0x1_0000_0000_0000_0000int)
                % 0x1_0000_0000_0000_0000int))
            by (bit_vector);
    }
    r
}

fn make_zero_i64_vec_dither(len: usize) -> (v: Vec<i64>)
    ensures
        v@ == Seq::new(len as nat, |_i: int| 0i64),
{
    let v: Vec<i64> = vec![0i64; len];
    proof { assert(v@ =~= Seq::new(len as nat, |_i: int| 0i64)); }
    v
}

fn make_zero_usize_vec_dither(len: usize) -> (v: Vec<usize>)
    ensures
        v@ == Seq::new(len as nat, |_i: int| 0usize),
{
    let v: Vec<usize> = vec![0usize; len];
    proof { assert(v@ =~= Seq::new(len as nat, |_i: int| 0usize)); }
    v
}

#[verifier::opaque]
pub open spec fn can_dither_perslice_loop_spec(
    eff_shape: Seq<usize>,
    n: usize,
    min_per_slice: usize,
    a: nat,
) -> bool
    decreases eff_shape.len() - a,
{
    if a >= eff_shape.len() {
        false
    } else {
        let l = eff_shape[a as int];
        if 2 <= l <= 256 && ((n as nat) / (l as nat)) >= (min_per_slice as nat) {
            true
        } else {
            can_dither_perslice_loop_spec(eff_shape, n, min_per_slice, a + 1)
        }
    }
}

#[verifier::opaque]
pub open spec fn can_dither_perslice_rev0_spec(
    eff_shape: Seq<usize>,
    n: usize,
    min_per_slice: usize,
) -> bool {
    if eff_shape.len() < 2 {
        false
    } else {
        can_dither_perslice_loop_spec(eff_shape, n, min_per_slice, 0)
    }
}

fn can_dither_perslice_rev0(
    eff_shape: &[usize],
    n: usize,
    min_per_slice: usize,
) -> (res: bool)
    ensures
        res == can_dither_perslice_rev0_spec(eff_shape@, n, min_per_slice),
{
    proof { reveal(can_dither_perslice_rev0_spec); }
    let m = eff_shape.len();
    if m < 2 {
        return false;
    }
    let mut a: usize = 0;
    while a < m
        invariant
            0 <= a <= m,
            m == eff_shape@.len(),
            m >= 2,
            can_dither_perslice_rev0_spec(eff_shape@, n, min_per_slice)
                == can_dither_perslice_loop_spec(eff_shape@, n, min_per_slice, a as nat),
        decreases m - a,
    {
        proof { reveal(can_dither_perslice_loop_spec); }
        let l = eff_shape[a];
        if l >= 2 && l <= 256 && (n / l) >= min_per_slice {
            return true;
        }
        a += 1;
    }
    proof { reveal(can_dither_perslice_loop_spec); }
    false
}

pub struct DitherDcSpec {
    pub is_perslice: bool,
    pub scalar_dc: i64,
    pub dc_axis: usize,
    pub dc_slices: Seq<i64>,
}

struct DitherDcRev0 {
    is_perslice: bool,
    scalar_dc: i64,
    dc_axis: usize,
    dc_slices: Vec<i64>,
}

impl DitherDcRev0 {
    spec fn spec_view(&self) -> DitherDcSpec {
        DitherDcSpec {
            is_perslice: self.is_perslice,
            scalar_dc: self.scalar_dc,
            dc_axis: self.dc_axis,
            dc_slices: self.dc_slices@,
        }
    }

    spec fn wf(&self, eff_shape: Seq<usize>) -> bool {
        self.is_perslice ==> (
            (self.dc_axis as int) < eff_shape.len()
            && 2 <= eff_shape[self.dc_axis as int] <= 256
            && self.dc_slices@.len() == eff_shape[self.dc_axis as int]
        )
    }
}

#[verifier::opaque]
pub open spec fn decode_perslice_dc_deltas_loop_spec(
    bb: Seq<nat>,
    pos: int,
    ci: nat,
    c_len: usize,
    prev_dc: i64,
    acc: Seq<i64>,
) -> Option<(Seq<i64>, int)>
    decreases (c_len as nat) - ci,
{
    if ci >= c_len as nat {
        Some((acc, pos))
    } else {
        match decode_signed_subexp_spec(bb, pos, 2, 64) {
            None => None,
            Some((dq, p1)) => {
                let s: int = (prev_dc as int) + (dq as int);
                if s < (i64::MIN as int) || s > (i64::MAX as int) {
                    None
                } else {
                    let next_dc: i64 = s as i64;
                    decode_perslice_dc_deltas_loop_spec(
                        bb,
                        p1,
                        ci + 1,
                        c_len,
                        next_dc,
                        acc.push(next_dc),
                    )
                }
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_perslice_dc_deltas_spec(
    bb: Seq<nat>,
    pos: int,
    c_len: usize,
    dc0: i64,
) -> Option<(Seq<i64>, int)> {
    decode_perslice_dc_deltas_loop_spec(bb, pos, 1, c_len, dc0, seq![dc0])
}

fn read_perslice_dc_deltas_exec(
    reader: &mut BitReader<'_>,
    c_len: usize,
    dc0: i64,
) -> (res: Result<Vec<i64>, LpcodecError>)
    requires
        old(reader).wf(),
        2 <= c_len <= 256,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(v) => {
                v@.len() == c_len
                && decode_perslice_dc_deltas_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    c_len,
                    dc0,
                ) == Some((v@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_perslice_dc_deltas_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    c_len,
                    dc0,
                ).is_none()
            }
        },
{
    proof { reveal(decode_perslice_dc_deltas_spec); }
    let ghost bb = bytes_bits(old(reader).data_spec());
    let ghost p0 = old(reader).pos() as int;
    let mut dc_slices: Vec<i64> = Vec::with_capacity(c_len);
    dc_slices.push(dc0);
    proof { assert(dc_slices@ =~= seq![dc0]); }
    let mut prev_dc: i64 = dc0;
    let mut ci: usize = 1;
    while ci < c_len
        invariant
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            p0 == old(reader).pos() as int,
            1 <= ci <= c_len <= 256,
            dc_slices@.len() == ci,
            decode_perslice_dc_deltas_spec(bb, p0, c_len, dc0)
                == decode_perslice_dc_deltas_loop_spec(
                    bb,
                    reader.pos() as int,
                    ci as nat,
                    c_len,
                    prev_dc,
                    dc_slices@,
                ),
        decreases c_len - ci,
    {
        proof { reveal(decode_perslice_dc_deltas_loop_spec); }
        let ghost pre_slices = dc_slices@;
        let dq = read_signed_subexp(reader, 2, 64)?;
        let next_dc = match prev_dc.checked_add(dq) {
            Some(v) => v,
            None => return Err(LpcodecError::InvalidHeader("per-slice DC overflow")),
        };
        dc_slices.push(next_dc);
        proof { assert(dc_slices@ =~= pre_slices.push(next_dc)); }
        prev_dc = next_dc;
        ci += 1;
    }
    proof { reveal(decode_perslice_dc_deltas_loop_spec); }
    Ok(dc_slices)
}

#[verifier::opaque]
pub open spec fn decode_dither_dc_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    eff_shape: Seq<usize>,
    n: usize,
) -> Option<(DitherDcSpec, int)> {
    let can_ps_dc = can_dither_perslice_rev0_spec(eff_shape, n, 32);
    let ps_opt: Option<(bool, int)> = if can_ps_dc {
        if pos < 0 || pos + 1 > bb.len() {
            None
        } else {
            Some((bb[pos] != 0, pos + 1))
        }
    } else {
        Some((false, pos))
    };
    match ps_opt {
        None => None,
        Some((dc_is_perslice, p1)) => {
            if dc_is_perslice {
                if p1 < 0 || p1 + 4 > bb.len() {
                    None
                } else {
                    let ax = wbits(bb, p1, 4nat) as usize;
                    if (ax as int) >= eff_shape.len()
                        || eff_shape[ax as int] < 2
                        || eff_shape[ax as int] > 256
                    {
                        None
                    } else {
                        let c_len = eff_shape[ax as int];
                        match decode_dither_scalar_dc_spec(bb, p1 + 4) {
                            None => None,
                            Some((dc0, p2)) => {
                                match decode_perslice_dc_deltas_spec(bb, p2, c_len, dc0) {
                                    None => None,
                                    Some((slices, p3)) => Some((
                                        DitherDcSpec {
                                            is_perslice: true,
                                            scalar_dc: 0i64,
                                            dc_axis: ax,
                                            dc_slices: slices,
                                        },
                                        p3,
                                    )),
                                }
                            }
                        }
                    }
                }
            } else {
                match decode_dither_scalar_dc_spec(bb, p1) {
                    None => None,
                    Some((sdc, p2)) => Some((
                        DitherDcSpec {
                            is_perslice: false,
                            scalar_dc: sdc,
                            dc_axis: 0usize,
                            dc_slices: Seq::empty(),
                        },
                        p2,
                    )),
                }
            }
        }
    }
}

fn read_dither_dc_rev0_exec(
    reader: &mut BitReader<'_>,
    eff_shape: &[usize],
    n: usize,
) -> (res: Result<DitherDcRev0, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(dc) => {
                dc.wf(eff_shape@)
                && decode_dither_dc_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    eff_shape@,
                    n,
                ) == Some((dc.spec_view(), final(reader).pos() as int))
            }
            Err(_) => {
                decode_dither_dc_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    eff_shape@,
                    n,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_dither_dc_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let m = eff_shape.len();
    let can_ps_dc = can_dither_perslice_rev0(eff_shape, n, 32);
    let dc_is_perslice = if can_ps_dc { reader.read_bit()? } else { false };
    if dc_is_perslice {
        let ghost p_ax = reader.pos() as int;
        let ax_u64 = reader.read_bits(4)?;
        proof {
            lemma_wbits_bound(bytes_bits(old(reader).data_spec()), p_ax, 4);
            lemma_pow2_eq_u64_shift(4);
            assert((1u64 << 4u32) == 16u64) by (bit_vector);
        }
        let ax: usize = ax_u64 as usize;
        if ax >= m || eff_shape[ax] < 2 || eff_shape[ax] > 256 {
            return Err(LpcodecError::InvalidHeader("invalid per-slice DC axis"));
        }
        let c_len = eff_shape[ax];
        let dc0 = read_dither_scalar_dc(reader)?;
        let dc_slices = read_perslice_dc_deltas_exec(reader, c_len, dc0)?;
        Ok(DitherDcRev0 {
            is_perslice: true,
            scalar_dc: 0,
            dc_axis: ax,
            dc_slices,
        })
    } else {
        let scalar_dc = read_dither_scalar_dc(reader)?;
        let empty: Vec<i64> = Vec::new();
        proof { assert(empty@ =~= Seq::empty()); }
        Ok(DitherDcRev0 {
            is_perslice: false,
            scalar_dc,
            dc_axis: 0,
            dc_slices: empty,
        })
    }
}

pub open spec fn dither_axis_pred_wf_spec(p: DitherAxisPred) -> bool {
    match p {
        DitherAxisPred::Zero => true,
        DitherAxisPred::Ar2(c) => -32 <= c.c1 <= 32 && -16 <= c.c2 <= 16,
        DitherAxisPred::Ema(sh) => 1 <= sh <= 3,
    }
}

#[verifier::opaque]
pub open spec fn decode_one_dither_pred_spec(
    bb: Seq<nat>,
    pos: int,
    axis_len: usize,
    has_any_ext: bool,
) -> Option<(DitherAxisPred, i32, int)> {
    if axis_len < 2 {
        Some((DitherAxisPred::Zero, 0i32, pos))
    } else if pos < 0 || pos + 1 > bb.len() {
        None
    } else if bb[pos] == 0 {
        Some((DitherAxisPred::Zero, 0i32, pos + 1))
    } else {
        let ext_opt: Option<(bool, int)> = if has_any_ext {
            if pos + 2 > bb.len() {
                None
            } else {
                Some((bb[pos + 1] != 0, pos + 2))
            }
        } else {
            Some((false, pos + 1))
        };
        match ext_opt {
            None => None,
            Some((is_ext, p1)) => {
                if is_ext {
                    if p1 + 2 > bb.len() {
                        None
                    } else {
                        let m_raw = wbits(bb, p1, 2nat) as u8;
                        let m_sh: u8 = (m_raw + 1) as u8;
                        if m_sh > 3 {
                            None
                        } else {
                            Some((DitherAxisPred::Ema(m_sh), 0i32, p1 + 2))
                        }
                    }
                } else {
                    match decode_dither_ar2_q4_spec(bb, p1) {
                        None => None,
                        Some((c, p2)) => {
                            let a1 = stepdown_dither_ar2_q4_spec(c);
                            Some((DitherAxisPred::Ar2(c), a1, p2))
                        }
                    }
                }
            }
        }
    }
}

fn read_one_dither_pred_exec(
    reader: &mut BitReader<'_>,
    axis_len: usize,
    has_any_ext: bool,
) -> (res: Result<(DitherAxisPred, i32), LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok((pr, a1)) => {
                dither_axis_pred_wf_spec(pr)
                && -15 <= a1 <= 16
                && decode_one_dither_pred_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    axis_len,
                    has_any_ext,
                ) == Some((pr, a1, final(reader).pos() as int))
            }
            Err(_) => {
                decode_one_dither_pred_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    axis_len,
                    has_any_ext,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_one_dither_pred_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    if axis_len < 2 {
        return Ok((DitherAxisPred::Zero, 0));
    }
    let active = reader.read_bit()?;
    if !active {
        return Ok((DitherAxisPred::Zero, 0));
    }
    let is_ext = if has_any_ext { reader.read_bit()? } else { false };
    if is_ext {
        let ghost p0 = reader.pos() as int;
        let m_raw = reader.read_bits(2)?;
        proof {
            lemma_wbits_bound(bytes_bits(old(reader).data_spec()), p0, 2);
            lemma_pow2_eq_u64_shift(2);
            assert((1u64 << 2u32) == 4u64) by (bit_vector);
        }
        let m_sh: u8 = (m_raw as u8) + 1;
        if m_sh > 3 {
            return Err(LpcodecError::InvalidHeader("invalid EMA shift"));
        }
        Ok((DitherAxisPred::Ema(m_sh), 0))
    } else {
        let c = read_dither_ar2_q4(reader)?;
        let a1 = stepdown_dither_ar2_q4(c);
        Ok((DitherAxisPred::Ar2(c), a1))
    }
}

#[verifier::opaque]
pub open spec fn decode_dither_preds_loop_spec(
    bb: Seq<nat>,
    pos: int,
    eff_shape: Seq<usize>,
    has_any_ext: bool,
    pa: nat,
    preds_acc: Seq<DitherAxisPred>,
    a1s_acc: Seq<i32>,
) -> Option<(Seq<DitherAxisPred>, Seq<i32>, int)>
    decreases eff_shape.len() - pa,
{
    if pa >= eff_shape.len() {
        Some((preds_acc, a1s_acc, pos))
    } else {
        match decode_one_dither_pred_spec(bb, pos, eff_shape[pa as int], has_any_ext) {
            None => None,
            Some((pr, a1, p1)) => decode_dither_preds_loop_spec(
                bb,
                p1,
                eff_shape,
                has_any_ext,
                pa + 1,
                preds_acc.push(pr),
                a1s_acc.push(a1),
            ),
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_dither_preds_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    eff_shape: Seq<usize>,
) -> Option<(Seq<DitherAxisPred>, Seq<i32>, int)> {
    if pos < 0 || pos + 1 > bb.len() {
        None
    } else {
        let has_any_ext = bb[pos] != 0;
        decode_dither_preds_loop_spec(
            bb,
            pos + 1,
            eff_shape,
            has_any_ext,
            0,
            Seq::empty(),
            Seq::empty(),
        )
    }
}

fn read_dither_preds_rev0_exec(
    reader: &mut BitReader<'_>,
    eff_shape: &[usize],
) -> (res: Result<(Vec<DitherAxisPred>, Vec<i32>), LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok((preds, a1s)) => {
                preds@.len() == eff_shape@.len()
                && a1s@.len() == eff_shape@.len()
                && (forall|k: int| 0 <= k < preds@.len() ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]))
                && (forall|k: int| 0 <= k < a1s@.len() ==> -15 <= #[trigger] a1s@[k] <= 16)
                && decode_dither_preds_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    eff_shape@,
                ) == Some((preds@, a1s@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_dither_preds_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    eff_shape@,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_dither_preds_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let ghost bb = bytes_bits(old(reader).data_spec());
    let ghost p0 = old(reader).pos() as int;
    let m = eff_shape.len();
    let has_any_ext = reader.read_bit()?;
    let mut preds: Vec<DitherAxisPred> = Vec::with_capacity(m);
    let mut a1s: Vec<i32> = Vec::with_capacity(m);
    proof {
        assert(preds@ =~= Seq::empty());
        assert(a1s@ =~= Seq::empty());
    }
    let mut pa: usize = 0;
    while pa < m
        invariant
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            p0 == old(reader).pos() as int,
            m == eff_shape@.len(),
            0 <= pa <= m,
            preds@.len() == pa,
            a1s@.len() == pa,
            forall|k: int| 0 <= k < pa ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
            forall|k: int| 0 <= k < pa ==> -15 <= #[trigger] a1s@[k] <= 16,
            decode_dither_preds_rev0_spec(bb, p0, eff_shape@)
                == decode_dither_preds_loop_spec(
                    bb,
                    reader.pos() as int,
                    eff_shape@,
                    has_any_ext,
                    pa as nat,
                    preds@,
                    a1s@,
                ),
        decreases m - pa,
    {
        proof { reveal(decode_dither_preds_loop_spec); }
        let ghost pre_p = preds@;
        let ghost pre_a = a1s@;
        let pa_pair = read_one_dither_pred_exec(reader, eff_shape[pa], has_any_ext)?;
        let pr = pa_pair.0;
        let a1 = pa_pair.1;
        preds.push(pr);
        a1s.push(a1);
        proof {
            assert(preds@ =~= pre_p.push(pr));
            assert(a1s@ =~= pre_a.push(a1));
        }
        pa += 1;
    }
    proof { reveal(decode_dither_preds_loop_spec); }
    Ok((preds, a1s))
}

#[verifier::opaque]
pub open spec fn decode_dither_rmode_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    can_ps_rmode: bool,
) -> Option<(u8, int)> {
    if pos < 0 || pos + 1 > bb.len() {
        None
    } else if bb[pos] == 0 {
        Some((2u8, pos + 1))
    } else if pos + 2 > bb.len() {
        None
    } else if bb[pos + 1] == 0 {
        Some((4u8, pos + 2))
    } else if can_ps_rmode {
        if pos + 3 > bb.len() {
            None
        } else if bb[pos + 2] == 0 {
            Some((3u8, pos + 3))
        } else if pos + 4 > bb.len() {
            None
        } else if bb[pos + 3] == 0 {
            Some((1u8, pos + 4))
        } else {
            Some((0u8, pos + 4))
        }
    } else if pos + 3 > bb.len() {
        None
    } else if bb[pos + 2] == 0 {
        Some((1u8, pos + 3))
    } else {
        Some((0u8, pos + 3))
    }
}

fn read_dither_rmode_rev0_exec(
    reader: &mut BitReader<'_>,
    can_ps_rmode: bool,
) -> (res: Result<u8, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(rm) => {
                rm <= 4u8
                && (!can_ps_rmode ==> rm != 3u8)
                && decode_dither_rmode_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    can_ps_rmode,
                ) == Some((rm, final(reader).pos() as int))
            }
            Err(_) => {
                decode_dither_rmode_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    can_ps_rmode,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_dither_rmode_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let rm: u8 = if !reader.read_bit()? {
        2
    } else if !reader.read_bit()? {
        4
    } else if can_ps_rmode {
        if !reader.read_bit()? {
            3
        } else if !reader.read_bit()? {
            1
        } else {
            0
        }
    } else if !reader.read_bit()? {
        1
    } else {
        0
    };
    Ok(rm)
}

#[verifier::opaque]
pub open spec fn eval_dither_elem_dc_spec(
    dc: DitherDcSpec,
    strides: Seq<usize>,
    eff_shape: Seq<usize>,
    idx: usize,
) -> i64 {
    if dc.is_perslice {
        let c_dc: usize = ((idx / strides[dc.dc_axis as int]) % eff_shape[dc.dc_axis as int]) as usize;
        dc.dc_slices[c_dc as int]
    } else {
        dc.scalar_dc
    }
}

#[inline(always)]
fn eval_dither_elem_dc_exec(
    dc: &DitherDcRev0,
    strides: &[usize],
    eff_shape: &[usize],
    idx: usize,
) -> (res: i64)
    requires
        strides@.len() == eff_shape@.len(),
        dc.wf(eff_shape@),
        forall|a: int| 0 <= a < strides@.len() ==> #[trigger] strides@[a] >= 1,
    ensures
        res == eval_dither_elem_dc_spec(dc.spec_view(), strides@, eff_shape@, idx),
{
    proof { reveal(eval_dither_elem_dc_spec); }
    if dc.is_perslice {
        let st = strides[dc.dc_axis];
        let cl = eff_shape[dc.dc_axis];
        let c_dc = (idx / st) % cl;
        dc.dc_slices[c_dc]
    } else {
        dc.scalar_dc
    }
}

pub open spec fn eval_dither_axis_pred_spec(
    eff_shape: Seq<usize>,
    strides: Seq<usize>,
    preds: Seq<DitherAxisPred>,
    a1s: Seq<i32>,
    coord: Seq<usize>,
    fg_valid: Seq<bool>,
    stages: Seq<i64>,
    a: usize,
    idx: usize,
    n: usize,
) -> i64 {
    let st_a: usize = strides[a as int];
    let ca: usize = coord[a as int];
    if eff_shape[a as int] < 2 {
        0i64
    } else {
        match preds[a as int] {
            DitherAxisPred::Zero => 0i64,
            DitherAxisPred::Ar2(c) => {
                if ca >= 2
                    && (idx as nat) >= 2 * (st_a as nat)
                    && fg_valid[(idx - st_a) as int]
                    && fg_valid[(idx - 2 * st_a) as int]
                {
                    if c.c1 == 0 && c.c2 == 0 {
                        0i64
                    } else {
                        let o1: int = ((a as nat) * (n as nat) + ((idx - st_a) as nat)) as int;
                        let o2: int = ((a as nat) * (n as nat) + ((idx - 2 * st_a) as nat)) as int;
                        eval_q4_pair_sat64_spec(stages[o1], stages[o2], c.c1, c.c2)
                    }
                } else if ca >= 1 && idx >= st_a && fg_valid[(idx - st_a) as int] {
                    let a1 = a1s[a as int];
                    if a1 == 0 {
                        0i64
                    } else {
                        let o1: int = ((a as nat) * (n as nat) + ((idx - st_a) as nat)) as int;
                        eval_q4_1lag_sat64_spec(stages[o1], a1)
                    }
                } else {
                    0i64
                }
            }
            DitherAxisPred::Ema(_) => {
                if ca >= 1 && idx >= st_a && fg_valid[(idx - st_a) as int] {
                    let o1: int = ((a as nat) * (n as nat) + ((idx - st_a) as nat)) as int;
                    stages[o1]
                } else {
                    0i64
                }
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn eval_dither_stage_preds_loop_spec(
    eff_shape: Seq<usize>,
    strides: Seq<usize>,
    preds: Seq<DitherAxisPred>,
    a1s: Seq<i32>,
    coord: Seq<usize>,
    fg_valid: Seq<bool>,
    stages: Seq<i64>,
    idx: usize,
    n: usize,
    m: usize,
    a: nat,
    sp_acc: Seq<i64>,
    yhat_acc: i64,
) -> (Seq<i64>, i64)
    decreases (m as nat) - a,
{
    if a >= m as nat {
        (sp_acc, yhat_acc)
    } else {
        let p_a = eval_dither_axis_pred_spec(
            eff_shape,
            strides,
            preds,
            a1s,
            coord,
            fg_valid,
            stages,
            a as usize,
            idx,
            n,
        );
        let next_yhat = sat_add_i64_spec(yhat_acc, p_a);
        eval_dither_stage_preds_loop_spec(
            eff_shape,
            strides,
            preds,
            a1s,
            coord,
            fg_valid,
            stages,
            idx,
            n,
            m,
            a + 1,
            sp_acc.push(p_a),
            next_yhat,
        )
    }
}

#[verifier::opaque]
pub open spec fn eval_dither_stage_preds_spec(
    eff_shape: Seq<usize>,
    strides: Seq<usize>,
    preds: Seq<DitherAxisPred>,
    a1s: Seq<i32>,
    coord: Seq<usize>,
    fg_valid: Seq<bool>,
    stages: Seq<i64>,
    idx: usize,
    n: usize,
    m: usize,
) -> (Seq<i64>, i64) {
    eval_dither_stage_preds_loop_spec(
        eff_shape,
        strides,
        preds,
        a1s,
        coord,
        fg_valid,
        stages,
        idx,
        n,
        m,
        0,
        Seq::empty(),
        0i64,
    )
}

#[inline]
fn eval_dither_stage_preds_exec(
    eff_shape: &[usize],
    strides: &[usize],
    preds: &[DitherAxisPred],
    a1s: &[i32],
    coord: &[usize],
    fg_valid: &[bool],
    stages: &[i64],
    stage_preds: &mut Vec<i64>,
    idx: usize,
    n: usize,
    m: usize,
    all_valid: bool,
) -> (y_hat_q8: i64)
    requires
        idx < n,
        m <= 15,
        n <= (usize::MAX / 32),
        eff_shape@.len() == m,
        strides@.len() == m,
        preds@.len() == m,
        a1s@.len() == m,
        coord@.len() == m,
        old(stage_preds)@.len() == m,
        fg_valid@.len() == n,
        stages@.len() == (n as nat) * (m as nat),
        all_valid ==> forall|k: int| 0 <= k < n ==> #[trigger] fg_valid@[k],
        forall|k: int| 0 <= k < m ==> 1 <= (#[trigger] strides@[k] as nat) <= (n as nat) + 1,
        forall|k: int| 0 <= k < m ==> -15 <= #[trigger] a1s@[k] <= 16,
        forall|k: int| 0 <= k < m ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
    ensures
        final(stage_preds)@.len() == m,
        (final(stage_preds)@, y_hat_q8)
            == eval_dither_stage_preds_spec(
                eff_shape@,
                strides@,
                preds@,
                a1s@,
                coord@,
                fg_valid@,
                stages@,
                idx,
                n,
                m,
            ),
        final(stage_preds)@
            == eval_dither_stage_preds_spec(
                eff_shape@,
                strides@,
                preds@,
                a1s@,
                coord@,
                fg_valid@,
                stages@,
                idx,
                n,
                m,
            ).0,
        y_hat_q8
            == eval_dither_stage_preds_spec(
                eff_shape@,
                strides@,
                preds@,
                a1s@,
                coord@,
                fg_valid@,
                stages@,
                idx,
                n,
                m,
            ).1,
{
    proof { reveal(eval_dither_stage_preds_spec); }
    let mut y_hat_q8: i64 = 0;
    let mut sp_acc: Ghost<Seq<i64>> = Ghost(Seq::empty());
    let mut a: usize = 0;
    let mut plane_base: usize = 0;
    while a < m
        invariant
            0 <= a <= m <= 15,
            idx < n,
            n <= (usize::MAX / 32),
            plane_base as nat == (a as nat) * (n as nat),
            all_valid ==> forall|k: int| 0 <= k < n ==> #[trigger] fg_valid@[k],
            eff_shape@.len() == m,
            strides@.len() == m,
            preds@.len() == m,
            a1s@.len() == m,
            coord@.len() == m,
            stage_preds@.len() == m,
            fg_valid@.len() == n,
            stages@.len() == (n as nat) * (m as nat),
            sp_acc@.len() == a,
            forall|k: int| 0 <= k < a ==> #[trigger] stage_preds@[k] == sp_acc@[k],
            forall|k: int| 0 <= k < m ==> 1 <= (#[trigger] strides@[k] as nat) <= (n as nat) + 1,
            forall|k: int| 0 <= k < m ==> -15 <= #[trigger] a1s@[k] <= 16,
            forall|k: int| 0 <= k < m ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
            eval_dither_stage_preds_spec(
                eff_shape@,
                strides@,
                preds@,
                a1s@,
                coord@,
                fg_valid@,
                stages@,
                idx,
                n,
                m,
            ) == eval_dither_stage_preds_loop_spec(
                eff_shape@,
                strides@,
                preds@,
                a1s@,
                coord@,
                fg_valid@,
                stages@,
                idx,
                n,
                m,
                a as nat,
                sp_acc@,
                y_hat_q8,
            ),
        decreases m - a,
    {
        proof {
            reveal(eval_dither_stage_preds_loop_spec);
            assert(
                (plane_base as nat) + (n as nat) <= (m as nat) * (n as nat)
                && (m as nat) * (n as nat) <= (usize::MAX as nat)
            ) by (nonlinear_arith)
                requires
                    a < m,
                    m <= 15,
                    n <= (usize::MAX / 32),
                    plane_base as nat == (a as nat) * (n as nat);
        }
        let pred_a = preds[a];
        let p_a: i64 = match pred_a {
            DitherAxisPred::Zero => 0,
            DitherAxisPred::Ar2(c) => {
                if eff_shape[a] < 2 {
                    0
                } else {
                    let st_a: usize = strides[a];
                    let ca: usize = coord[a];
                    if ca >= 2
                        && idx >= 2 * st_a
                        && (all_valid || (fg_valid[idx - st_a] && fg_valid[idx - 2 * st_a]))
                    {
                        if c.c1 == 0 && c.c2 == 0 {
                            0
                        } else {
                            let o1 = plane_base + (idx - st_a);
                            let o2 = plane_base + (idx - 2 * st_a);
                            eval_q4_pair_sat64(stages[o1], stages[o2], c.c1, c.c2)
                        }
                    } else if ca >= 1 && idx >= st_a && (all_valid || fg_valid[idx - st_a]) {
                        let a1 = a1s[a];
                        if a1 == 0 {
                            0
                        } else {
                            let o1 = plane_base + (idx - st_a);
                            eval_q4_1lag_sat64(stages[o1], a1)
                        }
                    } else {
                        0
                    }
                }
            }
            DitherAxisPred::Ema(_) => {
                if eff_shape[a] < 2 {
                    0
                } else {
                    let st_a: usize = strides[a];
                    let ca: usize = coord[a];
                    if ca >= 1 && idx >= st_a && (all_valid || fg_valid[idx - st_a]) {
                        let o1 = plane_base + (idx - st_a);
                        stages[o1]
                    } else {
                        0
                    }
                }
            }
        };
        stage_preds.set(a, p_a);
        sp_acc = Ghost(sp_acc@.push(p_a));
        proof {
            assert(forall|k: int| 0 <= k <= a as int ==> #[trigger] stage_preds@[k] == sp_acc@[k]);
            assert(((a + 1) as nat) * (n as nat) == (a as nat) * (n as nat) + (n as nat)) by (nonlinear_arith);
        }
        y_hat_q8 = sat_add_i64(y_hat_q8, p_a);
        plane_base += n;
        a += 1;
    }
    proof {
        reveal(eval_dither_stage_preds_loop_spec);
        assert(stage_preds@ =~= sp_acc@);
    }
    y_hat_q8
}

#[verifier::opaque]
pub open spec fn update_dither_stages_loop_spec(
    strides: Seq<usize>,
    preds: Seq<DitherAxisPred>,
    coord: Seq<usize>,
    fg_valid: Seq<bool>,
    stage_preds: Seq<i64>,
    stages: Seq<i64>,
    cur_r: i64,
    idx: usize,
    n: usize,
    m: usize,
    ua: nat,
) -> Seq<i64>
    decreases (m as nat) - ua,
{
    if ua >= m as nat {
        stages
    } else {
        let st_a: usize = strides[ua as int];
        let stored: i64 = match preds[ua as int] {
            DitherAxisPred::Ema(m_sh) => {
                if coord[ua as int] >= 1 && idx >= st_a && fg_valid[(idx - st_a) as int] {
                    ema_round_step_sat64_spec(stage_preds[ua as int], cur_r, m_sh)
                } else {
                    cur_r
                }
            }
            _ => cur_r,
        };
        let dst_off: int = ((ua as nat) * (n as nat) + (idx as nat)) as int;
        let next_stages = stages.update(dst_off, stored);
        let next_r: i64 = if ua + 1 < m as nat {
            sat_sub_i64_spec(cur_r, stage_preds[ua as int])
        } else {
            cur_r
        };
        update_dither_stages_loop_spec(
            strides,
            preds,
            coord,
            fg_valid,
            stage_preds,
            next_stages,
            next_r,
            idx,
            n,
            m,
            ua + 1,
        )
    }
}

#[verifier::opaque]
pub open spec fn update_dither_stages_spec(
    strides: Seq<usize>,
    preds: Seq<DitherAxisPred>,
    coord: Seq<usize>,
    fg_valid: Seq<bool>,
    stage_preds: Seq<i64>,
    stages: Seq<i64>,
    cur_r: i64,
    idx: usize,
    n: usize,
    m: usize,
) -> Seq<i64> {
    update_dither_stages_loop_spec(
        strides,
        preds,
        coord,
        fg_valid,
        stage_preds,
        stages,
        cur_r,
        idx,
        n,
        m,
        0,
    )
}

#[inline]
fn update_dither_stages_exec(
    strides: &[usize],
    preds: &[DitherAxisPred],
    coord: &[usize],
    fg_valid: &[bool],
    stage_preds: &[i64],
    stages: &mut Vec<i64>,
    cur_r_init: i64,
    idx: usize,
    n: usize,
    m: usize,
)
    requires
        idx < n,
        m <= 15,
        n <= (usize::MAX / 32),
        strides@.len() == m,
        preds@.len() == m,
        coord@.len() == m,
        stage_preds@.len() == m,
        fg_valid@.len() == n,
        old(stages)@.len() == (n as nat) * (m as nat),
        forall|k: int| 0 <= k < m ==> 1 <= (#[trigger] strides@[k] as nat) <= (n as nat) + 1,
        forall|k: int| 0 <= k < m ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
    ensures
        final(stages)@.len() == (n as nat) * (m as nat),
        final(stages)@
            == update_dither_stages_spec(
                strides@,
                preds@,
                coord@,
                fg_valid@,
                stage_preds@,
                old(stages)@,
                cur_r_init,
                idx,
                n,
                m,
            ),
{
    proof { reveal(update_dither_stages_spec); }
    let mut cur_r: i64 = cur_r_init;
    let mut ua: usize = 0;
    let mut dst_off: usize = idx;
    while ua < m
        invariant
            0 <= ua <= m <= 15,
            idx < n,
            n <= (usize::MAX / 32),
            dst_off as nat == (ua as nat) * (n as nat) + (idx as nat),
            strides@.len() == m,
            preds@.len() == m,
            coord@.len() == m,
            stage_preds@.len() == m,
            fg_valid@.len() == n,
            stages@.len() == (n as nat) * (m as nat),
            forall|k: int| 0 <= k < m ==> 1 <= (#[trigger] strides@[k] as nat) <= (n as nat) + 1,
            forall|k: int| 0 <= k < m ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
            update_dither_stages_spec(
                strides@,
                preds@,
                coord@,
                fg_valid@,
                stage_preds@,
                old(stages)@,
                cur_r_init,
                idx,
                n,
                m,
            ) == update_dither_stages_loop_spec(
                strides@,
                preds@,
                coord@,
                fg_valid@,
                stage_preds@,
                stages@,
                cur_r,
                idx,
                n,
                m,
                ua as nat,
            ),
        decreases m - ua,
    {
        proof {
            reveal(update_dither_stages_loop_spec);
            assert(
                (dst_off as nat) < (m as nat) * (n as nat)
                && (dst_off as nat) + (n as nat) <= ((m as nat) + 1) * (n as nat)
                && ((m as nat) + 1) * (n as nat) <= (usize::MAX as nat)
            ) by (nonlinear_arith)
                requires
                    ua < m,
                    m <= 15,
                    idx < n,
                    n <= (usize::MAX / 32),
                    dst_off as nat == (ua as nat) * (n as nat) + (idx as nat);
        }
        let st_a: usize = strides[ua];
        let pred_ua = preds[ua];
        let stored: i64 = match pred_ua {
            DitherAxisPred::Ema(m_sh) => {
                if coord[ua] >= 1 && idx >= st_a && fg_valid[idx - st_a] {
                    ema_round_step_sat64(stage_preds[ua], cur_r, m_sh)
                } else {
                    cur_r
                }
            }
            _ => cur_r,
        };
        stages.set(dst_off, stored);
        if ua + 1 < m {
            cur_r = sat_sub_i64(cur_r, stage_preds[ua]);
        }
        proof {
            assert(((ua + 1) as nat) * (n as nat) == (ua as nat) * (n as nat) + (n as nat)) by (nonlinear_arith);
        }
        dst_off += n;
        ua += 1;
    }
    proof { reveal(update_dither_stages_loop_spec); }
}

#[verifier::opaque]
pub open spec fn advance_dither_coord_loop_spec(
    eff_shape: Seq<usize>,
    coord: Seq<usize>,
    ca_rev: nat,
) -> Seq<usize>
    decreases ca_rev,
{
    if ca_rev == 0 {
        coord
    } else {
        let d_idx: int = (ca_rev - 1) as int;
        let c_cur: usize = coord[d_idx];
        let next_c: usize = if c_cur < usize::MAX { (c_cur + 1) as usize } else { 0usize };
        if next_c < eff_shape[d_idx] {
            coord.update(d_idx, next_c)
        } else {
            advance_dither_coord_loop_spec(
                eff_shape,
                coord.update(d_idx, 0usize),
                (ca_rev - 1) as nat,
            )
        }
    }
}

#[verifier::opaque]
pub open spec fn advance_dither_coord_spec(
    eff_shape: Seq<usize>,
    coord: Seq<usize>,
    m: usize,
) -> Seq<usize> {
    advance_dither_coord_loop_spec(eff_shape, coord, m as nat)
}

#[inline(always)]
fn advance_dither_coord_exec(eff_shape: &[usize], coord: &mut Vec<usize>, m: usize)
    requires
        eff_shape@.len() == m,
        old(coord)@.len() == m,
    ensures
        final(coord)@.len() == m,
        final(coord)@ == advance_dither_coord_spec(eff_shape@, old(coord)@, m),
{
    proof { reveal(advance_dither_coord_spec); }
    if m > 0 {
        let last: usize = m - 1;
        let c_last = coord[last];
        if c_last < usize::MAX && c_last + 1 < eff_shape[last] {
            coord.set(last, c_last + 1);
            proof { reveal(advance_dither_coord_loop_spec); }
            return;
        }
    }
    let mut ca_rev: usize = m;
    while ca_rev > 0
        invariant
            0 <= ca_rev <= m,
            eff_shape@.len() == m,
            coord@.len() == m,
            advance_dither_coord_spec(eff_shape@, old(coord)@, m)
                == advance_dither_coord_loop_spec(eff_shape@, coord@, ca_rev as nat),
        decreases ca_rev,
    {
        proof { reveal(advance_dither_coord_loop_spec); }
        let d_idx = ca_rev - 1;
        let next_c = if coord[d_idx] < usize::MAX { coord[d_idx] + 1 } else { 0 };
        if next_c < eff_shape[d_idx] {
            coord.set(d_idx, next_c);
            return;
        }
        coord.set(d_idx, 0);
        ca_rev -= 1;
    }
    proof { reveal(advance_dither_coord_loop_spec); }
}

proof fn lemma_ring_mod_distinct(t: int, idx: int, rlen: int)
    requires
        rlen >= 1,
        0 <= t < idx,
        idx - t < rlen,
    ensures
        t % rlen != idx % rlen,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(t, rlen);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(idx, rlen);
    if t % rlen == idx % rlen {
        let qt = t / rlen;
        let qi = idx / rlen;
        assert(idx - t == rlen * (qi - qt)) by (nonlinear_arith)
            requires
                t == rlen * qt + (t % rlen),
                idx == rlen * qi + (idx % rlen),
                t % rlen == idx % rlen;
        assert(qi > qt ==> rlen * (qi - qt) >= rlen) by (nonlinear_arith)
            requires rlen >= 1;
        assert(qi <= qt ==> rlen * (qi - qt) <= 0) by (nonlinear_arith)
            requires rlen >= 1;
        assert(false);
    }
}

proof fn lemma_ring_lag1(idx: int, st: int, rlen: int, pos: int)
    requires
        st >= 1,
        rlen == st || rlen == 2 * st,
        idx >= st,
        pos == idx % rlen,
    ensures
        ((idx - st) % rlen) == (if rlen == st { pos } else if pos >= st { pos - st } else { pos + st }),
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(idx, rlen);
    let q = idx / rlen;
    if rlen == st {
        assert(idx - st == rlen * (q - 1) + pos) by (nonlinear_arith)
            requires idx == rlen * q + pos, rlen == st;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(idx - st, rlen, q - 1, pos);
    } else if pos >= st {
        assert(idx - st == rlen * q + (pos - st)) by (nonlinear_arith)
            requires idx == rlen * q + pos;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(idx - st, rlen, q, pos - st);
    } else {
        assert(idx - st == rlen * (q - 1) + (pos + st)) by (nonlinear_arith)
            requires idx == rlen * q + pos, rlen == 2 * st;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(idx - st, rlen, q - 1, pos + st);
    }
}

proof fn lemma_ring_lag2(idx: int, st: int, rlen: int, pos: int)
    requires
        st >= 1,
        rlen == 2 * st,
        idx >= 2 * st,
        pos == idx % rlen,
    ensures
        ((idx - 2 * st) % rlen) == pos,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(idx, rlen);
    let q = idx / rlen;
    assert(idx - 2 * st == rlen * (q - 1) + pos) by (nonlinear_arith)
        requires idx == rlen * q + pos, rlen == 2 * st;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(idx - 2 * st, rlen, q - 1, pos);
}

proof fn lemma_ring_pos_next(idx: int, rlen: int, pos: int)
    requires
        rlen >= 1,
        idx >= 0,
        pos == idx % rlen,
    ensures
        ((idx + 1) % rlen) == (if pos + 1 == rlen { 0 } else { pos + 1 }),
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(idx, rlen);
    let q = idx / rlen;
    if pos + 1 == rlen {
        assert(idx + 1 == (q + 1) * rlen + 0) by (nonlinear_arith)
            requires idx == rlen * q + pos, pos + 1 == rlen;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(idx + 1, rlen, q + 1, 0);
    } else {
        assert(idx + 1 == q * rlen + (pos + 1)) by (nonlinear_arith)
            requires idx == rlen * q + pos;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(idx + 1, rlen, q, pos + 1);
    }
}

/// Compact L1-resident rolling wavefront for `dither_cond` predictor stages.
///
/// Allocates `0` bytes for `Zero` / unit-length axes, `stride` `i64`s for `Ema` axes,
/// and `2 * stride` `i64`s for `Ar2` axes — typically `6x–128x` smaller than `n * m`.
struct DitherWavefront {
    ring: Vec<i64>,
    ring_off: Vec<usize>,
    ring_len: Vec<usize>,
    ring_pos: Vec<usize>,
}

impl DitherWavefront {
    spec fn wf_meta(
        &self,
        eff_shape: Seq<usize>,
        strides: Seq<usize>,
        preds: Seq<DitherAxisPred>,
        m: usize,
        idx: nat,
    ) -> bool {
        &&& self.ring@.len() <= usize::MAX
        &&& self.ring_off@.len() == m
        &&& self.ring_len@.len() == m
        &&& self.ring_pos@.len() == m
        &&& forall|a: int| 0 <= a < m ==> ({
            let rl = #[trigger] self.ring_len@[a];
            let ro = self.ring_off@[a];
            let rp = self.ring_pos@[a];
            let st = strides[a];
            &&& (ro as nat) + (rl as nat) <= self.ring@.len()
            &&& match preds[a] {
                DitherAxisPred::Zero => rl == 0,
                DitherAxisPred::Ema(_) => if eff_shape[a] < 2 { rl == 0 } else { rl == st },
                DitherAxisPred::Ar2(_) => if eff_shape[a] < 2 { rl == 0 } else { rl as nat == 2 * (st as nat) },
            }
            &&& (rl > 0 ==> (rp < rl && (rp as int) == (idx as int) % (rl as int)))
        })
        &&& forall|a1: int, a2: int|
            0 <= a1 < a2 < m ==> (self.ring_off@[a1] as nat) + (self.ring_len@[a1] as nat) <= (self.ring_off@[a2] as nat)
    }

    spec fn matches_stages(
        &self,
        flat_stages: Seq<i64>,
        fg_valid: Seq<bool>,
        idx: nat,
        n: usize,
        m: usize,
    ) -> bool {
        forall|a: int, t: int|
            0 <= a < m && self.ring_len@[a] > 0 && 0 <= t < idx && (idx as int) - t <= self.ring_len@[a] as int && fg_valid[t]
                ==> #[trigger] self.ring@[(self.ring_off@[a] as int) + (t % (self.ring_len@[a] as int))]
                    == flat_stages[a * (n as int) + t]
    }

    fn new(
        eff_shape: &[usize],
        strides: &[usize],
        preds: &[DitherAxisPred],
        n: usize,
        m: usize,
    ) -> (wf: Self)
        requires
            m <= 15,
            n <= (usize::MAX / 32),
            eff_shape@.len() == m,
            strides@.len() == m,
            preds@.len() == m,
            forall|a: int| 0 <= a < m ==> 1 <= (#[trigger] strides@[a] as nat) <= (n as nat) + 1,
        ensures
            wf.wf_meta(eff_shape@, strides@, preds@, m, 0),
    {
        let mut ring_off: Vec<usize> = Vec::with_capacity(m);
        let mut ring_len: Vec<usize> = Vec::with_capacity(m);
        let mut ring_pos: Vec<usize> = Vec::with_capacity(m);
        let mut total: usize = 0;
        let mut a: usize = 0;
        while a < m
            invariant
                0 <= a <= m <= 15,
                n <= (usize::MAX / 32),
                eff_shape@.len() == m,
                strides@.len() == m,
                preds@.len() == m,
                ring_off@.len() == a,
                ring_len@.len() == a,
                ring_pos@.len() == a,
                (total as nat) <= (a as nat) * (2 * ((n as nat) + 1)),
                forall|k: int| 0 <= k < m ==> 1 <= (#[trigger] strides@[k] as nat) <= (n as nat) + 1,
                forall|k: int| 0 <= k < a ==> ({
                    let rl = #[trigger] ring_len@[k];
                    let ro = ring_off@[k];
                    let st = strides@[k];
                    &&& (ro as nat) + (rl as nat) <= total as nat
                    &&& ring_pos@[k] == 0usize
                    &&& match preds@[k] {
                        DitherAxisPred::Zero => rl == 0,
                        DitherAxisPred::Ema(_) => if eff_shape@[k] < 2 { rl == 0 } else { rl == st },
                        DitherAxisPred::Ar2(_) => if eff_shape@[k] < 2 { rl == 0 } else { rl as nat == 2 * (st as nat) },
                    }
                }),
                forall|a1: int, a2: int|
                    0 <= a1 < a2 < a ==> (ring_off@[a1] as nat) + (ring_len@[a1] as nat) <= (ring_off@[a2] as nat),
            decreases m - a,
        {
            let st = strides[a];
            proof {
                assert(
                    2 * ((st as nat)) <= 2 * ((n as nat) + 1)
                    && (total as nat) + 2 * ((n as nat) + 1) <= ((a as nat) + 1) * (2 * ((n as nat) + 1))
                    && ((a as nat) + 1) * (2 * ((n as nat) + 1)) <= (usize::MAX as nat)
                ) by (nonlinear_arith)
                    requires
                        a < m,
                        m <= 15,
                        n <= (usize::MAX / 32),
                        st as nat <= (n as nat) + 1,
                        total as nat <= (a as nat) * (2 * ((n as nat) + 1));
            }
            let rlen: usize = match preds[a] {
                DitherAxisPred::Zero => 0,
                DitherAxisPred::Ema(_) => if eff_shape[a] < 2 { 0 } else { st },
                DitherAxisPred::Ar2(_) => if eff_shape[a] < 2 { 0 } else { 2 * st },
            };
            ring_off.push(total);
            ring_len.push(rlen);
            ring_pos.push(0);
            total = total + rlen;
            a += 1;
        }
        let ring = make_zero_i64_vec_dither(total);
        DitherWavefront {
            ring,
            ring_off,
            ring_len,
            ring_pos,
        }
    }

    #[inline(always)]
    fn eval_preds(
        &self,
        eff_shape: &[usize],
        strides: &[usize],
        preds: &[DitherAxisPred],
        a1s: &[i32],
        coord: &[usize],
        fg_valid: &[bool],
        stage_preds: &mut Vec<i64>,
        idx: usize,
        n: usize,
        m: usize,
        all_valid: bool,
        Ghost(flat_stages): Ghost<Seq<i64>>,
    ) -> (y_hat_q8: i64)
        requires
            idx < n,
            m <= 15,
            n <= (usize::MAX / 32),
            eff_shape@.len() == m,
            strides@.len() == m,
            preds@.len() == m,
            a1s@.len() == m,
            coord@.len() == m,
            old(stage_preds)@.len() == m,
            fg_valid@.len() == n,
            flat_stages.len() == (n as nat) * (m as nat),
            all_valid ==> forall|k: int| 0 <= k < n ==> #[trigger] fg_valid@[k],
            forall|k: int| 0 <= k < m ==> 1 <= (#[trigger] strides@[k] as nat) <= (n as nat) + 1,
            forall|k: int| 0 <= k < m ==> -15 <= #[trigger] a1s@[k] <= 16,
            forall|k: int| 0 <= k < m ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
            self.wf_meta(eff_shape@, strides@, preds@, m, idx as nat),
            self.matches_stages(flat_stages, fg_valid@, idx as nat, n, m),
        ensures
            final(stage_preds)@.len() == m,
            forall|k: int| 0 <= k < m && self.ring_len@[k] == 0 ==> final(stage_preds)@[k] == 0i64,
            (final(stage_preds)@, y_hat_q8)
                == eval_dither_stage_preds_spec(
                    eff_shape@, strides@, preds@, a1s@, coord@, fg_valid@, flat_stages, idx, n, m,
                ),
            final(stage_preds)@
                == eval_dither_stage_preds_spec(
                    eff_shape@, strides@, preds@, a1s@, coord@, fg_valid@, flat_stages, idx, n, m,
                ).0,
            y_hat_q8
                == eval_dither_stage_preds_spec(
                    eff_shape@, strides@, preds@, a1s@, coord@, fg_valid@, flat_stages, idx, n, m,
                ).1,
    {
        proof { reveal(eval_dither_stage_preds_spec); }
        let mut y_hat_q8: i64 = 0;
        let mut sp_acc: Ghost<Seq<i64>> = Ghost(Seq::empty());
        let mut a: usize = 0;
        while a < m
            invariant
                0 <= a <= m <= 15,
                idx < n,
                n <= (usize::MAX / 32),
                all_valid ==> forall|k: int| 0 <= k < n ==> #[trigger] fg_valid@[k],
                eff_shape@.len() == m,
                strides@.len() == m,
                preds@.len() == m,
                a1s@.len() == m,
                coord@.len() == m,
                stage_preds@.len() == m,
                fg_valid@.len() == n,
                flat_stages.len() == (n as nat) * (m as nat),
                sp_acc@.len() == a,
                forall|k: int| 0 <= k < a ==> #[trigger] stage_preds@[k] == sp_acc@[k],
                forall|k: int| 0 <= k < a && self.ring_len@[k] == 0 ==> stage_preds@[k] == 0i64,
                forall|k: int| 0 <= k < m ==> 1 <= (#[trigger] strides@[k] as nat) <= (n as nat) + 1,
                forall|k: int| 0 <= k < m ==> -15 <= #[trigger] a1s@[k] <= 16,
                forall|k: int| 0 <= k < m ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
                self.wf_meta(eff_shape@, strides@, preds@, m, idx as nat),
                self.matches_stages(flat_stages, fg_valid@, idx as nat, n, m),
                eval_dither_stage_preds_spec(
                    eff_shape@, strides@, preds@, a1s@, coord@, fg_valid@, flat_stages, idx, n, m,
                ) == eval_dither_stage_preds_loop_spec(
                    eff_shape@, strides@, preds@, a1s@, coord@, fg_valid@, flat_stages, idx, n, m,
                    a as nat, sp_acc@, y_hat_q8,
                ),
            decreases m - a,
        {
            proof { reveal(eval_dither_stage_preds_loop_spec); }
            let rlen = self.ring_len[a];
            let p_a: i64 = if rlen == 0 {
                0
            } else {
                let off = self.ring_off[a];
                let pos = self.ring_pos[a];
                let st_a = strides[a];
                let ca = coord[a];
                match preds[a] {
                    DitherAxisPred::Zero => 0,
                    DitherAxisPred::Ar2(c) => {
                        if ca >= 2
                            && idx >= 2 * st_a
                            && (all_valid || (fg_valid[idx - st_a] && fg_valid[idx - 2 * st_a]))
                        {
                            if c.c1 == 0 && c.c2 == 0 {
                                0
                            } else {
                                let p1 = if pos >= st_a { pos - st_a } else { pos + st_a };
                                proof {
                                    lemma_ring_lag1(idx as int, st_a as int, rlen as int, pos as int);
                                    lemma_ring_lag2(idx as int, st_a as int, rlen as int, pos as int);
                                    let t1: int = (idx - st_a) as int;
                                    let t2: int = (idx - 2 * st_a) as int;
                                    assert(self.ring@[(self.ring_off@[a as int] as int) + (t1 % (self.ring_len@[a as int] as int))]
                                        == flat_stages[(a as int) * (n as int) + t1]);
                                    assert(self.ring@[(self.ring_off@[a as int] as int) + (t2 % (self.ring_len@[a as int] as int))]
                                        == flat_stages[(a as int) * (n as int) + t2]);
                                }
                                eval_q4_pair_sat64(self.ring[off + p1], self.ring[off + pos], c.c1, c.c2)
                            }
                        } else if ca >= 1 && idx >= st_a && (all_valid || fg_valid[idx - st_a]) {
                            let a1 = a1s[a];
                            if a1 == 0 {
                                0
                            } else {
                                let p1 = if pos >= st_a { pos - st_a } else { pos + st_a };
                                proof {
                                    lemma_ring_lag1(idx as int, st_a as int, rlen as int, pos as int);
                                    let t1: int = (idx - st_a) as int;
                                    assert(self.ring@[(self.ring_off@[a as int] as int) + (t1 % (self.ring_len@[a as int] as int))]
                                        == flat_stages[(a as int) * (n as int) + t1]);
                                }
                                eval_q4_1lag_sat64(self.ring[off + p1], a1)
                            }
                        } else {
                            0
                        }
                    }
                    DitherAxisPred::Ema(_) => {
                        if ca >= 1 && idx >= st_a && (all_valid || fg_valid[idx - st_a]) {
                            proof {
                                lemma_ring_lag1(idx as int, st_a as int, rlen as int, pos as int);
                                let t1: int = (idx - st_a) as int;
                                assert(self.ring@[(self.ring_off@[a as int] as int) + (t1 % (self.ring_len@[a as int] as int))]
                                    == flat_stages[(a as int) * (n as int) + t1]);
                            }
                            self.ring[off + pos]
                        } else {
                            0
                        }
                    }
                }
            };
            stage_preds.set(a, p_a);
            sp_acc = Ghost(sp_acc@.push(p_a));
            y_hat_q8 = sat_add_i64(y_hat_q8, p_a);
            a += 1;
        }
        proof {
            reveal(eval_dither_stage_preds_loop_spec);
            assert(stage_preds@ =~= sp_acc@);
        }
        y_hat_q8
    }

    #[inline(always)]
    fn update_stages(
        &mut self,
        eff_shape: &[usize],
        strides: &[usize],
        preds: &[DitherAxisPred],
        coord: &[usize],
        fg_valid: &[bool],
        stage_preds: &[i64],
        cur_r_init: i64,
        idx: usize,
        n: usize,
        m: usize,
        all_valid: bool,
        Ghost(flat_stages): Ghost<Seq<i64>>,
    ) -> (next_flat: Ghost<Seq<i64>>)
        requires
            idx < n,
            m <= 15,
            n <= (usize::MAX / 32),
            eff_shape@.len() == m,
            strides@.len() == m,
            preds@.len() == m,
            coord@.len() == m,
            stage_preds@.len() == m,
            fg_valid@.len() == n,
            fg_valid@[idx as int],
            flat_stages.len() == (n as nat) * (m as nat),
            all_valid ==> forall|k: int| 0 <= k < n ==> #[trigger] fg_valid@[k],
            forall|k: int| 0 <= k < m ==> 1 <= (#[trigger] strides@[k] as nat) <= (n as nat) + 1,
            forall|k: int| 0 <= k < m ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
            forall|k: int| 0 <= k < m && old(self).ring_len@[k] == 0 ==> stage_preds@[k] == 0i64,
            old(self).wf_meta(eff_shape@, strides@, preds@, m, idx as nat),
            old(self).matches_stages(flat_stages, fg_valid@, idx as nat, n, m),
        ensures
            final(self).wf_meta(eff_shape@, strides@, preds@, m, (idx + 1) as nat),
            next_flat@.len() == (n as nat) * (m as nat),
            next_flat@ == update_dither_stages_spec(
                strides@, preds@, coord@, fg_valid@, stage_preds@, flat_stages, cur_r_init, idx, n, m,
            ),
            final(self).matches_stages(next_flat@, fg_valid@, (idx + 1) as nat, n, m),
    {
        proof { reveal(update_dither_stages_spec); }
        let mut ghost_flat: Ghost<Seq<i64>> = Ghost(flat_stages);
        let mut cur_r: i64 = cur_r_init;
        let mut ua: usize = 0;
        while ua < m
            invariant
                0 <= ua <= m <= 15,
                idx < n,
                n <= (usize::MAX / 32),
                eff_shape@.len() == m,
                strides@.len() == m,
                preds@.len() == m,
                coord@.len() == m,
                stage_preds@.len() == m,
                fg_valid@.len() == n,
                fg_valid@[idx as int],
                ghost_flat@.len() == (n as nat) * (m as nat),
                all_valid ==> forall|k: int| 0 <= k < n ==> #[trigger] fg_valid@[k],
                forall|k: int| 0 <= k < m ==> 1 <= (#[trigger] strides@[k] as nat) <= (n as nat) + 1,
                forall|k: int| 0 <= k < m ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
                forall|k: int| 0 <= k < m && self.ring_len@[k] == 0 ==> stage_preds@[k] == 0i64,
                self.ring_off@ == old(self).ring_off@,
                self.ring_len@ == old(self).ring_len@,
                self.ring_off@.len() == m,
                self.ring_len@.len() == m,
                self.ring@.len() == old(self).ring@.len(),
                self.ring@.len() <= usize::MAX,
                self.ring_pos@.len() == m,
                forall|a: int| 0 <= a < m ==> ({
                    let rl = #[trigger] self.ring_len@[a];
                    let ro = self.ring_off@[a];
                    let rp = self.ring_pos@[a];
                    let st = strides@[a];
                    &&& (ro as nat) + (rl as nat) <= self.ring@.len()
                    &&& match preds@[a] {
                        DitherAxisPred::Zero => rl == 0,
                        DitherAxisPred::Ema(_) => if eff_shape@[a] < 2 { rl == 0 } else { rl == st },
                        DitherAxisPred::Ar2(_) => if eff_shape@[a] < 2 { rl == 0 } else { rl as nat == 2 * (st as nat) },
                    }
                    &&& (rl > 0 && a < ua ==> (rp < rl && (rp as int) == ((idx + 1) as int) % (rl as int)))
                    &&& (rl > 0 && a >= ua ==> (rp < rl && (rp as int) == (idx as int) % (rl as int)))
                }),
                forall|a1: int, a2: int|
                    0 <= a1 < a2 < m ==> (self.ring_off@[a1] as nat) + (self.ring_len@[a1] as nat) <= (self.ring_off@[a2] as nat),
                forall|a: int, t: int|
                    0 <= a < ua && self.ring_len@[a] > 0 && 0 <= t <= idx && ((idx + 1) as int) - t <= self.ring_len@[a] as int && fg_valid@[t]
                        ==> #[trigger] self.ring@[(self.ring_off@[a] as int) + (t % (self.ring_len@[a] as int))]
                            == ghost_flat@[a * (n as int) + t],
                forall|a: int, t: int|
                    ua <= a < m && self.ring_len@[a] > 0 && 0 <= t < idx && (idx as int) - t <= self.ring_len@[a] as int && fg_valid@[t]
                        ==> #[trigger] self.ring@[(self.ring_off@[a] as int) + (t % (self.ring_len@[a] as int))]
                            == ghost_flat@[a * (n as int) + t],
                update_dither_stages_spec(
                    strides@, preds@, coord@, fg_valid@, stage_preds@, flat_stages, cur_r_init, idx, n, m,
                ) == update_dither_stages_loop_spec(
                    strides@, preds@, coord@, fg_valid@, stage_preds@, ghost_flat@, cur_r, idx, n, m, ua as nat,
                ),
            decreases m - ua,
        {
            proof { reveal(update_dither_stages_loop_spec); }
            let rlen = self.ring_len[ua];
            let st_a = strides[ua];
            if rlen > 0 {
                let off = self.ring_off[ua];
                let pos = self.ring_pos[ua];
                let stored: i64 = match preds[ua] {
                    DitherAxisPred::Ema(m_sh) => {
                        if coord[ua] >= 1 && idx >= st_a && (all_valid || fg_valid[idx - st_a]) {
                            ema_round_step_sat64(stage_preds[ua], cur_r, m_sh)
                        } else {
                            cur_r
                        }
                    }
                    _ => cur_r,
                };
                let ghost pre_ring = self.ring@;
                let ghost pre_flat = ghost_flat@;
                self.ring.set(off + pos, stored);
                let next_pos = if pos + 1 == rlen { 0 } else { pos + 1 };
                self.ring_pos.set(ua, next_pos);
                let ghost dst_off: int = ((ua as nat) * (n as nat) + (idx as nat)) as int;
                ghost_flat = Ghost(pre_flat.update(dst_off, stored));
                proof {
                    lemma_ring_pos_next(idx as int, rlen as int, pos as int);
                    assert(0 <= dst_off < (n as int) * (m as int)) by (nonlinear_arith)
                        requires ua < m, idx < n, dst_off == (ua as int) * (n as int) + (idx as int);
                    assert forall|a: int, t: int|
                        0 <= a <= ua as int && self.ring_len@[a] > 0 && 0 <= t <= idx as int
                        && ((idx + 1) as int) - t <= self.ring_len@[a] as int && fg_valid@[t]
                    implies #[trigger] self.ring@[(self.ring_off@[a] as int) + (t % (self.ring_len@[a] as int))]
                        == ghost_flat@[a * (n as int) + t]
                    by {
                        if a == ua as int {
                            if t == idx as int {
                                assert((self.ring_off@[a] as int) + (t % (self.ring_len@[a] as int)) == (off + pos) as int);
                            } else {
                                lemma_ring_mod_distinct(t, idx as int, rlen as int);
                                assert((self.ring_off@[a] as int) + (t % (self.ring_len@[a] as int)) != (off + pos) as int);
                                assert(a * (n as int) + t != dst_off);
                            }
                        } else {
                            assert((self.ring_off@[a] as int) + (self.ring_len@[a] as int) <= off as int);
                            assert((self.ring_off@[a] as int) + (t % (self.ring_len@[a] as int)) != (off + pos) as int);
                            assert(a * (n as int) + t != dst_off) by (nonlinear_arith)
                                requires 0 <= a < ua, 0 <= t <= idx < n, dst_off == (ua as int) * (n as int) + (idx as int);
                        }
                    };
                    assert forall|a: int, t: int|
                        (ua + 1) as int <= a < m && self.ring_len@[a] > 0 && 0 <= t < idx as int
                        && (idx as int) - t <= self.ring_len@[a] as int && fg_valid@[t]
                    implies #[trigger] self.ring@[(self.ring_off@[a] as int) + (t % (self.ring_len@[a] as int))]
                        == ghost_flat@[a * (n as int) + t]
                    by {
                        assert((off as int) + (rlen as int) <= (self.ring_off@[a] as int));
                        assert((self.ring_off@[a] as int) + (t % (self.ring_len@[a] as int)) != (off + pos) as int);
                        assert(a * (n as int) + t != dst_off) by (nonlinear_arith)
                            requires ua < a, 0 <= t < n, 0 <= idx < n, dst_off == (ua as int) * (n as int) + (idx as int);
                    };
                }
                if ua + 1 < m {
                    cur_r = sat_sub_i64(cur_r, stage_preds[ua]);
                }
            } else {
                let ghost stored_g: i64 = match preds@[ua as int] {
                    DitherAxisPred::Ema(m_sh) => {
                        if coord@[ua as int] >= 1 && idx >= st_a && fg_valid@[(idx - st_a) as int] {
                            ema_round_step_sat64_spec(stage_preds@[ua as int], cur_r, m_sh)
                        } else {
                            cur_r
                        }
                    }
                    _ => cur_r,
                };
                let ghost dst_off: int = ((ua as nat) * (n as nat) + (idx as nat)) as int;
                let ghost pre_flat = ghost_flat@;
                ghost_flat = Ghost(pre_flat.update(dst_off, stored_g));
                proof {
                    assert(stage_preds@[ua as int] == 0i64);
                    assert(sat_sub_i64_spec(cur_r, 0i64) == cur_r);
                    assert(0 <= dst_off < (n as int) * (m as int)) by (nonlinear_arith)
                        requires ua < m, idx < n, dst_off == (ua as int) * (n as int) + (idx as int);
                    assert forall|a: int, t: int|
                        0 <= a <= ua as int && self.ring_len@[a] > 0 && 0 <= t <= idx as int
                        && ((idx + 1) as int) - t <= self.ring_len@[a] as int && fg_valid@[t]
                    implies #[trigger] self.ring@[(self.ring_off@[a] as int) + (t % (self.ring_len@[a] as int))]
                        == ghost_flat@[a * (n as int) + t]
                    by {
                        assert(a != ua as int);
                        assert(a * (n as int) + t != dst_off) by (nonlinear_arith)
                            requires 0 <= a < ua, 0 <= t <= idx < n, dst_off == (ua as int) * (n as int) + (idx as int);
                    };
                    assert forall|a: int, t: int|
                        (ua + 1) as int <= a < m && self.ring_len@[a] > 0 && 0 <= t < idx as int
                        && (idx as int) - t <= self.ring_len@[a] as int && fg_valid@[t]
                    implies #[trigger] self.ring@[(self.ring_off@[a] as int) + (t % (self.ring_len@[a] as int))]
                        == ghost_flat@[a * (n as int) + t]
                    by {
                        assert(a * (n as int) + t != dst_off) by (nonlinear_arith)
                            requires ua < a, 0 <= t < n, 0 <= idx < n, dst_off == (ua as int) * (n as int) + (idx as int);
                    };
                }
            }
            ua += 1;
        }
        proof { reveal(update_dither_stages_loop_spec); }
        ghost_flat
    }

    #[inline(always)]
    fn advance_pos_only(
        &mut self,
        eff_shape: &[usize],
        strides: &[usize],
        preds: &[DitherAxisPred],
        fg_valid: &[bool],
        idx: usize,
        n: usize,
        m: usize,
        Ghost(flat_stages): Ghost<Seq<i64>>,
    )
        requires
            idx < n,
            m <= 15,
            eff_shape@.len() == m,
            strides@.len() == m,
            preds@.len() == m,
            fg_valid@.len() == n,
            !fg_valid@[idx as int],
            old(self).wf_meta(eff_shape@, strides@, preds@, m, idx as nat),
            old(self).matches_stages(flat_stages, fg_valid@, idx as nat, n, m),
        ensures
            final(self).wf_meta(eff_shape@, strides@, preds@, m, (idx + 1) as nat),
            final(self).matches_stages(flat_stages, fg_valid@, (idx + 1) as nat, n, m),
    {
        let mut a: usize = 0;
        while a < m
            invariant
                0 <= a <= m <= 15,
                idx < n,
                eff_shape@.len() == m,
                strides@.len() == m,
                preds@.len() == m,
                fg_valid@.len() == n,
                !fg_valid@[idx as int],
                self.ring@ == old(self).ring@,
                self.ring_off@ == old(self).ring_off@,
                self.ring_len@ == old(self).ring_len@,
                self.ring_off@.len() == m,
                self.ring_len@.len() == m,
                self.ring_pos@.len() == m,
                forall|k: int| 0 <= k < m ==> ({
                    let rl = #[trigger] self.ring_len@[k];
                    let ro = self.ring_off@[k];
                    let rp = self.ring_pos@[k];
                    let st = strides@[k];
                    &&& (ro as nat) + (rl as nat) <= self.ring@.len()
                    &&& match preds@[k] {
                        DitherAxisPred::Zero => rl == 0,
                        DitherAxisPred::Ema(_) => if eff_shape@[k] < 2 { rl == 0 } else { rl == st },
                        DitherAxisPred::Ar2(_) => if eff_shape@[k] < 2 { rl == 0 } else { rl as nat == 2 * (st as nat) },
                    }
                    &&& (rl > 0 && k < a ==> (rp < rl && (rp as int) == ((idx + 1) as int) % (rl as int)))
                    &&& (rl > 0 && k >= a ==> (rp < rl && (rp as int) == (idx as int) % (rl as int)))
                }),
                forall|a1: int, a2: int|
                    0 <= a1 < a2 < m ==> (self.ring_off@[a1] as nat) + (self.ring_len@[a1] as nat) <= (self.ring_off@[a2] as nat),
            decreases m - a,
        {
            let rlen = self.ring_len[a];
            if rlen > 0 {
                let pos = self.ring_pos[a];
                let next_pos = if pos + 1 == rlen { 0 } else { pos + 1 };
                self.ring_pos.set(a, next_pos);
                proof { lemma_ring_pos_next(idx as int, rlen as int, pos as int); }
            }
            a += 1;
        }
    }

    spec fn wf_outer_meta(
        &self,
        eff_shape: Seq<usize>,
        strides: Seq<usize>,
        preds: Seq<DitherAxisPred>,
        outer_m: usize,
        row_base: nat,
    ) -> bool {
        &&& self.ring@.len() <= usize::MAX
        &&& self.ring_off@.len() >= outer_m
        &&& self.ring_len@.len() >= outer_m
        &&& self.ring_pos@.len() >= outer_m
        &&& forall|a: int| 0 <= a < outer_m ==> ({
            let rl = #[trigger] self.ring_len@[a];
            let ro = self.ring_off@[a];
            let rp = self.ring_pos@[a];
            let st = strides[a];
            &&& (ro as nat) + (rl as nat) <= self.ring@.len()
            &&& match preds[a] {
                DitherAxisPred::Zero => rl == 0,
                DitherAxisPred::Ema(_) => if eff_shape[a] < 2 { rl == 0 } else { rl == st },
                DitherAxisPred::Ar2(_) => if eff_shape[a] < 2 { rl == 0 } else { rl as nat == 2 * (st as nat) },
            }
            &&& (rl > 0 ==> (rp < rl && (rp as int) == (row_base as int) % (rl as int)))
        })
        &&& forall|a1: int, a2: int|
            0 <= a1 < a2 < outer_m ==> (self.ring_off@[a1] as nat) + (self.ring_len@[a1] as nat) <= (self.ring_off@[a2] as nat)
    }

    spec fn matches_outer_stages(
        &self,
        flat_stages: Seq<i64>,
        row_base: nat,
        n: usize,
        outer_m: usize,
    ) -> bool {
        forall|a: int, t: int|
            0 <= a < outer_m && self.ring_len@[a] > 0 && 0 <= t < row_base && (row_base as int) - t <= self.ring_len@[a] as int
                ==> #[trigger] self.ring@[(self.ring_off@[a] as int) + (t % (self.ring_len@[a] as int))]
                    == flat_stages[a * (n as int) + t]
    }

    /// Precompute outer-axis predictions (`0..outer_m`) for an entire row `row_base..row_base+row_len`
    /// in contiguous, branch-free, vectorizable loops (one `match preds[a]` per row instead of per sample!).
    #[cfg_attr(verus_only, verifier::rlimit(120))]
    fn eval_outer_row_exec(
        &self,
        eff_shape: &[usize],
        strides: &[usize],
        preds: &[DitherAxisPred],
        a1s: &[i32],
        coord: &[usize],
        row_base: usize,
        row_len: usize,
        outer_m: usize,
        n: usize,
        row_outer_sum: &mut Vec<i64>,
        row_outer_sp: &mut Vec<i64>,
        Ghost(flat_stages): Ghost<Seq<i64>>,
    ) -> (row_safe: bool)
        requires
            row_len >= 1,
            row_base + row_len <= n,
            n <= (usize::MAX / 32),
            outer_m + 1 == eff_shape@.len(),
            eff_shape@.len() <= 15,
            strides@.len() == eff_shape@.len(),
            preds@.len() == eff_shape@.len(),
            a1s@.len() == eff_shape@.len(),
            coord@.len() == eff_shape@.len(),
            old(row_outer_sum)@.len() == row_len,
            old(row_outer_sp)@.len() == (outer_m as nat) * (row_len as nat),
            flat_stages.len() == (n as nat) * (eff_shape@.len() as nat),
            (row_base as nat) % (row_len as nat) == 0,
            forall|a: int| 0 <= a < outer_m ==> (
                1 <= (#[trigger] strides@[a] as nat) <= (n as nat) + 1
                && (strides@[a] as nat) % (row_len as nat) == 0
            ),
            forall|k: int| 0 <= k < eff_shape@.len() ==> -15 <= #[trigger] a1s@[k] <= 16,
            forall|k: int| 0 <= k < eff_shape@.len() ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
            self.wf_outer_meta(eff_shape@, strides@, preds@, outer_m, row_base as nat),
            self.matches_outer_stages(flat_stages, row_base as nat, n, outer_m),
        ensures
            final(row_outer_sum)@.len() == row_len,
            final(row_outer_sp)@.len() == (outer_m as nat) * (row_len as nat),
            forall|c: int| 0 <= c < row_len ==>
                #[trigger] final(row_outer_sum)@[c]
                    == sum_outer_sp_spec(final(row_outer_sp)@, row_len as int, outer_m as int, c),
            row_safe ==> (forall|a: int, c: int|
                0 <= a < outer_m && 0 <= c < row_len ==> (
                    -0x000F_FFFF_FFFF_FFFFi64 <= #[trigger] final(row_outer_sp)@[a * (row_len as int) + c]
                    && final(row_outer_sp)@[a * (row_len as int) + c] <= 0x000F_FFFF_FFFF_FFFFi64
                )),
            forall|c: int| 0 <= c < row_len ==> ({
                let sp_c = Seq::new(outer_m as nat, |a: int| final(row_outer_sp)@[a * (row_len as int) + c]);
                let coord_c = coord@.update(outer_m as int, c as usize);
                let all_true = Seq::new(n as nat, |_k: int| true);
                eval_dither_stage_preds_loop_spec(
                    eff_shape@, strides@, preds@, a1s@, coord_c, all_true,
                    flat_stages, (row_base + c) as usize, n, outer_m,
                    0, Seq::empty(), 0i64,
                ) == (sp_c, #[trigger] final(row_outer_sum)@[c])
            }),
    {
        let m = outer_m + 1;
        let ghost all_true = Seq::new(n as nat, |_k: int| true);
        let mut ci0: usize = 0;
        while ci0 < row_len
            invariant
                0 <= ci0 <= row_len,
                row_outer_sum@.len() == row_len,
                forall|c: int| 0 <= c < ci0 ==> row_outer_sum@[c] == 0i64,
            decreases row_len - ci0,
        {
            row_outer_sum.set(ci0, 0i64);
            ci0 += 1;
        }
        proof {
            assert forall|c: int| 0 <= c < row_len implies ({
                let sp_c = Seq::new(0nat, |k: int| row_outer_sp@[k * (row_len as int) + c]);
                let coord_c = coord@.update(outer_m as int, c as usize);
                eval_dither_stage_preds_loop_spec(
                    eff_shape@, strides@, preds@, a1s@, coord_c, all_true,
                    flat_stages, (row_base + c) as usize, n, outer_m,
                    0, Seq::empty(), 0i64,
                ) == eval_dither_stage_preds_loop_spec(
                    eff_shape@, strides@, preds@, a1s@, coord_c, all_true,
                    flat_stages, (row_base + c) as usize, n, outer_m,
                    0nat, sp_c, #[trigger] row_outer_sum@[c],
                )
            }) by {
                assert(Seq::new(0nat, |k: int| row_outer_sp@[k * (row_len as int) + c]) =~= Seq::<i64>::empty());
            };
        }
        let mut row_safe = true;
        let mut a: usize = 0;
        while a < outer_m
            invariant
                0 <= a <= outer_m,
                m == outer_m + 1,
                m == eff_shape@.len(),
                m <= 15,
                row_len >= 1,
                row_base + row_len <= n,
                n <= (usize::MAX / 32),
                strides@.len() == m,
                preds@.len() == m,
                a1s@.len() == m,
                coord@.len() == m,
                row_outer_sum@.len() == row_len,
                row_outer_sp@.len() == (outer_m as nat) * (row_len as nat),
                flat_stages.len() == (n as nat) * (m as nat),
                all_true == Seq::new(n as nat, |_k: int| true),
                (row_base as nat) % (row_len as nat) == 0,
                forall|k: int| 0 <= k < outer_m ==> (
                    1 <= (#[trigger] strides@[k] as nat) <= (n as nat) + 1
                    && (strides@[k] as nat) % (row_len as nat) == 0
                ),
                forall|k: int| 0 <= k < m ==> -15 <= #[trigger] a1s@[k] <= 16,
                forall|k: int| 0 <= k < m ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
                self.wf_outer_meta(eff_shape@, strides@, preds@, outer_m, row_base as nat),
                self.matches_outer_stages(flat_stages, row_base as nat, n, outer_m),
                forall|c: int| 0 <= c < row_len ==>
                    #[trigger] row_outer_sum@[c]
                        == sum_outer_sp_spec(row_outer_sp@, row_len as int, a as int, c),
                row_safe ==> (forall|k: int, c: int|
                    0 <= k < a && 0 <= c < row_len ==> (
                        -0x000F_FFFF_FFFF_FFFFi64 <= #[trigger] row_outer_sp@[k * (row_len as int) + c]
                        && row_outer_sp@[k * (row_len as int) + c] <= 0x000F_FFFF_FFFF_FFFFi64
                    )),
                forall|c: int| 0 <= c < row_len ==> ({
                    let sp_c = Seq::new(a as nat, |k: int| row_outer_sp@[k * (row_len as int) + c]);
                    let coord_c = coord@.update(outer_m as int, c as usize);
                    eval_dither_stage_preds_loop_spec(
                        eff_shape@, strides@, preds@, a1s@, coord_c, all_true,
                        flat_stages, (row_base + c) as usize, n, outer_m,
                        0, Seq::empty(), 0i64,
                    ) == eval_dither_stage_preds_loop_spec(
                        eff_shape@, strides@, preds@, a1s@, coord_c, all_true,
                        flat_stages, (row_base + c) as usize, n, outer_m,
                        a as nat, sp_c, #[trigger] row_outer_sum@[c],
                    )
                }),
            decreases outer_m - a,
        {
            let rlen = self.ring_len[a];
            proof {
                assert((a as nat) * (row_len as nat) + (row_len as nat) <= (outer_m as nat) * (row_len as nat))
                    by (nonlinear_arith)
                    requires a < outer_m;
                assert((outer_m as nat) * (row_len as nat) <= usize::MAX as nat) by (nonlinear_arith)
                    requires outer_m <= 14, row_len <= n, n <= (usize::MAX / 32);
            }
            let a_off = a * row_len;
            if rlen == 0 {
                let mut c: usize = 0;
                while c < row_len
                    invariant
                        0 <= c <= row_len,
                        a < outer_m,
                        rlen == 0,
                        rlen == self.ring_len@[a as int],
                        a_off == a * row_len,
                        (a_off as nat) + (row_len as nat) <= row_outer_sp@.len(),
                        row_outer_sp@.len() == (outer_m as nat) * (row_len as nat),
                        row_outer_sp@.len() <= usize::MAX as nat,
                        row_outer_sum@.len() == row_len,
                        forall|cc: int| 0 <= cc < row_len ==>
                            #[trigger] row_outer_sum@[cc]
                                == sum_outer_sp_spec(row_outer_sp@, row_len as int, a as int, cc),
                        row_safe ==> (forall|k: int, cc: int|
                            0 <= k < a && 0 <= cc < row_len ==> (
                                -0x000F_FFFF_FFFF_FFFFi64 <= #[trigger] row_outer_sp@[k * (row_len as int) + cc]
                                && row_outer_sp@[k * (row_len as int) + cc] <= 0x000F_FFFF_FFFF_FFFFi64
                            )),
                        forall|cc: int| 0 <= cc < c ==> #[trigger] row_outer_sp@[(a_off as int) + cc] == 0i64,
                        forall|cc: int| 0 <= cc < row_len ==> ({
                            let sp_c = Seq::new(a as nat, |k: int| row_outer_sp@[k * (row_len as int) + cc]);
                            let coord_c = coord@.update(outer_m as int, cc as usize);
                            eval_dither_stage_preds_loop_spec(
                                eff_shape@, strides@, preds@, a1s@, coord_c, all_true,
                                flat_stages, (row_base + cc) as usize, n, outer_m,
                                0, Seq::empty(), 0i64,
                            ) == eval_dither_stage_preds_loop_spec(
                                eff_shape@, strides@, preds@, a1s@, coord_c, all_true,
                                flat_stages, (row_base + cc) as usize, n, outer_m,
                                a as nat, sp_c, #[trigger] row_outer_sum@[cc],
                            )
                        }),
                    decreases row_len - c,
                {
                    let ghost pre_sp = row_outer_sp@;
                    row_outer_sp.set(a_off + c, 0i64);
                    proof {
                        assert(row_outer_sp@[(a_off as int) + (c as int)] == 0i64);
                        assert forall|k: int, cc: int| #![trigger row_outer_sp@[k * (row_len as int) + cc]]
                            0 <= k < a && 0 <= cc < row_len implies
                            k * (row_len as int) + cc != (a_off as int) + (c as int)
                        by {
                            assert(k * (row_len as int) + cc < (a as int) * (row_len as int)) by (nonlinear_arith)
                                requires 0 <= k < a, 0 <= cc < row_len;
                        };
                        assert forall|cc: int| #![trigger row_outer_sum@[cc]] 0 <= cc < row_len implies
                            Seq::new(a as nat, |k: int| row_outer_sp@[k * (row_len as int) + cc])
                                =~= Seq::new(a as nat, |k: int| pre_sp[k * (row_len as int) + cc])
                            && sum_outer_sp_spec(row_outer_sp@, row_len as int, a as int, cc)
                                == sum_outer_sp_spec(pre_sp, row_len as int, a as int, cc)
                        by {
                            lemma_sum_outer_sp_ext(row_outer_sp@, pre_sp, row_len as int, a as int, cc);
                        };
                    }
                    c += 1;
                }
                proof {
                    assert forall|cc: int| 0 <= cc < row_len implies ({
                        let sp_next = Seq::new((a + 1) as nat, |k: int| row_outer_sp@[k * (row_len as int) + cc]);
                        let coord_c = coord@.update(outer_m as int, cc as usize);
                        eval_dither_stage_preds_loop_spec(
                            eff_shape@, strides@, preds@, a1s@, coord_c, all_true,
                            flat_stages, (row_base + cc) as usize, n, outer_m,
                            0, Seq::empty(), 0i64,
                        ) == eval_dither_stage_preds_loop_spec(
                            eff_shape@, strides@, preds@, a1s@, coord_c, all_true,
                            flat_stages, (row_base + cc) as usize, n, outer_m,
                            (a + 1) as nat, sp_next, #[trigger] row_outer_sum@[cc],
                        )
                    }) by {
                        reveal_with_fuel(eval_dither_stage_preds_loop_spec, 1);
                        let sp_prev = Seq::new(a as nat, |k: int| row_outer_sp@[k * (row_len as int) + cc]);
                        let sp_next = Seq::new((a + 1) as nat, |k: int| row_outer_sp@[k * (row_len as int) + cc]);
                        assert(sp_prev.push(0i64) =~= sp_next);
                        assert(sat_add_i64_spec(row_outer_sum@[cc], 0i64) == row_outer_sum@[cc]) by {
                            reveal(crate::predictor::sat_signed_spec);
                        };
                    };
                }
                a += 1;
                continue;
            }
            let off = self.ring_off[a];
            let pos = self.ring_pos[a];
            let st_a = strides[a];
            let ca = coord[a];
            proof {
                lemma_ring_row_slice_bounds(row_base as int, row_len as int, st_a as int, rlen as int, pos as int);
            }
            let p1_base: usize = if rlen == 2 * st_a {
                if pos >= st_a { pos - st_a } else { pos + st_a }
            } else {
                pos
            };
            let mode_tag: u8 = match preds[a] {
                DitherAxisPred::Zero => 0u8,
                DitherAxisPred::Ema(_) => if ca >= 1 && row_base >= st_a { 1u8 } else { 0u8 },
                DitherAxisPred::Ar2(c_ar) => {
                    if ca >= 2 && row_base >= 2 * st_a {
                        if c_ar.c1 == 0 && c_ar.c2 == 0 { 0u8 } else { 2u8 }
                    } else if ca >= 1 && row_base >= st_a {
                        if a1s[a] == 0 { 0u8 } else { 3u8 }
                    } else {
                        0u8
                    }
                }
            };
            let (c1_a, c2_a): (i32, i32) = match preds[a] {
                DitherAxisPred::Ar2(c_ar) => (c_ar.c1, c_ar.c2),
                _ => (0, 0),
            };
            let a1_a = a1s[a];
            let mut c: usize = 0;
            while c < row_len
                invariant
                    0 <= c <= row_len,
                    a < outer_m,
                    m == outer_m + 1,
                    m == eff_shape@.len(),
                    m <= 15,
                    row_len >= 1,
                    row_base + row_len <= n,
                    n <= (usize::MAX / 32),
                    rlen > 0,
                    rlen == self.ring_len@[a as int],
                    off == self.ring_off@[a as int],
                    pos == self.ring_pos@[a as int],
                    st_a == strides@[a as int],
                    ca == coord@[a as int],
                    a_off == a * row_len,
                    (a_off as nat) + (row_len as nat) <= row_outer_sp@.len(),
                    row_outer_sp@.len() <= usize::MAX as nat,
                    (off as nat) + (rlen as nat) <= self.ring@.len(),
                    (pos as nat) + (row_len as nat) <= (rlen as nat),
                    (p1_base as nat) + (row_len as nat) <= (rlen as nat),
                    rlen == st_a || rlen as nat == 2 * (st_a as nat),
                    (p1_base as int) == (if rlen as nat == 2 * (st_a as nat) {
                        if pos >= st_a { (pos as int) - (st_a as int) } else { (pos as int) + (st_a as int) }
                    } else { pos as int }),
                    (row_base as nat) % (row_len as nat) == 0,
                    (st_a as nat) % (row_len as nat) == 0,
                    (pos as int) == (row_base as int) % (rlen as int),
                    mode_tag == match preds@[a as int] {
                        DitherAxisPred::Zero => 0u8,
                        DitherAxisPred::Ema(_) => if ca >= 1 && row_base >= st_a { 1u8 } else { 0u8 },
                        DitherAxisPred::Ar2(c_ar) =>
                            if ca >= 2 && row_base >= 2 * st_a {
                                if c_ar.c1 == 0 && c_ar.c2 == 0 { 0u8 } else { 2u8 }
                            } else if ca >= 1 && row_base >= st_a {
                                if a1_a == 0 { 0u8 } else { 3u8 }
                            } else { 0u8 },
                    },
                    match preds@[a as int] {
                        DitherAxisPred::Ar2(c_ar) => c1_a == c_ar.c1 && c2_a == c_ar.c2,
                        _ => true,
                    },
                    a1_a == a1s@[a as int],
                    -15 <= a1_a <= 16,
                    dither_axis_pred_wf_spec(preds@[a as int]),
                    strides@.len() == m,
                    preds@.len() == m,
                    a1s@.len() == m,
                    coord@.len() == m,
                    row_outer_sum@.len() == row_len,
                    row_outer_sp@.len() == (outer_m as nat) * (row_len as nat),
                    flat_stages.len() == (n as nat) * (m as nat),
                    all_true == Seq::new(n as nat, |_k: int| true),
                    self.wf_outer_meta(eff_shape@, strides@, preds@, outer_m, row_base as nat),
                    self.matches_outer_stages(flat_stages, row_base as nat, n, outer_m),
                    forall|cc: int| 0 <= cc < c ==>
                        #[trigger] row_outer_sum@[cc]
                            == sum_outer_sp_spec(row_outer_sp@, row_len as int, (a + 1) as int, cc),
                    forall|cc: int| c <= cc < row_len ==>
                        #[trigger] row_outer_sum@[cc]
                            == sum_outer_sp_spec(row_outer_sp@, row_len as int, a as int, cc),
                    row_safe ==> (forall|k: int, cc: int|
                        ((0 <= k < a && 0 <= cc < row_len) || (k == a as int && 0 <= cc < c)) ==> (
                            -0x000F_FFFF_FFFF_FFFFi64 <= #[trigger] row_outer_sp@[k * (row_len as int) + cc]
                            && row_outer_sp@[k * (row_len as int) + cc] <= 0x000F_FFFF_FFFF_FFFFi64
                        )),
                    forall|cc: int| 0 <= cc < c ==> ({
                        let sp_next = Seq::new((a + 1) as nat, |k: int| row_outer_sp@[k * (row_len as int) + cc]);
                        let coord_c = coord@.update(outer_m as int, cc as usize);
                        eval_dither_stage_preds_loop_spec(
                            eff_shape@, strides@, preds@, a1s@, coord_c, all_true,
                            flat_stages, (row_base + cc) as usize, n, outer_m,
                            0, Seq::empty(), 0i64,
                        ) == eval_dither_stage_preds_loop_spec(
                            eff_shape@, strides@, preds@, a1s@, coord_c, all_true,
                            flat_stages, (row_base + cc) as usize, n, outer_m,
                            (a + 1) as nat, sp_next, #[trigger] row_outer_sum@[cc],
                        )
                    }),
                    forall|cc: int| c <= cc < row_len ==> ({
                        let sp_prev = Seq::new(a as nat, |k: int| row_outer_sp@[k * (row_len as int) + cc]);
                        let coord_c = coord@.update(outer_m as int, cc as usize);
                        eval_dither_stage_preds_loop_spec(
                            eff_shape@, strides@, preds@, a1s@, coord_c, all_true,
                            flat_stages, (row_base + cc) as usize, n, outer_m,
                            0, Seq::empty(), 0i64,
                        ) == eval_dither_stage_preds_loop_spec(
                            eff_shape@, strides@, preds@, a1s@, coord_c, all_true,
                            flat_stages, (row_base + cc) as usize, n, outer_m,
                            a as nat, sp_prev, #[trigger] row_outer_sum@[cc],
                        )
                    }),
                decreases row_len - c,
            {
                let p_a: i64 = if mode_tag == 0 {
                    0i64
                } else if mode_tag == 1 {
                    self.ring[off + pos + c]
                } else if mode_tag == 2 {
                    eval_q4_pair_sat64(self.ring[off + p1_base + c], self.ring[off + pos + c], c1_a, c2_a)
                } else {
                    eval_q4_1lag_sat64(self.ring[off + p1_base + c], a1_a)
                };
                if p_a < -0x000F_FFFF_FFFF_FFFFi64 || p_a > 0x000F_FFFF_FFFF_FFFFi64 {
                    row_safe = false;
                }
                let prev_sum = row_outer_sum[c];
                let ghost pre_sp = row_outer_sp@;
                row_outer_sp.set(a_off + c, p_a);
                row_outer_sum.set(c, sat_add_i64(prev_sum, p_a));
                proof {
                    lemma_ring_row_elem_lags(
                        row_base as int, row_len as int, c as int, st_a as int, rlen as int, pos as int, p1_base as int,
                    );
                    assert(st_a >= row_len) by {
                        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(st_a as int, row_len as int);
                        assert((st_a as int) / (row_len as int) >= 1) by (nonlinear_arith)
                            requires (st_a as int) == (row_len as int) * ((st_a as int) / (row_len as int)), st_a >= 1, row_len >= 1;
                    };
                    assert forall|k: int, cc: int| #![trigger row_outer_sp@[k * (row_len as int) + cc]]
                        0 <= k < a && 0 <= cc < row_len implies
                        k * (row_len as int) + cc != (a_off as int) + (c as int)
                    by {
                        assert(k * (row_len as int) + cc < (a as int) * (row_len as int)) by (nonlinear_arith)
                            requires 0 <= k < a, 0 <= cc < row_len;
                    };
                    assert forall|cc: int| #![trigger row_outer_sum@[cc]] 0 <= cc < c implies
                        Seq::new((a + 1) as nat, |k: int| row_outer_sp@[k * (row_len as int) + cc])
                            =~= Seq::new((a + 1) as nat, |k: int| pre_sp[k * (row_len as int) + cc])
                        && sum_outer_sp_spec(row_outer_sp@, row_len as int, (a + 1) as int, cc)
                            == sum_outer_sp_spec(pre_sp, row_len as int, (a + 1) as int, cc)
                    by {
                        lemma_sum_outer_sp_ext(row_outer_sp@, pre_sp, row_len as int, (a + 1) as int, cc);
                    };
                    assert forall|cc: int| #![trigger row_outer_sum@[cc]] c < cc < row_len implies
                        Seq::new(a as nat, |k: int| row_outer_sp@[k * (row_len as int) + cc])
                            =~= Seq::new(a as nat, |k: int| pre_sp[k * (row_len as int) + cc])
                        && sum_outer_sp_spec(row_outer_sp@, row_len as int, a as int, cc)
                            == sum_outer_sp_spec(pre_sp, row_len as int, a as int, cc)
                    by {
                        lemma_sum_outer_sp_ext(row_outer_sp@, pre_sp, row_len as int, a as int, cc);
                    };
                    lemma_sum_outer_sp_ext(row_outer_sp@, pre_sp, row_len as int, a as int, c as int);
                    reveal_with_fuel(eval_dither_stage_preds_loop_spec, 1);
                    let coord_c = coord@.update(outer_m as int, c as usize);
                    let sp_prev = Seq::new(a as nat, |k: int| pre_sp[k * (row_len as int) + (c as int)]);
                    let sp_next = Seq::new((a + 1) as nat, |k: int| row_outer_sp@[k * (row_len as int) + (c as int)]);
                    assert(sp_prev.push(p_a) =~= sp_next);
                    if mode_tag == 1 {
                        let t1: int = (row_base + c - st_a) as int;
                        assert(t1 < row_base as int && (row_base as int) - t1 <= rlen as int);
                        assert(t1 % (rlen as int) == (pos + c) as int);
                        assert(self.ring@[(self.ring_off@[a as int] as int) + (t1 % (self.ring_len@[a as int] as int))]
                            == flat_stages[(a as int) * (n as int) + t1]);
                    } else if mode_tag == 2 {
                        let t1: int = (row_base + c - st_a) as int;
                        let t2: int = (row_base + c - 2 * st_a) as int;
                        assert(t1 < row_base as int && (row_base as int) - t1 <= rlen as int);
                        assert(t2 < row_base as int && (row_base as int) - t2 <= rlen as int);
                        assert(t1 % (rlen as int) == (p1_base + c) as int);
                        assert(t2 % (rlen as int) == (pos + c) as int);
                        assert(self.ring@[(self.ring_off@[a as int] as int) + (t1 % (self.ring_len@[a as int] as int))]
                            == flat_stages[(a as int) * (n as int) + t1]);
                        assert(self.ring@[(self.ring_off@[a as int] as int) + (t2 % (self.ring_len@[a as int] as int))]
                            == flat_stages[(a as int) * (n as int) + t2]);
                    } else if mode_tag == 3 {
                        let t1: int = (row_base + c - st_a) as int;
                        assert(t1 < row_base as int && (row_base as int) - t1 <= rlen as int);
                        assert(t1 % (rlen as int) == (p1_base + c) as int);
                        assert(self.ring@[(self.ring_off@[a as int] as int) + (t1 % (self.ring_len@[a as int] as int))]
                            == flat_stages[(a as int) * (n as int) + t1]);
                    }
                    if row_base < st_a {
                        assert((row_base as int) + (c as int) < (st_a as int)) by {
                            lemma_div_lt_plus_rem(row_base as int, st_a as int, row_len as int, c as int);
                        };
                    }
                    if row_base < 2 * st_a {
                        assert((row_base as int) + (c as int) < 2 * (st_a as int)) by {
                            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(st_a as int, row_len as int);
                            let qst = (st_a as int) / (row_len as int);
                            assert(2 * (st_a as int) == (2 * qst) * (row_len as int)) by (nonlinear_arith)
                                requires (st_a as int) == (row_len as int) * qst;
                            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                                2 * (st_a as int), row_len as int, 2 * qst, 0,
                            );
                            lemma_div_lt_plus_rem(row_base as int, 2 * (st_a as int), row_len as int, c as int);
                        };
                    }
                }
                c += 1;
            }
            a += 1;
        }
        proof {
            reveal_with_fuel(eval_dither_stage_preds_loop_spec, 1);
        }
        row_safe
    }

    /// Update outer-axis ring slices (`0..outer_m`) for an entire row `row_base..row_base+row_len`
    /// in tight contiguous loops and advance `ring_pos[a]` once per row.
    #[cfg_attr(verus_only, verifier::rlimit(120))]
    fn update_outer_row_exec(
        &mut self,
        eff_shape: &[usize],
        strides: &[usize],
        preds: &[DitherAxisPred],
        coord: &[usize],
        row_cur: &mut Vec<i64>,
        row_outer_sp: &[i64],
        row_base: usize,
        row_len: usize,
        outer_m: usize,
        n: usize,
        Ghost(flat_stages): Ghost<Seq<i64>>,
    )
        requires
            row_len >= 1,
            row_base + row_len <= n,
            n <= (usize::MAX / 32),
            outer_m + 1 == eff_shape@.len(),
            eff_shape@.len() <= 15,
            strides@.len() == eff_shape@.len(),
            preds@.len() == eff_shape@.len(),
            coord@.len() == eff_shape@.len(),
            old(row_cur)@.len() == row_len,
            row_outer_sp@.len() == (outer_m as nat) * (row_len as nat),
            flat_stages.len() == (n as nat) * (eff_shape@.len() as nat),
            (row_base as nat) % (row_len as nat) == 0,
            forall|a: int| 0 <= a < outer_m ==> (
                1 <= (#[trigger] strides@[a] as nat) <= (n as nat) + 1
                && (strides@[a] as nat) % (row_len as nat) == 0
            ),
            forall|k: int| 0 <= k < eff_shape@.len() ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
            old(self).wf_outer_meta(eff_shape@, strides@, preds@, outer_m, row_base as nat),
            old(self).matches_outer_stages(flat_stages, row_base as nat, n, outer_m),
            forall|a: int, c: int| #![trigger flat_stages[a * (n as int) + (row_base as int) + c]]
                0 <= a < outer_m && 0 <= c < row_len ==> ({
                let cur_a = sat_sub_chain_spec(old(row_cur)@[c], row_outer_sp@, row_len as int, a, c);
                let sp_a = row_outer_sp@[a * (row_len as int) + c];
                let st_a = strides@[a];
                let stored = match preds@[a] {
                    DitherAxisPred::Ema(m_sh) =>
                        if coord@[a] >= 1 && (row_base + c) >= st_a {
                            ema_round_step_sat64_spec(sp_a, cur_a, m_sh)
                        } else {
                            cur_a
                        },
                    _ => cur_a,
                };
                flat_stages[a * (n as int) + (row_base as int) + c] == stored
            }),
        ensures
            final(row_cur)@.len() == row_len,
            final(self).wf_outer_meta(eff_shape@, strides@, preds@, outer_m, (row_base + row_len) as nat),
            final(self).matches_outer_stages(flat_stages, (row_base + row_len) as nat, n, outer_m),
    {
        let ghost row_cur_init = row_cur@;
        let mut a: usize = 0;
        while a < outer_m
            invariant
                0 <= a <= outer_m,
                outer_m + 1 == eff_shape@.len(),
                eff_shape@.len() <= 15,
                row_len >= 1,
                row_base + row_len <= n,
                n <= (usize::MAX / 32),
                strides@.len() == eff_shape@.len(),
                preds@.len() == eff_shape@.len(),
                coord@.len() == eff_shape@.len(),
                row_cur_init.len() == row_len,
                row_cur@.len() == row_len,
                row_outer_sp@.len() == (outer_m as nat) * (row_len as nat),
                flat_stages.len() == (n as nat) * (eff_shape@.len() as nat),
                (row_base as nat) % (row_len as nat) == 0,
                forall|k: int| 0 <= k < outer_m ==> (
                    1 <= (#[trigger] strides@[k] as nat) <= (n as nat) + 1
                    && (strides@[k] as nat) % (row_len as nat) == 0
                ),
                forall|k: int| 0 <= k < eff_shape@.len() ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
                forall|c: int| 0 <= c < row_len ==>
                    row_cur@[c] == sat_sub_chain_spec(row_cur_init[c], row_outer_sp@, row_len as int, a as int, c),
                self.ring_off@ == old(self).ring_off@,
                self.ring_len@ == old(self).ring_len@,
                self.ring@.len() == old(self).ring@.len(),
                self.ring@.len() <= usize::MAX as nat,
                self.ring_off@.len() >= outer_m,
                self.ring_len@.len() >= outer_m,
                self.ring_pos@.len() >= outer_m,
                forall|k: int| 0 <= k < outer_m ==> ({
                    let rl = #[trigger] self.ring_len@[k];
                    let ro = self.ring_off@[k];
                    let rp = self.ring_pos@[k];
                    let st = strides@[k];
                    &&& (ro as nat) + (rl as nat) <= self.ring@.len()
                    &&& match preds@[k] {
                        DitherAxisPred::Zero => rl == 0,
                        DitherAxisPred::Ema(_) => if eff_shape@[k] < 2 { rl == 0 } else { rl == st },
                        DitherAxisPred::Ar2(_) => if eff_shape@[k] < 2 { rl == 0 } else { rl as nat == 2 * (st as nat) },
                    }
                    &&& (rl > 0 && k < a ==> (rp < rl && (rp as int) == ((row_base + row_len) as int) % (rl as int)))
                    &&& (rl > 0 && k >= a ==> (rp < rl && (rp as int) == (row_base as int) % (rl as int)))
                }),
                forall|a1: int, a2: int|
                    0 <= a1 < a2 < outer_m ==> (self.ring_off@[a1] as nat) + (self.ring_len@[a1] as nat) <= (self.ring_off@[a2] as nat),
                forall|k: int, t: int|
                    0 <= k < a && self.ring_len@[k] > 0 && 0 <= t < row_base + row_len
                    && ((row_base + row_len) as int) - t <= self.ring_len@[k] as int
                        ==> #[trigger] self.ring@[(self.ring_off@[k] as int) + (t % (self.ring_len@[k] as int))]
                            == flat_stages[k * (n as int) + t],
                forall|k: int, t: int|
                    a <= k < outer_m && self.ring_len@[k] > 0 && 0 <= t < row_base
                    && (row_base as int) - t <= self.ring_len@[k] as int
                        ==> #[trigger] self.ring@[(self.ring_off@[k] as int) + (t % (self.ring_len@[k] as int))]
                            == flat_stages[k * (n as int) + t],
                forall|k: int, c: int| #![trigger flat_stages[k * (n as int) + (row_base as int) + c]]
                    0 <= k < outer_m && 0 <= c < row_len ==> ({
                    let cur_k = sat_sub_chain_spec(row_cur_init[c], row_outer_sp@, row_len as int, k, c);
                    let sp_k = row_outer_sp@[k * (row_len as int) + c];
                    let st_k = strides@[k];
                    let stored = match preds@[k] {
                        DitherAxisPred::Ema(m_sh) =>
                            if coord@[k] >= 1 && (row_base + c) >= st_k {
                                ema_round_step_sat64_spec(sp_k, cur_k, m_sh)
                            } else {
                                cur_k
                            },
                        _ => cur_k,
                    };
                    flat_stages[k * (n as int) + (row_base as int) + c] == stored
                }),
            decreases outer_m - a,
        {
            let rlen = self.ring_len[a];
            proof {
                assert((a as nat) * (row_len as nat) + (row_len as nat) <= (outer_m as nat) * (row_len as nat))
                    by (nonlinear_arith)
                    requires a < outer_m;
                assert((outer_m as nat) * (row_len as nat) <= usize::MAX as nat) by (nonlinear_arith)
                    requires outer_m <= 14, row_len <= n, n <= (usize::MAX / 32);
            }
            let a_off = a * row_len;
            if rlen > 0 {
                let off = self.ring_off[a];
                let pos = self.ring_pos[a];
                let st_a = strides[a];
                let ca = coord[a];
                proof {
                    lemma_ring_row_slice_bounds(row_base as int, row_len as int, st_a as int, rlen as int, pos as int);
                }
                let ema_shift_opt: Option<u8> = match preds[a] {
                    DitherAxisPred::Ema(m_sh) => if ca >= 1 && row_base >= st_a { Some(m_sh) } else { None },
                    _ => None,
                };
                let mut c: usize = 0;
                while c < row_len
                    invariant
                        0 <= c <= row_len,
                        a < outer_m,
                        rlen > 0,
                        rlen == self.ring_len@[a as int],
                        off == self.ring_off@[a as int],
                        pos == self.ring_pos@[a as int],
                        st_a == strides@[a as int],
                        ca == coord@[a as int],
                        a_off == a * row_len,
                        (a_off as nat) + (row_len as nat) <= row_outer_sp@.len(),
                        row_outer_sp@.len() <= usize::MAX as nat,
                        (off as nat) + (rlen as nat) <= self.ring@.len(),
                        self.ring@.len() <= usize::MAX as nat,
                        (pos as nat) + (row_len as nat) <= (rlen as nat),
                        (row_base as nat) % (row_len as nat) == 0,
                        (st_a as nat) % (row_len as nat) == 0,
                        (pos as int) == (row_base as int) % (rlen as int),
                        rlen == st_a || rlen as nat == 2 * (st_a as nat),
                        ema_shift_opt == match preds@[a as int] {
                            DitherAxisPred::Ema(m_sh) => if ca >= 1 && row_base >= st_a { Some(m_sh) } else { None },
                            _ => None,
                        },
                        dither_axis_pred_wf_spec(preds@[a as int]),
                        self.ring_off@ == old(self).ring_off@,
                        self.ring_len@ == old(self).ring_len@,
                        self.ring@.len() == old(self).ring@.len(),
                        row_cur_init.len() == row_len,
                        row_cur@.len() == row_len,
                        row_outer_sp@.len() == (outer_m as nat) * (row_len as nat),
                        forall|cc: int| 0 <= cc < c ==>
                            row_cur@[cc] == sat_sub_chain_spec(row_cur_init[cc], row_outer_sp@, row_len as int, (a + 1) as int, cc),
                        forall|cc: int| c <= cc < row_len ==>
                            row_cur@[cc] == sat_sub_chain_spec(row_cur_init[cc], row_outer_sp@, row_len as int, a as int, cc),
                        forall|a1: int, a2: int|
                            0 <= a1 < a2 < outer_m ==> (self.ring_off@[a1] as nat) + (self.ring_len@[a1] as nat) <= (self.ring_off@[a2] as nat),
                        forall|k: int, t: int|
                            0 <= k < a && self.ring_len@[k] > 0 && 0 <= t < row_base + row_len
                            && ((row_base + row_len) as int) - t <= self.ring_len@[k] as int
                                ==> #[trigger] self.ring@[(self.ring_off@[k] as int) + (t % (self.ring_len@[k] as int))]
                                    == flat_stages[k * (n as int) + t],
                        forall|k: int, t: int|
                            (a + 1) as int <= k < outer_m && self.ring_len@[k] > 0 && 0 <= t < row_base
                            && (row_base as int) - t <= self.ring_len@[k] as int
                                ==> #[trigger] self.ring@[(self.ring_off@[k] as int) + (t % (self.ring_len@[k] as int))]
                                    == flat_stages[k * (n as int) + t],
                        forall|t: int|
                            0 <= t < row_base + c && ((row_base + c) as int) - t <= rlen as int
                                ==> #[trigger] self.ring@[(off as int) + (t % (rlen as int))]
                                    == flat_stages[(a as int) * (n as int) + t],
                        forall|cc: int| #![trigger flat_stages[(a as int) * (n as int) + (row_base as int) + cc]]
                            0 <= cc < row_len ==> ({
                            let cur_k = sat_sub_chain_spec(row_cur_init[cc], row_outer_sp@, row_len as int, a as int, cc);
                            let sp_k = row_outer_sp@[a * (row_len as int) + cc];
                            let stored = match preds@[a as int] {
                                DitherAxisPred::Ema(m_sh) =>
                                    if ca >= 1 && (row_base + cc) >= st_a {
                                        ema_round_step_sat64_spec(sp_k, cur_k, m_sh)
                                    } else { cur_k },
                                _ => cur_k,
                            };
                            flat_stages[(a as int) * (n as int) + (row_base as int) + cc] == stored
                        }),
                    decreases row_len - c,
                {
                    let cur_a = row_cur[c];
                    let sp_a = row_outer_sp[a_off + c];
                    let stored = match ema_shift_opt {
                        Some(m_sh) => ema_round_step_sat64(sp_a, cur_a, m_sh),
                        None => cur_a,
                    };
                    self.ring.set(off + pos + c, stored);
                    row_cur.set(c, sat_sub_i64(cur_a, sp_a));
                    proof {
                        if row_base < st_a {
                            lemma_div_lt_plus_rem(row_base as int, st_a as int, row_len as int, c as int);
                        }
                        let p1_g: int = if (rlen as int) == 2 * (st_a as int) {
                            if pos >= st_a { (pos as int) - (st_a as int) } else { (pos as int) + (st_a as int) }
                        } else { pos as int };
                        lemma_ring_row_elem_lags(
                            row_base as int, row_len as int, c as int, st_a as int, rlen as int, pos as int, p1_g,
                        );
                        assert(((row_base + c) as int) % (rlen as int) == (pos + c) as int);
                        assert forall|t: int|
                            0 <= t < row_base + c + 1 && ((row_base + c + 1) as int) - t <= rlen as int
                        implies #[trigger] self.ring@[(off as int) + (t % (rlen as int))]
                            == flat_stages[(a as int) * (n as int) + t]
                        by {
                            if t == (row_base + c) as int {
                                assert((off as int) + (t % (rlen as int)) == (off + pos + c) as int);
                                assert(self.ring@[(off + pos + c) as int] == stored);
                                assert(flat_stages[(a as int) * (n as int) + (row_base as int) + (c as int)] == stored);
                            } else {
                                lemma_ring_mod_distinct(t, (row_base + c) as int, rlen as int);
                            }
                        };
                    }
                    c += 1;
                }
                let next_pos = if pos + row_len == rlen { 0 } else { pos + row_len };
                self.ring_pos.set(a, next_pos);
                proof {
                    lemma_ring_row_next_pos(row_base as int, row_len as int, rlen as int, pos as int);
                }
            } else {
                let mut c: usize = 0;
                while c < row_len
                    invariant
                        0 <= c <= row_len,
                        a < outer_m,
                        a_off == a * row_len,
                        (a_off as nat) + (row_len as nat) <= row_outer_sp@.len(),
                        row_outer_sp@.len() <= usize::MAX as nat,
                        row_cur_init.len() == row_len,
                        row_cur@.len() == row_len,
                        row_outer_sp@.len() == (outer_m as nat) * (row_len as nat),
                        forall|cc: int| 0 <= cc < c ==>
                            row_cur@[cc] == sat_sub_chain_spec(row_cur_init[cc], row_outer_sp@, row_len as int, (a + 1) as int, cc),
                        forall|cc: int| c <= cc < row_len ==>
                            row_cur@[cc] == sat_sub_chain_spec(row_cur_init[cc], row_outer_sp@, row_len as int, a as int, cc),
                    decreases row_len - c,
                {
                    let cur_a = row_cur[c];
                    let sp_a = row_outer_sp[a_off + c];
                    row_cur.set(c, sat_sub_i64(cur_a, sp_a));
                    c += 1;
                }
            }
            a += 1;
        }
    }
}

pub open spec fn sat_sub_chain_spec(
    cur_init: i64,
    row_outer_sp: Seq<i64>,
    row_len: int,
    a: int,
    c: int,
) -> i64
    decreases a,
{
    if a <= 0 {
        cur_init
    } else {
        sat_sub_i64_spec(
            sat_sub_chain_spec(cur_init, row_outer_sp, row_len, a - 1, c),
            row_outer_sp[(a - 1) * row_len + c],
        )
    }
}

proof fn lemma_div_lt_plus_rem(a: int, b: int, rl: int, c: int)
    requires
        rl >= 1,
        0 <= c < rl,
        a < b,
        a % rl == 0,
        b % rl == 0,
    ensures
        a + c < b,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(a, rl);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(b, rl);
    let qa = a / rl;
    let qb = b / rl;
    assert(qa < qb) by (nonlinear_arith)
        requires a == rl * qa, b == rl * qb, a < b, rl >= 1;
    assert(a + c < b) by (nonlinear_arith)
        requires a == rl * qa, b == rl * qb, qa + 1 <= qb, c < rl, rl >= 1;
}

proof fn lemma_ring_row_slice_bounds(row_base: int, row_len: int, st_a: int, rlen: int, pos: int)
    requires
        row_len >= 1,
        st_a >= 1,
        row_base >= 0,
        row_base % row_len == 0,
        st_a % row_len == 0,
        rlen == st_a || rlen == 2 * st_a,
        pos == row_base % rlen,
    ensures
        pos + row_len <= rlen,
        pos % row_len == 0,
        rlen % row_len == 0,
        rlen == 2 * st_a ==> (if pos >= st_a { pos - st_a } else { pos + st_a }) + row_len <= rlen,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(row_base, row_len);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(st_a, row_len);
    let q_st = st_a / row_len;
    let q_rl = if rlen == st_a { q_st } else { 2 * q_st };
    assert(st_a == row_len * q_st);
    assert(rlen == row_len * q_rl) by (nonlinear_arith)
        requires st_a == row_len * q_st, q_rl == (if rlen == st_a { q_st } else { 2 * q_st }), rlen == st_a || rlen == 2 * st_a;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(rlen, row_len, q_rl, 0);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(row_base, rlen);
    let qr = row_base / rlen;
    let qb = row_base / row_len;
    assert(pos == row_len * (qb - qr * q_rl)) by (nonlinear_arith)
        requires row_base == row_len * qb, row_base == rlen * qr + pos, rlen == row_len * q_rl;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(pos, row_len, qb - qr * q_rl, 0);
    vstd::arithmetic::div_mod::lemma_mod_bound(row_base, rlen);
    lemma_div_lt_plus_rem(pos, rlen, row_len, row_len - 1);
    if rlen == 2 * st_a {
        if pos >= st_a {
            assert((pos - st_a) + row_len <= rlen);
        } else {
            lemma_div_lt_plus_rem(pos, st_a, row_len, row_len - 1);
            assert((pos + st_a) + row_len <= rlen);
        }
    }
}

proof fn lemma_ring_row_elem_lags(
    row_base: int,
    row_len: int,
    c: int,
    st_a: int,
    rlen: int,
    pos: int,
    p1_base: int,
)
    requires
        row_len >= 1,
        0 <= c < row_len,
        st_a >= 1,
        row_base >= 0,
        row_base % row_len == 0,
        st_a % row_len == 0,
        rlen == st_a || rlen == 2 * st_a,
        pos == row_base % rlen,
        p1_base == (if rlen == 2 * st_a {
            if pos >= st_a { pos - st_a } else { pos + st_a }
        } else { pos }),
    ensures
        (row_base + c) % rlen == pos + c,
        row_base >= st_a ==> (row_base + c - st_a) % rlen == p1_base + c,
        (rlen == 2 * st_a && row_base >= 2 * st_a) ==> (row_base + c - 2 * st_a) % rlen == pos + c,
{
    lemma_ring_row_slice_bounds(row_base, row_len, st_a, rlen, pos);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(row_base, rlen);
    let q = row_base / rlen;
    assert(row_base == q * rlen + pos) by (nonlinear_arith)
        requires row_base == rlen * q + pos;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(row_base + c, rlen, q, pos + c);
    if row_base >= st_a {
        if rlen == st_a {
            assert(row_base + c - st_a == (q - 1) * rlen + (pos + c)) by (nonlinear_arith)
                requires row_base == q * rlen + pos, rlen == st_a;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                row_base + c - st_a, rlen, q - 1, pos + c,
            );
        } else if pos >= st_a {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                row_base + c - st_a, rlen, q, pos - st_a + c,
            );
        } else {
            assert(row_base + c - st_a == (q - 1) * rlen + (pos + st_a + c)) by (nonlinear_arith)
                requires row_base == q * rlen + pos, rlen == 2 * st_a;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                row_base + c - st_a, rlen, q - 1, pos + st_a + c,
            );
        }
    }
    if rlen == 2 * st_a && row_base >= 2 * st_a {
        assert(row_base + c - 2 * st_a == (q - 1) * rlen + (pos + c)) by (nonlinear_arith)
            requires row_base == q * rlen + pos, rlen == 2 * st_a;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            row_base + c - 2 * st_a, rlen, q - 1, pos + c,
        );
    }
}

proof fn lemma_ring_row_next_pos(row_base: int, row_len: int, rlen: int, pos: int)
    requires
        row_len >= 1,
        rlen >= 1,
        row_base >= 0,
        pos == row_base % rlen,
        pos + row_len <= rlen,
    ensures
        (if pos + row_len == rlen { 0int } else { pos + row_len }) == (row_base + row_len) % rlen,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(row_base, rlen);
    let q = row_base / rlen;
    if pos + row_len == rlen {
        assert(row_base + row_len == (q + 1) * rlen) by (nonlinear_arith)
            requires row_base == rlen * q + pos, pos + row_len == rlen;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(row_base + row_len, rlen, q + 1, 0);
    } else {
        assert(row_base + row_len == q * rlen + (pos + row_len)) by (nonlinear_arith)
            requires row_base == rlen * q + pos;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(row_base + row_len, rlen, q, pos + row_len);
    }
}

proof fn lemma_eval_outer_preds_frame(
    eff_shape: Seq<usize>,
    strides: Seq<usize>,
    preds: Seq<DitherAxisPred>,
    a1s: Seq<i32>,
    coord_c: Seq<usize>,
    all_true: Seq<bool>,
    stages_a: Seq<i64>,
    stages_b: Seq<i64>,
    row_base: usize,
    row_len: usize,
    c: usize,
    n: usize,
    outer_m: usize,
    a: nat,
    sp_acc: Seq<i64>,
    y_acc: i64,
    sp_end: Seq<i64>,
    y_end: i64,
)
    requires
        row_len >= 1,
        c < row_len,
        row_base + row_len <= n,
        outer_m < 15,
        outer_m + 1 == eff_shape.len(),
        a <= outer_m,
        strides.len() == eff_shape.len(),
        preds.len() == eff_shape.len(),
        a1s.len() == eff_shape.len(),
        coord_c.len() == eff_shape.len(),
        all_true.len() == n,
        stages_a.len() == (n as nat) * (eff_shape.len() as nat),
        stages_b.len() == stages_a.len(),
        (row_base as nat) % (row_len as nat) == 0,
        forall|k: int| 0 <= k < outer_m ==> (
            1 <= (#[trigger] strides[k] as nat) <= (n as nat) + 1
            && (strides[k] as nat) % (row_len as nat) == 0
        ),
        forall|k: int, t: int| 0 <= k < outer_m && 0 <= t < row_base ==>
            #[trigger] stages_b[k * (n as int) + t] == stages_a[k * (n as int) + t],
        eval_dither_stage_preds_loop_spec(
            eff_shape, strides, preds, a1s, coord_c, all_true,
            stages_a, (row_base + c) as usize, n, outer_m,
            a, sp_acc, y_acc,
        ) == (sp_end, y_end),
    ensures
        eval_dither_stage_preds_loop_spec(
            eff_shape, strides, preds, a1s, coord_c, all_true,
            stages_b, (row_base + c) as usize, n, (outer_m + 1) as usize,
            a, sp_acc, y_acc,
        ) == eval_dither_stage_preds_loop_spec(
            eff_shape, strides, preds, a1s, coord_c, all_true,
            stages_b, (row_base + c) as usize, n, (outer_m + 1) as usize,
            outer_m as nat, sp_end, y_end,
        ),
    decreases (outer_m as nat) - a,
{
    reveal_with_fuel(eval_dither_stage_preds_loop_spec, 1);
    if a < outer_m as nat {
        let st_a = strides[a as int];
        assert(1 <= (st_a as nat) && (st_a as nat) % (row_len as nat) == 0);
        assert(st_a >= row_len) by {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(st_a as int, row_len as int);
            let qst = (st_a as int) / (row_len as int);
            assert((st_a as int) == (row_len as int) * qst);
            assert(qst >= 1) by (nonlinear_arith)
                requires (st_a as int) == (row_len as int) * qst, st_a >= 1, row_len >= 1;
            assert((st_a as int) >= (row_len as int)) by (nonlinear_arith)
                requires (st_a as int) == (row_len as int) * qst, qst >= 1, row_len >= 1;
        };
        let idx = (row_base + c) as usize;
        if idx >= st_a {
            let t1: int = (idx - st_a) as int;
            assert(0 <= t1 < row_base as int);
            assert(stages_b[(a as int) * (n as int) + t1] == stages_a[(a as int) * (n as int) + t1]);
        }
        if idx >= 2 * st_a {
            let t2: int = (idx - 2 * st_a) as int;
            assert(0 <= t2 < row_base as int);
            assert(stages_b[(a as int) * (n as int) + t2] == stages_a[(a as int) * (n as int) + t2]);
        }
        let p_a = eval_dither_axis_pred_spec(
            eff_shape, strides, preds, a1s, coord_c, all_true, stages_a, a as usize, idx, n,
        );
        assert(eval_dither_axis_pred_spec(
            eff_shape, strides, preds, a1s, coord_c, all_true, stages_b, a as usize, idx, n,
        ) == p_a);
        lemma_eval_outer_preds_frame(
            eff_shape, strides, preds, a1s, coord_c, all_true,
            stages_a, stages_b, row_base, row_len, c, n, outer_m,
            a + 1, sp_acc.push(p_a), sat_add_i64_spec(y_acc, p_a), sp_end, y_end,
        );
    }
}

proof fn lemma_update_row_elem_props(
    strides: Seq<usize>,
    preds: Seq<DitherAxisPred>,
    coord_c: Seq<usize>,
    all_true: Seq<bool>,
    sp_full: Seq<i64>,
    row_outer_sp: Seq<i64>,
    stages: Seq<i64>,
    cur_init: i64,
    row_base: usize,
    row_len: usize,
    c: usize,
    n: usize,
    outer_m: usize,
    ua: nat,
)
    requires
        row_len >= 1,
        c < row_len,
        row_base + row_len <= n,
        outer_m < 15,
        outer_m + 1 == strides.len(),
        ua <= outer_m,
        preds.len() == outer_m + 1,
        coord_c.len() == outer_m + 1,
        all_true.len() == n,
        forall|k: int| 0 <= k < n ==> all_true[k],
        sp_full.len() == outer_m + 1,
        row_outer_sp.len() == (outer_m as nat) * (row_len as nat),
        forall|k: int| 0 <= k < outer_m ==> sp_full[k] == row_outer_sp[k * (row_len as int) + (c as int)],
        stages.len() == (n as nat) * ((outer_m + 1) as nat),
        coord_c[outer_m as int] == c,
        strides[outer_m as int] == 1,
    ensures
        ({
            let idx = (row_base + c) as usize;
            let cur_ua = sat_sub_chain_spec(cur_init, row_outer_sp, row_len as int, ua as int, c as int);
            let out_s = update_dither_stages_loop_spec(
                strides, preds, coord_c, all_true, sp_full, stages, cur_ua, idx, n, (outer_m + 1) as usize, ua,
            );
            out_s.len() == stages.len()
            && (forall|k: int, t: int|
                0 <= k < outer_m + 1 && 0 <= t < n && (t != idx as int || k < ua as int) ==>
                    #[trigger] out_s[k * (n as int) + t] == stages[k * (n as int) + t])
            && (forall|k: int| #![trigger out_s[k * (n as int) + (idx as int)]]
                (ua as int) <= k < outer_m ==> ({
                let cur_k = sat_sub_chain_spec(cur_init, row_outer_sp, row_len as int, k, c as int);
                let sp_k = row_outer_sp[k * (row_len as int) + (c as int)];
                let st_k = strides[k];
                let stored = match preds[k] {
                    DitherAxisPred::Ema(m_sh) =>
                        if coord_c[k] >= 1 && idx >= st_k {
                            ema_round_step_sat64_spec(sp_k, cur_k, m_sh)
                        } else { cur_k },
                    _ => cur_k,
                };
                out_s[k * (n as int) + (idx as int)] == stored
            }))
            && ({
                let last_in = sat_sub_chain_spec(cur_init, row_outer_sp, row_len as int, outer_m as int, c as int);
                let stored_last = match preds[outer_m as int] {
                    DitherAxisPred::Ema(m_sh) =>
                        if c >= 1 { ema_round_step_sat64_spec(sp_full[outer_m as int], last_in, m_sh) } else { last_in },
                    _ => last_in,
                };
                out_s[(outer_m as int) * (n as int) + (idx as int)] == stored_last
            })
        }),
    decreases (outer_m as nat) - ua,
{
    reveal_with_fuel(update_dither_stages_loop_spec, 1);
    let idx = (row_base + c) as usize;
    let cur_ua = sat_sub_chain_spec(cur_init, row_outer_sp, row_len as int, ua as int, c as int);
    let st_a = strides[ua as int];
    if idx >= st_a {
        assert(0 <= (idx - st_a) as int && ((idx - st_a) as int) < n as int);
        assert(all_true[(idx - st_a) as int]);
    }
    let stored: i64 = match preds[ua as int] {
        DitherAxisPred::Ema(m_sh) => {
            if coord_c[ua as int] >= 1 && idx >= st_a && all_true[(idx - st_a) as int] {
                ema_round_step_sat64_spec(sp_full[ua as int], cur_ua, m_sh)
            } else {
                cur_ua
            }
        }
        _ => cur_ua,
    };
    let dst_off: int = ((ua as nat) * (n as nat) + (idx as nat)) as int;
    assert(dst_off == (ua as int) * (n as int) + (idx as int));
    assert(0 <= dst_off < stages.len()) by (nonlinear_arith)
        requires ua <= outer_m, idx < n, stages.len() == (n as nat) * ((outer_m + 1) as nat),
                 dst_off == (ua as int) * (n as int) + (idx as int);
    let next_s = stages.update(dst_off, stored);
    assert forall|k: int, t: int| #![trigger next_s[k * (n as int) + t]]
        0 <= k < outer_m + 1 && 0 <= t < n && (t != idx as int || k != ua as int)
    implies k * (n as int) + t != dst_off by {
        if k < ua as int {
            assert(k * (n as int) + t < dst_off) by (nonlinear_arith)
                requires 0 <= k < ua, 0 <= t < n, dst_off == (ua as int) * (n as int) + (idx as int), idx >= 0;
        } else if k > ua as int {
            assert(k * (n as int) + t > dst_off) by (nonlinear_arith)
                requires ua < k, 0 <= t < n, 0 <= idx < n, dst_off == (ua as int) * (n as int) + (idx as int);
        } else {
            assert(k == ua as int && t != idx as int);
            assert(k * (n as int) == (ua as int) * (n as int));
            assert(k * (n as int) + t != dst_off);
        }
    };
    if ua < outer_m as nat {
        let cur_next = sat_sub_chain_spec(cur_init, row_outer_sp, row_len as int, (ua + 1) as int, c as int);
        assert(cur_next == sat_sub_i64_spec(cur_ua, sp_full[ua as int]));
        let out_s = update_dither_stages_loop_spec(
            strides, preds, coord_c, all_true, sp_full, stages, cur_ua, idx, n, (outer_m + 1) as usize, ua,
        );
        let rec_s = update_dither_stages_loop_spec(
            strides, preds, coord_c, all_true, sp_full, next_s, cur_next, idx, n, (outer_m + 1) as usize, ua + 1,
        );
        assert(out_s == rec_s);
        lemma_update_row_elem_props(
            strides, preds, coord_c, all_true, sp_full, row_outer_sp,
            next_s, cur_init, row_base, row_len, c, n, outer_m, ua + 1,
        );
        assert(rec_s[(ua as int) * (n as int) + (idx as int)] == next_s[(ua as int) * (n as int) + (idx as int)]);
        assert(next_s[dst_off] == stored);
    } else {
        assert(ua == outer_m as nat);
        reveal_with_fuel(update_dither_stages_loop_spec, 2);
        let out_s = update_dither_stages_loop_spec(
            strides, preds, coord_c, all_true, sp_full, stages, cur_ua, idx, n, (outer_m + 1) as usize, ua,
        );
        assert(out_s == next_s);
        assert(next_s[dst_off] == stored);
    }
}

/// Compute `sat_sub_chain_spec(cur_r, row_outer_sp, row_len, outer_m, c)` in O(1) when
/// `row_safe` holds and `|cur_r| <= 0x00FF_FFFF_FFFF_FFFFi64`, with exact loop fallback.
#[inline(always)]
fn eval_last_in_row_exec(
    cur_r: i64,
    row_outer_sum_c: i64,
    row_outer_sp: &[i64],
    row_len: usize,
    outer_m: usize,
    c: usize,
    row_safe: bool,
) -> (last_in: i64)
    requires
        outer_m <= 14,
        row_len >= 1,
        c < row_len,
        row_outer_sp@.len() == (outer_m as nat) * (row_len as nat),
        row_outer_sp@.len() <= usize::MAX as nat,
        row_safe ==> (
            (forall|a: int| 0 <= a < outer_m ==> (
                -0x000F_FFFF_FFFF_FFFFi64 <= #[trigger] row_outer_sp@[a * (row_len as int) + (c as int)]
                && row_outer_sp@[a * (row_len as int) + (c as int)] <= 0x000F_FFFF_FFFF_FFFFi64
            ))
            && row_outer_sum_c == sum_outer_sp_spec(row_outer_sp@, row_len as int, outer_m as int, c as int)
        ),
    ensures
        last_in == sat_sub_chain_spec(cur_r, row_outer_sp@, row_len as int, outer_m as int, c as int),
{
    if row_safe && cur_r >= -0x00FF_FFFF_FFFF_FFFFi64 && cur_r <= 0x00FF_FFFF_FFFF_FFFFi64 {
        proof {
            lemma_sat_sub_chain_eq_sub_sum(cur_r, row_outer_sp@, row_len as int, outer_m as int, c as int);
            let s = sum_outer_sp_spec(row_outer_sp@, row_len as int, outer_m as int, c as int);
            assert(row_outer_sum_c == s);
            assert(-0x0E00_0000_0000_0000i64 <= s && s <= 0x0E00_0000_0000_0000i64) by (nonlinear_arith)
                requires 0 <= outer_m <= 14, -(outer_m * 0x000F_FFFF_FFFF_FFFFint) <= (s as int) <= outer_m * 0x000F_FFFF_FFFF_FFFFint;
        }
        return cur_r - row_outer_sum_c;
    }
    let mut acc = cur_r;
    let mut a: usize = 0;
    while a < outer_m
        invariant
            0 <= a <= outer_m <= 14,
            row_len >= 1,
            c < row_len,
            row_outer_sp@.len() == (outer_m as nat) * (row_len as nat),
            row_outer_sp@.len() <= usize::MAX as nat,
            acc == sat_sub_chain_spec(cur_r, row_outer_sp@, row_len as int, a as int, c as int),
        decreases outer_m - a,
    {
        proof {
            assert((a as nat) * (row_len as nat) + (c as nat) < (outer_m as nat) * (row_len as nat))
                by (nonlinear_arith)
                requires a < outer_m, c < row_len;
        }
        acc = sat_sub_i64(acc, row_outer_sp[a * row_len + c]);
        a += 1;
    }
    acc
}

pub open spec fn sum_outer_sp_spec(
    row_outer_sp: Seq<i64>,
    row_len: int,
    a: int,
    c: int,
) -> i64
    decreases a,
{
    if a <= 0 {
        0i64
    } else {
        sat_add_i64_spec(
            sum_outer_sp_spec(row_outer_sp, row_len, a - 1, c),
            row_outer_sp[(a - 1) * row_len + c],
        )
    }
}

proof fn lemma_sum_outer_sp_ext(s1: Seq<i64>, s2: Seq<i64>, row_len: int, a: int, c: int)
    requires
        0 <= a,
        forall|k: int| 0 <= k < a ==> #[trigger] s1[k * row_len + c] == s2[k * row_len + c],
    ensures
        sum_outer_sp_spec(s1, row_len, a, c) == sum_outer_sp_spec(s2, row_len, a, c),
    decreases a,
{
    if a > 0 {
        lemma_sum_outer_sp_ext(s1, s2, row_len, a - 1, c);
    }
}

proof fn lemma_sat_sub_chain_eq_sub_sum(
    cur_r: i64,
    row_outer_sp: Seq<i64>,
    row_len: int,
    a: int,
    c: int,
)
    requires
        0 <= a <= 14,
        -0x00FF_FFFF_FFFF_FFFFi64 <= cur_r <= 0x00FF_FFFF_FFFF_FFFFi64,
        forall|k: int| 0 <= k < a ==> (
            -0x000F_FFFF_FFFF_FFFFi64 <= #[trigger] row_outer_sp[k * row_len + c]
            && row_outer_sp[k * row_len + c] <= 0x000F_FFFF_FFFF_FFFFi64
        ),
    ensures
        ({
            let s = sum_outer_sp_spec(row_outer_sp, row_len, a, c);
            -(a * 0x000F_FFFF_FFFF_FFFFint) <= (s as int) <= a * 0x000F_FFFF_FFFF_FFFFint
            && sat_sub_chain_spec(cur_r, row_outer_sp, row_len, a, c) as int == (cur_r as int) - (s as int)
        }),
    decreases a,
{
    reveal(crate::predictor::sat_signed_spec);
    if a > 0 {
        lemma_sat_sub_chain_eq_sub_sum(cur_r, row_outer_sp, row_len, a - 1, c);
    }
}

/// Check if row-structured `Uniform` + `all_valid` fast path applies.
fn can_use_row_uniform_fast_exec(
    eff_shape: &[usize],
    strides: &[usize],
    n: usize,
    all_valid: bool,
    scale: Rev0DitherScale<'_>,
) -> (ok: bool)
    requires
        eff_shape@.len() == strides@.len(),
        eff_shape@.len() <= 15,
    ensures
        ok ==> (
            all_valid
            && matches!(scale, Rev0DitherScale::Uniform)
            && eff_shape@.len() >= 1
            && eff_shape@[eff_shape@.len() - 1] >= 1
            && strides@[eff_shape@.len() - 1] == 1
            && (n as nat) % (eff_shape@[eff_shape@.len() - 1] as nat) == 0
            && forall|a: int| 0 <= a < eff_shape@.len() - 1 ==>
                (#[trigger] strides@[a] as nat) % (eff_shape@[eff_shape@.len() - 1] as nat) == 0
        ),
{
    if !all_valid || !matches!(scale, Rev0DitherScale::Uniform) {
        return false;
    }
    let m = eff_shape.len();
    if m == 0 || eff_shape[m - 1] == 0 || strides[m - 1] != 1 {
        return false;
    }
    let row_len = eff_shape[m - 1];
    if n % row_len != 0 {
        return false;
    }
    let mut a: usize = 0;
    while a < m - 1
        invariant
            0 <= a <= m - 1,
            m == eff_shape@.len(),
            m == strides@.len(),
            row_len == eff_shape@[m - 1],
            row_len >= 1,
            forall|k: int| 0 <= k < a ==> (#[trigger] strides@[k] as nat) % (row_len as nat) == 0,
        decreases (m - 1) - a,
    {
        if strides[a] % row_len != 0 {
            return false;
        }
        a += 1;
    }
    true
}

#[verifier::opaque]
pub open spec fn decode_dither_pipe_loop_spec(
    bb: Seq<nat>,
    st0: PipeBandSpec,
    st1: PipeBandSpec,
    st2: PipeBandSpec,
    tau: u8,
    u_q8_perm: Seq<i64>,
    fg_valid: Seq<bool>,
    eff_shape: Seq<usize>,
    strides: Seq<usize>,
    scale: Rev0DitherScaleSpec,
    dc: DitherDcSpec,
    preds: Seq<DitherAxisPred>,
    a1s: Seq<i32>,
    idx: nat,
    n: usize,
    m: usize,
    coord: Seq<usize>,
    stages: Seq<i64>,
    q_vals: Seq<i64>,
) -> Option<Seq<i64>>
    decreases (n as nat) - idx,
{
    if idx >= n as nat {
        if pipe_band_finish_ok_spec(st0)
            && pipe_band_finish_ok_spec(st1)
            && pipe_band_finish_ok_spec(st2)
        {
            Some(q_vals)
        } else {
            None
        }
    } else if !fg_valid[idx as int] {
        let next_coord = advance_dither_coord_spec(eff_shape, coord, m);
        decode_dither_pipe_loop_spec(
            bb,
            st0,
            st1,
            st2,
            tau,
            u_q8_perm,
            fg_valid,
            eff_shape,
            strides,
            scale,
            dc,
            preds,
            a1s,
            idx + 1,
            n,
            m,
            next_coord,
            stages,
            q_vals,
        )
    } else {
        let sp_pair = eval_dither_stage_preds_spec(
            eff_shape,
            strides,
            preds,
            a1s,
            coord,
            fg_valid,
            stages,
            idx as usize,
            n,
            m,
        );
        let sp = sp_pair.0;
        let y_hat_q8 = sp_pair.1;
        let elem_dc = eval_dither_elem_dc_spec(dc, strides, eff_shape, idx as usize);
        let pred_tup = eval_scale_predict_q_rev0_spec(
            scale,
            idx as int,
            y_hat_q8,
            u_q8_perm[idx as int],
            elem_dc,
        );
        let q_hat = pred_tup.0;
        let d_b = pred_tup.1;
        let fn_b = pred_tup.2;
        let r_opt: Option<(i64, PipeBandSpec, PipeBandSpec, PipeBandSpec)> = if d_b > tau {
            Some((0i64, st0, st1, st2))
        } else {
            let bi = pipe_band_index_spec(d_b);
            if bi == 0 {
                match pipe_band_next_spec(bb, st0, fn_b) {
                    Some((r, n0)) => Some((r, n0, st1, st2)),
                    None => None,
                }
            } else if bi == 1 {
                match pipe_band_next_spec(bb, st1, fn_b) {
                    Some((r, n1)) => Some((r, st0, n1, st2)),
                    None => None,
                }
            } else {
                match pipe_band_next_spec(bb, st2, fn_b) {
                    Some((r, n2)) => Some((r, st0, st1, n2)),
                    None => None,
                }
            }
        };
        match r_opt {
            None => None,
            Some((r_i, n0, n1, n2)) => {
                let qi = wrapping_add_i64_spec(q_hat, r_i);
                let next_qv = q_vals.update(idx as int, qi);
                let cur_r = eval_scale_recon_y_q8_rev0_spec(
                    scale,
                    idx as int,
                    qi,
                    u_q8_perm[idx as int],
                    elem_dc,
                );
                let next_stages = update_dither_stages_spec(
                    strides,
                    preds,
                    coord,
                    fg_valid,
                    sp,
                    stages,
                    cur_r,
                    idx as usize,
                    n,
                    m,
                );
                let next_coord = advance_dither_coord_spec(eff_shape, coord, m);
                decode_dither_pipe_loop_spec(
                    bb,
                    n0,
                    n1,
                    n2,
                    tau,
                    u_q8_perm,
                    fg_valid,
                    eff_shape,
                    strides,
                    scale,
                    dc,
                    preds,
                    a1s,
                    idx + 1,
                    n,
                    m,
                    next_coord,
                    next_stages,
                    next_qv,
                )
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_dither_pipe_run_spec(
    bb: Seq<nat>,
    st0: PipeBandSpec,
    st1: PipeBandSpec,
    st2: PipeBandSpec,
    tau: u8,
    u_q8_perm: Seq<i64>,
    fg_valid: Seq<bool>,
    eff_shape: Seq<usize>,
    strides: Seq<usize>,
    scale: Rev0DitherScaleSpec,
    dc: DitherDcSpec,
    preds: Seq<DitherAxisPred>,
    a1s: Seq<i32>,
    n: usize,
    m: usize,
) -> Option<Seq<i64>> {
    decode_dither_pipe_loop_spec(
        bb,
        st0,
        st1,
        st2,
        tau,
        u_q8_perm,
        fg_valid,
        eff_shape,
        strides,
        scale,
        dc,
        preds,
        a1s,
        0,
        n,
        m,
        Seq::new(m as nat, |_i: int| 0usize),
        Seq::new((n as nat) * (m as nat), |_i: int| 0i64),
        Seq::new(n as nat, |_i: int| 0i64),
    )
}

proof fn lemma_advance_coord_loop_frame(
    eff_shape: Seq<usize>,
    coord: Seq<usize>,
    ca_rev: nat,
    k: int,
)
    requires
        eff_shape.len() == coord.len(),
        ca_rev <= coord.len(),
        (ca_rev as int) <= k < coord.len(),
    ensures
        advance_dither_coord_loop_spec(eff_shape, coord, ca_rev).len() == coord.len(),
        advance_dither_coord_loop_spec(eff_shape, coord, ca_rev)[k] == coord[k],
    decreases ca_rev,
{
    reveal_with_fuel(advance_dither_coord_loop_spec, 1);
    if ca_rev > 0 {
        let d_idx: int = (ca_rev - 1) as int;
        let c_cur: usize = coord[d_idx];
        let next_c: usize = if c_cur < usize::MAX { (c_cur + 1) as usize } else { 0usize };
        if next_c < eff_shape[d_idx] {
            assert(d_idx != k);
        } else {
            lemma_advance_coord_loop_frame(eff_shape, coord.update(d_idx, 0usize), (ca_rev - 1) as nat, k);
        }
    }
}

pub(crate) open spec fn u_q8_i16_to_i64_seq(s: Seq<i16>) -> Seq<i64> {
    Seq::new(s.len(), |k: int| s[k] as i64)
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(120))]
fn decode_dither_pipe_run_uniform_row_exec<'r>(
    d0_init: PipeBandDecoderRev0<'r>,
    d1_init: PipeBandDecoderRev0<'r>,
    d2_init: PipeBandDecoderRev0<'r>,
    tau: u8,
    u_q8_perm: &[i16],
    fg_valid: &[bool],
    eff_shape: &[usize],
    strides: &[usize],
    dc: &DitherDcRev0,
    preds: &[DitherAxisPred],
    a1s: &[i32],
    Ghost(data): Ghost<Seq<u8>>,
) -> (res: Result<Vec<i64>, LpcodecError>)
    requires
        d0_init.wf_for(data),
        d1_init.wf_for(data),
        d2_init.wf_for(data),
        u_q8_perm@.len() == fg_valid@.len(),
        forall|k: int| 0 <= k < fg_valid@.len() ==> #[trigger] fg_valid@[k],
        eff_shape@.len() == strides@.len(),
        preds@.len() == eff_shape@.len(),
        a1s@.len() == eff_shape@.len(),
        1 <= eff_shape@.len() <= 15,
        u_q8_perm@.len() <= (usize::MAX / 32),
        dc.wf(eff_shape@),
        eff_shape@[eff_shape@.len() - 1] >= 1,
        strides@[eff_shape@.len() - 1] == 1,
        (u_q8_perm@.len() as nat) % (eff_shape@[eff_shape@.len() - 1] as nat) == 0,
        forall|a: int| 0 <= a < eff_shape@.len() - 1 ==>
            (#[trigger] strides@[a] as nat) % (eff_shape@[eff_shape@.len() - 1] as nat) == 0,
        forall|a: int| 0 <= a < strides@.len() ==> 1 <= (#[trigger] strides@[a] as nat) <= u_q8_perm@.len() + 1,
        forall|k: int| 0 <= k < a1s@.len() ==> -15 <= #[trigger] a1s@[k] <= 16,
        forall|k: int| 0 <= k < preds@.len() ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
    ensures
        match res {
            Ok(qv) => {
                qv@.len() == u_q8_perm@.len()
                && decode_dither_pipe_run_spec(
                    bytes_bits(data),
                    d0_init.spec_view(),
                    d1_init.spec_view(),
                    d2_init.spec_view(),
                    tau,
                    u_q8_i16_to_i64_seq(u_q8_perm@),
                    fg_valid@,
                    eff_shape@,
                    strides@,
                    Rev0DitherScaleSpec::Uniform,
                    dc.spec_view(),
                    preds@,
                    a1s@,
                    u_q8_perm@.len() as usize,
                    eff_shape@.len() as usize,
                ) == Some(qv@)
            }
            Err(_) => {
                decode_dither_pipe_run_spec(
                    bytes_bits(data),
                    d0_init.spec_view(),
                    d1_init.spec_view(),
                    d2_init.spec_view(),
                    tau,
                    u_q8_i16_to_i64_seq(u_q8_perm@),
                    fg_valid@,
                    eff_shape@,
                    strides@,
                    Rev0DitherScaleSpec::Uniform,
                    dc.spec_view(),
                    preds@,
                    a1s@,
                    u_q8_perm@.len() as usize,
                    eff_shape@.len() as usize,
                ).is_none()
            }
        },
{
    proof { reveal(decode_dither_pipe_run_spec); }
    let ghost bb = bytes_bits(data);
    let ghost st0_0 = d0_init.spec_view();
    let ghost st1_0 = d1_init.spec_view();
    let ghost st2_0 = d2_init.spec_view();
    let mut d0 = d0_init;
    let mut d1 = d1_init;
    let mut d2 = d2_init;
    let n = u_q8_perm.len();
    let m = eff_shape.len();
    let outer_m = m - 1;
    let row_len = eff_shape[outer_m];
    let ghost all_true = Seq::new(n as nat, |_k: int| true);
    proof {
        assert(fg_valid@ =~= all_true);
        assert((n as nat) * (m as nat) <= usize::MAX as nat) by (nonlinear_arith)
            requires n <= (usize::MAX / 32), m <= 15;
    }
    if n == 0 {
        let q_vals = make_zero_i64_vec_dither(0);
        if let Err(e) = d0.finish_exact(Ghost(data)) {
            proof { reveal_with_fuel(decode_dither_pipe_loop_spec, 1); }
            return Err(e);
        }
        if let Err(e) = d1.finish_exact(Ghost(data)) {
            proof { reveal_with_fuel(decode_dither_pipe_loop_spec, 1); }
            return Err(e);
        }
        if let Err(e) = d2.finish_exact(Ghost(data)) {
            proof { reveal_with_fuel(decode_dither_pipe_loop_spec, 1); }
            return Err(e);
        }
        proof {
            reveal_with_fuel(decode_dither_pipe_loop_spec, 1);
            assert(q_vals@ =~= Seq::new(0nat, |_i: int| 0i64));
        }
        return Ok(q_vals);
    }
    proof {
        assert(row_len <= n) by {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n as int, row_len as int);
            assert((n as int) / (row_len as int) >= 1) by (nonlinear_arith)
                requires (n as int) == (row_len as int) * ((n as int) / (row_len as int)), n >= 1, row_len >= 1;
            assert((n as int) >= (row_len as int)) by (nonlinear_arith)
                requires (n as int) == (row_len as int) * ((n as int) / (row_len as int)), (n as int) / (row_len as int) >= 1, row_len >= 1;
        };
        assert((outer_m as nat) * (row_len as nat) <= usize::MAX as nat) by (nonlinear_arith)
            requires outer_m < 15, row_len <= n, n <= usize::MAX / 32;
    }
    let mut q_vals = make_zero_i64_vec_dither(n);
    let mut wf = DitherWavefront::new(eff_shape, strides, preds, n, m);
    let mut flat_stages: Ghost<Seq<i64>> = Ghost(Seq::new((n as nat) * (m as nat), |_i: int| 0i64));
    let mut coord = make_zero_usize_vec_dither(m);
    let mut row_outer_sp = make_zero_i64_vec_dither(outer_m * row_len);
    let mut row_outer_sum = make_zero_i64_vec_dither(row_len);
    let mut row_cur_r = make_zero_i64_vec_dither(row_len);

    let last_pred = preds[outer_m];
    let last_a1 = a1s[outer_m];
    let last_mode_tag: u8 = match last_pred {
        DitherAxisPred::Zero => 0u8,
        DitherAxisPred::Ema(_) => 1u8,
        DitherAxisPred::Ar2(_) => 2u8,
    };
    let (last_c1, last_c2): (i32, i32) = match last_pred {
        DitherAxisPred::Ar2(c_ar) => (c_ar.c1, c_ar.c2),
        _ => (0i32, 0i32),
    };
    let last_m_sh: u8 = match last_pred {
        DitherAxisPred::Ema(m_sh) => m_sh,
        _ => 1u8,
    };

    let mut row_base: usize = 0;
    while row_base < n
        invariant
            d0.wf_for(data),
            d1.wf_for(data),
            d2.wf_for(data),
            bb == bytes_bits(data),
            st0_0 == d0_init.spec_view(),
            st1_0 == d1_init.spec_view(),
            st2_0 == d2_init.spec_view(),
            0 <= row_base <= n,
            (row_base as nat) % (row_len as nat) == 0,
            1 <= row_len <= n,
            (n as nat) % (row_len as nat) == 0,
            n == u_q8_perm@.len(),
            n <= (usize::MAX / 32),
            m == eff_shape@.len(),
            1 <= m <= 15,
            outer_m + 1 == m,
            row_len == eff_shape@[outer_m as int],
            strides@[outer_m as int] == 1,
            dc.wf(eff_shape@),
            fg_valid@ == all_true,
            all_true == Seq::new(n as nat, |_k: int| true),
            strides@.len() == m,
            preds@.len() == m,
            a1s@.len() == m,
            q_vals@.len() == n,
            coord@.len() == m,
            coord@[outer_m as int] == 0,
            row_outer_sp@.len() == (outer_m as nat) * (row_len as nat),
            row_outer_sum@.len() == row_len,
            row_cur_r@.len() == row_len,
            flat_stages@.len() == (n as nat) * (m as nat),
            wf.wf_outer_meta(eff_shape@, strides@, preds@, outer_m, row_base as nat),
            wf.matches_outer_stages(flat_stages@, row_base as nat, n, outer_m),
            last_pred == preds@[outer_m as int],
            last_a1 == a1s@[outer_m as int],
            last_mode_tag == match last_pred {
                DitherAxisPred::Zero => 0u8,
                DitherAxisPred::Ema(_) => 1u8,
                DitherAxisPred::Ar2(_) => 2u8,
            },
            match last_pred {
                DitherAxisPred::Ar2(c_ar) => last_c1 == c_ar.c1 && last_c2 == c_ar.c2,
                _ => true,
            },
            match last_pred {
                DitherAxisPred::Ema(m_sh) => last_m_sh == m_sh,
                _ => true,
            },
            forall|a: int| 0 <= a < outer_m ==>
                (#[trigger] strides@[a] as nat) % (row_len as nat) == 0,
            forall|a: int| 0 <= a < m ==> 1 <= (#[trigger] strides@[a] as nat) <= (n as nat) + 1,
            forall|k: int| 0 <= k < m ==> -15 <= #[trigger] a1s@[k] <= 16,
            forall|k: int| 0 <= k < m ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
            decode_dither_pipe_run_spec(
                bb, st0_0, st1_0, st2_0, tau, u_q8_i16_to_i64_seq(u_q8_perm@), fg_valid@, eff_shape@, strides@,
                Rev0DitherScaleSpec::Uniform, dc.spec_view(), preds@, a1s@, n, m,
            ) == decode_dither_pipe_loop_spec(
                bb, d0.spec_view(), d1.spec_view(), d2.spec_view(), tau,
                u_q8_i16_to_i64_seq(u_q8_perm@), fg_valid@, eff_shape@, strides@,
                Rev0DitherScaleSpec::Uniform, dc.spec_view(), preds@, a1s@,
                row_base as nat, n, m, coord@, flat_stages@, q_vals@,
            ),
        decreases n - row_base,
    {
        proof {
            assert(row_base + row_len <= n) by {
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(row_base as int, row_len as int);
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n as int, row_len as int);
                let qb = (row_base as int) / (row_len as int);
                let qn = (n as int) / (row_len as int);
                assert(qb < qn) by (nonlinear_arith)
                    requires (row_base as int) == (row_len as int) * qb,
                             (n as int) == (row_len as int) * qn,
                             row_base < n, row_len >= 1;
                assert((row_base as int) + (row_len as int) <= (n as int)) by (nonlinear_arith)
                    requires (row_base as int) == (row_len as int) * qb,
                             (n as int) == (row_len as int) * qn,
                             qb + 1 <= qn, row_len >= 1;
            };
        }
        let ghost row_start_stages = flat_stages@;
        let row_safe = wf.eval_outer_row_exec(
            eff_shape, strides, preds, a1s, &coord,
            row_base, row_len, outer_m, n,
            &mut row_outer_sum, &mut row_outer_sp,
            Ghost(row_start_stages),
        );
        let mut last_s1: i64 = 0;
        let mut last_s2: i64 = 0;
        let mut c: usize = 0;
        proof {
            assert(coord@.update(outer_m as int, 0usize) =~= coord@);
            assert(row_outer_sp@.len() <= usize::MAX as nat) by (nonlinear_arith)
                requires row_outer_sp@.len() == (outer_m as nat) * (row_len as nat),
                         outer_m < 15, row_len <= n, n <= usize::MAX / 32;
        }
        while c < row_len
            invariant
                d0.wf_for(data),
                d1.wf_for(data),
                d2.wf_for(data),
                bb == bytes_bits(data),
                st0_0 == d0_init.spec_view(),
                st1_0 == d1_init.spec_view(),
                st2_0 == d2_init.spec_view(),
                0 <= c <= row_len,
                1 <= row_len <= n,
                row_base + row_len <= n,
                (row_base as nat) % (row_len as nat) == 0,
                n == u_q8_perm@.len(),
                n <= (usize::MAX / 32),
                m == eff_shape@.len(),
                1 <= m <= 15,
                outer_m + 1 == m,
                row_len == eff_shape@[outer_m as int],
                strides@[outer_m as int] == 1,
                dc.wf(eff_shape@),
                fg_valid@ == all_true,
                all_true == Seq::new(n as nat, |_k: int| true),
                strides@.len() == m,
                preds@.len() == m,
                a1s@.len() == m,
                q_vals@.len() == n,
                coord@.len() == m,
                coord@[outer_m as int] == 0,
                row_outer_sp@.len() == (outer_m as nat) * (row_len as nat),
                row_outer_sp@.len() <= usize::MAX as nat,
                row_outer_sum@.len() == row_len,
                row_cur_r@.len() == row_len,
                flat_stages@.len() == (n as nat) * (m as nat),
                row_start_stages.len() == (n as nat) * (m as nat),
                last_pred == preds@[outer_m as int],
                last_a1 == a1s@[outer_m as int],
                last_mode_tag == match last_pred {
                    DitherAxisPred::Zero => 0u8,
                    DitherAxisPred::Ema(_) => 1u8,
                    DitherAxisPred::Ar2(_) => 2u8,
                },
                match last_pred {
                    DitherAxisPred::Ar2(c_ar) => last_c1 == c_ar.c1 && last_c2 == c_ar.c2,
                    _ => true,
                },
                match last_pred {
                    DitherAxisPred::Ema(m_sh) => last_m_sh == m_sh,
                    _ => true,
                },
                forall|a: int| 0 <= a < outer_m ==>
                    (#[trigger] strides@[a] as nat) % (row_len as nat) == 0,
                forall|a: int| 0 <= a < m ==> 1 <= (#[trigger] strides@[a] as nat) <= (n as nat) + 1,
                forall|k: int| 0 <= k < m ==> -15 <= #[trigger] a1s@[k] <= 16,
                forall|k: int| 0 <= k < m ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
                c >= 1 ==> last_s1 == flat_stages@[(outer_m as int) * (n as int) + (row_base + c - 1) as int],
                c >= 2 ==> last_s2 == flat_stages@[(outer_m as int) * (n as int) + (row_base + c - 2) as int],
                forall|k: int, t: int| 0 <= k < outer_m && 0 <= t < row_base ==>
                    #[trigger] flat_stages@[k * (n as int) + t] == row_start_stages[k * (n as int) + t],
                forall|k: int, cc: int| 0 <= k < outer_m && 0 <= cc < c ==> ({
                    let cur_k = sat_sub_chain_spec(row_cur_r@[cc], row_outer_sp@, row_len as int, k, cc);
                    let sp_k = row_outer_sp@[k * (row_len as int) + cc];
                    let st_k = strides@[k];
                    let stored = match preds@[k] {
                        DitherAxisPred::Ema(m_sh) =>
                            if coord@[k] >= 1 && row_base + cc >= st_k {
                                ema_round_step_sat64_spec(sp_k, cur_k, m_sh)
                            } else { cur_k },
                        _ => cur_k,
                    };
                    #[trigger] flat_stages@[k * (n as int) + (row_base as int) + cc] == stored
                }),
                forall|cc: int| 0 <= cc < row_len ==>
                    #[trigger] row_outer_sum@[cc] == sum_outer_sp_spec(row_outer_sp@, row_len as int, outer_m as int, cc),
                row_safe ==> (forall|k: int, cc: int|
                    0 <= k < outer_m && 0 <= cc < row_len ==> (
                        -0x000F_FFFF_FFFF_FFFFi64 <= #[trigger] row_outer_sp@[k * (row_len as int) + cc]
                        && row_outer_sp@[k * (row_len as int) + cc] <= 0x000F_FFFF_FFFF_FFFFi64
                    )),
                forall|cc: int| 0 <= cc < row_len ==> ({
                    let sp_c = Seq::new(outer_m as nat, |a: int| row_outer_sp@[a * (row_len as int) + cc]);
                    let coord_cc = coord@.update(outer_m as int, cc as usize);
                    eval_dither_stage_preds_loop_spec(
                        eff_shape@, strides@, preds@, a1s@, coord_cc, all_true,
                        row_start_stages, (row_base + cc) as usize, n, outer_m,
                        0, Seq::empty(), 0i64,
                    ) == (sp_c, #[trigger] row_outer_sum@[cc])
                }),
                c < row_len ==> decode_dither_pipe_run_spec(
                    bb, st0_0, st1_0, st2_0, tau, u_q8_i16_to_i64_seq(u_q8_perm@), fg_valid@, eff_shape@, strides@,
                    Rev0DitherScaleSpec::Uniform, dc.spec_view(), preds@, a1s@, n, m,
                ) == decode_dither_pipe_loop_spec(
                    bb, d0.spec_view(), d1.spec_view(), d2.spec_view(), tau,
                    u_q8_i16_to_i64_seq(u_q8_perm@), fg_valid@, eff_shape@, strides@,
                    Rev0DitherScaleSpec::Uniform, dc.spec_view(), preds@, a1s@,
                    (row_base + c) as nat, n, m, coord@.update(outer_m as int, c), flat_stages@, q_vals@,
                ),
                c == row_len ==> decode_dither_pipe_run_spec(
                    bb, st0_0, st1_0, st2_0, tau, u_q8_i16_to_i64_seq(u_q8_perm@), fg_valid@, eff_shape@, strides@,
                    Rev0DitherScaleSpec::Uniform, dc.spec_view(), preds@, a1s@, n, m,
                ) == decode_dither_pipe_loop_spec(
                    bb, d0.spec_view(), d1.spec_view(), d2.spec_view(), tau,
                    u_q8_i16_to_i64_seq(u_q8_perm@), fg_valid@, eff_shape@, strides@,
                    Rev0DitherScaleSpec::Uniform, dc.spec_view(), preds@, a1s@,
                    (row_base + row_len) as nat, n, m,
                    advance_dither_coord_spec(eff_shape@, coord@.update(outer_m as int, (row_len - 1) as usize), m),
                    flat_stages@, q_vals@,
                ),
            decreases row_len - c,
        {
            let idx = row_base + c;
            let p_last: i64 = if last_mode_tag == 0 {
                0i64
            } else if last_mode_tag == 1 {
                if c >= 1 { last_s1 } else { 0i64 }
            } else if c >= 2 {
                if last_c1 == 0 && last_c2 == 0 {
                    0i64
                } else {
                    eval_q4_pair_sat64(last_s1, last_s2, last_c1, last_c2)
                }
            } else if c >= 1 {
                if last_a1 == 0 {
                    0i64
                } else {
                    eval_q4_1lag_sat64(last_s1, last_a1)
                }
            } else {
                0i64
            };
            let outer_sum_c = row_outer_sum[c];
            let y_hat_q8 = sat_add_i64(outer_sum_c, p_last);
            let u_q8_i = u_q8_perm[idx] as i64;
            let (q_hat, dist, fn_b) = uniform_q8_predict_q(y_hat_q8, u_q8_i);
            let ghost coord_c = coord@.update(outer_m as int, c);
            let ghost sp_outer = Seq::new(outer_m as nat, |a: int| row_outer_sp@[a * (row_len as int) + (c as int)]);
            let ghost sp_full = sp_outer.push(p_last);
            proof {
                reveal_with_fuel(decode_dither_pipe_loop_spec, 1);
                reveal(eval_dither_stage_preds_spec);
                reveal(eval_scale_predict_q_rev0_spec);
                reveal(eval_scale_recon_y_q8_rev0_spec);
                lemma_eval_outer_preds_frame(
                    eff_shape@, strides@, preds@, a1s@, coord_c, all_true,
                    row_start_stages, flat_stages@, row_base, row_len, c, n, outer_m,
                    0, Seq::empty(), 0i64, sp_outer, outer_sum_c,
                );
                reveal_with_fuel(eval_dither_stage_preds_loop_spec, 2);
                if c >= 1 {
                    assert(idx >= 1 && all_true[(idx - 1) as int]);
                }
                if c >= 2 {
                    assert(idx >= 2 && all_true[(idx - 2) as int]);
                }
                assert(eval_dither_axis_pred_spec(
                    eff_shape@, strides@, preds@, a1s@, coord_c, all_true, flat_stages@, outer_m, idx, n,
                ) == p_last);
                assert(eval_dither_stage_preds_spec(
                    eff_shape@, strides@, preds@, a1s@, coord_c, all_true, flat_stages@, idx, n, m,
                ) == (sp_full, y_hat_q8));
            }
            let r_i: i64 = if dist > tau {
                0i64
            } else {
                let bi = pipe_band_index(dist);
                let r_res = if bi == 0 {
                    d0.next_residual(fn_b, Ghost(data))
                } else if bi == 1 {
                    d1.next_residual(fn_b, Ghost(data))
                } else {
                    d2.next_residual(fn_b, Ghost(data))
                };
                match r_res {
                    Ok(v) => v,
                    Err(e) => {
                        proof { reveal_with_fuel(decode_dither_pipe_loop_spec, 1); }
                        return Err(e);
                    }
                }
            };
            let qi = wrapping_add_i64_exec(q_hat, r_i);
            q_vals.set(idx, qi);
            let cur_r = sat_sub_i64(sat_mul_256_i64(qi), u_q8_i);
            row_cur_r.set(c, cur_r);
            let last_in = eval_last_in_row_exec(
                cur_r, outer_sum_c, &row_outer_sp, row_len, outer_m, c, row_safe,
            );
            let stored_last = if last_mode_tag == 1 && c >= 1 {
                ema_round_step_sat64(p_last, last_in, last_m_sh)
            } else {
                last_in
            };
            last_s2 = last_s1;
            last_s1 = stored_last;
            let ghost next_stages = update_dither_stages_spec(
                strides@, preds@, coord_c, all_true, sp_full, flat_stages@, cur_r, idx, n, m,
            );
            proof {
                reveal(update_dither_stages_spec);
                lemma_update_row_elem_props(
                    strides@, preds@, coord_c, all_true, sp_full, row_outer_sp@,
                    flat_stages@, cur_r, row_base, row_len, c, n, outer_m, 0,
                );
                assert forall|k: int, cc: int| 0 <= k < outer_m && 0 <= cc < (c + 1) as int implies ({
                    let cur_k = sat_sub_chain_spec(row_cur_r@[cc], row_outer_sp@, row_len as int, k, cc);
                    let sp_k = row_outer_sp@[k * (row_len as int) + cc];
                    let st_k = strides@[k];
                    let stored = match preds@[k] {
                        DitherAxisPred::Ema(m_sh) =>
                            if coord@[k] >= 1 && row_base + cc >= st_k {
                                ema_round_step_sat64_spec(sp_k, cur_k, m_sh)
                            } else { cur_k },
                        _ => cur_k,
                    };
                    #[trigger] next_stages[k * (n as int) + (row_base as int) + cc] == stored
                }) by {
                    let t_cc: int = (row_base as int) + cc;
                    assert(k * (n as int) + (row_base as int) + cc == k * (n as int) + t_cc);
                    if cc < c as int {
                        assert(t_cc != idx as int);
                        assert(next_stages[k * (n as int) + t_cc] == flat_stages@[k * (n as int) + t_cc]);
                    } else {
                        assert(cc == c as int && t_cc == idx as int);
                        assert(coord_c[k] == coord@[k]);
                        assert(row_cur_r@[cc] == cur_r);
                    }
                };
                if c + 1 < row_len {
                    reveal(advance_dither_coord_spec);
                    reveal_with_fuel(advance_dither_coord_loop_spec, 1);
                    assert(advance_dither_coord_spec(eff_shape@, coord_c, m)
                        =~= coord@.update(outer_m as int, (c + 1) as usize));
                } else {
                    assert(c + 1 == row_len);
                    assert(coord_c =~= coord@.update(outer_m as int, (row_len - 1) as usize));
                }
            }
            flat_stages = Ghost(next_stages);
            c += 1;
        }
        wf.update_outer_row_exec(
            eff_shape, strides, preds, &coord, &mut row_cur_r, &row_outer_sp,
            row_base, row_len, outer_m, n, Ghost(flat_stages@),
        );
        let ghost pre_coord = coord@;
        coord.set(outer_m, row_len - 1);
        advance_dither_coord_exec(eff_shape, &mut coord, m);
        proof {
            reveal(advance_dither_coord_spec);
            reveal_with_fuel(advance_dither_coord_loop_spec, 1);
            let c_end = pre_coord.update(outer_m as int, (row_len - 1) as usize);
            assert(c_end.update(outer_m as int, 0usize) =~= pre_coord);
            assert(coord@ == advance_dither_coord_loop_spec(eff_shape@, pre_coord, outer_m as nat));
            lemma_advance_coord_loop_frame(eff_shape@, pre_coord, outer_m as nat, outer_m as int);
            assert(coord@[outer_m as int] == 0usize);
            assert(coord@.update(outer_m as int, 0usize) =~= coord@);
            // Update row_base mod row_len:
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(row_base as int, row_len as int);
            let qb = (row_base as int) / (row_len as int);
            assert((row_base as int) + (row_len as int) == (qb + 1) * (row_len as int) + 0) by (nonlinear_arith)
                requires (row_base as int) == (row_len as int) * qb;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                (row_base as int) + (row_len as int), row_len as int, qb + 1, 0,
            );
        }
        row_base += row_len;
    }
    if let Err(e) = d0.finish_exact(Ghost(data)) {
        proof { reveal_with_fuel(decode_dither_pipe_loop_spec, 1); }
        return Err(e);
    }
    if let Err(e) = d1.finish_exact(Ghost(data)) {
        proof { reveal_with_fuel(decode_dither_pipe_loop_spec, 1); }
        return Err(e);
    }
    if let Err(e) = d2.finish_exact(Ghost(data)) {
        proof { reveal_with_fuel(decode_dither_pipe_loop_spec, 1); }
        return Err(e);
    }
    proof { reveal_with_fuel(decode_dither_pipe_loop_spec, 1); }
    Ok(q_vals)
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
fn decode_dither_pipe_run_exec<'r, 'a>(
    d0_init: PipeBandDecoderRev0<'r>,
    d1_init: PipeBandDecoderRev0<'r>,
    d2_init: PipeBandDecoderRev0<'r>,
    tau: u8,
    u_q8_perm: &[i16],
    fg_valid: &[bool],
    eff_shape: &[usize],
    strides: &[usize],
    scale: Rev0DitherScale<'a>,
    dc: &DitherDcRev0,
    preds: &[DitherAxisPred],
    a1s: &[i32],
    Ghost(data): Ghost<Seq<u8>>,
) -> (res: Result<Vec<i64>, LpcodecError>)
    requires
        d0_init.wf_for(data),
        d1_init.wf_for(data),
        d2_init.wf_for(data),
        u_q8_perm@.len() == fg_valid@.len(),
        eff_shape@.len() == strides@.len(),
        preds@.len() == eff_shape@.len(),
        a1s@.len() == eff_shape@.len(),
        eff_shape@.len() <= 15,
        u_q8_perm@.len() <= (usize::MAX / 32),
        scale.wf(u_q8_perm@.len()),
        dc.wf(eff_shape@),
        forall|a: int| 0 <= a < strides@.len() ==> 1 <= (#[trigger] strides@[a] as nat) <= u_q8_perm@.len() + 1,
        forall|k: int| 0 <= k < a1s@.len() ==> -15 <= #[trigger] a1s@[k] <= 16,
        forall|k: int| 0 <= k < preds@.len() ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
    ensures
        match res {
            Ok(qv) => {
                qv@.len() == u_q8_perm@.len()
                && decode_dither_pipe_run_spec(
                    bytes_bits(data),
                    d0_init.spec_view(),
                    d1_init.spec_view(),
                    d2_init.spec_view(),
                    tau,
                    u_q8_i16_to_i64_seq(u_q8_perm@),
                    fg_valid@,
                    eff_shape@,
                    strides@,
                    scale.spec_view(),
                    dc.spec_view(),
                    preds@,
                    a1s@,
                    u_q8_perm@.len() as usize,
                    eff_shape@.len() as usize,
                ) == Some(qv@)
            }
            Err(_) => {
                decode_dither_pipe_run_spec(
                    bytes_bits(data),
                    d0_init.spec_view(),
                    d1_init.spec_view(),
                    d2_init.spec_view(),
                    tau,
                    u_q8_i16_to_i64_seq(u_q8_perm@),
                    fg_valid@,
                    eff_shape@,
                    strides@,
                    scale.spec_view(),
                    dc.spec_view(),
                    preds@,
                    a1s@,
                    u_q8_perm@.len() as usize,
                    eff_shape@.len() as usize,
                ).is_none()
            }
        },
{
    proof { reveal(decode_dither_pipe_run_spec); }
    let ghost bb = bytes_bits(data);
    let ghost st0_0 = d0_init.spec_view();
    let ghost st1_0 = d1_init.spec_view();
    let ghost st2_0 = d2_init.spec_view();
    let mut d0 = d0_init;
    let mut d1 = d1_init;
    let mut d2 = d2_init;
    let n = u_q8_perm.len();
    let m = eff_shape.len();
    proof {
        assert((n as nat) * (m as nat) <= usize::MAX as nat) by (nonlinear_arith)
            requires n <= (usize::MAX / 32), m <= 15;
    }
    let mut all_valid = true;
    let mut vi: usize = 0;
    while vi < n && all_valid
        invariant
            0 <= vi <= n,
            fg_valid@.len() == n,
            all_valid ==> forall|k: int| 0 <= k < vi ==> #[trigger] fg_valid@[k],
        decreases n - vi,
    {
        if !fg_valid[vi] {
            all_valid = false;
        }
        vi += 1;
    }
    if can_use_row_uniform_fast_exec(eff_shape, strides, n, all_valid, scale) {
        return decode_dither_pipe_run_uniform_row_exec(
            d0, d1, d2, tau, u_q8_perm, fg_valid, eff_shape, strides, dc, preds, a1s, Ghost(data),
        );
    }
    let mut q_vals = make_zero_i64_vec_dither(n);
    let mut wf = DitherWavefront::new(eff_shape, strides, preds, n, m);
    let mut flat_stages: Ghost<Seq<i64>> = Ghost(Seq::new((n as nat) * (m as nat), |_i: int| 0i64));
    let mut coord = make_zero_usize_vec_dither(m);
    let mut stage_preds = make_zero_i64_vec_dither(m);

    let mut idx: usize = 0;
    while idx < n
        invariant
            all_valid ==> forall|k: int| 0 <= k < n ==> #[trigger] fg_valid@[k],
            d0.wf_for(data),
            d1.wf_for(data),
            d2.wf_for(data),
            bb == bytes_bits(data),
            st0_0 == d0_init.spec_view(),
            st1_0 == d1_init.spec_view(),
            st2_0 == d2_init.spec_view(),
            0 <= idx <= n,
            n == u_q8_perm@.len(),
            n <= (usize::MAX / 32),
            m == eff_shape@.len(),
            m <= 15,
            scale.wf(n as nat),
            dc.wf(eff_shape@),
            fg_valid@.len() == n,
            strides@.len() == m,
            preds@.len() == m,
            a1s@.len() == m,
            q_vals@.len() == n,
            coord@.len() == m,
            stage_preds@.len() == m,
            flat_stages@.len() == (n as nat) * (m as nat),
            wf.wf_meta(eff_shape@, strides@, preds@, m, idx as nat),
            wf.matches_stages(flat_stages@, fg_valid@, idx as nat, n, m),
            forall|a: int| 0 <= a < m ==> 1 <= (#[trigger] strides@[a] as nat) <= (n as nat) + 1,
            forall|k: int| 0 <= k < m ==> -15 <= #[trigger] a1s@[k] <= 16,
            forall|k: int| 0 <= k < m ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
            decode_dither_pipe_run_spec(
                bb,
                st0_0,
                st1_0,
                st2_0,
                tau,
                u_q8_i16_to_i64_seq(u_q8_perm@),
                fg_valid@,
                eff_shape@,
                strides@,
                scale.spec_view(),
                dc.spec_view(),
                preds@,
                a1s@,
                n,
                m,
            ) == decode_dither_pipe_loop_spec(
                bb,
                d0.spec_view(),
                d1.spec_view(),
                d2.spec_view(),
                tau,
                u_q8_i16_to_i64_seq(u_q8_perm@),
                fg_valid@,
                eff_shape@,
                strides@,
                scale.spec_view(),
                dc.spec_view(),
                preds@,
                a1s@,
                idx as nat,
                n,
                m,
                coord@,
                flat_stages@,
                q_vals@,
            ),
        decreases n - idx,
    {
        proof { reveal(decode_dither_pipe_loop_spec); }
        if all_valid || fg_valid[idx] {
            let y_hat_q8 = wf.eval_preds(
                eff_shape,
                strides,
                preds,
                a1s,
                &coord,
                fg_valid,
                &mut stage_preds,
                idx,
                n,
                m,
                all_valid,
                flat_stages,
            );
            let elem_dc = match scale {
                Rev0DitherScale::Uniform => 0i64,
                _ => eval_dither_elem_dc_exec(dc, strides, eff_shape, idx),
            };
            proof {
                if matches!(scale, Rev0DitherScale::Uniform) {
                    reveal(eval_scale_predict_q_rev0_spec);
                    reveal(eval_scale_recon_y_q8_rev0_spec);
                }
            }
            let pred_tup =
                eval_scale_predict_q_rev0(scale, idx, n, y_hat_q8, u_q8_perm[idx] as i64, elem_dc);
            let q_hat = pred_tup.0;
            let d_b = pred_tup.1;
            let fn_b = pred_tup.2;
            let r_i: i64 = if d_b > tau {
                0
            } else {
                let bi = pipe_band_index(d_b);
                if bi == 0 {
                    if d0.mode == 0 {
                        proof { reveal(pipe_band_next_spec); }
                        0
                    } else if d0.mode == 1 && d0.has_pending && d0.zero_rem > 0 {
                        proof { reveal(pipe_band_next_spec); }
                        d0.zero_rem -= 1;
                        0
                    } else {
                        d0.next_residual(fn_b, Ghost(data))?
                    }
                } else if bi == 1 {
                    if d1.mode == 0 {
                        proof { reveal(pipe_band_next_spec); }
                        0
                    } else if d1.mode == 1 && d1.has_pending && d1.zero_rem > 0 {
                        proof { reveal(pipe_band_next_spec); }
                        d1.zero_rem -= 1;
                        0
                    } else {
                        d1.next_residual(fn_b, Ghost(data))?
                    }
                } else {
                    if d2.mode == 0 {
                        proof { reveal(pipe_band_next_spec); }
                        0
                    } else if d2.mode == 1 && d2.has_pending && d2.zero_rem > 0 {
                        proof { reveal(pipe_band_next_spec); }
                        d2.zero_rem -= 1;
                        0
                    } else {
                        d2.next_residual(fn_b, Ghost(data))?
                    }
                }
            };
            let qi = wrapping_add_i64_exec(q_hat, r_i);
            q_vals.set(idx, qi);
            let cur_r = eval_scale_recon_y_q8_rev0(scale, idx, n, qi, u_q8_perm[idx] as i64, elem_dc);
            flat_stages = wf.update_stages(
                eff_shape,
                strides,
                preds,
                &coord,
                fg_valid,
                &stage_preds,
                cur_r,
                idx,
                n,
                m,
                all_valid,
                flat_stages,
            );
        } else {
            wf.advance_pos_only(eff_shape, strides, preds, fg_valid, idx, n, m, flat_stages);
        }
        advance_dither_coord_exec(eff_shape, &mut coord, m);
        idx += 1;
    }
    proof { reveal(decode_dither_pipe_loop_spec); }
    d0.finish_exact(Ghost(data))?;
    d1.finish_exact(Ghost(data))?;
    d2.finish_exact(Ghost(data))?;
    Ok(q_vals)
}

#[verifier::opaque]
pub open spec fn decode_dither_pipe_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    u_q8_perm: Seq<i64>,
    fg_valid: Seq<bool>,
    eff_shape: Seq<usize>,
    strides: Seq<usize>,
    scale: Rev0DitherScaleSpec,
    dc: DitherDcSpec,
    preds: Seq<DitherAxisPred>,
    a1s: Seq<i32>,
) -> Option<(Seq<i64>, int)> {
    let n = u_q8_perm.len() as usize;
    let m = eff_shape.len() as usize;
    match decode_dither_eff_w_spec(bb, pos) {
        None => None,
        Some((pipe_eff_w, p1)) => {
            let pipe_khdr = k_hdr_bits_rev0_spec(pipe_eff_w);
            let tau_opt: Option<(u8, int)> = if p1 < 0 || p1 + 1 > bb.len() {
                None
            } else if bb[p1] == 0 {
                Some((128u8, p1 + 1))
            } else if p1 + 8 > bb.len() {
                None
            } else {
                Some((wbits(bb, p1 + 1, 7nat) as u8, p1 + 8))
            };
            match tau_opt {
                None => None,
                Some((tau, p2)) => {
                    let k_plen = pipe_len_k_for_n_rev0_spec(n);
                    match decode_pipe_band_len_rev0_spec(bb, p2, k_plen) {
                        None => None,
                        Some((bl0, p3)) => match decode_pipe_band_len_rev0_spec(bb, p3, k_plen) {
                            None => None,
                            Some((bl1, p4)) => match decode_pipe_band_len_rev0_spec(bb, p4, k_plen) {
                                None => None,
                                Some((bl2, s0_pos)) => {
                                    if s0_pos < 0 || s0_pos + (bl0 as int) > bb.len() {
                                        None
                                    } else {
                                        let e0: usize = (s0_pos + (bl0 as int)) as usize;
                                        if (e0 as int) + (bl1 as int) > bb.len() {
                                            None
                                        } else {
                                            let e1: usize = ((e0 as int) + (bl1 as int)) as usize;
                                            if (e1 as int) + (bl2 as int) > bb.len() {
                                                None
                                            } else {
                                                let e2: usize = ((e1 as int) + (bl2 as int)) as usize;
                                                match pipe_band_init_spec(
                                                    bb, s0_pos, bl0, e0, pipe_eff_w, pipe_khdr,
                                                ) {
                                                    None => None,
                                                    Some(st0) => match pipe_band_init_spec(
                                                        bb,
                                                        e0 as int,
                                                        bl1,
                                                        e1,
                                                        pipe_eff_w,
                                                        pipe_khdr,
                                                    ) {
                                                        None => None,
                                                        Some(st1) => match pipe_band_init_spec(
                                                            bb,
                                                            e1 as int,
                                                            bl2,
                                                            e2,
                                                            pipe_eff_w,
                                                            pipe_khdr,
                                                        ) {
                                                            None => None,
                                                            Some(st2) => match decode_dither_pipe_run_spec(
                                                                bb,
                                                                st0,
                                                                st1,
                                                                st2,
                                                                tau,
                                                                u_q8_perm,
                                                                fg_valid,
                                                                eff_shape,
                                                                strides,
                                                                scale,
                                                                dc,
                                                                preds,
                                                                a1s,
                                                                n,
                                                                m,
                                                            ) {
                                                                Some(qv) => Some((qv, e2 as int)),
                                                                None => None,
                                                            },
                                                        },
                                                    },
                                                }
                                            }
                                        }
                                    }
                                }
                            },
                        },
                    }
                }
            }
        }
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
fn decode_dither_pipe_rev0_exec<'a>(
    reader: &mut BitReader<'_>,
    u_q8_perm: &[i16],
    fg_valid: &[bool],
    eff_shape: &[usize],
    strides: &[usize],
    scale: Rev0DitherScale<'a>,
    dc: &DitherDcRev0,
    preds: &[DitherAxisPred],
    a1s: &[i32],
) -> (res: Result<Vec<i64>, LpcodecError>)
    requires
        old(reader).wf(),
        u_q8_perm@.len() == fg_valid@.len(),
        eff_shape@.len() == strides@.len(),
        preds@.len() == eff_shape@.len(),
        a1s@.len() == eff_shape@.len(),
        eff_shape@.len() <= 15,
        u_q8_perm@.len() <= (usize::MAX / 32),
        scale.wf(u_q8_perm@.len()),
        dc.wf(eff_shape@),
        forall|a: int| 0 <= a < strides@.len() ==> 1 <= (#[trigger] strides@[a] as nat) <= u_q8_perm@.len() + 1,
        forall|k: int| 0 <= k < a1s@.len() ==> -15 <= #[trigger] a1s@[k] <= 16,
        forall|k: int| 0 <= k < preds@.len() ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(qv) => {
                qv@.len() == u_q8_perm@.len()
                && decode_dither_pipe_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    u_q8_i16_to_i64_seq(u_q8_perm@),
                    fg_valid@,
                    eff_shape@,
                    strides@,
                    scale.spec_view(),
                    dc.spec_view(),
                    preds@,
                    a1s@,
                ) == Some((qv@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_dither_pipe_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    u_q8_i16_to_i64_seq(u_q8_perm@),
                    fg_valid@,
                    eff_shape@,
                    strides@,
                    scale.spec_view(),
                    dc.spec_view(),
                    preds@,
                    a1s@,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_dither_pipe_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let ghost orig_data = reader.data_spec();
    let n = u_q8_perm.len();
    let pipe_eff_w = read_dither_eff_w(reader)?;
    let pipe_khdr = k_hdr_bits_rev0(pipe_eff_w);
    let tau: u8 = if !reader.read_bit()? {
        128u8
    } else {
        let ghost p0 = reader.pos() as int;
        let t_u64 = reader.read_bits(7)?;
        proof {
            lemma_wbits_bound(bytes_bits(orig_data), p0, 7);
            lemma_pow2_eq_u64_shift(7);
            assert((1u64 << 7u32) == 128u64) by (bit_vector);
        }
        t_u64 as u8
    };
    let k_plen = pipe_len_k_for_n_rev0(n);
    let bit_len0 = read_pipe_band_len_rev0(reader, k_plen)?;
    let bit_len1 = read_pipe_band_len_rev0(reader, k_plen)?;
    let bit_len2 = read_pipe_band_len_rev0(reader, k_plen)?;
    let s0_pair = reader.split_substream(bit_len0)?;
    let s1_pair = reader.split_substream(bit_len1)?;
    let s2_pair = reader.split_substream(bit_len2)?;
    let d0 = PipeBandDecoderRev0::new(s0_pair.0, bit_len0, s0_pair.1, pipe_eff_w, pipe_khdr)?;
    let d1 = PipeBandDecoderRev0::new(s1_pair.0, bit_len1, s1_pair.1, pipe_eff_w, pipe_khdr)?;
    let d2 = PipeBandDecoderRev0::new(s2_pair.0, bit_len2, s2_pair.1, pipe_eff_w, pipe_khdr)?;
    decode_dither_pipe_run_exec(
        d0,
        d1,
        d2,
        tau,
        u_q8_perm,
        fg_valid,
        eff_shape,
        strides,
        scale,
        dc,
        preds,
        a1s,
        Ghost(orig_data),
    )
}

#[verifier::opaque]
pub open spec fn decode_sparse_dither_resids_loop_spec(
    bb: Seq<nat>,
    pos: int,
    fg_valid: Seq<bool>,
    nz_mask: Seq<bool>,
    k_nz: u32,
    eff_w: u32,
    i: nat,
    n: usize,
    acc: Seq<i64>,
) -> Option<(Seq<i64>, int)>
    decreases (n as nat) - i,
{
    if i >= n as nat {
        Some((acc, pos))
    } else if fg_valid[i as int] && nz_mask[i as int] {
        match decode_signed_subexp_spec(bb, pos, k_nz, eff_w) {
            None => None,
            Some((ev, p1)) => {
                if ev == i64::MAX {
                    None
                } else {
                    let val: i64 = if ev >= 0 { (ev + 1) as i64 } else { ev };
                    decode_sparse_dither_resids_loop_spec(
                        bb,
                        p1,
                        fg_valid,
                        nz_mask,
                        k_nz,
                        eff_w,
                        i + 1,
                        n,
                        acc.push(val),
                    )
                }
            }
        }
    } else {
        decode_sparse_dither_resids_loop_spec(
            bb,
            pos,
            fg_valid,
            nz_mask,
            k_nz,
            eff_w,
            i + 1,
            n,
            acc.push(0i64),
        )
    }
}

#[verifier::opaque]
pub open spec fn decode_sparse_dither_resids_spec(
    bb: Seq<nat>,
    pos: int,
    fg_valid: Seq<bool>,
    nz_mask: Seq<bool>,
    k_nz: u32,
    eff_w: u32,
    n: usize,
) -> Option<(Seq<i64>, int)> {
    decode_sparse_dither_resids_loop_spec(bb, pos, fg_valid, nz_mask, k_nz, eff_w, 0, n, Seq::empty())
}

fn read_sparse_dither_resids_exec(
    reader: &mut BitReader<'_>,
    fg_valid: &[bool],
    nz_mask: &[bool],
    k_nz: u32,
    eff_w: u32,
    n: usize,
) -> (res: Result<Vec<i64>, LpcodecError>)
    requires
        old(reader).wf(),
        fg_valid@.len() == n,
        nz_mask@.len() == n,
        2 <= eff_w <= 64,
        k_nz < eff_w,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(v) => {
                v@.len() == n
                && decode_sparse_dither_resids_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    fg_valid@,
                    nz_mask@,
                    k_nz,
                    eff_w,
                    n,
                ) == Some((v@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_sparse_dither_resids_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    fg_valid@,
                    nz_mask@,
                    k_nz,
                    eff_w,
                    n,
                ).is_none()
            }
        },
{
    proof { reveal(decode_sparse_dither_resids_spec); }
    let ghost bb = bytes_bits(old(reader).data_spec());
    let ghost p0 = old(reader).pos() as int;
    let mut out: Vec<i64> = Vec::with_capacity(n);
    proof { assert(out@ =~= Seq::empty()); }
    let mut i: usize = 0;
    while i < n
        invariant
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            p0 == old(reader).pos() as int,
            fg_valid@.len() == n,
            nz_mask@.len() == n,
            out@.len() == i,
            2 <= eff_w <= 64,
            k_nz < eff_w,
            0 <= i <= n,
            decode_sparse_dither_resids_spec(bb, p0, fg_valid@, nz_mask@, k_nz, eff_w, n)
                == decode_sparse_dither_resids_loop_spec(
                    bb,
                    reader.pos() as int,
                    fg_valid@,
                    nz_mask@,
                    k_nz,
                    eff_w,
                    i as nat,
                    n,
                    out@,
                ),
        decreases n - i,
    {
        proof { reveal(decode_sparse_dither_resids_loop_spec); }
        let ghost pre_out = out@;
        let val: i64 = if fg_valid[i] && nz_mask[i] {
            let ev = read_signed_subexp(reader, k_nz, eff_w)?;
            if ev >= 0 {
                match ev.checked_add(1) {
                    Some(v) => v,
                    None => return Err(LpcodecError::InvalidHeader("nonzero residual overflow")),
                }
            } else {
                ev
            }
        } else {
            0
        };
        out.push(val);
        proof { assert(out@ =~= pre_out.push(val)); }
        i += 1;
    }
    proof { reveal(decode_sparse_dither_resids_loop_spec); }
    Ok(out)
}

#[verifier::opaque]
pub open spec fn decode_dense_dither_resids_loop_spec(
    bb: Seq<nat>,
    pos: int,
    fg_valid: Seq<bool>,
    use_rice: bool,
    k_dense: u32,
    eff_w: u32,
    i: nat,
    n: usize,
    acc: Seq<i64>,
) -> Option<(Seq<i64>, int)>
    decreases (n as nat) - i,
{
    if i >= n as nat {
        Some((acc, pos))
    } else if fg_valid[i as int] {
        let sym_opt = if use_rice {
            decode_rice_esc_spec(bb, pos, k_dense, eff_w)
        } else {
            decode_signed_subexp_spec(bb, pos, k_dense, eff_w)
        };
        match sym_opt {
            None => None,
            Some((v, p1)) => decode_dense_dither_resids_loop_spec(
                bb,
                p1,
                fg_valid,
                use_rice,
                k_dense,
                eff_w,
                i + 1,
                n,
                acc.push(v),
            ),
        }
    } else {
        decode_dense_dither_resids_loop_spec(
            bb,
            pos,
            fg_valid,
            use_rice,
            k_dense,
            eff_w,
            i + 1,
            n,
            acc.push(0i64),
        )
    }
}

#[verifier::opaque]
pub open spec fn decode_dense_dither_resids_spec(
    bb: Seq<nat>,
    pos: int,
    fg_valid: Seq<bool>,
    use_rice: bool,
    k_dense: u32,
    eff_w: u32,
    n: usize,
) -> Option<(Seq<i64>, int)> {
    decode_dense_dither_resids_loop_spec(bb, pos, fg_valid, use_rice, k_dense, eff_w, 0, n, Seq::empty())
}

fn read_dense_dither_resids_exec(
    reader: &mut BitReader<'_>,
    fg_valid: &[bool],
    use_rice: bool,
    k_dense: u32,
    eff_w: u32,
    n: usize,
) -> (res: Result<Vec<i64>, LpcodecError>)
    requires
        old(reader).wf(),
        fg_valid@.len() == n,
        2 <= eff_w <= 64,
        k_dense < eff_w,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(v) => {
                v@.len() == n
                && decode_dense_dither_resids_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    fg_valid@,
                    use_rice,
                    k_dense,
                    eff_w,
                    n,
                ) == Some((v@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_dense_dither_resids_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    fg_valid@,
                    use_rice,
                    k_dense,
                    eff_w,
                    n,
                ).is_none()
            }
        },
{
    proof { reveal(decode_dense_dither_resids_spec); }
    let ghost bb = bytes_bits(old(reader).data_spec());
    let ghost p0 = old(reader).pos() as int;
    let mut out: Vec<i64> = Vec::with_capacity(n);
    proof { assert(out@ =~= Seq::empty()); }
    let mut all_valid = true;
    let mut vi: usize = 0;
    while vi < n && all_valid
        invariant
            0 <= vi <= n,
            fg_valid@.len() == n,
            all_valid ==> forall|k: int| 0 <= k < vi ==> #[trigger] fg_valid@[k],
        decreases n - vi,
    {
        if !fg_valid[vi] {
            all_valid = false;
        }
        vi += 1;
    }
    let mut i: usize = 0;
    if all_valid {
        if use_rice {
            while n - i >= 2
                invariant
                    reader.wf(),
                    reader.data_spec() == old(reader).data_spec(),
                    bb == bytes_bits(old(reader).data_spec()),
                    p0 == old(reader).pos() as int,
                    fg_valid@.len() == n,
                    forall|k: int| 0 <= k < n ==> #[trigger] fg_valid@[k],
                    out@.len() == i,
                    2 <= eff_w <= 64,
                    k_dense < eff_w,
                    use_rice,
                    0 <= i <= n,
                    decode_dense_dither_resids_spec(bb, p0, fg_valid@, use_rice, k_dense, eff_w, n)
                        == decode_dense_dither_resids_loop_spec(
                            bb, reader.pos() as int, fg_valid@, use_rice, k_dense, eff_w, i as nat, n, out@,
                        ),
                decreases n - i,
            {
                proof {
                    reveal_with_fuel(decode_dense_dither_resids_loop_spec, 3);
                    assert(fg_valid@[i as int] && fg_valid@[(i + 1) as int]);
                }
                let ghost pre_out = out@;
                let (v0, v1) = read_rice_esc_pair(reader, k_dense, eff_w)?;
                out.push(v0);
                out.push(v1);
                proof { assert(out@ =~= pre_out.push(v0).push(v1)); }
                i += 2;
            }
            if i < n {
                proof {
                    reveal(decode_dense_dither_resids_loop_spec);
                    assert(fg_valid@[i as int]);
                }
                let ghost pre_pos = reader.pos() as int;
                let ghost pre_out = out@;
                let v = read_rice_esc(reader, k_dense, eff_w)?;
                out.push(v);
                proof {
                    assert(out@ =~= pre_out.push(v));
                    assert(decode_dense_dither_resids_loop_spec(
                        bb, pre_pos, fg_valid@, use_rice, k_dense, eff_w, i as nat, n, pre_out,
                    ) == decode_dense_dither_resids_loop_spec(
                        bb, reader.pos() as int, fg_valid@, use_rice, k_dense, eff_w, (i + 1) as nat, n, out@,
                    ));
                }
                i += 1;
            }
            proof { reveal(decode_dense_dither_resids_loop_spec); }
            return Ok(out);
        } else {
            while n - i >= 2
                invariant
                    reader.wf(),
                    reader.data_spec() == old(reader).data_spec(),
                    bb == bytes_bits(old(reader).data_spec()),
                    p0 == old(reader).pos() as int,
                    fg_valid@.len() == n,
                    forall|k: int| 0 <= k < n ==> #[trigger] fg_valid@[k],
                    out@.len() == i,
                    2 <= eff_w <= 64,
                    k_dense < eff_w,
                    !use_rice,
                    0 <= i <= n,
                    decode_dense_dither_resids_spec(bb, p0, fg_valid@, use_rice, k_dense, eff_w, n)
                        == decode_dense_dither_resids_loop_spec(
                            bb, reader.pos() as int, fg_valid@, use_rice, k_dense, eff_w, i as nat, n, out@,
                        ),
                decreases n - i,
            {
                proof {
                    reveal_with_fuel(decode_dense_dither_resids_loop_spec, 3);
                    assert(fg_valid@[i as int] && fg_valid@[(i + 1) as int]);
                }
                let ghost pre_out = out@;
                let (v0, v1) = read_signed_subexp_pair(reader, k_dense, eff_w)?;
                out.push(v0);
                out.push(v1);
                proof { assert(out@ =~= pre_out.push(v0).push(v1)); }
                i += 2;
            }
            if i < n {
                proof {
                    reveal(decode_dense_dither_resids_loop_spec);
                    assert(fg_valid@[i as int]);
                }
                let ghost pre_pos = reader.pos() as int;
                let ghost pre_out = out@;
                let v = read_signed_subexp(reader, k_dense, eff_w)?;
                out.push(v);
                proof {
                    assert(out@ =~= pre_out.push(v));
                    assert(decode_dense_dither_resids_loop_spec(
                        bb, pre_pos, fg_valid@, use_rice, k_dense, eff_w, i as nat, n, pre_out,
                    ) == decode_dense_dither_resids_loop_spec(
                        bb, reader.pos() as int, fg_valid@, use_rice, k_dense, eff_w, (i + 1) as nat, n, out@,
                    ));
                }
                i += 1;
            }
            proof { reveal(decode_dense_dither_resids_loop_spec); }
            return Ok(out);
        }
    } else {
        while i < n
            invariant
                reader.wf(),
                reader.data_spec() == old(reader).data_spec(),
                bb == bytes_bits(old(reader).data_spec()),
                p0 == old(reader).pos() as int,
                fg_valid@.len() == n,
                out@.len() == i,
                2 <= eff_w <= 64,
                k_dense < eff_w,
                0 <= i <= n,
                decode_dense_dither_resids_spec(bb, p0, fg_valid@, use_rice, k_dense, eff_w, n)
                    == decode_dense_dither_resids_loop_spec(
                        bb,
                        reader.pos() as int,
                        fg_valid@,
                        use_rice,
                        k_dense,
                        eff_w,
                        i as nat,
                        n,
                        out@,
                    ),
            decreases n - i,
        {
            proof { reveal(decode_dense_dither_resids_loop_spec); }
            let ghost pre_out = out@;
            let v: i64 = if fg_valid[i] {
                if use_rice {
                    read_rice_esc(reader, k_dense, eff_w)?
                } else {
                    read_signed_subexp(reader, k_dense, eff_w)?
                }
            } else {
                0
            };
            out.push(v);
            proof { assert(out@ =~= pre_out.push(v)); }
            i += 1;
        }
    }
    proof { reveal(decode_dense_dither_resids_loop_spec); }
    Ok(out)
}

#[verifier::opaque]
pub open spec fn decode_perslice_ks_loop_spec(
    bb: Seq<nat>,
    pos: int,
    ci: nat,
    c_len: usize,
    prev_k: u32,
    dk_w: u32,
    eff_w: u32,
    acc: Seq<u32>,
) -> Option<(Seq<u32>, int)>
    decreases (c_len as nat) - ci,
{
    if ci >= c_len as nat {
        Some((acc, pos))
    } else if pos < 0 || pos + 1 > bb.len() {
        None
    } else if bb[pos] == 0 {
        decode_perslice_ks_loop_spec(bb, pos + 1, ci + 1, c_len, prev_k, dk_w, eff_w, acc.push(prev_k))
    } else {
        match decode_signed_subexp_spec(bb, pos + 1, 1, dk_w) {
            None => None,
            Some((dk, p1)) => {
                let s: int = (prev_k as int) + (dk as int);
                if s < 0 || s >= (eff_w as int) {
                    None
                } else {
                    let kc: u32 = s as u32;
                    decode_perslice_ks_loop_spec(bb, p1, ci + 1, c_len, kc, dk_w, eff_w, acc.push(kc))
                }
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_perslice_ks_spec(
    bb: Seq<nat>,
    pos: int,
    c_len: usize,
    k0: u32,
    dk_w: u32,
    eff_w: u32,
) -> Option<(Seq<u32>, int)> {
    decode_perslice_ks_loop_spec(bb, pos, 1, c_len, k0, dk_w, eff_w, seq![k0])
}

fn read_perslice_ks_exec(
    reader: &mut BitReader<'_>,
    c_len: usize,
    k0: u32,
    dk_w: u32,
    eff_w: u32,
) -> (res: Result<Vec<u32>, LpcodecError>)
    requires
        old(reader).wf(),
        2 <= c_len <= 256,
        2 <= eff_w <= 64,
        2 <= dk_w <= 7,
        k0 < eff_w,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(ks) => {
                ks@.len() == c_len
                && (forall|j: int| 0 <= j < c_len ==> #[trigger] ks@[j] < eff_w)
                && decode_perslice_ks_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    c_len,
                    k0,
                    dk_w,
                    eff_w,
                ) == Some((ks@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_perslice_ks_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    c_len,
                    k0,
                    dk_w,
                    eff_w,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_perslice_ks_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let ghost bb = bytes_bits(old(reader).data_spec());
    let ghost p0 = old(reader).pos() as int;
    let mut ks: Vec<u32> = Vec::with_capacity(c_len);
    ks.push(k0);
    proof { assert(ks@ =~= seq![k0]); }
    let mut prev_k: u32 = k0;
    let mut ci: usize = 1;
    while ci < c_len
        invariant
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            bb.len() == 8 * old(reader).data_spec().len(),
            p0 == old(reader).pos() as int,
            2 <= eff_w <= 64,
            2 <= dk_w <= 7,
            1 <= ci <= c_len <= 256,
            prev_k < eff_w,
            ks@.len() == ci,
            forall|j: int| 0 <= j < ci ==> #[trigger] ks@[j] < eff_w,
            decode_perslice_ks_spec(bb, p0, c_len, k0, dk_w, eff_w)
                == decode_perslice_ks_loop_spec(
                    bb,
                    reader.pos() as int,
                    ci as nat,
                    c_len,
                    prev_k,
                    dk_w,
                    eff_w,
                    ks@,
                ),
        decreases c_len - ci,
    {
        proof { reveal(decode_perslice_ks_loop_spec); }
        let ghost pre_ks = ks@;
        let changed = reader.read_bit()?;
        let kc: u32 = if !changed {
            prev_k
        } else {
            let dk = read_signed_subexp(reader, 1, dk_w)?;
            let pk64: i64 = prev_k as i64;
            let nxt: i64 = match pk64.checked_add(dk) {
                Some(v) => v,
                None => return Err(LpcodecError::InvalidHeader("per-slice k overflow")),
            };
            if nxt < 0 || nxt >= (eff_w as i64) {
                return Err(LpcodecError::InvalidHeader("per-slice k delta out of range"));
            }
            nxt as u32
        };
        ks.push(kc);
        proof { assert(ks@ =~= pre_ks.push(kc)); }
        prev_k = kc;
        ci += 1;
    }
    proof { reveal(decode_perslice_ks_loop_spec); }
    Ok(ks)
}

#[verifier::opaque]
pub open spec fn decode_perslice_dither_resids_loop_spec(
    bb: Seq<nat>,
    pos: int,
    fg_valid: Seq<bool>,
    ks: Seq<u32>,
    inner: usize,
    c_len: usize,
    is_r: bool,
    eff_w: u32,
    i: nat,
    n: usize,
    acc: Seq<i64>,
) -> Option<(Seq<i64>, int)>
    decreases (n as nat) - i,
{
    if i >= n as nat {
        Some((acc, pos))
    } else if fg_valid[i as int] {
        let c_idx: usize = (((i as usize) / inner) % c_len) as usize;
        let kc: u32 = ks[c_idx as int];
        let sym_opt = if is_r {
            decode_rice_esc_spec(bb, pos, kc, eff_w)
        } else {
            decode_signed_subexp_spec(bb, pos, kc, eff_w)
        };
        match sym_opt {
            None => None,
            Some((v, p1)) => decode_perslice_dither_resids_loop_spec(
                bb,
                p1,
                fg_valid,
                ks,
                inner,
                c_len,
                is_r,
                eff_w,
                i + 1,
                n,
                acc.push(v),
            ),
        }
    } else {
        decode_perslice_dither_resids_loop_spec(
            bb,
            pos,
            fg_valid,
            ks,
            inner,
            c_len,
            is_r,
            eff_w,
            i + 1,
            n,
            acc.push(0i64),
        )
    }
}

#[verifier::opaque]
pub open spec fn decode_perslice_dither_resids_spec(
    bb: Seq<nat>,
    pos: int,
    fg_valid: Seq<bool>,
    ks: Seq<u32>,
    inner: usize,
    c_len: usize,
    is_r: bool,
    eff_w: u32,
    n: usize,
) -> Option<(Seq<i64>, int)> {
    decode_perslice_dither_resids_loop_spec(
        bb,
        pos,
        fg_valid,
        ks,
        inner,
        c_len,
        is_r,
        eff_w,
        0,
        n,
        Seq::empty(),
    )
}

fn read_perslice_dither_resids_exec(
    reader: &mut BitReader<'_>,
    fg_valid: &[bool],
    ks: &[u32],
    inner: usize,
    c_len: usize,
    is_r: bool,
    eff_w: u32,
    n: usize,
) -> (res: Result<Vec<i64>, LpcodecError>)
    requires
        old(reader).wf(),
        fg_valid@.len() == n,
        2 <= c_len <= 256,
        inner >= 1,
        ks@.len() == c_len,
        2 <= eff_w <= 64,
        forall|j: int| 0 <= j < c_len ==> #[trigger] ks@[j] < eff_w,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(v) => {
                v@.len() == n
                && decode_perslice_dither_resids_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    fg_valid@,
                    ks@,
                    inner,
                    c_len,
                    is_r,
                    eff_w,
                    n,
                ) == Some((v@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_perslice_dither_resids_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    fg_valid@,
                    ks@,
                    inner,
                    c_len,
                    is_r,
                    eff_w,
                    n,
                ).is_none()
            }
        },
{
    proof { reveal(decode_perslice_dither_resids_spec); }
    let ghost bb = bytes_bits(old(reader).data_spec());
    let ghost p0 = old(reader).pos() as int;
    let mut out: Vec<i64> = Vec::with_capacity(n);
    proof { assert(out@ =~= Seq::empty()); }
    let mut i: usize = 0;
    while i < n
        invariant
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            p0 == old(reader).pos() as int,
            fg_valid@.len() == n,
            out@.len() == i,
            2 <= eff_w <= 64,
            2 <= c_len <= 256,
            inner >= 1,
            ks@.len() == c_len,
            forall|j: int| 0 <= j < c_len ==> #[trigger] ks@[j] < eff_w,
            0 <= i <= n,
            decode_perslice_dither_resids_spec(
                bb,
                p0,
                fg_valid@,
                ks@,
                inner,
                c_len,
                is_r,
                eff_w,
                n,
            ) == decode_perslice_dither_resids_loop_spec(
                bb,
                reader.pos() as int,
                fg_valid@,
                ks@,
                inner,
                c_len,
                is_r,
                eff_w,
                i as nat,
                n,
                out@,
            ),
        decreases n - i,
    {
        proof { reveal(decode_perslice_dither_resids_loop_spec); }
        let ghost pre_out = out@;
        let v: i64 = if fg_valid[i] {
            let c_idx: usize = (i / inner) % c_len;
            let kc = ks[c_idx];
            if is_r {
                read_rice_esc(reader, kc, eff_w)?
            } else {
                read_signed_subexp(reader, kc, eff_w)?
            }
        } else {
            0
        };
        out.push(v);
        proof { assert(out@ =~= pre_out.push(v)); }
        i += 1;
    }
    proof { reveal(decode_perslice_dither_resids_loop_spec); }
    Ok(out)
}

#[verifier::opaque]
pub open spec fn decode_dither_nonpipe_resids_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    rmode: u8,
    fg_valid: Seq<bool>,
    eff_shape: Seq<usize>,
    strides: Seq<usize>,
) -> Option<(Seq<i64>, int)> {
    let n = fg_valid.len() as usize;
    if rmode == 1 {
        match decode_dither_eff_w_spec(bb, pos) {
            None => None,
            Some((eff_w, p1)) => {
                let k_hdr = k_hdr_bits_rev0_spec(eff_w);
                match decode_mask_spec(bb, p1, n as nat, eff_shape) {
                    None => None,
                    Some((nz_mask, p2)) => {
                        if p2 < 0 || p2 + (k_hdr as int) > bb.len() {
                            None
                        } else {
                            let k_nz = wbits(bb, p2, k_hdr as nat) as u32;
                            if k_nz >= eff_w {
                                None
                            } else {
                                decode_sparse_dither_resids_spec(
                                    bb,
                                    p2 + (k_hdr as int),
                                    fg_valid,
                                    nz_mask,
                                    k_nz,
                                    eff_w,
                                    n,
                                )
                            }
                        }
                    }
                }
            }
        }
    } else if rmode == 2 {
        if pos < 0 || pos + 1 > bb.len() {
            None
        } else {
            let use_rice = bb[pos] != 0;
            match decode_dither_eff_w_spec(bb, pos + 1) {
                None => None,
                Some((eff_w, p1)) => {
                    let k_hdr = k_hdr_bits_rev0_spec(eff_w);
                    if p1 < 0 || p1 + (k_hdr as int) > bb.len() {
                        None
                    } else {
                        let k_dense = wbits(bb, p1, k_hdr as nat) as u32;
                        if k_dense >= eff_w {
                            None
                        } else {
                            decode_dense_dither_resids_spec(
                                bb,
                                p1 + (k_hdr as int),
                                fg_valid,
                                use_rice,
                                k_dense,
                                eff_w,
                                n,
                            )
                        }
                    }
                }
            }
        }
    } else if rmode == 3 {
        match decode_dither_eff_w_spec(bb, pos) {
            None => None,
            Some((eff_w, p1)) => {
                let k_hdr = k_hdr_bits_rev0_spec(eff_w);
                if p1 < 0 || p1 + 4 > bb.len() {
                    None
                } else {
                    let ax = wbits(bb, p1, 4nat) as usize;
                    if (ax as int) >= eff_shape.len()
                        || eff_shape[ax as int] < 2
                        || eff_shape[ax as int] > 256
                    {
                        None
                    } else {
                        let c_len = eff_shape[ax as int];
                        let inner = strides[ax as int];
                        let p2 = p1 + 4;
                        if p2 + 1 + (k_hdr as int) > bb.len() {
                            None
                        } else {
                            let is_r = bb[p2] != 0;
                            let dk_w: u32 = (k_hdr + 1) as u32;
                            let k0 = wbits(bb, p2 + 1, k_hdr as nat) as u32;
                            if k0 >= eff_w {
                                None
                            } else {
                                match decode_perslice_ks_spec(
                                    bb,
                                    p2 + 1 + (k_hdr as int),
                                    c_len,
                                    k0,
                                    dk_w,
                                    eff_w,
                                ) {
                                    None => None,
                                    Some((ks, p3)) => decode_perslice_dither_resids_spec(
                                        bb, p3, fg_valid, ks, inner, c_len, is_r, eff_w, n,
                                    ),
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        Some((Seq::new(n as nat, |_i: int| 0i64), pos))
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
fn read_dither_nonpipe_resids_rev0_exec(
    reader: &mut BitReader<'_>,
    rmode: u8,
    fg_valid: &[bool],
    eff_shape: &[usize],
    strides: &[usize],
) -> (res: Result<Vec<i64>, LpcodecError>)
    requires
        old(reader).wf(),
        rmode <= 3u8,
        eff_shape@.len() == strides@.len(),
        fg_valid@.len() <= usize::MAX,
        forall|a: int| 0 <= a < strides@.len() ==> #[trigger] strides@[a] >= 1,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(v) => {
                v@.len() == fg_valid@.len()
                && decode_dither_nonpipe_resids_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    rmode,
                    fg_valid@,
                    eff_shape@,
                    strides@,
                ) == Some((v@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_dither_nonpipe_resids_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    rmode,
                    fg_valid@,
                    eff_shape@,
                    strides@,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_dither_nonpipe_resids_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let ghost bb = bytes_bits(old(reader).data_spec());
    let n = fg_valid.len();
    let m = eff_shape.len();
    if rmode == 1 {
        let eff_w = read_dither_eff_w(reader)?;
        let k_hdr = k_hdr_bits_rev0(eff_w);
        let nz_mask = decode_mask(reader, n, eff_shape)?;
        let ghost p0 = reader.pos() as int;
        let knz_u64 = reader.read_bits(k_hdr)?;
        proof {
            lemma_wbits_bound(bb, p0, k_hdr as nat);
            lemma_pow2_eq_u64_shift(k_hdr);
            assert(1u32 <= k_hdr && k_hdr <= 6u32 && knz_u64 < (1u64 << k_hdr) ==> knz_u64 < 64u64)
                by (bit_vector);
        }
        let k_nz: u32 = knz_u64 as u32;
        if k_nz >= eff_w {
            return Err(LpcodecError::InvalidHeader("k_nz out of range"));
        }
        read_sparse_dither_resids_exec(reader, fg_valid, &nz_mask, k_nz, eff_w, n)
    } else if rmode == 2 {
        let use_rice = reader.read_bit()?;
        let eff_w = read_dither_eff_w(reader)?;
        let k_hdr = k_hdr_bits_rev0(eff_w);
        let ghost p0 = reader.pos() as int;
        let kd_u64 = reader.read_bits(k_hdr)?;
        proof {
            lemma_wbits_bound(bb, p0, k_hdr as nat);
            lemma_pow2_eq_u64_shift(k_hdr);
            assert(1u32 <= k_hdr && k_hdr <= 6u32 && kd_u64 < (1u64 << k_hdr) ==> kd_u64 < 64u64)
                by (bit_vector);
        }
        let k_dense: u32 = kd_u64 as u32;
        if k_dense >= eff_w {
            return Err(LpcodecError::InvalidHeader("k_dense out of range"));
        }
        read_dense_dither_resids_exec(reader, fg_valid, use_rice, k_dense, eff_w, n)
    } else if rmode == 3 {
        let eff_w = read_dither_eff_w(reader)?;
        let k_hdr = k_hdr_bits_rev0(eff_w);
        let ghost p_ax = reader.pos() as int;
        let ax_u64 = reader.read_bits(4)?;
        proof {
            lemma_wbits_bound(bb, p_ax, 4);
            lemma_pow2_eq_u64_shift(4);
            assert((1u64 << 4u32) == 16u64) by (bit_vector);
        }
        let ax: usize = ax_u64 as usize;
        if ax >= m || eff_shape[ax] < 2 || eff_shape[ax] > 256 {
            return Err(LpcodecError::InvalidHeader("invalid per-slice k axis"));
        }
        let c_len = eff_shape[ax];
        let inner = strides[ax];
        let is_r = reader.read_bit()?;
        let dk_w: u32 = k_hdr + 1;
        let ghost p_k0 = reader.pos() as int;
        let k0_u64 = reader.read_bits(k_hdr)?;
        proof {
            lemma_wbits_bound(bb, p_k0, k_hdr as nat);
            lemma_pow2_eq_u64_shift(k_hdr);
            assert(1u32 <= k_hdr && k_hdr <= 6u32 && k0_u64 < (1u64 << k_hdr) ==> k0_u64 < 64u64)
                by (bit_vector);
        }
        let k0: u32 = k0_u64 as u32;
        if k0 >= eff_w {
            return Err(LpcodecError::InvalidHeader("per-slice k0 out of range"));
        }
        let ks = read_perslice_ks_exec(reader, c_len, k0, dk_w, eff_w)?;
        read_perslice_dither_resids_exec(reader, fg_valid, &ks, inner, c_len, is_r, eff_w, n)
    } else {
        Ok(make_zero_i64_vec_dither(n))
    }
}

#[verifier::opaque]
pub open spec fn reconstruct_dither_nonpipe_loop_spec(
    res_vec: Seq<i64>,
    u_q8_perm: Seq<i64>,
    fg_valid: Seq<bool>,
    eff_shape: Seq<usize>,
    strides: Seq<usize>,
    scale: Rev0DitherScaleSpec,
    dc: DitherDcSpec,
    preds: Seq<DitherAxisPred>,
    a1s: Seq<i32>,
    idx: nat,
    n: usize,
    m: usize,
    coord: Seq<usize>,
    stages: Seq<i64>,
    q_vals: Seq<i64>,
) -> Seq<i64>
    decreases (n as nat) - idx,
{
    if idx >= n as nat {
        q_vals
    } else if !fg_valid[idx as int] {
        let next_coord = advance_dither_coord_spec(eff_shape, coord, m);
        reconstruct_dither_nonpipe_loop_spec(
            res_vec,
            u_q8_perm,
            fg_valid,
            eff_shape,
            strides,
            scale,
            dc,
            preds,
            a1s,
            idx + 1,
            n,
            m,
            next_coord,
            stages,
            q_vals,
        )
    } else {
        let sp_pair = eval_dither_stage_preds_spec(
            eff_shape,
            strides,
            preds,
            a1s,
            coord,
            fg_valid,
            stages,
            idx as usize,
            n,
            m,
        );
        let sp = sp_pair.0;
        let y_hat_q8 = sp_pair.1;
        let elem_dc = eval_dither_elem_dc_spec(dc, strides, eff_shape, idx as usize);
        let pred_tup = eval_scale_predict_q_rev0_spec(
            scale,
            idx as int,
            y_hat_q8,
            u_q8_perm[idx as int],
            elem_dc,
        );
        let q_hat = pred_tup.0;
        let qi = wrapping_add_i64_spec(q_hat, res_vec[idx as int]);
        let next_qv = q_vals.update(idx as int, qi);
        let cur_r = eval_scale_recon_y_q8_rev0_spec(
            scale,
            idx as int,
            qi,
            u_q8_perm[idx as int],
            elem_dc,
        );
        let next_stages = update_dither_stages_spec(
            strides,
            preds,
            coord,
            fg_valid,
            sp,
            stages,
            cur_r,
            idx as usize,
            n,
            m,
        );
        let next_coord = advance_dither_coord_spec(eff_shape, coord, m);
        reconstruct_dither_nonpipe_loop_spec(
            res_vec,
            u_q8_perm,
            fg_valid,
            eff_shape,
            strides,
            scale,
            dc,
            preds,
            a1s,
            idx + 1,
            n,
            m,
            next_coord,
            next_stages,
            next_qv,
        )
    }
}

#[verifier::opaque]
pub open spec fn reconstruct_dither_nonpipe_rev0_spec(
    res_vec: Seq<i64>,
    u_q8_perm: Seq<i64>,
    fg_valid: Seq<bool>,
    eff_shape: Seq<usize>,
    strides: Seq<usize>,
    scale: Rev0DitherScaleSpec,
    dc: DitherDcSpec,
    preds: Seq<DitherAxisPred>,
    a1s: Seq<i32>,
) -> Seq<i64> {
    let n = u_q8_perm.len() as usize;
    let m = eff_shape.len() as usize;
    reconstruct_dither_nonpipe_loop_spec(
        res_vec,
        u_q8_perm,
        fg_valid,
        eff_shape,
        strides,
        scale,
        dc,
        preds,
        a1s,
        0,
        n,
        m,
        Seq::new(m as nat, |_i: int| 0usize),
        Seq::new((n as nat) * (m as nat), |_i: int| 0i64),
        Seq::new(n as nat, |_i: int| 0i64),
    )
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(120))]
fn reconstruct_dither_nonpipe_uniform_row_exec(
    res_vec: Vec<i64>,
    u_q8_perm: &[i16],
    fg_valid: &[bool],
    eff_shape: &[usize],
    strides: &[usize],
    dc: &DitherDcRev0,
    preds: &[DitherAxisPred],
    a1s: &[i32],
) -> (qv: Vec<i64>)
    requires
        res_vec@.len() == u_q8_perm@.len(),
        u_q8_perm@.len() == fg_valid@.len(),
        forall|k: int| 0 <= k < fg_valid@.len() ==> #[trigger] fg_valid@[k],
        eff_shape@.len() == strides@.len(),
        preds@.len() == eff_shape@.len(),
        a1s@.len() == eff_shape@.len(),
        1 <= eff_shape@.len() <= 15,
        u_q8_perm@.len() <= (usize::MAX / 32),
        dc.wf(eff_shape@),
        eff_shape@[eff_shape@.len() - 1] >= 1,
        strides@[eff_shape@.len() - 1] == 1,
        (u_q8_perm@.len() as nat) % (eff_shape@[eff_shape@.len() - 1] as nat) == 0,
        forall|a: int| 0 <= a < eff_shape@.len() - 1 ==>
            (#[trigger] strides@[a] as nat) % (eff_shape@[eff_shape@.len() - 1] as nat) == 0,
        forall|a: int| 0 <= a < strides@.len() ==> 1 <= (#[trigger] strides@[a] as nat) <= u_q8_perm@.len() + 1,
        forall|k: int| 0 <= k < a1s@.len() ==> -15 <= #[trigger] a1s@[k] <= 16,
        forall|k: int| 0 <= k < preds@.len() ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
    ensures
        qv@.len() == u_q8_perm@.len(),
        qv@ == reconstruct_dither_nonpipe_rev0_spec(
            res_vec@,
            u_q8_i16_to_i64_seq(u_q8_perm@),
            fg_valid@,
            eff_shape@,
            strides@,
            Rev0DitherScaleSpec::Uniform,
            dc.spec_view(),
            preds@,
            a1s@,
        ),
{
    proof { reveal(reconstruct_dither_nonpipe_rev0_spec); }
    let n = u_q8_perm.len();
    let m = eff_shape.len();
    let outer_m = m - 1;
    let row_len = eff_shape[outer_m];
    let ghost all_true = Seq::new(n as nat, |_k: int| true);
    proof {
        assert(fg_valid@ =~= all_true);
        assert((n as nat) * (m as nat) <= usize::MAX as nat) by (nonlinear_arith)
            requires n <= (usize::MAX / 32), m <= 15;
    }
    if n == 0 {
        proof { reveal_with_fuel(reconstruct_dither_nonpipe_loop_spec, 1); }
        return make_zero_i64_vec_dither(0);
    }
    proof {
        assert(row_len <= n) by {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n as int, row_len as int);
            assert((n as int) / (row_len as int) >= 1) by (nonlinear_arith)
                requires (n as int) == (row_len as int) * ((n as int) / (row_len as int)), n >= 1, row_len >= 1;
            assert((n as int) >= (row_len as int)) by (nonlinear_arith)
                requires (n as int) == (row_len as int) * ((n as int) / (row_len as int)), (n as int) / (row_len as int) >= 1, row_len >= 1;
        };
        assert((outer_m as nat) * (row_len as nat) <= usize::MAX as nat) by (nonlinear_arith)
            requires outer_m < 15, row_len <= n, n <= usize::MAX / 32;
    }
    let ghost orig_res = res_vec@;
    let mut q_vals = res_vec;
    let ghost mut ghost_q: Seq<i64> = Seq::new(n as nat, |_k: int| 0i64);
    let mut wf = DitherWavefront::new(eff_shape, strides, preds, n, m);
    let mut flat_stages: Ghost<Seq<i64>> = Ghost(Seq::new((n as nat) * (m as nat), |_i: int| 0i64));
    let mut coord = make_zero_usize_vec_dither(m);
    let mut row_outer_sp = make_zero_i64_vec_dither(outer_m * row_len);
    let mut row_outer_sum = make_zero_i64_vec_dither(row_len);
    let mut row_cur_r = make_zero_i64_vec_dither(row_len);

    let last_pred = preds[outer_m];
    let last_a1 = a1s[outer_m];
    let last_mode_tag: u8 = match last_pred {
        DitherAxisPred::Zero => 0u8,
        DitherAxisPred::Ema(_) => 1u8,
        DitherAxisPred::Ar2(_) => 2u8,
    };
    let (last_c1, last_c2): (i32, i32) = match last_pred {
        DitherAxisPred::Ar2(c_ar) => (c_ar.c1, c_ar.c2),
        _ => (0i32, 0i32),
    };
    let last_m_sh: u8 = match last_pred {
        DitherAxisPred::Ema(m_sh) => m_sh,
        _ => 1u8,
    };

    let mut row_base: usize = 0;
    while row_base < n
        invariant
            0 <= row_base <= n,
            (row_base as nat) % (row_len as nat) == 0,
            1 <= row_len <= n,
            (n as nat) % (row_len as nat) == 0,
            n == u_q8_perm@.len(),
            n <= (usize::MAX / 32),
            m == eff_shape@.len(),
            1 <= m <= 15,
            outer_m + 1 == m,
            row_len == eff_shape@[outer_m as int],
            strides@[outer_m as int] == 1,
            dc.wf(eff_shape@),
            res_vec@.len() == n,
            fg_valid@ == all_true,
            all_true == Seq::new(n as nat, |_k: int| true),
            strides@.len() == m,
            preds@.len() == m,
            a1s@.len() == m,
            q_vals@.len() == n,
            coord@.len() == m,
            coord@[outer_m as int] == 0,
            row_outer_sp@.len() == (outer_m as nat) * (row_len as nat),
            row_outer_sum@.len() == row_len,
            row_cur_r@.len() == row_len,
            flat_stages@.len() == (n as nat) * (m as nat),
            wf.wf_outer_meta(eff_shape@, strides@, preds@, outer_m, row_base as nat),
            wf.matches_outer_stages(flat_stages@, row_base as nat, n, outer_m),
            last_pred == preds@[outer_m as int],
            last_a1 == a1s@[outer_m as int],
            last_mode_tag == match last_pred {
                DitherAxisPred::Zero => 0u8,
                DitherAxisPred::Ema(_) => 1u8,
                DitherAxisPred::Ar2(_) => 2u8,
            },
            match last_pred {
                DitherAxisPred::Ar2(c_ar) => last_c1 == c_ar.c1 && last_c2 == c_ar.c2,
                _ => true,
            },
            match last_pred {
                DitherAxisPred::Ema(m_sh) => last_m_sh == m_sh,
                _ => true,
            },
            forall|a: int| 0 <= a < outer_m ==>
                (#[trigger] strides@[a] as nat) % (row_len as nat) == 0,
            forall|a: int| 0 <= a < m ==> 1 <= (#[trigger] strides@[a] as nat) <= (n as nat) + 1,
            forall|k: int| 0 <= k < m ==> -15 <= #[trigger] a1s@[k] <= 16,
            forall|k: int| 0 <= k < m ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
            orig_res == res_vec@,
            ghost_q.len() == n,
            forall|k: int| 0 <= k < row_base ==> q_vals@[k] == ghost_q[k],
            forall|k: int| row_base <= k < n ==> q_vals@[k] == orig_res[k],
            reconstruct_dither_nonpipe_rev0_spec(
                orig_res, u_q8_i16_to_i64_seq(u_q8_perm@), fg_valid@, eff_shape@, strides@,
                Rev0DitherScaleSpec::Uniform, dc.spec_view(), preds@, a1s@,
            ) == reconstruct_dither_nonpipe_loop_spec(
                orig_res, u_q8_i16_to_i64_seq(u_q8_perm@), fg_valid@, eff_shape@, strides@,
                Rev0DitherScaleSpec::Uniform, dc.spec_view(), preds@, a1s@,
                row_base as nat, n, m, coord@, flat_stages@, ghost_q,
            ),
        decreases n - row_base,
    {
        proof {
            assert(row_base + row_len <= n) by {
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(row_base as int, row_len as int);
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n as int, row_len as int);
                let qb = (row_base as int) / (row_len as int);
                let qn = (n as int) / (row_len as int);
                assert(qb < qn) by (nonlinear_arith)
                    requires (row_base as int) == (row_len as int) * qb,
                             (n as int) == (row_len as int) * qn,
                             row_base < n, row_len >= 1;
                assert((row_base as int) + (row_len as int) <= (n as int)) by (nonlinear_arith)
                    requires (row_base as int) == (row_len as int) * qb,
                             (n as int) == (row_len as int) * qn,
                             qb + 1 <= qn, row_len >= 1;
            };
        }
        let ghost row_start_stages = flat_stages@;
        let row_safe = wf.eval_outer_row_exec(
            eff_shape, strides, preds, a1s, &coord,
            row_base, row_len, outer_m, n,
            &mut row_outer_sum, &mut row_outer_sp,
            Ghost(row_start_stages),
        );
        let mut last_s1: i64 = 0;
        let mut last_s2: i64 = 0;
        let mut c: usize = 0;
        proof {
            assert(coord@.update(outer_m as int, 0usize) =~= coord@);
            assert(row_outer_sp@.len() <= usize::MAX as nat) by (nonlinear_arith)
                requires row_outer_sp@.len() == (outer_m as nat) * (row_len as nat),
                         outer_m < 15, row_len <= n, n <= usize::MAX / 32;
        }
        while c < row_len
            invariant
                0 <= c <= row_len,
                1 <= row_len <= n,
                row_base + row_len <= n,
                (row_base as nat) % (row_len as nat) == 0,
                n == u_q8_perm@.len(),
                n <= (usize::MAX / 32),
                m == eff_shape@.len(),
                1 <= m <= 15,
                outer_m + 1 == m,
                row_len == eff_shape@[outer_m as int],
                strides@[outer_m as int] == 1,
                dc.wf(eff_shape@),
                res_vec@.len() == n,
                orig_res == res_vec@,
                ghost_q.len() == n,
                forall|k: int| 0 <= k < row_base + c ==> q_vals@[k] == ghost_q[k],
                forall|k: int| row_base + c <= k < n ==> q_vals@[k] == orig_res[k],
                fg_valid@ == all_true,
                all_true == Seq::new(n as nat, |_k: int| true),
                strides@.len() == m,
                preds@.len() == m,
                a1s@.len() == m,
                q_vals@.len() == n,
                coord@.len() == m,
                coord@[outer_m as int] == 0,
                row_outer_sp@.len() == (outer_m as nat) * (row_len as nat),
                row_outer_sp@.len() <= usize::MAX as nat,
                row_outer_sum@.len() == row_len,
                row_cur_r@.len() == row_len,
                flat_stages@.len() == (n as nat) * (m as nat),
                row_start_stages.len() == (n as nat) * (m as nat),
                last_pred == preds@[outer_m as int],
                last_a1 == a1s@[outer_m as int],
                last_mode_tag == match last_pred {
                    DitherAxisPred::Zero => 0u8,
                    DitherAxisPred::Ema(_) => 1u8,
                    DitherAxisPred::Ar2(_) => 2u8,
                },
                match last_pred {
                    DitherAxisPred::Ar2(c_ar) => last_c1 == c_ar.c1 && last_c2 == c_ar.c2,
                    _ => true,
                },
                match last_pred {
                    DitherAxisPred::Ema(m_sh) => last_m_sh == m_sh,
                    _ => true,
                },
                forall|a: int| 0 <= a < outer_m ==>
                    (#[trigger] strides@[a] as nat) % (row_len as nat) == 0,
                forall|a: int| 0 <= a < m ==> 1 <= (#[trigger] strides@[a] as nat) <= (n as nat) + 1,
                forall|k: int| 0 <= k < m ==> -15 <= #[trigger] a1s@[k] <= 16,
                forall|k: int| 0 <= k < m ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
                c >= 1 ==> last_s1 == flat_stages@[(outer_m as int) * (n as int) + (row_base + c - 1) as int],
                c >= 2 ==> last_s2 == flat_stages@[(outer_m as int) * (n as int) + (row_base + c - 2) as int],
                forall|k: int, t: int| 0 <= k < outer_m && 0 <= t < row_base ==>
                    #[trigger] flat_stages@[k * (n as int) + t] == row_start_stages[k * (n as int) + t],
                forall|k: int, cc: int| 0 <= k < outer_m && 0 <= cc < c ==> ({
                    let cur_k = sat_sub_chain_spec(row_cur_r@[cc], row_outer_sp@, row_len as int, k, cc);
                    let sp_k = row_outer_sp@[k * (row_len as int) + cc];
                    let st_k = strides@[k];
                    let stored = match preds@[k] {
                        DitherAxisPred::Ema(m_sh) =>
                            if coord@[k] >= 1 && row_base + cc >= st_k {
                                ema_round_step_sat64_spec(sp_k, cur_k, m_sh)
                            } else { cur_k },
                        _ => cur_k,
                    };
                    #[trigger] flat_stages@[k * (n as int) + (row_base as int) + cc] == stored
                }),
                forall|cc: int| 0 <= cc < row_len ==>
                    #[trigger] row_outer_sum@[cc] == sum_outer_sp_spec(row_outer_sp@, row_len as int, outer_m as int, cc),
                row_safe ==> (forall|k: int, cc: int|
                    0 <= k < outer_m && 0 <= cc < row_len ==> (
                        -0x000F_FFFF_FFFF_FFFFi64 <= #[trigger] row_outer_sp@[k * (row_len as int) + cc]
                        && row_outer_sp@[k * (row_len as int) + cc] <= 0x000F_FFFF_FFFF_FFFFi64
                    )),
                forall|cc: int| 0 <= cc < row_len ==> ({
                    let sp_c = Seq::new(outer_m as nat, |a: int| row_outer_sp@[a * (row_len as int) + cc]);
                    let coord_cc = coord@.update(outer_m as int, cc as usize);
                    eval_dither_stage_preds_loop_spec(
                        eff_shape@, strides@, preds@, a1s@, coord_cc, all_true,
                        row_start_stages, (row_base + cc) as usize, n, outer_m,
                        0, Seq::empty(), 0i64,
                    ) == (sp_c, #[trigger] row_outer_sum@[cc])
                }),
                c < row_len ==> reconstruct_dither_nonpipe_rev0_spec(
                    orig_res, u_q8_i16_to_i64_seq(u_q8_perm@), fg_valid@, eff_shape@, strides@,
                    Rev0DitherScaleSpec::Uniform, dc.spec_view(), preds@, a1s@,
                ) == reconstruct_dither_nonpipe_loop_spec(
                    orig_res, u_q8_i16_to_i64_seq(u_q8_perm@), fg_valid@, eff_shape@, strides@,
                    Rev0DitherScaleSpec::Uniform, dc.spec_view(), preds@, a1s@,
                    (row_base + c) as nat, n, m, coord@.update(outer_m as int, c), flat_stages@, ghost_q,
                ),
                c == row_len ==> reconstruct_dither_nonpipe_rev0_spec(
                    orig_res, u_q8_i16_to_i64_seq(u_q8_perm@), fg_valid@, eff_shape@, strides@,
                    Rev0DitherScaleSpec::Uniform, dc.spec_view(), preds@, a1s@,
                ) == reconstruct_dither_nonpipe_loop_spec(
                    orig_res, u_q8_i16_to_i64_seq(u_q8_perm@), fg_valid@, eff_shape@, strides@,
                    Rev0DitherScaleSpec::Uniform, dc.spec_view(), preds@, a1s@,
                    (row_base + row_len) as nat, n, m,
                    advance_dither_coord_spec(eff_shape@, coord@.update(outer_m as int, (row_len - 1) as usize), m),
                    flat_stages@, ghost_q,
                ),
            decreases row_len - c,
        {
            let idx = row_base + c;
            let p_last: i64 = if last_mode_tag == 0 {
                0i64
            } else if last_mode_tag == 1 {
                if c >= 1 { last_s1 } else { 0i64 }
            } else if c >= 2 {
                if last_c1 == 0 && last_c2 == 0 {
                    0i64
                } else {
                    eval_q4_pair_sat64(last_s1, last_s2, last_c1, last_c2)
                }
            } else if c >= 1 {
                if last_a1 == 0 {
                    0i64
                } else {
                    eval_q4_1lag_sat64(last_s1, last_a1)
                }
            } else {
                0i64
            };
            let outer_sum_c = row_outer_sum[c];
            let y_hat_q8 = sat_add_i64(outer_sum_c, p_last);
            let u_q8_i = u_q8_perm[idx] as i64;
            let (q_hat, _dist, _fn_b) = uniform_q8_predict_q(y_hat_q8, u_q8_i);
            let ghost coord_c = coord@.update(outer_m as int, c);
            let ghost sp_outer = Seq::new(outer_m as nat, |a: int| row_outer_sp@[a * (row_len as int) + (c as int)]);
            let ghost sp_full = sp_outer.push(p_last);
            proof {
                reveal_with_fuel(reconstruct_dither_nonpipe_loop_spec, 1);
                reveal(eval_dither_stage_preds_spec);
                reveal(eval_scale_predict_q_rev0_spec);
                reveal(eval_scale_recon_y_q8_rev0_spec);
                lemma_eval_outer_preds_frame(
                    eff_shape@, strides@, preds@, a1s@, coord_c, all_true,
                    row_start_stages, flat_stages@, row_base, row_len, c, n, outer_m,
                    0, Seq::empty(), 0i64, sp_outer, outer_sum_c,
                );
                reveal_with_fuel(eval_dither_stage_preds_loop_spec, 2);
                if c >= 1 {
                    assert(idx >= 1 && all_true[(idx - 1) as int]);
                }
                if c >= 2 {
                    assert(idx >= 2 && all_true[(idx - 2) as int]);
                }
                assert(eval_dither_axis_pred_spec(
                    eff_shape@, strides@, preds@, a1s@, coord_c, all_true, flat_stages@, outer_m, idx, n,
                ) == p_last);
                assert(eval_dither_stage_preds_spec(
                    eff_shape@, strides@, preds@, a1s@, coord_c, all_true, flat_stages@, idx, n, m,
                ) == (sp_full, y_hat_q8));
            }
            let qi = wrapping_add_i64_exec(q_hat, q_vals[idx]);
            q_vals.set(idx, qi);
            proof { ghost_q = ghost_q.update(idx as int, qi); }
            let cur_r = sat_sub_i64(sat_mul_256_i64(qi), u_q8_i);
            row_cur_r.set(c, cur_r);
            let last_in = eval_last_in_row_exec(
                cur_r, outer_sum_c, &row_outer_sp, row_len, outer_m, c, row_safe,
            );
            let stored_last = if last_mode_tag == 1 && c >= 1 {
                ema_round_step_sat64(p_last, last_in, last_m_sh)
            } else {
                last_in
            };
            last_s2 = last_s1;
            last_s1 = stored_last;
            let ghost next_stages = update_dither_stages_spec(
                strides@, preds@, coord_c, all_true, sp_full, flat_stages@, cur_r, idx, n, m,
            );
            proof {
                reveal(update_dither_stages_spec);
                lemma_update_row_elem_props(
                    strides@, preds@, coord_c, all_true, sp_full, row_outer_sp@,
                    flat_stages@, cur_r, row_base, row_len, c, n, outer_m, 0,
                );
                assert forall|k: int, cc: int| 0 <= k < outer_m && 0 <= cc < (c + 1) as int implies ({
                    let cur_k = sat_sub_chain_spec(row_cur_r@[cc], row_outer_sp@, row_len as int, k, cc);
                    let sp_k = row_outer_sp@[k * (row_len as int) + cc];
                    let st_k = strides@[k];
                    let stored = match preds@[k] {
                        DitherAxisPred::Ema(m_sh) =>
                            if coord@[k] >= 1 && row_base + cc >= st_k {
                                ema_round_step_sat64_spec(sp_k, cur_k, m_sh)
                            } else { cur_k },
                        _ => cur_k,
                    };
                    #[trigger] next_stages[k * (n as int) + (row_base as int) + cc] == stored
                }) by {
                    let t_cc: int = (row_base as int) + cc;
                    assert(k * (n as int) + (row_base as int) + cc == k * (n as int) + t_cc);
                    if cc < c as int {
                        assert(t_cc != idx as int);
                        assert(next_stages[k * (n as int) + t_cc] == flat_stages@[k * (n as int) + t_cc]);
                    } else {
                        assert(cc == c as int && t_cc == idx as int);
                        assert(coord_c[k] == coord@[k]);
                        assert(row_cur_r@[cc] == cur_r);
                    }
                };
                if c + 1 < row_len {
                    reveal(advance_dither_coord_spec);
                    reveal_with_fuel(advance_dither_coord_loop_spec, 1);
                    assert(advance_dither_coord_spec(eff_shape@, coord_c, m)
                        =~= coord@.update(outer_m as int, (c + 1) as usize));
                } else {
                    assert(c + 1 == row_len);
                    assert(coord_c =~= coord@.update(outer_m as int, (row_len - 1) as usize));
                }
            }
            flat_stages = Ghost(next_stages);
            c += 1;
        }
        wf.update_outer_row_exec(
            eff_shape, strides, preds, &coord, &mut row_cur_r, &row_outer_sp,
            row_base, row_len, outer_m, n, Ghost(flat_stages@),
        );
        let ghost pre_coord = coord@;
        coord.set(outer_m, row_len - 1);
        advance_dither_coord_exec(eff_shape, &mut coord, m);
        proof {
            reveal(advance_dither_coord_spec);
            reveal_with_fuel(advance_dither_coord_loop_spec, 1);
            let c_end = pre_coord.update(outer_m as int, (row_len - 1) as usize);
            assert(c_end.update(outer_m as int, 0usize) =~= pre_coord);
            assert(coord@ == advance_dither_coord_loop_spec(eff_shape@, pre_coord, outer_m as nat));
            lemma_advance_coord_loop_frame(eff_shape@, pre_coord, outer_m as nat, outer_m as int);
            assert(coord@[outer_m as int] == 0usize);
            assert(coord@.update(outer_m as int, 0usize) =~= coord@);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(row_base as int, row_len as int);
            let qb = (row_base as int) / (row_len as int);
            assert((row_base as int) + (row_len as int) == (qb + 1) * (row_len as int) + 0) by (nonlinear_arith)
                requires (row_base as int) == (row_len as int) * qb;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                (row_base as int) + (row_len as int), row_len as int, qb + 1, 0,
            );
        }
        row_base += row_len;
    }
    proof {
        reveal_with_fuel(reconstruct_dither_nonpipe_loop_spec, 1);
        assert(q_vals@ =~= ghost_q);
    }
    q_vals
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
fn reconstruct_dither_nonpipe_rev0_exec<'a>(
    res_vec: Vec<i64>,
    u_q8_perm: &[i16],
    fg_valid: &[bool],
    eff_shape: &[usize],
    strides: &[usize],
    scale: Rev0DitherScale<'a>,
    dc: &DitherDcRev0,
    preds: &[DitherAxisPred],
    a1s: &[i32],
) -> (qv: Vec<i64>)
    requires
        res_vec@.len() == u_q8_perm@.len(),
        u_q8_perm@.len() == fg_valid@.len(),
        eff_shape@.len() == strides@.len(),
        preds@.len() == eff_shape@.len(),
        a1s@.len() == eff_shape@.len(),
        eff_shape@.len() <= 15,
        u_q8_perm@.len() <= (usize::MAX / 32),
        scale.wf(u_q8_perm@.len()),
        dc.wf(eff_shape@),
        forall|a: int| 0 <= a < strides@.len() ==> 1 <= (#[trigger] strides@[a] as nat) <= u_q8_perm@.len() + 1,
        forall|k: int| 0 <= k < a1s@.len() ==> -15 <= #[trigger] a1s@[k] <= 16,
        forall|k: int| 0 <= k < preds@.len() ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
    ensures
        qv@.len() == u_q8_perm@.len(),
        qv@ == reconstruct_dither_nonpipe_rev0_spec(
            res_vec@,
            u_q8_i16_to_i64_seq(u_q8_perm@),
            fg_valid@,
            eff_shape@,
            strides@,
            scale.spec_view(),
            dc.spec_view(),
            preds@,
            a1s@,
        ),
{
    proof { reveal(reconstruct_dither_nonpipe_rev0_spec); }
    let n = u_q8_perm.len();
    let m = eff_shape.len();
    proof {
        assert((n as nat) * (m as nat) <= usize::MAX as nat) by (nonlinear_arith)
            requires n <= (usize::MAX / 32), m <= 15;
    }
    let mut all_valid = true;
    let mut vi: usize = 0;
    while vi < n && all_valid
        invariant
            0 <= vi <= n,
            fg_valid@.len() == n,
            all_valid ==> forall|k: int| 0 <= k < vi ==> #[trigger] fg_valid@[k],
        decreases n - vi,
    {
        if !fg_valid[vi] {
            all_valid = false;
        }
        vi += 1;
    }
    if can_use_row_uniform_fast_exec(eff_shape, strides, n, all_valid, scale) {
        return reconstruct_dither_nonpipe_uniform_row_exec(
            res_vec, u_q8_perm, fg_valid, eff_shape, strides, dc, preds, a1s,
        );
    }
    let ghost orig_res = res_vec@;
    let mut q_vals = res_vec;
    let ghost mut ghost_q: Seq<i64> = Seq::new(n as nat, |_k: int| 0i64);
    let mut wf = DitherWavefront::new(eff_shape, strides, preds, n, m);
    let mut flat_stages: Ghost<Seq<i64>> = Ghost(Seq::new((n as nat) * (m as nat), |_i: int| 0i64));
    let mut coord = make_zero_usize_vec_dither(m);
    let mut stage_preds = make_zero_i64_vec_dither(m);

    let mut idx: usize = 0;
    while idx < n
        invariant
            all_valid ==> forall|k: int| 0 <= k < n ==> #[trigger] fg_valid@[k],
            0 <= idx <= n,
            n == u_q8_perm@.len(),
            n <= (usize::MAX / 32),
            m == eff_shape@.len(),
            m <= 15,
            scale.wf(n as nat),
            dc.wf(eff_shape@),
            res_vec@.len() == n,
            orig_res == res_vec@,
            ghost_q.len() == n,
            forall|k: int| 0 <= k < idx ==> q_vals@[k] == ghost_q[k],
            forall|k: int| idx <= k < n ==> ghost_q[k] == 0i64,
            forall|k: int| idx <= k < n ==> q_vals@[k] == orig_res[k],
            fg_valid@.len() == n,
            strides@.len() == m,
            preds@.len() == m,
            a1s@.len() == m,
            q_vals@.len() == n,
            coord@.len() == m,
            stage_preds@.len() == m,
            flat_stages@.len() == (n as nat) * (m as nat),
            wf.wf_meta(eff_shape@, strides@, preds@, m, idx as nat),
            wf.matches_stages(flat_stages@, fg_valid@, idx as nat, n, m),
            forall|a: int| 0 <= a < m ==> 1 <= (#[trigger] strides@[a] as nat) <= (n as nat) + 1,
            forall|k: int| 0 <= k < m ==> -15 <= #[trigger] a1s@[k] <= 16,
            forall|k: int| 0 <= k < m ==> dither_axis_pred_wf_spec(#[trigger] preds@[k]),
            reconstruct_dither_nonpipe_rev0_spec(
                orig_res,
                u_q8_i16_to_i64_seq(u_q8_perm@),
                fg_valid@,
                eff_shape@,
                strides@,
                scale.spec_view(),
                dc.spec_view(),
                preds@,
                a1s@,
            ) == reconstruct_dither_nonpipe_loop_spec(
                orig_res,
                u_q8_i16_to_i64_seq(u_q8_perm@),
                fg_valid@,
                eff_shape@,
                strides@,
                scale.spec_view(),
                dc.spec_view(),
                preds@,
                a1s@,
                idx as nat,
                n,
                m,
                coord@,
                flat_stages@,
                ghost_q,
            ),
        decreases n - idx,
    {
        proof { reveal(reconstruct_dither_nonpipe_loop_spec); }
        if all_valid || fg_valid[idx] {
            let y_hat_q8 = wf.eval_preds(
                eff_shape,
                strides,
                preds,
                a1s,
                &coord,
                fg_valid,
                &mut stage_preds,
                idx,
                n,
                m,
                all_valid,
                flat_stages,
            );
            let elem_dc = match scale {
                Rev0DitherScale::Uniform => 0i64,
                _ => eval_dither_elem_dc_exec(dc, strides, eff_shape, idx),
            };
            proof {
                if matches!(scale, Rev0DitherScale::Uniform) {
                    reveal(eval_scale_predict_q_rev0_spec);
                    reveal(eval_scale_recon_y_q8_rev0_spec);
                }
            }
            let (q_hat, _, _) =
                eval_scale_predict_q_rev0(scale, idx, n, y_hat_q8, u_q8_perm[idx] as i64, elem_dc);
            let qi = wrapping_add_i64_exec(q_hat, q_vals[idx]);
            q_vals.set(idx, qi);
            proof { ghost_q = ghost_q.update(idx as int, qi); }
            let cur_r = eval_scale_recon_y_q8_rev0(scale, idx, n, qi, u_q8_perm[idx] as i64, elem_dc);
            flat_stages = wf.update_stages(
                eff_shape,
                strides,
                preds,
                &coord,
                fg_valid,
                &stage_preds,
                cur_r,
                idx,
                n,
                m,
                all_valid,
                flat_stages,
            );
        } else {
            q_vals.set(idx, 0i64);
            wf.advance_pos_only(eff_shape, strides, preds, fg_valid, idx, n, m, flat_stages);
        }
        advance_dither_coord_exec(eff_shape, &mut coord, m);
        idx += 1;
    }
    proof {
        reveal(reconstruct_dither_nonpipe_loop_spec);
        assert(q_vals@ =~= ghost_q);
    }
    q_vals
}

#[verifier::opaque]
pub open spec fn add_dither_uniform_dc_rev0_spec(
    q_vals: Seq<i64>,
    fg_valid: Seq<bool>,
    eff_shape: Seq<usize>,
    strides: Seq<usize>,
    dc: DitherDcSpec,
    is_uniform_scale: bool,
) -> Seq<i64> {
    Seq::new(q_vals.len(), |i: int| {
        if !is_uniform_scale || !fg_valid[i] {
            q_vals[i]
        } else if dc.is_perslice {
            let c: usize =
                (((i as usize) / strides[dc.dc_axis as int]) % eff_shape[dc.dc_axis as int]) as usize;
            wrapping_add_i64_spec(q_vals[i], dc.dc_slices[c as int])
        } else if dc.scalar_dc != 0 {
            wrapping_add_i64_spec(q_vals[i], dc.scalar_dc)
        } else {
            q_vals[i]
        }
    })
}

fn add_dither_uniform_dc_rev0_exec(
    q_vals: &mut Vec<i64>,
    fg_valid: &[bool],
    eff_shape: &[usize],
    strides: &[usize],
    dc: &DitherDcRev0,
    is_uniform_scale: bool,
)
    requires
        old(q_vals)@.len() == fg_valid@.len(),
        eff_shape@.len() == strides@.len(),
        dc.wf(eff_shape@),
        forall|a: int| 0 <= a < strides@.len() ==> #[trigger] strides@[a] >= 1,
    ensures
        final(q_vals)@.len() == old(q_vals)@.len(),
        final(q_vals)@
            == add_dither_uniform_dc_rev0_spec(
                old(q_vals)@,
                fg_valid@,
                eff_shape@,
                strides@,
                dc.spec_view(),
                is_uniform_scale,
            ),
{
    proof { reveal(add_dither_uniform_dc_rev0_spec); }
    let ghost orig_q = old(q_vals)@;
    let ghost target = add_dither_uniform_dc_rev0_spec(
        orig_q,
        fg_valid@,
        eff_shape@,
        strides@,
        dc.spec_view(),
        is_uniform_scale,
    );
    let n = q_vals.len();
    if is_uniform_scale && dc.is_perslice {
        let c_len = eff_shape[dc.dc_axis];
        let inner = strides[dc.dc_axis];
        let mut i: usize = 0;
        while i < n
            invariant
                0 <= i <= n,
                n == orig_q.len(),
                fg_valid@.len() == n,
                q_vals@.len() == n,
                target.len() == n,
                2 <= c_len <= 256,
                inner >= 1,
                c_len == eff_shape@[dc.dc_axis as int],
                inner == strides@[dc.dc_axis as int],
                dc.dc_slices@.len() == c_len,
                is_uniform_scale && dc.is_perslice,
                target
                    == add_dither_uniform_dc_rev0_spec(
                        orig_q,
                        fg_valid@,
                        eff_shape@,
                        strides@,
                        dc.spec_view(),
                        is_uniform_scale,
                    ),
                forall|k: int| 0 <= k < i ==> #[trigger] q_vals@[k] == target[k],
                forall|k: int| i <= k < n ==> #[trigger] q_vals@[k] == orig_q[k],
            decreases n - i,
        {
            proof { reveal(add_dither_uniform_dc_rev0_spec); }
            if fg_valid[i] {
                let c = (i / inner) % c_len;
                let v = wrapping_add_i64_exec(q_vals[i], dc.dc_slices[c]);
                q_vals.set(i, v);
            }
            i += 1;
        }
    } else if is_uniform_scale && dc.scalar_dc != 0 {
        let sdc = dc.scalar_dc;
        let mut i: usize = 0;
        while i < n
            invariant
                0 <= i <= n,
                n == orig_q.len(),
                fg_valid@.len() == n,
                q_vals@.len() == n,
                target.len() == n,
                is_uniform_scale && !dc.is_perslice && sdc == dc.scalar_dc && sdc != 0,
                target
                    == add_dither_uniform_dc_rev0_spec(
                        orig_q,
                        fg_valid@,
                        eff_shape@,
                        strides@,
                        dc.spec_view(),
                        is_uniform_scale,
                    ),
                forall|k: int| 0 <= k < i ==> #[trigger] q_vals@[k] == target[k],
                forall|k: int| i <= k < n ==> #[trigger] q_vals@[k] == orig_q[k],
            decreases n - i,
        {
            proof { reveal(add_dither_uniform_dc_rev0_spec); }
            if fg_valid[i] {
                let v = wrapping_add_i64_exec(q_vals[i], sdc);
                q_vals.set(i, v);
            }
            i += 1;
        }
    }
    proof { assert(q_vals@ =~= target); }
}

/// Pure mathematical specification of `decode_dither_cond_rev0` on bit sequence `bb` at bit
/// offset `pos`, returning `Some((q_vals, end_pos))` iff valid and `None` iff malformed.
#[verifier::opaque]
pub open spec fn decode_dither_cond_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    u_q8_perm: Seq<i64>,
    fg_valid: Seq<bool>,
    eff_shape: Seq<usize>,
    strides: Seq<usize>,
    scale: Rev0DitherScaleSpec,
) -> Option<(Seq<i64>, int)> {
    let n = u_q8_perm.len() as usize;
    match decode_dither_dc_rev0_spec(bb, pos, eff_shape, n) {
        None => None,
        Some((dc, p1)) => match decode_dither_preds_rev0_spec(bb, p1, eff_shape) {
            None => None,
            Some((preds, a1s, p2)) => {
                let can_ps_rmode = can_dither_perslice_rev0_spec(eff_shape, n, 16);
                match decode_dither_rmode_rev0_spec(bb, p2, can_ps_rmode) {
                    None => None,
                    Some((rmode, p3)) => {
                        let qv_opt: Option<(Seq<i64>, int)> = if rmode == 4 {
                            decode_dither_pipe_rev0_spec(
                                bb, p3, u_q8_perm, fg_valid, eff_shape, strides, scale, dc, preds,
                                a1s,
                            )
                        } else {
                            match decode_dither_nonpipe_resids_rev0_spec(
                                bb, p3, rmode, fg_valid, eff_shape, strides,
                            ) {
                                None => None,
                                Some((res_vec, p4)) => {
                                    let qv = reconstruct_dither_nonpipe_rev0_spec(
                                        res_vec, u_q8_perm, fg_valid, eff_shape, strides, scale, dc,
                                        preds, a1s,
                                    );
                                    Some((qv, p4))
                                }
                            }
                        };
                        match qv_opt {
                            None => None,
                            Some((qv0, p_end)) => {
                                let is_uniform_scale = match scale {
                                    Rev0DitherScaleSpec::Uniform => true,
                                    _ => false,
                                };
                                let qv_final = add_dither_uniform_dc_rev0_spec(
                                    qv0,
                                    fg_valid,
                                    eff_shape,
                                    strides,
                                    dc,
                                    is_uniform_scale,
                                );
                                Some((qv_final, p_end))
                            }
                        }
                    }
                }
            }
        },
    }
}

/// Verified header + residual reader for `decode_dither_cond_payload` (`UniformQ8`),
/// proved sound and complete (`Ok <=> Some`, `Err <=> None`) against `decode_dither_cond_rev0_spec`.
#[cfg_attr(verus_only, verifier::rlimit(40))]
pub(crate) fn decode_dither_cond_uniform_rev0(
    reader: &mut BitReader<'_>,
    u_q8_perm: &[i16],
    fg_valid: &[bool],
    eff_shape: &[usize],
    strides: &[usize],
) -> (res: Result<Vec<i64>, LpcodecError>)
    requires
        old(reader).wf(),
        u_q8_perm@.len() == fg_valid@.len(),
        eff_shape@.len() == strides@.len(),
        eff_shape@.len() <= 15,
        u_q8_perm@.len() <= (usize::MAX / 32),
        forall|a: int| 0 <= a < strides@.len() ==> 1 <= (#[trigger] strides@[a] as nat) <= u_q8_perm@.len() + 1,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(qv) => {
                qv@.len() == u_q8_perm@.len()
                && decode_dither_cond_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    u_q8_i16_to_i64_seq(u_q8_perm@),
                    fg_valid@,
                    eff_shape@,
                    strides@,
                    Rev0DitherScaleSpec::Uniform,
                ) == Some((qv@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_dither_cond_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    u_q8_i16_to_i64_seq(u_q8_perm@),
                    fg_valid@,
                    eff_shape@,
                    strides@,
                    Rev0DitherScaleSpec::Uniform,
                ).is_none()
            }
        },
{
    decode_dither_cond_rev0(
        reader,
        u_q8_perm,
        fg_valid,
        eff_shape,
        strides,
        Rev0DitherScale::Uniform,
    )
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn decode_dither_cond_rev0<'a>(
    reader: &mut BitReader<'_>,
    u_q8_perm: &[i16],
    fg_valid: &[bool],
    eff_shape: &[usize],
    strides: &[usize],
    scale: Rev0DitherScale<'a>,
) -> (res: Result<Vec<i64>, LpcodecError>)
    requires
        old(reader).wf(),
        u_q8_perm@.len() == fg_valid@.len(),
        eff_shape@.len() == strides@.len(),
        eff_shape@.len() <= 15,
        u_q8_perm@.len() <= (usize::MAX / 32),
        scale.wf(u_q8_perm@.len()),
        forall|a: int| 0 <= a < strides@.len() ==> 1 <= (#[trigger] strides@[a] as nat) <= u_q8_perm@.len() + 1,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(qv) => {
                qv@.len() == u_q8_perm@.len()
                && decode_dither_cond_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    u_q8_i16_to_i64_seq(u_q8_perm@),
                    fg_valid@,
                    eff_shape@,
                    strides@,
                    scale.spec_view(),
                ) == Some((qv@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_dither_cond_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    u_q8_i16_to_i64_seq(u_q8_perm@),
                    fg_valid@,
                    eff_shape@,
                    strides@,
                    scale.spec_view(),
                ).is_none()
            }
        },
{
    proof { reveal(decode_dither_cond_rev0_spec); }
    let n = u_q8_perm.len();
    let dc = read_dither_dc_rev0_exec(reader, eff_shape, n)?;
    let preds_pair = read_dither_preds_rev0_exec(reader, eff_shape)?;
    let preds = preds_pair.0;
    let a1s = preds_pair.1;
    let can_ps_rmode = can_dither_perslice_rev0(eff_shape, n, 16);
    let decoded_rmode = read_dither_rmode_rev0_exec(reader, can_ps_rmode)?;
    let mut q_vals = if decoded_rmode == 4 {
        decode_dither_pipe_rev0_exec(
            reader, u_q8_perm, fg_valid, eff_shape, strides, scale, &dc, &preds, &a1s,
        )?
    } else {
        let res_vec = read_dither_nonpipe_resids_rev0_exec(
            reader,
            decoded_rmode,
            fg_valid,
            eff_shape,
            strides,
        )?;
        reconstruct_dither_nonpipe_rev0_exec(
            res_vec, u_q8_perm, fg_valid, eff_shape, strides, scale, &dc, &preds, &a1s,
        )
    };
    let is_uniform_scale = match scale {
        Rev0DitherScale::Uniform => true,
        _ => false,
    };
    add_dither_uniform_dc_rev0_exec(
        &mut q_vals,
        fg_valid,
        eff_shape,
        strides,
        &dc,
        is_uniform_scale,
    );
    Ok(q_vals)
}

} // verus!
