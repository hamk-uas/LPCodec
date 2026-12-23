//! Deductively verified Revision-0 (`b"LPCodec2"`) chunk-global lossy lattice & step-map module
//! (`ChunkLossySpec`) in Verus:
//! - `AxisKnotMode` (`Broadcast`, `ExactSlice`, `SmoothM8`, `SmoothM16`) & knot grid geometry;
//! - Strictly monotonic FPU-free `float_q4_sbits` and `int_q4_step` evaluators;
//! - Overflow-free, bounds-checked $C^0$ multilinear `eval_smooth_knot_level_at` (`acc <= 255 << total_shift`);
//! - Pure integer specification and biconditional `BitReader` parser for all 8 `ChunkLossySpec` wire tags.

use crate::bitstream::{BitReader, BitWriter};
#[cfg(verus_only)]
use crate::bitstream::{
    bits_of, bytes_bits, lemma_bytes_bits, lemma_pow2_eq_u64_shift, lemma_wbits_bound, wbits,
};
use crate::error::LpcodecError;
use crate::rev0_prim::Rev0Dtype;
use crate::subexp::{
    read_signed_subexp, read_unsigned_subexp, write_signed_subexp, write_unsigned_subexp,
};
#[cfg(verus_only)]
use crate::subexp::{decode_signed_subexp_spec, decode_unsigned_subexp_spec, in_signed_width};
use vstd::prelude::*;

verus! {

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisKnotMode {
    Broadcast,
    ExactSlice,
    SmoothM8,
    SmoothM16,
}

impl AxisKnotMode {
    pub open spec fn to_u64_spec(self) -> u64 {
        match self {
            Self::Broadcast => 0,
            Self::ExactSlice => 1,
            Self::SmoothM8 => 2,
            Self::SmoothM16 => 3,
        }
    }

    pub open spec fn from_u64_spec(v: u64) -> Option<Self> {
        if v == 0 {
            Some(Self::Broadcast)
        } else if v == 1 {
            Some(Self::ExactSlice)
        } else if v == 2 {
            Some(Self::SmoothM8)
        } else if v == 3 {
            Some(Self::SmoothM16)
        } else {
            None
        }
    }

    #[inline]
    pub(crate) const fn to_u64(self) -> (v: u64)
        ensures
            v == self.to_u64_spec(),
            v < 4,
    {
        match self {
            Self::Broadcast => 0,
            Self::ExactSlice => 1,
            Self::SmoothM8 => 2,
            Self::SmoothM16 => 3,
        }
    }

    #[inline]
    pub(crate) const fn from_u64(v: u64) -> (res: Option<Self>)
        ensures
            res == Self::from_u64_spec(v),
    {
        if v == 0 {
            Some(Self::Broadcast)
        } else if v == 1 {
            Some(Self::ExactSlice)
        } else if v == 2 {
            Some(Self::SmoothM8)
        } else if v == 3 {
            Some(Self::SmoothM16)
        } else {
            None
        }
    }

    pub open spec fn knot_len_spec(self, dim_len: usize) -> usize {
        match self {
            Self::Broadcast => 1,
            Self::ExactSlice => {
                if dim_len == 0 {
                    1
                } else {
                    dim_len
                }
            }
            Self::SmoothM8 => {
                if dim_len <= 1 {
                    1
                } else {
                    (((dim_len - 1) / 8) + 2) as usize
                }
            }
            Self::SmoothM16 => {
                if dim_len <= 1 {
                    1
                } else {
                    (((dim_len - 1) / 16) + 2) as usize
                }
            }
        }
    }

    #[inline]
    pub(crate) const fn knot_len(self, dim_len: usize) -> (kl: usize)
        requires
            dim_len <= u32::MAX as usize,
        ensures
            kl == self.knot_len_spec(dim_len),
            1 <= kl <= (u32::MAX as usize) + 2,
    {
        match self {
            Self::Broadcast => 1,
            Self::ExactSlice => {
                if dim_len == 0 {
                    1
                } else {
                    dim_len
                }
            }
            Self::SmoothM8 => {
                if dim_len <= 1 {
                    1
                } else {
                    ((dim_len - 1) / 8) + 2
                }
            }
            Self::SmoothM16 => {
                if dim_len <= 1 {
                    1
                } else {
                    ((dim_len - 1) / 16) + 2
                }
            }
        }
    }
}

pub open spec fn float_mantissa_bits_spec(dt: Rev0Dtype) -> u32 {
    match dt {
        Rev0Dtype::F16 => 10,
        Rev0Dtype::BF16 => 7,
        Rev0Dtype::F32 => 23,
        Rev0Dtype::F64 => 52,
        _ => 0,
    }
}

pub open spec fn float_exp_bits_spec(dt: Rev0Dtype) -> u32 {
    match dt {
        Rev0Dtype::F16 => 5,
        Rev0Dtype::BF16 | Rev0Dtype::F32 => 8,
        Rev0Dtype::F64 => 11,
        _ => 0,
    }
}

#[inline]
pub(crate) const fn float_mantissa_bits(dt: Rev0Dtype) -> (m: u32)
    ensures
        m == float_mantissa_bits_spec(dt),
        dt.is_float_spec() ==> (m == 7 || m == 10 || m == 23 || m == 52),
{
    match dt {
        Rev0Dtype::F16 => 10,
        Rev0Dtype::BF16 => 7,
        Rev0Dtype::F32 => 23,
        Rev0Dtype::F64 => 52,
        _ => 0,
    }
}

#[inline]
pub(crate) const fn float_exp_bits(dt: Rev0Dtype) -> (eb: u32)
    ensures
        eb == float_exp_bits_spec(dt),
        dt.is_float_spec() ==> (eb == 5 || eb == 8 || eb == 11),
{
    match dt {
        Rev0Dtype::F16 => 5,
        Rev0Dtype::BF16 | Rev0Dtype::F32 => 8,
        Rev0Dtype::F64 => 11,
        _ => 0,
    }
}

pub open spec fn valid_float_scale_bits_spec(dt: Rev0Dtype, sbits: u64) -> bool {
    let m = float_mantissa_bits_spec(dt);
    let eb = float_exp_bits_spec(dt);
    let bw = dt.bit_width_spec();
    let exp_mask: u64 = ((1u64 << eb) - 1) as u64;
    let sign_bit: u64 = 1u64 << ((bw - 1) as u32);
    let exp: u64 = (sbits >> m) & exp_mask;
    dt.is_float_spec()
        && (sbits & dt.width_mask_spec()) == sbits
        && (sbits & sign_bit) == 0
        && 1 <= exp
        && exp < exp_mask
}

#[inline]
pub(crate) fn validate_float_scale_bits(
    dt: Rev0Dtype,
    sbits: u64,
) -> (res: Result<(), LpcodecError>)
    requires
        dt.is_float_spec(),
        (sbits & dt.width_mask_spec()) == sbits,
    ensures
        res.is_ok() <==> valid_float_scale_bits_spec(dt, sbits),
{
    let m = float_mantissa_bits(dt);
    let eb = float_exp_bits(dt);
    let bw = dt.bit_width();
    proof {
        assert((eb == 5u32 || eb == 8u32 || eb == 11u32) ==> (1u64 << eb) >= 32u64) by (bit_vector);
        assert((bw == 16u32 || bw == 32u32 || bw == 64u32) ==> sub(bw, 1u32) <= 63u32) by (bit_vector);
    }
    let exp_mask: u64 = (1u64 << eb) - 1;
    let sign_bit: u64 = 1u64 << (bw - 1);
    let exp: u64 = (sbits >> m) & exp_mask;
    if (sbits & sign_bit) != 0 || exp == 0 || exp >= exp_mask {
        return Err(LpcodecError::InvalidHeader("invalid float scale_sub_bits"));
    }
    Ok(())
}

/// Strictly monotonic FPU-free `1/16`-octave (`Q4`) float sub-step bit pattern.
pub open spec fn float_q4_sbits_spec(dt: Rev0Dtype, base_sbits: u64, level: u8) -> u64 {
    let m = float_mantissa_bits_spec(dt);
    let eb = float_exp_bits_spec(dt);
    let exp_mask: u64 = ((1u64 << eb) - 1) as u64;
    let max_normal: u64 = ((((exp_mask - 2) as u64) << m) | (((1u64 << m) - 1) as u64)) as u64;
    let shifted: u64 = (level as u64) << ((m - 4) as u32);
    let sum: u128 = ((base_sbits as int) + (shifted as int)) as u128;
    if sum > max_normal as u128 {
        max_normal
    } else {
        sum as u64
    }
}

#[inline]
pub(crate) fn float_q4_sbits(dt: Rev0Dtype, base_sbits: u64, level: u8) -> (res: u64)
    requires
        dt.is_float_spec(),
    ensures
        res == float_q4_sbits_spec(dt, base_sbits, level),
{
    let m = float_mantissa_bits(dt);
    let eb = float_exp_bits(dt);
    proof {
        assert(
            ((eb == 5u32 && m == 10u32)
                || (eb == 8u32 && m == 7u32)
                || (eb == 8u32 && m == 23u32)
                || (eb == 11u32 && m == 52u32))
            ==> (
                (1u64 << eb) >= 32u64
                && (1u64 << m) >= 128u64
                && sub(m, 4u32) <= 48u32
                && (((level as u64) << sub(m, 4u32)) <= (255u64 << 48u32))
            )
        ) by (bit_vector);
    }
    let exp_mask: u64 = (1u64 << eb) - 1;
    let max_normal: u64 = ((exp_mask - 2) << m) | ((1u64 << m) - 1);
    let sh: u32 = m - 4;
    let shifted: u64 = (level as u64) << sh;
    let sum: u128 = (base_sbits as u128) + (shifted as u128);
    if sum > max_normal as u128 {
        max_normal
    } else {
        sum as u64
    }
}

/// Strictly monotonic FPU-free integer odd step `2 * h(L) + 1` (`1` when `level == 0`).
pub open spec fn int_q4_step_spec(dt: Rev0Dtype, base_half: u64, level: u8) -> u64 {
    if level == 0 {
        1u64
    } else {
        let wm = dt.width_mask_spec();
        let raw_mh: u64 = wm / 2;
        let max_h: u128 = (if raw_mh < 1 { 1u64 } else { raw_mh }) as u128;
        let h128: u128 = if base_half <= 1 {
            if level < 32 {
                if (level as u128) > max_h { max_h } else { level as u128 }
            } else {
                let u: u32 = (level - 16) as u32;
                let k: u32 = ((u >> 4u32) - 1) as u32;
                let r: u128 = (u & 15u32) as u128;
                let cand: u128 = (((16 + (r as int)) as u128) << ((k + 1) as u32));
                if cand > max_h { max_h } else { cand }
            }
        } else {
            let u: u32 = (level - 1) as u32;
            let k: u32 = u >> 4u32;
            let r: u128 = (u & 15u32) as u128;
            let prod: u128 = ((base_half as int) * (16 + (r as int))) as u128;
            let cand: u128 = (prod << k) >> 4u32;
            if cand > max_h { max_h } else { cand }
        };
        let h: u64 = h128 as u64;
        if h == 0 {
            1u64
        } else {
            let cand_s: u128 = (2 * (h as int) + 1) as u128;
            if cand_s > wm as u128 {
                wm
            } else {
                cand_s as u64
            }
        }
    }
}

#[inline]
pub(crate) fn int_q4_step(dt: Rev0Dtype, base_half: u64, level: u8) -> (res: u64)
    requires
        dt.is_canonical_spec(),
    ensures
        res == int_q4_step_spec(dt, base_half, level),
        res >= 1,
        res <= dt.width_mask_spec(),
{
    if level == 0 {
        proof {
            let w = dt.bit_width_spec();
            if w < 64 {
                assert(1u32 <= w && w <= 63u32 ==> sub(1u64 << w, 1u64) >= 1u64) by (bit_vector);
            }
        }
        return 1;
    }
    let wm = dt.width_mask();
    proof {
        let w = dt.bit_width_spec();
        if w < 64 {
            assert(1u32 <= w && w <= 63u32 ==> sub(1u64 << w, 1u64) >= 1u64) by (bit_vector);
        }
    }
    let raw_mh: u64 = wm / 2;
    let max_h: u128 = (if raw_mh < 1 { 1 } else { raw_mh }) as u128;
    let h128: u128 = if base_half <= 1 {
        if level < 32 {
            let lv = level as u128;
            if lv > max_h { max_h } else { lv }
        } else {
            let u: u32 = (level - 16) as u32;
            proof {
                assert(32u8 <= level ==> 16u32 <= ((sub(level, 16u8)) as u32)
                    && (((sub(level, 16u8)) as u32) >> 4u32) >= 1u32
                    && (((sub(level, 16u8)) as u32) >> 4u32) <= 14u32
                    && (((sub(level, 16u8)) as u32) & 15u32) <= 15u32)
                    by (bit_vector);
            }
            let k: u32 = (u >> 4) - 1;
            let r: u128 = (u & 15) as u128;
            let base_r: u128 = 16 + r;
            let sh: u32 = k + 1;
            proof {
                assert(16u128 <= base_r && base_r <= 31u128 && 1u32 <= sh && sh <= 14u32
                    ==> (base_r << sh) <= 0x10_0000u128)
                    by (bit_vector);
            }
            let cand: u128 = base_r << sh;
            if cand > max_h { max_h } else { cand }
        }
    } else {
        let u: u32 = (level - 1) as u32;
        proof {
            assert(1u8 <= level ==> (((sub(level, 1u8)) as u32) >> 4u32) <= 15u32
                && (((sub(level, 1u8)) as u32) & 15u32) <= 15u32)
                by (bit_vector);
        }
        let k: u32 = u >> 4;
        let r: u128 = (u & 15) as u128;
        let factor: u128 = 16 + r;
        proof {
            assert((base_half as u128) * factor <= (u64::MAX as u128) * 31u128
                && ((base_half as u128) * factor) as int == (base_half as int) * (factor as int))
                by (nonlinear_arith)
                requires 0 <= base_half <= u64::MAX, 16u128 <= factor <= 31u128;
        }
        let prod: u128 = (base_half as u128) * factor;
        proof {
            assert(prod <= (u64::MAX as u128) * 31u128 && k <= 15u32
                ==> (prod << k) <= u128::MAX)
                by (bit_vector);
        }
        let cand: u128 = (prod << k) >> 4;
        if cand > max_h { max_h } else { cand }
    };
    let h: u64 = h128 as u64;
    if h == 0 {
        1
    } else {
        let cand_s: u128 = 2u128 * (h as u128) + 1u128;
        if cand_s > wm as u128 {
            wm
        } else {
            cand_s as u64
        }
    }
}

// =========================================================================
// Recursive $C^0$ multilinear `SmoothKnot` evaluator (`acc >> total_shift`)
// =========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InterpAxisTerm {
    pub stride: usize,
    pub w0: u32,
    pub w1: u32,
    pub shift: u32,
}

impl InterpAxisTerm {
    pub open spec fn wf(self) -> bool {
        (self.shift == 3 && self.w0 + self.w1 == 8)
            || (self.shift == 4 && self.w0 + self.w1 == 16)
    }
}

pub open spec fn sum_interp_max_offset_spec(terms: Seq<InterpAxisTerm>, k: nat) -> nat
    decreases k,
{
    if k == 0 {
        0nat
    } else {
        sum_interp_max_offset_spec(terms, (k - 1) as nat) + (terms[(k - 1) as int].stride as nat)
    }
}

pub open spec fn sum_interp_shift_spec(terms: Seq<InterpAxisTerm>, k: nat) -> u32
    decreases k,
{
    if k == 0 {
        0u32
    } else {
        (sum_interp_shift_spec(terms, (k - 1) as nat) + terms[(k - 1) as int].shift) as u32
    }
}

pub open spec fn eval_knot_sum_rec_spec(
    knots: Seq<u8>,
    terms: Seq<InterpAxisTerm>,
    k: nat,
    base_idx: nat,
) -> nat
    decreases k,
{
    if k == 0 {
        knots[base_idx as int] as nat
    } else {
        let t = terms[(k - 1) as int];
        let s0 = eval_knot_sum_rec_spec(knots, terms, (k - 1) as nat, base_idx);
        let s1 = eval_knot_sum_rec_spec(knots, terms, (k - 1) as nat, base_idx + (t.stride as nat));
        (t.w0 as nat) * s0 + (t.w1 as nat) * s1
    }
}

fn eval_knot_sum_rec(
    knots: &[u8],
    terms: &[InterpAxisTerm],
    k: usize,
    base_idx: usize,
) -> (acc: u64)
    requires
        k <= terms@.len(),
        k <= 12,
        forall|i: int| 0 <= i < k ==> (#[trigger] terms@[i]).wf(),
        (base_idx as nat) + sum_interp_max_offset_spec(terms@, k as nat) < knots@.len(),
    ensures
        acc as nat == eval_knot_sum_rec_spec(knots@, terms@, k as nat, base_idx as nat),
        sum_interp_shift_spec(terms@, k as nat) <= 4 * (k as u32),
        (acc as nat) <= 255nat * (1u64 << sum_interp_shift_spec(terms@, k as nat)) as nat,
    decreases k,
{
    if k == 0 {
        let v = knots[base_idx] as u64;
        proof {
            assert((1u64 << 0u32) == 1u64) by (bit_vector);
        }
        v
    } else {
        let t = terms[k - 1];
        let s0 = eval_knot_sum_rec(knots, terms, k - 1, base_idx);
        let klen: usize = knots.len();
        proof {
            assert(sum_interp_max_offset_spec(terms@, k as nat)
                == sum_interp_max_offset_spec(terms@, (k - 1) as nat) + (t.stride as nat));
            assert((base_idx as nat) + (t.stride as nat) < klen as nat);
        }
        let s1 = eval_knot_sum_rec(knots, terms, k - 1, base_idx + t.stride);
        let t_sh: u32 = t.shift;
        let ghost prev_sh = sum_interp_shift_spec(terms@, (k - 1) as nat);
        let ghost cur_sh = sum_interp_shift_spec(terms@, k as nat);
        proof {
            assert(prev_sh <= 44u32);
            assert(t_sh == 3u32 || t_sh == 4u32);
            lemma_pow2_eq_u64_shift(prev_sh);
            lemma_pow2_eq_u64_shift(cur_sh);
            lemma_pow2_eq_u64_shift(t_sh);
            vstd::arithmetic::power2::lemma_pow2_adds(prev_sh as nat, t_sh as nat);
            assert(t_sh == 3u32 ==> (1u64 << t_sh) == 8u64) by (bit_vector);
            assert(t_sh == 4u32 ==> (1u64 << t_sh) == 16u64) by (bit_vector);
            assert(prev_sh <= 44u32 ==> (1u64 << prev_sh) <= (1u64 << 44u32)) by (bit_vector);
            assert((1u64 << 44u32) == 0x0000_1000_0000_0000u64) by (bit_vector);
            let p2_prev: nat = (1u64 << prev_sh) as nat;
            let p2_cur: nat = (1u64 << cur_sh) as nat;
            let wsum: nat = (t.w0 as nat) + (t.w1 as nat);
            assert(wsum == (1u64 << t_sh) as nat);
            assert(p2_cur == p2_prev * wsum);
            assert(
                (t.w0 as nat) * (s0 as nat) + (t.w1 as nat) * (s1 as nat) <= 255nat * p2_cur
                    && 255nat * p2_cur <= 255nat * (0x0001_0000_0000_0000nat)
            ) by (nonlinear_arith)
                requires
                    (s0 as nat) <= 255nat * p2_prev,
                    (s1 as nat) <= 255nat * p2_prev,
                    (t.w0 as nat) + (t.w1 as nat) == wsum,
                    p2_cur == p2_prev * wsum,
                    p2_prev <= 0x0000_1000_0000_0000nat,
                    wsum <= 16nat;
        }
        (t.w0 as u64) * s0 + (t.w1 as u64) * s1
    }
}

/// Evaluate the $C^0$ multilinear `SmoothKnot` level (`0..=255`) at `base_idx` + `terms`.
#[inline]
pub(crate) fn eval_knot_terms_level(
    knots: &[u8],
    terms: &[InterpAxisTerm],
    base_idx: usize,
    total_shift: u32,
) -> (lv: u8)
    requires
        terms@.len() <= 12,
        forall|i: int| 0 <= i < terms@.len() ==> (#[trigger] terms@[i]).wf(),
        total_shift == sum_interp_shift_spec(terms@, terms@.len()),
        (base_idx as nat) + sum_interp_max_offset_spec(terms@, terms@.len()) < knots@.len(),
    ensures
        lv as nat == (eval_knot_sum_rec_spec(knots@, terms@, terms@.len(), base_idx as nat))
            / ((1u64 << total_shift) as nat),
{
    let acc = eval_knot_sum_rec(knots, terms, terms.len(), base_idx);
    let shifted: u64 = acc >> total_shift;
    proof {
        assert(total_shift <= 48u32);
        assert((1u64 << 48u32) == 0x0001_0000_0000_0000u64) by (bit_vector);
        assert(total_shift <= 48u32 ==> (1u64 << total_shift) <= 0x0001_0000_0000_0000u64)
            by (bit_vector);
        assert((acc as nat) <= 255nat * ((1u64 << total_shift) as nat));
        let p2: u64 = 1u64 << total_shift;
        assert(255nat * (p2 as nat) <= 255nat * 0x0001_0000_0000_0000nat) by (nonlinear_arith)
            requires p2 <= 0x0001_0000_0000_0000u64;
        let bound_u64: u64 = (255nat * (p2 as nat)) as u64;
        assert((bound_u64 as nat) == 255nat * (p2 as nat)) by (nonlinear_arith)
            requires p2 <= 0x0001_0000_0000_0000u64, bound_u64 == ((255nat * (p2 as nat)) as u64);
        assert(acc <= bound_u64);
        assert(mul(255u64, p2) == bound_u64) by (bit_vector)
            requires p2 <= 0x0001_0000_0000_0000u64, bound_u64 == ((255 * (p2 as int)) as u64);
        assert(
            total_shift <= 48u32
                && p2 == (1u64 << total_shift)
                && acc <= mul(255u64, p2)
                && shifted == (acc >> total_shift)
            ==> (
                p2 >= 1u64
                && shifted <= 255u64
                && shifted == acc / p2
            )
        ) by (bit_vector);
    }
    shifted as u8
}

// =========================================================================
// `ChunkLossySpec` parsed header representation & verified `BitReader` parser
// =========================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rev0LossySpec {
    IntUniform {
        step: u64,
    },
    FloatAbsUniform {
        scale_sub_bits: u64,
        b_bits: u32,
    },
    FloatRel {
        keepbits: u32,
        unsigned_zero: bool,
    },
    FloatShotCompand {
        scale_sub_bits: u64,
        b_bits: u32,
        keepbits: u32,
        q_knee: u64,
    },
    ExactSlicesInt {
        axis: usize,
        steps: Vec<u64>,
    },
    ExactSlicesFloat {
        axis: usize,
        scales: Vec<Option<(u64, u32)>>,
    },
    SmoothKnotInt {
        axis_modes: Vec<AxisKnotMode>,
        knot_shape: Vec<usize>,
        knots: Vec<u8>,
        base_half: u64,
    },
    SmoothKnotFloat {
        axis_modes: Vec<AxisKnotMode>,
        knot_shape: Vec<usize>,
        knots: Vec<u8>,
        base_sbits: u64,
        b_bits: u32,
    },
}

pub enum Rev0LossySpecView {
    IntUniform {
        step: u64,
    },
    FloatAbsUniform {
        scale_sub_bits: u64,
        b_bits: u32,
    },
    FloatRel {
        keepbits: u32,
        unsigned_zero: bool,
    },
    FloatShotCompand {
        scale_sub_bits: u64,
        b_bits: u32,
        keepbits: u32,
        q_knee: u64,
    },
    ExactSlicesInt {
        axis: usize,
        steps: Seq<u64>,
    },
    ExactSlicesFloat {
        axis: usize,
        scales: Seq<Option<(u64, u32)>>,
    },
    SmoothKnotInt {
        axis_modes: Seq<AxisKnotMode>,
        knot_shape: Seq<usize>,
        knots: Seq<u8>,
        base_half: u64,
    },
    SmoothKnotFloat {
        axis_modes: Seq<AxisKnotMode>,
        knot_shape: Seq<usize>,
        knots: Seq<u8>,
        base_sbits: u64,
        b_bits: u32,
    },
}

impl Rev0LossySpec {
    pub open spec fn spec_view(&self) -> Rev0LossySpecView {
        match self {
            Self::IntUniform { step } => Rev0LossySpecView::IntUniform { step: *step },
            Self::FloatAbsUniform {
                scale_sub_bits,
                b_bits,
            } => Rev0LossySpecView::FloatAbsUniform {
                scale_sub_bits: *scale_sub_bits,
                b_bits: *b_bits,
            },
            Self::FloatRel {
                keepbits,
                unsigned_zero,
            } => Rev0LossySpecView::FloatRel {
                keepbits: *keepbits,
                unsigned_zero: *unsigned_zero,
            },
            Self::FloatShotCompand {
                scale_sub_bits,
                b_bits,
                keepbits,
                q_knee,
            } => Rev0LossySpecView::FloatShotCompand {
                scale_sub_bits: *scale_sub_bits,
                b_bits: *b_bits,
                keepbits: *keepbits,
                q_knee: *q_knee,
            },
            Self::ExactSlicesInt { axis, steps } => Rev0LossySpecView::ExactSlicesInt {
                axis: *axis,
                steps: steps@,
            },
            Self::ExactSlicesFloat { axis, scales } => Rev0LossySpecView::ExactSlicesFloat {
                axis: *axis,
                scales: scales@,
            },
            Self::SmoothKnotInt {
                axis_modes,
                knot_shape,
                knots,
                base_half,
            } => Rev0LossySpecView::SmoothKnotInt {
                axis_modes: axis_modes@,
                knot_shape: knot_shape@,
                knots: knots@,
                base_half: *base_half,
            },
            Self::SmoothKnotFloat {
                axis_modes,
                knot_shape,
                knots,
                base_sbits,
                b_bits,
            } => Rev0LossySpecView::SmoothKnotFloat {
                axis_modes: axis_modes@,
                knot_shape: knot_shape@,
                knots: knots@,
                base_sbits: *base_sbits,
                b_bits: *b_bits,
            },
        }
    }
}

pub open spec fn k_half_to_step_rev0_spec(dt: Rev0Dtype, kh: u64) -> Option<u64> {
    let wm = dt.width_mask_spec();
    if kh == 0 {
        Some(1u64)
    } else if kh > (u64::MAX - 1) / 2 {
        None
    } else {
        let st: u64 = (2 * kh + 1) as u64;
        Some(if st > wm { wm } else { st })
    }
}

#[inline]
fn k_half_to_step_rev0(dt: Rev0Dtype, kh: u64) -> (res: Result<u64, LpcodecError>)
    requires
        dt.is_canonical_spec(),
    ensures
        match k_half_to_step_rev0_spec(dt, kh) {
            Some(st) => res == Ok(st) && st >= 1 && st <= dt.width_mask_spec(),
            None => res.is_err(),
        },
{
    let wm = dt.width_mask();
    proof {
        let w = dt.bit_width_spec();
        if w < 64 {
            assert(1u32 <= w && w <= 63u32 ==> sub(1u64 << w, 1u64) >= 1u64) by (bit_vector);
        }
    }
    if kh == 0 {
        return Ok(1);
    }
    if kh > (u64::MAX - 1) / 2 {
        return Err(LpcodecError::InvalidHeader("slice odd step overflow"));
    }
    let st: u64 = 2 * kh + 1;
    Ok(if st > wm { wm } else { st })
}

#[inline]
fn read_u32_nbits(reader: &mut BitReader<'_>, nbits: u32) -> (res: Result<u32, LpcodecError>)
    requires
        old(reader).wf(),
        1 <= nbits <= 16,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(v) => {
                old(reader).pos() + nbits <= 8 * old(reader).data_spec().len()
                && final(reader).pos() == old(reader).pos() + nbits
                && v as nat == wbits(bytes_bits(old(reader).data_spec()), old(reader).pos() as int, nbits as nat)
                && v < (1u32 << nbits)
            }
            Err(_) => old(reader).pos() + nbits > 8 * old(reader).data_spec().len(),
        },
{
    let ghost p0 = reader.pos() as int;
    let raw = reader.read_bits(nbits)?;
    proof {
        lemma_bytes_bits(old(reader).data_spec());
        lemma_wbits_bound(bytes_bits(old(reader).data_spec()), p0, nbits as nat);
        lemma_pow2_eq_u64_shift(nbits);
        assert(1u32 <= nbits && nbits <= 16u32 && raw < (1u64 << nbits)
            ==> raw <= 65535u64 && ((raw as u32) < (1u32 << nbits)) && ((raw as u32) as nat == raw as nat))
            by (bit_vector);
    }
    Ok(raw as u32)
}

#[verifier::opaque]
pub open spec fn decode_exact_slices_int_loop_spec(
    bb: Seq<nat>,
    pos: int,
    dt: Rev0Dtype,
    idx: nat,
    c_len: usize,
    prev: i64,
    acc: Seq<u64>,
) -> Option<(Seq<u64>, int)>
    decreases (c_len as nat) - idx,
{
    if idx >= (c_len as nat) {
        Some((acc, pos))
    } else if pos < 0 || pos + 1 > bb.len() {
        None
    } else {
        let changed = bb[pos] != 0;
        let kh_opt: Option<(i64, int)> = if !changed {
            Some((prev, pos + 1))
        } else {
            match decode_signed_subexp_spec(bb, pos + 1, 2, 64) {
                None => None,
                Some((d, p2)) => {
                    let sum: int = (prev as int) + (d as int);
                    if sum < (i64::MIN as int) || sum > (i64::MAX as int) {
                        None
                    } else {
                        Some((sum as i64, p2))
                    }
                }
            }
        };
        match kh_opt {
            None => None,
            Some((kh, p_next)) => {
                if kh < 0 {
                    None
                } else {
                    match k_half_to_step_rev0_spec(dt, kh as u64) {
                        None => None,
                        Some(st) => decode_exact_slices_int_loop_spec(
                            bb,
                            p_next,
                            dt,
                            idx + 1,
                            c_len,
                            kh,
                            acc.push(st),
                        ),
                    }
                }
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_exact_slices_float_loop_spec(
    bb: Seq<nat>,
    pos: int,
    dt: Rev0Dtype,
    all_some: bool,
    uniform_b: bool,
    common_b: u32,
    idx: nat,
    c_len: usize,
    prev_sb: Option<u64>,
    acc: Seq<Option<(u64, u32)>>,
) -> Option<(Seq<Option<(u64, u32)>>, int)>
    decreases (c_len as nat) - idx,
{
    if idx >= (c_len as nat) {
        Some((acc, pos))
    } else {
        let pres_opt: Option<(bool, int)> = if all_some {
            Some((true, pos))
        } else if pos < 0 || pos + 1 > bb.len() {
            None
        } else {
            Some((bb[pos] != 0, pos + 1))
        };
        match pres_opt {
            None => None,
            Some((false, p1)) => decode_exact_slices_float_loop_spec(
                bb,
                p1,
                dt,
                all_some,
                uniform_b,
                common_b,
                idx + 1,
                c_len,
                prev_sb,
                acc.push(None),
            ),
            Some((true, p1)) => {
                let bw = dt.bit_width_spec() as nat;
                let wm = dt.width_mask_spec();
                let sb_opt: Option<(u64, int)> = match prev_sb {
                    None => {
                        if p1 < 0 || p1 + (bw as int) > bb.len() {
                            None
                        } else {
                            let r = wbits(bb, p1, bw) as u64;
                            Some((r & wm, p1 + (bw as int)))
                        }
                    }
                    Some(ps) => {
                        if p1 < 0 || p1 + 1 > bb.len() {
                            None
                        } else if bb[p1] == 0 {
                            if (ps & wm) != ps {
                                None
                            } else {
                                Some((ps, p1 + 1))
                            }
                        } else {
                            match decode_signed_subexp_spec(bb, p1 + 1, 4, 64) {
                                None => None,
                                Some((d, p2)) => {
                                    let sum_u: u64 = ps.wrapping_add(d as u64);
                                    Some((sum_u & wm, p2))
                                }
                            }
                        }
                    }
                };
                match sb_opt {
                    None => None,
                    Some((sb, p_sb)) => {
                        if !valid_float_scale_bits_spec(dt, sb) {
                            None
                        } else if uniform_b {
                            decode_exact_slices_float_loop_spec(
                                bb,
                                p_sb,
                                dt,
                                all_some,
                                uniform_b,
                                common_b,
                                idx + 1,
                                c_len,
                                Some(sb),
                                acc.push(Some((sb, common_b))),
                            )
                        } else if p_sb < 0 || p_sb + 4 > bb.len() {
                            None
                        } else {
                            let bm1 = wbits(bb, p_sb, 4) as u32;
                            decode_exact_slices_float_loop_spec(
                                bb,
                                p_sb + 4,
                                dt,
                                all_some,
                                uniform_b,
                                common_b,
                                idx + 1,
                                c_len,
                                Some(sb),
                                acc.push(Some((sb, (bm1 + 1) as u32))),
                            )
                        }
                    }
                }
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_smooth_knot_axes_loop_spec(
    bb: Seq<nat>,
    pos: int,
    shape: Seq<usize>,
    d: nat,
    total_knots: usize,
    modes: Seq<AxisKnotMode>,
    kshape: Seq<usize>,
) -> Option<(Seq<AxisKnotMode>, Seq<usize>, int)>
    decreases shape.len() - d,
{
    if d >= shape.len() {
        Some((modes, kshape, pos))
    } else if pos < 0 || pos + 2 > bb.len() {
        None
    } else {
        let am_raw = wbits(bb, pos, 2) as u64;
        match AxisKnotMode::from_u64_spec(am_raw) {
            None => None,
            Some(am) => {
                let kl = am.knot_len_spec(shape[d as int]);
                let prod_nat: nat = (total_knots as nat) * (kl as nat);
                if prod_nat > 16_777_216nat {
                    None
                } else {
                    decode_smooth_knot_axes_loop_spec(
                        bb,
                        pos + 2,
                        shape,
                        d + 1,
                        prod_nat as usize,
                        modes.push(am),
                        kshape.push(kl),
                    )
                }
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_lossy_spec_header_meta_spec(
    bb: Seq<nat>,
    pos: int,
    dt: Rev0Dtype,
    shape: Seq<usize>,
) -> Option<(Rev0LossySpecView, Option<usize>, int)> {
    if pos < 0 || pos + 3 > bb.len() {
        None
    } else {
        let tag = wbits(bb, pos, 3) as u64;
        let p0 = pos + 3;
        let wm = dt.width_mask_spec();
        let bw = dt.bit_width_spec() as nat;
        if tag == 0 {
            if dt.is_float_spec() {
                None
            } else {
                match decode_unsigned_subexp_spec(bb, p0, 2, 63) {
                    None => None,
                    Some((kh_m1, p1)) => {
                        if kh_m1 >= (u64::MAX - 3) / 2 {
                            None
                        } else {
                            let kh: u64 = (kh_m1 + 1) as u64;
                            let raw_step: u64 = (2 * kh + 1) as u64;
                            let step: u64 = if raw_step > wm { wm } else { raw_step };
                            if step < 3 {
                                None
                            } else {
                                Some((Rev0LossySpecView::IntUniform { step }, None, p1))
                            }
                        }
                    }
                }
            }
        } else if tag == 1 {
            if !dt.is_float_spec() || p0 + (bw as int) + 4 > bb.len() {
                None
            } else {
                let sb_raw = wbits(bb, p0, bw) as u64;
                let scale_sub_bits = sb_raw & wm;
                let bb_m1 = wbits(bb, p0 + (bw as int), 4) as u32;
                let b_bits: u32 = (bb_m1 + 1) as u32;
                if !valid_float_scale_bits_spec(dt, scale_sub_bits) {
                    None
                } else {
                    Some((
                        Rev0LossySpecView::FloatAbsUniform {
                            scale_sub_bits,
                            b_bits,
                        },
                        None,
                        p0 + (bw as int) + 4,
                    ))
                }
            }
        } else if tag == 2 {
            if !dt.is_float_spec() || p0 + 6 > bb.len() {
                None
            } else {
                let keepbits = wbits(bb, p0, 6) as u32;
                if keepbits >= float_mantissa_bits_spec(dt) || p0 + 7 > bb.len() {
                    None
                } else {
                    let unsigned_zero = bb[p0 + 6] != 0;
                    Some((
                        Rev0LossySpecView::FloatRel {
                            keepbits,
                            unsigned_zero,
                        },
                        None,
                        p0 + 7,
                    ))
                }
            }
        } else if tag == 3 {
            if !dt.is_float_spec() || p0 + (bw as int) + 10 > bb.len() {
                None
            } else {
                let sb_raw = wbits(bb, p0, bw) as u64;
                let scale_sub_bits = sb_raw & wm;
                let bb_m1 = wbits(bb, p0 + (bw as int), 4) as u32;
                let keepbits = wbits(bb, p0 + (bw as int) + 4, 6) as u32;
                let b_bits: u32 = (bb_m1 + 1) as u32;
                if keepbits >= float_mantissa_bits_spec(dt)
                    || !valid_float_scale_bits_spec(dt, scale_sub_bits)
                {
                    None
                } else {
                    match decode_unsigned_subexp_spec(bb, p0 + (bw as int) + 10, 8, 44) {
                        None => None,
                        Some((qk_m1, p1)) => {
                            let qk_raw: u64 = (qk_m1 + 1) as u64;
                            let cap_qk: u64 = 0x0100_0000_0000u64;
                            let q_knee: u64 = if qk_raw > cap_qk { cap_qk } else { qk_raw };
                            Some((
                                Rev0LossySpecView::FloatShotCompand {
                                    scale_sub_bits,
                                    b_bits,
                                    keepbits,
                                    q_knee,
                                },
                                None,
                                p1,
                            ))
                        }
                    }
                }
            }
        } else if tag == 4 {
            if dt.is_float_spec() || p0 + 4 > bb.len() {
                None
            } else {
                let axis = wbits(bb, p0, 4) as usize;
                if axis >= shape.len() {
                    None
                } else {
                    let c_len = shape[axis as int];
                    if c_len > 1_048_576 {
                        None
                    } else if c_len == 0 {
                        Some((
                            Rev0LossySpecView::ExactSlicesInt {
                                axis,
                                steps: Seq::empty(),
                            },
                            None,
                            p0 + 4,
                        ))
                    } else {
                        match decode_signed_subexp_spec(bb, p0 + 4, 2, 63) {
                            None => None,
                            Some((kh0, p1)) => {
                                if kh0 < 0 {
                                    None
                                } else {
                                    match k_half_to_step_rev0_spec(dt, kh0 as u64) {
                                        None => None,
                                        Some(st0) => match decode_exact_slices_int_loop_spec(
                                            bb,
                                            p1,
                                            dt,
                                            1nat,
                                            c_len,
                                            kh0,
                                            seq![st0],
                                        ) {
                                            None => None,
                                            Some((steps, pend)) => Some((
                                                Rev0LossySpecView::ExactSlicesInt { axis, steps },
                                                None,
                                                pend,
                                            )),
                                        },
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else if tag == 5 {
            if !dt.is_float_spec() || p0 + 4 > bb.len() {
                None
            } else {
                let axis = wbits(bb, p0, 4) as usize;
                if axis >= shape.len() {
                    None
                } else {
                    let c_len = shape[axis as int];
                    if c_len > 1_048_576 || p0 + 6 > bb.len() {
                        None
                    } else {
                        let all_some = bb[p0 + 4] != 0;
                        let uniform_b = bb[p0 + 5] != 0;
                        let cb_opt: Option<(u32, int)> = if uniform_b {
                            if p0 + 10 > bb.len() {
                                None
                            } else {
                                let bm1 = wbits(bb, p0 + 6, 4) as u32;
                                Some(((bm1 + 1) as u32, p0 + 10))
                            }
                        } else {
                            Some((12u32, p0 + 6))
                        };
                        match cb_opt {
                            None => None,
                            Some((common_b, p_loop)) => match decode_exact_slices_float_loop_spec(
                                bb,
                                p_loop,
                                dt,
                                all_some,
                                uniform_b,
                                common_b,
                                0nat,
                                c_len,
                                None,
                                Seq::empty(),
                            ) {
                                None => None,
                                Some((scales, pend)) => Some((
                                    Rev0LossySpecView::ExactSlicesFloat { axis, scales },
                                    None,
                                    pend,
                                )),
                            },
                        }
                    }
                }
            }
        } else if tag == 6 {
            if dt.is_float_spec() {
                None
            } else {
                match decode_smooth_knot_axes_loop_spec(
                    bb,
                    p0,
                    shape,
                    0nat,
                    1usize,
                    Seq::empty(),
                    Seq::empty(),
                ) {
                    None => None,
                    Some((axis_modes, knot_shape, p_ax)) => {
                        if p_ax + 1 > bb.len() {
                            None
                        } else {
                            let is_bh1 = bb[p_ax] != 0;
                            let bh_opt: Option<(u64, int)> = if is_bh1 {
                                Some((1u64, p_ax + 1))
                            } else {
                                match decode_unsigned_subexp_spec(bb, p_ax + 1, 4, 56) {
                                    None => None,
                                    Some((bh_sub, p_bh)) => Some(((bh_sub + 16) as u64, p_bh)),
                                }
                            };
                            match bh_opt {
                                None => None,
                                Some((base_half, p_pkt)) => {
                                    match decode_unsigned_subexp_spec(bb, p_pkt, 6, 28) {
                                        None => None,
                                        Some((pkt_u64, pend)) => Some((
                                            Rev0LossySpecView::SmoothKnotInt {
                                                axis_modes,
                                                knot_shape,
                                                knots: Seq::empty(),
                                                base_half,
                                            },
                                            Some(pkt_u64 as usize),
                                            pend,
                                        )),
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            // `tag == 7` (`tag < 8` since 3 bits).
            if !dt.is_float_spec() {
                None
            } else {
                match decode_smooth_knot_axes_loop_spec(
                    bb,
                    p0,
                    shape,
                    0nat,
                    1usize,
                    Seq::empty(),
                    Seq::empty(),
                ) {
                    None => None,
                    Some((axis_modes, knot_shape, p_ax)) => {
                        if p_ax + (bw as int) + 4 > bb.len() {
                            None
                        } else {
                            let sb_raw = wbits(bb, p_ax, bw) as u64;
                            let base_sbits = sb_raw & wm;
                            let bb_m1 = wbits(bb, p_ax + (bw as int), 4) as u32;
                            let b_bits: u32 = (bb_m1 + 1) as u32;
                            if !valid_float_scale_bits_spec(dt, base_sbits) {
                                None
                            } else {
                                match decode_unsigned_subexp_spec(bb, p_ax + (bw as int) + 4, 6, 28) {
                                    None => None,
                                    Some((pkt_u64, pend)) => Some((
                                        Rev0LossySpecView::SmoothKnotFloat {
                                            axis_modes,
                                            knot_shape,
                                            knots: Seq::empty(),
                                            base_sbits,
                                            b_bits,
                                        },
                                        Some(pkt_u64 as usize),
                                        pend,
                                    )),
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Panic-free, overflow-free `ChunkLossySpec` header metadata reader (`0..=7`), proved
/// **sound and complete** against `decode_lossy_spec_header_meta_spec`.
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn read_lossy_spec_header_meta(
    reader: &mut BitReader<'_>,
    dt: Rev0Dtype,
    shape: &[usize],
) -> (res: Result<(Rev0LossySpec, Option<usize>), LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        shape@.len() <= 15,
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] <= u32::MAX as usize,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match decode_lossy_spec_header_meta_spec(
            bytes_bits(old(reader).data_spec()),
            old(reader).pos() as int,
            dt,
            shape@,
        ) {
            Some((sp_v, klen, end_p)) => {
                (match res {
                    Ok((sp, kl)) => sp.spec_view() == sp_v && kl == klen,
                    Err(_) => false,
                })
                && final(reader).pos() as int == end_p
            }
            None => res.is_err(),
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    let ghost p_entry = reader.pos() as int;
    proof {
        reveal(decode_lossy_spec_header_meta_spec);
        reveal(decode_exact_slices_int_loop_spec);
        reveal(decode_exact_slices_float_loop_spec);
        reveal(decode_smooth_knot_axes_loop_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let tag = reader.read_bits(3)?;
    proof {
        lemma_wbits_bound(bb, p_entry, 3);
        lemma_pow2_eq_u64_shift(3);
        assert((1u64 << 3u32) == 8u64) by (bit_vector);
    }
    let ghost p0 = reader.pos() as int;
    if tag == 0 {
        if dt.is_float() {
            return Err(LpcodecError::InvalidHeader("int_uniform spec on float chunk"));
        }
        let kh_m1 = read_unsigned_subexp(reader, 2, 63)?;
        if kh_m1 >= (u64::MAX - 3) / 2 {
            return Err(LpcodecError::InvalidHeader("int_uniform step overflow"));
        }
        let kh: u64 = kh_m1 + 1;
        let raw_step: u64 = 2 * kh + 1;
        let wm = dt.width_mask();
        let step = if raw_step > wm { wm } else { raw_step };
        if step < 3 {
            return Err(LpcodecError::InvalidHeader("int_uniform step < 3"));
        }
        return Ok((Rev0LossySpec::IntUniform { step }, None));
    }
    if tag == 1 {
        if !dt.is_float() {
            return Err(LpcodecError::InvalidHeader(
                "float_abs_uniform spec on integer chunk",
            ));
        }
        let wm = dt.width_mask();
        let bw = dt.bit_width();
        let sb_raw = match reader.read_bits(bw) {
            Ok(v) => v,
            Err(e) => {
                proof { assert(p0 + (bw as int) + 4 > bb.len()); }
                return Err(e);
            }
        };
        let scale_sub_bits = sb_raw & wm;
        proof { assert(((sb_raw & wm) & wm) == (sb_raw & wm)) by (bit_vector); }
        let bb_m1 = read_u32_nbits(reader, 4)?;
        proof { assert((1u32 << 4u32) == 16u32) by (bit_vector); }
        let b_bits: u32 = bb_m1 + 1;
        validate_float_scale_bits(dt, scale_sub_bits)?;
        return Ok((
            Rev0LossySpec::FloatAbsUniform {
                scale_sub_bits,
                b_bits,
            },
            None,
        ));
    }
    if tag == 2 {
        if !dt.is_float() {
            return Err(LpcodecError::InvalidHeader("float_rel spec on integer chunk"));
        }
        let keepbits = read_u32_nbits(reader, 6)?;
        if keepbits >= float_mantissa_bits(dt) {
            return Err(LpcodecError::InvalidHeader("float_rel keepbits >= m"));
        }
        let unsigned_zero = reader.read_bit()?;
        return Ok((
            Rev0LossySpec::FloatRel {
                keepbits,
                unsigned_zero,
            },
            None,
        ));
    }
    if tag == 3 {
        if !dt.is_float() {
            return Err(LpcodecError::InvalidHeader(
                "float_shot_compand spec on integer chunk",
            ));
        }
        let wm = dt.width_mask();
        let bw = dt.bit_width();
        let sb_raw = match reader.read_bits(bw) {
            Ok(v) => v,
            Err(e) => {
                proof { assert(p0 + (bw as int) + 10 > bb.len()); }
                return Err(e);
            }
        };
        let scale_sub_bits = sb_raw & wm;
        proof { assert(((sb_raw & wm) & wm) == (sb_raw & wm)) by (bit_vector); }
        let bb_m1 = match read_u32_nbits(reader, 4) {
            Ok(v) => v,
            Err(e) => {
                proof { assert(p0 + (bw as int) + 10 > bb.len()); }
                return Err(e);
            }
        };
        let keepbits = read_u32_nbits(reader, 6)?;
        proof { assert((1u32 << 4u32) == 16u32) by (bit_vector); }
        let b_bits: u32 = bb_m1 + 1;
        if keepbits >= float_mantissa_bits(dt) {
            return Err(LpcodecError::InvalidHeader(
                "float_shot_compand keepbits >= m",
            ));
        }
        validate_float_scale_bits(dt, scale_sub_bits)?;
        let qk_m1 = read_unsigned_subexp(reader, 8, 44)?;
        proof {
            lemma_pow2_eq_u64_shift(44);
            assert((1u64 << 44u32) == 0x1000_0000_0000u64) by (bit_vector);
        }
        let qk_raw: u64 = qk_m1 + 1;
        let cap_qk: u64 = 0x0100_0000_0000u64;
        let q_knee: u64 = if qk_raw > cap_qk { cap_qk } else { qk_raw };
        return Ok((
            Rev0LossySpec::FloatShotCompand {
                scale_sub_bits,
                b_bits,
                keepbits,
                q_knee,
            },
            None,
        ));
    }
    if tag == 4 {
        if dt.is_float() {
            return Err(LpcodecError::InvalidHeader(
                "exact_slices_int spec on float chunk",
            ));
        }
        let ax_u32 = read_u32_nbits(reader, 4)?;
        proof { assert((1u32 << 4u32) == 16u32) by (bit_vector); }
        let axis: usize = ax_u32 as usize;
        if axis >= shape.len() {
            return Err(LpcodecError::InvalidHeader("exact_slices_int axis >= ndim"));
        }
        let c_len = shape[axis];
        if c_len > 1_048_576 {
            return Err(LpcodecError::InvalidHeader("exact_slices_int axis length > 1M"));
        }
        let mut steps: Vec<u64> = Vec::with_capacity(c_len);
        if c_len > 0 {
            let kh0 = read_signed_subexp(reader, 2, 63)?;
            if kh0 < 0 {
                return Err(LpcodecError::InvalidHeader("negative slice k_half"));
            }
            let st0 = k_half_to_step_rev0(dt, kh0 as u64)?;
            steps.push(st0);
            let ghost p1 = reader.pos() as int;
            proof { assert(steps@ =~= seq![st0]); }
            let mut prev: i64 = kh0;
            let mut idx: usize = 1;
            while idx < c_len
                invariant
                    reader.wf(),
                    reader.data_spec() == old(reader).data_spec(),
                    bb == bytes_bits(old(reader).data_spec()),
                    bb.len() == 8 * old(reader).data_spec().len(),
                    p_entry == old(reader).pos() as int,
                    dt.is_canonical_spec(),
                    1 <= idx <= c_len,
                    steps@.len() == idx,
                    decode_lossy_spec_header_meta_spec(bb, p_entry, dt, shape@)
                        == match decode_exact_slices_int_loop_spec(
                            bb,
                            reader.pos() as int,
                            dt,
                            idx as nat,
                            c_len,
                            prev,
                            steps@,
                        ) {
                            None => None,
                            Some((sv, pend)) => {
                                Some((Rev0LossySpecView::ExactSlicesInt { axis, steps: sv }, None, pend))
                            }
                        },
                decreases c_len - idx,
            {
                proof { reveal(decode_exact_slices_int_loop_spec); }
                let changed = reader.read_bit()?;
                let kh: i64 = if !changed {
                    prev
                } else {
                    let d = read_signed_subexp(reader, 2, 64)?;
                    match prev.checked_add(d) {
                        Some(v) => v,
                        None => return Err(LpcodecError::InvalidHeader("slice k_half overflow")),
                    }
                };
                if kh < 0 {
                    return Err(LpcodecError::InvalidHeader("negative slice k_half"));
                }
                let st = k_half_to_step_rev0(dt, kh as u64)?;
                steps.push(st);
                prev = kh;
                idx += 1;
            }
            proof { reveal(decode_exact_slices_int_loop_spec); }
        }
        return Ok((Rev0LossySpec::ExactSlicesInt { axis, steps }, None));
    }
    if tag == 5 {
        if !dt.is_float() {
            return Err(LpcodecError::InvalidHeader(
                "exact_slices_float spec on integer chunk",
            ));
        }
        let ax_u32 = read_u32_nbits(reader, 4)?;
        proof { assert((1u32 << 4u32) == 16u32) by (bit_vector); }
        let axis: usize = ax_u32 as usize;
        if axis >= shape.len() {
            return Err(LpcodecError::InvalidHeader("exact_slices_float axis >= ndim"));
        }
        let c_len = shape[axis];
        if c_len > 1_048_576 {
            return Err(LpcodecError::InvalidHeader("exact_slices_float axis length > 1M"));
        }
        let all_some = match reader.read_bit() {
            Ok(b) => b,
            Err(e) => {
                proof { assert(p0 + 6 > bb.len()); }
                return Err(e);
            }
        };
        let uniform_b = reader.read_bit()?;
        let common_b: u32 = if uniform_b {
            let b_m1 = read_u32_nbits(reader, 4)?;
            proof { assert((1u32 << 4u32) == 16u32) by (bit_vector); }
            b_m1 + 1
        } else {
            12
        };
        let wm = dt.width_mask();
        let bw = dt.bit_width();
        let ghost p_loop = reader.pos() as int;
        let mut scales: Vec<Option<(u64, u32)>> = Vec::with_capacity(c_len);
        let mut prev_sb: Option<u64> = None;
        let mut idx: usize = 0;
        while idx < c_len
            invariant
                reader.wf(),
                reader.data_spec() == old(reader).data_spec(),
                bb == bytes_bits(old(reader).data_spec()),
                bb.len() == 8 * old(reader).data_spec().len(),
                p_entry == old(reader).pos() as int,
                dt.is_canonical_spec(),
                dt.is_float_spec(),
                wm == dt.width_mask_spec(),
                bw == dt.bit_width_spec(),
                idx <= c_len,
                scales@.len() == idx,
                decode_lossy_spec_header_meta_spec(bb, p_entry, dt, shape@)
                    == match decode_exact_slices_float_loop_spec(
                        bb,
                        reader.pos() as int,
                        dt,
                        all_some,
                        uniform_b,
                        common_b,
                        idx as nat,
                        c_len,
                        prev_sb,
                        scales@,
                    ) {
                        None => None,
                        Some((scv, pend)) => {
                            Some((Rev0LossySpecView::ExactSlicesFloat { axis, scales: scv }, None, pend))
                        }
                    },
            decreases c_len - idx,
        {
            proof { reveal(decode_exact_slices_float_loop_spec); }
            let present = if all_some { true } else { reader.read_bit()? };
            if present {
                let sb: u64 = match prev_sb {
                    None => {
                        let ghost p1 = reader.pos() as int;
                        let r = reader.read_bits(bw)?;
                        let m = r & wm;
                        proof {
                            assert(((r & wm) & wm) == (r & wm)) by (bit_vector);
                            assert((r as nat) == wbits(bb, p1, bw as nat));
                        }
                        m
                    }
                    Some(ps) => {
                        let changed = reader.read_bit()?;
                        if !changed {
                            if (ps & wm) != ps {
                                return Err(LpcodecError::InvalidHeader("bad prev_sb"));
                            }
                            ps
                        } else {
                            let d = read_signed_subexp(reader, 4, 64)?;
                            #[cfg_attr(verus_only, verifier::truncate)]
                            let d_u = d as u64;
                            let sum_u = ps.wrapping_add(d_u);
                            let m = sum_u & wm;
                            proof { assert(((sum_u & wm) & wm) == (sum_u & wm)) by (bit_vector); }
                            m
                        }
                    }
                };
                validate_float_scale_bits(dt, sb)?;
                prev_sb = Some(sb);
                let bb_v: u32 = if uniform_b {
                    common_b
                } else {
                    let bm1 = read_u32_nbits(reader, 4)?;
                    proof { assert((1u32 << 4u32) == 16u32) by (bit_vector); }
                    bm1 + 1
                };
                scales.push(Some((sb, bb_v)));
            } else {
                scales.push(None);
            }
            idx += 1;
        }
        proof { reveal(decode_exact_slices_float_loop_spec); }
        return Ok((Rev0LossySpec::ExactSlicesFloat { axis, scales }, None));
    }
    if tag == 6 {
        if dt.is_float() {
            return Err(LpcodecError::InvalidHeader(
                "smooth_knot_int spec on float chunk",
            ));
        }
        let ndim = shape.len();
        let mut axis_modes: Vec<AxisKnotMode> = Vec::with_capacity(ndim);
        let mut knot_shape: Vec<usize> = Vec::with_capacity(ndim);
        let mut total_knots: usize = 1;
        let mut d: usize = 0;
        while d < ndim
            invariant
                reader.wf(),
                reader.data_spec() == old(reader).data_spec(),
                bb == bytes_bits(old(reader).data_spec()),
                p_entry == old(reader).pos() as int,
                bb.len() == 8 * old(reader).data_spec().len(),
                ndim == shape@.len(),
                d <= ndim,
                forall|k: int| 0 <= k < ndim ==> #[trigger] shape@[k] <= u32::MAX as usize,
                axis_modes@.len() == d,
                knot_shape@.len() == d,
                decode_lossy_spec_header_meta_spec(bb, p_entry, dt, shape@)
                    == match decode_smooth_knot_axes_loop_spec(
                        bb,
                        reader.pos() as int,
                        shape@,
                        d as nat,
                        total_knots,
                        axis_modes@,
                        knot_shape@,
                    ) {
                        None => None,
                        Some((ams, ksh, p_ax)) => {
                            if p_ax + 1 > bb.len() {
                                None
                            } else {
                                let is_bh1 = bb[p_ax] != 0;
                                let bh_opt: Option<(u64, int)> = if is_bh1 {
                                    Some((1u64, p_ax + 1))
                                } else {
                                    match decode_unsigned_subexp_spec(bb, p_ax + 1, 4, 56) {
                                        None => None,
                                        Some((bh_sub, p_bh)) => Some(((bh_sub + 16) as u64, p_bh)),
                                    }
                                };
                                match bh_opt {
                                    None => None,
                                    Some((base_half, p_pkt)) => {
                                        match decode_unsigned_subexp_spec(bb, p_pkt, 6, 28) {
                                            None => None,
                                            Some((pkt_u64, pend)) => Some((
                                                Rev0LossySpecView::SmoothKnotInt {
                                                    axis_modes: ams,
                                                    knot_shape: ksh,
                                                    knots: Seq::empty(),
                                                    base_half,
                                                },
                                                Some(pkt_u64 as usize),
                                                pend,
                                            )),
                                        }
                                    }
                                }
                            }
                        }
                    },
            decreases ndim - d,
        {
            proof { reveal(decode_smooth_knot_axes_loop_spec); }
            let am_raw = reader.read_bits(2)?;
            let am = match AxisKnotMode::from_u64(am_raw) {
                Some(m) => m,
                None => return Err(LpcodecError::InvalidHeader("bad axis knot mode")),
            };
            let kl = am.knot_len(shape[d]);
            total_knots = match total_knots.checked_mul(kl) {
                Some(p) if p <= 16_777_216 => p,
                _ => {
                    proof {
                        assert((total_knots as nat) * (kl as nat) > 16_777_216nat) by (nonlinear_arith)
                            requires
                                (total_knots as nat) * (kl as nat) > usize::MAX as nat
                                || (total_knots as nat) * (kl as nat) > 16_777_216nat,
                                usize::MAX >= 16_777_216;
                    }
                    return Err(LpcodecError::InvalidHeader("knot count overflow"));
                }
            };
            axis_modes.push(am);
            knot_shape.push(kl);
            d += 1;
        }
        proof { reveal(decode_smooth_knot_axes_loop_spec); }
        let is_bh1 = reader.read_bit()?;
        let base_half: u64 = if is_bh1 {
            1
        } else {
            let bh_sub = read_unsigned_subexp(reader, 4, 56)?;
            proof {
                lemma_pow2_eq_u64_shift(56);
                assert((1u64 << 56u32) == 0x0100_0000_0000_0000u64) by (bit_vector);
            }
            bh_sub + 16
        };
        let pkt_u64 = read_unsigned_subexp(reader, 6, 28)?;
        proof {
            lemma_pow2_eq_u64_shift(28);
            assert((1u64 << 28u32) == 0x1000_0000u64) by (bit_vector);
        }
        let knot_pkt_len: usize = pkt_u64 as usize;
        return Ok((
            Rev0LossySpec::SmoothKnotInt {
                axis_modes,
                knot_shape,
                knots: Vec::new(),
                base_half,
            },
            Some(knot_pkt_len),
        ));
    }
    // `tag == 7` (since `tag < 8` and `tag != 0..=6`).
    proof { assert(tag == 7); }
    if !dt.is_float() {
        return Err(LpcodecError::InvalidHeader(
            "smooth_knot_float spec on integer chunk",
        ));
    }
    let ndim = shape.len();
    let mut axis_modes: Vec<AxisKnotMode> = Vec::with_capacity(ndim);
    let mut knot_shape: Vec<usize> = Vec::with_capacity(ndim);
    let mut total_knots: usize = 1;
    let mut d: usize = 0;
    while d < ndim
        invariant
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            p_entry == old(reader).pos() as int,
            bb.len() == 8 * old(reader).data_spec().len(),
            dt.is_canonical_spec(),
            dt.is_float_spec(),
            ndim == shape@.len(),
            d <= ndim,
            forall|k: int| 0 <= k < ndim ==> #[trigger] shape@[k] <= u32::MAX as usize,
            axis_modes@.len() == d,
            knot_shape@.len() == d,
            decode_lossy_spec_header_meta_spec(bb, p_entry, dt, shape@)
                == match decode_smooth_knot_axes_loop_spec(
                    bb,
                    reader.pos() as int,
                    shape@,
                    d as nat,
                    total_knots,
                    axis_modes@,
                    knot_shape@,
                ) {
                    None => None,
                    Some((ams, ksh, p_ax)) => {
                        let wm_s = dt.width_mask_spec();
                        let bw_s = dt.bit_width_spec() as nat;
                        if p_ax + (bw_s as int) + 4 > bb.len() {
                            None
                        } else {
                            let sb_raw = wbits(bb, p_ax, bw_s) as u64;
                            let base_sbits = sb_raw & wm_s;
                            let bb_m1 = wbits(bb, p_ax + (bw_s as int), 4) as u32;
                            let b_bits: u32 = (bb_m1 + 1) as u32;
                            if !valid_float_scale_bits_spec(dt, base_sbits) {
                                None
                            } else {
                                match decode_unsigned_subexp_spec(bb, p_ax + (bw_s as int) + 4, 6, 28) {
                                    None => None,
                                    Some((pkt_u64, pend)) => Some((
                                        Rev0LossySpecView::SmoothKnotFloat {
                                            axis_modes: ams,
                                            knot_shape: ksh,
                                            knots: Seq::empty(),
                                            base_sbits,
                                            b_bits,
                                        },
                                        Some(pkt_u64 as usize),
                                        pend,
                                    )),
                                }
                            }
                        }
                    }
                },
        decreases ndim - d,
    {
        proof { reveal(decode_smooth_knot_axes_loop_spec); }
        let am_raw = reader.read_bits(2)?;
        let am = match AxisKnotMode::from_u64(am_raw) {
            Some(m) => m,
            None => return Err(LpcodecError::InvalidHeader("bad axis knot mode")),
        };
        let kl = am.knot_len(shape[d]);
        total_knots = match total_knots.checked_mul(kl) {
            Some(p) if p <= 16_777_216 => p,
            _ => {
                proof {
                    assert((total_knots as nat) * (kl as nat) > 16_777_216nat) by (nonlinear_arith)
                        requires
                            (total_knots as nat) * (kl as nat) > usize::MAX as nat
                            || (total_knots as nat) * (kl as nat) > 16_777_216nat,
                            usize::MAX >= 16_777_216;
                }
                return Err(LpcodecError::InvalidHeader("knot count overflow"));
            }
        };
        axis_modes.push(am);
        knot_shape.push(kl);
        d += 1;
    }
    proof { reveal(decode_smooth_knot_axes_loop_spec); }
    let wm = dt.width_mask();
    let bw = dt.bit_width();
    let ghost p_ax = reader.pos() as int;
    let sb_raw = match reader.read_bits(bw) {
        Ok(v) => v,
        Err(e) => {
            proof { assert(p_ax + (bw as int) + 4 > bb.len()); }
            return Err(e);
        }
    };
    let base_sbits = sb_raw & wm;
    proof { assert(((sb_raw & wm) & wm) == (sb_raw & wm)) by (bit_vector); }
    let bb_m1 = read_u32_nbits(reader, 4)?;
    proof { assert((1u32 << 4u32) == 16u32) by (bit_vector); }
    let b_bits: u32 = bb_m1 + 1;
    validate_float_scale_bits(dt, base_sbits)?;
    let pkt_u64 = read_unsigned_subexp(reader, 6, 28)?;
    proof {
        lemma_pow2_eq_u64_shift(28);
        assert((1u64 << 28u32) == 0x1000_0000u64) by (bit_vector);
    }
    let knot_pkt_len: usize = pkt_u64 as usize;
    Ok((
        Rev0LossySpec::SmoothKnotFloat {
            axis_modes,
            knot_shape,
            knots: Vec::new(),
            base_sbits,
            b_bits,
        },
        Some(knot_pkt_len),
    ))
}

} // verus!
