//! Deductively verified Revision-0 (`b"LPCodecD"`) foundation primitives in Verus:
//! 1. 3-tier tile directory width (`DirWidth { U8, U16, U32 }`) prefix coding & round-trip proof;
//! 2. Schur-Cohn `c2`-first `Q4` `(c1, c2)` predictor coding (lossless & dither-conditioned) + round-trip proofs;
//! 3. Division-free 1-lag `StepDownLut31B`, `EMA(1..=3)` smoothing step, and shared `DeltaAr2Rev0State` /
//!    `Ar2Rev0State` (`ZeroReset` + `ShortGapKalman`) predictor state machines with step-by-step round-trip proofs;
//! 4. Arbitrary `1..=64`-bit packed integer types (`Rev0Dtype`: `I8..BF16` + `IntBits(1..=63)` + `UintBits(1..=63)`),
//!    canonical `4`/`10`-bit wire header coding, LSB-packed element read/write, padding checks, and signed/raw bijection;
//! 5. FPU-free `ResolvedValidRange` wire coding, total-order comparison, idempotent clamping, and `$C^0$`
//!    piecewise-dyadic `compand_dither_recon_raw` (`Tolerance::AbsAndRel`).

use crate::bitstream::{BitReader, BitWriter};
#[cfg(verus_only)]
use crate::bitstream::{
    bits_of, bytes_bits, is_bits, lemma_bits_of, lemma_bytes_bits, lemma_pow2_eq_u64_shift,
    lemma_wbits_bit_at, lemma_wbits_bits_of, lemma_wbits_bound, lemma_wbits_prefix,
    lemma_wbits_subrange, lemma_wbits_suffix, wbits,
};
use crate::dtype::Dtype;
use crate::error::LpcodecError;
use crate::float_map::soft_ieee_mul_i64;
use crate::predictor::{Ar2Coefs, COEF_DIVISOR, predict_ar2, predict_gain, sanitize_ar2, sat_signed};
#[cfg(verus_only)]
use crate::predictor::{predict_ar2_spec, predict_gain_spec, sanitize_ar2_spec, sat_signed_spec};
use crate::subexp::{read_signed_subexp, sign_extend, wrap_add, wrap_sub, write_signed_subexp};
#[cfg(verus_only)]
use crate::subexp::{
    decode_signed_subexp_spec, in_signed_width, lemma_signed_subexp_prefix_roundtrip,
    sign_extend_spec, signed_subexp_bits, wrap_add_spec, wrap_sub_spec,
};
#[cfg(verus_only)]
use vstd::arithmetic::div_mod::*;
#[cfg(verus_only)]
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

// =========================================================================
// 1. 3-tier tile byte-length directory width (`DirWidth { U8, U16, U32 }`)
// =========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirWidth {
    U8,
    U16,
    U32,
}

impl DirWidth {
    pub open spec fn entry_bytes_spec(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }

    #[inline]
    pub(crate) const fn entry_bytes(self) -> (b: usize)
        ensures
            b == self.entry_bytes_spec(),
            b == 1 || b == 2 || b == 4,
    {
        match self {
            Self::U8 => 1,
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }
}

pub open spec fn dir_width_bits(dw: DirWidth) -> Seq<nat> {
    match dw {
        DirWidth::U16 => seq![0nat],
        DirWidth::U8 => seq![1nat, 0nat],
        DirWidth::U32 => seq![1nat, 1nat],
    }
}

pub open spec fn decode_dir_width_spec(bb: Seq<nat>, p: int) -> Option<(DirWidth, int)> {
    if p < 0 || p >= bb.len() {
        None
    } else if bb[p] == 0 {
        Some((DirWidth::U16, p + 1))
    } else if p + 1 >= bb.len() {
        None
    } else if bb[p + 1] == 0 {
        Some((DirWidth::U8, p + 2))
    } else {
        Some((DirWidth::U32, p + 2))
    }
}

#[inline]
pub(crate) fn write_dir_width(writer: &mut BitWriter, dw: DirWidth)
    requires
        old(writer).wf(),
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits() + dir_width_bits(dw),
{
    match dw {
        DirWidth::U16 => {
            writer.write_bit(false);
        }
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

#[inline]
pub(crate) fn read_dir_width(reader: &mut BitReader<'_>) -> (res: Result<DirWidth, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match decode_dir_width_spec(bytes_bits(old(reader).data_spec()), old(reader).pos() as int) {
            Some((dw, end)) => res == Ok(dw) && final(reader).pos() as int == end,
            None => res.is_err(),
        },
{
    proof { lemma_bytes_bits(reader.data_spec()); }
    if !reader.read_bit()? {
        Ok(DirWidth::U16)
    } else if !reader.read_bit()? {
        Ok(DirWidth::U8)
    } else {
        Ok(DirWidth::U32)
    }
}

pub proof fn lemma_dir_width_prefix_roundtrip(bb: Seq<nat>, p: int, dw: DirWidth)
    requires
        0 <= p,
        p + dir_width_bits(dw).len() <= bb.len(),
        bb.subrange(p, p + dir_width_bits(dw).len()) == dir_width_bits(dw),
    ensures
        decode_dir_width_spec(bb, p) == Some((dw, p + dir_width_bits(dw).len())),
{
    let cw = dir_width_bits(dw);
    assert(bb[p] == cw[0]);
    if cw.len() == 2 {
        assert(bb[p + 1] == cw[1]);
    }
}

// =========================================================================
// 2. Schur-Cohn `c2`-first `Q4` `(c1, c2)` predictor coding
// =========================================================================

pub open spec fn ar2_c1_width_spec(c2: i32) -> u32 {
    let m: int = 15 - (c2 as int);
    if m <= 1 {
        2
    } else if m <= 3 {
        3
    } else if m <= 7 {
        4
    } else if m <= 15 {
        5
    } else {
        6
    }
}

#[inline]
pub(crate) const fn ar2_c1_width(c2: i32) -> (w1: u32)
    requires
        -15 <= c2 <= 14,
    ensures
        w1 == ar2_c1_width_spec(c2),
        2 <= w1 <= 6,
{
    let m = 15 - c2;
    if m <= 1 {
        2
    } else if m <= 3 {
        3
    } else if m <= 7 {
        4
    } else if m <= 15 {
        5
    } else {
        6
    }
}

#[inline]
pub(crate) const fn ar2_c1_k(w1: u32) -> (k1: u32)
    requires
        2 <= w1 <= 6,
    ensures
        k1 == (if w1 - 1 <= 4 { (w1 - 1) as u32 } else { 4u32 }),
        k1 < w1,
{
    if w1 <= 5 {
        w1 - 1
    } else {
        4
    }
}

pub open spec fn is_valid_dither_q4_spec(c: Ar2Coefs) -> bool {
    ((-16 <= c.c2 <= 0) && (c.c1 as int) + (c.c2 as int) == 16) || c.is_valid_q4()
}

pub open spec fn sanitize_dither_ar2_q4_spec(c1: i32, c2: i32) -> Ar2Coefs {
    if (-16 <= c2 <= 0) && (c1 as int) + (c2 as int) == 16 {
        Ar2Coefs { c1, c2 }
    } else if c2 <= 0 && (c1 as int) + (c2 as int) > 15 {
        let cc2: i32 = if c2 < -16i32 { -16i32 } else { c2 };
        Ar2Coefs { c1: (16 - (cc2 as int)) as i32, c2: cc2 }
    } else {
        sanitize_ar2_spec(c1, c2)
    }
}

#[inline]
pub(crate) fn sanitize_dither_ar2_q4(c1: i32, c2: i32) -> (res: Ar2Coefs)
    ensures
        res == sanitize_dither_ar2_q4_spec(c1, c2),
        is_valid_dither_q4_spec(res),
        -31 <= res.c1 <= 32,
        -16 <= res.c2 <= 15,
{
    if (-16 <= c2 && c2 <= 0) && (c1 as i64) + (c2 as i64) == 16 {
        return Ar2Coefs { c1, c2 };
    }
    if c2 <= 0 && (c1 as i64) + (c2 as i64) > 15 {
        let cc2: i32 = if c2 < -16 { -16 } else { c2 };
        return Ar2Coefs {
            c1: 16 - cc2,
            c2: cc2,
        };
    }
    sanitize_ar2(c1, c2)
}

proof fn lemma_c1_minus_1_fits_w1(c1: i32, c2: i32)
    requires
        -15 <= c2 <= 14,
        -(15 - (c2 as int)) <= (c1 as int) <= 16 - (c2 as int),
    ensures
        in_signed_width(((c1 as int) - 1) as i64, ar2_c1_width_spec(c2)),
{
    let w1 = ar2_c1_width_spec(c2);
    let x: i64 = ((c1 as int) - 1) as i64;
    let sh: u32 = (64 - w1) as u32;
    if w1 == 2 {
        assert(-2i64 <= x && x <= 1i64);
        assert((-2i64 <= x && x <= 1i64) ==> ((((x as u64) << 62u32) as i64) >> 62u32) == x)
            by (bit_vector);
    } else if w1 == 3 {
        assert(-4i64 <= x && x <= 3i64);
        assert((-4i64 <= x && x <= 3i64) ==> ((((x as u64) << 61u32) as i64) >> 61u32) == x)
            by (bit_vector);
    } else if w1 == 4 {
        assert(-8i64 <= x && x <= 7i64);
        assert((-8i64 <= x && x <= 7i64) ==> ((((x as u64) << 60u32) as i64) >> 60u32) == x)
            by (bit_vector);
    } else if w1 == 5 {
        assert(-16i64 <= x && x <= 15i64);
        assert((-16i64 <= x && x <= 15i64) ==> ((((x as u64) << 59u32) as i64) >> 59u32) == x)
            by (bit_vector);
    } else {
        assert(w1 == 6);
        assert(-32i64 <= x && x <= 31i64);
        assert((-32i64 <= x && x <= 31i64) ==> ((((x as u64) << 58u32) as i64) >> 58u32) == x)
            by (bit_vector);
    }
}

proof fn lemma_c2_fits_5(c2: i32)
    requires
        -16 <= c2 <= 15,
    ensures
        in_signed_width(c2 as i64, 5),
{
    let x: i64 = c2 as i64;
    assert((-16i64 <= x && x <= 15i64) ==> ((((x as u64) << 59u32) as i64) >> 59u32) == x)
        by (bit_vector);
}

pub open spec fn lossless_ar2_q4_bits(coefs: Ar2Coefs) -> Seq<nat> {
    if coefs.c1 == 0 && coefs.c2 == 0 {
        seq![0nat]
    } else if coefs.c2 == 15 {
        seq![1nat] + signed_subexp_bits(coefs.c2 as i64, 3, 5)
    } else {
        let w1 = ar2_c1_width_spec(coefs.c2);
        let k1: u32 = if w1 <= 5 { (w1 - 1) as u32 } else { 4u32 };
        seq![1nat]
            + signed_subexp_bits(coefs.c2 as i64, 3, 5)
            + signed_subexp_bits(((coefs.c1 as int) - 1) as i64, k1, w1)
    }
}

pub open spec fn decode_lossless_ar2_q4_spec(bb: Seq<nat>, p: int) -> Option<(Ar2Coefs, int)> {
    if p < 0 || p >= bb.len() {
        None
    } else if bb[p] == 0 {
        Some((Ar2Coefs { c1: 0, c2: 0 }, p + 1))
    } else {
        match decode_signed_subexp_spec(bb, p + 1, 3, 5) {
            None => None,
            Some((c2_64, p1)) => {
                let c2 = c2_64 as i32;
                if c2 < -15 || c2 > 15 {
                    None
                } else if c2 == 15 {
                    Some((Ar2Coefs { c1: 0, c2: 15 }, p1))
                } else {
                    let w1 = ar2_c1_width_spec(c2);
                    let k1: u32 = if w1 <= 5 { (w1 - 1) as u32 } else { 4u32 };
                    match decode_signed_subexp_spec(bb, p1, k1, w1) {
                        None => None,
                        Some((c1_m1, p2)) => {
                            let c1 = (c1_m1 + 1) as i32;
                            let s = sanitize_ar2_spec(c1, c2);
                            if s.c1 != c1 || s.c2 != c2 {
                                None
                            } else {
                                Some((s, p2))
                            }
                        }
                    }
                }
            }
        }
    }
}

#[inline]
pub(crate) fn write_lossless_ar2_q4(writer: &mut BitWriter, coefs: Ar2Coefs)
    requires
        old(writer).wf(),
        coefs.is_valid_q4(),
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits() + lossless_ar2_q4_bits(coefs),
{
    if coefs.c1 == 0 && coefs.c2 == 0 {
        writer.write_bit(false);
        return;
    }
    writer.write_bit(true);
    write_signed_subexp(writer, coefs.c2 as i64, 3, 5);
    if coefs.c2 != 15 {
        let w1 = ar2_c1_width(coefs.c2);
        let k1 = ar2_c1_k(w1);
        write_signed_subexp(writer, (coefs.c1 - 1) as i64, k1, w1);
    }
}

#[inline]
pub(crate) fn read_lossless_ar2_q4(
    reader: &mut BitReader<'_>,
) -> (res: Result<Ar2Coefs, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match decode_lossless_ar2_q4_spec(bytes_bits(old(reader).data_spec()), old(reader).pos() as int) {
            Some((c, end)) => res == Ok(c) && final(reader).pos() as int == end && c.is_valid_q4(),
            None => res.is_err(),
        },
{
    proof { lemma_bytes_bits(reader.data_spec()); }
    if !reader.read_bit()? {
        return Ok(Ar2Coefs { c1: 0, c2: 0 });
    }
    let c2_64 = read_signed_subexp(reader, 3, 5)?;
    proof {
        assert(in_signed_width(c2_64, 5) ==> (-16i64 <= c2_64 && c2_64 <= 15i64))
            by (bit_vector);
    }
    let c2 = c2_64 as i32;
    if c2 == -16 {
        return Err(LpcodecError::InvalidHeader("c2 = -16 out of lossless Q4 triangle"));
    }
    let c1 = if c2 == 15 {
        0i32
    } else {
        let w1 = ar2_c1_width(c2);
        let k1 = ar2_c1_k(w1);
        let c1_m1 = read_signed_subexp(reader, k1, w1)?;
        proof {
            if w1 == 2 {
                assert(in_signed_width(c1_m1, 2) ==> (-2i64 <= c1_m1 && c1_m1 <= 1i64)) by (bit_vector);
            } else if w1 == 3 {
                assert(in_signed_width(c1_m1, 3) ==> (-4i64 <= c1_m1 && c1_m1 <= 3i64)) by (bit_vector);
            } else if w1 == 4 {
                assert(in_signed_width(c1_m1, 4) ==> (-8i64 <= c1_m1 && c1_m1 <= 7i64)) by (bit_vector);
            } else if w1 == 5 {
                assert(in_signed_width(c1_m1, 5) ==> (-16i64 <= c1_m1 && c1_m1 <= 15i64)) by (bit_vector);
            } else {
                assert(in_signed_width(c1_m1, 6) ==> (-32i64 <= c1_m1 && c1_m1 <= 31i64)) by (bit_vector);
            }
        }
        (c1_m1 as i32) + 1
    };
    let s = sanitize_ar2(c1, c2);
    if s.c1 != c1 || s.c2 != c2 {
        return Err(LpcodecError::InvalidHeader("unstable lossless Q4 AR(2) coefs"));
    }
    Ok(s)
}

pub proof fn lemma_lossless_ar2_q4_prefix_roundtrip(bb: Seq<nat>, p: int, coefs: Ar2Coefs)
    requires
        coefs.is_valid_q4(),
        0 <= p,
        p + lossless_ar2_q4_bits(coefs).len() <= bb.len(),
        bb.subrange(p, p + lossless_ar2_q4_bits(coefs).len()) == lossless_ar2_q4_bits(coefs),
    ensures
        decode_lossless_ar2_q4_spec(bb, p) == Some((coefs, p + lossless_ar2_q4_bits(coefs).len())),
{
    let cw = lossless_ar2_q4_bits(coefs);
    assert(bb[p] == cw[0]);
    if coefs.c1 == 0 && coefs.c2 == 0 {
        return;
    }
    lemma_c2_fits_5(coefs.c2);
    let b_c2 = signed_subexp_bits(coefs.c2 as i64, 3, 5);
    assert(bb.subrange(p + 1, p + 1 + b_c2.len()) =~= b_c2) by {
        assert forall|i: int| 0 <= i < b_c2.len() implies bb.subrange(p + 1, p + 1 + b_c2.len())[i] == b_c2[i] by {
            assert(bb.subrange(p + 1, p + 1 + b_c2.len())[i] == cw[1 + i]);
        }
    };
    lemma_signed_subexp_prefix_roundtrip(bb, p + 1, coefs.c2 as i64, 3, 5);
    if coefs.c2 == 15 {
        assert(coefs.c1 == 0);
        return;
    }
    lemma_c1_minus_1_fits_w1(coefs.c1, coefs.c2);
    let w1 = ar2_c1_width_spec(coefs.c2);
    let k1: u32 = if w1 <= 5 { (w1 - 1) as u32 } else { 4u32 };
    let b_c1 = signed_subexp_bits(((coefs.c1 as int) - 1) as i64, k1, w1);
    let p1 = p + 1 + b_c2.len();
    assert(bb.subrange(p1, p1 + b_c1.len()) =~= b_c1) by {
        assert forall|i: int| 0 <= i < b_c1.len() implies bb.subrange(p1, p1 + b_c1.len())[i] == b_c1[i] by {
            assert(bb.subrange(p1, p1 + b_c1.len())[i] == cw[1 + b_c2.len() + i]);
        }
    };
    lemma_signed_subexp_prefix_roundtrip(bb, p1, ((coefs.c1 as int) - 1) as i64, k1, w1);
}

pub open spec fn dither_ar2_q4_bits(coefs: Ar2Coefs) -> Seq<nat> {
    if coefs.c2 == 15 || coefs.c2 == -16 {
        signed_subexp_bits(coefs.c2 as i64, 3, 5)
    } else {
        let w1 = ar2_c1_width_spec(coefs.c2);
        let k1: u32 = if w1 <= 5 { (w1 - 1) as u32 } else { 4u32 };
        signed_subexp_bits(coefs.c2 as i64, 3, 5)
            + signed_subexp_bits(((coefs.c1 as int) - 1) as i64, k1, w1)
    }
}

pub open spec fn decode_dither_ar2_q4_spec(bb: Seq<nat>, p: int) -> Option<(Ar2Coefs, int)> {
    match decode_signed_subexp_spec(bb, p, 3, 5) {
        None => None,
        Some((c2_64, p1)) => {
            let c2 = c2_64 as i32;
            if c2 == 15 {
                Some((Ar2Coefs { c1: 0, c2: 15 }, p1))
            } else if c2 == -16 {
                Some((Ar2Coefs { c1: 32, c2: -16i32 }, p1))
            } else {
                let w1 = ar2_c1_width_spec(c2);
                let k1: u32 = if w1 <= 5 { (w1 - 1) as u32 } else { 4u32 };
                match decode_signed_subexp_spec(bb, p1, k1, w1) {
                    None => None,
                    Some((c1_m1, p2)) => {
                        let c1 = (c1_m1 + 1) as i32;
                        let s = sanitize_dither_ar2_q4_spec(c1, c2);
                        if s.c1 != c1 || s.c2 != c2 {
                            None
                        } else {
                            Some((s, p2))
                        }
                    }
                }
            }
        }
    }
}

#[inline]
pub(crate) fn write_dither_ar2_q4(writer: &mut BitWriter, coefs: Ar2Coefs)
    requires
        old(writer).wf(),
        is_valid_dither_q4_spec(coefs),
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits() + dither_ar2_q4_bits(coefs),
{
    write_signed_subexp(writer, coefs.c2 as i64, 3, 5);
    if coefs.c2 != 15 && coefs.c2 != -16 {
        let w1 = ar2_c1_width(coefs.c2);
        let k1 = ar2_c1_k(w1);
        write_signed_subexp(writer, (coefs.c1 - 1) as i64, k1, w1);
    }
}

#[inline]
pub(crate) fn read_dither_ar2_q4(
    reader: &mut BitReader<'_>,
) -> (res: Result<Ar2Coefs, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match decode_dither_ar2_q4_spec(bytes_bits(old(reader).data_spec()), old(reader).pos() as int) {
            Some((c, end)) => res == Ok(c) && final(reader).pos() as int == end && is_valid_dither_q4_spec(c),
            None => res.is_err(),
        },
{
    let c2_64 = read_signed_subexp(reader, 3, 5)?;
    proof {
        assert(in_signed_width(c2_64, 5) ==> (-16i64 <= c2_64 && c2_64 <= 15i64))
            by (bit_vector);
    }
    let c2 = c2_64 as i32;
    let c1 = if c2 == 15 {
        0i32
    } else if c2 == -16 {
        32i32
    } else {
        let w1 = ar2_c1_width(c2);
        let k1 = ar2_c1_k(w1);
        let c1_m1 = read_signed_subexp(reader, k1, w1)?;
        proof {
            if w1 == 2 {
                assert(in_signed_width(c1_m1, 2) ==> (-2i64 <= c1_m1 && c1_m1 <= 1i64)) by (bit_vector);
            } else if w1 == 3 {
                assert(in_signed_width(c1_m1, 3) ==> (-4i64 <= c1_m1 && c1_m1 <= 3i64)) by (bit_vector);
            } else if w1 == 4 {
                assert(in_signed_width(c1_m1, 4) ==> (-8i64 <= c1_m1 && c1_m1 <= 7i64)) by (bit_vector);
            } else if w1 == 5 {
                assert(in_signed_width(c1_m1, 5) ==> (-16i64 <= c1_m1 && c1_m1 <= 15i64)) by (bit_vector);
            } else {
                assert(in_signed_width(c1_m1, 6) ==> (-32i64 <= c1_m1 && c1_m1 <= 31i64)) by (bit_vector);
            }
        }
        (c1_m1 as i32) + 1
    };
    let s = sanitize_dither_ar2_q4(c1, c2);
    if s.c1 != c1 || s.c2 != c2 {
        return Err(LpcodecError::InvalidHeader(
            "unstable dither-conditioned Q4 coefs",
        ));
    }
    Ok(s)
}

pub proof fn lemma_dither_ar2_q4_prefix_roundtrip(bb: Seq<nat>, p: int, coefs: Ar2Coefs)
    requires
        is_valid_dither_q4_spec(coefs),
        0 <= p,
        p + dither_ar2_q4_bits(coefs).len() <= bb.len(),
        bb.subrange(p, p + dither_ar2_q4_bits(coefs).len()) == dither_ar2_q4_bits(coefs),
    ensures
        decode_dither_ar2_q4_spec(bb, p) == Some((coefs, p + dither_ar2_q4_bits(coefs).len())),
{
    let cw = dither_ar2_q4_bits(coefs);
    lemma_c2_fits_5(coefs.c2);
    let b_c2 = signed_subexp_bits(coefs.c2 as i64, 3, 5);
    assert(bb.subrange(p, p + b_c2.len()) =~= b_c2) by {
        assert forall|i: int| 0 <= i < b_c2.len() implies bb.subrange(p, p + b_c2.len())[i] == b_c2[i] by {
            assert(bb.subrange(p, p + b_c2.len())[i] == cw[i]);
        }
    };
    lemma_signed_subexp_prefix_roundtrip(bb, p, coefs.c2 as i64, 3, 5);
    if coefs.c2 == 15 {
        assert(coefs.c1 == 0);
        return;
    }
    if coefs.c2 == -16 {
        assert(coefs.c1 == 32);
        return;
    }
    lemma_c1_minus_1_fits_w1(coefs.c1, coefs.c2);
    let w1 = ar2_c1_width_spec(coefs.c2);
    let k1: u32 = if w1 <= 5 { (w1 - 1) as u32 } else { 4u32 };
    let b_c1 = signed_subexp_bits(((coefs.c1 as int) - 1) as i64, k1, w1);
    let p1 = p + b_c2.len();
    assert(bb.subrange(p1, p1 + b_c1.len()) =~= b_c1) by {
        assert forall|i: int| 0 <= i < b_c1.len() implies bb.subrange(p1, p1 + b_c1.len())[i] == b_c1[i] by {
            assert(bb.subrange(p1, p1 + b_c1.len())[i] == cw[b_c2.len() + i]);
        }
    };
    lemma_signed_subexp_prefix_roundtrip(bb, p1, ((coefs.c1 as int) - 1) as i64, k1, w1);
}

// =========================================================================
// 3. Division-free `StepDownLut31B`, `EMA(1..=3)`, and `ShortGapKalman` predictors
// =========================================================================

pub(crate) const STEPDOWN_RECIP_31B: [u8; 31] = [
    17, 17, 18, 18, 19, 20, 20, 21, 22, 23, 24, 26, 27, 28, 30, 32, 34, 37, 39, 43, 47, 51, 57, 64,
    73, 85, 102, 128, 171, 255, 0,
];

pub open spec fn stepdown_recip_31b_spec(idx: int) -> i32 {
    if idx == 0 { 17 } else if idx == 1 { 17 } else if idx == 2 { 18 } else if idx == 3 { 18 }
    else if idx == 4 { 19 } else if idx == 5 { 20 } else if idx == 6 { 20 } else if idx == 7 { 21 }
    else if idx == 8 { 22 } else if idx == 9 { 23 } else if idx == 10 { 24 } else if idx == 11 { 26 }
    else if idx == 12 { 27 } else if idx == 13 { 28 } else if idx == 14 { 30 } else if idx == 15 { 32 }
    else if idx == 16 { 34 } else if idx == 17 { 37 } else if idx == 18 { 39 } else if idx == 19 { 43 }
    else if idx == 20 { 47 } else if idx == 21 { 51 } else if idx == 22 { 57 } else if idx == 23 { 64 }
    else if idx == 24 { 73 } else if idx == 25 { 85 } else if idx == 26 { 102 } else if idx == 27 { 128 }
    else if idx == 28 { 171 } else if idx == 29 { 255 } else { 0 }
}

pub open spec fn stepdown_ar2_lut31b_spec(coefs: Ar2Coefs) -> i32 {
    if coefs.c1 == 16 && coefs.c2 == 0 {
        16i32
    } else if coefs.c1 == 0 {
        0i32
    } else {
        let c1: i32 = if coefs.c1 < -30i32 { -30i32 } else if coefs.c1 > 30i32 { 30i32 } else { coefs.c1 };
        let c2: i32 = if coefs.c2 < -15i32 { -15i32 } else if coefs.c2 > 15i32 { 15i32 } else { coefs.c2 };
        let r: i32 = stepdown_recip_31b_spec((c2 as int) + 15);
        let q: i32 = if c1 >= 0 {
            (((c1 as int) * (r as int) + 16) / 32) as i32
        } else {
            (-((((-c1 as int) * (r as int) + 16) / 32))) as i32
        };
        if q < -15i32 { -15i32 } else if q > 15i32 { 15i32 } else { q }
    }
}

#[inline]
fn stepdown_recip_31b_exec(idx: usize) -> (r: i32)
    requires
        idx < 31,
    ensures
        r == stepdown_recip_31b_spec(idx as int),
        0 <= r <= 255,
{
    match idx {
        0 | 1 => 17,
        2 | 3 => 18,
        4 => 19,
        5 | 6 => 20,
        7 => 21,
        8 => 22,
        9 => 23,
        10 => 24,
        11 => 26,
        12 => 27,
        13 => 28,
        14 => 30,
        15 => 32,
        16 => 34,
        17 => 37,
        18 => 39,
        19 => 43,
        20 => 47,
        21 => 51,
        22 => 57,
        23 => 64,
        24 => 73,
        25 => 85,
        26 => 102,
        27 => 128,
        28 => 171,
        29 => 255,
        _ => 0,
    }
}

#[inline]
pub(crate) fn stepdown_ar2_lut31b(coefs: Ar2Coefs) -> (a1: i32)
    ensures
        a1 == stepdown_ar2_lut31b_spec(coefs),
        -15 <= a1 <= 16,
{
    if coefs.c1 == 16 && coefs.c2 == 0 {
        return 16;
    }
    if coefs.c1 == 0 {
        return 0;
    }
    let c1: i32 = if coefs.c1 < -30 {
        -30
    } else if coefs.c1 > 30 {
        30
    } else {
        coefs.c1
    };
    let c2: i32 = if coefs.c2 < -15 {
        -15
    } else if coefs.c2 > 15 {
        15
    } else {
        coefs.c2
    };
    let idx: usize = (c2 + 15) as usize;
    let r: i32 = stepdown_recip_31b_exec(idx);
    let q: i32 = if c1 >= 0 {
        proof {
            assert(0 <= (c1 as int) * (r as int) <= 7650) by (nonlinear_arith)
                requires 0 <= c1 <= 30, 0 <= r <= 255;
        }
        let num: i32 = c1 * r + 16;
        proof {
            assert((num >> 5u32) as int == (num as int) / 32) by (bit_vector)
                requires 0 <= num <= 8000i32;
        }
        num >> 5
    } else {
        let pos_c1: i32 = -c1;
        proof {
            assert(0 <= (pos_c1 as int) * (r as int) <= 7650) by (nonlinear_arith)
                requires 0 <= pos_c1 <= 30, 0 <= r <= 255;
        }
        let num: i32 = pos_c1 * r + 16;
        proof {
            assert((num >> 5u32) as int == (num as int) / 32) by (bit_vector)
                requires 0 <= num <= 8000i32;
        }
        -(num >> 5)
    };
    if q < -15 {
        -15
    } else if q > 15 {
        15
    } else {
        q
    }
}

pub open spec fn trunc_div_pos_spec(num: int, denom: int) -> int {
    if num >= 0 {
        num / denom
    } else {
        -((-num) / denom)
    }
}

/// Truncating Q4 AR(2) step used during `ShortGapKalman` `nodata` free-run (`gap <= 2`).
pub open spec fn predict_ar2_trunc_q4_spec(d1: i64, d2: i64, coefs: Ar2Coefs, width: u32) -> i64 {
    let c1_eff: int = if coefs.c1 == 16 && coefs.c2 == 0 { 15 } else { coefs.c1 as int };
    let num: int = c1_eff * (d1 as int) + (coefs.c2 as int) * (d2 as int);
    sat_signed_spec(trunc_div_pos_spec(num, 16) as i128, width)
}

#[inline]
pub(crate) fn predict_ar2_trunc_q4(d1: i64, d2: i64, coefs: Ar2Coefs, width: u32) -> (res: i64)
    requires
        1 <= width <= 64,
        -32 <= coefs.c1 <= 32,
        -16 <= coefs.c2 <= 16,
    ensures
        in_signed_width(res, width),
        res == predict_ar2_trunc_q4_spec(d1, d2, coefs, width),
{
    let c1_eff: i128 = if coefs.c1 == 16 && coefs.c2 == 0 {
        15
    } else {
        coefs.c1 as i128
    };
    proof {
        assert(
            -0x40_0000_0000_0000_0000i128 <= c1_eff * (d1 as i128)
                && c1_eff * (d1 as i128) <= 0x40_0000_0000_0000_0000i128
                && -0x20_0000_0000_0000_0000i128 <= (coefs.c2 as i128) * (d2 as i128)
                && (coefs.c2 as i128) * (d2 as i128) <= 0x20_0000_0000_0000_0000i128
        ) by (nonlinear_arith)
            requires
                -32 <= c1_eff <= 32,
                -16 <= coefs.c2 <= 16,
                i64::MIN <= d1 <= i64::MAX,
                i64::MIN <= d2 <= i64::MAX;
    }
    let num: i128 = c1_eff * (d1 as i128) + (coefs.c2 as i128) * (d2 as i128);
    let q: i128 = if num >= 0 {
        num / 16
    } else {
        let pos: i128 = -num;
        -(pos / 16)
    };
    sat_signed(q, width)
}

/// Shared deterministic Revision-0 Anchor + Delta + Q4 AR(2) predictor state (`StepDownLut31B` +
/// `ZeroReset` or `ShortGapKalman`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaAr2Rev0State {
    pub level: i64,
    pub pre_gap_level: i64,
    pub d1: i64,
    pub d2: i64,
    pub gap: u32,
    pub delta_lags: u8,
    pub coefs: Ar2Coefs,
    pub a1: i32,
    pub width: u32,
    pub short_gap_kalman: bool,
}

impl DeltaAr2Rev0State {
    pub open spec fn wf(self) -> bool {
        1 <= self.width <= 64
            && -32 <= self.coefs.c1 <= 32
            && -16 <= self.coefs.c2 <= 16
            && -16 <= self.a1 <= 16
            && self.delta_lags <= 2
    }

    pub open spec fn new_spec(
        anchor: i64,
        coefs: Ar2Coefs,
        width: u32,
        short_gap_kalman: bool,
    ) -> Self {
        Self {
            level: anchor,
            pre_gap_level: anchor,
            d1: 0,
            d2: 0,
            gap: 0,
            delta_lags: 0,
            coefs,
            a1: stepdown_ar2_lut31b_spec(coefs),
            width,
            short_gap_kalman,
        }
    }

    #[inline]
    pub(crate) fn new(
        anchor: i64,
        coefs: Ar2Coefs,
        width: u32,
        short_gap_kalman: bool,
    ) -> (res: Self)
        requires
            1 <= width <= 64,
            -32 <= coefs.c1 <= 32,
            -16 <= coefs.c2 <= 16,
        ensures
            res.wf(),
            res.width == width,
            res == Self::new_spec(anchor, coefs, width, short_gap_kalman),
    {
        let a1 = stepdown_ar2_lut31b(coefs);
        Self {
            level: anchor,
            pre_gap_level: anchor,
            d1: 0,
            d2: 0,
            gap: 0,
            delta_lags: 0,
            coefs,
            a1,
            width,
            short_gap_kalman,
        }
    }

    pub open spec fn predict_next_delta_spec(self) -> i64 {
        if self.delta_lags == 0 {
            0
        } else if self.delta_lags == 1 {
            predict_gain_spec(self.d1, self.a1, self.width)
        } else {
            predict_ar2_spec(self.d1, self.d2, self.coefs, self.width)
        }
    }

    pub open spec fn after_valid_spec(self, sample: i64, pred_delta: i64, residual: i64) -> Self {
        let (new_d1, next_lags): (i64, u8) = if self.gap == 0 {
            let nl: u8 = if self.delta_lags == 0 { 1 } else { 2 };
            (wrap_add_spec(pred_delta, residual, self.width), nl)
        } else if !self.short_gap_kalman || self.gap > 2 {
            (0, 0)
        } else {
            let step_corr: int = trunc_div_pos_spec(residual as int, (self.gap as int) + 1);
            let nl: u8 = if self.delta_lags == 0 { 1 } else { 2 };
            (sat_signed_spec(((pred_delta as int) + step_corr) as i128, self.width), nl)
        };
        Self {
            level: sample,
            pre_gap_level: sample,
            d1: new_d1,
            d2: self.d1,
            gap: 0,
            delta_lags: next_lags,
            coefs: self.coefs,
            a1: self.a1,
            width: self.width,
            short_gap_kalman: self.short_gap_kalman,
        }
    }

    #[inline]
    fn predict_next_delta(&self) -> (res: i64)
        requires
            self.wf(),
        ensures
            res == self.predict_next_delta_spec(),
    {
        if self.delta_lags == 0 {
            0
        } else if self.delta_lags == 1 {
            predict_gain(self.d1, self.a1, self.width)
        } else {
            predict_ar2(self.d1, self.d2, self.coefs, self.width)
        }
    }

    #[inline]
    fn update_after_valid(&mut self, sample: i64, pred_delta: i64, residual: i64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            *final(self) == old(self).after_valid_spec(sample, pred_delta, residual),
    {
        let (new_d1, next_lags): (i64, u8) = if self.gap == 0 {
            let nl: u8 = if self.delta_lags == 0 { 1 } else { 2 };
            (wrap_add(pred_delta, residual, self.width), nl)
        } else if !self.short_gap_kalman || self.gap > 2 {
            (0, 0)
        } else {
            let denom: i128 = (self.gap as i128) + 1;
            let r128: i128 = residual as i128;
            let step_corr: i128 = if r128 >= 0 {
                r128 / denom
            } else {
                let pos: i128 = -r128;
                -(pos / denom)
            };
            proof {
                assert(-(i64::MAX as int) - 1 <= step_corr <= (i64::MAX as int) + 1) by (nonlinear_arith)
                    requires
                        denom >= 1,
                        step_corr as int == (if r128 >= 0 { (r128 as int) / (denom as int) } else { -((-(r128 as int)) / (denom as int)) }),
                        i64::MIN as int <= r128 <= i64::MAX as int;
            }
            let nl: u8 = if self.delta_lags == 0 { 1 } else { 2 };
            (sat_signed((pred_delta as i128) + step_corr, self.width), nl)
        };
        self.d2 = self.d1;
        self.d1 = new_d1;
        self.delta_lags = next_lags;
        self.level = sample;
        self.pre_gap_level = sample;
        self.gap = 0;
    }

    #[inline]
    pub(crate) fn encode_valid(&mut self, sample: i64) -> (residual: i64)
        requires
            old(self).wf(),
            in_signed_width(sample, old(self).width),
        ensures
            final(self).wf(),
            in_signed_width(residual, old(self).width),
            ({
                let pd = old(self).predict_next_delta_spec();
                let pl = wrap_add_spec(old(self).level, pd, old(self).width);
                residual == wrap_sub_spec(sample, pl, old(self).width)
                    && *final(self) == old(self).after_valid_spec(sample, pd, residual)
            }),
    {
        let pd = self.predict_next_delta();
        let pl = wrap_add(self.level, pd, self.width);
        let residual = wrap_sub(sample, pl, self.width);
        self.update_after_valid(sample, pd, residual);
        residual
    }

    #[inline]
    pub(crate) fn decode_valid(&mut self, residual: i64) -> (sample: i64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            in_signed_width(sample, old(self).width),
            ({
                let pd = old(self).predict_next_delta_spec();
                let pl = wrap_add_spec(old(self).level, pd, old(self).width);
                sample == wrap_add_spec(pl, residual, old(self).width)
                    && *final(self) == old(self).after_valid_spec(sample, pd, residual)
            }),
    {
        let pd = self.predict_next_delta();
        let pl = wrap_add(self.level, pd, self.width);
        let sample = wrap_add(pl, residual, self.width);
        self.update_after_valid(sample, pd, residual);
        sample
    }

    pub open spec fn after_nodata_spec(self) -> Self {
        let pgl: i64 = if self.gap == 0 { self.level } else { self.pre_gap_level };
        let ng: u32 = if self.gap == u32::MAX { u32::MAX } else { (self.gap + 1) as u32 };
        if !self.short_gap_kalman {
            Self { pre_gap_level: pgl, gap: ng, d1: 0, d2: 0, delta_lags: 0, ..self }
        } else if ng > 2 {
            Self { level: pgl, pre_gap_level: pgl, gap: ng, d1: 0, d2: 0, delta_lags: 0, ..self }
        } else {
            let nl: u8 = if self.delta_lags > 0 { 2 } else { self.delta_lags };
            if self.d1 == 0 && self.d2 == 0 {
                Self { pre_gap_level: pgl, gap: ng, delta_lags: nl, ..self }
            } else {
                let pd = predict_ar2_trunc_q4_spec(self.d1, self.d2, self.coefs, self.width);
                let lv = sat_signed_spec(((self.level as int) + (pd as int)) as i128, self.width);
                Self { level: lv, pre_gap_level: pgl, gap: ng, d1: pd, d2: self.d1, delta_lags: nl, ..self }
            }
        }
    }

    #[inline]
    pub(crate) fn on_nodata(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).width == old(self).width,
            *final(self) == old(self).after_nodata_spec(),
    {
        if self.gap == 0 {
            self.pre_gap_level = self.level;
        }
        self.gap = if self.gap == u32::MAX { u32::MAX } else { self.gap + 1 };
        if !self.short_gap_kalman {
            self.d1 = 0;
            self.d2 = 0;
            self.delta_lags = 0;
        } else if self.gap > 2 {
            self.level = self.pre_gap_level;
            self.d1 = 0;
            self.d2 = 0;
            self.delta_lags = 0;
        } else {
            if self.delta_lags > 0 {
                self.delta_lags = 2;
            }
            if self.d1 == 0 && self.d2 == 0 {
                return;
            }
            let pd = predict_ar2_trunc_q4(self.d1, self.d2, self.coefs, self.width);
            self.level = sat_signed((self.level as i128) + (pd as i128), self.width);
            self.d2 = self.d1;
            self.d1 = pd;
        }
    }
}

pub proof fn lemma_delta_ar2_rev0_step_roundtrip(st: DeltaAr2Rev0State, sample: i64)
    requires
        st.wf(),
        in_signed_width(sample, st.width),
    ensures
        ({
            let pd = st.predict_next_delta_spec();
            let pl = wrap_add_spec(st.level, pd, st.width);
            let r = wrap_sub_spec(sample, pl, st.width);
            wrap_add_spec(pl, r, st.width) == sample
        }),
{
    let pd = st.predict_next_delta_spec();
    let pl = wrap_add_spec(st.level, pd, st.width);
    crate::subexp::lemma_wrap_add_sub_inverse(sample, pl, st.width);
}

/// Shared deterministic Revision-0 non-differenced Q4 AR(2) state (`StepDownLut31B` +
/// `ZeroReset` or `ShortGapKalman`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ar2Rev0State {
    pub x1: i64,
    pub x2: i64,
    pub gap: u32,
    pub lags: u8,
    pub coefs: Ar2Coefs,
    pub a1: i32,
    pub width: u32,
    pub short_gap_kalman: bool,
}

impl Ar2Rev0State {
    pub open spec fn wf(self) -> bool {
        1 <= self.width <= 64
            && -32 <= self.coefs.c1 <= 32
            && -16 <= self.coefs.c2 <= 16
            && -16 <= self.a1 <= 16
            && self.lags <= 2
    }

    pub open spec fn new_spec(coefs: Ar2Coefs, width: u32, short_gap_kalman: bool) -> Self {
        Self {
            x1: 0,
            x2: 0,
            gap: 0,
            lags: 0,
            coefs,
            a1: stepdown_ar2_lut31b_spec(coefs),
            width,
            short_gap_kalman,
        }
    }

    #[inline]
    pub(crate) fn new(coefs: Ar2Coefs, width: u32, short_gap_kalman: bool) -> (res: Self)
        requires
            1 <= width <= 64,
            -32 <= coefs.c1 <= 32,
            -16 <= coefs.c2 <= 16,
        ensures
            res.wf(),
            res.width == width,
            res == Self::new_spec(coefs, width, short_gap_kalman),
    {
        let a1 = stepdown_ar2_lut31b(coefs);
        Self {
            x1: 0,
            x2: 0,
            gap: 0,
            lags: 0,
            coefs,
            a1,
            width,
            short_gap_kalman,
        }
    }

    pub open spec fn predict_next_spec(self) -> i64 {
        if self.lags == 0 {
            0
        } else if self.lags == 1 {
            predict_gain_spec(self.x1, self.a1, self.width)
        } else {
            predict_ar2_spec(self.x1, self.x2, self.coefs, self.width)
        }
    }

    pub open spec fn after_valid_spec(self, sample: i64, residual: i64) -> Self {
        let snapped = self.short_gap_kalman && self.gap > 2;
        let adj_x1: i64 = if self.gap == 0 {
            self.x1
        } else if self.short_gap_kalman && !snapped {
            let c1: int = self.coefs.c1 as int;
            let c2: int = self.coefs.c2 as int;
            if self.gap == 1 {
                let denom: int = 256 + c1 * c1;
                let corr: int = trunc_div_pos_spec((residual as int) * (16 * c1), denom);
                sat_signed_spec(((self.x1 as int) + corr) as i128, self.width)
            } else {
                let raw_d: int = 16 - c2;
                let denom: int = if raw_d < 1 { 1 } else { raw_d };
                let q: int = trunc_div_pos_spec((sample as int) * c1, denom);
                sat_signed_spec(q as i128, self.width)
            }
        } else {
            0
        };
        let next_lags: u8 = if self.gap == 0 {
            if self.lags == 0 { 1 } else { 2 }
        } else if !self.short_gap_kalman || snapped {
            1
        } else if self.lags == 0 {
            1
        } else {
            2
        };
        Self {
            x1: sample,
            x2: adj_x1,
            gap: 0,
            lags: next_lags,
            coefs: self.coefs,
            a1: self.a1,
            width: self.width,
            short_gap_kalman: self.short_gap_kalman,
        }
    }

    #[inline]
    fn predict_next(&self) -> (res: i64)
        requires
            self.wf(),
        ensures
            res == self.predict_next_spec(),
    {
        if self.lags == 0 {
            0
        } else if self.lags == 1 {
            predict_gain(self.x1, self.a1, self.width)
        } else {
            predict_ar2(self.x1, self.x2, self.coefs, self.width)
        }
    }

    #[inline]
    fn update_after_valid(&mut self, sample: i64, residual: i64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            *final(self) == old(self).after_valid_spec(sample, residual),
    {
        let snapped = self.short_gap_kalman && self.gap > 2;
        let adj_x1: i64 = if self.gap == 0 {
            self.x1
        } else if self.short_gap_kalman && !snapped {
            let c1: i128 = self.coefs.c1 as i128;
            let c2: i128 = self.coefs.c2 as i128;
            if self.gap == 1 {
                let prod_c: i128 = 16 * c1;
                proof {
                    assert(0 <= c1 * c1 <= 1024i128) by (nonlinear_arith)
                        requires -32 <= c1 <= 32;
                    assert(-512 <= prod_c <= 512);
                    assert(
                        -0x400_0000_0000_0000_0000i128 <= (residual as i128) * prod_c
                        && (residual as i128) * prod_c <= 0x400_0000_0000_0000_0000i128
                    ) by (nonlinear_arith)
                        requires -512 <= prod_c <= 512, i64::MIN <= residual <= i64::MAX;
                }
                let denom: i128 = 256 + c1 * c1;
                let num: i128 = (residual as i128) * prod_c;
                let corr: i128 = if num >= 0 {
                    let qpos: i128 = num / denom;
                    proof {
                        assert(0 <= qpos <= 0x10_0000_0000_0000_0000i128) by (nonlinear_arith)
                            requires
                                denom >= 256,
                                0 <= num <= 0x400_0000_0000_0000_0000i128,
                                qpos == num / denom;
                    }
                    qpos
                } else {
                    let pos: i128 = -num;
                    let qpos: i128 = pos / denom;
                    proof {
                        assert(0 <= qpos <= 0x10_0000_0000_0000_0000i128) by (nonlinear_arith)
                            requires
                                denom >= 256,
                                0 <= pos <= 0x400_0000_0000_0000_0000i128,
                                qpos == pos / denom;
                    }
                    -qpos
                };
                sat_signed((self.x1 as i128) + corr, self.width)
            } else {
                proof {
                    assert(
                        -0x40_0000_0000_0000_0000i128 <= (sample as i128) * c1
                        && (sample as i128) * c1 <= 0x40_0000_0000_0000_0000i128
                    ) by (nonlinear_arith)
                        requires -32 <= c1 <= 32, i64::MIN <= sample <= i64::MAX;
                }
                let raw_d: i128 = 16 - c2;
                let denom: i128 = if raw_d < 1 { 1 } else { raw_d };
                let num: i128 = (sample as i128) * c1;
                let q: i128 = if num >= 0 {
                    num / denom
                } else {
                    let pos: i128 = -num;
                    -(pos / denom)
                };
                sat_signed(q, self.width)
            }
        } else {
            0
        };
        let next_lags: u8 = if self.gap == 0 {
            if self.lags == 0 { 1 } else { 2 }
        } else if !self.short_gap_kalman || snapped {
            1
        } else if self.lags == 0 {
            1
        } else {
            2
        };
        self.x2 = adj_x1;
        self.x1 = sample;
        self.lags = next_lags;
        self.gap = 0;
    }

    #[inline]
    pub(crate) fn encode_valid(&mut self, sample: i64) -> (residual: i64)
        requires
            old(self).wf(),
            in_signed_width(sample, old(self).width),
        ensures
            final(self).wf(),
            in_signed_width(residual, old(self).width),
            ({
                let pred = old(self).predict_next_spec();
                residual == wrap_sub_spec(sample, pred, old(self).width)
                    && *final(self) == old(self).after_valid_spec(sample, residual)
            }),
    {
        let pred = self.predict_next();
        let residual = wrap_sub(sample, pred, self.width);
        self.update_after_valid(sample, residual);
        residual
    }

    #[inline]
    pub(crate) fn decode_valid(&mut self, residual: i64) -> (sample: i64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            in_signed_width(sample, old(self).width),
            ({
                let pred = old(self).predict_next_spec();
                sample == wrap_add_spec(pred, residual, old(self).width)
                    && *final(self) == old(self).after_valid_spec(sample, residual)
            }),
    {
        let pred = self.predict_next();
        let sample = wrap_add(pred, residual, self.width);
        self.update_after_valid(sample, residual);
        sample
    }

    pub open spec fn after_nodata_spec(self) -> Self {
        let ng: u32 = if self.gap == u32::MAX { u32::MAX } else { (self.gap + 1) as u32 };
        if !self.short_gap_kalman || ng > 2 {
            Self { gap: ng, x1: 0, x2: 0, lags: 0, ..self }
        } else {
            let nl: u8 = if self.lags > 0 { 2 } else { self.lags };
            if self.x1 == 0 && self.x2 == 0 {
                Self { gap: ng, lags: nl, ..self }
            } else {
                let pred = predict_ar2_trunc_q4_spec(self.x1, self.x2, self.coefs, self.width);
                Self { gap: ng, lags: nl, x1: pred, x2: self.x1, ..self }
            }
        }
    }

    #[inline]
    pub(crate) fn on_nodata(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).width == old(self).width,
            *final(self) == old(self).after_nodata_spec(),
    {
        self.gap = if self.gap == u32::MAX { u32::MAX } else { self.gap + 1 };
        if !self.short_gap_kalman || self.gap > 2 {
            self.x1 = 0;
            self.x2 = 0;
            self.lags = 0;
        } else {
            if self.lags > 0 {
                self.lags = 2;
            }
            if self.x1 == 0 && self.x2 == 0 {
                return;
            }
            let pred = predict_ar2_trunc_q4(self.x1, self.x2, self.coefs, self.width);
            self.x2 = self.x1;
            self.x1 = pred;
        }
    }
}

pub proof fn lemma_ar2_rev0_step_roundtrip(st: Ar2Rev0State, sample: i64)
    requires
        st.wf(),
        in_signed_width(sample, st.width),
    ensures
        ({
            let pred = st.predict_next_spec();
            let r = wrap_sub_spec(sample, pred, st.width);
            wrap_add_spec(pred, r, st.width) == sample
        }),
{
    let pred = st.predict_next_spec();
    crate::subexp::lemma_wrap_add_sub_inverse(sample, pred, st.width);
}

/// Shift-add `EMA(1..=3)` update `s_next = s + ((yt - s) >> m)` used in `dither_cond` (overflow-free).
pub open spec fn ema_step_q8_spec(state: i64, yt: i64, m: u32) -> i64 {
    let diff: i128 = ((yt as int) - (state as int)) as i128;
    let step: i128 = diff >> m;
    ((state as int) + (step as int)) as i64
}

#[inline]
pub(crate) fn ema_step_q8(state: i64, yt: i64, m: u32) -> (res: i64)
    requires
        1 <= m <= 3,
    ensures
        res == ema_step_q8_spec(state, yt, m),
{
    let s128: i128 = state as i128;
    let y128: i128 = yt as i128;
    let diff: i128 = y128 - s128;
    let step: i128 = diff >> m;
    proof {
        assert(
            (i64::MIN as i128) <= s128 && s128 <= (i64::MAX as i128)
            && (i64::MIN as i128) <= y128 && y128 <= (i64::MAX as i128)
            && diff == sub(y128, s128)
            && step == (diff >> m)
            && 1u32 <= m && m <= 3u32
            ==> (
                (i64::MIN as i128) <= add(s128, step)
                && add(s128, step) <= (i64::MAX as i128)
            )
        ) by (bit_vector);
        assert((s128 as int) + (step as int) == add(s128, step) as int) by {
            assert(
                (i64::MIN as i128) <= s128 && s128 <= (i64::MAX as i128)
                && (i64::MIN as i128) <= y128 && y128 <= (i64::MAX as i128)
                && diff == sub(y128, s128)
                && step == (diff >> m)
                && 1u32 <= m && m <= 3u32
                ==> -(i64::MAX as i128) - 1 <= step && step <= i64::MAX as i128
            ) by (bit_vector);
        };
    }
    (s128 + step) as i64
}

// =========================================================================
// 4. Arbitrary `1..=64`-bit packed integer types & LSB bit-packing (`Rev0Dtype`)
// =========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rev0Dtype {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
    F16,
    BF16,
    IntBits(u8),
    UintBits(u8),
}

impl Rev0Dtype {
    pub open spec fn is_canonical_spec(self) -> bool {
        match self {
            Self::IntBits(w) | Self::UintBits(w) => {
                1 <= w <= 63 && w != 8 && w != 16 && w != 32
            }
            _ => true,
        }
    }

    pub open spec fn bit_width_spec(self) -> u32 {
        match self {
            Self::I8 | Self::U8 => 8,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 16,
            Self::I32 | Self::U32 | Self::F32 => 32,
            Self::I64 | Self::U64 | Self::F64 => 64,
            Self::IntBits(w) | Self::UintBits(w) => w as u32,
        }
    }

    pub open spec fn is_float_spec(self) -> bool {
        matches!(self, Self::F16 | Self::BF16 | Self::F32 | Self::F64)
    }

    pub open spec fn is_unsigned_int_spec(self) -> bool {
        matches!(
            self,
            Self::U8 | Self::U16 | Self::U32 | Self::U64 | Self::UintBits(_)
        )
    }

    pub open spec fn width_mask_spec(self) -> u64 {
        let w = self.bit_width_spec();
        if w >= 64 {
            u64::MAX
        } else {
            ((1u64 << w) - 1) as u64
        }
    }

    #[inline]
    pub(crate) const fn is_canonical(self) -> (ok: bool)
        ensures
            ok == self.is_canonical_spec(),
    {
        match self {
            Self::IntBits(w) | Self::UintBits(w) => {
                w >= 1 && w <= 63 && w != 8 && w != 16 && w != 32
            }
            _ => true,
        }
    }

    #[inline]
    pub(crate) const fn bit_width(self) -> (w: u32)
        requires
            self.is_canonical_spec(),
        ensures
            w == self.bit_width_spec(),
            1 <= w <= 64,
    {
        match self {
            Self::I8 | Self::U8 => 8,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 16,
            Self::I32 | Self::U32 | Self::F32 => 32,
            Self::I64 | Self::U64 | Self::F64 => 64,
            Self::IntBits(w) | Self::UintBits(w) => w as u32,
        }
    }

    #[inline]
    pub(crate) const fn is_float(self) -> (res: bool)
        ensures
            res == self.is_float_spec(),
    {
        matches!(self, Self::F16 | Self::BF16 | Self::F32 | Self::F64)
    }

    #[inline]
    pub(crate) const fn is_unsigned_int(self) -> (res: bool)
        ensures
            res == self.is_unsigned_int_spec(),
    {
        matches!(
            self,
            Self::U8 | Self::U16 | Self::U32 | Self::U64 | Self::UintBits(_)
        )
    }

    #[inline]
    pub(crate) const fn width_mask(self) -> (m: u64)
        requires
            self.is_canonical_spec(),
        ensures
            m == self.width_mask_spec(),
    {
        let w = self.bit_width();
        if w >= 64 {
            u64::MAX
        } else {
            proof {
                assert(1u32 <= w && w <= 63u32 ==> (1u64 << w) >= 2u64) by (bit_vector);
            }
            (1u64 << w) - 1
        }
    }

    pub open spec fn to_id_spec(self) -> u8 {
        match self {
            Self::I8 => 0,
            Self::U8 => 1,
            Self::I16 => 2,
            Self::U16 => 3,
            Self::I32 => 4,
            Self::U32 => 5,
            Self::I64 => 6,
            Self::U64 => 7,
            Self::F32 => 8,
            Self::F64 => 9,
            Self::F16 => 10,
            Self::BF16 => 11,
            Self::IntBits(_) => 12,
            Self::UintBits(_) => 13,
        }
    }

    #[inline]
    pub(crate) const fn to_id(self) -> (id: u8)
        requires
            self.is_canonical_spec(),
        ensures
            id == self.to_id_spec(),
            id <= 13,
    {
        match self {
            Self::I8 => 0,
            Self::U8 => 1,
            Self::I16 => 2,
            Self::U16 => 3,
            Self::I32 => 4,
            Self::U32 => 5,
            Self::I64 => 6,
            Self::U64 => 7,
            Self::F32 => 8,
            Self::F64 => 9,
            Self::F16 => 10,
            Self::BF16 => 11,
            Self::IntBits(_) => 12,
            Self::UintBits(_) => 13,
        }
    }

    pub open spec fn to_base_dtype_spec(self) -> Option<Dtype> {
        match self {
            Self::I8 => Some(Dtype::I8),
            Self::U8 => Some(Dtype::U8),
            Self::I16 => Some(Dtype::I16),
            Self::U16 => Some(Dtype::U16),
            Self::I32 => Some(Dtype::I32),
            Self::U32 => Some(Dtype::U32),
            Self::I64 => Some(Dtype::I64),
            Self::U64 => Some(Dtype::U64),
            Self::F32 => Some(Dtype::F32),
            Self::F64 => Some(Dtype::F64),
            Self::F16 => Some(Dtype::F16),
            Self::BF16 => Some(Dtype::BF16),
            Self::IntBits(_) | Self::UintBits(_) => None,
        }
    }

    pub open spec fn from_base_dtype_spec(d: Dtype) -> Self {
        match d {
            Dtype::I8 => Self::I8,
            Dtype::U8 => Self::U8,
            Dtype::I16 => Self::I16,
            Dtype::U16 => Self::U16,
            Dtype::I32 => Self::I32,
            Dtype::U32 => Self::U32,
            Dtype::I64 => Self::I64,
            Dtype::U64 => Self::U64,
            Dtype::F16 => Self::F16,
            Dtype::BF16 => Self::BF16,
            Dtype::F32 => Self::F32,
            Dtype::F64 => Self::F64,
        }
    }

    #[inline]
    pub const fn from_base_dtype(d: Dtype) -> (res: Self)
        ensures
            res == Self::from_base_dtype_spec(d),
            res.is_canonical_spec(),
            res.to_base_dtype_spec() == Some(d),
            res.bit_width_spec() == d.bit_width_spec(),
            res.width_mask_spec() == d.width_mask_spec(),
            res.is_float_spec() == d.is_float_spec(),
    {
        match d {
            Dtype::I8 => {
                proof { assert(((1u64 << 8u32) - 1) == 0xFFu64) by (bit_vector); }
                Self::I8
            }
            Dtype::U8 => {
                proof { assert(((1u64 << 8u32) - 1) == 0xFFu64) by (bit_vector); }
                Self::U8
            }
            Dtype::I16 => {
                proof { assert(((1u64 << 16u32) - 1) == 0xFFFFu64) by (bit_vector); }
                Self::I16
            }
            Dtype::U16 => {
                proof { assert(((1u64 << 16u32) - 1) == 0xFFFFu64) by (bit_vector); }
                Self::U16
            }
            Dtype::I32 => {
                proof { assert(((1u64 << 32u32) - 1) == 0xFFFF_FFFFu64) by (bit_vector); }
                Self::I32
            }
            Dtype::U32 => {
                proof { assert(((1u64 << 32u32) - 1) == 0xFFFF_FFFFu64) by (bit_vector); }
                Self::U32
            }
            Dtype::I64 => Self::I64,
            Dtype::U64 => Self::U64,
            Dtype::F16 => {
                proof { assert(((1u64 << 16u32) - 1) == 0xFFFFu64) by (bit_vector); }
                Self::F16
            }
            Dtype::BF16 => {
                proof { assert(((1u64 << 16u32) - 1) == 0xFFFFu64) by (bit_vector); }
                Self::BF16
            }
            Dtype::F32 => {
                proof { assert(((1u64 << 32u32) - 1) == 0xFFFF_FFFFu64) by (bit_vector); }
                Self::F32
            }
            Dtype::F64 => Self::F64,
        }
    }

    #[inline]
    pub const fn to_base_dtype(self) -> (res: Option<Dtype>)
        ensures
            res == self.to_base_dtype_spec(),
            match res {
                Some(d) => {
                    Self::from_base_dtype_spec(d) == self
                    && d.is_float_spec() == self.is_float_spec()
                }
                None => !self.is_float_spec(),
            },
    {
        match self {
            Self::I8 => Some(Dtype::I8),
            Self::U8 => Some(Dtype::U8),
            Self::I16 => Some(Dtype::I16),
            Self::U16 => Some(Dtype::U16),
            Self::I32 => Some(Dtype::I32),
            Self::U32 => Some(Dtype::U32),
            Self::I64 => Some(Dtype::I64),
            Self::U64 => Some(Dtype::U64),
            Self::F32 => Some(Dtype::F32),
            Self::F64 => Some(Dtype::F64),
            Self::F16 => Some(Dtype::F16),
            Self::BF16 => Some(Dtype::BF16),
            Self::IntBits(_) | Self::UintBits(_) => None,
        }
    }
}

pub open spec fn dtype_header_bits(dt: Rev0Dtype) -> Seq<nat> {
    let id = dt.to_id_spec();
    if id <= 11 {
        bits_of(id as nat, 4)
    } else {
        bits_of(id as nat, 4) + bits_of((dt.bit_width_spec() - 1) as nat, 6)
    }
}

pub open spec fn decode_dtype_header_spec(bb: Seq<nat>, p: int) -> Option<(Rev0Dtype, int)> {
    if p < 0 || p + 4 > bb.len() {
        None
    } else {
        let id = wbits(bb, p, 4) as u8;
        if id == 0 { Some((Rev0Dtype::I8, p + 4)) }
        else if id == 1 { Some((Rev0Dtype::U8, p + 4)) }
        else if id == 2 { Some((Rev0Dtype::I16, p + 4)) }
        else if id == 3 { Some((Rev0Dtype::U16, p + 4)) }
        else if id == 4 { Some((Rev0Dtype::I32, p + 4)) }
        else if id == 5 { Some((Rev0Dtype::U32, p + 4)) }
        else if id == 6 { Some((Rev0Dtype::I64, p + 4)) }
        else if id == 7 { Some((Rev0Dtype::U64, p + 4)) }
        else if id == 8 { Some((Rev0Dtype::F32, p + 4)) }
        else if id == 9 { Some((Rev0Dtype::F64, p + 4)) }
        else if id == 10 { Some((Rev0Dtype::F16, p + 4)) }
        else if id == 11 { Some((Rev0Dtype::BF16, p + 4)) }
        else if id == 12 || id == 13 {
            if p + 10 > bb.len() {
                None
            } else {
                let w: u8 = ((wbits(bb, p + 4, 6) as int) + 1) as u8;
                if w == 8 || w == 16 || w == 32 || w == 64 {
                    None
                } else if id == 12 {
                    Some((Rev0Dtype::IntBits(w), p + 10))
                } else {
                    Some((Rev0Dtype::UintBits(w), p + 10))
                }
            }
        } else {
            None
        }
    }
}

#[inline]
pub(crate) fn write_dtype_header(writer: &mut BitWriter, dt: Rev0Dtype)
    requires
        old(writer).wf(),
        dt.is_canonical_spec(),
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits() + dtype_header_bits(dt),
{
    let id = dt.to_id();
    writer.write_bits(id as u64, 4);
    if id >= 12 {
        let w = dt.bit_width();
        writer.write_bits((w - 1) as u64, 6);
    }
}

#[inline]
pub(crate) fn read_dtype_header(
    reader: &mut BitReader<'_>,
) -> (res: Result<Rev0Dtype, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match decode_dtype_header_spec(bytes_bits(old(reader).data_spec()), old(reader).pos() as int) {
            Some((dt, end)) => res == Ok(dt) && final(reader).pos() as int == end && dt.is_canonical_spec(),
            None => res.is_err(),
        },
{
    proof { lemma_bytes_bits(reader.data_spec()); }
    let id_u64 = reader.read_bits(4)?;
    proof {
        lemma_wbits_bound(bytes_bits(old(reader).data_spec()), old(reader).pos() as int, 4);
        lemma_pow2_eq_u64_shift(4);
        assert((1u64 << 4u32) == 16u64) by (bit_vector);
    }
    let id = id_u64 as u8;
    if id == 0 { return Ok(Rev0Dtype::I8); }
    if id == 1 { return Ok(Rev0Dtype::U8); }
    if id == 2 { return Ok(Rev0Dtype::I16); }
    if id == 3 { return Ok(Rev0Dtype::U16); }
    if id == 4 { return Ok(Rev0Dtype::I32); }
    if id == 5 { return Ok(Rev0Dtype::U32); }
    if id == 6 { return Ok(Rev0Dtype::I64); }
    if id == 7 { return Ok(Rev0Dtype::U64); }
    if id == 8 { return Ok(Rev0Dtype::F32); }
    if id == 9 { return Ok(Rev0Dtype::F64); }
    if id == 10 { return Ok(Rev0Dtype::F16); }
    if id == 11 { return Ok(Rev0Dtype::BF16); }
    if id == 12 || id == 13 {
        let w_m1 = reader.read_bits(6)?;
        proof {
            lemma_wbits_bound(bytes_bits(old(reader).data_spec()), (old(reader).pos() + 4) as int, 6);
            lemma_pow2_eq_u64_shift(6);
            assert((1u64 << 6u32) == 64u64) by (bit_vector);
        }
        let w: u8 = (w_m1 as u8) + 1;
        if w == 8 || w == 16 || w == 32 || w == 64 {
            return Err(LpcodecError::InvalidHeader(
                "non-canonical standard integer width in IntBits/UintBits tag",
            ));
        }
        if id == 12 {
            return Ok(Rev0Dtype::IntBits(w));
        } else {
            return Ok(Rev0Dtype::UintBits(w));
        }
    }
    Err(LpcodecError::UnsupportedDtype)
}

pub proof fn lemma_dtype_header_prefix_roundtrip(bb: Seq<nat>, p: int, dt: Rev0Dtype)
    requires
        dt.is_canonical_spec(),
        0 <= p,
        p + dtype_header_bits(dt).len() <= bb.len(),
        bb.subrange(p, p + dtype_header_bits(dt).len()) == dtype_header_bits(dt),
    ensures
        decode_dtype_header_spec(bb, p) == Some((dt, p + dtype_header_bits(dt).len())),
{
    let id = dt.to_id_spec();
    let cw = dtype_header_bits(dt);
    lemma_bits_of(id as nat, 4);
    lemma_pow2_eq_u64_shift(4);
    assert((1u64 << 4u32) == 16u64) by (bit_vector);
    lemma_small_mod(id as nat, pow2(4));
    if id <= 11 {
        lemma_wbits_bits_of(bb, p, id as u64, 4);
    } else {
        let wm1 = (dt.bit_width_spec() - 1) as nat;
        lemma_bits_of(wm1, 6);
        lemma_pow2_eq_u64_shift(6);
        assert((1u64 << 6u32) == 64u64) by (bit_vector);
        lemma_small_mod(wm1, pow2(6));
        assert(bb.subrange(p, p + 4) =~= bits_of(id as nat, 4)) by {
            assert forall|i: int| 0 <= i < 4 implies bb.subrange(p, p + 4)[i] == bits_of(id as nat, 4)[i] by {
                assert(bb.subrange(p, p + 4)[i] == cw[i]);
            }
        };
        lemma_wbits_bits_of(bb, p, id as u64, 4);
        assert(bb.subrange(p + 4, p + 10) =~= bits_of(wm1, 6)) by {
            assert forall|i: int| 0 <= i < 6 implies bb.subrange(p + 4, p + 10)[i] == bits_of(wm1, 6)[i] by {
                assert(bb.subrange(p + 4, p + 10)[i] == cw[4 + i]);
            }
        };
        lemma_wbits_bits_of(bb, p + 4, wm1 as u64, 6);
    }
}

/// Pure specification of `int_raw_to_signed_rev0` across all `1..=64`-bit integer types.
pub open spec fn int_raw_to_signed_rev0_spec(dt: Rev0Dtype, raw: u64) -> i64 {
    let w = dt.bit_width_spec();
    let masked = raw & dt.width_mask_spec();
    if dt.is_unsigned_int_spec() {
        let sign_bit: u64 = if w >= 64 {
            0x8000_0000_0000_0000u64
        } else {
            1u64 << ((w - 1) as u32)
        };
        sign_extend_spec(masked ^ sign_bit, w)
    } else {
        sign_extend_spec(masked, w)
    }
}

/// Pure specification of `int_signed_to_raw_rev0` across all `1..=64`-bit integer types.
pub open spec fn int_signed_to_raw_rev0_spec(dt: Rev0Dtype, val: i64) -> u64 {
    let w = dt.bit_width_spec();
    let mask = dt.width_mask_spec();
    if dt.is_unsigned_int_spec() {
        let sign_bit: u64 = if w >= 64 {
            0x8000_0000_0000_0000u64
        } else {
            1u64 << ((w - 1) as u32)
        };
        ((val as u64) ^ sign_bit) & mask
    } else {
        (val as u64) & mask
    }
}

#[inline]
pub(crate) fn int_raw_to_signed_rev0(dt: Rev0Dtype, raw: u64) -> (res: i64)
    requires
        dt.is_canonical_spec(),
    ensures
        res == int_raw_to_signed_rev0_spec(dt, raw),
        in_signed_width(res, dt.bit_width_spec()),
{
    let w = dt.bit_width();
    let masked = raw & dt.width_mask();
    if dt.is_unsigned_int() {
        let sign_bit: u64 = if w >= 64 {
            0x8000_0000_0000_0000u64
        } else {
            1u64 << (w - 1)
        };
        sign_extend(masked ^ sign_bit, w)
    } else {
        sign_extend(masked, w)
    }
}

#[inline]
pub(crate) fn int_signed_to_raw_rev0(dt: Rev0Dtype, val: i64) -> (res: u64)
    requires
        dt.is_canonical_spec(),
    ensures
        res == int_signed_to_raw_rev0_spec(dt, val),
        (res & dt.width_mask_spec()) == res,
{
    let w = dt.bit_width();
    let mask = dt.width_mask();
    #[cfg_attr(verus_only, verifier::truncate)]
    let vu = val as u64;
    let pre = if dt.is_unsigned_int() {
        let sign_bit: u64 = if w >= 64 {
            0x8000_0000_0000_0000u64
        } else {
            1u64 << (w - 1)
        };
        vu ^ sign_bit
    } else {
        vu
    };
    let res = pre & mask;
    proof {
        assert(((pre & mask) & mask) == (pre & mask)) by (bit_vector);
    }
    res
}

/// Bijective round-trip theorem for all `1..=64`-bit signed and unsigned integer types!
pub proof fn lemma_int_raw_signed_inverse_rev0(dt: Rev0Dtype, raw: u64)
    requires
        dt.is_canonical_spec(),
        (raw & dt.width_mask_spec()) == raw,
    ensures
        int_signed_to_raw_rev0_spec(dt, int_raw_to_signed_rev0_spec(dt, raw)) == raw,
{
    let w = dt.bit_width_spec();
    let mask = dt.width_mask_spec();
    if w == 64 {
        if dt.is_unsigned_int_spec() {
            let sb: u64 = 0x8000_0000_0000_0000u64;
            assert(((((raw & u64::MAX) ^ sb) as i64 as u64) ^ sb) & u64::MAX == (raw & u64::MAX))
                by (bit_vector);
        } else {
            assert((((raw & u64::MAX) as i64) as u64) & u64::MAX == (raw & u64::MAX))
                by (bit_vector);
        }
    } else {
        let sh: u32 = (64 - w) as u32;
        if dt.is_unsigned_int_spec() {
            let sb: u64 = 1u64 << ((w - 1) as u32);
            assert(
                (1u32 <= w && w <= 63u32 && sh == sub(64u32, w)
                    && mask == sub(1u64 << w, 1u64) && sb == (1u64 << sub(w, 1u32))
                    && (raw & mask) == raw)
                ==> (((((((raw ^ sb) << sh) as i64) >> sh) as u64) ^ sb) & mask) == raw
            ) by (bit_vector);
        } else {
            assert(
                (1u32 <= w && w <= 63u32 && sh == sub(64u32, w)
                    && mask == sub(1u64 << w, 1u64)
                    && (raw & mask) == raw)
                ==> (((((raw << sh) as i64) >> sh) as u64) & mask) == raw
            ) by (bit_vector);
        }
    }
}

/// Checked byte length `ceil(num_elems * bit_width / 8)` for arbitrary `1..=64`-bit packed arrays.
pub open spec fn packed_byte_len_spec(dt: Rev0Dtype, num_elems: nat) -> nat {
    (num_elems * (dt.bit_width_spec() as nat) + 7) / 8
}

#[inline]
pub(crate) fn packed_byte_len_checked(dt: Rev0Dtype, num_elems: usize) -> (res: Option<usize>)
    requires
        dt.is_canonical_spec(),
    ensures
        match res {
            Some(nb) => nb as nat == packed_byte_len_spec(dt, num_elems as nat),
            None => packed_byte_len_spec(dt, num_elems as nat) > usize::MAX as nat,
        },
{
    let w = dt.bit_width();
    let n128: u128 = num_elems as u128;
    let w128: u128 = w as u128;
    proof {
        assert(n128 <= u64::MAX as u128);
        assert(n128 * w128 <= (u64::MAX as u128) * 64u128
            && (n128 * w128) as nat == (num_elems as nat) * (w as nat))
            by (nonlinear_arith)
            requires n128 <= u64::MAX as u128, 1 <= w128 <= 64u128, n128 == num_elems as u128, w128 == w as u128;
    }
    let total_bits: u128 = n128 * w128;
    let total_bytes: u128 = (total_bits + 7) / 8;
    proof {
        assert(((total_bits + 7) / 8) as nat == ((num_elems as nat) * (w as nat) + 7) / 8);
    }
    if total_bytes > usize::MAX as u128 {
        None
    } else {
        Some(total_bytes as usize)
    }
}

/// Read element `index` (`w` LSB-first bits starting at bit offset `index * w`) from `bytes`.
/// Because `bytes_bits` already defines exact LSB-first bit sequences over `Seq<u8>`,
/// `wbits(bytes_bits(bytes@), (index * w) as int, w as nat)` IS the exact mathematical specification!
pub open spec fn read_packed_elem_spec(bytes: Seq<u8>, dt: Rev0Dtype, index: nat) -> u64 {
    let w = dt.bit_width_spec() as nat;
    wbits(bytes_bits(bytes), (index * w) as int, w) as u64
}

#[inline]
pub(crate) fn read_packed_elem(bytes: &[u8], dt: Rev0Dtype, index: usize) -> (res: u64)
    requires
        dt.is_canonical_spec(),
        bytes@.len() * 8 <= usize::MAX,
        (index as nat + 1) * (dt.bit_width_spec() as nat) <= 8 * bytes@.len(),
    ensures
        res == read_packed_elem_spec(bytes@, dt, index as nat),
        (res & dt.width_mask_spec()) == res,
{
    let w = dt.bit_width();
    let wu = w as usize;
    proof {
        assert((index as nat) * (wu as nat) + (wu as nat) == (index as nat + 1) * (wu as nat))
            by (nonlinear_arith);
    }
    let bit_off: usize = index * wu;
    let byte_off: usize = bit_off >> 3;
    let bit_rem: u32 = (bit_off & 7) as u32;
    proof {
        assert(bit_off == byte_off * 8 + (bit_rem as usize) && bit_rem < 8)
            by (bit_vector)
            requires byte_off == (bit_off >> 3usize), bit_rem == ((bit_off & 7usize) as u32);
    }
    let mut r = BitReader::new(&bytes[byte_off..]);
    let _ = r.read_bits(bit_rem);
    let val = match r.read_bits(w) {
        Ok(v) => v,
        Err(_) => 0, // unreachable by precondition
    };
    proof {
        let sub_b = bytes@.subrange(byte_off as int, bytes@.len() as int);
        let pre_b = bytes@.subrange(0, byte_off as int);
        assert(bytes@ =~= pre_b + sub_b);
        crate::bitstream::lemma_bytes_bits_concat(pre_b, sub_b);
        lemma_bytes_bits(pre_b);
        lemma_bytes_bits(sub_b);
        lemma_bytes_bits(bytes@);
        assert(bytes_bits(pre_b).len() == 8 * byte_off);
        assert((bit_rem as nat) + (w as nat) <= bytes_bits(sub_b).len());
        lemma_wbits_suffix(bytes_bits(pre_b), bytes_bits(sub_b), bit_rem as int, w as nat);
        lemma_wbits_bound(bytes_bits(bytes@), bit_off as int, w as nat);
        if w < 64 {
            lemma_pow2_eq_u64_shift(w);
            assert(((val < (1u64 << w)) && 1u32 <= w && w <= 63u32)
                ==> (val & sub(1u64 << w, 1u64)) == val)
                by (bit_vector);
        } else {
            assert((val & u64::MAX) == val) by (bit_vector);
        }
    }
    val
}

/// Check that any trailing unused high bits in the final byte of an LSB-packed `num_elems` slice are `0`.
pub open spec fn packed_padding_zero_spec(
    bytes: Seq<u8>,
    dt: Rev0Dtype,
    num_elems: nat,
) -> bool {
    let used_bits = num_elems * (dt.bit_width_spec() as nat);
    let rem: nat = used_bits % 8;
    if num_elems == 0 || bytes.len() == 0 || rem == 0 {
        true
    } else {
        (bytes[bytes.len() - 1] >> (rem as u8)) == 0u8
    }
}

#[inline]
pub(crate) fn verify_packed_padding_zero(
    bytes: &[u8],
    dt: Rev0Dtype,
    num_elems: usize,
) -> (res: Result<(), LpcodecError>)
    requires
        dt.is_canonical_spec(),
    ensures
        res.is_ok() <==> packed_padding_zero_spec(bytes@, dt, num_elems as nat),
{
    if num_elems == 0 || bytes.len() == 0 {
        return Ok(());
    }
    let w = dt.bit_width();
    let n128: u128 = num_elems as u128;
    let w128: u128 = w as u128;
    proof {
        assert(n128 <= u64::MAX as u128);
        assert(n128 * w128 <= (u64::MAX as u128) * 64u128
            && (n128 * w128) as nat == (num_elems as nat) * (w as nat))
            by (nonlinear_arith)
            requires n128 <= u64::MAX as u128, 1 <= w128 <= 64u128, n128 == num_elems as u128, w128 == w as u128;
    }
    let total_bits: u128 = n128 * w128;
    let rem: u8 = (total_bits % 8) as u8;
    proof {
        assert(rem as nat == ((num_elems as nat) * (w as nat)) % 8);
    }
    if rem != 0 {
        let last: u8 = bytes[bytes.len() - 1];
        if (last >> rem) != 0 {
            return Err(LpcodecError::InvalidHeader(
                "non-zero trailing padding bits in packed raw payload",
            ));
        }
    }
    Ok(())
}

// =========================================================================
// 5. FPU-free `ResolvedValidRange` & `$C^0$` `compand_dither_recon_raw`
// =========================================================================

pub open spec fn raw_float_is_finite_rev0_spec(dt: Rev0Dtype, raw: u64) -> bool {
    match dt {
        Rev0Dtype::F16 => (raw & 0x7C00u64) != 0x7C00u64,
        Rev0Dtype::BF16 => (raw & 0x7F80u64) != 0x7F80u64,
        Rev0Dtype::F32 => (raw & 0x7F80_0000u64) != 0x7F80_0000u64,
        Rev0Dtype::F64 => (raw & 0x7FF0_0000_0000_0000u64) != 0x7FF0_0000_0000_0000u64,
        _ => true,
    }
}

#[inline]
pub(crate) const fn raw_float_is_finite_rev0(dt: Rev0Dtype, raw: u64) -> (ok: bool)
    ensures
        ok == raw_float_is_finite_rev0_spec(dt, raw),
{
    match dt {
        Rev0Dtype::F16 => (raw & 0x7C00) != 0x7C00,
        Rev0Dtype::BF16 => (raw & 0x7F80) != 0x7F80,
        Rev0Dtype::F32 => (raw & 0x7F80_0000) != 0x7F80_0000,
        Rev0Dtype::F64 => (raw & 0x7FF0_0000_0000_0000) != 0x7FF0_0000_0000_0000,
        _ => true,
    }
}

/// FPU-free total-order key across all `1..=64`-bit integer and IEEE-754 float bit patterns.
pub open spec fn raw_total_order_key_spec(dt: Rev0Dtype, raw: u64) -> i64 {
    let rc = raw & dt.width_mask_spec();
    if dt.is_float_spec() {
        let w = dt.bit_width_spec();
        let s = sign_extend_spec(rc, w);
        let mag_mask: u64 = if w >= 64 {
            0x7FFF_FFFF_FFFF_FFFFu64
        } else {
            ((1u64 << ((w - 1) as u32)) - 1) as u64
        };
        if s < 0 {
            ((s as u64) ^ mag_mask) as i64
        } else {
            s
        }
    } else {
        int_raw_to_signed_rev0_spec(dt, rc)
    }
}

#[inline]
pub(crate) fn raw_total_order_key(dt: Rev0Dtype, raw: u64) -> (k: i64)
    requires
        dt.is_canonical_spec(),
    ensures
        k == raw_total_order_key_spec(dt, raw),
{
    let rc = raw & dt.width_mask();
    if dt.is_float() {
        let w = dt.bit_width();
        let s = sign_extend(rc, w);
        let mag_mask: u64 = if w >= 64 {
            0x7FFF_FFFF_FFFF_FFFFu64
        } else {
            proof {
                assert(16u32 <= w && w <= 63u32 ==> (1u64 << sub(w, 1u32)) >= 2u64) by (bit_vector);
            }
            (1u64 << (w - 1)) - 1
        };
        if s < 0 {
            ((s as u64) ^ mag_mask) as i64
        } else {
            s
        }
    } else {
        int_raw_to_signed_rev0(dt, rc)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ResolvedValidRange {
    pub min_raw: Option<u64>,
    pub max_raw: Option<u64>,
}

impl ResolvedValidRange {
    pub open spec fn wf(self, dt: Rev0Dtype) -> bool {
        dt.is_canonical_spec()
            && (match self.min_raw {
                None => true,
                Some(lo) => {
                    (lo & dt.width_mask_spec()) == lo
                        && (!dt.is_float_spec() || raw_float_is_finite_rev0_spec(dt, lo))
                }
            })
            && (match self.max_raw {
                None => true,
                Some(hi) => {
                    (hi & dt.width_mask_spec()) == hi
                        && (!dt.is_float_spec() || raw_float_is_finite_rev0_spec(dt, hi))
                }
            })
            && (match (self.min_raw, self.max_raw) {
                (Some(lo), Some(hi)) => {
                    raw_total_order_key_spec(dt, lo) <= raw_total_order_key_spec(dt, hi)
                }
                _ => true,
            })
    }

    #[inline]
    pub(crate) const fn is_none(self) -> (res: bool)
        ensures
            res == (self.min_raw.is_none() && self.max_raw.is_none()),
    {
        self.min_raw.is_none() && self.max_raw.is_none()
    }
}

pub open spec fn valid_range_bits(vr: ResolvedValidRange, dt: Rev0Dtype) -> Seq<nat> {
    let w = dt.bit_width_spec() as nat;
    match (vr.min_raw, vr.max_raw) {
        (None, None) => seq![0nat],
        (Some(lo), None) => seq![1nat] + bits_of(1nat, 2) + bits_of(lo as nat, w),
        (None, Some(hi)) => seq![1nat] + bits_of(2nat, 2) + bits_of(hi as nat, w),
        (Some(lo), Some(hi)) => {
            seq![1nat] + bits_of(3nat, 2) + bits_of(lo as nat, w) + bits_of(hi as nat, w)
        }
    }
}

pub open spec fn decode_valid_range_spec(
    bb: Seq<nat>,
    p: int,
    dt: Rev0Dtype,
) -> Option<(ResolvedValidRange, int)> {
    if p < 0 || p >= bb.len() {
        None
    } else if bb[p] == 0 {
        Some((ResolvedValidRange { min_raw: None, max_raw: None }, p + 1))
    } else if p + 3 > bb.len() {
        None
    } else {
        let mask = wbits(bb, p + 1, 2) as u64;
        let w = dt.bit_width_spec() as nat;
        if mask == 0 {
            None
        } else if mask == 1 {
            if p + 3 + (w as int) > bb.len() {
                None
            } else {
                let lo = (wbits(bb, p + 3, w) as u64) & dt.width_mask_spec();
                if dt.is_float_spec() && !raw_float_is_finite_rev0_spec(dt, lo) {
                    None
                } else {
                    Some((
                        ResolvedValidRange { min_raw: Some(lo), max_raw: None },
                        p + 3 + (w as int),
                    ))
                }
            }
        } else if mask == 2 {
            if p + 3 + (w as int) > bb.len() {
                None
            } else {
                let hi = (wbits(bb, p + 3, w) as u64) & dt.width_mask_spec();
                if dt.is_float_spec() && !raw_float_is_finite_rev0_spec(dt, hi) {
                    None
                } else {
                    Some((
                        ResolvedValidRange { min_raw: None, max_raw: Some(hi) },
                        p + 3 + (w as int),
                    ))
                }
            }
        } else {
            if p + 3 + 2 * (w as int) > bb.len() {
                None
            } else {
                let lo = (wbits(bb, p + 3, w) as u64) & dt.width_mask_spec();
                let hi = (wbits(bb, p + 3 + (w as int), w) as u64) & dt.width_mask_spec();
                if dt.is_float_spec()
                    && (!raw_float_is_finite_rev0_spec(dt, lo)
                        || !raw_float_is_finite_rev0_spec(dt, hi))
                {
                    None
                } else if raw_total_order_key_spec(dt, lo) > raw_total_order_key_spec(dt, hi) {
                    None
                } else {
                    Some((
                        ResolvedValidRange { min_raw: Some(lo), max_raw: Some(hi) },
                        p + 3 + 2 * (w as int),
                    ))
                }
            }
        }
    }
}

#[inline]
pub(crate) fn write_valid_range(writer: &mut BitWriter, vr: ResolvedValidRange, dt: Rev0Dtype)
    requires
        old(writer).wf(),
        vr.wf(dt),
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits() + valid_range_bits(vr, dt),
{
    let w = dt.bit_width();
    match (vr.min_raw, vr.max_raw) {
        (None, None) => {
            writer.write_bit(false);
        }
        (Some(lo), None) => {
            writer.write_bit(true);
            writer.write_bits(1, 2);
            writer.write_bits(lo, w);
        }
        (None, Some(hi)) => {
            writer.write_bit(true);
            writer.write_bits(2, 2);
            writer.write_bits(hi, w);
        }
        (Some(lo), Some(hi)) => {
            writer.write_bit(true);
            writer.write_bits(3, 2);
            writer.write_bits(lo, w);
            writer.write_bits(hi, w);
        }
    }
}

#[inline]
pub(crate) fn read_valid_range(
    reader: &mut BitReader<'_>,
    dt: Rev0Dtype,
) -> (res: Result<ResolvedValidRange, LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match decode_valid_range_spec(
            bytes_bits(old(reader).data_spec()),
            old(reader).pos() as int,
            dt,
        ) {
            Some((vr, end)) => res == Ok(vr) && final(reader).pos() as int == end && vr.wf(dt),
            None => res.is_err(),
        },
{
    proof { lemma_bytes_bits(reader.data_spec()); }
    if !reader.read_bit()? {
        return Ok(ResolvedValidRange {
            min_raw: None,
            max_raw: None,
        });
    }
    let mask = reader.read_bits(2)?;
    proof {
        lemma_wbits_bound(bytes_bits(old(reader).data_spec()), (old(reader).pos() + 1) as int, 2);
        lemma_pow2_eq_u64_shift(2);
        assert((1u64 << 2u32) == 4u64) by (bit_vector);
    }
    if mask == 0 {
        return Err(LpcodecError::InvalidHeader("zero valid_range bounds mask"));
    }
    let w = dt.bit_width();
    let wm = dt.width_mask();
    if mask == 1 {
        let lo_r = reader.read_bits(w)?;
        let lo = lo_r & wm;
        proof { assert(((lo_r & wm) & wm) == (lo_r & wm)) by (bit_vector); }
        if dt.is_float() && !raw_float_is_finite_rev0(dt, lo) {
            return Err(LpcodecError::InvalidHeader("non-finite valid_range min"));
        }
        return Ok(ResolvedValidRange {
            min_raw: Some(lo),
            max_raw: None,
        });
    }
    if mask == 2 {
        let hi_r = reader.read_bits(w)?;
        let hi = hi_r & wm;
        proof { assert(((hi_r & wm) & wm) == (hi_r & wm)) by (bit_vector); }
        if dt.is_float() && !raw_float_is_finite_rev0(dt, hi) {
            return Err(LpcodecError::InvalidHeader("non-finite valid_range max"));
        }
        return Ok(ResolvedValidRange {
            min_raw: None,
            max_raw: Some(hi),
        });
    }
    let lo_r = reader.read_bits(w)?;
    let hi_r = reader.read_bits(w)?;
    let lo = lo_r & wm;
    let hi = hi_r & wm;
    proof {
        assert(((lo_r & wm) & wm) == (lo_r & wm)) by (bit_vector);
        assert(((hi_r & wm) & wm) == (hi_r & wm)) by (bit_vector);
    }
    if dt.is_float()
        && (!raw_float_is_finite_rev0(dt, lo) || !raw_float_is_finite_rev0(dt, hi))
    {
        return Err(LpcodecError::InvalidHeader("non-finite valid_range bound"));
    }
    if raw_total_order_key(dt, lo) > raw_total_order_key(dt, hi) {
        return Err(LpcodecError::InvalidHeader("valid_range min > max"));
    }
    Ok(ResolvedValidRange {
        min_raw: Some(lo),
        max_raw: Some(hi),
    })
}

/// FPU-free clamping of `raw` into `vr` (passing non-finite floats through unchanged).
pub open spec fn clamp_raw_to_valid_range_spec(
    dt: Rev0Dtype,
    raw: u64,
    vr: ResolvedValidRange,
) -> u64 {
    let cur0 = raw & dt.width_mask_spec();
    if (vr.min_raw.is_none() && vr.max_raw.is_none())
        || (dt.is_float_spec() && !raw_float_is_finite_rev0_spec(dt, cur0))
    {
        cur0
    } else {
        let cur1 = match vr.min_raw {
            Some(lo) => {
                if raw_total_order_key_spec(dt, cur0) < raw_total_order_key_spec(dt, lo) {
                    lo
                } else {
                    cur0
                }
            }
            None => cur0,
        };
        match vr.max_raw {
            Some(hi) => {
                if raw_total_order_key_spec(dt, cur1) > raw_total_order_key_spec(dt, hi) {
                    hi
                } else {
                    cur1
                }
            }
            None => cur1,
        }
    }
}

#[inline]
pub(crate) fn clamp_raw_to_valid_range(
    dt: Rev0Dtype,
    raw: u64,
    vr: ResolvedValidRange,
) -> (res: u64)
    requires
        vr.wf(dt),
    ensures
        res == clamp_raw_to_valid_range_spec(dt, raw, vr),
        (res & dt.width_mask_spec()) == res,
{
    let wm = dt.width_mask();
    let mut cur = raw & wm;
    proof { assert(((raw & wm) & wm) == (raw & wm)) by (bit_vector); }
    if vr.is_none() || (dt.is_float() && !raw_float_is_finite_rev0(dt, cur)) {
        return cur;
    }
    if let Some(lo) = vr.min_raw {
        if raw_total_order_key(dt, cur) < raw_total_order_key(dt, lo) {
            cur = lo;
        }
    }
    if let Some(hi) = vr.max_raw {
        if raw_total_order_key(dt, cur) > raw_total_order_key(dt, hi) {
            cur = hi;
        }
    }
    cur
}

/// Idempotence theorem for `clamp_raw_to_valid_range` (used in `reencode_preserving_dither` zero-drift proof).
pub proof fn lemma_clamp_valid_range_idempotent(
    dt: Rev0Dtype,
    raw: u64,
    vr: ResolvedValidRange,
)
    requires
        vr.wf(dt),
    ensures
        clamp_raw_to_valid_range_spec(dt, clamp_raw_to_valid_range_spec(dt, raw, vr), vr)
            == clamp_raw_to_valid_range_spec(dt, raw, vr),
{
    let wm = dt.width_mask_spec();
    let c1 = clamp_raw_to_valid_range_spec(dt, raw, vr);
    assert(((raw & wm) & wm) == (raw & wm)) by (bit_vector);
    assert((c1 & wm) == c1);
}

/// Pure integer-only predicate checking whether width-masked `raw` lies inside `vr`
/// (rejecting non-finite floats and `-0.0` when `vr.min_raw == Some(+0.0)`).
pub open spec fn raw_within_valid_range_rev0_spec(
    dt: Rev0Dtype,
    raw: u64,
    vr: ResolvedValidRange,
) -> bool {
    let rc = raw & dt.width_mask_spec();
    if dt.is_float_spec() && !raw_float_is_finite_rev0_spec(dt, rc) {
        false
    } else if vr.min_raw.is_none() && vr.max_raw.is_none() {
        true
    } else {
        let ok_lo = match vr.min_raw {
            Some(lo) => raw_total_order_key_spec(dt, rc) >= raw_total_order_key_spec(dt, lo),
            None => true,
        };
        let ok_hi = match vr.max_raw {
            Some(hi) => raw_total_order_key_spec(dt, rc) <= raw_total_order_key_spec(dt, hi),
            None => true,
        };
        ok_lo && ok_hi
    }
}

#[inline]
pub(crate) fn raw_within_valid_range_rev0(
    dt: Rev0Dtype,
    raw: u64,
    vr: ResolvedValidRange,
) -> (ok: bool)
    requires
        dt.is_canonical_spec(),
        vr.wf(dt),
    ensures
        ok == raw_within_valid_range_rev0_spec(dt, raw, vr),
{
    let wm = dt.width_mask();
    let rc = raw & wm;
    if dt.is_float() && !raw_float_is_finite_rev0(dt, rc) {
        return false;
    }
    if vr.is_none() {
        return true;
    }
    if let Some(lo) = vr.min_raw {
        if raw_total_order_key(dt, rc) < raw_total_order_key(dt, lo) {
            return false;
        }
    }
    if let Some(hi) = vr.max_raw {
        if raw_total_order_key(dt, rc) > raw_total_order_key(dt, hi) {
            return false;
        }
    }
    true
}

/// Step 1 representable finite unit upward (`+1` on integers, `+1 ULP` in real value on floats,
/// stepping `±0.0 -> +min_subnormal` and `-min_subnormal -> +0.0` so `-0.0` is never emitted).
pub open spec fn raw_step_next_up_rev0_spec(dt: Rev0Dtype, raw: u64) -> Option<u64> {
    let wm = dt.width_mask_spec();
    let rc = raw & wm;
    if dt.is_float_spec() {
        let (sign_bit, mag_mask, inf_bits): (u64, u64, u64) = match dt {
            Rev0Dtype::F16 => (0x8000u64, 0x7FFFu64, 0x7C00u64),
            Rev0Dtype::BF16 => (0x8000u64, 0x7FFFu64, 0x7F80u64),
            Rev0Dtype::F32 => (0x8000_0000u64, 0x7FFF_FFFFu64, 0x7F80_0000u64),
            _ => (0x8000_0000_0000_0000u64, 0x7FFF_FFFF_FFFF_FFFFu64, 0x7FF0_0000_0000_0000u64),
        };
        let mag = rc & mag_mask;
        let neg = (rc & sign_bit) != 0u64;
        if mag >= inf_bits {
            None
        } else if !neg {
            if mag < sub(inf_bits, 1u64) {
                Some(add(mag, 1u64) & wm)
            } else {
                None
            }
        } else if mag == 0u64 {
            Some(1u64 & wm)
        } else if mag == 1u64 {
            Some(0u64)
        } else {
            Some((sign_bit | sub(mag, 1u64)) & wm)
        }
    } else if dt.is_unsigned_int_spec() {
        if rc < wm {
            Some(add(rc, 1u64) & wm)
        } else {
            None
        }
    } else {
        let w = dt.bit_width_spec();
        let max_pos: u64 = sub(1u64 << sub(w, 1u32), 1u64);
        if rc != max_pos {
            Some(rc.wrapping_add(1u64) & wm)
        } else {
            None
        }
    }
}

#[inline]
pub(crate) fn raw_step_next_up_rev0(dt: Rev0Dtype, raw: u64) -> (res: Option<u64>)
    requires
        dt.is_canonical_spec(),
    ensures
        res == raw_step_next_up_rev0_spec(dt, raw),
        match res {
            Some(v) => (v & dt.width_mask_spec()) == v,
            None => true,
        },
{
    let wm = dt.width_mask();
    let rc = raw & wm;
    if dt.is_float() {
        let (sign_bit, mag_mask, inf_bits): (u64, u64, u64) = match dt {
            Rev0Dtype::F16 => (0x8000u64, 0x7FFFu64, 0x7C00u64),
            Rev0Dtype::BF16 => (0x8000u64, 0x7FFFu64, 0x7F80u64),
            Rev0Dtype::F32 => (0x8000_0000u64, 0x7FFF_FFFFu64, 0x7F80_0000u64),
            _ => (0x8000_0000_0000_0000u64, 0x7FFF_FFFF_FFFF_FFFFu64, 0x7FF0_0000_0000_0000u64),
        };
        let mag = rc & mag_mask;
        let neg = (rc & sign_bit) != 0;
        if mag >= inf_bits {
            return None;
        }
        if !neg {
            if mag < inf_bits - 1 {
                let v = (mag + 1) & wm;
                proof {
                    assert(mag < inf_bits && (inf_bits == 0x7C00u64 || inf_bits == 0x7F80u64
                        || inf_bits == 0x7F80_0000u64 || inf_bits == 0x7FF0_0000_0000_0000u64)
                        ==> sub(inf_bits, 1u64) == inf_bits - 1u64
                            && (mag < inf_bits - 1u64 ==> add(mag, 1u64) == mag + 1u64)
                            && ((add(mag, 1u64) & wm) & wm) == (add(mag, 1u64) & wm))
                        by (bit_vector);
                }
                return Some(v);
            }
            return None;
        }
        if mag == 0 {
            let v = 1 & wm;
            proof {
                assert(((1u64 & wm) & wm) == (1u64 & wm)) by (bit_vector);
            }
            return Some(v);
        }
        if mag == 1 {
            proof { assert((0u64 & wm) == 0u64) by (bit_vector); }
            return Some(0);
        }
        let v = (sign_bit | (mag - 1)) & wm;
        proof {
            assert(mag >= 2u64 ==> sub(mag, 1u64) == mag - 1u64
                && (((sign_bit | sub(mag, 1u64)) & wm) & wm) == ((sign_bit | sub(mag, 1u64)) & wm))
                by (bit_vector);
        }
        Some(v)
    } else if dt.is_unsigned_int() {
        if rc < wm {
            let v = (rc + 1) & wm;
            proof {
                assert(rc < wm ==> add(rc, 1u64) == rc + 1u64
                    && ((add(rc, 1u64) & wm) & wm) == (add(rc, 1u64) & wm))
                    by (bit_vector);
            }
            Some(v)
        } else {
            None
        }
    } else {
        let w = dt.bit_width();
        proof {
            assert(1u32 <= w && w <= 64u32
                ==> sub(w, 1u32) == w - 1u32
                    && (1u64 << sub(w, 1u32)) >= 1u64
                    && sub(1u64 << sub(w, 1u32), 1u64) == (1u64 << sub(w, 1u32)) - 1u64)
                by (bit_vector);
        }
        let max_pos: u64 = (1u64 << (w - 1)) - 1;
        if rc != max_pos {
            let v = rc.wrapping_add(1) & wm;
            proof { assert(((rc.wrapping_add(1u64) & wm) & wm) == (rc.wrapping_add(1u64) & wm)) by (bit_vector); }
            Some(v)
        } else {
            None
        }
    }
}

/// Step 1 representable finite unit downward (`-1` on integers, `-1 ULP` in real value on floats,
/// stepping `±0.0 -> -min_subnormal` and `+min_subnormal -> +0.0`).
pub open spec fn raw_step_next_down_rev0_spec(dt: Rev0Dtype, raw: u64) -> Option<u64> {
    let wm = dt.width_mask_spec();
    let rc = raw & wm;
    if dt.is_float_spec() {
        let (sign_bit, mag_mask, inf_bits): (u64, u64, u64) = match dt {
            Rev0Dtype::F16 => (0x8000u64, 0x7FFFu64, 0x7C00u64),
            Rev0Dtype::BF16 => (0x8000u64, 0x7FFFu64, 0x7F80u64),
            Rev0Dtype::F32 => (0x8000_0000u64, 0x7FFF_FFFFu64, 0x7F80_0000u64),
            _ => (0x8000_0000_0000_0000u64, 0x7FFF_FFFF_FFFF_FFFFu64, 0x7FF0_0000_0000_0000u64),
        };
        let mag = rc & mag_mask;
        let neg = (rc & sign_bit) != 0u64;
        if mag >= inf_bits {
            None
        } else if neg {
            if mag < sub(inf_bits, 1u64) {
                Some((sign_bit | add(mag, 1u64)) & wm)
            } else {
                None
            }
        } else if mag == 0u64 {
            Some((sign_bit | 1u64) & wm)
        } else if mag == 1u64 {
            Some(0u64)
        } else {
            Some(sub(mag, 1u64) & wm)
        }
    } else if dt.is_unsigned_int_spec() {
        if rc > 0u64 {
            Some(sub(rc, 1u64) & wm)
        } else {
            None
        }
    } else {
        let w = dt.bit_width_spec();
        let min_neg: u64 = 1u64 << sub(w, 1u32);
        if rc != min_neg {
            Some(rc.wrapping_sub(1u64) & wm)
        } else {
            None
        }
    }
}

#[inline]
pub(crate) fn raw_step_next_down_rev0(dt: Rev0Dtype, raw: u64) -> (res: Option<u64>)
    requires
        dt.is_canonical_spec(),
    ensures
        res == raw_step_next_down_rev0_spec(dt, raw),
        match res {
            Some(v) => (v & dt.width_mask_spec()) == v,
            None => true,
        },
{
    let wm = dt.width_mask();
    let rc = raw & wm;
    if dt.is_float() {
        let (sign_bit, mag_mask, inf_bits): (u64, u64, u64) = match dt {
            Rev0Dtype::F16 => (0x8000u64, 0x7FFFu64, 0x7C00u64),
            Rev0Dtype::BF16 => (0x8000u64, 0x7FFFu64, 0x7F80u64),
            Rev0Dtype::F32 => (0x8000_0000u64, 0x7FFF_FFFFu64, 0x7F80_0000u64),
            _ => (0x8000_0000_0000_0000u64, 0x7FFF_FFFF_FFFF_FFFFu64, 0x7FF0_0000_0000_0000u64),
        };
        let mag = rc & mag_mask;
        let neg = (rc & sign_bit) != 0;
        if mag >= inf_bits {
            return None;
        }
        if neg {
            if mag < inf_bits - 1 {
                let v = (sign_bit | (mag + 1)) & wm;
                proof {
                    assert(mag < inf_bits && (inf_bits == 0x7C00u64 || inf_bits == 0x7F80u64
                        || inf_bits == 0x7F80_0000u64 || inf_bits == 0x7FF0_0000_0000_0000u64)
                        ==> sub(inf_bits, 1u64) == inf_bits - 1u64
                            && (mag < inf_bits - 1u64 ==> add(mag, 1u64) == mag + 1u64)
                            && (((sign_bit | add(mag, 1u64)) & wm) & wm) == ((sign_bit | add(mag, 1u64)) & wm))
                        by (bit_vector);
                }
                return Some(v);
            }
            return None;
        }
        if mag == 0 {
            let v = (sign_bit | 1) & wm;
            proof { assert((((sign_bit | 1u64) & wm) & wm) == ((sign_bit | 1u64) & wm)) by (bit_vector); }
            return Some(v);
        }
        if mag == 1 {
            proof { assert((0u64 & wm) == 0u64) by (bit_vector); }
            return Some(0);
        }
        let v = (mag - 1) & wm;
        proof {
            assert(mag >= 2u64 ==> sub(mag, 1u64) == mag - 1u64
                && ((sub(mag, 1u64) & wm) & wm) == (sub(mag, 1u64) & wm))
                by (bit_vector);
        }
        Some(v)
    } else if dt.is_unsigned_int() {
        if rc > 0 {
            let v = (rc - 1) & wm;
            proof {
                assert(rc > 0u64 ==> sub(rc, 1u64) == rc - 1u64
                    && ((sub(rc, 1u64) & wm) & wm) == (sub(rc, 1u64) & wm))
                    by (bit_vector);
            }
            Some(v)
        } else {
            None
        }
    } else {
        let w = dt.bit_width();
        proof {
            assert(1u32 <= w && w <= 64u32 ==> sub(w, 1u32) == w - 1u32) by (bit_vector);
        }
        let min_neg: u64 = 1u64 << (w - 1);
        if rc != min_neg {
            let v = rc.wrapping_sub(1) & wm;
            proof { assert(((rc.wrapping_sub(1u64) & wm) & wm) == (rc.wrapping_sub(1u64) & wm)) by (bit_vector); }
            Some(v)
        } else {
            None
        }
    }
}

/// FPU-free `$C^0$` piecewise-dyadic read-plus-shot-noise companded reconstruction (`Tolerance::AbsAndRel`).
pub open spec fn compand_dither_recon_raw_spec(
    dtype: Dtype,
    q: i64,
    scale_sub_bits: u64,
    b_bits: u32,
    drop: u32,
    q_knee: u64,
    x_knee_raw: u64,
    use_dither: bool,
    r64: u64,
) -> u64 {
    let sh_b1: u32 = (b_bits + 1) as u32;
    let u_odd: i64 = if use_dither {
        let two_b: i64 = 1i64 << b_bits;
        let d_top: i64 = (r64 >> ((64 - b_bits) as u32)) as i64;
        ((2 * (d_top as int) + 1 - (two_b as int)) as i64)
    } else {
        0i64
    };
    let num: i128 = (((q as i128) << sh_b1) as int - (u_odd as int)) as i128;
    let knee_num: u128 = (q_knee as u128) << sh_b1;
    let abs_num: u128 = if num < 0 { (-(num as int)) as u128 } else { num as u128 };
    if abs_num <= knee_num {
        crate::float_map::soft_ieee_mul_i64_spec(num as i64, scale_sub_bits, dtype)
    } else {
        let (eb, m, bw): (u32, u32, u32) = match dtype {
            Dtype::F16 => (5, 10, 16),
            Dtype::BF16 => (8, 7, 16),
            Dtype::F32 => (8, 23, 32),
            _ => (11, 52, 64),
        };
        let exp_mask: u64 = ((1u64 << eb) - 1) as u64;
        let max_finite_mag: u64 = ((((exp_mask - 1) as u64) << m) | (((1u64 << m) - 1) as u64)) as u64;
        let sign: u64 = if num < 0 { 1u64 << ((bw - 1) as u32) } else { 0u64 };
        let excess: u128 = (abs_num - knee_num) as u128;
        let mag_add: u64 = if drop >= sh_b1 {
            let lsh: u32 = (drop - sh_b1) as u32;
            let max_pre: u128 = (max_finite_mag as u128) >> lsh;
            if excess > max_pre {
                max_finite_mag
            } else {
                (excess << lsh) as u64
            }
        } else {
            let rsh: u32 = (sh_b1 - drop) as u32;
            let raw_add: u128 = excess >> rsh;
            if raw_add > max_finite_mag as u128 {
                max_finite_mag
            } else {
                raw_add as u64
            }
        };
        let sum_mag: u128 = ((x_knee_raw as int) + (mag_add as int)) as u128;
        let clamped_mag: u64 = if sum_mag > max_finite_mag as u128 {
            max_finite_mag
        } else {
            sum_mag as u64
        };
        sign | clamped_mag
    }
}

#[inline]
pub(crate) fn compand_dither_recon_raw(
    dtype: Dtype,
    q: i64,
    scale_sub_bits: u64,
    b_bits: u32,
    drop: u32,
    q_knee: u64,
    x_knee_raw: u64,
    use_dither: bool,
    r64: u64,
) -> (res: u64)
    requires
        dtype.is_float_spec(),
        1 <= b_bits <= 16,
        drop <= 52,
        1 <= q_knee < (1u64 << 44),
    ensures
        res == compand_dither_recon_raw_spec(
            dtype,
            q,
            scale_sub_bits,
            b_bits,
            drop,
            q_knee,
            x_knee_raw,
            use_dither,
            r64,
        ),
{
    let sh_b1: u32 = b_bits + 1;
    let u_odd: i64 = if use_dither {
        let two_b: i64 = 1i64 << b_bits;
        let r_sh: u32 = 64 - b_bits;
        let d_top_u: u64 = r64 >> r_sh;
        proof {
            assert(
                1u32 <= b_bits && b_bits <= 16u32 && r_sh == sub(64u32, b_bits)
                    && d_top_u == (r64 >> r_sh) && two_b == (1i64 << b_bits)
                ==> (
                    d_top_u < 65536u64
                    && 2i64 <= two_b && two_b <= 65536i64
                )
            ) by (bit_vector);
        }
        let d_top: i64 = d_top_u as i64;
        2 * d_top + 1 - two_b
    } else {
        0
    };
    proof {
        assert(-65536i64 <= u_odd && u_odd <= 131072i64);
        assert(
            1u32 <= b_bits && b_bits <= 16u32 && sh_b1 == add(b_bits, 1u32)
            ==> (
                -0x2_0000_0000_0000_0000_0000i128 <= ((q as i128) << sh_b1)
                && ((q as i128) << sh_b1) <= 0x2_0000_0000_0000_0000_0000i128
            )
        ) by (bit_vector);
    }
    let num: i128 = ((q as i128) << sh_b1) - (u_odd as i128);
    let knee_num: u128 = (q_knee as u128) << sh_b1;
    proof {
        assert(
            1u32 <= b_bits && b_bits <= 16u32 && sh_b1 == add(b_bits, 1u32)
                && q_knee < (1u64 << 44u32)
                && knee_num == ((q_knee as u128) << sh_b1)
            ==> knee_num < 0x4000_0000_0000_0000u128
        ) by (bit_vector);
    }
    let abs_num: u128 = if num < 0 { (-num) as u128 } else { num as u128 };
    if abs_num <= knee_num {
        proof {
            assert(-(0x4000_0000_0000_0000i128) <= num && num <= 0x4000_0000_0000_0000i128);
        }
        soft_ieee_mul_i64(num as i64, scale_sub_bits, dtype)
    } else {
        let (eb, m, bw): (u32, u32, u32) = match dtype {
            Dtype::F16 => (5, 10, 16),
            Dtype::BF16 => (8, 7, 16),
            Dtype::F32 => (8, 23, 32),
            _ => (11, 52, 64),
        };
        proof {
            assert(
                (eb == 5u32 && m == 10u32 && bw == 16u32)
                || (eb == 8u32 && m == 7u32 && bw == 16u32)
                || (eb == 8u32 && m == 23u32 && bw == 32u32)
                || (eb == 11u32 && m == 52u32 && bw == 64u32)
                ==> (
                    (1u64 << eb) >= 32u64
                    && (1u64 << m) >= 128u64
                    && (((sub(1u64 << eb, 2u64)) << m) <= u64::MAX)
                )
            ) by (bit_vector);
        }
        let exp_mask: u64 = (1u64 << eb) - 1;
        let max_finite_mag: u64 = ((exp_mask - 1) << m) | ((1u64 << m) - 1);
        let sign: u64 = if num < 0 { 1u64 << (bw - 1) } else { 0 };
        let excess: u128 = abs_num - knee_num;
        let mag_add: u64 = if drop >= sh_b1 {
            let lsh: u32 = drop - sh_b1;
            let max_pre: u128 = (max_finite_mag as u128) >> lsh;
            if excess > max_pre {
                max_finite_mag
            } else {
                proof {
                    assert(
                        lsh <= 50u32
                        && max_pre == ((max_finite_mag as u128) >> lsh)
                        && excess <= max_pre
                        ==> (excess << lsh) <= (max_finite_mag as u128)
                    ) by (bit_vector);
                }
                (excess << lsh) as u64
            }
        } else {
            let rsh: u32 = sh_b1 - drop;
            let raw_add: u128 = excess >> rsh;
            if raw_add > max_finite_mag as u128 {
                max_finite_mag
            } else {
                raw_add as u64
            }
        };
        let sum_mag: u128 = (x_knee_raw as u128) + (mag_add as u128);
        let clamped_mag: u64 = if sum_mag > max_finite_mag as u128 {
            max_finite_mag
        } else {
            sum_mag as u64
        };
        sign | clamped_mag
    }
}

/// Optional physical or domain range constraint `[min, max]` enforced on every valid finite
/// reconstructed element in `"LPCodecD"` Revision-0 bounded-error lossy modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValidRange {
    /// No additional clamp beyond the native `dtype` representable range.
    None,
    /// Non-negative domain `x_hat >= 0` (`+0.0` on IEEE 754 floats so `-0.0` is never emitted).
    NonNegative,
    /// Strictly positive domain `x_hat > 0` (`>= +min_subnormal` on floats, `>= 1` on integers).
    StrictlyPositive,
    /// One-sided or two-sided real-valued `f64` bounds stored by IEEE 754 bit pattern.
    BoundsBits {
        min_f64_bits: Option<u64>,
        max_f64_bits: Option<u64>,
    },
    /// Exact target-`dtype` raw bit bounds `(min_raw, max_raw)`.
    Raw {
        min_raw: Option<u64>,
        max_raw: Option<u64>,
    },
}

impl Default for ValidRange {
    #[inline]
    fn default() -> (res: Self)
        ensures
            res == ValidRange::None,
    {
        Self::None
    }
}

impl ValidRange {
    #[inline]
    pub const fn is_none(self) -> (res: bool)
        ensures
            res == matches!(self, ValidRange::None),
    {
        matches!(self, Self::None)
    }

    /// Lower-bounded range `[min, +inf)`.
    #[inline]
    pub fn at_least(min: f64) -> (res: Self) {
        Self::BoundsBits {
            min_f64_bits: Some(crate::quant::f64_to_bits_exec(min)),
            max_f64_bits: Option::None,
        }
    }

    /// Upper-bounded range `(-inf, max]`.
    #[inline]
    pub fn at_most(max: f64) -> (res: Self) {
        Self::BoundsBits {
            min_f64_bits: Option::None,
            max_f64_bits: Some(crate::quant::f64_to_bits_exec(max)),
        }
    }

    /// Closed bounded interval `[min, max]`.
    #[inline]
    pub fn between(min: f64, max: f64) -> (res: Self) {
        Self::BoundsBits {
            min_f64_bits: Some(crate::quant::f64_to_bits_exec(min)),
            max_f64_bits: Some(crate::quant::f64_to_bits_exec(max)),
        }
    }

    /// Exact raw element bit bounds `(min_raw, max_raw)`.
    #[inline]
    pub const fn raw_bounds(min_raw: Option<u64>, max_raw: Option<u64>) -> (res: Self)
        ensures
            res == (ValidRange::Raw { min_raw, max_raw }),
    {
        Self::Raw { min_raw, max_raw }
    }
}

} // verus!
