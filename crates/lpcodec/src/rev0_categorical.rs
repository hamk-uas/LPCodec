//! Deductively verified Revision-0 (`b"LPCodec2"`) unified categorical dictionary,
//! truncated-binary + Lehmer active subset coding, 3D `(left, above, prev_slice)` causal
//! neighbor-match + `Dual(Subexp | Rice+Esc16)` rank decoding, pure `Palette` sub-chunk
//! decoding, and mixed continuous+categorical semantic overlay decoding in Verus.

use crate::bitstream::{BitReader, BitWriter};
#[cfg(verus_only)]
use crate::bitstream::{
    bytes_bits, lemma_bytes_bits, lemma_pow2_eq_u64_shift, lemma_wbits_bound, read_unary_spec,
    wbits,
};
use crate::error::LpcodecError;
use crate::mask::decode_mask;
#[cfg(verus_only)]
use crate::mask::decode_mask_spec;
use crate::rev0_prim::Rev0Dtype;
use crate::subexp::{read_unsigned_subexp, write_unsigned_subexp};
#[cfg(verus_only)]
use crate::subexp::decode_unsigned_subexp_spec;
use vstd::prelude::*;

verus! {

pub const MAX_CHUNK_CAT_DICT: usize = 4096;
pub const MAX_TILE_PALETTE: usize = 256;
pub const UNSIGNED_RICE_ESC_CAP: u32 = 16;

/// Exact `ceil(log2(k))` for `0 <= k <= 4096` without `leading_zeros` bitvector opacity.
pub open spec fn ceil_log2_small_spec(k: usize) -> u32 {
    if k <= 1 { 0 }
    else if k <= 2 { 1 }
    else if k <= 4 { 2 }
    else if k <= 8 { 3 }
    else if k <= 16 { 4 }
    else if k <= 32 { 5 }
    else if k <= 64 { 6 }
    else if k <= 128 { 7 }
    else if k <= 256 { 8 }
    else if k <= 512 { 9 }
    else if k <= 1024 { 10 }
    else if k <= 2048 { 11 }
    else { 12 }
}

#[inline]
pub(crate) const fn ceil_log2_small(k: usize) -> (b: u32)
    requires
        k <= 4096,
    ensures
        b == ceil_log2_small_spec(k),
        b <= 12,
        k >= 2 ==> (1 <= b <= 12 && (1usize << ((b - 1) as u32)) < k && k <= (1usize << b)),
{
    let b: u32 = if k <= 1 { 0 }
    else if k <= 2 { 1 }
    else if k <= 4 { 2 }
    else if k <= 8 { 3 }
    else if k <= 16 { 4 }
    else if k <= 32 { 5 }
    else if k <= 64 { 6 }
    else if k <= 128 { 7 }
    else if k <= 256 { 8 }
    else if k <= 512 { 9 }
    else if k <= 1024 { 10 }
    else if k <= 2048 { 11 }
    else { 12 };
    proof {
        assert((1usize << 0u32) == 1usize && (1usize << 1u32) == 2usize
            && (1usize << 2u32) == 4usize && (1usize << 3u32) == 8usize
            && (1usize << 4u32) == 16usize && (1usize << 5u32) == 32usize
            && (1usize << 6u32) == 64usize && (1usize << 7u32) == 128usize
            && (1usize << 8u32) == 256usize && (1usize << 9u32) == 512usize
            && (1usize << 10u32) == 1024usize && (1usize << 11u32) == 2048usize
            && (1usize << 12u32) == 4096usize)
            by (bit_vector);
    }
    b
}

#[verifier::opaque]
pub open spec fn decode_truncated_binary_spec(
    bb: Seq<nat>,
    pos: int,
    alphabet: usize,
) -> Option<(usize, int)> {
    if alphabet == 1 {
        Some((0usize, pos))
    } else {
        let b = ceil_log2_small_spec(alphabet);
        let hi: usize = (1usize << b) as usize;
        let threshold: usize = (hi - alphabet) as usize;
        let v_opt: Option<(usize, int)> = if b > 1 {
            let nb: nat = (b - 1) as nat;
            if pos < 0 || pos + (nb as int) > bb.len() {
                None
            } else {
                Some((wbits(bb, pos, nb) as usize, pos + (nb as int)))
            }
        } else {
            Some((0usize, pos))
        };
        match v_opt {
            None => None,
            Some((v, p1)) => {
                if v < threshold {
                    Some((v, p1))
                } else if p1 < 0 || p1 + 1 > bb.len() {
                    None
                } else {
                    let next_bit: usize = if bb[p1] != 0 { 1usize } else { 0usize };
                    let two_v: usize = (v * 2 + next_bit) as usize;
                    if two_v < threshold {
                        None
                    } else {
                        let idx: usize = (two_v - threshold) as usize;
                        if idx >= alphabet {
                            None
                        } else {
                            Some((idx, p1 + 1))
                        }
                    }
                }
            }
        }
    }
}

/// Read a truncated binary symbol in `0..alphabet` (`1 <= alphabet <= 4096`).
#[inline]
pub(crate) fn read_truncated_binary(
    reader: &mut BitReader<'_>,
    alphabet: usize,
) -> (res: Result<usize, LpcodecError>)
    requires
        old(reader).wf(),
        1 <= alphabet <= 4096,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match decode_truncated_binary_spec(
            bytes_bits(old(reader).data_spec()),
            old(reader).pos() as int,
            alphabet,
        ) {
            Some((idx, end_p)) => res == Ok(idx) && final(reader).pos() as int == end_p && idx < alphabet,
            None => res.is_err(),
        },
{
    proof {
        reveal(decode_truncated_binary_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    if alphabet == 1 {
        return Ok(0);
    }
    let b = ceil_log2_small(alphabet);
    let hi: usize = 1usize << b;
    let threshold: usize = hi - alphabet;
    proof {
        let bm1: u32 = (b - 1) as u32;
        assert(1u32 <= b && b <= 12u32 && bm1 == sub(b, 1u32)
            ==> mul(2usize, 1usize << bm1) == (1usize << b))
            by (bit_vector);
        assert((1usize << bm1) < alphabet && hi == 2 * (1usize << bm1));
        assert(threshold < alphabet);
    }
    let v: usize = if b > 1 {
        let nb: u32 = b - 1;
        let ghost p0 = reader.pos() as int;
        let raw = reader.read_bits(nb)?;
        proof {
            lemma_bytes_bits(old(reader).data_spec());
            lemma_wbits_bound(bytes_bits(old(reader).data_spec()), p0, nb as nat);
            lemma_pow2_eq_u64_shift(nb);
            assert(1u32 <= nb && nb <= 11u32 && raw < (1u64 << nb) ==> raw < 2048u64)
                by (bit_vector);
        }
        raw as usize
    } else {
        0
    };
    if v < threshold {
        Ok(v)
    } else {
        let next_bit: usize = if reader.read_bit()? { 1 } else { 0 };
        proof {
            assert(v < 2048usize && next_bit <= 1usize && threshold <= 2048usize);
        }
        let two_v: usize = v * 2 + next_bit;
        if two_v < threshold {
            return Err(LpcodecError::InvalidHeader("truncated binary underflow"));
        }
        let idx: usize = two_v - threshold;
        if idx >= alphabet {
            Err(LpcodecError::InvalidHeader(
                "truncated binary index out of range",
            ))
        } else {
            Ok(idx)
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_unsigned_rice_esc16_spec(
    bb: Seq<nat>,
    pos: int,
    k: u32,
    width: u32,
) -> Option<(u64, int)> {
    match read_unary_spec(bb, pos, UNSIGNED_RICE_ESC_CAP) {
        None => None,
        Some((q_u32, p1)) => {
            let q: u64 = q_u32 as u64;
            if q < UNSIGNED_RICE_ESC_CAP as u64 {
                if k > 0 {
                    if p1 < 0 || p1 + (k as int) > bb.len() {
                        None
                    } else {
                        let rem: u64 = wbits(bb, p1, k as nat) as u64;
                        Some(((q << k) | rem, p1 + (k as int)))
                    }
                } else {
                    Some((q << k, p1))
                }
            } else {
                let d_bits_raw = ceil_log2_small_spec(width as usize);
                let d_bits: u32 = if d_bits_raw < 1 { 1 } else { d_bits_raw };
                if p1 < 0 || p1 + (d_bits as int) > bb.len() {
                    None
                } else {
                    let d_m1: u64 = wbits(bb, p1, d_bits as nat) as u64;
                    let d: u32 = ((d_m1 as u32) + 1) as u32;
                    let p2 = p1 + (d_bits as int);
                    if d > width {
                        None
                    } else if d == 1 {
                        Some((1u64, p2))
                    } else {
                        let low_bits: nat = (d - 1) as nat;
                        if p2 + (low_bits as int) > bb.len() {
                            None
                        } else {
                            let low: u64 = wbits(bb, p2, low_bits) as u64;
                            Some(((1u64 << ((d - 1) as u32)) | low, p2 + (low_bits as int)))
                        }
                    }
                }
            }
        }
    }
}

/// Read an unsigned escape-bounded Golomb-Rice symbol (`q < 16` unary, else explicit bit-depth escape).
#[inline]
pub(crate) fn read_unsigned_rice_esc16(
    reader: &mut BitReader<'_>,
    k: u32,
    width: u32,
) -> (res: Result<u64, LpcodecError>)
    requires
        old(reader).wf(),
        1 <= width <= 16,
        k < width,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match decode_unsigned_rice_esc16_spec(
            bytes_bits(old(reader).data_spec()),
            old(reader).pos() as int,
            k,
            width,
        ) {
            Some((v, end_p)) => res == Ok(v) && final(reader).pos() as int == end_p,
            None => res.is_err(),
        },
{
    proof {
        reveal(decode_unsigned_rice_esc16_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let q = reader.read_unary_ones_capped(UNSIGNED_RICE_ESC_CAP)? as u64;
    if q < UNSIGNED_RICE_ESC_CAP as u64 {
        let rem: u64 = if k > 0 {
            let ghost p0 = reader.pos() as int;
            let rv = reader.read_bits(k)?;
            proof {
                lemma_bytes_bits(old(reader).data_spec());
                lemma_wbits_bound(bytes_bits(old(reader).data_spec()), p0, k as nat);
                lemma_pow2_eq_u64_shift(k);
            }
            rv
        } else {
            0
        };
        proof {
            assert(q < 16u64 && k <= 15u32 ==> (q << k) <= 0x0008_0000u64) by (bit_vector);
            if k == 0 {
                assert(((q << 0u32) | 0u64) == (q << 0u32)) by (bit_vector);
            }
        }
        Ok((q << k) | rem)
    } else {
        let d_bits_raw = ceil_log2_small(width as usize);
        let d_bits: u32 = if d_bits_raw < 1 { 1 } else { d_bits_raw };
        let ghost p0 = reader.pos() as int;
        let d_m1 = reader.read_bits(d_bits)?;
        proof {
            lemma_bytes_bits(old(reader).data_spec());
            lemma_wbits_bound(bytes_bits(old(reader).data_spec()), p0, d_bits as nat);
            lemma_pow2_eq_u64_shift(d_bits);
            assert(1u32 <= d_bits && d_bits <= 4u32 && d_m1 < (1u64 << d_bits) ==> d_m1 < 16u64)
                by (bit_vector);
        }
        let d: u32 = (d_m1 as u32) + 1;
        if d > width {
            return Err(LpcodecError::InvalidHeader(
                "categorical Rice escape bit depth out of range",
            ));
        }
        if d == 1 {
            Ok(1)
        } else {
            let ghost p2 = reader.pos() as int;
            let low = reader.read_bits(d - 1)?;
            proof {
                lemma_wbits_bound(bytes_bits(old(reader).data_spec()), p2, (d - 1) as nat);
                lemma_pow2_eq_u64_shift((d - 1) as u32);
                assert(2u32 <= d && d <= 16u32 ==> (1u64 << sub(d, 1u32)) <= 32768u64)
                    by (bit_vector);
            }
            Ok((1u64 << (d - 1)) | low)
        }
    }
}

pub struct Rev0CategoricalDictView {
    pub symbols: Seq<u64>,
    pub is_semantic_protected: bool,
}

pub open spec fn is_raw_float_nan_rev0_spec(dt: Rev0Dtype, raw: u64) -> bool {
    match dt {
        Rev0Dtype::F16 => (raw & 0x7C00u64) == 0x7C00u64 && (raw & 0x03FFu64) != 0u64,
        Rev0Dtype::BF16 => (raw & 0x7F80u64) == 0x7F80u64 && (raw & 0x007Fu64) != 0u64,
        Rev0Dtype::F32 => {
            (raw & 0x7F80_0000u64) == 0x7F80_0000u64 && (raw & 0x007F_FFFFu64) != 0u64
        }
        Rev0Dtype::F64 => {
            (raw & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64
                && (raw & 0x000F_FFFF_FFFF_FFFFu64) != 0u64
        }
        _ => false,
    }
}

#[verifier::opaque]
pub open spec fn decode_cat_dict_syms_loop_spec(
    bb: Seq<nat>,
    pos: int,
    dt: Rev0Dtype,
    nodata_kind: u64,
    nodata_bits: u64,
    idx: nat,
    len: usize,
    acc: Seq<u64>,
) -> Option<(Seq<u64>, int)>
    decreases (len as nat) - idx,
{
    if idx >= (len as nat) {
        Some((acc, pos))
    } else {
        let w = dt.bit_width_spec() as nat;
        let wm = dt.width_mask_spec();
        if pos < 0 || pos + (w as int) > bb.len() {
            None
        } else {
            let sym: u64 = (wbits(bb, pos, w) as u64) & wm;
            let p1 = pos + (w as int);
            if nodata_kind == 1 && sym == (nodata_bits & wm) {
                None
            } else if nodata_kind == 2 && dt.is_float_spec() && is_raw_float_nan_rev0_spec(dt, sym) {
                None
            } else if acc.contains(sym) {
                None
            } else {
                decode_cat_dict_syms_loop_spec(
                    bb,
                    p1,
                    dt,
                    nodata_kind,
                    nodata_bits,
                    idx + 1,
                    len,
                    acc.push(sym),
                )
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_cat_dict_opt_spec(
    bb: Seq<nat>,
    pos: int,
    dt: Rev0Dtype,
    nodata_kind: u64,
    nodata_bits: u64,
) -> Option<(Option<Rev0CategoricalDictView>, int)> {
    if pos < 0 || pos + 1 > bb.len() {
        None
    } else if bb[pos] == 0 {
        Some((None, pos + 1))
    } else if pos + 2 > bb.len() {
        None
    } else {
        let is_semantic_protected = bb[pos + 1] != 0;
        match decode_unsigned_subexp_spec(bb, pos + 2, 4, 16) {
            None => None,
            Some((len_m1, p_syms)) => {
                let len: usize = ((len_m1 as usize) + 1) as usize;
                if len > MAX_CHUNK_CAT_DICT || (!is_semantic_protected && len < 2) {
                    None
                } else {
                    match decode_cat_dict_syms_loop_spec(
                        bb,
                        p_syms,
                        dt,
                        nodata_kind,
                        nodata_bits,
                        0nat,
                        len,
                        Seq::empty(),
                    ) {
                        None => None,
                        Some((symbols, pend)) => Some((
                            Some(Rev0CategoricalDictView {
                                symbols,
                                is_semantic_protected,
                            }),
                            pend,
                        )),
                    }
                }
            }
        }
    }
}

/// Validated Revision-0 chunk categorical dictionary (`1..=4096` distinct masked symbols).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rev0CategoricalDict {
    pub symbols: Vec<u64>,
    pub is_semantic_protected: bool,
}

impl Rev0CategoricalDict {
    pub open spec fn spec_view(&self) -> Rev0CategoricalDictView {
        Rev0CategoricalDictView {
            symbols: self.symbols@,
            is_semantic_protected: self.is_semantic_protected,
        }
    }

    pub open spec fn wf(self, dt: Rev0Dtype) -> bool {
        dt.is_canonical_spec()
            && 1 <= self.symbols@.len() <= MAX_CHUNK_CAT_DICT
            && (!self.is_semantic_protected ==> self.symbols@.len() >= 2)
            && (forall|i: int| 0 <= i < self.symbols@.len() ==>
                (#[trigger] self.symbols@[i] & dt.width_mask_spec()) == self.symbols@[i])
            && (forall|i: int, j: int|
                0 <= i < j < self.symbols@.len() ==> self.symbols@[i] != self.symbols@[j])
    }

    /// Read optional `ChunkCategoricalDict` from the chunk header, checking uniqueness and `nodata` exclusion.
    #[cfg_attr(verus_only, verifier::rlimit(50))]
    pub(crate) fn read_opt(
        reader: &mut BitReader<'_>,
        dt: Rev0Dtype,
        nodata_kind: u64,
        nodata_bits: u64,
    ) -> (res: Result<Option<Self>, LpcodecError>)
        requires
            old(reader).wf(),
            dt.is_canonical_spec(),
        ensures
            final(reader).wf(),
            final(reader).data_spec() == old(reader).data_spec(),
            match decode_cat_dict_opt_spec(
                bytes_bits(old(reader).data_spec()),
                old(reader).pos() as int,
                dt,
                nodata_kind,
                nodata_bits,
            ) {
                Some((opt_v, end_p)) => {
                    (match (res, opt_v) {
                        (Ok(Some(d)), Some(dv)) => d.wf(dt) && d.spec_view() == dv,
                        (Ok(None), None) => true,
                        _ => false,
                    })
                    && final(reader).pos() as int == end_p
                }
                None => res.is_err(),
            },
    {
        let ghost bb = bytes_bits(reader.data_spec());
        let ghost p_entry = reader.pos() as int;
        proof {
            reveal(decode_cat_dict_opt_spec);
            lemma_bytes_bits(reader.data_spec());
        }
        if !reader.read_bit()? {
            return Ok(None);
        }
        let is_semantic_protected = reader.read_bit()?;
        let len_m1 = read_unsigned_subexp(reader, 4, 16)?;
        proof {
            lemma_pow2_eq_u64_shift(16);
            assert((1u64 << 16u32) == 65536u64) by (bit_vector);
        }
        let len: usize = (len_m1 as usize) + 1;
        if len > MAX_CHUNK_CAT_DICT || (!is_semantic_protected && len < 2) {
            return Err(LpcodecError::InvalidHeader(
                "invalid ChunkCategoricalDict length",
            ));
        }
        let w = dt.bit_width();
        let wm = dt.width_mask();
        let mut symbols: Vec<u64> = Vec::with_capacity(len);
        let mut idx: usize = 0;
        while idx < len
            invariant
                reader.wf(),
                reader.data_spec() == old(reader).data_spec(),
                bb == bytes_bits(old(reader).data_spec()),
                bb.len() == 8 * old(reader).data_spec().len(),
                p_entry == old(reader).pos() as int,
                dt.is_canonical_spec(),
                1 <= len <= MAX_CHUNK_CAT_DICT,
                !is_semantic_protected ==> len >= 2,
                w == dt.bit_width_spec(),
                wm == dt.width_mask_spec(),
                idx <= len <= MAX_CHUNK_CAT_DICT,
                symbols@.len() == idx,
                forall|i: int| 0 <= i < idx ==>
                    (#[trigger] symbols@[i] & wm) == symbols@[i],
                forall|i: int, j: int| 0 <= i < j < idx ==> symbols@[i] != symbols@[j],
                decode_cat_dict_opt_spec(bb, p_entry, dt, nodata_kind, nodata_bits)
                    == match decode_cat_dict_syms_loop_spec(
                        bb,
                        reader.pos() as int,
                        dt,
                        nodata_kind,
                        nodata_bits,
                        idx as nat,
                        len,
                        symbols@,
                    ) {
                        None => None,
                        Some((sv, pend)) => Some((
                            Some(Rev0CategoricalDictView {
                                symbols: sv,
                                is_semantic_protected,
                            }),
                            pend,
                        )),
                    },
            decreases len - idx,
        {
            proof { reveal(decode_cat_dict_syms_loop_spec); }
            let ghost p_cur = reader.pos() as int;
            let sym_raw = reader.read_bits(w)?;
            let sym = sym_raw & wm;
            proof {
                assert(((sym_raw & wm) & wm) == (sym_raw & wm)) by (bit_vector);
                assert((sym_raw as nat) == wbits(bb, p_cur, w as nat));
            }
            if nodata_kind == 1 && sym == (nodata_bits & wm) {
                return Err(LpcodecError::InvalidHeader(
                    "nodata symbol inside ChunkCategoricalDict",
                ));
            }
            if nodata_kind == 2 && dt.is_float() && is_raw_float_nan_rev0(dt, sym) {
                return Err(LpcodecError::InvalidHeader(
                    "NaN nodata symbol inside ChunkCategoricalDict",
                ));
            }
            let mut k: usize = 0;
            while k < idx
                invariant
                    reader.wf(),
                    reader.data_spec() == old(reader).data_spec(),
                    bb == bytes_bits(old(reader).data_spec()),
                    p_entry == old(reader).pos() as int,
                    0 <= k <= idx,
                    idx == symbols@.len(),
                    forall|i: int| 0 <= i < k ==> symbols@[i] != sym,
                    decode_cat_dict_opt_spec(bb, p_entry, dt, nodata_kind, nodata_bits)
                        == (if symbols@.contains(sym) {
                            None
                        } else {
                            match decode_cat_dict_syms_loop_spec(
                                bb,
                                reader.pos() as int,
                                dt,
                                nodata_kind,
                                nodata_bits,
                                (idx + 1) as nat,
                                len,
                                symbols@.push(sym),
                            ) {
                                None => None,
                                Some((sv, pend)) => Some((
                                    Some(Rev0CategoricalDictView {
                                        symbols: sv,
                                        is_semantic_protected,
                                    }),
                                    pend,
                                )),
                            }
                        }),
                decreases idx - k,
            {
                if symbols[k] == sym {
                    proof { assert(symbols@.contains(sym)); }
                    return Err(LpcodecError::InvalidHeader(
                        "duplicate symbol in ChunkCategoricalDict",
                    ));
                }
                k += 1;
            }
            proof {
                assert(!symbols@.contains(sym));
            }
            symbols.push(sym);
            idx += 1;
        }
        proof { reveal(decode_cat_dict_syms_loop_spec); }
        Ok(Some(Self {
            symbols,
            is_semantic_protected,
        }))
    }
}

#[inline]
pub(crate) const fn is_raw_float_nan_rev0(dt: Rev0Dtype, raw: u64) -> (res: bool)
    ensures
        res == is_raw_float_nan_rev0_spec(dt, raw),
{
    match dt {
        Rev0Dtype::F16 => (raw & 0x7C00) == 0x7C00 && (raw & 0x03FF) != 0,
        Rev0Dtype::BF16 => (raw & 0x7F80) == 0x7F80 && (raw & 0x007F) != 0,
        Rev0Dtype::F32 => (raw & 0x7F80_0000) == 0x7F80_0000 && (raw & 0x007F_FFFF) != 0,
        Rev0Dtype::F64 => {
            (raw & 0x7FF0_0000_0000_0000) == 0x7FF0_0000_0000_0000
                && (raw & 0x000F_FFFF_FFFF_FFFF) != 0
        }
        _ => false,
    }
}

#[verifier::opaque]
pub open spec fn decode_sorted_subset_loop_spec(
    bb: Seq<nat>,
    pos: int,
    kg: u32,
    idx_w: u32,
    dict_len: usize,
    s_i: nat,
    k_sym: usize,
    prev: usize,
    acc: Seq<usize>,
) -> Option<(Seq<usize>, int)>
    decreases (k_sym as nat) - s_i,
{
    if s_i >= (k_sym as nat) {
        Some((acc, pos))
    } else {
        match decode_unsigned_subexp_spec(bb, pos, kg, idx_w) {
            None => None,
            Some((gap_u64, p1)) => {
                let next_nat: nat = (prev as nat) + (gap_u64 as nat) + 1nat;
                if next_nat >= (dict_len as nat) {
                    None
                } else {
                    let next: usize = next_nat as usize;
                    decode_sorted_subset_loop_spec(
                        bb,
                        p1,
                        kg,
                        idx_w,
                        dict_len,
                        s_i + 1,
                        k_sym,
                        next,
                        acc.push(next),
                    )
                }
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_lehmer_subset_loop_spec(
    bb: Seq<nat>,
    pos: int,
    step: nat,
    k_sym: usize,
    pool: Seq<usize>,
    ordered: Seq<usize>,
) -> Option<(Seq<usize>, int)>
    decreases (k_sym as nat) - step,
{
    if step >= (k_sym as nat) {
        Some((ordered, pos))
    } else if pool.len() == 0 || pool.len() > 4096 {
        None
    } else {
        let plen: usize = pool.len() as usize;
        match decode_truncated_binary_spec(bb, pos, plen) {
            None => None,
            Some((pick, p1)) => {
                if pick >= plen {
                    None
                } else {
                    let val = pool[pick as int];
                    let next_pool =
                        pool.subrange(0, pick as int) + pool.subrange((pick as int) + 1, pool.len() as int);
                    decode_lehmer_subset_loop_spec(
                        bb,
                        p1,
                        step + 1,
                        k_sym,
                        next_pool,
                        ordered.push(val),
                    )
                }
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_ordered_dict_subset_spec(
    bb: Seq<nat>,
    pos: int,
    k_sym: usize,
    dict_len: usize,
) -> Option<(Seq<usize>, int)> {
    if k_sym == 0 || k_sym > MAX_TILE_PALETTE || k_sym > dict_len {
        None
    } else if k_sym == 1 {
        match decode_truncated_binary_spec(bb, pos, dict_len) {
            None => None,
            Some((idx, p1)) => Some((seq![idx], p1)),
        }
    } else {
        let dl_max2: usize = if dict_len < 2 { 2 } else { dict_len };
        let raw_w = ceil_log2_small_spec(dl_max2);
        let idx_w: u32 = if raw_w < 1 { 1 } else { raw_w };
        let k0: u32 = if idx_w - 1 < 3 { (idx_w - 1) as u32 } else { 3 };
        let kg: u32 = if idx_w - 1 < 2 { (idx_w - 1) as u32 } else { 2 };
        match decode_unsigned_subexp_spec(bb, pos, k0, idx_w) {
            None => None,
            Some((first_u64, p1)) => {
                if (first_u64 as nat) >= (dict_len as nat) {
                    None
                } else {
                    let first: usize = first_u64 as usize;
                    match decode_sorted_subset_loop_spec(
                        bb,
                        p1,
                        kg,
                        idx_w,
                        dict_len,
                        1nat,
                        k_sym,
                        first,
                        seq![first],
                    ) {
                        None => None,
                        Some((sorted, p_ident)) => {
                            if p_ident < 0 || p_ident + 1 > bb.len() {
                                None
                            } else if bb[p_ident] != 0 {
                                Some((sorted, p_ident + 1))
                            } else {
                                decode_lehmer_subset_loop_spec(
                                    bb,
                                    p_ident + 1,
                                    0nat,
                                    k_sym,
                                    sorted,
                                    Seq::empty(),
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Read an ordered subset of `k_sym` (`1..=256`) distinct indices from `0..dict_len` (`1..=4096`).
#[cfg_attr(verus_only, verifier::rlimit(60))]
pub(crate) fn read_ordered_dict_subset(
    reader: &mut BitReader<'_>,
    k_sym: usize,
    dict_len: usize,
) -> (res: Result<Vec<usize>, LpcodecError>)
    requires
        old(reader).wf(),
        1 <= dict_len <= MAX_CHUNK_CAT_DICT,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match decode_ordered_dict_subset_spec(
            bytes_bits(old(reader).data_spec()),
            old(reader).pos() as int,
            k_sym,
            dict_len,
        ) {
            Some((idxs_v, end_p)) => {
                (match res {
                    Ok(idxs) => {
                        idxs@ == idxs_v
                        && idxs@.len() == k_sym
                        && 1 <= k_sym <= MAX_TILE_PALETTE
                        && k_sym <= dict_len
                        && forall|i: int| 0 <= i < idxs@.len() ==> #[trigger] idxs@[i] < dict_len
                    }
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
        reveal(decode_ordered_dict_subset_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    if k_sym == 0 || k_sym > MAX_TILE_PALETTE || k_sym > dict_len {
        return Err(LpcodecError::InvalidHeader(
            "invalid active subset size for ChunkCategoricalDict",
        ));
    }
    if k_sym == 1 {
        let idx = read_truncated_binary(reader, dict_len)?;
        let mut v: Vec<usize> = Vec::with_capacity(1);
        v.push(idx);
        proof { assert(v@ =~= seq![idx]); }
        return Ok(v);
    }
    let dl_max2: usize = if dict_len < 2 { 2 } else { dict_len };
    let raw_w = ceil_log2_small(dl_max2);
    let idx_w: u32 = if raw_w < 1 { 1 } else { raw_w };
    let k0: u32 = if idx_w - 1 < 3 { idx_w - 1 } else { 3 };
    let kg: u32 = if idx_w - 1 < 2 { idx_w - 1 } else { 2 };

    let mut sorted: Vec<usize> = Vec::with_capacity(k_sym);
    let first_u64 = read_unsigned_subexp(reader, k0, idx_w)?;
    proof {
        lemma_pow2_eq_u64_shift(idx_w);
        assert(1u32 <= idx_w && idx_w <= 12u32 && first_u64 < (1u64 << idx_w) ==> first_u64 < 4096u64)
            by (bit_vector);
    }
    let first: usize = first_u64 as usize;
    if first >= dict_len {
        return Err(LpcodecError::InvalidHeader(
            "categorical subset start index out of range",
        ));
    }
    sorted.push(first);
    proof { assert(sorted@ =~= seq![first]); }
    let mut prev: usize = first;
    let mut s_i: usize = 1;
    while s_i < k_sym
        invariant
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            bb.len() == 8 * old(reader).data_spec().len(),
            p_entry == old(reader).pos() as int,
            1 <= idx_w <= 12,
            kg < idx_w,
            2 <= k_sym <= MAX_TILE_PALETTE,
            1 <= s_i <= k_sym,
            k_sym <= dict_len <= MAX_CHUNK_CAT_DICT,
            sorted@.len() == s_i,
            prev < dict_len,
            forall|i: int| 0 <= i < s_i ==> #[trigger] sorted@[i] < dict_len,
            decode_ordered_dict_subset_spec(bb, p_entry, k_sym, dict_len)
                == match decode_sorted_subset_loop_spec(
                    bb,
                    reader.pos() as int,
                    kg,
                    idx_w,
                    dict_len,
                    s_i as nat,
                    k_sym,
                    prev,
                    sorted@,
                ) {
                    None => None,
                    Some((sv, p_ident)) => {
                        if p_ident < 0 || p_ident + 1 > bb.len() {
                            None
                        } else if bb[p_ident] != 0 {
                            Some((sv, p_ident + 1))
                        } else {
                            decode_lehmer_subset_loop_spec(
                                bb,
                                p_ident + 1,
                                0nat,
                                k_sym,
                                sv,
                                Seq::empty(),
                            )
                        }
                    }
                },
        decreases k_sym - s_i,
    {
        proof { reveal(decode_sorted_subset_loop_spec); }
        let gap_u64 = read_unsigned_subexp(reader, kg, idx_w)?;
        proof {
            lemma_pow2_eq_u64_shift(idx_w);
            assert(1u32 <= idx_w && idx_w <= 12u32 && gap_u64 < (1u64 << idx_w) ==> gap_u64 < 4096u64)
                by (bit_vector);
        }
        let gap: usize = gap_u64 as usize;
        let next: usize = prev + gap + 1;
        if next >= dict_len {
            return Err(LpcodecError::InvalidHeader(
                "categorical subset index exceeds dict_len",
            ));
        }
        sorted.push(next);
        prev = next;
        s_i += 1;
    }
    proof { reveal(decode_sorted_subset_loop_spec); }

    let is_sorted_ident = reader.read_bit()?;
    if is_sorted_ident {
        return Ok(sorted);
    }

    let mut pool: Vec<usize> = sorted;
    let mut ordered: Vec<usize> = Vec::with_capacity(k_sym);
    let mut step: usize = 0;
    while step < k_sym
        invariant
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            bb.len() == 8 * old(reader).data_spec().len(),
            p_entry == old(reader).pos() as int,
            2 <= k_sym <= MAX_TILE_PALETTE,
            k_sym <= dict_len <= MAX_CHUNK_CAT_DICT,
            0 <= step <= k_sym,
            pool@.len() == k_sym - step,
            ordered@.len() == step,
            forall|i: int| 0 <= i < pool@.len() ==> #[trigger] pool@[i] < dict_len,
            forall|i: int| 0 <= i < ordered@.len() ==> #[trigger] ordered@[i] < dict_len,
            decode_ordered_dict_subset_spec(bb, p_entry, k_sym, dict_len)
                == decode_lehmer_subset_loop_spec(
                    bb,
                    reader.pos() as int,
                    step as nat,
                    k_sym,
                    pool@,
                    ordered@,
                ),
        decreases k_sym - step,
    {
        proof { reveal(decode_lehmer_subset_loop_spec); }
        let plen = pool.len();
        let pos = read_truncated_binary(reader, plen)?;
        let val = pool[pos];
        ordered.push(val);
        let mut next_pool: Vec<usize> = Vec::with_capacity(plen - 1);
        let mut pi: usize = 0;
        while pi < plen
            invariant
                0 <= pos < plen,
                0 <= pi <= plen,
                plen == pool@.len(),
                next_pool@.len() == (if pi <= pos { pi } else { (pi - 1) as usize }),
                next_pool@
                    =~= (if pi <= pos {
                        pool@.subrange(0, pi as int)
                    } else {
                        pool@.subrange(0, pos as int) + pool@.subrange((pos as int) + 1, pi as int)
                    }),
                forall|i: int| 0 <= i < pool@.len() ==> #[trigger] pool@[i] < dict_len,
                forall|i: int| 0 <= i < next_pool@.len() ==> #[trigger] next_pool@[i] < dict_len,
            decreases plen - pi,
        {
            let ghost prev_np = next_pool@;
            if pi != pos {
                next_pool.push(pool[pi]);
                proof {
                    if pi < pos {
                        assert(prev_np.push(pool@[pi as int]) =~= pool@.subrange(0, (pi + 1) as int));
                    } else {
                        assert(prev_np.push(pool@[pi as int])
                            =~= pool@.subrange(0, pos as int) + pool@.subrange((pos as int) + 1, (pi + 1) as int));
                    }
                }
            }
            pi += 1;
        }
        pool = next_pool;
        step += 1;
    }
    proof { reveal(decode_lehmer_subset_loop_spec); }
    Ok(ordered)
}

pub open spec fn resolve_excl_rank_from_spec(
    left_sym: Option<usize>,
    above_sym: Option<usize>,
    prev_sym: Option<usize>,
    k_sym: usize,
    rank: usize,
    s: nat,
    seen: usize,
) -> Option<usize>
    decreases (k_sym as nat) - s,
{
    if s >= (k_sym as nat) {
        None
    } else {
        let su = s as usize;
        if Some(su) != left_sym && Some(su) != above_sym && Some(su) != prev_sym {
            if seen == rank {
                Some(su)
            } else {
                let next_seen: usize = if seen < k_sym { (seen + 1) as usize } else { seen };
                resolve_excl_rank_from_spec(left_sym, above_sym, prev_sym, k_sym, rank, s + 1, next_seen)
            }
        } else {
            resolve_excl_rank_from_spec(left_sym, above_sym, prev_sym, k_sym, rank, s + 1, seen)
        }
    }
}

fn resolve_excl_rank_exec(
    left_sym: Option<usize>,
    above_sym: Option<usize>,
    prev_sym: Option<usize>,
    k_sym: usize,
    rank: usize,
) -> (res: Option<usize>)
    ensures
        res == resolve_excl_rank_from_spec(left_sym, above_sym, prev_sym, k_sym, rank, 0nat, 0usize),
        match res {
            Some(v) => v < k_sym,
            None => true,
        },
{
    let mut seen: usize = 0;
    let mut s: usize = 0;
    while s < k_sym
        invariant
            0 <= s <= k_sym,
            resolve_excl_rank_from_spec(left_sym, above_sym, prev_sym, k_sym, rank, 0nat, 0usize)
                == resolve_excl_rank_from_spec(left_sym, above_sym, prev_sym, k_sym, rank, s as nat, seen),
        decreases k_sym - s,
    {
        if Some(s) != left_sym && Some(s) != above_sym && Some(su_id(s)) != prev_sym {
            if seen == rank {
                return Some(s);
            }
            if seen < k_sym {
                seen += 1;
            }
        }
        s += 1;
    }
    None
}

#[inline]
const fn su_id(x: usize) -> (y: usize)
    ensures
        y == x,
{
    x
}

#[verifier::opaque]
pub open spec fn decode_gray_planes_loop_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    eff_shape: Seq<usize>,
    bp: nat,
    bits_idx: usize,
    gray: Seq<u32>,
) -> Option<(Seq<u32>, int)>
    decreases (bits_idx as nat) - bp,
{
    if bp >= (bits_idx as nat) {
        Some((gray, pos))
    } else {
        match decode_mask_spec(bb, pos, n as nat, eff_shape) {
            None => None,
            Some((plane, p1)) => {
                let bit_val: u32 = (1u32 << (bp as u32)) as u32;
                let next_gray = Seq::new(n as nat, |i: int| {
                    if plane[i] { gray[i] | bit_val } else { gray[i] }
                });
                decode_gray_planes_loop_spec(bb, p1, n, eff_shape, bp + 1, bits_idx, next_gray)
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_gray_to_sym_loop_spec(
    valid: Seq<bool>,
    gray: Seq<u32>,
    k_sym: usize,
    i: nat,
    n: usize,
    acc: Seq<usize>,
) -> Option<Seq<usize>>
    decreases (n as nat) - i,
{
    if i >= (n as nat) {
        Some(acc)
    } else if !valid[i as int] {
        decode_gray_to_sym_loop_spec(valid, gray, k_sym, i + 1, n, acc.push(0usize))
    } else {
        let g = gray[i as int];
        let idx_u32: u32 = g ^ (g >> 1u32) ^ (g >> 2u32) ^ (g >> 3u32) ^ (g >> 4u32);
        let idx: usize = idx_u32 as usize;
        if idx >= k_sym {
            None
        } else {
            decode_gray_to_sym_loop_spec(valid, gray, k_sym, i + 1, n, acc.push(idx))
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_neighbor_match_step_spec(
    bb: Seq<nat>,
    pos: int,
    valid: Seq<bool>,
    same_left: Seq<bool>,
    k_sym: usize,
    m: usize,
    inner_len: usize,
    row_stride: usize,
    plane_stride: usize,
    vol_stride: usize,
    use_dual_coder: bool,
    has_any_rank: bool,
    is_rice: bool,
    rank_k: u32,
    rank_width: u32,
    i: nat,
    sym_idx: Seq<usize>,
) -> Option<(usize, int)> {
    let iu = i as usize;
    if !valid[iu as int] {
        Some((0usize, pos))
    } else {
        let col: usize = if m >= 1 && inner_len > 0 { cat_mod(i, inner_len as nat) as usize } else { 0 };
        let has_left = col > 0 && iu >= 1 && valid[(iu - 1) as int];
        if has_left && same_left[iu as int] {
            Some((sym_idx[(iu - 1) as int], pos))
        } else {
            let left_sym: Option<usize> = if has_left { Some(sym_idx[(iu - 1) as int]) } else { None };
            let above_sym: Option<usize> = if m >= 2
                && plane_stride > 0
                && row_stride > 0
                && (cat_mod(i, plane_stride as nat) as usize) >= row_stride
                && iu >= row_stride
                && valid[(iu - row_stride) as int]
            {
                let a = sym_idx[(iu - row_stride) as int];
                if Some(a) != left_sym { Some(a) } else { None }
            } else {
                None
            };
            let prev_sym: Option<usize> = if m >= 3
                && vol_stride > 0
                && plane_stride > 0
                && (cat_mod(i, vol_stride as nat) as usize) >= plane_stride
                && iu >= plane_stride
                && valid[(iu - plane_stride) as int]
            {
                let p = sym_idx[(iu - plane_stride) as int];
                if Some(p) != left_sym && Some(p) != above_sym { Some(p) } else { None }
            } else {
                None
            };

            let after_above: Option<(Option<usize>, int)> = match above_sym {
                None => Some((None, pos)),
                Some(ab) => {
                    if pos < 0 || pos + 1 > bb.len() {
                        None
                    } else if bb[pos] != 0 {
                        Some((Some(ab), pos + 1))
                    } else {
                        Some((None, pos + 1))
                    }
                }
            };
            match after_above {
                None => None,
                Some((Some(ab), p_ab)) => Some((ab, p_ab)),
                Some((None, p_ab)) => {
                    let after_prev: Option<(Option<usize>, int)> = match prev_sym {
                        None => Some((None, p_ab)),
                        Some(pr) => {
                            if p_ab < 0 || p_ab + 1 > bb.len() {
                                None
                            } else if bb[p_ab] != 0 {
                                Some((Some(pr), p_ab + 1))
                            } else {
                                Some((None, p_ab + 1))
                            }
                        }
                    };
                    match after_prev {
                        None => None,
                        Some((Some(pr), p_pr)) => Some((pr, p_pr)),
                        Some((None, p_pr)) => {
                            let n_excl: usize = ((if left_sym.is_some() { 1usize } else { 0usize })
                                + (if above_sym.is_some() { 1usize } else { 0usize })
                                + (if prev_sym.is_some() { 1usize } else { 0usize })) as usize;
                            if n_excl >= k_sym {
                                None
                            } else {
                                let rem_alpha: usize = (k_sym - n_excl) as usize;
                                let rank_opt: Option<(usize, int)> = if rem_alpha == 1 {
                                    Some((0usize, p_pr))
                                } else if !use_dual_coder {
                                    decode_truncated_binary_spec(bb, p_pr, rem_alpha)
                                } else if !has_any_rank {
                                    None
                                } else {
                                    let rv_opt = if is_rice {
                                        decode_unsigned_rice_esc16_spec(bb, p_pr, rank_k, rank_width)
                                    } else {
                                        decode_unsigned_subexp_spec(bb, p_pr, rank_k, rank_width)
                                    };
                                    match rv_opt {
                                        None => None,
                                        Some((rv_u64, p_rk)) => {
                                            if rv_u64 >= (rem_alpha as u64) {
                                                None
                                            } else {
                                                Some((rv_u64 as usize, p_rk))
                                            }
                                        }
                                    }
                                };
                                match rank_opt {
                                    None => None,
                                    Some((rank, p_rk)) => {
                                        match resolve_excl_rank_from_spec(
                                            left_sym, above_sym, prev_sym, k_sym, rank, 0nat, 0usize,
                                        ) {
                                            None => None,
                                            Some(chosen) => Some((chosen, p_rk)),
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

#[verifier::opaque]
pub open spec fn decode_neighbor_match_loop_spec(
    bb: Seq<nat>,
    pos: int,
    valid: Seq<bool>,
    same_left: Seq<bool>,
    k_sym: usize,
    m: usize,
    inner_len: usize,
    row_stride: usize,
    plane_stride: usize,
    vol_stride: usize,
    use_dual_coder: bool,
    has_any_rank: bool,
    is_rice: bool,
    rank_k: u32,
    rank_width: u32,
    i: nat,
    n: usize,
    sym_idx: Seq<usize>,
) -> Option<(Seq<usize>, int)>
    decreases (n as nat) - i,
{
    if i >= (n as nat) {
        Some((sym_idx, pos))
    } else {
        match decode_neighbor_match_step_spec(
            bb, pos, valid, same_left, k_sym, m, inner_len, row_stride, plane_stride, vol_stride,
            use_dual_coder, has_any_rank, is_rice, rank_k, rank_width, i, sym_idx,
        ) {
            None => None,
            Some((chosen, next_pos)) => decode_neighbor_match_loop_spec(
                bb, next_pos, valid, same_left, k_sym, m, inner_len, row_stride, plane_stride,
                vol_stride, use_dual_coder, has_any_rank, is_rice, rank_k, rank_width,
                i + 1, n, sym_idx.push(chosen),
            ),
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_nd_index_grid_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    valid: Seq<bool>,
    k_sym: usize,
    eff_shape: Seq<usize>,
) -> Option<(Seq<usize>, int)> {
    let nm_opt: Option<(bool, int)> = if k_sym <= 32 {
        if pos < 0 || pos + 1 > bb.len() {
            None
        } else {
            Some((bb[pos] != 0, pos + 1))
        }
    } else {
        Some((true, pos))
    };
    match nm_opt {
        None => None,
        Some((false, p1)) => {
            let bits_idx: usize = ceil_log2_small_spec(k_sym) as usize;
            let init_gray = Seq::new(n as nat, |_j: int| 0u32);
            match decode_gray_planes_loop_spec(bb, p1, n, eff_shape, 0nat, bits_idx, init_gray) {
                None => None,
                Some((gray, pend)) => match decode_gray_to_sym_loop_spec(
                    valid, gray, k_sym, 0nat, n, Seq::empty(),
                ) {
                    None => None,
                    Some(sym_idx) => Some((sym_idx, pend)),
                },
            }
        }
        Some((true, p1)) => match decode_mask_spec(bb, p1, n as nat, eff_shape) {
            None => None,
            Some((same_left, p2)) => {
                let rw_raw = ceil_log2_small_spec(k_sym);
                let rank_width: u32 = if rw_raw < 1 { 1 } else { rw_raw };
                let use_dual_coder = k_sym > 4;
                let hdr_opt: Option<(bool, bool, u32, int)> = if use_dual_coder {
                    if p2 < 0 || p2 + 1 > bb.len() {
                        None
                    } else if bb[p2] == 0 {
                        Some((false, false, 0u32, p2 + 1))
                    } else {
                        let kh_raw = ceil_log2_small_spec(rank_width as usize);
                        let k_hdr_bits: u32 = if kh_raw < 1 { 1 } else { kh_raw };
                        if p2 + 2 + (k_hdr_bits as int) > bb.len() {
                            None
                        } else {
                            let ir = bb[p2 + 1] != 0;
                            let rk: u32 = wbits(bb, p2 + 2, k_hdr_bits as nat) as u32;
                            if rk >= rank_width {
                                None
                            } else {
                                Some((true, ir, rk, p2 + 2 + (k_hdr_bits as int)))
                            }
                        }
                    }
                } else {
                    Some((true, false, 0u32, p2))
                };
                match hdr_opt {
                    None => None,
                    Some((has_any_rank, is_rice, rank_k, p_loop)) => {
                        let m: usize = eff_shape.len() as usize;
                        let inner_len: usize = if m >= 1 { eff_shape[(m - 1) as int] } else { 1 };
                        let row_stride: usize = if m >= 2 { inner_len } else { 0 };
                        let plane_stride: usize = if m >= 2 {
                            let pr: nat = (eff_shape[(m - 2) as int] as nat) * (inner_len as nat);
                            if pr <= (usize::MAX as nat) { pr as usize } else { 0usize }
                        } else {
                            0
                        };
                        let vol_stride: usize = if m >= 3 {
                            let vr: nat = (eff_shape[(m - 3) as int] as nat) * (plane_stride as nat);
                            if vr <= (usize::MAX as nat) { vr as usize } else { 0usize }
                        } else {
                            0
                        };
                        decode_neighbor_match_loop_spec(
                            bb, p_loop, valid, same_left, k_sym, m, inner_len, row_stride,
                            plane_stride, vol_stride, use_dual_coder, has_any_rank, is_rice,
                            rank_k, rank_width, 0nat, n, Seq::empty(),
                        )
                    }
                }
            }
        },
    }
}

#[verifier::opaque]
pub open spec fn cat_mod(i: nat, d: nat) -> nat {
    i % d
}

proof fn lemma_cat_mod_zero(d: nat)
    requires d > 0,
    ensures cat_mod(0nat, d) == 0nat,
{
    reveal(cat_mod);
}

proof fn lemma_cat_mod_open(i: usize, d: usize)
    ensures d > 0 ==> cat_mod(i as nat, d as nat) == ((i % d) as nat),
{
    if d > 0 {
        reveal(cat_mod);
    }
}

proof fn lemma_mod_step(prev_i: int, d: int)
    requires
        prev_i >= 0,
        d > 0,
    ensures
        cat_mod((prev_i + 1) as nat, d as nat) == (if cat_mod(prev_i as nat, d as nat) + 1 == d as nat { 0nat } else { cat_mod(prev_i as nat, d as nat) + 1 }),
{
    reveal(cat_mod);
    let q = prev_i / d;
    let r = prev_i % d;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(prev_i, d);
    if r + 1 == d {
        assert(prev_i + 1 == (q + 1) * d + 0) by (nonlinear_arith)
            requires prev_i == d * q + r, r + 1 == d;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(prev_i + 1, d, q + 1, 0);
    } else {
        assert(prev_i + 1 == q * d + (r + 1)) by (nonlinear_arith)
            requires prev_i == d * q + r;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(prev_i + 1, d, q, r + 1);
    }
}

#[inline(always)]
fn inc_mod_counter(c: usize, d: usize, Ghost(prev_i): Ghost<int>) -> (res: usize)
    requires
        prev_i >= 0,
        d > 0 ==> (c as nat) == cat_mod(prev_i as nat, d as nat) && c < d,
        d == 0 ==> c == 0,
    ensures
        d > 0 ==> (res as nat) == cat_mod((prev_i + 1) as nat, d as nat) && res < d,
        d == 0 ==> res == 0,
{
    if d == 0 {
        0
    } else {
        proof { lemma_mod_step(prev_i, d as int); }
        let nxt = c + 1;
        if nxt == d { 0 } else { nxt }
    }
}

#[verifier::opaque]
spec fn nm_init_spec(
    bb: Seq<nat>,
    pos: int,
    valid: Seq<bool>,
    same_left: Seq<bool>,
    k_sym: usize,
    m: usize,
    inner_len: usize,
    row_stride: usize,
    plane_stride: usize,
    vol_stride: usize,
    use_dual_coder: bool,
    has_any_rank: bool,
    is_rice: bool,
    rank_k: u32,
    rank_width: u32,
    n: usize,
) -> Option<(Seq<usize>, int)> {
    decode_neighbor_match_loop_spec(
        bb, pos, valid, same_left, k_sym, m, inner_len, row_stride, plane_stride, vol_stride,
        use_dual_coder, has_any_rank, is_rice, rank_k, rank_width, 0nat, n, Seq::empty(),
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
#[inline(always)]
fn decode_neighbor_match_step_exec(
    reader: &mut BitReader<'_>,
    sym_idx: &mut Vec<usize>,
    valid: &[bool],
    same_left: &[bool],
    i: usize,
    n: usize,
    k_sym: usize,
    m: usize,
    inner_len: usize,
    row_stride: usize,
    plane_stride: usize,
    vol_stride: usize,
    use_dual_coder: bool,
    has_any_rank: bool,
    is_rice: bool,
    rank_k: u32,
    rank_width: u32,
    cur_col: usize,
    cur_pp: usize,
    cur_vp: usize,
) -> (res: Result<(), LpcodecError>)
    requires
        old(reader).wf(),
        old(sym_idx)@.len() == i,
        i < n,
        valid@.len() == n,
        same_left@.len() == n,
        2 <= k_sym <= MAX_TILE_PALETTE + 1,
        1 <= rank_width <= 9,
        has_any_rank && use_dual_coder ==> rank_k < rank_width,
        forall|j: int| 0 <= j < i ==> #[trigger] old(sym_idx)@[j] < k_sym,
        cur_col == (if m >= 1 && inner_len > 0 { cat_mod(i as nat, inner_len as nat) as usize } else { 0usize }),
        plane_stride > 0 ==> cur_pp == (cat_mod(i as nat, plane_stride as nat) as usize),
        vol_stride > 0 ==> cur_vp == (cat_mod(i as nat, vol_stride as nat) as usize),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(()) => {
                final(sym_idx)@.len() == i + 1
                && (forall|j: int| 0 <= j < i + 1 ==> #[trigger] final(sym_idx)@[j] < k_sym)
                && final(sym_idx)@.subrange(0, i as int) =~= old(sym_idx)@
                && decode_neighbor_match_step_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    valid@,
                    same_left@,
                    k_sym,
                    m,
                    inner_len,
                    row_stride,
                    plane_stride,
                    vol_stride,
                    use_dual_coder,
                    has_any_rank,
                    is_rice,
                    rank_k,
                    rank_width,
                    i as nat,
                    old(sym_idx)@,
                ) == Some((final(sym_idx)@[i as int], final(reader).pos() as int))
            }
            Err(_) => {
                decode_neighbor_match_step_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    valid@,
                    same_left@,
                    k_sym,
                    m,
                    inner_len,
                    row_stride,
                    plane_stride,
                    vol_stride,
                    use_dual_coder,
                    has_any_rank,
                    is_rice,
                    rank_k,
                    rank_width,
                    i as nat,
                    old(sym_idx)@,
                ).is_none()
            }
        },
{
    proof {
        lemma_bytes_bits(reader.data_spec());
        reveal(decode_neighbor_match_step_spec);
    }
    if !valid[i] {
        sym_idx.push(0);
        return Ok(());
    }
    let has_left = cur_col > 0 && i >= 1 && valid[i - 1];
    if has_left && same_left[i] {
        let v = sym_idx[i - 1];
        sym_idx.push(v);
        return Ok(());
    }

    let left_sym: Option<usize> = if has_left {
        Some(sym_idx[i - 1])
    } else {
        None
    };
    let above_sym: Option<usize> = if m >= 2
        && plane_stride > 0
        && row_stride > 0
        && cur_pp >= row_stride
        && i >= row_stride
        && valid[i - row_stride]
    {
        let a = sym_idx[i - row_stride];
        if Some(a) != left_sym { Some(a) } else { None }
    } else {
        None
    };
    let prev_sym: Option<usize> = if m >= 3
        && vol_stride > 0
        && plane_stride > 0
        && cur_vp >= plane_stride
        && i >= plane_stride
        && valid[i - plane_stride]
    {
        let p = sym_idx[i - plane_stride];
        if Some(p) != left_sym && Some(p) != above_sym {
            Some(p)
        } else {
            None
        }
    } else {
        None
    };

    if let Some(ab) = above_sym {
        if reader.read_bit()? {
            sym_idx.push(ab);
            return Ok(());
        }
    }
    if let Some(pr) = prev_sym {
        if reader.read_bit()? {
            sym_idx.push(pr);
            return Ok(());
        }
    }

    let n_excl: usize = (if left_sym.is_some() { 1 } else { 0 })
        + (if above_sym.is_some() { 1 } else { 0 })
        + (if prev_sym.is_some() { 1 } else { 0 });
    if n_excl >= k_sym {
        return Err(LpcodecError::InvalidHeader(
            "categorical remaining alphabet empty",
        ));
    }
    let rem_alpha: usize = k_sym - n_excl;
    let rank: usize = if rem_alpha == 1 {
        0
    } else if !use_dual_coder {
        read_truncated_binary(reader, rem_alpha)?
    } else {
        if !has_any_rank {
            return Err(LpcodecError::InvalidHeader(
                "categorical mismatch rank required when has_any_rank is false",
            ));
        }
        let rv_u64 = if is_rice {
            read_unsigned_rice_esc16(reader, rank_k, rank_width)?
        } else {
            read_unsigned_subexp(reader, rank_k, rank_width)?
        };
        if rv_u64 >= rem_alpha as u64 {
            return Err(LpcodecError::InvalidHeader(
                "categorical rank exceeds remaining alphabet",
            ));
        }
        rv_u64 as usize
    };

    let chosen = match resolve_excl_rank_exec(left_sym, above_sym, prev_sym, k_sym, rank) {
        Some(v) => v,
        None => {
            return Err(LpcodecError::InvalidHeader(
                "categorical rank failed to resolve symbol",
            ));
        }
    };
    sym_idx.push(chosen);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_neighbor_match_loop_exec(
    reader: &mut BitReader<'_>,
    valid: &[bool],
    same_left: &[bool],
    n: usize,
    k_sym: usize,
    m: usize,
    inner_len: usize,
    row_stride: usize,
    plane_stride: usize,
    vol_stride: usize,
    use_dual_coder: bool,
    has_any_rank: bool,
    is_rice: bool,
    rank_k: u32,
    rank_width: u32,
    Ghost(target): Ghost<Option<(Seq<usize>, int)>>,
) -> (res: Result<Vec<usize>, LpcodecError>)
    requires
        old(reader).wf(),
        valid@.len() == n,
        same_left@.len() == n,
        2 <= k_sym <= MAX_TILE_PALETTE + 1,
        1 <= rank_width <= 9,
        has_any_rank && use_dual_coder ==> rank_k < rank_width,
        target == nm_init_spec(
            bytes_bits(old(reader).data_spec()),
            old(reader).pos() as int,
            valid@,
            same_left@,
            k_sym,
            m,
            inner_len,
            row_stride,
            plane_stride,
            vol_stride,
            use_dual_coder,
            has_any_rank,
            is_rice,
            rank_k,
            rank_width,
            n,
        ),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(sym_idx) => {
                sym_idx@.len() == n
                && (forall|j: int| 0 <= j < n ==> #[trigger] sym_idx@[j] < k_sym)
                && target == Some((sym_idx@, final(reader).pos() as int))
            }
            Err(_) => {
                target.is_none()
            }
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    let ghost p0 = reader.pos() as int;
    proof {
        lemma_bytes_bits(reader.data_spec());
        assert(target == decode_neighbor_match_loop_spec(
            bb, p0, valid@, same_left@, k_sym, m, inner_len, row_stride, plane_stride,
            vol_stride, use_dual_coder, has_any_rank, is_rice, rank_k, rank_width,
            0nat, n, Seq::empty(),
        )) by {
            reveal(nm_init_spec);
        };
    }
    let mut sym_idx: Vec<usize> = Vec::with_capacity(n);
    let mut i: usize = 0;
    let mut col: usize = 0;
    let mut plane_pos: usize = 0;
    let mut vol_pos: usize = 0;
    proof {
        if inner_len > 0 { lemma_cat_mod_zero(inner_len as nat); }
        if plane_stride > 0 { lemma_cat_mod_zero(plane_stride as nat); }
        if vol_stride > 0 { lemma_cat_mod_zero(vol_stride as nat); }
    }
    while i < n
        invariant
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            bb.len() == 8 * old(reader).data_spec().len(),
            p0 == old(reader).pos() as int,
            valid@.len() == n,
            same_left@.len() == n,
            2 <= k_sym <= MAX_TILE_PALETTE + 1,
            1 <= rank_width <= 9,
            has_any_rank && use_dual_coder ==> rank_k < rank_width,
            0 <= i <= n,
            inner_len > 0 ==> (col as nat) == cat_mod(i as nat, inner_len as nat) && col < inner_len,
            inner_len == 0 ==> col == 0,
            plane_stride > 0 ==> (plane_pos as nat) == cat_mod(i as nat, plane_stride as nat) && plane_pos < plane_stride,
            plane_stride == 0 ==> plane_pos == 0,
            vol_stride > 0 ==> (vol_pos as nat) == cat_mod(i as nat, vol_stride as nat) && vol_pos < vol_stride,
            vol_stride == 0 ==> vol_pos == 0,
            sym_idx@.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] sym_idx@[j] < k_sym,
            target == decode_neighbor_match_loop_spec(
                bb, reader.pos() as int, valid@, same_left@, k_sym, m, inner_len, row_stride,
                plane_stride, vol_stride, use_dual_coder, has_any_rank, is_rice, rank_k,
                rank_width, i as nat, n, sym_idx@,
            ),
        decreases n - i,
    {
        let cur_col: usize = if m >= 1 && inner_len > 0 { col } else { 0 };
        let cur_pp: usize = plane_pos;
        let cur_vp: usize = vol_pos;
        let ghost pre_sym = sym_idx@;
        proof { reveal(decode_neighbor_match_loop_spec); }
        decode_neighbor_match_step_exec(
            reader,
            &mut sym_idx,
            valid,
            same_left,
            i,
            n,
            k_sym,
            m,
            inner_len,
            row_stride,
            plane_stride,
            vol_stride,
            use_dual_coder,
            has_any_rank,
            is_rice,
            rank_k,
            rank_width,
            cur_col,
            cur_pp,
            cur_vp,
        )?;
        proof {
            assert(sym_idx@ =~= pre_sym.push(sym_idx@[i as int]));
        }
        col = inc_mod_counter(col, inner_len, Ghost(i as int));
        plane_pos = inc_mod_counter(plane_pos, plane_stride, Ghost(i as int));
        vol_pos = inc_mod_counter(vol_pos, vol_stride, Ghost(i as int));
        i += 1;
    }
    proof { reveal(decode_neighbor_match_loop_spec); }
    Ok(sym_idx)
}

/// Decode an `n`-element categorical index grid (`2 <= k_sym <= 257`), proving every valid index `< k_sym`
/// and two-sided biconditional equivalence with `decode_nd_index_grid_spec`.
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn decode_nd_index_grid(
    reader: &mut BitReader<'_>,
    n: usize,
    valid: &[bool],
    k_sym: usize,
    eff_shape: &[usize],
) -> (res: Result<Vec<usize>, LpcodecError>)
    requires
        old(reader).wf(),
        valid@.len() == n,
        2 <= k_sym <= MAX_TILE_PALETTE + 1,
        eff_shape@.len() <= 15,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match decode_nd_index_grid_spec(
            bytes_bits(old(reader).data_spec()),
            old(reader).pos() as int,
            n,
            valid@,
            k_sym,
            eff_shape@,
        ) {
            Some((sv, end_p)) => {
                (match res {
                    Ok(sym_idx) => {
                        sym_idx@ == sv
                        && sym_idx@.len() == n
                        && forall|i: int| 0 <= i < n ==> #[trigger] sym_idx@[i] < k_sym
                    }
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
        reveal(decode_nd_index_grid_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let is_neighbor_match = if k_sym <= 32 {
        reader.read_bit()?
    } else {
        true
    };

    if !is_neighbor_match {
        let bits_idx: usize = ceil_log2_small(k_sym) as usize;
        let mut gray: Vec<u32> = Vec::with_capacity(n);
        let mut zi: usize = 0;
        while zi < n
            invariant
                0 <= zi <= n,
                gray@.len() == zi,
                forall|j: int| 0 <= j < zi ==> #[trigger] gray@[j] == 0u32,
            decreases n - zi,
        {
            gray.push(0);
            zi += 1;
        }
        proof {
            assert(gray@ =~= Seq::new(n as nat, |_j: int| 0u32));
        }
        let mut bp: usize = 0;
        while bp < bits_idx
            invariant
                reader.wf(),
                reader.data_spec() == old(reader).data_spec(),
                bb == bytes_bits(old(reader).data_spec()),
                bb.len() == 8 * old(reader).data_spec().len(),
                p_entry == old(reader).pos() as int,
                bits_idx <= 5,
                0 <= bp <= bits_idx,
                gray@.len() == n,
                forall|j: int| 0 <= j < n ==> #[trigger] gray@[j] < 32u32,
                decode_nd_index_grid_spec(bb, p_entry, n, valid@, k_sym, eff_shape@)
                    == match decode_gray_planes_loop_spec(
                        bb,
                        reader.pos() as int,
                        n,
                        eff_shape@,
                        bp as nat,
                        bits_idx,
                        gray@,
                    ) {
                        None => None,
                        Some((gr, pend)) => match decode_gray_to_sym_loop_spec(
                            valid@, gr, k_sym, 0nat, n, Seq::empty(),
                        ) {
                            None => None,
                            Some(sv) => Some((sv, pend)),
                        },
                    },
            decreases bits_idx - bp,
        {
            proof { reveal(decode_gray_planes_loop_spec); }
            let plane = decode_mask(reader, n, eff_shape)?;
            let bit_val: u32 = 1u32 << (bp as u32);
            let ghost prev_gray = gray@;
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= bp < 5,
                    bit_val == (1u32 << (bp as u32)),
                    0 <= i <= n,
                    plane@.len() == n,
                    prev_gray.len() == n,
                    gray@.len() == n,
                    forall|j: int| 0 <= j < n ==> #[trigger] gray@[j] < 32u32,
                    forall|j: int| 0 <= j < i ==> gray@[j] == (if plane@[j] { prev_gray[j] | bit_val } else { prev_gray[j] }),
                    forall|j: int| i <= j < n ==> gray@[j] == prev_gray[j],
                decreases n - i,
            {
                if plane[i] {
                    let cur = gray[i];
                    let nxt: u32 = cur | bit_val;
                    proof {
                        let bpu: u32 = bp as u32;
                        assert(bpu < 5u32 && cur < 32u32 && bit_val == (1u32 << bpu)
                            ==> (cur | bit_val) < 32u32)
                            by (bit_vector);
                    }
                    gray.set(i, nxt);
                }
                i += 1;
            }
            proof {
                assert(gray@ =~= Seq::new(n as nat, |j: int| {
                    if plane@[j] { prev_gray[j] | bit_val } else { prev_gray[j] }
                }));
            }
            bp += 1;
        }
        proof { reveal(decode_gray_planes_loop_spec); }

        let mut sym_idx: Vec<usize> = Vec::with_capacity(n);
        let mut i: usize = 0;
        while i < n
            invariant
                reader.wf(),
                reader.data_spec() == old(reader).data_spec(),
                bb == bytes_bits(old(reader).data_spec()),
                p_entry == old(reader).pos() as int,
                0 <= i <= n,
                valid@.len() == n,
                gray@.len() == n,
                2 <= k_sym,
                sym_idx@.len() == i,
                forall|j: int| 0 <= j < i ==> #[trigger] sym_idx@[j] < k_sym,
                decode_nd_index_grid_spec(bb, p_entry, n, valid@, k_sym, eff_shape@)
                    == match decode_gray_to_sym_loop_spec(
                        valid@, gray@, k_sym, i as nat, n, sym_idx@,
                    ) {
                        None => None,
                        Some(sv) => Some((sv, reader.pos() as int)),
                    },
            decreases n - i,
        {
            proof { reveal(decode_gray_to_sym_loop_spec); }
            if valid[i] {
                let g = gray[i];
                let idx_u32: u32 = g ^ (g >> 1) ^ (g >> 2) ^ (g >> 3) ^ (g >> 4);
                let idx: usize = idx_u32 as usize;
                if idx >= k_sym {
                    return Err(LpcodecError::InvalidHeader("palette Gray index out of range"));
                }
                sym_idx.push(idx);
            } else {
                sym_idx.push(0);
            }
            i += 1;
        }
        proof { reveal(decode_gray_to_sym_loop_spec); }
        return Ok(sym_idx);
    }

    let same_left = decode_mask(reader, n, eff_shape)?;
    let rw_raw = ceil_log2_small(k_sym);
    let rank_width: u32 = if rw_raw < 1 { 1 } else { rw_raw };
    let use_dual_coder = k_sym > 4;
    let (has_any_rank, is_rice, rank_k): (bool, bool, u32) = if use_dual_coder {
        let ghost p2 = reader.pos() as int;
        let har = reader.read_bit()?;
        if har {
            let kh_raw = ceil_log2_small(rank_width as usize);
            let k_hdr_bits: u32 = if kh_raw < 1 { 1 } else { kh_raw };
            let ir = match reader.read_bit() {
                Ok(b) => b,
                Err(e) => {
                    proof { assert(p2 + 2 + (k_hdr_bits as int) > bb.len()); }
                    return Err(e);
                }
            };
            let ghost p0 = reader.pos() as int;
            let rk_u64 = reader.read_bits(k_hdr_bits)?;
            proof {
                lemma_bytes_bits(old(reader).data_spec());
                lemma_wbits_bound(bytes_bits(old(reader).data_spec()), p0, k_hdr_bits as nat);
                lemma_pow2_eq_u64_shift(k_hdr_bits);
                assert(1u32 <= k_hdr_bits && k_hdr_bits <= 4u32 && rk_u64 < (1u64 << k_hdr_bits)
                    ==> rk_u64 < 16u64)
                    by (bit_vector);
            }
            let rk: u32 = rk_u64 as u32;
            if rk >= rank_width {
                return Err(LpcodecError::InvalidHeader(
                    "categorical rank k out of range",
                ));
            }
            (true, ir, rk)
        } else {
            (false, false, 0)
        }
    } else {
        (true, false, 0)
    };

    let m = eff_shape.len();
    let inner_len: usize = if m >= 1 { eff_shape[m - 1] } else { 1 };
    let row_stride: usize = if m >= 2 { inner_len } else { 0 };
    let plane_stride: usize = if m >= 2 {
        match eff_shape[m - 2].checked_mul(inner_len) {
            Some(p) => p,
            None => 0,
        }
    } else {
        0
    };
    let vol_stride: usize = if m >= 3 {
        match eff_shape[m - 3].checked_mul(plane_stride) {
            Some(v) => v,
            None => 0,
        }
    } else {
        0
    };

    proof { reveal(nm_init_spec); }
    decode_neighbor_match_loop_exec(
        reader,
        valid,
        same_left.as_slice(),
        n,
        k_sym,
        m,
        inner_len,
        row_stride,
        plane_stride,
        vol_stride,
        use_dual_coder,
        has_any_rank,
        is_rice,
        rank_k,
        rank_width,
        Ghost(decode_nd_index_grid_spec(bb, p_entry, n, valid@, k_sym, eff_shape@)),
    )
}

#[verifier::opaque]
pub open spec fn decode_semantic_cat_overlay_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    nodata_valid: Seq<bool>,
    eff_shape: Seq<usize>,
    sem_symbols: Seq<u64>,
) -> Option<(Seq<Option<u64>>, int)> {
    if pos < 0 || pos + 1 > bb.len() {
        None
    } else if bb[pos] == 0 {
        Some((Seq::new(n as nat, |_i: int| None), pos + 1))
    } else {
        match decode_unsigned_subexp_spec(bb, pos + 1, 2, 8) {
            None => None,
            Some((a_m1, p1)) => {
                let a_len: usize = ((a_m1 as usize) + 1) as usize;
                let dict_len: usize = sem_symbols.len() as usize;
                if a_len > 255 || (a_len as nat) > sem_symbols.len() {
                    None
                } else {
                    match decode_ordered_dict_subset_spec(bb, p1, a_len, dict_len) {
                        None => None,
                        Some((dict_idxs, p2)) => {
                            if p2 < 0 || p2 + 1 > bb.len() {
                                None
                            } else {
                                let has_any_cont = bb[p2] != 0;
                                let p3 = p2 + 1;
                                if !has_any_cont {
                                    if a_len == 1 {
                                        let sym = sem_symbols[dict_idxs[0] as int];
                                        let ov = Seq::new(n as nat, |i: int| {
                                            if nodata_valid[i] { Some(sym) } else { None }
                                        });
                                        Some((ov, p3))
                                    } else {
                                        match decode_nd_index_grid_spec(
                                            bb, p3, n, nodata_valid, a_len, eff_shape,
                                        ) {
                                            None => None,
                                            Some((pure_idx, pend)) => {
                                                let ov = Seq::new(n as nat, |i: int| {
                                                    if nodata_valid[i] {
                                                        Some(sem_symbols[dict_idxs[pure_idx[i] as int] as int])
                                                    } else {
                                                        None
                                                    }
                                                });
                                                Some((ov, pend))
                                            }
                                        }
                                    }
                                } else {
                                    let cf_opt: Option<(bool, int)> = if a_len >= 2 {
                                        if p3 + 1 > bb.len() {
                                            None
                                        } else {
                                            Some((bb[p3] != 0, p3 + 1))
                                        }
                                    } else {
                                        Some((true, p3))
                                    };
                                    match cf_opt {
                                        None => None,
                                        Some((cont_first, p4)) => match decode_nd_index_grid_spec(
                                            bb, p4, n, nodata_valid, (a_len + 1) as usize, eff_shape,
                                        ) {
                                            None => None,
                                            Some((grid_idx, pend)) => {
                                                let ov = Seq::new(n as nat, |i: int| {
                                                    if !nodata_valid[i] {
                                                        None
                                                    } else {
                                                        let g = grid_idx[i];
                                                        let raw_tag: usize = if a_len == 1 || cont_first {
                                                            g
                                                        } else if g == 0 {
                                                            1
                                                        } else if g == 1 {
                                                            0
                                                        } else {
                                                            g
                                                        };
                                                        if raw_tag >= 1 {
                                                            Some(sem_symbols[dict_idxs[(raw_tag - 1) as int] as int])
                                                        } else {
                                                            None
                                                        }
                                                    }
                                                });
                                                Some((ov, pend))
                                            }
                                        },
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

/// Decode a sub-chunk's semantic categorical overlay (`Some(raw)` on categorical pixels, `None` on continuous),
/// proved **sound and complete** against `decode_semantic_cat_overlay_rev0_spec`.
#[cfg_attr(verus_only, verifier::rlimit(60))]
pub(crate) fn decode_semantic_cat_overlay_rev0(
    reader: &mut BitReader<'_>,
    n: usize,
    nodata_valid: &[bool],
    eff_shape: &[usize],
    sem_dict: &Rev0CategoricalDict,
    dt: Rev0Dtype,
) -> (res: Result<Vec<Option<u64>>, LpcodecError>)
    requires
        old(reader).wf(),
        nodata_valid@.len() == n,
        sem_dict.wf(dt),
        eff_shape@.len() <= 15,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match decode_semantic_cat_overlay_rev0_spec(
            bytes_bits(old(reader).data_spec()),
            old(reader).pos() as int,
            n,
            nodata_valid@,
            eff_shape@,
            sem_dict.symbols@,
        ) {
            Some((ov_v, end_p)) => {
                (match res {
                    Ok(ov) => ov@ == ov_v && ov@.len() == n,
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
        reveal(decode_semantic_cat_overlay_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    if !reader.read_bit()? {
        let mut empty: Vec<Option<u64>> = Vec::with_capacity(n);
        let mut i: usize = 0;
        while i < n
            invariant
                0 <= i <= n,
                empty@.len() == i,
                forall|k: int| 0 <= k < i ==> #[trigger] empty@[k] == None::<u64>,
            decreases n - i,
        {
            empty.push(None);
            i += 1;
        }
        proof {
            assert(empty@ =~= Seq::new(n as nat, |_k: int| None::<u64>));
        }
        return Ok(empty);
    }

    let a_m1 = read_unsigned_subexp(reader, 2, 8)?;
    proof {
        lemma_pow2_eq_u64_shift(8);
        assert((1u64 << 8u32) == 256u64) by (bit_vector);
    }
    let a_len: usize = (a_m1 as usize) + 1;
    let dict_len = sem_dict.symbols.len();
    if a_len > 255 || a_len > dict_len {
        return Err(LpcodecError::InvalidHeader(
            "semantic cat a_len out of range",
        ));
    }
    let dict_idxs = read_ordered_dict_subset(reader, a_len, dict_len)?;
    let mut active_syms: Vec<u64> = Vec::with_capacity(a_len);
    let mut ai: usize = 0;
    while ai < a_len
        invariant
            0 <= ai <= a_len,
            dict_idxs@.len() == a_len,
            dict_len == sem_dict.symbols@.len(),
            forall|k: int| 0 <= k < a_len ==> #[trigger] dict_idxs@[k] < dict_len,
            active_syms@.len() == ai,
            forall|k: int| 0 <= k < ai ==> #[trigger] active_syms@[k] == sem_dict.symbols@[dict_idxs@[k] as int],
        decreases a_len - ai,
    {
        active_syms.push(sem_dict.symbols[dict_idxs[ai]]);
        ai += 1;
    }

    let has_any_cont = reader.read_bit()?;
    if !has_any_cont {
        if a_len == 1 {
            let sym = active_syms[0];
            let mut ov: Vec<Option<u64>> = Vec::with_capacity(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    nodata_valid@.len() == n,
                    ov@.len() == i,
                    forall|k: int| 0 <= k < i ==> #[trigger] ov@[k] == (if nodata_valid@[k] { Some(sym) } else { None }),
                decreases n - i,
            {
                if nodata_valid[i] {
                    ov.push(Some(sym));
                } else {
                    ov.push(None);
                }
                i += 1;
            }
            proof {
                assert(ov@ =~= Seq::new(n as nat, |k: int| if nodata_valid@[k] { Some(sym) } else { None }));
            }
            return Ok(ov);
        }
        let pure_idx = decode_nd_index_grid(reader, n, nodata_valid, a_len, eff_shape)?;
        let mut ov: Vec<Option<u64>> = Vec::with_capacity(n);
        let mut i: usize = 0;
        while i < n
            invariant
                0 <= i <= n,
                nodata_valid@.len() == n,
                pure_idx@.len() == n,
                active_syms@.len() == a_len,
                dict_idxs@.len() == a_len,
                forall|k: int| 0 <= k < a_len ==> #[trigger] active_syms@[k] == sem_dict.symbols@[dict_idxs@[k] as int],
                forall|j: int| 0 <= j < n ==> #[trigger] pure_idx@[j] < a_len,
                ov@.len() == i,
                forall|k: int| 0 <= k < i ==> #[trigger] ov@[k] == (if nodata_valid@[k] {
                    Some(sem_dict.symbols@[dict_idxs@[pure_idx@[k] as int] as int])
                } else {
                    None
                }),
            decreases n - i,
        {
            if nodata_valid[i] {
                ov.push(Some(active_syms[pure_idx[i]]));
            } else {
                ov.push(None);
            }
            i += 1;
        }
        proof {
            assert(ov@ =~= Seq::new(n as nat, |k: int| if nodata_valid@[k] {
                Some(sem_dict.symbols@[dict_idxs@[pure_idx@[k] as int] as int])
            } else {
                None
            }));
        }
        return Ok(ov);
    }

    let cont_first = if a_len >= 2 { reader.read_bit()? } else { true };
    let grid_idx = decode_nd_index_grid(reader, n, nodata_valid, a_len + 1, eff_shape)?;
    let mut ov: Vec<Option<u64>> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            nodata_valid@.len() == n,
            grid_idx@.len() == n,
            active_syms@.len() == a_len,
            dict_idxs@.len() == a_len,
            1 <= a_len <= 255,
            forall|k: int| 0 <= k < a_len ==> #[trigger] active_syms@[k] == sem_dict.symbols@[dict_idxs@[k] as int],
            forall|j: int| 0 <= j < n ==> #[trigger] grid_idx@[j] < a_len + 1,
            ov@.len() == i,
            forall|k: int| 0 <= k < i ==> #[trigger] ov@[k] == (if !nodata_valid@[k] {
                None
            } else {
                let g = grid_idx@[k];
                let raw_tag: usize = if a_len == 1 || cont_first {
                    g
                } else if g == 0 {
                    1
                } else if g == 1 {
                    0
                } else {
                    g
                };
                if raw_tag >= 1 {
                    Some(sem_dict.symbols@[dict_idxs@[(raw_tag - 1) as int] as int])
                } else {
                    None
                }
            }),
        decreases n - i,
    {
        if !nodata_valid[i] {
            ov.push(None);
        } else {
            let g = grid_idx[i];
            let raw_tag: usize = if a_len == 1 || cont_first {
                g
            } else if g == 0 {
                1
            } else if g == 1 {
                0
            } else {
                g
            };
            if raw_tag >= 1 {
                ov.push(Some(active_syms[raw_tag - 1]));
            } else {
                ov.push(None);
            }
        }
        i += 1;
    }
    proof {
        assert(ov@ =~= Seq::new(n as nat, |k: int| if !nodata_valid@[k] {
            None
        } else {
            let g = grid_idx@[k];
            let raw_tag: usize = if a_len == 1 || cont_first {
                g
            } else if g == 0 {
                1
            } else if g == 1 {
                0
            } else {
                g
            };
            if raw_tag >= 1 {
                Some(sem_dict.symbols@[dict_idxs@[(raw_tag - 1) as int] as int])
            } else {
                None
            }
        }));
    }
    Ok(ov)
}

} // verus!
