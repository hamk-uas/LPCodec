//! Formally verified `"LPCodec2"` Revision-0 single-tile (`sub-chunk`) decoder & raw fallback
//! (`0` `unsafe`, `0` `assume`, `0` `admit`, `0` `external_body`, `0` FPU), proved both sound
//! and complete (`Ok <=> Some`, `Err <=> None`) against pure mathematical specifications.

use vstd::prelude::*;

use crate::bitstream::{BitReader, BitWriter};
#[cfg(verus_only)]
use crate::bitstream::{
    align_zero_padded_spec, bytes_bits, finish_exact_spec, lemma_align_zero_padded_prefix,
    lemma_bytes_bits, lemma_bytes_bits_concat, lemma_finish_bits_exact, lemma_pow2_eq_u64_shift,
    lemma_wbits_bound, lemma_wbits_split, wbits,
};
use crate::decoder::{make_bool_vec, make_u64_vec};
use crate::dither::{
    dither_int_mulhi64, dither_u64_at, dither_u64_strided_x8, dither_u64_x16,
    float_rel_dither_recon,
};
#[cfg(verus_only)]
use crate::dither::{dither_int_mulhi64_spec, dither_u64_at_spec, float_rel_dither_recon_spec};
use crate::dtype::{Dtype, NodataValue};
#[cfg(verus_only)]
use crate::dtype::{le_bytes_to_u64_spec, shape_prod_spec};
use crate::error::LpcodecError;
use crate::float_map::{
    canonical_nan_bits, exp_bits, float_inverse, mantissa_bits, soft_ieee_mul_i64,
    FloatTransformMeta,
};
#[cfg(verus_only)]
use crate::float_map::{
    canonical_nan_bits_spec, exp_bits_spec, float_inverse_at_spec, mantissa_bits_spec,
    soft_ieee_mul_i64_spec,
};
use crate::mask::decode_mask;
#[cfg(verus_only)]
use crate::mask::decode_mask_spec;
use crate::order::{permute_u64_checked, permute_u8_owned_checked, unpermute_u64_checked, DimPlan};
#[cfg(verus_only)]
use crate::order::{
    effective_shape_from_seqs_spec, groups_sum, is_valid_perm, permute_seq_spec, permute_u64_spec,
    unpermute_u64_spec,
};
use crate::rev0_categorical::{
    decode_nd_index_grid, decode_semantic_cat_overlay_rev0, read_ordered_dict_subset,
    Rev0CategoricalDict,
};
#[cfg(verus_only)]
use crate::rev0_categorical::{
    decode_nd_index_grid_spec, decode_ordered_dict_subset_spec,
    decode_semantic_cat_overlay_rev0_spec, Rev0CategoricalDictView,
};
use crate::rev0_dither_cond::{
    decode_dither_cond_rev0, decode_dither_cond_uniform_rev0, int_dither_recon_precomp_rev0,
    int_dither_recon_rev0, int_dither_step_qcap_rev0, int_dither_recon_wide_rev0, Rev0DitherScale,
};
#[cfg(verus_only)]
use crate::rev0_dither_cond::{
    decode_dither_cond_rev0_spec, int_dither_recon_rev0_spec, int_dither_recon_wide_rev0_spec,
    int_dither_step_qcap_rev0_spec, u_q8_i16_to_i64_seq, Rev0DitherScaleSpec,
};
use crate::rev0_lp_cascade::{
    checked_shape_product_rev0, decode_lp_cascade_rev0, invert_int_gcd_scale_rev0,
    read_float_transform_meta_rev0, read_nan_payloads_rev0,
};
#[cfg(verus_only)]
use crate::rev0_lp_cascade::{
    decode_float_transform_meta_rev0_spec, decode_lp_cascade_rev0_spec,
    decode_nan_payloads_rev0_spec, invert_int_gcd_scale_rev0_spec,
};
use crate::rev0_prim::{
    clamp_raw_to_valid_range, compand_dither_recon_raw, int_signed_to_raw_rev0,
    packed_byte_len_checked, raw_step_next_down_rev0, raw_step_next_up_rev0,
    raw_within_valid_range_rev0, read_packed_elem, verify_packed_padding_zero, ResolvedValidRange,
    Rev0Dtype,
};
#[cfg(verus_only)]
use crate::rev0_prim::{
    clamp_raw_to_valid_range_spec, compand_dither_recon_raw_spec, int_signed_to_raw_rev0_spec,
    packed_byte_len_spec, packed_padding_zero_spec, raw_step_next_down_rev0_spec,
    raw_step_next_up_rev0_spec, raw_within_valid_range_rev0_spec, read_packed_elem_spec,
};
use crate::rev0_step_map::{
    eval_knot_terms_level, float_q4_sbits, int_q4_step, AxisKnotMode, InterpAxisTerm,
    Rev0LossySpec,
};
#[cfg(verus_only)]
use crate::rev0_step_map::{
    eval_knot_sum_rec_spec, float_q4_sbits_spec, int_q4_step_spec, sum_interp_max_offset_spec,
    sum_interp_shift_spec, Rev0LossySpecView,
};
use crate::subexp::{
    k_header_bits, read_signed_subexp, read_unsigned_subexp, sign_extend,
};
#[cfg(verus_only)]
use crate::subexp::{
    decode_signed_subexp_spec, decode_unsigned_subexp_spec, k_header_bits_spec, sign_extend_spec,
};

verus! {

pub const MAX_TILE_PALETTE_REV0: usize = 256;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Rev0ScMode {
    Lp,
    Constant,
    AllNodata,
    Palette,
    Raw,
}

#[verifier::opaque]
pub open spec fn decode_sc_mode_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    chunk_has_nodata: bool,
) -> Option<(Rev0ScMode, int)> {
    if pos < 0 || pos + 1 > bb.len() {
        None
    } else if bb[pos] == 0 {
        Some((Rev0ScMode::Lp, pos + 1))
    } else if pos + 2 > bb.len() {
        None
    } else if bb[pos + 1] == 0 {
        Some((Rev0ScMode::Constant, pos + 2))
    } else if chunk_has_nodata {
        if pos + 3 > bb.len() {
            None
        } else if bb[pos + 2] == 0 {
            Some((Rev0ScMode::AllNodata, pos + 3))
        } else if pos + 4 > bb.len() {
            None
        } else if bb[pos + 3] == 0 {
            Some((Rev0ScMode::Palette, pos + 4))
        } else {
            Some((Rev0ScMode::Raw, pos + 4))
        }
    } else if pos + 3 > bb.len() {
        None
    } else if bb[pos + 2] == 0 {
        Some((Rev0ScMode::Palette, pos + 3))
    } else {
        Some((Rev0ScMode::Raw, pos + 3))
    }
}

pub(crate) fn read_sc_mode_rev0(
    reader: &mut BitReader<'_>,
    chunk_has_nodata: bool,
) -> (res: Result<Rev0ScMode, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(m) => {
                (!chunk_has_nodata ==> m != Rev0ScMode::AllNodata)
                && decode_sc_mode_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    chunk_has_nodata,
                ) == Some((m, final(reader).pos() as int))
            }
            Err(_) => {
                decode_sc_mode_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    chunk_has_nodata,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_sc_mode_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    if !reader.read_bit()? {
        Ok(Rev0ScMode::Lp)
    } else if !reader.read_bit()? {
        Ok(Rev0ScMode::Constant)
    } else if chunk_has_nodata {
        if !reader.read_bit()? {
            Ok(Rev0ScMode::AllNodata)
        } else if !reader.read_bit()? {
            Ok(Rev0ScMode::Palette)
        } else {
            Ok(Rev0ScMode::Raw)
        }
    } else if !reader.read_bit()? {
        Ok(Rev0ScMode::Palette)
    } else {
        Ok(Rev0ScMode::Raw)
    }
}

/// Pure mathematical view of chunk-level context needed to decode a Revision-0 tile.
#[cfg(verus_only)]
pub struct Rev0TileHdrSpec {
    pub dtype: Rev0Dtype,
    pub ndim: usize,
    pub chunk_is_raw: bool,
    pub nodata: NodataValue,
    pub allow_lossy_bg: bool,
    pub chunk_int_mult: Option<u64>,
    pub chunk_key: Option<[u32; 4]>,
    pub valid_range: ResolvedValidRange,
    pub perm: Seq<usize>,
    pub groups: Seq<usize>,
    pub lossy_spec: Option<Rev0LossySpecView>,
    pub cat_dict: Option<Rev0CategoricalDictView>,
}

#[cfg(verus_only)]
impl Rev0TileHdrSpec {
    pub open spec fn wf(self) -> bool {
        self.dtype.is_canonical_spec()
            && self.ndim <= 15
            && is_valid_perm(self.perm, self.ndim as nat)
            && (self.ndim == 0 ==> self.groups.len() == 0)
            && (forall|i: int| 0 <= i < self.groups.len() ==> #[trigger] self.groups[i] >= 1)
            && groups_sum(self.groups, 0) == (self.ndim as nat)
            && self.valid_range.wf(self.dtype)
            && match self.cat_dict {
                Some(cd) => {
                    1 <= cd.symbols.len() <= 4096
                    && (!cd.is_semantic_protected ==> cd.symbols.len() >= 2)
                    && (forall|i: int| 0 <= i < cd.symbols.len() ==>
                        (#[trigger] cd.symbols[i] & self.dtype.width_mask_spec()) == cd.symbols[i])
                    && (forall|i: int, j: int|
                        0 <= i < j < cd.symbols.len() ==> cd.symbols[i] != cd.symbols[j])
                }
                None => true,
            }
    }
}

/// Concrete chunk-level context shared across `rev0_decoder` and `ChunkDirectory`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rev0TileHdr {
    pub dtype: Rev0Dtype,
    pub ndim: usize,
    pub chunk_is_raw: bool,
    pub nodata: NodataValue,
    pub allow_lossy_bg: bool,
    pub chunk_int_mult: Option<u64>,
    pub chunk_key: Option<[u32; 4]>,
    pub valid_range: ResolvedValidRange,
    pub plan: DimPlan,
    pub lossy_spec: Option<Rev0LossySpec>,
    pub cat_dict: Option<Rev0CategoricalDict>,
}

impl Rev0TileHdr {
    pub open spec fn spec_view(&self) -> Rev0TileHdrSpec {
        Rev0TileHdrSpec {
            dtype: self.dtype,
            ndim: self.ndim,
            chunk_is_raw: self.chunk_is_raw,
            nodata: self.nodata,
            allow_lossy_bg: self.allow_lossy_bg,
            chunk_int_mult: self.chunk_int_mult,
            chunk_key: self.chunk_key,
            valid_range: self.valid_range,
            perm: self.plan.perm_spec(),
            groups: self.plan.groups_spec(),
            lossy_spec: match self.lossy_spec {
                Some(ls) => Some(ls.spec_view()),
                None => None,
            },
            cat_dict: match self.cat_dict {
                Some(cd) => Some(cd.spec_view()),
                None => None,
            },
        }
    }

    pub open spec fn wf(&self) -> bool {
        self.dtype.is_canonical_spec()
            && self.ndim <= 15
            && self.plan.wf(self.ndim as nat)
            && self.valid_range.wf(self.dtype)
            && match self.cat_dict {
                Some(cd) => cd.wf(self.dtype),
                None => true,
            }
    }

    pub(crate) fn check_wf(&self) -> (ok: bool)
        ensures
            ok == self.wf(),
    {
        let dt_ok = match self.dtype {
            Rev0Dtype::IntBits(w) | Rev0Dtype::UintBits(w) => {
                1 <= w && w <= 63 && w != 8 && w != 16 && w != 32
            }
            _ => true,
        };
        if !dt_ok || self.ndim > 15 {
            return false;
        }
        if self.plan.validate(self.ndim).is_err() {
            return false;
        }
        let dt = self.dtype;
        let wm = dt.width_mask();
        let is_fl = dt.is_float();
        match self.valid_range.min_raw {
            None => {}
            Some(lo) => {
                if (lo & wm) != lo
                    || (is_fl && !crate::rev0_prim::raw_float_is_finite_rev0(dt, lo))
                {
                    return false;
                }
            }
        }
        match self.valid_range.max_raw {
            None => {}
            Some(hi) => {
                if (hi & wm) != hi
                    || (is_fl && !crate::rev0_prim::raw_float_is_finite_rev0(dt, hi))
                {
                    return false;
                }
            }
        }
        if let (Some(lo), Some(hi)) = (self.valid_range.min_raw, self.valid_range.max_raw) {
            if crate::rev0_prim::raw_total_order_key(dt, lo)
                > crate::rev0_prim::raw_total_order_key(dt, hi)
            {
                return false;
            }
        }
        if let Some(ref cd) = self.cat_dict {
            let len = cd.symbols.len();
            if len < 1 || len > 4096 || (!cd.is_semantic_protected && len < 2) {
                return false;
            }
            let mut i: usize = 0;
            while i < len
                invariant
                    0 <= i <= len,
                    len == cd.symbols@.len(),
                    self.cat_dict == Some(*cd),
                    dt == self.dtype,
                    wm == dt.width_mask_spec(),
                    forall|a: int| 0 <= a < i ==> (#[trigger] cd.symbols@[a] & wm) == cd.symbols@[a],
                    forall|a: int, b: int|
                        0 <= a < i && a < b < len ==> cd.symbols@[a] != cd.symbols@[b],
                decreases len - i,
            {
                let si = cd.symbols[i];
                if (si & wm) != si {
                    proof {
                        let _ = cd.symbols@[i as int];
                        assert(!cd.wf(dt));
                        assert(!self.wf());
                    }
                    return false;
                }
                let mut j: usize = i + 1;
                while j < len
                    invariant
                        i + 1 <= j <= len,
                        i < len,
                        len == cd.symbols@.len(),
                        self.cat_dict == Some(*cd),
                        dt == self.dtype,
                        si == cd.symbols@[i as int],
                        forall|b: int| (i as int) < b < j ==> cd.symbols@[i as int] != cd.symbols@[b],
                    decreases len - j,
                {
                    if cd.symbols[j] == si {
                        proof {
                            assert(0 <= (i as int) < (j as int) < cd.symbols@.len());
                            assert(cd.symbols@[i as int] == cd.symbols@[j as int]);
                            assert(!cd.wf(dt));
                            assert(!self.wf());
                        }
                        return false;
                    }
                    j += 1;
                }
                i += 1;
            }
        }
        true
    }
}

#[verifier::opaque]
pub open spec fn compute_positive_strides_loop_spec(
    shape: Seq<usize>,
    n: usize,
    a: nat,
    acc: Seq<usize>,
) -> Option<Seq<usize>>
    decreases shape.len() - a,
{
    if a >= shape.len() {
        Some(acc)
    } else {
        let sub_s = shape.subrange((a + 1) as int, shape.len() as int);
        let p_nat = shape_prod_spec(sub_s, sub_s.len() as int);
        if p_nat == 0 || p_nat > usize::MAX as nat || p_nat > (n as nat) {
            None
        } else {
            compute_positive_strides_loop_spec(shape, n, a + 1, acc.push(p_nat as usize))
        }
    }
}

proof fn lemma_shape_prod_subrange_eq_suffix(shape: Seq<usize>, start: int)
    requires
        0 <= start <= shape.len(),
    ensures
        shape_prod_spec(shape.subrange(start, shape.len() as int), (shape.len() - start) as int)
            == crate::order::shape_suffix_prod(shape, start),
{
    let sub = shape.subrange(start, shape.len() as int);
    crate::order::lemma_shape_prod_eq_suffix_prod(sub);
    lemma_suffix_prod_subrange(shape, start, 0);
}

proof fn lemma_suffix_prod_subrange(shape: Seq<usize>, start: int, off: int)
    requires
        0 <= start <= shape.len(),
        0 <= off <= shape.len() - start,
    ensures
        crate::order::shape_suffix_prod(shape.subrange(start, shape.len() as int), off)
            == crate::order::shape_suffix_prod(shape, start + off),
    decreases (shape.len() - start) - off,
{
    if off < shape.len() - start {
        lemma_suffix_prod_subrange(shape, start, off + 1);
    }
}

#[verifier::opaque]
pub open spec fn compute_positive_strides_rev0_spec(
    shape: Seq<usize>,
    n: usize,
) -> Option<Seq<usize>> {
    compute_positive_strides_loop_spec(shape, n, 0, Seq::empty())
}

pub(crate) fn compute_positive_strides_rev0(
    shape: &[usize],
    n: usize,
) -> (res: Result<Vec<usize>, LpcodecError>)
    ensures
        match res {
            Ok(st) => {
                st@.len() == shape@.len()
                && (forall|a: int| #![trigger st@[a]] 0 <= a < st@.len() ==>
                    1 <= (st@[a] as nat) <= (n as nat) + 1
                    && st@[a] as nat == crate::order::shape_suffix_prod(shape@, a + 1))
                && compute_positive_strides_rev0_spec(shape@, n) == Some(st@)
            }
            Err(_) => compute_positive_strides_rev0_spec(shape@, n).is_none(),
        },
{
    proof { reveal(compute_positive_strides_rev0_spec); }
    let m = shape.len();
    let mut st: Vec<usize> = Vec::with_capacity(m);
    proof { assert(st@ =~= Seq::empty()); }
    let mut a: usize = 0;
    while a < m
        invariant
            0 <= a <= m,
            m == shape@.len(),
            st@.len() == a,
            forall|k: int| #![trigger st@[k]] 0 <= k < a ==>
                1 <= (st@[k] as nat) <= (n as nat) + 1
                && st@[k] as nat == crate::order::shape_suffix_prod(shape@, k + 1),
            compute_positive_strides_rev0_spec(shape@, n)
                == compute_positive_strides_loop_spec(shape@, n, a as nat, st@),
        decreases m - a,
    {
        proof { reveal(compute_positive_strides_loop_spec); }
        let tail = &shape[(a + 1)..];
        proof {
            assert(tail@ =~= shape@.subrange((a + 1) as int, m as int));
            lemma_shape_prod_subrange_eq_suffix(shape@, (a + 1) as int);
        }
        let s_a = checked_shape_product_rev0(tail)?;
        if s_a == 0 || s_a > n {
            return Err(LpcodecError::InvalidHeader("invalid zero or oversized axis stride"));
        }
        let ghost pre_st = st@;
        st.push(s_a);
        proof { assert(st@ =~= pre_st.push(s_a)); }
        a += 1;
    }
    proof { reveal(compute_positive_strides_loop_spec); }
    Ok(st)
}

pub open spec fn permute_tile_u64_rev0_spec(
    src: Seq<u64>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
) -> Seq<u64> {
    if src.len() == 0 {
        Seq::empty()
    } else {
        permute_u64_spec(src, clipped, perm)
    }
}

pub open spec fn unpermute_tile_u64_rev0_spec(
    src: Seq<u64>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
) -> Seq<u64> {
    if src.len() == 0 {
        Seq::empty()
    } else {
        unpermute_u64_spec(src, clipped, perm)
    }
}

pub(crate) fn permute_tile_u64_rev0(
    src: &[u64],
    clipped: &[usize],
    perm: &[usize],
) -> (out: Vec<u64>)
    requires
        crate::order::is_valid_perm(perm@, clipped@.len()),
        src@.len() as nat == shape_prod_spec(clipped@, clipped@.len() as int),
    ensures
        out@.len() == src@.len(),
        out@ == permute_tile_u64_rev0_spec(src@, clipped@, perm@),
{
    if src.len() == 0 {
        let v: Vec<u64> = Vec::new();
        proof { assert(v@ =~= Seq::empty()); }
        return v;
    }
    proof {
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(clipped@, clipped@.len() as int);
        crate::order::lemma_shape_prod_eq_suffix_prod(clipped@);
    }
    let out = permute_u64_checked(src, clipped, perm).unwrap();
    proof { assert(out@ =~= permute_u64_spec(src@, clipped@, perm@)); }
    out
}

pub(crate) fn unpermute_tile_u64_rev0(
    src: &[u64],
    clipped: &[usize],
    perm: &[usize],
) -> (out: Vec<u64>)
    requires
        crate::order::is_valid_perm(perm@, clipped@.len()),
        src@.len() as nat == shape_prod_spec(clipped@, clipped@.len() as int),
        forall|k: int| 0 <= k < src@.len() ==> (#[trigger] src@[k] & u64::MAX) == src@[k],
    ensures
        out@.len() == src@.len(),
        out@ == unpermute_tile_u64_rev0_spec(src@, clipped@, perm@),
{
    if src.len() == 0 {
        let v: Vec<u64> = Vec::new();
        proof { assert(v@ =~= Seq::empty()); }
        return v;
    }
    proof {
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(clipped@, clipped@.len() as int);
        crate::order::lemma_shape_prod_eq_suffix_prod(clipped@);
    }
    let out = unpermute_u64_checked(src, clipped, perm).unwrap();
    proof { assert(out@ =~= unpermute_u64_spec(src@, clipped@, perm@)); }
    out
}

#[verifier::opaque]
pub open spec fn compute_elem_global_idx_loop_spec(
    idx: usize,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    clip_strides: Seq<usize>,
    full_strides: Seq<usize>,
    d: nat,
    g_acc: usize,
) -> Option<usize>
    decreases clipped.len() - d,
{
    if d >= clipped.len() {
        Some(g_acc)
    } else {
        let cd = clipped[d as int];
        if cd == 0 {
            None
        } else {
            let local_c: usize = ((idx / clip_strides[d as int]) % cd) as usize;
            let gc_nat: nat = (origin[d as int] as nat) + (local_c as nat);
            if gc_nat > usize::MAX as nat {
                None
            } else {
                let term_nat: nat = gc_nat * (full_strides[d as int] as nat);
                if term_nat > usize::MAX as nat {
                    None
                } else {
                    let next_nat: nat = (g_acc as nat) + term_nat;
                    if next_nat > usize::MAX as nat {
                        None
                    } else {
                        compute_elem_global_idx_loop_spec(
                            idx,
                            origin,
                            clipped,
                            clip_strides,
                            full_strides,
                            d + 1,
                            next_nat as usize,
                        )
                    }
                }
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn compute_elem_global_idx_rev0_spec(
    idx: usize,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    clip_strides: Seq<usize>,
    full_strides: Seq<usize>,
) -> Option<usize> {
    compute_elem_global_idx_loop_spec(idx, origin, clipped, clip_strides, full_strides, 0, 0)
}

pub(crate) fn compute_elem_global_idx_rev0(
    idx: usize,
    origin: &[usize],
    clipped: &[usize],
    clip_strides: &[usize],
    full_strides: &[usize],
) -> (res: Result<usize, LpcodecError>)
    requires
        origin@.len() == clipped@.len(),
        clip_strides@.len() == clipped@.len(),
        full_strides@.len() == clipped@.len(),
        forall|k: int| #![trigger clip_strides@[k]] 0 <= k < clip_strides@.len() ==> clip_strides@[k] >= 1,
    ensures
        match res {
            Ok(g) => {
                compute_elem_global_idx_rev0_spec(
                    idx,
                    origin@,
                    clipped@,
                    clip_strides@,
                    full_strides@,
                ) == Some(g)
            }
            Err(_) => {
                compute_elem_global_idx_rev0_spec(
                    idx,
                    origin@,
                    clipped@,
                    clip_strides@,
                    full_strides@,
                ).is_none()
            }
        },
{
    proof { reveal(compute_elem_global_idx_rev0_spec); }
    let ndim = clipped.len();
    let mut g_idx: usize = 0;
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            ndim == clipped@.len(),
            origin@.len() == ndim,
            clip_strides@.len() == ndim,
            full_strides@.len() == ndim,
            forall|k: int| #![trigger clip_strides@[k]] 0 <= k < ndim ==> clip_strides@[k] >= 1,
            compute_elem_global_idx_rev0_spec(
                idx,
                origin@,
                clipped@,
                clip_strides@,
                full_strides@,
            ) == compute_elem_global_idx_loop_spec(
                idx,
                origin@,
                clipped@,
                clip_strides@,
                full_strides@,
                d as nat,
                g_idx,
            ),
        decreases ndim - d,
    {
        proof { reveal(compute_elem_global_idx_loop_spec); }
        let cd = clipped[d];
        if cd == 0 {
            return Err(LpcodecError::InvalidHeader("zero clipped dim on non-empty tile"));
        }
        let local_c = (idx / clip_strides[d]) % cd;
        let global_c = match origin[d].checked_add(local_c) {
            Some(v) => v,
            None => return Err(LpcodecError::InvalidHeader("global coord overflow")),
        };
        let term = match global_c.checked_mul(full_strides[d]) {
            Some(v) => v,
            None => return Err(LpcodecError::InvalidHeader("global stride overflow")),
        };
        g_idx = match g_idx.checked_add(term) {
            Some(v) => v,
            None => return Err(LpcodecError::InvalidHeader("global flat index overflow")),
        };
        d += 1;
    }
    proof { reveal(compute_elem_global_idx_loop_spec); }
    Ok(g_idx)
}

#[verifier::opaque]
pub open spec fn fill_r64_orig_loop_spec(
    chunk_key: [u32; 4],
    full_strides: Seq<usize>,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    clip_strides: Seq<usize>,
    idx: nat,
    n: usize,
    acc: Seq<u64>,
) -> Option<Seq<u64>>
    decreases (n as nat) - idx,
{
    if idx >= n as nat {
        Some(acc)
    } else {
        match compute_elem_global_idx_rev0_spec(
            idx as usize,
            origin,
            clipped,
            clip_strides,
            full_strides,
        ) {
            None => None,
            Some(g_idx) => fill_r64_orig_loop_spec(
                chunk_key,
                full_strides,
                origin,
                clipped,
                clip_strides,
                idx + 1,
                n,
                acc.push(dither_u64_at_spec(chunk_key, g_idx as nat)),
            ),
        }
    }
}

#[verifier::opaque]
pub open spec fn fill_subchunk_global_r64_perm_rev0_spec(
    chunk_key: [u32; 4],
    full_strides: Seq<usize>,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    n: usize,
) -> Option<Seq<u64>> {
    if n == 0 {
        Some(Seq::empty())
    } else if clipped.len() == 0 {
        if n != 1 {
            None
        } else {
            Some(seq![dither_u64_at_spec(chunk_key, 0nat)])
        }
    } else {
        match compute_positive_strides_rev0_spec(clipped, n) {
            None => None,
            Some(clip_strides) => match fill_r64_orig_loop_spec(
                chunk_key,
                full_strides,
                origin,
                clipped,
                clip_strides,
                0,
                n,
                Seq::empty(),
            ) {
                None => None,
                Some(r64_orig) => Some(permute_tile_u64_rev0_spec(r64_orig, clipped, perm)),
            },
        }
    }
}

proof fn lemma_compute_global_idx_eq_dot_safe(
    idx: usize,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    clip_strides: Seq<usize>,
    full_strides: Seq<usize>,
    d: nat,
    g_acc: usize,
)
    requires
        clipped.len() >= 1,
        origin.len() == clipped.len(),
        clip_strides.len() == clipped.len(),
        full_strides.len() == clipped.len(),
        d <= clipped.len(),
        forall|k: int| 0 <= k < clipped.len() ==> clipped[k] >= 1 && (origin[k] as nat) + ((clipped[k] - 1) as nat) <= usize::MAX as nat,
        forall|k: int| 0 <= k < clipped.len() ==>
            clip_strides[k] as nat == crate::order::shape_suffix_prod(clipped, k + 1),
        ({
            let max_c = Seq::new(clipped.len(), |k: int| (origin[k] as nat) + ((clipped[k] - 1) as nat));
            let f_nat = Seq::new(clipped.len(), |k: int| full_strides[k] as nat);
            (g_acc as nat) + crate::order::dot_from(max_c, f_nat, d as int) <= usize::MAX as nat
        }),
    ensures
        ({
            let c_nat = Seq::new(clipped.len(), |k: int| (origin[k] as nat) + crate::order::coord_at(idx as nat, clipped, k));
            let f_nat = Seq::new(clipped.len(), |k: int| full_strides[k] as nat);
            compute_elem_global_idx_loop_spec(idx, origin, clipped, clip_strides, full_strides, d, g_acc)
                == Some(((g_acc as nat) + crate::order::dot_from(c_nat, f_nat, d as int)) as usize)
        }),
    decreases clipped.len() - d,
{
    reveal_with_fuel(compute_elem_global_idx_loop_spec, 2);
    let n_d = clipped.len();
    let max_c = Seq::new(n_d, |k: int| (origin[k] as nat) + ((clipped[k] - 1) as nat));
    let c_nat = Seq::new(n_d, |k: int| (origin[k] as nat) + crate::order::coord_at(idx as nat, clipped, k));
    let f_nat = Seq::new(n_d, |k: int| full_strides[k] as nat);
    if d < n_d {
        let cd = clipped[d as int];
        crate::order::lemma_suffix_prod_pos(clipped, d as int + 1);
        let st = clip_strides[d as int];
        let lc: usize = ((idx / st) % cd) as usize;
        assert(lc as nat == crate::order::coord_at(idx as nat, clipped, d as int));
        assert(lc < cd);
        let gc_nat: nat = (origin[d as int] as nat) + (lc as nat);
        let term_nat: nat = gc_nat * (full_strides[d as int] as nat);
        let max_term: nat = max_c[d as int] * f_nat[d as int];
        assert(gc_nat <= max_c[d as int]);
        assert(term_nat <= max_term) by (nonlinear_arith)
            requires gc_nat <= max_c[d as int], term_nat == gc_nat * f_nat[d as int], max_term == max_c[d as int] * f_nat[d as int];
        let next_nat: nat = (g_acc as nat) + term_nat;
        assert(next_nat + crate::order::dot_from(max_c, f_nat, (d + 1) as int) <= usize::MAX as nat);
        lemma_compute_global_idx_eq_dot_safe(
            idx, origin, clipped, clip_strides, full_strides, d + 1, next_nat as usize,
        );
    }
}

proof fn lemma_fill_r64_orig_loop_eq_seq(
    chunk_key: [u32; 4],
    full_strides: Seq<usize>,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    clip_strides: Seq<usize>,
    idx: nat,
    n: usize,
    acc: Seq<u64>,
)
    requires
        clipped.len() >= 1,
        origin.len() == clipped.len(),
        clip_strides.len() == clipped.len(),
        full_strides.len() == clipped.len(),
        idx <= n,
        acc.len() == idx,
        forall|k: int| 0 <= k < clipped.len() ==> clipped[k] >= 1 && (origin[k] as nat) + ((clipped[k] - 1) as nat) <= usize::MAX as nat,
        forall|k: int| 0 <= k < clipped.len() ==>
            clip_strides[k] as nat == crate::order::shape_suffix_prod(clipped, k + 1),
        ({
            let max_c = Seq::new(clipped.len(), |k: int| (origin[k] as nat) + ((clipped[k] - 1) as nat));
            let f_nat = Seq::new(clipped.len(), |k: int| full_strides[k] as nat);
            crate::order::dot_from(max_c, f_nat, 0) <= usize::MAX as nat
        }),
        forall|i: int| 0 <= i < idx ==> ({
            let c_nat = Seq::new(clipped.len(), |k: int| (origin[k] as nat) + crate::order::coord_at(i as nat, clipped, k));
            let f_nat = Seq::new(clipped.len(), |k: int| full_strides[k] as nat);
            #[trigger] acc[i] == dither_u64_at_spec(chunk_key, crate::order::dot_from(c_nat, f_nat, 0))
        }),
    ensures
        fill_r64_orig_loop_spec(chunk_key, full_strides, origin, clipped, clip_strides, idx, n, acc)
            == Some(Seq::new(n as nat, |i: int| {
                let c_nat = Seq::new(clipped.len(), |k: int| (origin[k] as nat) + crate::order::coord_at(i as nat, clipped, k));
                let f_nat = Seq::new(clipped.len(), |k: int| full_strides[k] as nat);
                dither_u64_at_spec(chunk_key, crate::order::dot_from(c_nat, f_nat, 0))
            })),
    decreases (n as nat) - idx,
{
    reveal_with_fuel(fill_r64_orig_loop_spec, 2);
    let target = Seq::new(n as nat, |i: int| {
        let c_nat = Seq::new(clipped.len(), |k: int| (origin[k] as nat) + crate::order::coord_at(i as nat, clipped, k));
        let f_nat = Seq::new(clipped.len(), |k: int| full_strides[k] as nat);
        dither_u64_at_spec(chunk_key, crate::order::dot_from(c_nat, f_nat, 0))
    });
    if idx >= n as nat {
        assert(acc =~= target);
    } else {
        reveal(compute_elem_global_idx_rev0_spec);
        lemma_compute_global_idx_eq_dot_safe(
            idx as usize, origin, clipped, clip_strides, full_strides, 0, 0,
        );
        let c_nat = Seq::new(clipped.len(), |k: int| (origin[k] as nat) + crate::order::coord_at(idx, clipped, k));
        let max_c = Seq::new(clipped.len(), |k: int| (origin[k] as nat) + ((clipped[k] - 1) as nat));
        let f_nat = Seq::new(clipped.len(), |k: int| full_strides[k] as nat);
        assert forall|k: int| 0 <= k < clipped.len() implies c_nat[k] <= max_c[k] by {
            crate::order::lemma_suffix_prod_pos(clipped, k + 1);
        };
        lemma_dot_from_le_mono(c_nat, max_c, f_nat, 0);
        let g = crate::order::dot_from(c_nat, f_nat, 0);
        assert((g as usize) as nat == g);
        let next_acc = acc.push(dither_u64_at_spec(chunk_key, g));
        lemma_fill_r64_orig_loop_eq_seq(
            chunk_key, full_strides, origin, clipped, clip_strides, idx + 1, n, next_acc,
        );
    }
}

proof fn lemma_perm_global_idx_eq_orig(
    origin: Seq<usize>,
    clipped: Seq<usize>,
    full_strides: Seq<usize>,
    perm: Seq<usize>,
    j: nat,
)
    requires
        clipped.len() >= 1,
        origin.len() == clipped.len(),
        full_strides.len() == clipped.len(),
        crate::order::is_valid_perm(perm, clipped.len()),
        forall|k: int| 0 <= k < clipped.len() ==> clipped[k] >= 1,
        j < crate::order::shape_suffix_prod(clipped, 0),
    ensures
        ({
            let orig_i = crate::order::perm_to_orig_flat(clipped, perm, j);
            let pshape = crate::order::perm_shape_spec(clipped, perm);
            let oc = Seq::new(clipped.len(), |k: int| (origin[k] as nat) + crate::order::coord_at(orig_i, clipped, k));
            let of = Seq::new(clipped.len(), |k: int| full_strides[k] as nat);
            let pc = Seq::new(clipped.len(), |d: int| (origin[perm[d] as int] as nat) + crate::order::coord_at(j, pshape, d));
            let pf = Seq::new(clipped.len(), |d: int| full_strides[perm[d] as int] as nat);
            crate::order::dot_from(oc, of, 0) == crate::order::dot_from(pc, pf, 0)
        }),
{
    let n_d = clipped.len();
    let orig_i = crate::order::perm_to_orig_flat(clipped, perm, j);
    let pshape = crate::order::perm_shape_spec(clipped, perm);
    let oc = Seq::new(n_d, |k: int| (origin[k] as nat) + crate::order::coord_at(orig_i, clipped, k));
    let of = Seq::new(n_d, |k: int| full_strides[k] as nat);
    let pc = Seq::new(n_d, |d: int| (origin[perm[d] as int] as nat) + crate::order::coord_at(j, pshape, d));
    let pf = Seq::new(n_d, |d: int| full_strides[perm[d] as int] as nat);
    assert(Seq::new(n_d, |d: int| oc[perm[d] as int]) =~= pc) by {
        assert forall|d: int| 0 <= d < n_d implies oc[perm[d] as int] == pc[d] by {
            crate::order::lemma_perm_to_orig_coord(clipped, perm, j, d);
        };
    };
    assert(Seq::new(n_d, |d: int| of[perm[d] as int]) =~= pf);
    crate::order::lemma_dot_sum_perm_invariant(oc, of, perm, n_d);
}

pub open spec fn perm_global_idx_spec(
    p_origin: Seq<usize>,
    pshape: Seq<usize>,
    p_fstrides: Seq<usize>,
    j: nat,
) -> nat {
    let pc = Seq::new(pshape.len(), |k: int| (p_origin[k] as nat) + crate::order::coord_at(j, pshape, k));
    let pf_nat = Seq::new(pshape.len(), |k: int| p_fstrides[k] as nat);
    crate::order::dot_from(pc, pf_nat, 0)
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn fill_subchunk_global_r64_perm_rev0(
    chunk_key: [u32; 4],
    full_strides: &[usize],
    origin: &[usize],
    clipped: &[usize],
    perm: &[usize],
    n: usize,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        full_strides@.len() == origin@.len(),
        clipped@.len() == origin@.len(),
        perm@.len() == origin@.len(),
        crate::order::is_valid_perm(perm@, clipped@.len()),
        n as nat == shape_prod_spec(clipped@, clipped@.len() as int),
    ensures
        match res {
            Ok(v) => {
                v@.len() == n
                && fill_subchunk_global_r64_perm_rev0_spec(
                    chunk_key,
                    full_strides@,
                    origin@,
                    clipped@,
                    perm@,
                    n,
                ) == Some(v@)
            }
            Err(_) => {
                fill_subchunk_global_r64_perm_rev0_spec(
                    chunk_key,
                    full_strides@,
                    origin@,
                    clipped@,
                    perm@,
                    n,
                ).is_none()
            }
        },
{
    proof { reveal(fill_subchunk_global_r64_perm_rev0_spec); }
    let ndim = clipped.len();
    if n == 0 {
        let v: Vec<u64> = Vec::new();
        proof { assert(v@ =~= Seq::empty()); }
        return Ok(v);
    }
    if ndim == 0 {
        if n != 1 {
            return Err(LpcodecError::InvalidHeader("0D subchunk must have 1 element"));
        }
        let d0 = dither_u64_at(chunk_key, 0usize);
        let mut v: Vec<u64> = Vec::with_capacity(1);
        v.push(d0);
        proof { assert(v@ =~= seq![d0]); }
        return Ok(v);
    }
    let clip_strides = compute_positive_strides_rev0(clipped, n)?;
    proof {
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(clipped@, ndim as int);
        crate::order::lemma_shape_prod_eq_suffix_prod(clipped@);
        crate::order::lemma_perm_shape_prod_eq(clipped@, perm@);
    }

    // Check upfront in O(ndim) if the tile's max corner global index fits in `usize::MAX`.
    // When it fits (100% of valid chunks), fill `r64_perm` directly in permuted order using
    // 16-lane `dither_u64_x16` (unit-stride rows) or 8-lane `dither_u64_strided_x8` (strided rows)
    // with ZERO `r64_orig` allocation and ZERO N-D transpose!
    let mut corner_ok = true;
    let mut max_g: usize = 0;
    let mut cd_i: usize = ndim;
    while cd_i > 0 && corner_ok
        invariant
            0 <= cd_i <= ndim,
            ndim == clipped@.len(),
            origin@.len() == ndim,
            full_strides@.len() == ndim,
            forall|k: int| 0 <= k < ndim ==> clipped@[k] >= 1,
            corner_ok ==> ({
                let max_c = Seq::new(ndim as nat, |k: int| (origin@[k] as nat) + ((clipped@[k] - 1) as nat));
                let f_nat = Seq::new(ndim as nat, |k: int| full_strides@[k] as nat);
                (forall|k: int| cd_i <= k < ndim ==> (origin@[k] as nat) + ((clipped@[k] - 1) as nat) <= usize::MAX as nat)
                && (max_g as nat) == crate::order::dot_from(max_c, f_nat, cd_i as int)
            }),
        decreases cd_i,
    {
        cd_i -= 1;
        let mc = match origin[cd_i].checked_add(clipped[cd_i] - 1) {
            Some(v) => v,
            None => { corner_ok = false; 0 }
        };
        if corner_ok {
            let term = match mc.checked_mul(full_strides[cd_i]) {
                Some(v) => v,
                None => { corner_ok = false; 0 }
            };
            if corner_ok {
                match max_g.checked_add(term) {
                    Some(v) => { max_g = v; }
                    None => { corner_ok = false; }
                }
            }
        }
    }

    if !corner_ok {
        let r64_orig = fill_r64_orig_loop_exec(
            chunk_key,
            full_strides,
            origin,
            clipped,
            clip_strides.as_slice(),
            n,
        )?;
        return Ok(permute_tile_u64_rev0(r64_orig.as_slice(), clipped, perm));
    }

    let mut p_origin: Vec<usize> = Vec::with_capacity(ndim);
    let mut p_clipped: Vec<usize> = Vec::with_capacity(ndim);
    let mut p_fstrides: Vec<usize> = Vec::with_capacity(ndim);
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            ndim == clipped@.len(),
            origin@.len() == ndim,
            full_strides@.len() == ndim,
            perm@.len() == ndim,
            crate::order::is_valid_perm(perm@, ndim as nat),
            p_origin@.len() == d,
            p_clipped@.len() == d,
            p_fstrides@.len() == d,
            forall|k: int| 0 <= k < d ==> (
                p_origin@[k] == origin@[perm@[k] as int]
                && p_clipped@[k] == clipped@[perm@[k] as int]
                && p_fstrides@[k] == full_strides@[perm@[k] as int]
            ),
        decreases ndim - d,
    {
        let ax = perm[d];
        p_origin.push(origin[ax]);
        p_clipped.push(clipped[ax]);
        p_fstrides.push(full_strides[ax]);
        d += 1;
    }

    let last = ndim - 1;
    let row_len = p_clipped[last];
    let row_stride = p_fstrides[last];
    let outer_rows = n / row_len;
    let ghost pshape = crate::order::perm_shape_spec(clipped@, perm@);
    let ghost p_max_c = Seq::new(ndim as nat, |k: int| (p_origin@[k] as nat) + ((p_clipped@[k] - 1) as nat));
    let ghost pf_nat = Seq::new(ndim as nat, |k: int| p_fstrides@[k] as nat);
    proof {
        assert(p_clipped@ =~= pshape);
        let max_c = Seq::new(ndim as nat, |k: int| (origin@[k] as nat) + ((clipped@[k] - 1) as nat));
        let f_nat = Seq::new(ndim as nat, |k: int| full_strides@[k] as nat);
        assert(crate::order::dot_from(max_c, f_nat, 0) <= usize::MAX as nat);
        assert(Seq::new(ndim as nat, |k: int| max_c[perm@[k] as int]) =~= p_max_c);
        assert(Seq::new(ndim as nat, |k: int| f_nat[perm@[k] as int]) =~= pf_nat);
        crate::order::lemma_dot_sum_perm_invariant(max_c, f_nat, perm@, ndim as nat);
        assert(crate::order::dot_from(p_max_c, pf_nat, 0) <= usize::MAX as nat);
        assert(crate::order::shape_suffix_prod(pshape, ndim as int) == 1nat);
        assert((row_len as nat) * 1nat == row_len as nat);
        assert(row_len as nat == crate::order::shape_suffix_prod(pshape, last as int));
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n as int, row_len as int);
        assert((n as nat) == (outer_rows as nat) * (row_len as nat)) by {
            assert(crate::order::shape_suffix_prod(pshape, 0) == n as nat);
            lemma_suffix_prod_div_last(pshape);
        };
    }

    // Compute initial outer-axis global offset `g_base_0 = sum_{k=0..ndim-1} p_origin[k] * p_fstrides[k]`.
    let mut g_origin_base: usize = 0;
    let mut k0: usize = ndim;
    while k0 > 0
        invariant
            0 <= k0 <= ndim,
            ndim >= 1,
            p_origin@.len() == ndim,
            p_clipped@.len() == ndim,
            p_fstrides@.len() == ndim,
            p_max_c == Seq::new(ndim as nat, |k: int| (p_origin@[k] as nat) + ((p_clipped@[k] - 1) as nat)),
            pf_nat == Seq::new(ndim as nat, |k: int| p_fstrides@[k] as nat),
            crate::order::dot_from(p_max_c, pf_nat, 0) <= usize::MAX as nat,
            forall|k: int| 0 <= k < ndim ==> p_clipped@[k] >= 1,
            ({
                let o_nat = Seq::new(ndim as nat, |k: int| p_origin@[k] as nat);
                (g_origin_base as nat) == crate::order::dot_from(o_nat, pf_nat, k0 as int)
            }),
        decreases k0,
    {
        k0 -= 1;
        proof {
            let o_nat = Seq::new(ndim as nat, |k: int| p_origin@[k] as nat);
            lemma_dot_from_le_mono(o_nat, p_max_c, pf_nat, k0 as int);
            lemma_dot_from_tail_le(p_max_c, pf_nat, 0, k0 as int);
        }
        g_origin_base = g_origin_base + p_origin[k0] * p_fstrides[k0];
    }

    let mut r64_perm: Vec<u64> = Vec::with_capacity(n);
    let mut coord: Vec<usize> = make_zero_usize_vec_rev0(ndim);
    proof {
        assert forall|k: int| 0 <= k < ndim implies (coord@[k] as nat) == crate::order::coord_at(0nat, pshape, k) by {
            crate::order::lemma_suffix_prod_pos(pshape, k + 1);
            let sk = crate::order::shape_suffix_prod(pshape, k + 1);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(0, sk as int, 0, 0);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(0, pshape[k] as int, 0, 0);
        };
        let pc0 = Seq::new(ndim as nat, |k: int| (p_origin@[k] as nat) + (coord@[k] as nat));
        let o_nat = Seq::new(ndim as nat, |k: int| p_origin@[k] as nat);
        assert(pc0 =~= o_nat);
    }
    let mut row_g_base: usize = g_origin_base;
    let mut r_idx: usize = 0;
    while r_idx < outer_rows
        invariant
            0 <= r_idx <= outer_rows,
            ndim >= 1,
            last == ndim - 1,
            row_len == p_clipped@[last as int],
            row_len >= 1,
            row_stride == p_fstrides@[last as int],
            (n as nat) == (outer_rows as nat) * (row_len as nat),
            p_origin@.len() == ndim,
            p_clipped@.len() == ndim,
            p_fstrides@.len() == ndim,
            coord@.len() == ndim,
            coord@[last as int] == 0usize,
            p_clipped@ =~= pshape,
            pshape == crate::order::perm_shape_spec(clipped@, perm@),
            crate::order::shape_suffix_prod(pshape, 0) == n as nat,
            p_max_c == Seq::new(ndim as nat, |k: int| (p_origin@[k] as nat) + ((p_clipped@[k] - 1) as nat)),
            pf_nat == Seq::new(ndim as nat, |k: int| p_fstrides@[k] as nat),
            crate::order::dot_from(p_max_c, pf_nat, 0) <= usize::MAX as nat,
            forall|k: int| 0 <= k < ndim ==> p_clipped@[k] >= 1 && coord@[k] < p_clipped@[k],
            r_idx < outer_rows ==> ({
                let j0: nat = (r_idx as nat) * (row_len as nat);
                let pc0 = Seq::new(ndim as nat, |k: int| (p_origin@[k] as nat) + (coord@[k] as nat));
                (forall|k: int| 0 <= k < ndim ==> (coord@[k] as nat) == crate::order::coord_at(j0, pshape, k))
                && (row_g_base as nat) == crate::order::dot_from(pc0, pf_nat, 0)
            }),
            r64_perm@.len() as nat == (r_idx as nat) * (row_len as nat),
            forall|j: int| 0 <= j < r64_perm@.len() ==>
                #[trigger] r64_perm@[j] == dither_u64_at_spec(
                    chunk_key,
                    perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j as nat),
                ),
        decreases outer_rows - r_idx,
    {
        let ghost j0: nat = (r_idx as nat) * (row_len as nat);
        proof {
            let pc_end = Seq::new(ndim as nat, |k: int|
                (p_origin@[k] as nat) + (if k == last as int { (row_len - 1) as nat } else { coord@[k] as nat })
            );
            lemma_dot_from_le_mono(pc_end, p_max_c, pf_nat, 0);
            let pc0 = Seq::new(ndim as nat, |k: int| (p_origin@[k] as nat) + (coord@[k] as nat));
            assert(pc_end =~= pc0.update(last as int, (p_origin@[last as int] as nat) + ((row_len - 1) as nat)));
            crate::order::lemma_dot_from_update(pc0, pf_nat, 0, last as int, (p_origin@[last as int] as nat) + ((row_len - 1) as nat));
            assert(((p_origin@[last as int] as nat) + ((row_len - 1) as nat)) * (row_stride as nat)
                == (p_origin@[last as int] as nat) * (row_stride as nat) + ((row_len - 1) as nat) * (row_stride as nat))
                by (nonlinear_arith);
            assert(crate::order::dot_from(pc_end, pf_nat, 0)
                == (row_g_base as nat) + ((row_len - 1) as nat) * (row_stride as nat));
            assert((row_g_base as nat) + ((row_len - 1) as nat) * (row_stride as nat) <= usize::MAX as nat);
            assert forall|c: int| 0 <= c < row_len implies
                #[trigger] perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j0 + (c as nat))
                    == (row_g_base as nat) + (c as nat) * (row_stride as nat)
            by {
                let j: nat = j0 + (c as nat);
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(j0 as int, row_len as int, r_idx as int, 0);
                lemma_row_coord_at(j0, c as nat, pshape);
                let pc = Seq::new(ndim as nat, |k: int| (p_origin@[k] as nat) + crate::order::coord_at(j, pshape, k));
                assert(pc =~= pc0.update(last as int, (p_origin@[last as int] as nat) + (c as nat)));
                crate::order::lemma_dot_from_update(pc0, pf_nat, 0, last as int, (p_origin@[last as int] as nat) + (c as nat));
                assert(((p_origin@[last as int] as nat) + (c as nat)) * (row_stride as nat)
                    == (p_origin@[last as int] as nat) * (row_stride as nat) + (c as nat) * (row_stride as nat))
                    by (nonlinear_arith);
            };
        }

        let mut c: usize = 0;
        if row_stride == 1 {
            if (row_g_base & 1usize) != 0 && c < row_len {
                let d0 = dither_u64_at(chunk_key, row_g_base);
                r64_perm.push(d0);
                proof {
                    assert(perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j0 + 0nat) == row_g_base as nat);
                    let gb_u: u64 = row_g_base as u64;
                    assert((add(gb_u, 1u64) & 1u64) == 0u64) by (bit_vector)
                        requires (gb_u & 1u64) != 0u64;
                    if row_len > 1 {
                        assert((((row_g_base + 1usize) as usize) & 1usize) == 0usize);
                    }
                }
                c = 1;
            }
            while row_len - c >= 16 && usize::MAX - (row_g_base + c) >= 16
                invariant
                    0 <= c <= row_len,
                    row_stride == 1usize,
                    c < row_len ==> (((row_g_base + c) as usize) & 1usize) == 0usize,
                    (row_g_base as nat) + ((row_len - 1) as nat) <= usize::MAX as nat,
                    forall|ci: int| 0 <= ci < row_len ==>
                        #[trigger] perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j0 + (ci as nat))
                            == (row_g_base as nat) + (ci as nat),
                    r64_perm@.len() as nat == j0 + (c as nat),
                    forall|j: int| 0 <= j < r64_perm@.len() ==>
                        #[trigger] r64_perm@[j] == dither_u64_at_spec(
                            chunk_key,
                            perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j as nat),
                        ),
                decreases row_len - c,
            {
                let g_base = row_g_base + c;
                let batch16 = dither_u64_x16(chunk_key, g_base);
                let mut lane: usize = 0;
                while lane < 16
                    invariant
                        0 <= lane <= 16,
                        row_len - c >= 16,
                        row_stride == 1usize,
                        g_base == row_g_base + c,
                        (g_base as nat) + 16 <= usize::MAX as nat,
                        forall|ci: int| 0 <= ci < row_len ==>
                            #[trigger] perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j0 + (ci as nat))
                                == (row_g_base as nat) + (ci as nat),
                        forall|u: int| 0 <= u < 16 ==> #[trigger] batch16@[u] == dither_u64_at_spec(chunk_key, (g_base as nat) + (u as nat)),
                        r64_perm@.len() as nat == j0 + (c as nat) + (lane as nat),
                        forall|j: int| 0 <= j < r64_perm@.len() ==>
                            #[trigger] r64_perm@[j] == dither_u64_at_spec(
                                chunk_key,
                                perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j as nat),
                            ),
                    decreases 16 - lane,
                {
                    let dl = batch16[lane];
                    proof {
                        assert(perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j0 + ((c + lane) as nat))
                            == (g_base as nat) + (lane as nat));
                    }
                    r64_perm.push(dl);
                    lane += 1;
                }
                proof {
                    if c + 16 < row_len {
                        let gb_u: u64 = g_base as u64;
                        assert((add(gb_u, 16u64) & 1u64) == 0u64) by (bit_vector)
                            requires (gb_u & 1u64) == 0u64;
                        assert((((row_g_base + c + 16) as usize) & 1usize) == 0usize);
                    }
                }
                c += 16;
            }
            while c < row_len
                invariant
                    0 <= c <= row_len,
                    row_stride == 1usize,
                    (row_g_base as nat) + ((row_len - 1) as nat) <= usize::MAX as nat,
                    forall|ci: int| 0 <= ci < row_len ==>
                        #[trigger] perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j0 + (ci as nat))
                            == (row_g_base as nat) + (ci as nat),
                    r64_perm@.len() as nat == j0 + (c as nat),
                    forall|j: int| 0 <= j < r64_perm@.len() ==>
                        #[trigger] r64_perm@[j] == dither_u64_at_spec(
                            chunk_key,
                            perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j as nat),
                        ),
                decreases row_len - c,
            {
                let d_cur = dither_u64_at(chunk_key, row_g_base + c);
                proof {
                    let ci: int = c as int;
                    assert(perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j0 + (ci as nat))
                        == (row_g_base as nat) + (ci as nat));
                }
                r64_perm.push(d_cur);
                c += 1;
            }
        } else {
            let mut cur_g: usize = row_g_base;
            while row_len - c >= 8
                invariant
                    0 <= c <= row_len,
                    (row_g_base as nat) + ((row_len - 1) as nat) * (row_stride as nat) <= usize::MAX as nat,
                    c < row_len ==> (cur_g as nat) == (row_g_base as nat) + (c as nat) * (row_stride as nat),
                    forall|ci: int| 0 <= ci < row_len ==>
                        #[trigger] perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j0 + (ci as nat))
                            == (row_g_base as nat) + (ci as nat) * (row_stride as nat),
                    r64_perm@.len() as nat == j0 + (c as nat),
                    forall|j: int| 0 <= j < r64_perm@.len() ==>
                        #[trigger] r64_perm@[j] == dither_u64_at_spec(
                            chunk_key,
                            perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j as nat),
                        ),
                decreases row_len - c,
            {
                proof {
                    assert((cur_g as nat) + 7 * (row_stride as nat) <= (row_g_base as nat) + ((row_len - 1) as nat) * (row_stride as nat))
                        by (nonlinear_arith)
                        requires row_len - c >= 8, (cur_g as nat) == (row_g_base as nat) + (c as nat) * (row_stride as nat);
                }
                let batch8 = dither_u64_strided_x8(chunk_key, cur_g, row_stride);
                let mut lane: usize = 0;
                while lane < 8
                    invariant
                        0 <= lane <= 8,
                        row_len - c >= 8,
                        (cur_g as nat) == (row_g_base as nat) + (c as nat) * (row_stride as nat),
                        forall|ci: int| 0 <= ci < row_len ==>
                            #[trigger] perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j0 + (ci as nat))
                                == (row_g_base as nat) + (ci as nat) * (row_stride as nat),
                        forall|u: int| 0 <= u < 8 ==> #[trigger] batch8@[u] == dither_u64_at_spec(chunk_key, (cur_g as nat) + (u as nat) * (row_stride as nat)),
                        r64_perm@.len() as nat == j0 + (c as nat) + (lane as nat),
                        forall|j: int| 0 <= j < r64_perm@.len() ==>
                            #[trigger] r64_perm@[j] == dither_u64_at_spec(
                                chunk_key,
                                perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j as nat),
                            ),
                    decreases 8 - lane,
                {
                    let dl = batch8[lane];
                    proof {
                        assert((cur_g as nat) + (lane as nat) * (row_stride as nat) == (row_g_base as nat) + ((c + lane) as nat) * (row_stride as nat))
                            by (nonlinear_arith)
                            requires (cur_g as nat) == (row_g_base as nat) + (c as nat) * (row_stride as nat);
                        assert(perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j0 + ((c + lane) as nat))
                            == (cur_g as nat) + (lane as nat) * (row_stride as nat));
                    }
                    r64_perm.push(dl);
                    lane += 1;
                }
                c += 8;
                if c < row_len {
                    proof {
                        assert((cur_g as nat) + 8 * (row_stride as nat) == (row_g_base as nat) + (c as nat) * (row_stride as nat)
                            && (row_g_base as nat) + (c as nat) * (row_stride as nat) <= (row_g_base as nat) + ((row_len - 1) as nat) * (row_stride as nat))
                            by (nonlinear_arith)
                            requires c >= 8, c < row_len, (cur_g as nat) == (row_g_base as nat) + ((c - 8) as nat) * (row_stride as nat);
                    }
                    cur_g += 8 * row_stride;
                }
            }
            while c < row_len
                invariant
                    0 <= c <= row_len,
                    (row_g_base as nat) + ((row_len - 1) as nat) * (row_stride as nat) <= usize::MAX as nat,
                    c < row_len ==> (cur_g as nat) == (row_g_base as nat) + (c as nat) * (row_stride as nat),
                    forall|ci: int| 0 <= ci < row_len ==>
                        #[trigger] perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j0 + (ci as nat))
                            == (row_g_base as nat) + (ci as nat) * (row_stride as nat),
                    r64_perm@.len() as nat == j0 + (c as nat),
                    forall|j: int| 0 <= j < r64_perm@.len() ==>
                        #[trigger] r64_perm@[j] == dither_u64_at_spec(
                            chunk_key,
                            perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j as nat),
                        ),
                decreases row_len - c,
            {
                let d_cur = dither_u64_at(chunk_key, cur_g);
                proof {
                    let ci: int = c as int;
                    assert(perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j0 + (ci as nat)) == cur_g as nat);
                }
                r64_perm.push(d_cur);
                c += 1;
                if c < row_len {
                    proof {
                        assert((cur_g as nat) + (row_stride as nat) == (row_g_base as nat) + (c as nat) * (row_stride as nat)
                            && (row_g_base as nat) + (c as nat) * (row_stride as nat) <= (row_g_base as nat) + ((row_len - 1) as nat) * (row_stride as nat))
                            by (nonlinear_arith)
                            requires c >= 1, c < row_len, (cur_g as nat) == (row_g_base as nat) + ((c - 1) as nat) * (row_stride as nat);
                    }
                    cur_g += row_stride;
                }
            }
        }

        // Advance outer-axis odometer `coord[0..ndim-1]` and update `row_g_base` incrementally!
        proof {
            assert(j0 + (row_len as nat) == ((r_idx + 1) as nat) * (row_len as nat)
                && j0 < (n as nat)) by (nonlinear_arith)
                requires r_idx < outer_rows, row_len >= 1, j0 == (r_idx as nat) * (row_len as nat),
                         (n as nat) == (outer_rows as nat) * (row_len as nat);
        }
        r_idx += 1;
        if r_idx < outer_rows {
            proof {
                assert((r_idx as nat) * (row_len as nat) < (n as nat)) by (nonlinear_arith)
                    requires r_idx < outer_rows, row_len >= 1, (n as nat) == (outer_rows as nat) * (row_len as nat);
            }
            let ghost prev_coord = coord@;
            let mut ax: usize = last;
            let mut found_carry = false;
            while ax > 0 && !found_carry
                invariant
                    0 <= ax <= last,
                    last == ndim - 1,
                    r_idx < outer_rows,
                    prev_coord.len() == ndim,
                    coord@.len() == ndim,
                    p_origin@.len() == ndim,
                    p_clipped@.len() == ndim,
                    p_fstrides@.len() == ndim,
                    p_max_c == Seq::new(ndim as nat, |k: int| (p_origin@[k] as nat) + ((p_clipped@[k] - 1) as nat)),
                    pf_nat == Seq::new(ndim as nat, |k: int| p_fstrides@[k] as nat),
                    crate::order::dot_from(p_max_c, pf_nat, 0) <= usize::MAX as nat,
                    forall|k: int| 0 <= k < ndim ==> #[trigger] p_clipped@[k] >= 1 && coord@[k] < p_clipped@[k] && prev_coord[k] < p_clipped@[k],
                    coord@[last as int] == 0usize,
                    !found_carry ==> (
                        (forall|k: int| 0 <= k < ax ==> coord@[k] == prev_coord[k])
                        && (forall|k: int| ax <= k < last ==> coord@[k] == 0usize && (prev_coord[k] as int) + 1 == p_clipped@[k] as int)
                    ),
                    found_carry ==> (
                        ax < last
                        && (forall|k: int| 0 <= k < ax ==> coord@[k] == prev_coord[k])
                        && (coord@[ax as int] as int == (prev_coord[ax as int] as int) + 1)
                        && (forall|k: int| ax < k < last ==> coord@[k] == 0usize && (prev_coord[k] as int) + 1 == p_clipped@[k] as int)
                    ),
                    ({
                        let pc = Seq::new(ndim as nat, |k: int| (p_origin@[k] as nat) + (coord@[k] as nat));
                        (row_g_base as nat) == crate::order::dot_from(pc, pf_nat, 0)
                    }),
                decreases ax,
            {
                ax -= 1;
                let ca = coord[ax];
                let lim = p_clipped[ax];
                let fs = p_fstrides[ax];
                let ghost pre_c = coord@;
                proof { assert(lim >= 1usize); }
                if ca < lim - 1 {
                    coord.set(ax, ca + 1);
                    proof {
                        let pc_old = Seq::new(ndim as nat, |k: int| (p_origin@[k] as nat) + (pre_c[k] as nat));
                        let pc_new = Seq::new(ndim as nat, |k: int| (p_origin@[k] as nat) + (coord@[k] as nat));
                        assert(pc_new =~= pc_old.update(ax as int, (p_origin@[ax as int] as nat) + ((ca + 1) as nat)));
                        crate::order::lemma_dot_from_update(pc_old, pf_nat, 0, ax as int, (p_origin@[ax as int] as nat) + ((ca + 1) as nat));
                        assert forall|k: int| 0 <= k < ndim implies pc_new[k] <= p_max_c[k] by {
                            assert(coord@[k] < p_clipped@[k]);
                        };
                        lemma_dot_from_le_mono(pc_new, p_max_c, pf_nat, 0);
                        assert(((p_origin@[ax as int] as nat) + ((ca + 1) as nat)) * (fs as nat)
                            == ((p_origin@[ax as int] as nat) + (ca as nat)) * (fs as nat) + (fs as nat))
                            by (nonlinear_arith);
                        assert(crate::order::dot_from(pc_new, pf_nat, 0) == (row_g_base as nat) + (fs as nat));
                    }
                    row_g_base = row_g_base + fs;
                    found_carry = true;
                } else {
                    coord.set(ax, 0);
                    proof {
                        let pc_old = Seq::new(ndim as nat, |k: int| (p_origin@[k] as nat) + (pre_c[k] as nat));
                        let pc_new = Seq::new(ndim as nat, |k: int| (p_origin@[k] as nat) + (coord@[k] as nat));
                        assert(pc_new =~= pc_old.update(ax as int, p_origin@[ax as int] as nat));
                        crate::order::lemma_dot_from_update(pc_old, pf_nat, 0, ax as int, p_origin@[ax as int] as nat);
                        assert(((p_origin@[ax as int] as nat) + (ca as nat)) * (fs as nat)
                            == (p_origin@[ax as int] as nat) * (fs as nat) + (ca as nat) * (fs as nat))
                            by (nonlinear_arith);
                        assert((ca as nat) * (fs as nat) <= row_g_base as nat);
                    }
                    row_g_base = row_g_base - ca * fs;
                }
            }
            proof {
                assert(found_carry) by {
                    if !found_carry {
                        let strides_p = Seq::new(ndim as nat, |k: int| crate::order::shape_suffix_prod(pshape, k + 1));
                        let pc_p = Seq::new(ndim as nat, |k: int| prev_coord[k] as nat);
                        assert(pc_p =~= Seq::new(ndim as nat, |k: int| crate::order::coord_at(j0, pshape, k)));
                        crate::order::lemma_mixed_radix_reconstruct(j0, pshape, 0);
                        vstd::arithmetic::div_mod::lemma_small_mod(j0, n as nat);
                        assert(j0 == crate::order::dot_from(pc_p, strides_p, 0));
                        lemma_all_max_outer_eq_last_row(pc_p, pshape, strides_p, 0);
                        assert(j0 + (row_len as nat) == n as nat);
                        assert(j0 + (row_len as nat) == (r_idx as nat) * (row_len as nat)) by (nonlinear_arith)
                            requires r_idx >= 1, j0 == ((r_idx - 1) as nat) * (row_len as nat);
                        assert((r_idx as nat) * (row_len as nat) < (outer_rows as nat) * (row_len as nat)) by (nonlinear_arith)
                            requires r_idx < outer_rows, row_len >= 1;
                    }
                };
                assert(0 <= ax < last);
                assert(((r_idx - 1) as nat + 1) * (row_len as nat) == (r_idx as nat) * (row_len as nat));
                lemma_odometer_step_coord_at(prev_coord, coord@, pshape, (r_idx - 1) as nat, row_len as nat);
            }
        }
    }

    proof {
        let max_c = Seq::new(ndim as nat, |k: int| (origin@[k] as nat) + ((clipped@[k] - 1) as nat));
        let f_nat = Seq::new(ndim as nat, |k: int| full_strides@[k] as nat);
        assert(crate::order::dot_from(max_c, f_nat, 0) <= usize::MAX as nat);
        lemma_fill_r64_orig_loop_eq_seq(
            chunk_key, full_strides@, origin@, clipped@, clip_strides@, 0, n, Seq::empty(),
        );
        let r64_orig_seq = Seq::new(n as nat, |i: int| {
            let c_nat = Seq::new(ndim as nat, |k: int| (origin@[k] as nat) + crate::order::coord_at(i as nat, clipped@, k));
            dither_u64_at_spec(chunk_key, crate::order::dot_from(c_nat, f_nat, 0))
        });
        assert(fill_r64_orig_loop_spec(chunk_key, full_strides@, origin@, clipped@, clip_strides@, 0, n, Seq::empty()) == Some(r64_orig_seq));
        let expected_perm = permute_tile_u64_rev0_spec(r64_orig_seq, clipped@, perm@);
        assert(r64_perm@.len() == n);
        assert(expected_perm.len() == n);
        assert forall|j: int| 0 <= j < n implies r64_perm@[j] == expected_perm[j] by {
            crate::order::lemma_perm_to_orig_bound(clipped@, perm@, j as nat);
            lemma_perm_global_idx_eq_orig(origin@, clipped@, full_strides@, perm@, j as nat);
            let pc_j = Seq::new(ndim as nat, |k: int| (p_origin@[k] as nat) + crate::order::coord_at(j as nat, pshape, k));
            let pc_exp = Seq::new(ndim as nat, |d: int| (origin@[perm@[d] as int] as nat) + crate::order::coord_at(j as nat, pshape, d));
            let pf_exp = Seq::new(ndim as nat, |d: int| full_strides@[perm@[d] as int] as nat);
            assert(pc_j =~= pc_exp);
            assert(pf_nat =~= pf_exp);
            assert(perm_global_idx_spec(p_origin@, pshape, p_fstrides@, j as nat) == crate::order::dot_from(pc_exp, pf_exp, 0));
        };
        assert(r64_perm@ =~= expected_perm);
    }
    Ok(r64_perm)
}

proof fn lemma_dot_from_le_mono(a: Seq<nat>, b: Seq<nat>, s: Seq<nat>, start: int)
    requires
        a.len() == b.len(),
        a.len() == s.len(),
        0 <= start <= a.len(),
        forall|k: int| start <= k < a.len() ==> a[k] <= b[k],
    ensures
        crate::order::dot_from(a, s, start) <= crate::order::dot_from(b, s, start),
    decreases a.len() - start,
{
    if start < a.len() {
        lemma_dot_from_le_mono(a, b, s, start + 1);
        assert(a[start] * s[start] <= b[start] * s[start]) by (nonlinear_arith)
            requires a[start] <= b[start];
    }
}

proof fn lemma_dot_from_tail_le(a: Seq<nat>, s: Seq<nat>, start: int, mid: int)
    requires
        a.len() == s.len(),
        0 <= start <= mid <= a.len(),
    ensures
        crate::order::dot_from(a, s, mid) <= crate::order::dot_from(a, s, start),
    decreases mid - start,
{
    if start < mid {
        lemma_dot_from_tail_le(a, s, start + 1, mid);
    }
}

proof fn lemma_suffix_prod_div_last(shape: Seq<usize>)
    requires
        shape.len() >= 1,
        forall|k: int| 0 <= k < shape.len() ==> shape[k] >= 1,
    ensures
        crate::order::shape_suffix_prod(shape, 0) % (shape[shape.len() - 1] as nat) == 0,
        (crate::order::shape_suffix_prod(shape, 0) / (shape[shape.len() - 1] as nat)) * (shape[shape.len() - 1] as nat)
            == crate::order::shape_suffix_prod(shape, 0),
{
    lemma_suffix_prod_div_last_from(shape, 0);
}

proof fn lemma_suffix_prod_div_last_from(shape: Seq<usize>, start: int)
    requires
        shape.len() >= 1,
        0 <= start < shape.len(),
        forall|k: int| 0 <= k < shape.len() ==> shape[k] >= 1,
    ensures
        crate::order::shape_suffix_prod(shape, start) % (shape[shape.len() - 1] as nat) == 0,
        (crate::order::shape_suffix_prod(shape, start) / (shape[shape.len() - 1] as nat)) * (shape[shape.len() - 1] as nat)
            == crate::order::shape_suffix_prod(shape, start),
    decreases shape.len() - start,
{
    let last_v = shape[shape.len() - 1] as nat;
    if start == shape.len() - 1 {
        assert(crate::order::shape_suffix_prod(shape, shape.len() as int) == 1nat);
        assert(last_v * 1nat == last_v);
        assert(crate::order::shape_suffix_prod(shape, start) == last_v);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(last_v as int, last_v as int, 1, 0);
    } else {
        lemma_suffix_prod_div_last_from(shape, start + 1);
        let sub = crate::order::shape_suffix_prod(shape, start + 1);
        let q = sub / last_v;
        let d = shape[start] as nat;
        assert(d * sub == (d * q) * last_v) by (nonlinear_arith)
            requires sub == q * last_v;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse((d * sub) as int, last_v as int, (d * q) as int, 0);
    }
}

proof fn lemma_row_coord_at(j0: nat, c: nat, shape: Seq<usize>)
    requires
        shape.len() >= 1,
        forall|k: int| 0 <= k < shape.len() ==> shape[k] >= 1,
        j0 % (shape[shape.len() - 1] as nat) == 0,
        c < shape[shape.len() - 1] as nat,
    ensures
        crate::order::coord_at(j0 + c, shape, (shape.len() - 1) as int) == c,
        forall|k: int| 0 <= k < shape.len() - 1 ==>
            crate::order::coord_at(j0 + c, shape, k) == crate::order::coord_at(j0, shape, k),
{
    let last = (shape.len() - 1) as int;
    let rl = shape[last] as nat;
    let q0 = j0 / rl;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(j0 as int, rl as int);
    assert(j0 + c == q0 * rl + c) by (nonlinear_arith)
        requires j0 == rl * q0 + 0;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse((j0 + c) as int, rl as int, q0 as int, c as int);
    assert(crate::order::shape_suffix_prod(shape, shape.len() as int) == 1nat);
    assert((j0 + c) / 1nat == j0 + c);
    assert(crate::order::coord_at(j0 + c, shape, last) == c);
    assert forall|k: int| 0 <= k < last implies
        crate::order::coord_at(j0 + c, shape, k) == crate::order::coord_at(j0, shape, k)
    by {
        crate::order::lemma_suffix_prod_pos(shape, k + 1);
        let sk = crate::order::shape_suffix_prod(shape, k + 1);
        lemma_suffix_prod_div_last_from(shape, k + 1);
        let mult = sk / rl;
        assert(sk == mult * rl);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(j0 as int, sk as int);
        let qk = j0 / sk;
        let rk = j0 % sk;
        assert(rk % rl == 0) by {
            assert(j0 == (qk * mult) * rl + rk) by (nonlinear_arith)
                requires j0 == sk * qk + rk, sk == mult * rl;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(rk as int, rl as int);
            assert(j0 == (qk * mult + rk / rl) * rl + (rk % rl)) by (nonlinear_arith)
                requires j0 == (qk * mult) * rl + rk, rk == rl * (rk / rl) + (rk % rl);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(j0 as int, rl as int, (qk * mult + rk / rl) as int, (rk % rl) as int);
        };
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(rk as int, rl as int);
        let q_rk = rk / rl;
        assert(rk == rl * q_rk);
        assert(q_rk < mult && rk + c < sk) by (nonlinear_arith)
            requires rk < sk, sk == mult * rl, rk == rl * q_rk, c < rl, rl >= 1;
        assert(j0 + c == qk * sk + (rk + c)) by (nonlinear_arith)
            requires j0 == sk * qk + rk;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse((j0 + c) as int, sk as int, qk as int, (rk + c) as int);
    };
}

proof fn lemma_odometer_step_coord_at(
    prev_coord: Seq<usize>,
    new_coord: Seq<usize>,
    shape: Seq<usize>,
    prev_row: nat,
    row_len: nat,
)
    requires
        shape.len() >= 1,
        prev_coord.len() == shape.len(),
        new_coord.len() == shape.len(),
        row_len == shape[shape.len() - 1] as nat,
        forall|k: int| 0 <= k < shape.len() ==> shape[k] >= 1 && prev_coord[k] < shape[k] && new_coord[k] < shape[k],
        prev_coord[shape.len() - 1] == 0usize,
        new_coord[shape.len() - 1] == 0usize,
        (prev_row + 1) * row_len < crate::order::shape_suffix_prod(shape, 0),
        forall|k: int| 0 <= k < shape.len() ==>
            (prev_coord[k] as nat) == crate::order::coord_at(prev_row * row_len, shape, k),
        exists|ax: int| 0 <= ax < shape.len() - 1
            && (forall|k: int| 0 <= k < ax ==> new_coord[k] == prev_coord[k])
            && (new_coord[ax] as int == (prev_coord[ax] as int) + 1)
            && (forall|k: int| ax < k < shape.len() - 1 ==> new_coord[k] == 0usize && (prev_coord[k] as int) + 1 == shape[k] as int),
    ensures
        forall|k: int| 0 <= k < shape.len() ==>
            (new_coord[k] as nat) == crate::order::coord_at((prev_row + 1) * row_len, shape, k),
{
    let n_d = shape.len();
    let strides = Seq::new(n_d, |k: int| crate::order::shape_suffix_prod(shape, k + 1));
    let pc = Seq::new(n_d, |k: int| prev_coord[k] as nat);
    let nc = Seq::new(n_d, |k: int| new_coord[k] as nat);
    let j_prev = prev_row * row_len;
    assert(j_prev < (prev_row + 1) * row_len) by (nonlinear_arith)
        requires j_prev == prev_row * row_len, row_len >= 1;
    assert(pc =~= Seq::new(n_d, |k: int| crate::order::coord_at(j_prev, shape, k)));
    crate::order::lemma_mixed_radix_reconstruct(j_prev, shape, 0);
    vstd::arithmetic::div_mod::lemma_small_mod(j_prev, crate::order::shape_suffix_prod(shape, 0));
    assert(j_prev == crate::order::dot_from(pc, strides, 0));
    let ax = choose|ax: int| 0 <= ax < n_d - 1
        && (forall|k: int| 0 <= k < ax ==> new_coord[k] == prev_coord[k])
        && (new_coord[ax] as int == (prev_coord[ax] as int) + 1)
        && (forall|k: int| ax < k < n_d - 1 ==> new_coord[k] == 0usize && (prev_coord[k] as int) + 1 == shape[k] as int);
    lemma_dot_odometer_carry(pc, nc, shape, strides, ax, 0);
    assert(crate::order::dot_from(nc, strides, 0) == j_prev + row_len);
    assert(j_prev + row_len == (prev_row + 1) * row_len) by (nonlinear_arith)
        requires j_prev == prev_row * row_len;
    crate::order::lemma_mixed_radix_decode(nc, shape, 0);
    assert forall|k: int| 0 <= k < n_d implies
        (new_coord[k] as nat) == crate::order::coord_at((prev_row + 1) * row_len, shape, k)
    by {
        assert(nc[k] == new_coord[k] as nat);
        assert(crate::order::coord_at(crate::order::dot_from(nc, strides, 0), shape, k) == nc[k]);
    };
}

proof fn lemma_dot_odometer_carry(
    pc: Seq<nat>,
    nc: Seq<nat>,
    shape: Seq<usize>,
    strides: Seq<nat>,
    ax: int,
    start: int,
)
    requires
        shape.len() >= 2,
        pc.len() == shape.len(),
        nc.len() == shape.len(),
        strides == Seq::new(shape.len(), |k: int| crate::order::shape_suffix_prod(shape, k + 1)),
        0 <= ax < shape.len() - 1,
        0 <= start <= shape.len(),
        forall|k: int| 0 <= k < shape.len() ==> shape[k] >= 1,
        pc[shape.len() - 1] == 0,
        nc[shape.len() - 1] == 0,
        forall|k: int| 0 <= k < ax ==> nc[k] == pc[k],
        nc[ax] == pc[ax] + 1,
        forall|k: int| ax < k < shape.len() - 1 ==> nc[k] == 0 && pc[k] + 1 == shape[k] as nat,
    ensures
        start <= ax ==> crate::order::dot_from(nc, strides, start) == crate::order::dot_from(pc, strides, start) + (shape[shape.len() - 1] as nat),
        ax < start < shape.len() ==> crate::order::dot_from(pc, strides, start) + (shape[shape.len() - 1] as nat) == crate::order::shape_suffix_prod(shape, start),
        ax < start <= shape.len() ==> crate::order::dot_from(nc, strides, start) == 0,
    decreases shape.len() - start,
{
    let last = (shape.len() - 1) as int;
    let rl = shape[last] as nat;
    if start < shape.len() {
        lemma_dot_odometer_carry(pc, nc, shape, strides, ax, start + 1);
        if start == last {
            assert(crate::order::shape_suffix_prod(shape, shape.len() as int) == 1nat);
            assert(rl * 1nat == rl);
            assert(crate::order::dot_from(pc, strides, last) == 0);
            assert(crate::order::dot_from(nc, strides, last) == 0);
            assert(crate::order::shape_suffix_prod(shape, last) == rl);
        } else if start > ax {
            let d = shape[start] as nat;
            let s_next = crate::order::shape_suffix_prod(shape, start + 1);
            assert(pc[start] * s_next + (s_next - rl) + rl == d * s_next) by (nonlinear_arith)
                requires pc[start] + 1 == d, s_next >= rl;
        } else if start == ax {
            let s_next = crate::order::shape_suffix_prod(shape, ax + 1);
            assert(nc[ax] * s_next == pc[ax] * s_next + s_next) by (nonlinear_arith)
                requires nc[ax] == pc[ax] + 1;
        }
    }
}

proof fn lemma_all_max_outer_eq_last_row(
    pc: Seq<nat>,
    shape: Seq<usize>,
    strides: Seq<nat>,
    start: int,
)
    requires
        shape.len() >= 1,
        pc.len() == shape.len(),
        strides == Seq::new(shape.len(), |k: int| crate::order::shape_suffix_prod(shape, k + 1)),
        0 <= start < shape.len(),
        forall|k: int| 0 <= k < shape.len() ==> shape[k] >= 1,
        pc[shape.len() - 1] == 0,
        forall|k: int| start <= k < shape.len() - 1 ==> pc[k] + 1 == shape[k] as nat,
    ensures
        crate::order::dot_from(pc, strides, start) + (shape[shape.len() - 1] as nat)
            == crate::order::shape_suffix_prod(shape, start),
    decreases shape.len() - start,
{
    let last = (shape.len() - 1) as int;
    let rl = shape[last] as nat;
    if start == last {
        assert(crate::order::shape_suffix_prod(shape, shape.len() as int) == 1nat);
        assert(rl * 1nat == rl);
    } else {
        lemma_all_max_outer_eq_last_row(pc, shape, strides, start + 1);
        let d = shape[start] as nat;
        let s_next = crate::order::shape_suffix_prod(shape, start + 1);
        assert(pc[start] * s_next + (s_next - rl) + rl == d * s_next) by (nonlinear_arith)
            requires pc[start] + 1 == d, s_next >= rl;
    }
}

fn make_zero_usize_vec_rev0(len: usize) -> (v: Vec<usize>)
    ensures
        v@.len() == len,
        forall|i: int| 0 <= i < len ==> #[trigger] v@[i] == 0usize,
{
    let mut v: Vec<usize> = Vec::with_capacity(len);
    let mut i: usize = 0;
    while i < len
        invariant
            0 <= i <= len,
            v@.len() == i,
            forall|k: int| 0 <= k < i ==> #[trigger] v@[k] == 0usize,
        decreases len - i,
    {
        v.push(0);
        i += 1;
    }
    v
}

proof fn lemma_div_mod_within_rem(idx: int, j: int, s: int)
    requires
        s >= 1,
        0 <= idx,
        0 <= j,
        (idx % s) + j < s,
    ensures
        (idx + j) / s == idx / s,
        (idx + j) % s == (idx % s) + j,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(idx, s);
    vstd::arithmetic::mul::lemma_mul_is_commutative(s, idx / s);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        idx + j,
        s,
        idx / s,
        (idx % s) + j,
    );
}

proof fn lemma_contiguous_row_global_idx_loop(
    idx: usize,
    j: usize,
    idx_j: usize,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    clip_strides: Seq<usize>,
    full_strides: Seq<usize>,
    d: nat,
    g_acc: usize,
    g0: usize,
)
    requires
        clipped.len() >= 1,
        origin.len() == clipped.len(),
        clip_strides.len() == clipped.len(),
        full_strides.len() == clipped.len(),
        d < clipped.len(),
        idx_j as nat == (idx as nat) + (j as nat),
        forall|k: int|
            #![trigger clip_strides[k]]
            0 <= k < clipped.len() - 1 ==> (
                clip_strides[k] >= 1
                && ((idx as int) % (clip_strides[k] as int)) + (j as int) < (clip_strides[k] as int)
            ),
        clipped[clipped.len() - 1] >= 1,
        clip_strides[clipped.len() - 1] == 1usize,
        full_strides[clipped.len() - 1] == 1usize,
        ((idx as int) % (clipped[clipped.len() - 1] as int)) + (j as int)
            < (clipped[clipped.len() - 1] as int),
        (origin[clipped.len() - 1] as nat)
            + (((idx as nat) % (clipped[clipped.len() - 1] as nat)) + (j as nat))
            <= usize::MAX as nat,
        (g0 as nat) + (j as nat) <= usize::MAX as nat,
        compute_elem_global_idx_loop_spec(
            idx,
            origin,
            clipped,
            clip_strides,
            full_strides,
            d,
            g_acc,
        ) == Some(g0),
    ensures
        compute_elem_global_idx_loop_spec(
            idx_j,
            origin,
            clipped,
            clip_strides,
            full_strides,
            d,
            g_acc,
        ) == Some(((g0 as nat) + (j as nat)) as usize),
    decreases clipped.len() - d,
{
    reveal_with_fuel(compute_elem_global_idx_loop_spec, 2);
    let last: nat = (clipped.len() - 1) as nat;
    if d < last {
        let s: usize = clip_strides[d as int];
        lemma_div_mod_within_rem(idx as int, j as int, s as int);
        assert((idx_j / s) == (idx / s));
        let cd = clipped[d as int];
        let local_c: usize = ((idx / s) % cd) as usize;
        let gc_nat: nat = (origin[d as int] as nat) + (local_c as nat);
        let term_nat: nat = gc_nat * (full_strides[d as int] as nat);
        let next_nat: nat = (g_acc as nat) + term_nat;
        lemma_contiguous_row_global_idx_loop(
            idx,
            j,
            idx_j,
            origin,
            clipped,
            clip_strides,
            full_strides,
            d + 1,
            next_nat as usize,
            g0,
        );
    } else {
        let cd: usize = clipped[last as int];
        lemma_div_mod_within_rem(idx as int, j as int, cd as int);
        assert((idx / 1usize) == idx);
        assert((idx_j / 1usize) == idx_j);
        let lc0: usize = idx % cd;
        let lcj: usize = idx_j % cd;
        assert(lcj as int == (lc0 as int) + (j as int));
        let gc0: nat = (origin[last as int] as nat) + (lc0 as nat);
        let gcj: nat = (origin[last as int] as nat) + (lcj as nat);
        assert(gc0 * 1nat == gc0);
        assert(gcj * 1nat == gcj);
        assert((g_acc as nat) + gc0 == g0 as nat);
        assert((g_acc as nat) + gcj == (g0 as nat) + (j as nat));
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
fn fill_r64_orig_loop_exec(
    chunk_key: [u32; 4],
    full_strides: &[usize],
    origin: &[usize],
    clipped: &[usize],
    clip_strides: &[usize],
    n: usize,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        clipped@.len() >= 1,
        full_strides@.len() == origin@.len(),
        clipped@.len() == origin@.len(),
        clip_strides@.len() == origin@.len(),
        forall|k: int| #![trigger clip_strides@[k]] 0 <= k < clip_strides@.len() ==> clip_strides@[k] >= 1,
    ensures
        match res {
            Ok(v) => {
                v@.len() == n
                && fill_r64_orig_loop_spec(
                    chunk_key,
                    full_strides@,
                    origin@,
                    clipped@,
                    clip_strides@,
                    0,
                    n,
                    Seq::empty(),
                ) == Some(v@)
            }
            Err(_) => {
                fill_r64_orig_loop_spec(
                    chunk_key,
                    full_strides@,
                    origin@,
                    clipped@,
                    clip_strides@,
                    0,
                    n,
                    Seq::empty(),
                ).is_none()
            }
        },
{
    let ndim = clipped.len();
    let last = ndim - 1;
    let cd_last = clipped[last];
    let can_row_batch = cd_last >= 2 && clip_strides[last] == 1 && full_strides[last] == 1;

    let mut r64_orig: Vec<u64> = Vec::with_capacity(n);
    proof { assert(r64_orig@ =~= Seq::empty()); }
    let ghost init_spec = fill_r64_orig_loop_spec(
        chunk_key,
        full_strides@,
        origin@,
        clipped@,
        clip_strides@,
        0,
        n,
        Seq::empty(),
    );
    let mut idx: usize = 0;
    while idx < n
        invariant
            0 <= idx <= n,
            ndim == clipped@.len(),
            ndim >= 1,
            last == ndim - 1,
            cd_last == clipped@[last as int],
            can_row_batch == (cd_last >= 2 && clip_strides@[last as int] == 1usize && full_strides@[last as int] == 1usize),
            full_strides@.len() == origin@.len(),
            clipped@.len() == origin@.len(),
            clip_strides@.len() == origin@.len(),
            forall|k: int| #![trigger clip_strides@[k]] 0 <= k < clip_strides@.len() ==> clip_strides@[k] >= 1,
            r64_orig@.len() == idx,
            init_spec
                == fill_r64_orig_loop_spec(
                    chunk_key,
                    full_strides@,
                    origin@,
                    clipped@,
                    clip_strides@,
                    idx as nat,
                    n,
                    r64_orig@,
                ),
            init_spec
                == fill_r64_orig_loop_spec(
                    chunk_key,
                    full_strides@,
                    origin@,
                    clipped@,
                    clip_strides@,
                    0,
                    n,
                    Seq::empty(),
                ),
        decreases n - idx,
    {
        // Note: guard LHS against unfolding by binding `g_idx` via an opaque wrapper if needed.
        let g_idx = match compute_elem_global_idx_rev0(
            idx,
            origin,
            clipped,
            clip_strides,
            full_strides,
        ) {
            Ok(g) => g,
            Err(e) => {
                proof {
                    assert(fill_r64_orig_loop_spec(
                        chunk_key,
                        full_strides@,
                        origin@,
                        clipped@,
                        clip_strides@,
                        idx as nat,
                        n,
                        r64_orig@,
                    ).is_none()) by {
                        reveal(fill_r64_orig_loop_spec);
                    };
                }
                return Err(e);
            }
        };

        if can_row_batch {
            let lc_last = idx % cd_last;
            let mut run_len: usize = cd_last - lc_last;
            if n - idx < run_len {
                run_len = n - idx;
            }
            if usize::MAX - g_idx < run_len - 1 {
                run_len = (usize::MAX - g_idx) + 1;
            }
            if origin[last] > usize::MAX - lc_last {
                run_len = 1;
            } else {
                let g_last_cur = origin[last] + lc_last;
                if usize::MAX - g_last_cur < run_len - 1 {
                    run_len = (usize::MAX - g_last_cur) + 1;
                }
            }
            let mut d_ax: usize = 0;
            while d_ax < last
                invariant
                    0 <= d_ax <= last,
                    last == ndim - 1,
                    ndim == clip_strides@.len(),
                    1 <= run_len <= n - idx,
                        run_len <= cd_last - lc_last,
                    forall|k: int| #![trigger clip_strides@[k]] 0 <= k < ndim ==> clip_strides@[k] >= 1,
                    forall|k: int| #![trigger clip_strides@[k]] 0 <= k < d_ax as int ==>
                        ((idx as int) % (clip_strides@[k] as int)) + (run_len as int) <= (clip_strides@[k] as int),
                decreases last - d_ax,
            {
                let sd = clip_strides[d_ax];
                let rem_d = sd - (idx % sd);
                if rem_d < run_len {
                    run_len = rem_d;
                }
                d_ax += 1;
            }

            if run_len >= 2
                && origin[last] <= usize::MAX - lc_last
                && (run_len - 1) <= usize::MAX - (origin[last] + lc_last)
                && (run_len - 1) <= usize::MAX - g_idx
            {
                let idx0 = idx;
                let mut j: usize = 0;
                if (g_idx & 1usize) == 1usize {
                    let ghost pre_r = r64_orig@;
                    let d0 = dither_u64_at(chunk_key, g_idx);
                    r64_orig.push(d0);
                    proof {
                        assert(r64_orig@ =~= pre_r.push(d0));
                        assert(fill_r64_orig_loop_spec(
                            chunk_key,
                            full_strides@,
                            origin@,
                            clipped@,
                            clip_strides@,
                            idx as nat,
                            n,
                            pre_r,
                        ) == fill_r64_orig_loop_spec(
                            chunk_key,
                            full_strides@,
                            origin@,
                            clipped@,
                            clip_strides@,
                            (idx + 1) as nat,
                            n,
                            r64_orig@,
                        )) by {
                            reveal(fill_r64_orig_loop_spec);
                        };
                    }
                        idx += 1;
                        j = 1;
                        let g1: usize = g_idx + 1;
                        proof {
                            assert(g1 == add(g_idx, 1usize));
                            assert(((g_idx & 1usize) == 1usize) ==> ((add(g_idx, 1usize) & 1usize) == 0usize))
                                by (bit_vector);
                            assert((((g_idx + j) as usize) & 1usize) == 0usize);
                        }
                    } else {
                        proof {
                            assert((g_idx & 1usize) != 1usize ==> (g_idx & 1usize) == 0usize) by (bit_vector);
                            assert((((g_idx + j) as usize) & 1usize) == 0usize);
                        }
                    }

                    while run_len - j >= 16
                    invariant
                        0 <= j <= run_len,
                        run_len <= n - idx0,
                        idx == idx0 + j,
                        0 <= idx <= n,
                        ndim == clipped@.len(),
                        ndim >= 1,
                        last == ndim - 1,
                        cd_last == clipped@[last as int],
                        cd_last >= 2,
                        clip_strides@[last as int] == 1usize,
                        full_strides@[last as int] == 1usize,
                        lc_last == idx0 % cd_last,
                        (lc_last as int) + (run_len as int) <= (cd_last as int),
                        (origin@[last as int] as nat) + (lc_last as nat) + ((run_len - 1) as nat) <= usize::MAX as nat,
                        (g_idx as nat) + ((run_len - 1) as nat) <= usize::MAX as nat,
                        j < run_len ==> ((((g_idx + j) as usize) & 1usize) == 0usize),
                        full_strides@.len() == origin@.len(),
                        clipped@.len() == origin@.len(),
                        clip_strides@.len() == origin@.len(),
                        forall|k: int| #![trigger clip_strides@[k]] 0 <= k < ndim ==> clip_strides@[k] >= 1,
                        forall|k: int| #![trigger clip_strides@[k]] 0 <= k < last as int ==>
                            ((idx0 as int) % (clip_strides@[k] as int)) + (run_len as int) <= (clip_strides@[k] as int),
                        compute_elem_global_idx_rev0_spec(
                            idx0,
                            origin@,
                            clipped@,
                            clip_strides@,
                            full_strides@,
                        ) == Some(g_idx),
                        r64_orig@.len() == idx,
                        init_spec
                            == fill_r64_orig_loop_spec(
                                chunk_key,
                                full_strides@,
                                origin@,
                                clipped@,
                                clip_strides@,
                                idx as nat,
                                n,
                                r64_orig@,
                            ),
                    decreases run_len - j,
                {
                    let g_base: usize = g_idx + j;
                    if g_base > usize::MAX - 16 {
                        break;
                    }
                    let batch16 = dither_u64_x16(chunk_key, g_base);
                    let mut lane: usize = 0;
                    while lane < 16
                        invariant
                            0 <= lane <= 16,
                            j + 16 <= run_len,
                            run_len <= n - idx0,
                            idx == idx0 + j + lane,
                            0 <= idx <= n,
                            ndim == clipped@.len(),
                            ndim >= 1,
                            last == ndim - 1,
                            cd_last == clipped@[last as int],
                            cd_last >= 2,
                            clip_strides@[last as int] == 1usize,
                            full_strides@[last as int] == 1usize,
                            lc_last == idx0 % cd_last,
                            (lc_last as int) + (run_len as int) <= (cd_last as int),
                            (origin@[last as int] as nat) + (lc_last as nat) + ((run_len - 1) as nat) <= usize::MAX as nat,
                            (g_idx as nat) + ((run_len - 1) as nat) <= usize::MAX as nat,
                            g_base == g_idx + j,
                            (g_base as nat) + 16 <= usize::MAX as nat,
                            forall|u: int| 0 <= u < 16 ==>
                                #[trigger] batch16@[u] == dither_u64_at_spec(chunk_key, (g_base as nat) + (u as nat)),
                            full_strides@.len() == origin@.len(),
                            clipped@.len() == origin@.len(),
                            clip_strides@.len() == origin@.len(),
                            forall|k: int| #![trigger clip_strides@[k]] 0 <= k < ndim ==> clip_strides@[k] >= 1,
                            forall|k: int| #![trigger clip_strides@[k]] 0 <= k < last as int ==>
                                ((idx0 as int) % (clip_strides@[k] as int)) + (run_len as int) <= (clip_strides@[k] as int),
                            compute_elem_global_idx_rev0_spec(
                                idx0,
                                origin@,
                                clipped@,
                                clip_strides@,
                                full_strides@,
                            ) == Some(g_idx),
                            r64_orig@.len() == idx,
                            init_spec
                                == fill_r64_orig_loop_spec(
                                    chunk_key,
                                    full_strides@,
                                    origin@,
                                    clipped@,
                                    clip_strides@,
                                    idx as nat,
                                    n,
                                    r64_orig@,
                                ),
                        decreases 16 - lane,
                    {
                        let ghost pre_r = r64_orig@;
                        let dl = batch16[lane];
                        r64_orig.push(dl);
                        proof {
                            reveal(compute_elem_global_idx_rev0_spec);
                            let jl: usize = (j + lane) as usize;
                            lemma_contiguous_row_global_idx_loop(
                                idx0,
                                jl,
                                idx,
                                origin@,
                                clipped@,
                                clip_strides@,
                                full_strides@,
                                0,
                                0,
                                g_idx,
                            );
                            assert(compute_elem_global_idx_rev0_spec(
                                idx,
                                origin@,
                                clipped@,
                                clip_strides@,
                                full_strides@,
                            ) == Some((g_base + lane) as usize));
                            assert(dl == dither_u64_at_spec(chunk_key, (g_base + lane) as nat));
                            assert(r64_orig@ =~= pre_r.push(dl));
                            assert(fill_r64_orig_loop_spec(
                                chunk_key,
                                full_strides@,
                                origin@,
                                clipped@,
                                clip_strides@,
                                idx as nat,
                                n,
                                pre_r,
                            ) == fill_r64_orig_loop_spec(
                                chunk_key,
                                full_strides@,
                                origin@,
                                clipped@,
                                clip_strides@,
                                (idx + 1) as nat,
                                n,
                                r64_orig@,
                            )) by {
                                reveal(fill_r64_orig_loop_spec);
                            };
                        }
                        idx += 1;
                        lane += 1;
                    }
                        let g_next: usize = g_base + 16;
                        j += 16;
                    proof {
                            assert(g_next == add(g_base, 16usize));
                        assert(((g_base & 1usize) == 0usize) ==> ((add(g_base, 16usize) & 1usize) == 0usize))
                            by (bit_vector);
                            assert((((g_idx + j) as usize) & 1usize) == 0usize);
                    }
                }

                while j < run_len
                    invariant
                        0 <= j <= run_len,
                        run_len <= n - idx0,
                        idx == idx0 + j,
                        0 <= idx <= n,
                        ndim == clipped@.len(),
                        ndim >= 1,
                        last == ndim - 1,
                        cd_last == clipped@[last as int],
                        cd_last >= 2,
                        clip_strides@[last as int] == 1usize,
                        full_strides@[last as int] == 1usize,
                        lc_last == idx0 % cd_last,
                        (lc_last as int) + (run_len as int) <= (cd_last as int),
                        (origin@[last as int] as nat) + (lc_last as nat) + ((run_len - 1) as nat) <= usize::MAX as nat,
                        (g_idx as nat) + ((run_len - 1) as nat) <= usize::MAX as nat,
                        full_strides@.len() == origin@.len(),
                        clipped@.len() == origin@.len(),
                        clip_strides@.len() == origin@.len(),
                        forall|k: int| #![trigger clip_strides@[k]] 0 <= k < ndim ==> clip_strides@[k] >= 1,
                        forall|k: int| #![trigger clip_strides@[k]] 0 <= k < last as int ==>
                            ((idx0 as int) % (clip_strides@[k] as int)) + (run_len as int) <= (clip_strides@[k] as int),
                        compute_elem_global_idx_rev0_spec(
                            idx0,
                            origin@,
                            clipped@,
                            clip_strides@,
                            full_strides@,
                        ) == Some(g_idx),
                        r64_orig@.len() == idx,
                        init_spec
                            == fill_r64_orig_loop_spec(
                                chunk_key,
                                full_strides@,
                                origin@,
                                clipped@,
                                clip_strides@,
                                idx as nat,
                                n,
                                r64_orig@,
                            ),
                    decreases run_len - j,
                {
                    let ghost pre_r = r64_orig@;
                    let gj: usize = g_idx + j;
                    let dj = dither_u64_at(chunk_key, gj);
                    r64_orig.push(dj);
                    proof {
                        reveal(compute_elem_global_idx_rev0_spec);
                        lemma_contiguous_row_global_idx_loop(
                            idx0,
                            j,
                            idx,
                            origin@,
                            clipped@,
                            clip_strides@,
                            full_strides@,
                            0,
                            0,
                            g_idx,
                        );
                        assert(compute_elem_global_idx_rev0_spec(
                            idx,
                            origin@,
                            clipped@,
                            clip_strides@,
                            full_strides@,
                        ) == Some(gj));
                        assert(r64_orig@ =~= pre_r.push(dj));
                        assert(fill_r64_orig_loop_spec(
                            chunk_key,
                            full_strides@,
                            origin@,
                            clipped@,
                            clip_strides@,
                            idx as nat,
                            n,
                            pre_r,
                        ) == fill_r64_orig_loop_spec(
                            chunk_key,
                            full_strides@,
                            origin@,
                            clipped@,
                            clip_strides@,
                            (idx + 1) as nat,
                            n,
                            r64_orig@,
                        )) by {
                            reveal(fill_r64_orig_loop_spec);
                        };
                    }
                    idx += 1;
                    j += 1;
                }
                continue;
            }
        }

        let ghost pre_r = r64_orig@;
        let d = dither_u64_at(chunk_key, g_idx);
        r64_orig.push(d);
        proof {
            assert(r64_orig@ =~= pre_r.push(d));
            assert(fill_r64_orig_loop_spec(
                chunk_key,
                full_strides@,
                origin@,
                clipped@,
                clip_strides@,
                idx as nat,
                n,
                pre_r,
            ) == fill_r64_orig_loop_spec(
                chunk_key,
                full_strides@,
                origin@,
                clipped@,
                clip_strides@,
                (idx + 1) as nat,
                n,
                r64_orig@,
            )) by {
                reveal(fill_r64_orig_loop_spec);
            };
        }
        idx += 1;
    }
    proof {
        assert(fill_r64_orig_loop_spec(
            chunk_key,
            full_strides@,
            origin@,
            clipped@,
            clip_strides@,
            n as nat,
            n,
            r64_orig@,
        ) == Some(r64_orig@)) by {
            reveal(fill_r64_orig_loop_spec);
        };
    }
    Ok(r64_orig)
}

pub open spec fn default_nodata_bits_rev0_spec(dt: Rev0Dtype, nodata: NodataValue) -> u64 {
    match nodata {
        NodataValue::Bits(b) => b & dt.width_mask_spec(),
        NodataValue::FloatNaN => match dt.to_base_dtype_spec() {
            Some(fdt) => {
                if fdt.is_float_spec() {
                    canonical_nan_bits_spec(fdt) & dt.width_mask_spec()
                } else {
                    0u64
                }
            }
            None => 0u64,
        },
        NodataValue::None => 0u64,
    }
}

#[inline]
pub(crate) fn default_nodata_bits_rev0(dt: Rev0Dtype, nodata: NodataValue) -> (res: u64)
    requires
        dt.is_canonical_spec(),
    ensures
        res == default_nodata_bits_rev0_spec(dt, nodata),
        (res & dt.width_mask_spec()) == res,
{
    let wm = dt.width_mask();
    match nodata {
        NodataValue::Bits(b) => {
            let r = b & wm;
            proof { assert(((b & wm) & wm) == (b & wm)) by (bit_vector); }
            r
        }
        NodataValue::FloatNaN => match dt.to_base_dtype() {
            Some(fdt) => {
                if fdt.is_float() {
                    let cn = canonical_nan_bits(fdt);
                    let r = cn & wm;
                    proof { assert(((cn & wm) & wm) == (cn & wm)) by (bit_vector); }
                    r
                } else {
                    proof { assert((0u64 & wm) == 0u64) by (bit_vector); }
                    0u64
                }
            }
            None => {
                proof { assert((0u64 & wm) == 0u64) by (bit_vector); }
                0u64
            }
        },
        NodataValue::None => {
            proof { assert((0u64 & wm) == 0u64) by (bit_vector); }
            0u64
        }
    }
}

#[verifier::opaque]
pub open spec fn is_nodata_raw_rev0_spec(dt: Rev0Dtype, nodata: NodataValue, raw: u64) -> bool {
    let rc = raw & dt.width_mask_spec();
    match nodata {
        NodataValue::None => false,
        NodataValue::Bits(b) => rc == (b & dt.width_mask_spec()),
        NodataValue::FloatNaN => {
            if !dt.is_float_spec() {
                false
            } else {
                match dt.to_base_dtype_spec() {
                    None => false,
                    Some(fdt) => {
                        if !fdt.is_float_spec() {
                            false
                        } else {
                            let mb = mantissa_bits_spec(fdt);
                            let eb = exp_bits_spec(fdt);
                            let exp_mask: u64 = if eb == 5 {
                                0x1Fu64
                            } else if eb == 8 {
                                0xFFu64
                            } else {
                                0x7FFu64
                            };
                            let mant_mask: u64 = if mb == 7 {
                                0x7Fu64
                            } else if mb == 10 {
                                0x3FFu64
                            } else if mb == 23 {
                                0x7F_FFFFu64
                            } else {
                                0x000F_FFFF_FFFF_FFFFu64
                            };
                            ((rc >> mb) & exp_mask) == exp_mask && (rc & mant_mask) != 0
                        }
                    }
                }
            }
        }
    }
}

#[inline]
pub(crate) fn is_nodata_raw_rev0(dt: Rev0Dtype, nodata: NodataValue, raw: u64) -> (res: bool)
    requires
        dt.is_canonical_spec(),
    ensures
        res == is_nodata_raw_rev0_spec(dt, nodata, raw),
{
    proof { reveal(is_nodata_raw_rev0_spec); }
    let rc = raw & dt.width_mask();
    match nodata {
        NodataValue::None => false,
        NodataValue::Bits(b) => rc == (b & dt.width_mask()),
        NodataValue::FloatNaN => {
            if !dt.is_float() {
                false
            } else {
                let Some(fdt) = dt.to_base_dtype() else {
                    return false;
                };
                if !fdt.is_float() {
                    return false;
                }
                let mb = mantissa_bits(fdt);
                let eb = exp_bits(fdt);
                let exp_mask: u64 = if eb == 5 {
                    0x1Fu64
                } else if eb == 8 {
                    0xFFu64
                } else {
                    0x7FFu64
                };
                let mant_mask: u64 = if mb == 7 {
                    0x7Fu64
                } else if mb == 10 {
                    0x3FFu64
                } else if mb == 23 {
                    0x7F_FFFFu64
                } else {
                    0x000F_FFFF_FFFF_FFFFu64
                };
                ((rc >> mb) & exp_mask) == exp_mask && (rc & mant_mask) != 0
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn is_semantic_cat_loop_spec(
    syms: Seq<u64>,
    wm: u64,
    rc: u64,
    i: nat,
) -> bool
    decreases syms.len() - i,
{
    if i >= syms.len() {
        false
    } else if (syms[i as int] & wm) == rc {
        true
    } else {
        is_semantic_cat_loop_spec(syms, wm, rc, i + 1)
    }
}

#[verifier::opaque]
pub open spec fn is_semantic_cat_raw_rev0_spec(
    cat_dict: Option<Rev0CategoricalDictView>,
    dt: Rev0Dtype,
    raw: u64,
) -> bool {
    match cat_dict {
        Some(cd) => {
            if cd.is_semantic_protected {
                let wm = dt.width_mask_spec();
                is_semantic_cat_loop_spec(cd.symbols, wm, raw & wm, 0)
            } else {
                false
            }
        }
        None => false,
    }
}

pub(crate) fn is_semantic_cat_raw_rev0(
    cat_dict: &Option<Rev0CategoricalDict>,
    dt: Rev0Dtype,
    raw: u64,
) -> (res: bool)
    requires
        dt.is_canonical_spec(),
    ensures
        res == is_semantic_cat_raw_rev0_spec(
            match cat_dict {
                Some(cd) => Some(cd.spec_view()),
                None => None,
            },
            dt,
            raw,
        ),
{
    proof { reveal(is_semantic_cat_raw_rev0_spec); }
    match cat_dict {
        Some(cd) => {
            if !cd.is_semantic_protected {
                return false;
            }
            let wm = dt.width_mask();
            let rc = raw & wm;
            let ns = cd.symbols.len();
            let mut i: usize = 0;
            while i < ns
                invariant
                    0 <= i <= ns,
                    ns == cd.symbols@.len(),
                    cd.is_semantic_protected,
                    wm == dt.width_mask_spec(),
                    rc == (raw & wm),
                    (match cat_dict {
                        Some(c) => Some(c.spec_view()),
                        None => None,
                    }) == Some(cd.spec_view()),
                    is_semantic_cat_raw_rev0_spec(Some(cd.spec_view()), dt, raw)
                        == is_semantic_cat_loop_spec(cd.symbols@, wm, rc, i as nat),
                decreases ns - i,
            {
                proof { reveal(is_semantic_cat_loop_spec); }
                if (cd.symbols[i] & wm) == rc {
                    return true;
                }
                i += 1;
            }
            proof { reveal(is_semantic_cat_loop_spec); }
            false
        }
        None => false,
    }
}

proof fn lemma_sum_interp_shift_prefix(a: Seq<InterpAxisTerm>, b: Seq<InterpAxisTerm>, k: nat)
    requires
        k <= a.len(),
        k <= b.len(),
        a.subrange(0, k as int) =~= b.subrange(0, k as int),
        forall|i: int| #![trigger a[i]] 0 <= i < k ==> a[i].shift <= 4,
        k <= 12,
    ensures
        sum_interp_shift_spec(a, k) == sum_interp_shift_spec(b, k),
        sum_interp_shift_spec(a, k) <= (4 * k) as u32,
    decreases k,
{
    if k > 0 {
        let km1 = (k - 1) as nat;
        assert(a.subrange(0, km1 as int) =~= b.subrange(0, km1 as int));
        lemma_sum_interp_shift_prefix(a, b, km1);
        assert(a[km1 as int] == a.subrange(0, k as int)[km1 as int]);
        assert(b[km1 as int] == b.subrange(0, k as int)[km1 as int]);
    }
}

#[verifier::opaque]
pub open spec fn build_knot_terms_loop_spec(
    idx: usize,
    axis_modes: Seq<AxisKnotMode>,
    knot_shape: Seq<usize>,
    knot_strides: Seq<usize>,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    clip_strides: Seq<usize>,
    d: nat,
    base_off: usize,
    total_shift: u32,
    terms: Seq<InterpAxisTerm>,
) -> Option<(usize, u32, Seq<InterpAxisTerm>)>
    decreases clipped.len() - d,
{
    if d >= clipped.len() {
        Some((base_off, total_shift, terms))
    } else {
        let cd = clipped[d as int];
        let kd = knot_shape[d as int];
        if cd == 0 || kd == 0 {
            None
        } else {
            let local_c: usize = ((idx / clip_strides[d as int]) % cd) as usize;
            let gc_nat: nat = (origin[d as int] as nat) + (local_c as nat);
            if gc_nat > usize::MAX as nat {
                None
            } else {
                let global_c: usize = gc_nat as usize;
                let st_k: usize = knot_strides[d as int];
                match axis_modes[d as int] {
                    AxisKnotMode::Broadcast => build_knot_terms_loop_spec(
                        idx,
                        axis_modes,
                        knot_shape,
                        knot_strides,
                        origin,
                        clipped,
                        clip_strides,
                        d + 1,
                        base_off,
                        total_shift,
                        terms,
                    ),
                    AxisKnotMode::ExactSlice => {
                        let i0: usize = if global_c < kd { global_c } else { (kd - 1) as usize };
                        let off_nat: nat = (i0 as nat) * (st_k as nat);
                        let next_base: nat = (base_off as nat) + off_nat;
                        if off_nat > usize::MAX as nat || next_base > usize::MAX as nat {
                            None
                        } else {
                            build_knot_terms_loop_spec(
                                idx,
                                axis_modes,
                                knot_shape,
                                knot_strides,
                                origin,
                                clipped,
                                clip_strides,
                                d + 1,
                                next_base as usize,
                                total_shift,
                                terms,
                            )
                        }
                    }
                    AxisKnotMode::SmoothM8 | AxisKnotMode::SmoothM16 => {
                        let shift: u32 = match axis_modes[d as int] {
                            AxisKnotMode::SmoothM8 => 3u32,
                            _ => 4u32,
                        };
                        let step_len: usize = if shift == 3 { 8usize } else { 16usize };
                        let q: usize = global_c >> (shift as usize);
                        let rem: usize = global_c & ((step_len - 1) as usize);
                        if q >= (kd - 1) as usize {
                            let i0: usize = (kd - 1) as usize;
                            let off_nat: nat = (i0 as nat) * (st_k as nat);
                            let next_base: nat = (base_off as nat) + off_nat;
                            if off_nat > usize::MAX as nat || next_base > usize::MAX as nat {
                                None
                            } else {
                                build_knot_terms_loop_spec(
                                    idx,
                                    axis_modes,
                                    knot_shape,
                                    knot_strides,
                                    origin,
                                    clipped,
                                    clip_strides,
                                    d + 1,
                                    next_base as usize,
                                    total_shift,
                                    terms,
                                )
                            }
                        } else {
                            let off_nat: nat = (q as nat) * (st_k as nat);
                            let next_base: nat = (base_off as nat) + off_nat;
                            if off_nat > usize::MAX as nat || next_base > usize::MAX as nat {
                                None
                            } else if rem == 0 {
                                build_knot_terms_loop_spec(
                                    idx,
                                    axis_modes,
                                    knot_shape,
                                    knot_strides,
                                    origin,
                                    clipped,
                                    clip_strides,
                                    d + 1,
                                    next_base as usize,
                                    total_shift,
                                    terms,
                                )
                            } else if terms.len() >= 12 {
                                None
                            } else {
                                let full: u32 = if shift == 3 { 8u32 } else { 16u32 };
                                if rem >= (full as usize) {
                                    None
                                } else {
                                    let w1: u32 = rem as u32;
                                    let w0: u32 = (full - w1) as u32;
                                    let nt = InterpAxisTerm {
                                        stride: st_k,
                                        w0,
                                        w1,
                                        shift,
                                    };
                                    build_knot_terms_loop_spec(
                                        idx,
                                        axis_modes,
                                        knot_shape,
                                        knot_strides,
                                        origin,
                                        clipped,
                                        clip_strides,
                                        d + 1,
                                        next_base as usize,
                                        (total_shift + shift) as u32,
                                        terms.push(nt),
                                    )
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
pub open spec fn check_knot_max_off_loop_spec(
    terms: Seq<InterpAxisTerm>,
    ti: nat,
    max_off: usize,
) -> Option<usize>
    decreases terms.len() - ti,
{
    if ti >= terms.len() {
        Some(max_off)
    } else {
        let s: nat = (max_off as nat) + (terms[ti as int].stride as nat);
        if s > usize::MAX as nat {
            None
        } else {
            check_knot_max_off_loop_spec(terms, ti + 1, s as usize)
        }
    }
}

#[verifier::opaque]
pub open spec fn eval_one_knot_level_rev0_spec(
    idx: usize,
    axis_modes: Seq<AxisKnotMode>,
    knot_shape: Seq<usize>,
    knot_strides: Seq<usize>,
    knots: Seq<u8>,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    clip_strides: Seq<usize>,
) -> Option<u8> {
    match build_knot_terms_loop_spec(
        idx,
        axis_modes,
        knot_shape,
        knot_strides,
        origin,
        clipped,
        clip_strides,
        0,
        0,
        0,
        Seq::empty(),
    ) {
        None => None,
        Some((base_off, total_shift, terms)) => {
            match check_knot_max_off_loop_spec(terms, 0, base_off) {
                None => None,
                Some(max_off) => {
                    if (max_off as int) >= knots.len() {
                        None
                    } else {
                        let sum_v =
                            eval_knot_sum_rec_spec(knots, terms, terms.len(), base_off as nat);
                        let denom = (1u64 << total_shift) as nat;
                        Some((sum_v / denom) as u8)
                    }
                }
            }
        }
    }
}

fn check_knot_max_off_exec(
    terms: &[InterpAxisTerm],
    base_off: usize,
) -> (res: Result<usize, LpcodecError>)
    ensures
        match res {
            Ok(mo) => {
                (mo as nat) == (base_off as nat) + sum_interp_max_offset_spec(terms@, terms@.len())
                && check_knot_max_off_loop_spec(terms@, 0, base_off) == Some(mo)
            }
            Err(_) => check_knot_max_off_loop_spec(terms@, 0, base_off).is_none(),
        },
{
    let ghost init_s = check_knot_max_off_loop_spec(terms@, 0, base_off);
    let nt = terms.len();
    let mut max_off = base_off;
    let mut ti: usize = 0;
    while ti < nt
        invariant
            0 <= ti <= nt,
            nt == terms@.len(),
            (max_off as nat) == (base_off as nat) + sum_interp_max_offset_spec(terms@, ti as nat),
            init_s == check_knot_max_off_loop_spec(terms@, ti as nat, max_off),
            init_s == check_knot_max_off_loop_spec(terms@, 0, base_off),
        decreases nt - ti,
    {
        let st_i = terms[ti].stride;
        match max_off.checked_add(st_i) {
            Some(v) => {
                proof {
                    assert(check_knot_max_off_loop_spec(terms@, ti as nat, max_off)
                        == check_knot_max_off_loop_spec(terms@, (ti + 1) as nat, v)) by {
                        reveal(check_knot_max_off_loop_spec);
                    };
                }
                max_off = v;
            }
            None => {
                proof {
                    assert(check_knot_max_off_loop_spec(terms@, ti as nat, max_off).is_none()) by {
                        reveal(check_knot_max_off_loop_spec);
                    };
                }
                return Err(LpcodecError::InvalidHeader("SmoothKnot max_off overflow"));
            }
        }
        ti += 1;
    }
    proof {
        assert(check_knot_max_off_loop_spec(terms@, nt as nat, max_off) == Some(max_off)) by {
            reveal(check_knot_max_off_loop_spec);
        };
    }
    Ok(max_off)
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
fn build_knot_terms_exec(
    idx: usize,
    axis_modes: &[AxisKnotMode],
    knot_shape: &[usize],
    knot_strides: &[usize],
    origin: &[usize],
    clipped: &[usize],
    clip_strides: &[usize],
) -> (res: Result<(usize, u32, Vec<InterpAxisTerm>), LpcodecError>)
    requires
        clipped@.len() <= 15,
        axis_modes@.len() == clipped@.len(),
        knot_shape@.len() == clipped@.len(),
        knot_strides@.len() == clipped@.len(),
        origin@.len() == clipped@.len(),
        clip_strides@.len() == clipped@.len(),
        forall|k: int| #![trigger clip_strides@[k]] 0 <= k < clipped@.len() ==> clip_strides@[k] >= 1,
    ensures
        match res {
            Ok((base_off, total_shift, terms)) => {
                terms@.len() <= 12
                && total_shift == sum_interp_shift_spec(terms@, terms@.len())
                && (forall|k: int| #![trigger terms@[k]] 0 <= k < terms@.len() ==> terms@[k].wf())
                && build_knot_terms_loop_spec(
                    idx,
                    axis_modes@,
                    knot_shape@,
                    knot_strides@,
                    origin@,
                    clipped@,
                    clip_strides@,
                    0,
                    0,
                    0,
                    Seq::empty(),
                ) == Some((base_off, total_shift, terms@))
            }
            Err(_) => {
                build_knot_terms_loop_spec(
                    idx,
                    axis_modes@,
                    knot_shape@,
                    knot_strides@,
                    origin@,
                    clipped@,
                    clip_strides@,
                    0,
                    0,
                    0,
                    Seq::empty(),
                ).is_none()
            }
        },
{
    let ndim = clipped.len();
    let mut terms: Vec<InterpAxisTerm> = Vec::with_capacity(ndim);
    proof { assert(terms@ =~= Seq::empty()); }
    let mut base_off: usize = 0;
    let mut total_shift: u32 = 0;
    let ghost init_t = build_knot_terms_loop_spec(
        idx,
        axis_modes@,
        knot_shape@,
        knot_strides@,
        origin@,
        clipped@,
        clip_strides@,
        0,
        0,
        0,
        Seq::empty(),
    );
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim <= 15,
            ndim == clipped@.len(),
            axis_modes@.len() == ndim,
            knot_shape@.len() == ndim,
            knot_strides@.len() == ndim,
            origin@.len() == ndim,
            clip_strides@.len() == ndim,
            forall|k: int| #![trigger clip_strides@[k]] 0 <= k < ndim ==> clip_strides@[k] >= 1,
            total_shift == sum_interp_shift_spec(terms@, terms@.len()),
            forall|k: int| #![trigger terms@[k]] 0 <= k < terms@.len() ==> terms@[k].wf(),
            terms@.len() <= d,
            terms@.len() <= 12,
            init_t
                == build_knot_terms_loop_spec(
                    idx,
                    axis_modes@,
                    knot_shape@,
                    knot_strides@,
                    origin@,
                    clipped@,
                    clip_strides@,
                    d as nat,
                    base_off,
                    total_shift,
                    terms@,
                ),
            init_t
                == build_knot_terms_loop_spec(
                    idx,
                    axis_modes@,
                    knot_shape@,
                    knot_strides@,
                    origin@,
                    clipped@,
                    clip_strides@,
                    0,
                    0,
                    0,
                    Seq::empty(),
                ),
        decreases ndim - d,
    {
        let ghost pre_terms = terms@;
        let ghost pre_base = base_off;
        let ghost pre_sh = total_shift;
        let cd = clipped[d];
        let kd = knot_shape[d];
        if cd == 0 || kd == 0 {
            proof {
                assert(build_knot_terms_loop_spec(
                    idx, axis_modes@, knot_shape@, knot_strides@, origin@, clipped@, clip_strides@,
                    d as nat, pre_base, pre_sh, pre_terms,
                ).is_none()) by { reveal(build_knot_terms_loop_spec); };
            }
            return Err(LpcodecError::InvalidHeader("zero dim in SmoothKnot"));
        }
        let local_c = (idx / clip_strides[d]) % cd;
        let global_c = match origin[d].checked_add(local_c) {
            Some(v) => v,
            None => {
                proof {
                    assert(build_knot_terms_loop_spec(
                        idx, axis_modes@, knot_shape@, knot_strides@, origin@, clipped@, clip_strides@,
                        d as nat, pre_base, pre_sh, pre_terms,
                    ).is_none()) by { reveal(build_knot_terms_loop_spec); };
                }
                return Err(LpcodecError::InvalidHeader("SmoothKnot coord overflow"));
            }
        };
        let st_k = knot_strides[d];
        let am = axis_modes[d];
        match am {
            AxisKnotMode::Broadcast => {}
            AxisKnotMode::ExactSlice => {
                let i0 = if global_c < kd { global_c } else { kd - 1 };
                let off = match i0.checked_mul(st_k) {
                    Some(v) => v,
                    None => {
                        proof {
                            assert(build_knot_terms_loop_spec(
                                idx, axis_modes@, knot_shape@, knot_strides@, origin@, clipped@, clip_strides@,
                                d as nat, pre_base, pre_sh, pre_terms,
                            ).is_none()) by { reveal(build_knot_terms_loop_spec); };
                        }
                        return Err(LpcodecError::InvalidHeader("SmoothKnot exact offset overflow"));
                    }
                };
                base_off = match base_off.checked_add(off) {
                    Some(v) => v,
                    None => {
                        proof {
                            assert(build_knot_terms_loop_spec(
                                idx, axis_modes@, knot_shape@, knot_strides@, origin@, clipped@, clip_strides@,
                                d as nat, pre_base, pre_sh, pre_terms,
                            ).is_none()) by { reveal(build_knot_terms_loop_spec); };
                        }
                        return Err(LpcodecError::InvalidHeader("SmoothKnot base_off overflow"));
                    }
                };
            }
            AxisKnotMode::SmoothM8 | AxisKnotMode::SmoothM16 => {
                let shift: u32 = match am {
                    AxisKnotMode::SmoothM8 => 3u32,
                    _ => 4u32,
                };
                let step_len: usize = if shift == 3 { 8usize } else { 16usize };
                let q = global_c >> (shift as usize);
                let rem = global_c & (step_len - 1);
                if q >= kd - 1 {
                    let i0 = kd - 1;
                    let off = match i0.checked_mul(st_k) {
                        Some(v) => v,
                        None => {
                            proof {
                                assert(build_knot_terms_loop_spec(
                                    idx, axis_modes@, knot_shape@, knot_strides@, origin@, clipped@, clip_strides@,
                                    d as nat, pre_base, pre_sh, pre_terms,
                                ).is_none()) by { reveal(build_knot_terms_loop_spec); };
                            }
                            return Err(LpcodecError::InvalidHeader("SmoothKnot clamped offset overflow"));
                        }
                    };
                    base_off = match base_off.checked_add(off) {
                        Some(v) => v,
                        None => {
                            proof {
                                assert(build_knot_terms_loop_spec(
                                    idx, axis_modes@, knot_shape@, knot_strides@, origin@, clipped@, clip_strides@,
                                    d as nat, pre_base, pre_sh, pre_terms,
                                ).is_none()) by { reveal(build_knot_terms_loop_spec); };
                            }
                            return Err(LpcodecError::InvalidHeader("SmoothKnot base_off overflow"));
                        }
                    };
                } else {
                    let off = match q.checked_mul(st_k) {
                        Some(v) => v,
                        None => {
                            proof {
                                assert(build_knot_terms_loop_spec(
                                    idx, axis_modes@, knot_shape@, knot_strides@, origin@, clipped@, clip_strides@,
                                    d as nat, pre_base, pre_sh, pre_terms,
                                ).is_none()) by { reveal(build_knot_terms_loop_spec); };
                            }
                            return Err(LpcodecError::InvalidHeader("SmoothKnot interp offset overflow"));
                        }
                    };
                    base_off = match base_off.checked_add(off) {
                        Some(v) => v,
                        None => {
                            proof {
                                assert(build_knot_terms_loop_spec(
                                    idx, axis_modes@, knot_shape@, knot_strides@, origin@, clipped@, clip_strides@,
                                    d as nat, pre_base, pre_sh, pre_terms,
                                ).is_none()) by { reveal(build_knot_terms_loop_spec); };
                            }
                            return Err(LpcodecError::InvalidHeader("SmoothKnot base_off overflow"));
                        }
                    };
                    if rem != 0 {
                        if terms.len() >= 12 {
                            proof {
                                assert(build_knot_terms_loop_spec(
                                    idx, axis_modes@, knot_shape@, knot_strides@, origin@, clipped@, clip_strides@,
                                    d as nat, pre_base, pre_sh, pre_terms,
                                ).is_none()) by { reveal(build_knot_terms_loop_spec); };
                            }
                            return Err(LpcodecError::InvalidHeader("SmoothKnot >12 active interp axes"));
                        }
                        let full: u32 = if shift == 3 { 8u32 } else { 16u32 };
                        if rem >= (full as usize) {
                            proof {
                                assert(build_knot_terms_loop_spec(
                                    idx, axis_modes@, knot_shape@, knot_strides@, origin@, clipped@, clip_strides@,
                                    d as nat, pre_base, pre_sh, pre_terms,
                                ).is_none()) by { reveal(build_knot_terms_loop_spec); };
                            }
                            return Err(LpcodecError::InvalidHeader("SmoothKnot weight overflow"));
                        }
                        let w1: u32 = rem as u32;
                        let w0: u32 = full - w1;
                        let new_term = InterpAxisTerm {
                            stride: st_k,
                            w0,
                            w1,
                            shift,
                        };
                        proof {
                            lemma_sum_interp_shift_prefix(pre_terms, pre_terms, pre_terms.len());
                        }
                        terms.push(new_term);
                        total_shift = total_shift + shift;
                        proof {
                            assert(terms@ =~= pre_terms.push(new_term));
                            assert(terms@.subrange(0, pre_terms.len() as int) =~= pre_terms);
                            lemma_sum_interp_shift_prefix(terms@, pre_terms, pre_terms.len());
                        }
                    }
                }
            }
        }
        proof {
            assert(build_knot_terms_loop_spec(
                idx, axis_modes@, knot_shape@, knot_strides@, origin@, clipped@, clip_strides@,
                d as nat, pre_base, pre_sh, pre_terms,
            ) == build_knot_terms_loop_spec(
                idx, axis_modes@, knot_shape@, knot_strides@, origin@, clipped@, clip_strides@,
                (d + 1) as nat, base_off, total_shift, terms@,
            )) by {
                reveal(build_knot_terms_loop_spec);
            };
        }
        d += 1;
    }
    proof {
        assert(build_knot_terms_loop_spec(
            idx, axis_modes@, knot_shape@, knot_strides@, origin@, clipped@, clip_strides@,
            ndim as nat, base_off, total_shift, terms@,
        ) == Some((base_off, total_shift, terms@))) by {
            reveal(build_knot_terms_loop_spec);
        };
    }
    Ok((base_off, total_shift, terms))
}

fn eval_one_knot_level_rev0_exec(
    idx: usize,
    axis_modes: &[AxisKnotMode],
    knot_shape: &[usize],
    knot_strides: &[usize],
    knots: &[u8],
    origin: &[usize],
    clipped: &[usize],
    clip_strides: &[usize],
) -> (res: Result<u8, LpcodecError>)
    requires
        clipped@.len() <= 15,
        axis_modes@.len() == clipped@.len(),
        knot_shape@.len() == clipped@.len(),
        knot_strides@.len() == clipped@.len(),
        origin@.len() == clipped@.len(),
        clip_strides@.len() == clipped@.len(),
        forall|k: int| #![trigger clip_strides@[k]] 0 <= k < clipped@.len() ==> clip_strides@[k] >= 1,
    ensures
        match res {
            Ok(lv) => {
                eval_one_knot_level_rev0_spec(
                    idx,
                    axis_modes@,
                    knot_shape@,
                    knot_strides@,
                    knots@,
                    origin@,
                    clipped@,
                    clip_strides@,
                ) == Some(lv)
            }
            Err(_) => {
                eval_one_knot_level_rev0_spec(
                    idx,
                    axis_modes@,
                    knot_shape@,
                    knot_strides@,
                    knots@,
                    origin@,
                    clipped@,
                    clip_strides@,
                ).is_none()
            }
        },
{
    proof { reveal(eval_one_knot_level_rev0_spec); }
    let bt = build_knot_terms_exec(
        idx,
        axis_modes,
        knot_shape,
        knot_strides,
        origin,
        clipped,
        clip_strides,
    )?;
    let base_off = bt.0;
    let total_shift = bt.1;
    let terms = bt.2;
    let max_off = check_knot_max_off_exec(terms.as_slice(), base_off)?;
    if max_off >= knots.len() {
        return Err(LpcodecError::InvalidHeader("SmoothKnot index out of bounds"));
    }
    let lv = eval_knot_terms_level(knots, terms.as_slice(), base_off, total_shift);
    Ok(lv)
}

#[verifier::opaque]
pub open spec fn eval_orig_knot_levels_loop_spec(
    axis_modes: Seq<AxisKnotMode>,
    knot_shape: Seq<usize>,
    knot_strides: Seq<usize>,
    knots: Seq<u8>,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    clip_strides: Seq<usize>,
    idx: nat,
    n: usize,
    acc: Seq<u64>,
) -> Option<Seq<u64>>
    decreases (n as nat) - idx,
{
    if idx >= n as nat {
        Some(acc)
    } else {
        match eval_one_knot_level_rev0_spec(
            idx as usize,
            axis_modes,
            knot_shape,
            knot_strides,
            knots,
            origin,
            clipped,
            clip_strides,
        ) {
            None => None,
            Some(lv) => eval_orig_knot_levels_loop_spec(
                axis_modes,
                knot_shape,
                knot_strides,
                knots,
                origin,
                clipped,
                clip_strides,
                idx + 1,
                n,
                acc.push(lv as u64),
            ),
        }
    }
}

#[verifier::opaque]
pub open spec fn eval_subchunk_knot_levels_perm_rev0_spec(
    axis_modes: Seq<AxisKnotMode>,
    knot_shape: Seq<usize>,
    knots: Seq<u8>,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    n: usize,
) -> Option<Seq<u8>> {
    let ndim = clipped.len();
    if axis_modes.len() != ndim || knot_shape.len() != ndim || ndim > 15 {
        None
    } else {
        let nk_nat = shape_prod_spec(knot_shape, knot_shape.len() as int);
        if nk_nat > usize::MAX as nat || nk_nat == 0 || knots.len() != nk_nat {
            None
        } else if n == 0 {
            Some(Seq::empty())
        } else if ndim == 0 {
            if n != 1 {
                None
            } else {
                Some(seq![knots[0]])
            }
        } else {
            let n_knots = nk_nat as usize;
            match compute_positive_strides_rev0_spec(knot_shape, n_knots) {
                None => None,
                Some(knot_strides) => match compute_positive_strides_rev0_spec(clipped, n) {
                    None => None,
                    Some(clip_strides) => match eval_orig_knot_levels_loop_spec(
                        axis_modes,
                        knot_shape,
                        knot_strides,
                        knots,
                        origin,
                        clipped,
                        clip_strides,
                        0,
                        n,
                        Seq::empty(),
                    ) {
                        None => None,
                        Some(orig_u64) => {
                            let perm_u64 = permute_tile_u64_rev0_spec(orig_u64, clipped, perm);
                            Some(Seq::new(n as nat, |i: int| perm_u64[i] as u8))
                        }
                    },
                },
            }
        }
    }
}

fn eval_orig_knot_levels_loop_exec(
    axis_modes: &[AxisKnotMode],
    knot_shape: &[usize],
    knot_strides: &[usize],
    knots: &[u8],
    origin: &[usize],
    clipped: &[usize],
    clip_strides: &[usize],
    n: usize,
) -> (res: Result<Vec<u8>, LpcodecError>)
    requires
        clipped@.len() <= 15,
        axis_modes@.len() == clipped@.len(),
        knot_shape@.len() == clipped@.len(),
        knot_strides@.len() == clipped@.len(),
        origin@.len() == clipped@.len(),
        clip_strides@.len() == clipped@.len(),
        forall|k: int| #![trigger clip_strides@[k]] 0 <= k < clipped@.len() ==> clip_strides@[k] >= 1,
    ensures
        match res {
            Ok(v) => {
                v@.len() == n
                && eval_orig_knot_levels_loop_spec(
                    axis_modes@,
                    knot_shape@,
                    knot_strides@,
                    knots@,
                    origin@,
                    clipped@,
                    clip_strides@,
                    0,
                    n,
                    Seq::empty(),
                ) == Some(Seq::new(v@.len(), |i: int| v@[i] as u64))
            }
            Err(_) => {
                eval_orig_knot_levels_loop_spec(
                    axis_modes@,
                    knot_shape@,
                    knot_strides@,
                    knots@,
                    origin@,
                    clipped@,
                    clip_strides@,
                    0,
                    n,
                    Seq::empty(),
                ).is_none()
            }
        },
{
    let mut orig_levels: Vec<u8> = Vec::with_capacity(n);
    proof { assert(Seq::new(orig_levels@.len(), |i: int| orig_levels@[i] as u64) =~= Seq::empty()); }
    let ghost init_s = eval_orig_knot_levels_loop_spec(
        axis_modes@,
        knot_shape@,
        knot_strides@,
        knots@,
        origin@,
        clipped@,
        clip_strides@,
        0,
        n,
        Seq::empty(),
    );
    let mut idx: usize = 0;
    while idx < n
        invariant
            0 <= idx <= n,
            clipped@.len() <= 15,
            axis_modes@.len() == clipped@.len(),
            knot_shape@.len() == clipped@.len(),
            knot_strides@.len() == clipped@.len(),
            origin@.len() == clipped@.len(),
            clip_strides@.len() == clipped@.len(),
            forall|k: int| #![trigger clip_strides@[k]] 0 <= k < clipped@.len() ==> clip_strides@[k] >= 1,
            orig_levels@.len() == idx,
            init_s
                == eval_orig_knot_levels_loop_spec(
                    axis_modes@,
                    knot_shape@,
                    knot_strides@,
                    knots@,
                    origin@,
                    clipped@,
                    clip_strides@,
                    idx as nat,
                    n,
                    Seq::new(orig_levels@.len(), |i: int| orig_levels@[i] as u64),
                ),
            init_s
                == eval_orig_knot_levels_loop_spec(
                    axis_modes@,
                    knot_shape@,
                    knot_strides@,
                    knots@,
                    origin@,
                    clipped@,
                    clip_strides@,
                    0,
                    n,
                    Seq::empty(),
                ),
        decreases n - idx,
    {
        let lv = match eval_one_knot_level_rev0_exec(
            idx,
            axis_modes,
            knot_shape,
            knot_strides,
            knots,
            origin,
            clipped,
            clip_strides,
        ) {
            Ok(v) => v,
            Err(e) => {
                proof {
                    assert(eval_orig_knot_levels_loop_spec(
                        axis_modes@, knot_shape@, knot_strides@, knots@, origin@, clipped@,
                        clip_strides@, idx as nat, n,
                        Seq::new(orig_levels@.len(), |i: int| orig_levels@[i] as u64),
                    ).is_none()) by { reveal(eval_orig_knot_levels_loop_spec); };
                }
                return Err(e);
            }
        };
        let ghost pre_o = Seq::new(orig_levels@.len(), |i: int| orig_levels@[i] as u64);
        orig_levels.push(lv);
        proof {
            let post_o = Seq::new(orig_levels@.len(), |i: int| orig_levels@[i] as u64);
            assert(post_o =~= pre_o.push(lv as u64));
            assert(eval_orig_knot_levels_loop_spec(
                axis_modes@, knot_shape@, knot_strides@, knots@, origin@, clipped@,
                clip_strides@, idx as nat, n, pre_o,
            ) == eval_orig_knot_levels_loop_spec(
                axis_modes@, knot_shape@, knot_strides@, knots@, origin@, clipped@,
                clip_strides@, (idx + 1) as nat, n, post_o,
            )) by { reveal(eval_orig_knot_levels_loop_spec); };
        }
        idx += 1;
    }
    proof {
        let post_o = Seq::new(orig_levels@.len(), |i: int| orig_levels@[i] as u64);
        assert(eval_orig_knot_levels_loop_spec(
            axis_modes@, knot_shape@, knot_strides@, knots@, origin@, clipped@,
            clip_strides@, n as nat, n, post_o,
        ) == Some(post_o)) by { reveal(eval_orig_knot_levels_loop_spec); };
    }
    Ok(orig_levels)
}

pub(crate) fn eval_subchunk_knot_levels_perm_rev0(
    axis_modes: &[AxisKnotMode],
    knot_shape: &[usize],
    knots: &[u8],
    origin: &[usize],
    clipped: &[usize],
    perm: &[usize],
    n: usize,
) -> (res: Result<Vec<u8>, LpcodecError>)
    requires
        clipped@.len() == origin@.len(),
        perm@.len() == origin@.len(),
        crate::order::is_valid_perm(perm@, clipped@.len()),
        n as nat == shape_prod_spec(clipped@, clipped@.len() as int),
    ensures
        match res {
            Ok(v) => {
                v@.len() == n
                && eval_subchunk_knot_levels_perm_rev0_spec(
                    axis_modes@,
                    knot_shape@,
                    knots@,
                    origin@,
                    clipped@,
                    perm@,
                    n,
                ) == Some(v@)
            }
            Err(_) => {
                eval_subchunk_knot_levels_perm_rev0_spec(
                    axis_modes@,
                    knot_shape@,
                    knots@,
                    origin@,
                    clipped@,
                    perm@,
                    n,
                ).is_none()
            }
        },
{
    proof { reveal(eval_subchunk_knot_levels_perm_rev0_spec); }
    let ndim = clipped.len();
    if axis_modes.len() != ndim || knot_shape.len() != ndim || ndim > 15 {
        return Err(LpcodecError::InvalidHeader("SmoothKnot ndim mismatch"));
    }
    let n_knots = checked_shape_product_rev0(knot_shape)?;
    if n_knots == 0 || knots.len() != n_knots {
        return Err(LpcodecError::InvalidHeader("SmoothKnot buffer size mismatch"));
    }
    if n == 0 {
        let v: Vec<u8> = Vec::new();
        proof { assert(v@ =~= Seq::empty()); }
        return Ok(v);
    }
    if ndim == 0 {
        if n != 1 {
            return Err(LpcodecError::InvalidHeader("0D SmoothKnot tile mismatch"));
        }
        let mut out: Vec<u8> = Vec::with_capacity(1);
        out.push(knots[0]);
        proof { assert(out@ =~= seq![knots@[0]]); }
        return Ok(out);
    }
    let knot_strides = compute_positive_strides_rev0(knot_shape, n_knots)?;
    let clip_strides = compute_positive_strides_rev0(clipped, n)?;
    let orig_levels = eval_orig_knot_levels_loop_exec(
        axis_modes,
        knot_shape,
        knot_strides.as_slice(),
        knots,
        origin,
        clipped,
        clip_strides.as_slice(),
        n,
    )?;
    let ghost orig_u8 = orig_levels@;
    let ghost orig_u64 = Seq::new(orig_u8.len(), |i: int| orig_u8[i] as u64);
    proof {
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(clipped@, clipped@.len() as int);
        crate::order::lemma_shape_prod_eq_suffix_prod(clipped@);
    }
    let out_u8 = permute_u8_owned_checked(orig_levels, clipped, perm).unwrap();
    proof {
        let perm_u64 = permute_tile_u64_rev0_spec(orig_u64, clipped@, perm@);
        assert(out_u8@ =~= permute_seq_spec(orig_u8, clipped@, perm@));
        assert forall|i: int| 0 <= i < out_u8@.len() implies out_u8@[i] == (perm_u64[i] as u8) by {
            let src_i = crate::order::perm_to_orig_flat(clipped@, perm@, i as nat) as int;
            crate::order::lemma_perm_to_orig_bound(clipped@, perm@, i as nat);
            assert(out_u8@[i] == orig_u8[src_i]);
            assert(perm_u64[i] == orig_u64[src_i]);
            assert(orig_u64[src_i] == orig_u8[src_i] as u64);
            assert(((orig_u8[src_i] as u64) as u8) == orig_u8[src_i]);
        };
        assert(out_u8@ =~= Seq::new(perm_u64.len(), |i: int| perm_u64[i] as u8));
    }
    Ok(out_u8)
}

#[verifier::opaque]
pub open spec fn count_bool_loop_spec(flags: Seq<bool>, target: bool, i: nat, acc: usize) -> usize
    decreases flags.len() - i,
{
    if i >= flags.len() {
        acc
    } else {
        let nxt: usize = if flags[i as int] == target { (acc + 1) as usize } else { acc };
        count_bool_loop_spec(flags, target, i + 1, nxt)
    }
}

fn count_bool_exec(flags: &[bool], target: bool) -> (cnt: usize)
    ensures
        cnt <= flags@.len(),
        cnt == count_bool_loop_spec(flags@, target, 0, 0),
{
    let n = flags.len();
    let ghost init_c = count_bool_loop_spec(flags@, target, 0, 0);
    let mut cnt: usize = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == flags@.len(),
            cnt <= i,
            init_c == count_bool_loop_spec(flags@, target, i as nat, cnt),
            init_c == count_bool_loop_spec(flags@, target, 0, 0),
        decreases n - i,
    {
        let ghost pre_c = cnt;
        if flags[i] == target {
            cnt += 1;
        }
        proof {
            assert(count_bool_loop_spec(flags@, target, i as nat, pre_c)
                == count_bool_loop_spec(flags@, target, (i + 1) as nat, cnt)) by {
                reveal(count_bool_loop_spec);
            };
        }
        i += 1;
    }
    proof {
        assert(count_bool_loop_spec(flags@, target, n as nat, cnt) == cnt) by {
            reveal(count_bool_loop_spec);
        };
    }
    cnt
}

#[verifier::opaque]
pub open spec fn read_raw_pal_loop_spec(
    bb: Seq<nat>,
    pos: int,
    w: u32,
    wm: u64,
    i: nat,
    k_sym: usize,
    acc: Seq<u64>,
) -> Option<(Seq<u64>, int)>
    decreases (k_sym as nat) - i,
{
    if i >= k_sym as nat {
        Some((acc, pos))
    } else if pos < 0 || pos + (w as int) > bb.len() {
        None
    } else {
        let sym = (wbits(bb, pos, w as nat) as u64) & wm;
        read_raw_pal_loop_spec(bb, pos + (w as int), w, wm, i + 1, k_sym, acc.push(sym))
    }
}

#[verifier::opaque]
pub open spec fn read_raw_pal_spec(
    bb: Seq<nat>,
    pos: int,
    w: u32,
    wm: u64,
    k_sym: usize,
) -> Option<(Seq<u64>, int)> {
    read_raw_pal_loop_spec(bb, pos, w, wm, 0, k_sym, Seq::empty())
}

fn read_raw_pal_exec(
    reader: &mut BitReader<'_>,
    w: u32,
    wm: u64,
    k_sym: usize,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        old(reader).wf(),
        1 <= w <= 64,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(p) => {
                p@.len() == k_sym
                && (forall|j: int| 0 <= j < k_sym ==> (#[trigger] p@[j] & wm) == p@[j])
                && read_raw_pal_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    w,
                    wm,
                    k_sym,
                ) == Some((p@, final(reader).pos() as int))
            }
            Err(_) => {
                read_raw_pal_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    w,
                    wm,
                    k_sym,
                ).is_none()
            }
        },
{
    proof {
        reveal(read_raw_pal_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let ghost bb = bytes_bits(old(reader).data_spec());
    let ghost p0 = old(reader).pos() as int;
    let mut p: Vec<u64> = Vec::with_capacity(k_sym);
    proof { assert(p@ =~= Seq::empty()); }
    let mut i: usize = 0;
    while i < k_sym
        invariant
            0 <= i <= k_sym,
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            bb.len() == 8 * old(reader).data_spec().len(),
            p0 == old(reader).pos() as int,
            1 <= w <= 64,
            p@.len() == i,
            forall|j: int| 0 <= j < i ==> (#[trigger] p@[j] & wm) == p@[j],
            read_raw_pal_spec(bb, p0, w, wm, k_sym)
                == read_raw_pal_loop_spec(bb, reader.pos() as int, w, wm, i as nat, k_sym, p@),
        decreases k_sym - i,
    {
        proof { reveal(read_raw_pal_loop_spec); }
        let ghost pre_p = p@;
        let r = reader.read_bits(w)?;
        let sym = r & wm;
        proof { assert(((r & wm) & wm) == (r & wm)) by (bit_vector); }
        p.push(sym);
        proof { assert(p@ =~= pre_p.push(sym)); }
        i += 1;
    }
    proof { reveal(read_raw_pal_loop_spec); }
    Ok(p)
}

fn gather_dict_pal_exec(
    symbols: &[u64],
    idxs: &[usize],
    wm: u64,
) -> (p: Vec<u64>)
    requires
        forall|j: int| #![trigger idxs@[j]] 0 <= j < idxs@.len() ==> idxs@[j] < symbols@.len(),
    ensures
        p@.len() == idxs@.len(),
        forall|j: int| 0 <= j < p@.len() ==> (#[trigger] p@[j] & wm) == p@[j],
        p@ == Seq::new(idxs@.len(), |j: int| symbols@[idxs@[j] as int] & wm),
{
    let k_sym = idxs.len();
    let mut p: Vec<u64> = Vec::with_capacity(k_sym);
    let mut i: usize = 0;
    while i < k_sym
        invariant
            0 <= i <= k_sym,
            k_sym == idxs@.len(),
            forall|j: int| #![trigger idxs@[j]] 0 <= j < k_sym ==> idxs@[j] < symbols@.len(),
            p@.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] p@[j] == (symbols@[idxs@[j] as int] & wm),
            forall|j: int| 0 <= j < i ==> (#[trigger] p@[j] & wm) == p@[j],
        decreases k_sym - i,
    {
        let s_raw = symbols[idxs[i]];
        let v = s_raw & wm;
        proof { assert(((s_raw & wm) & wm) == (s_raw & wm)) by (bit_vector); }
        p.push(v);
        i += 1;
    }
    proof { assert(p@ =~= Seq::new(idxs@.len(), |j: int| symbols@[idxs@[j] as int] & wm)); }
    p
}

#[verifier::opaque]
pub open spec fn assemble_palette_loop_spec(
    valid: Seq<bool>,
    sym_idx: Seq<usize>,
    pal: Seq<u64>,
    all_canon: bool,
    nan_payloads: Seq<u64>,
    default_nd: u64,
    wm: u64,
    i: nat,
    ni: usize,
    n: usize,
    acc: Seq<u64>,
) -> Option<Seq<u64>>
    decreases (n as nat) - i,
{
    if i >= n as nat {
        Some(acc)
    } else if valid[i as int] {
        let si = sym_idx[i as int];
        if (si as int) >= pal.len() {
            None
        } else {
            assemble_palette_loop_spec(
                valid,
                sym_idx,
                pal,
                all_canon,
                nan_payloads,
                default_nd,
                wm,
                i + 1,
                ni,
                n,
                acc.push(pal[si as int] & wm),
            )
        }
    } else if !all_canon {
        if (ni as int) >= nan_payloads.len() {
            None
        } else {
            assemble_palette_loop_spec(
                valid,
                sym_idx,
                pal,
                all_canon,
                nan_payloads,
                default_nd,
                wm,
                i + 1,
                (ni + 1) as usize,
                n,
                acc.push(nan_payloads[ni as int] & wm),
            )
        }
    } else {
        assemble_palette_loop_spec(
            valid,
            sym_idx,
            pal,
            all_canon,
            nan_payloads,
            default_nd,
            wm,
            i + 1,
            ni,
            n,
            acc.push(default_nd & wm),
        )
    }
}

fn assemble_palette_out_exec(
    valid: &[bool],
    sym_idx: &[usize],
    pal: &[u64],
    all_canon: bool,
    nan_payloads: &[u64],
    default_nd: u64,
    wm: u64,
    n: usize,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        valid@.len() == n,
        sym_idx@.len() == n,
    ensures
        match res {
            Ok(out) => {
                out@.len() == n
                && (forall|k: int| 0 <= k < n ==> (#[trigger] out@[k] & wm) == out@[k])
                && assemble_palette_loop_spec(
                    valid@,
                    sym_idx@,
                    pal@,
                    all_canon,
                    nan_payloads@,
                    default_nd,
                    wm,
                    0,
                    0,
                    n,
                    Seq::empty(),
                ) == Some(out@)
            }
            Err(_) => {
                assemble_palette_loop_spec(
                    valid@,
                    sym_idx@,
                    pal@,
                    all_canon,
                    nan_payloads@,
                    default_nd,
                    wm,
                    0,
                    0,
                    n,
                    Seq::empty(),
                ).is_none()
            }
        },
{
    let ghost init_a = assemble_palette_loop_spec(
        valid@,
        sym_idx@,
        pal@,
        all_canon,
        nan_payloads@,
        default_nd,
        wm,
        0,
        0,
        n,
        Seq::empty(),
    );
    let k_sym = pal.len();
    let mut out: Vec<u64> = Vec::with_capacity(n);
    proof { assert(out@ =~= Seq::empty()); }
    let mut ni: usize = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            ni <= i,
            k_sym == pal@.len(),
            valid@.len() == n,
            sym_idx@.len() == n,
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] out@[k] & wm) == out@[k],
            init_a
                == assemble_palette_loop_spec(
                    valid@,
                    sym_idx@,
                    pal@,
                    all_canon,
                    nan_payloads@,
                    default_nd,
                    wm,
                    i as nat,
                    ni,
                    n,
                    out@,
                ),
            init_a
                == assemble_palette_loop_spec(
                    valid@,
                    sym_idx@,
                    pal@,
                    all_canon,
                    nan_payloads@,
                    default_nd,
                    wm,
                    0,
                    0,
                    n,
                    Seq::empty(),
                ),
        decreases n - i,
    {
        let ghost pre_o = out@;
        let ghost pre_ni = ni;
        let v_raw: u64 = if valid[i] {
            let si = sym_idx[i];
            if si >= k_sym {
                proof {
                    assert(assemble_palette_loop_spec(
                        valid@, sym_idx@, pal@, all_canon, nan_payloads@, default_nd, wm,
                        i as nat, pre_ni, n, pre_o,
                    ).is_none()) by { reveal(assemble_palette_loop_spec); };
                }
                return Err(LpcodecError::InvalidHeader("palette symbol index out of range"));
            }
            pal[si] & wm
        } else if !all_canon {
            if ni >= nan_payloads.len() {
                proof {
                    assert(assemble_palette_loop_spec(
                        valid@, sym_idx@, pal@, all_canon, nan_payloads@, default_nd, wm,
                        i as nat, pre_ni, n, pre_o,
                    ).is_none()) by { reveal(assemble_palette_loop_spec); };
                }
                return Err(LpcodecError::TruncatedInput);
            }
            let np = nan_payloads[ni] & wm;
            ni += 1;
            np
        } else {
            default_nd & wm
        };
        proof { assert((v_raw & wm) == v_raw) by (bit_vector) requires exists|x: u64| v_raw == (x & wm); }
        out.push(v_raw);
        proof {
            assert(out@ =~= pre_o.push(v_raw));
            assert(assemble_palette_loop_spec(
                valid@, sym_idx@, pal@, all_canon, nan_payloads@, default_nd, wm,
                i as nat, pre_ni, n, pre_o,
            ) == assemble_palette_loop_spec(
                valid@, sym_idx@, pal@, all_canon, nan_payloads@, default_nd, wm,
                (i + 1) as nat, ni, n, out@,
            )) by { reveal(assemble_palette_loop_spec); };
        }
        i += 1;
    }
    proof {
        assert(assemble_palette_loop_spec(
            valid@, sym_idx@, pal@, all_canon, nan_payloads@, default_nd, wm,
            n as nat, ni, n, out@,
        ) == Some(out@)) by { reveal(assemble_palette_loop_spec); };
    }
    Ok(out)
}

#[verifier::opaque]
pub open spec fn decode_palette_subchunk_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    eff_shape: Seq<usize>,
    dt: Rev0Dtype,
    nodata: NodataValue,
    chunk_dict: Option<Rev0CategoricalDictView>,
) -> Option<(Seq<u64>, int)> {
    let hn_opt: Option<(bool, int)> = match nodata {
        NodataValue::None => Some((false, pos)),
        _ => {
            if pos < 0 || pos + 1 > bb.len() {
                None
            } else {
                Some((bb[pos] != 0, pos + 1))
            }
        }
    };
    match hn_opt {
        None => None,
        Some((has_nodata, p1)) => {
            let v_opt: Option<(Seq<bool>, int)> = if has_nodata {
                decode_mask_spec(bb, p1, n as nat, eff_shape)
            } else {
                Some((Seq::new(n as nat, |_i: int| true), p1))
            };
            match v_opt {
                None => None,
                Some((valid, p2)) => {
                    let nan_opt: Option<(bool, Seq<u64>, int)> =
                        if dt.is_float_spec() && has_nodata && matches!(nodata, NodataValue::FloatNaN) {
                            match dt.to_base_dtype_spec() {
                                Some(fdt) => {
                                    if p2 < 0 || p2 + 1 > bb.len() {
                                        None
                                    } else {
                                        let ac = bb[p2] != 0;
                                        if !ac {
                                            let n_nan = count_bool_loop_spec(valid, false, 0, 0);
                                            match decode_nan_payloads_rev0_spec(bb, p2 + 1, fdt, n_nan) {
                                                Some((np, p3)) => Some((false, np, p3)),
                                                None => None,
                                            }
                                        } else {
                                            Some((true, Seq::empty(), p2 + 1))
                                        }
                                    }
                                }
                                None => Some((true, Seq::empty(), p2)),
                            }
                        } else {
                            Some((true, Seq::empty(), p2))
                        };
                    match nan_opt {
                        None => None,
                        Some((all_canon, nan_payloads, p3)) => {
                            match decode_unsigned_subexp_spec(bb, p3, 3, 8) {
                                None => None,
                                Some((k_m2, p4)) => {
                                    let ks_nat: nat = (k_m2 as nat) + 2;
                                    if ks_nat < 2 || ks_nat > (MAX_TILE_PALETTE_REV0 as nat) {
                                        None
                                    } else {
                                        let k_sym = ks_nat as usize;
                                        let ucd_opt: Option<(bool, int)> = if chunk_dict.is_some() {
                                            if p4 < 0 || p4 + 1 > bb.len() {
                                                None
                                            } else {
                                                Some((bb[p4] != 0, p4 + 1))
                                            }
                                        } else {
                                            Some((false, p4))
                                        };
                                        match ucd_opt {
                                            None => None,
                                            Some((uses_chunk_dict, p5)) => {
                                                let w = dt.bit_width_spec();
                                                let wm = dt.width_mask_spec();
                                                let pal_opt: Option<(Seq<u64>, int)> = if uses_chunk_dict {
                                                    let cd = chunk_dict.unwrap();
                                                    match decode_ordered_dict_subset_spec(
                                                        bb,
                                                        p5,
                                                        k_sym,
                                                        cd.symbols.len() as usize,
                                                    ) {
                                                        None => None,
                                                        Some((idxs, p6)) => Some((
                                                            Seq::new(k_sym as nat, |j: int| {
                                                                cd.symbols[idxs[j] as int] & wm
                                                            }),
                                                            p6,
                                                        )),
                                                    }
                                                } else {
                                                    read_raw_pal_spec(bb, p5, w, wm, k_sym)
                                                };
                                                match pal_opt {
                                                    None => None,
                                                    Some((pal, p6)) => match decode_nd_index_grid_spec(
                                                        bb, p6, n, valid, k_sym, eff_shape,
                                                    ) {
                                                        None => None,
                                                        Some((sym_idx, p7)) => {
                                                            let def_nd = default_nodata_bits_rev0_spec(
                                                                dt, nodata,
                                                            );
                                                            match assemble_palette_loop_spec(
                                                                valid,
                                                                sym_idx,
                                                                pal,
                                                                all_canon,
                                                                nan_payloads,
                                                                def_nd,
                                                                wm,
                                                                0,
                                                                0,
                                                                n,
                                                                Seq::empty(),
                                                            ) {
                                                                Some(out) => Some((out, p7)),
                                                                None => None,
                                                            }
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
        }
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn decode_palette_subchunk_rev0(
    reader: &mut BitReader<'_>,
    n: usize,
    eff_shape: &[usize],
    dt: Rev0Dtype,
    nodata: NodataValue,
    chunk_dict: &Option<Rev0CategoricalDict>,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        eff_shape@.len() <= 15,
        match chunk_dict {
            Some(cd) => cd.wf(dt),
            None => true,
        },
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(out) => {
                out@.len() == n
                && (forall|k: int| 0 <= k < n ==> (#[trigger] out@[k] & dt.width_mask_spec()) == out@[k])
                && decode_palette_subchunk_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    dt,
                    nodata,
                    match chunk_dict {
                        Some(cd) => Some(cd.spec_view()),
                        None => None,
                    },
                ) == Some((out@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_palette_subchunk_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    dt,
                    nodata,
                    match chunk_dict {
                        Some(cd) => Some(cd.spec_view()),
                        None => None,
                    },
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_palette_subchunk_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let has_nodata = match nodata {
        NodataValue::None => false,
        _ => reader.read_bit()?,
    };
    let valid: Vec<bool> = if has_nodata {
        decode_mask(reader, n, eff_shape)?
    } else {
        make_bool_vec(n, true)
    };
    let mut all_canon = true;
    let mut nan_payloads: Vec<u64> = Vec::new();
    proof { assert(nan_payloads@ =~= Seq::empty()); }
    if dt.is_float() && has_nodata && matches!(nodata, NodataValue::FloatNaN) {
        if let Some(fdt) = dt.to_base_dtype() {
            all_canon = reader.read_bit()?;
            if !all_canon {
                let n_nan = count_bool_exec(valid.as_slice(), false);
                nan_payloads = read_nan_payloads_rev0(reader, fdt, n_nan)?;
            }
        }
    }
    let k_m2 = read_unsigned_subexp(reader, 3, 8)?;
    proof {
        lemma_pow2_eq_u64_shift(8);
        assert((1u64 << 8u32) == 256u64) by (bit_vector);
    }
    let k_sym: usize = (k_m2 as usize) + 2;
    if k_sym < 2 || k_sym > MAX_TILE_PALETTE_REV0 {
        return Err(LpcodecError::InvalidHeader("palette size out of 2..=256 range"));
    }
    let uses_chunk_dict = if chunk_dict.is_some() {
        reader.read_bit()?
    } else {
        false
    };
    let w = dt.bit_width();
    let wm = dt.width_mask();
    let pal: Vec<u64> = if uses_chunk_dict {
        let cd = match chunk_dict {
            Some(c) => c,
            None => return Err(LpcodecError::InvalidHeader("missing ChunkCategoricalDict")),
        };
        let idxs = read_ordered_dict_subset(reader, k_sym, cd.symbols.len())?;
        gather_dict_pal_exec(cd.symbols.as_slice(), idxs.as_slice(), wm)
    } else {
        read_raw_pal_exec(reader, w, wm, k_sym)?
    };
    let sym_idx = decode_nd_index_grid(reader, n, valid.as_slice(), k_sym, eff_shape)?;
    let default_nd = default_nodata_bits_rev0(dt, nodata);
    assemble_palette_out_exec(
        valid.as_slice(),
        sym_idx.as_slice(),
        pal.as_slice(),
        all_canon,
        nan_payloads.as_slice(),
        default_nd,
        wm,
        n,
    )
}

#[verifier::opaque]
pub open spec fn has_any_some_loop_spec(co: Seq<Option<u64>>, i: nat) -> bool {
    exists|k: int| (i as int) <= k < co.len() && (#[trigger] co[k]).is_some()
}

fn derive_cont_valid_exec(
    nodata_valid: &[bool],
    cat_overlay: &[Option<u64>],
) -> (res: (bool, Vec<bool>))
    requires
        nodata_valid@.len() == cat_overlay@.len(),
    ensures
        res.0 == has_any_some_loop_spec(cat_overlay@, 0),
        res.1@ == Seq::new(nodata_valid@.len(), |i: int| nodata_valid@[i] && cat_overlay@[i].is_none()),
{
    let n = nodata_valid.len();
    let ghost init_h = has_any_some_loop_spec(cat_overlay@, 0);
    let mut has_any_cat = false;
    let mut cv: Vec<bool> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == nodata_valid@.len(),
            cat_overlay@.len() == n,
            cv@.len() == i,
            forall|k: int| 0 <= k < i ==> #[trigger] cv@[k] == (nodata_valid@[k] && cat_overlay@[k].is_none()),
            init_h == (has_any_cat || has_any_some_loop_spec(cat_overlay@, i as nat)),
            init_h == has_any_some_loop_spec(cat_overlay@, 0),
        decreases n - i,
    {
        let ghost pre_h = has_any_cat;
        let co_i = cat_overlay[i];
        if co_i.is_some() {
            has_any_cat = true;
            cv.push(false);
        } else {
            cv.push(nodata_valid[i]);
        }
        proof {
            assert(has_any_some_loop_spec(cat_overlay@, i as nat)
                == (co_i.is_some() || has_any_some_loop_spec(cat_overlay@, (i + 1) as nat))) by {
                reveal(has_any_some_loop_spec);
            };
            assert((pre_h || has_any_some_loop_spec(cat_overlay@, i as nat))
                == (has_any_cat || has_any_some_loop_spec(cat_overlay@, (i + 1) as nat)));
        }
        i += 1;
    }
    proof {
        assert(!has_any_some_loop_spec(cat_overlay@, n as nat)) by { reveal(has_any_some_loop_spec); };
        assert(cv@ =~= Seq::new(nodata_valid@.len(), |k: int| nodata_valid@[k] && cat_overlay@[k].is_none()));
    }
    (has_any_cat, cv)
}

#[verifier::opaque]
pub open spec fn fg_subset_cont_loop_spec(fg: Seq<bool>, cont: Seq<bool>, i: nat) -> bool
    decreases fg.len() - i,
{
    if i >= fg.len() {
        true
    } else if fg[i as int] && !cont[i as int] {
        false
    } else {
        fg_subset_cont_loop_spec(fg, cont, i + 1)
    }
}

fn check_fg_subset_cont_exec(fg: &[bool], cont: &[bool]) -> (res: Result<(), LpcodecError>)
    requires
        fg@.len() == cont@.len(),
    ensures
        res.is_ok() <==> fg_subset_cont_loop_spec(fg@, cont@, 0),
{
    let n = fg.len();
    let ghost init_ok = fg_subset_cont_loop_spec(fg@, cont@, 0);
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == fg@.len(),
            cont@.len() == n,
            init_ok == fg_subset_cont_loop_spec(fg@, cont@, i as nat),
            init_ok == fg_subset_cont_loop_spec(fg@, cont@, 0),
        decreases n - i,
    {
        if fg[i] && !cont[i] {
            proof {
                assert(!fg_subset_cont_loop_spec(fg@, cont@, i as nat)) by {
                    reveal(fg_subset_cont_loop_spec);
                };
            }
            return Err(LpcodecError::InvalidHeader(
                "foreground mask set on nodata or categorical element",
            ));
        }
        proof {
            assert(fg_subset_cont_loop_spec(fg@, cont@, i as nat)
                == fg_subset_cont_loop_spec(fg@, cont@, (i + 1) as nat)) by {
                reveal(fg_subset_cont_loop_spec);
            };
        }
        i += 1;
    }
    proof {
        assert(fg_subset_cont_loop_spec(fg@, cont@, n as nat)) by {
            reveal(fg_subset_cont_loop_spec);
        };
    }
    Ok(())
}

#[verifier::opaque]
pub open spec fn read_ulp_errs_loop_spec(
    bb: Seq<nat>,
    pos: int,
    valid: Seq<bool>,
    k_ulp: u32,
    fw: u32,
    i: nat,
    n: usize,
    acc: Seq<i64>,
) -> Option<(Seq<i64>, int)>
    decreases (n as nat) - i,
{
    if i >= n as nat {
        Some((acc, pos))
    } else if valid[i as int] {
        match decode_signed_subexp_spec(bb, pos, k_ulp, fw) {
            None => None,
            Some((ue, p1)) => read_ulp_errs_loop_spec(bb, p1, valid, k_ulp, fw, i + 1, n, acc.push(ue)),
        }
    } else {
        read_ulp_errs_loop_spec(bb, pos, valid, k_ulp, fw, i + 1, n, acc.push(0i64))
    }
}

#[verifier::opaque]
pub open spec fn read_ulp_errs_spec(
    bb: Seq<nat>,
    pos: int,
    valid: Seq<bool>,
    k_ulp: u32,
    fw: u32,
    n: usize,
) -> Option<(Seq<i64>, int)> {
    read_ulp_errs_loop_spec(bb, pos, valid, k_ulp, fw, 0, n, Seq::empty())
}

fn read_ulp_errs_exec(
    reader: &mut BitReader<'_>,
    valid: &[bool],
    k_ulp: u32,
    fw: u32,
    n: usize,
) -> (res: Result<Vec<i64>, LpcodecError>)
    requires
        old(reader).wf(),
        valid@.len() == n,
        1 <= fw <= 64,
        k_ulp < fw,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(v) => {
                v@.len() == n
                && read_ulp_errs_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    valid@,
                    k_ulp,
                    fw,
                    n,
                ) == Some((v@, final(reader).pos() as int))
            }
            Err(_) => {
                read_ulp_errs_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    valid@,
                    k_ulp,
                    fw,
                    n,
                ).is_none()
            }
        },
{
    proof { reveal(read_ulp_errs_spec); }
    let ghost bb = bytes_bits(old(reader).data_spec());
    let ghost p0 = old(reader).pos() as int;
    let mut uvec: Vec<i64> = Vec::with_capacity(n);
    proof { assert(uvec@ =~= Seq::empty()); }
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            p0 == old(reader).pos() as int,
            valid@.len() == n,
            1 <= fw <= 64,
            k_ulp < fw,
            uvec@.len() == i,
            read_ulp_errs_spec(bb, p0, valid@, k_ulp, fw, n)
                == read_ulp_errs_loop_spec(bb, reader.pos() as int, valid@, k_ulp, fw, i as nat, n, uvec@),
        decreases n - i,
    {
        proof { reveal(read_ulp_errs_loop_spec); }
        let ghost pre_u = uvec@;
        let v: i64 = if valid[i] {
            read_signed_subexp(reader, k_ulp, fw)?
        } else {
            0i64
        };
        uvec.push(v);
        proof { assert(uvec@ =~= pre_u.push(v)); }
        i += 1;
    }
    proof { reveal(read_ulp_errs_loop_spec); }
    Ok(uvec)
}

#[verifier::opaque]
pub open spec fn expand_compact_signs_loop_spec(
    valid: Seq<bool>,
    compact_signs: Seq<bool>,
    j: nat,
    si: usize,
    n: usize,
    acc: Seq<bool>,
) -> Option<Seq<bool>>
    decreases (n as nat) - j,
{
    if j >= n as nat {
        Some(acc)
    } else if valid[j as int] {
        if (si as int) >= compact_signs.len() {
            None
        } else {
            expand_compact_signs_loop_spec(
                valid,
                compact_signs,
                j + 1,
                (si + 1) as usize,
                n,
                acc.push(compact_signs[si as int]),
            )
        }
    } else {
        expand_compact_signs_loop_spec(valid, compact_signs, j + 1, si, n, acc.push(false))
    }
}

fn expand_compact_signs_exec(
    valid: &[bool],
    compact_signs: &[bool],
    n: usize,
) -> (res: Result<Vec<bool>, LpcodecError>)
    requires
        valid@.len() == n,
    ensures
        match res {
            Ok(v) => {
                v@.len() == n
                && expand_compact_signs_loop_spec(valid@, compact_signs@, 0, 0, n, Seq::empty())
                    == Some(v@)
            }
            Err(_) => {
                expand_compact_signs_loop_spec(valid@, compact_signs@, 0, 0, n, Seq::empty()).is_none()
            }
        },
{
    let ghost init_e = expand_compact_signs_loop_spec(valid@, compact_signs@, 0, 0, n, Seq::empty());
    let mut exp_s: Vec<bool> = Vec::with_capacity(n);
    proof { assert(exp_s@ =~= Seq::empty()); }
    let mut si: usize = 0;
    let mut j: usize = 0;
    while j < n
        invariant
            0 <= j <= n,
            si <= j,
            valid@.len() == n,
            exp_s@.len() == j,
            init_e == expand_compact_signs_loop_spec(valid@, compact_signs@, j as nat, si, n, exp_s@),
            init_e == expand_compact_signs_loop_spec(valid@, compact_signs@, 0, 0, n, Seq::empty()),
        decreases n - j,
    {
        let ghost pre_e = exp_s@;
        let ghost pre_si = si;
        let b: bool = if valid[j] {
            if si >= compact_signs.len() {
                proof {
                    assert(expand_compact_signs_loop_spec(
                        valid@, compact_signs@, j as nat, pre_si, n, pre_e,
                    ).is_none()) by { reveal(expand_compact_signs_loop_spec); };
                }
                return Err(LpcodecError::TruncatedInput);
            }
            let sb = compact_signs[si];
            si += 1;
            sb
        } else {
            false
        };
        exp_s.push(b);
        proof {
            assert(exp_s@ =~= pre_e.push(b));
            assert(expand_compact_signs_loop_spec(
                valid@, compact_signs@, j as nat, pre_si, n, pre_e,
            ) == expand_compact_signs_loop_spec(
                valid@, compact_signs@, (j + 1) as nat, si, n, exp_s@,
            )) by { reveal(expand_compact_signs_loop_spec); };
        }
        j += 1;
    }
    proof {
        assert(expand_compact_signs_loop_spec(
            valid@, compact_signs@, n as nat, si, n, exp_s@,
        ) == Some(exp_s@)) by { reveal(expand_compact_signs_loop_spec); };
    }
    Ok(exp_s)
}

#[verifier::opaque]
pub open spec fn float_inverse_seq_rev0_spec(
    mapped: Seq<i64>,
    valid: Seq<bool>,
    dtype: Dtype,
    nodata: NodataValue,
    meta: FloatTransformMeta,
    nan_payloads: Seq<u64>,
    ulp_errs: Seq<i64>,
    float_signs: Seq<bool>,
) -> Option<Seq<u64>> {
    if forall|i: int| #![trigger float_inverse_at_spec(mapped, valid, dtype, nodata, meta, nan_payloads, ulp_errs, float_signs, i)]
        0 <= i < mapped.len() ==>
            float_inverse_at_spec(
                mapped,
                valid,
                dtype,
                nodata,
                meta,
                nan_payloads,
                ulp_errs,
                float_signs,
                i,
            ).is_some()
    {
        Some(Seq::new(mapped.len(), |i: int| {
            float_inverse_at_spec(
                mapped,
                valid,
                dtype,
                nodata,
                meta,
                nan_payloads,
                ulp_errs,
                float_signs,
                i,
            ).unwrap()
        }))
    } else {
        None
    }
}

fn float_inverse_seq_rev0_exec(
    mapped: &[i64],
    valid: &[bool],
    dtype: Dtype,
    meta: FloatTransformMeta,
    ulp_errs: &[i64],
    float_signs: &[bool],
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        dtype.is_float_spec(),
        meta.wf(dtype),
        valid@.len() == mapped@.len(),
    ensures
        match res {
            Ok(out) => {
                out@.len() == mapped@.len()
                && float_inverse_seq_rev0_spec(
                    mapped@,
                    valid@,
                    dtype,
                    NodataValue::None,
                    meta,
                    Seq::empty(),
                    ulp_errs@,
                    float_signs@,
                ) == Some(out@)
            }
            Err(_) => {
                float_inverse_seq_rev0_spec(
                    mapped@,
                    valid@,
                    dtype,
                    NodataValue::None,
                    meta,
                    Seq::empty(),
                    ulp_errs@,
                    float_signs@,
                ).is_none()
            }
        },
{
    proof { reveal(float_inverse_seq_rev0_spec); }
    let empty_nans: [u64; 0] = [];
    proof { assert(empty_nans@ =~= Seq::<u64>::empty()); }
    let res = float_inverse(
        mapped,
        valid,
        dtype,
        NodataValue::None,
        meta,
        &empty_nans,
        ulp_errs,
        float_signs,
    );
    proof {
        if let Ok(ref out) = res {
            assert forall|i: int|
                #![trigger float_inverse_at_spec(mapped@, valid@, dtype, NodataValue::None, meta, Seq::empty(), ulp_errs@, float_signs@, i)]
                0 <= i < mapped@.len()
            implies float_inverse_at_spec(
                mapped@, valid@, dtype, NodataValue::None, meta, Seq::empty(), ulp_errs@, float_signs@, i,
            ).is_some() by {
                let _ = out@[i];
                assert(empty_nans@ == Seq::<u64>::empty());
                assert(float_inverse_at_spec(
                    mapped@, valid@, dtype, NodataValue::None, meta, empty_nans@, ulp_errs@, float_signs@, i,
                ) == Some(out@[i]));
            };
            assert forall|i: int| #![trigger out@[i]] 0 <= i < mapped@.len() implies
                out@[i] == float_inverse_at_spec(
                    mapped@, valid@, dtype, NodataValue::None, meta, Seq::empty(), ulp_errs@, float_signs@, i,
                ).unwrap()
            by {
                assert(empty_nans@ == Seq::<u64>::empty());
                assert(float_inverse_at_spec(
                    mapped@, valid@, dtype, NodataValue::None, meta, empty_nans@, ulp_errs@, float_signs@, i,
                ) == Some(out@[i]));
            };
            assert(out@ =~= Seq::new(mapped@.len(), |i: int| {
                float_inverse_at_spec(
                    mapped@, valid@, dtype, NodataValue::None, meta, Seq::empty(), ulp_errs@, float_signs@, i,
                ).unwrap()
            }));
        } else {
            assert(empty_nans@ == Seq::<u64>::empty());
            let bad_i = choose|i: int| 0 <= i < mapped@.len()
                && float_inverse_at_spec(
                    mapped@, valid@, dtype, NodataValue::None, meta, empty_nans@, ulp_errs@, float_signs@, i,
                ).is_none();
            assert(0 <= bad_i < mapped@.len() && !float_inverse_at_spec(
                mapped@, valid@, dtype, NodataValue::None, meta, Seq::empty(), ulp_errs@, float_signs@, bad_i,
            ).is_some());
        }
    }
    res
}

#[verifier::opaque]
pub open spec fn assemble_lossless_float_loop_spec(
    nodata_valid: Seq<bool>,
    is_float_nan_noncanon: bool,
    nan_payloads: Seq<u64>,
    cat_overlay: Seq<Option<u64>>,
    valid: Seq<bool>,
    bg_or_nd: u64,
    fg_raw: Seq<u64>,
    default_nd: u64,
    wm: u64,
    i: nat,
    nan_i: usize,
    n: usize,
    acc: Seq<u64>,
) -> Option<Seq<u64>>
    decreases (n as nat) - i,
{
    if i >= n as nat {
        Some(acc)
    } else if !nodata_valid[i as int] {
        if is_float_nan_noncanon {
            if (nan_i as int) >= nan_payloads.len() {
                None
            } else {
                assemble_lossless_float_loop_spec(
                    nodata_valid,
                    is_float_nan_noncanon,
                    nan_payloads,
                    cat_overlay,
                    valid,
                    bg_or_nd,
                    fg_raw,
                    default_nd,
                    wm,
                    i + 1,
                    (nan_i + 1) as usize,
                    n,
                    acc.push(nan_payloads[nan_i as int] & wm),
                )
            }
        } else {
            assemble_lossless_float_loop_spec(
                nodata_valid,
                is_float_nan_noncanon,
                nan_payloads,
                cat_overlay,
                valid,
                bg_or_nd,
                fg_raw,
                default_nd,
                wm,
                i + 1,
                nan_i,
                n,
                acc.push(default_nd & wm),
            )
        }
    } else {
        let v_raw: u64 = match cat_overlay[i as int] {
            Some(cr) => cr & wm,
            None => {
                if !valid[i as int] {
                    bg_or_nd & wm
                } else {
                    fg_raw[i as int] & wm
                }
            }
        };
        assemble_lossless_float_loop_spec(
            nodata_valid,
            is_float_nan_noncanon,
            nan_payloads,
            cat_overlay,
            valid,
            bg_or_nd,
            fg_raw,
            default_nd,
            wm,
            i + 1,
            nan_i,
            n,
            acc.push(v_raw),
        )
    }
}

fn assemble_lossless_float_out_exec(
    nodata_valid: &[bool],
    is_float_nan_noncanon: bool,
    nan_payloads: &[u64],
    cat_overlay: Option<&[Option<u64>]>,
    valid: &[bool],
    bg_or_nd: u64,
    fg_raw: Vec<u64>,
    default_nd: u64,
    wm: u64,
    n: usize,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        nodata_valid@.len() == n,
        match cat_overlay {
            Some(co) => co@.len() == n,
            None => true,
        },
        valid@.len() == n,
        fg_raw@.len() == n,
    ensures
        match res {
            Ok(out) => {
                out@.len() == n
                && (forall|k: int| 0 <= k < n ==> (#[trigger] out@[k] & wm) == out@[k])
                && assemble_lossless_float_loop_spec(
                    nodata_valid@,
                    is_float_nan_noncanon,
                    nan_payloads@,
                    match cat_overlay {
                        Some(co) => co@,
                        None => Seq::new(n as nat, |_k: int| None::<u64>),
                    },
                    valid@,
                    bg_or_nd,
                    fg_raw@,
                    default_nd,
                    wm,
                    0,
                    0,
                    n,
                    Seq::empty(),
                ) == Some(out@)
            }
            Err(_) => {
                assemble_lossless_float_loop_spec(
                    nodata_valid@,
                    is_float_nan_noncanon,
                    nan_payloads@,
                    match cat_overlay {
                        Some(co) => co@,
                        None => Seq::new(n as nat, |_k: int| None::<u64>),
                    },
                    valid@,
                    bg_or_nd,
                    fg_raw@,
                    default_nd,
                    wm,
                    0,
                    0,
                    n,
                    Seq::empty(),
                ).is_none()
            }
        },
{
    let ghost orig_fg: Seq<u64> = fg_raw@;
    let mut buf: Vec<u64> = fg_raw;
    let ghost co_seq: Seq<Option<u64>> = match cat_overlay {
        Some(co) => co@,
        None => Seq::new(n as nat, |_k: int| None::<u64>),
    };
    let ghost init_a = assemble_lossless_float_loop_spec(
        nodata_valid@,
        is_float_nan_noncanon,
        nan_payloads@,
        co_seq,
        valid@,
        bg_or_nd,
        orig_fg,
        default_nd,
        wm,
        0,
        0,
        n,
        Seq::empty(),
    );
    proof { assert(buf@.subrange(0, 0) =~= Seq::empty()); }
    let mut nan_i: usize = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            nan_i <= i,
            nodata_valid@.len() == n,
            match cat_overlay {
                Some(co) => co@.len() == n && co_seq == co@,
                None => co_seq == Seq::new(n as nat, |_k: int| None::<u64>),
            },
            valid@.len() == n,
            orig_fg == fg_raw@,
            orig_fg.len() == n,
            buf@.len() == n,
            forall|k: int| i <= k < n ==> buf@[k] == orig_fg[k],
            forall|k: int| 0 <= k < i ==> (#[trigger] buf@[k] & wm) == buf@[k],
            init_a
                == assemble_lossless_float_loop_spec(
                    nodata_valid@,
                    is_float_nan_noncanon,
                    nan_payloads@,
                    co_seq,
                    valid@,
                    bg_or_nd,
                    orig_fg,
                    default_nd,
                    wm,
                    i as nat,
                    nan_i,
                    n,
                    buf@.subrange(0, i as int),
                ),
            init_a
                == assemble_lossless_float_loop_spec(
                    nodata_valid@,
                    is_float_nan_noncanon,
                    nan_payloads@,
                    co_seq,
                    valid@,
                    bg_or_nd,
                    orig_fg,
                    default_nd,
                    wm,
                    0,
                    0,
                    n,
                    Seq::empty(),
                ),
        decreases n - i,
    {
        let ghost pre_o = buf@.subrange(0, i as int);
        let ghost pre_ni = nan_i;
        let v_raw: u64 = if !nodata_valid[i] {
            if is_float_nan_noncanon {
                if nan_i >= nan_payloads.len() {
                    proof {
                        assert(assemble_lossless_float_loop_spec(
                            nodata_valid@, is_float_nan_noncanon, nan_payloads@, co_seq,
                            valid@, bg_or_nd, orig_fg, default_nd, wm, i as nat, pre_ni, n, pre_o,
                        ).is_none()) by { reveal(assemble_lossless_float_loop_spec); };
                    }
                    return Err(LpcodecError::TruncatedInput);
                }
                let np = nan_payloads[nan_i] & wm;
                nan_i += 1;
                np
            } else {
                default_nd & wm
            }
        } else {
            let co_i: Option<u64> = match cat_overlay {
                Some(co) => co[i],
                None => None,
            };
            match co_i {
                Some(cr) => cr & wm,
                None => {
                    if !valid[i] {
                        bg_or_nd & wm
                    } else {
                        buf[i] & wm
                    }
                }
            }
        };
        proof { assert((v_raw & wm) == v_raw) by (bit_vector) requires exists|x: u64| v_raw == (x & wm); }
        buf.set(i, v_raw);
        proof {
            assert(buf@.subrange(0, (i + 1) as int) =~= pre_o.push(v_raw));
            assert(assemble_lossless_float_loop_spec(
                nodata_valid@, is_float_nan_noncanon, nan_payloads@, co_seq,
                valid@, bg_or_nd, orig_fg, default_nd, wm, i as nat, pre_ni, n, pre_o,
            ) == assemble_lossless_float_loop_spec(
                nodata_valid@, is_float_nan_noncanon, nan_payloads@, co_seq,
                valid@, bg_or_nd, orig_fg, default_nd, wm, (i + 1) as nat, nan_i, n,
                buf@.subrange(0, (i + 1) as int),
            )) by { reveal(assemble_lossless_float_loop_spec); };
        }
        i += 1;
    }
    proof {
        assert(buf@.subrange(0, n as int) =~= buf@);
        assert(assemble_lossless_float_loop_spec(
            nodata_valid@, is_float_nan_noncanon, nan_payloads@, co_seq,
            valid@, bg_or_nd, orig_fg, default_nd, wm, n as nat, nan_i, n, buf@,
        ) == Some(buf@)) by { reveal(assemble_lossless_float_loop_spec); };
    }
    Ok(buf)
}

fn assemble_lossless_int_out_exec(
    dt: Rev0Dtype,
    nodata_valid: &[bool],
    cat_overlay: Option<&[Option<u64>]>,
    valid: &[bool],
    bg_or_nd: u64,
    recon_vals: &[i64],
    default_nd: u64,
    wm: u64,
    n: usize,
) -> (out: Vec<u64>)
    requires
        dt.is_canonical_spec(),
        !dt.is_float_spec(),
        wm == dt.width_mask_spec(),
        nodata_valid@.len() == n,
        match cat_overlay {
            Some(co) => co@.len() == n,
            None => true,
        },
        valid@.len() == n,
        recon_vals@.len() == n,
    ensures
        out@.len() == n,
        forall|k: int| 0 <= k < n ==> (#[trigger] out@[k] & wm) == out@[k],
        out@ == Seq::new(n as nat, |i: int| {
            let co_i: Option<u64> = match cat_overlay {
                Some(co) => co@[i],
                None => None,
            };
            if !nodata_valid@[i] {
                default_nd & wm
            } else {
                match co_i {
                    Some(cr) => cr & wm,
                    None => {
                        if !valid@[i] {
                            bg_or_nd & wm
                        } else {
                            int_signed_to_raw_rev0_spec(dt, recon_vals@[i])
                        }
                    }
                }
            }
        }),
{
    let mut out: Vec<u64> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            dt.is_canonical_spec(),
            !dt.is_float_spec(),
            wm == dt.width_mask_spec(),
            nodata_valid@.len() == n,
            match cat_overlay {
                Some(co) => co@.len() == n,
                None => true,
            },
            valid@.len() == n,
            recon_vals@.len() == n,
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] out@[k] & wm) == out@[k],
            forall|k: int| 0 <= k < i ==> #[trigger] out@[k] == ({
                let co_k: Option<u64> = match cat_overlay {
                    Some(co) => co@[k],
                    None => None,
                };
                if !nodata_valid@[k] {
                    default_nd & wm
                } else {
                    match co_k {
                        Some(cr) => cr & wm,
                        None => {
                            if !valid@[k] {
                                bg_or_nd & wm
                            } else {
                                int_signed_to_raw_rev0_spec(dt, recon_vals@[k])
                            }
                        }
                    }
                }
            }),
        decreases n - i,
    {
        let v_raw: u64 = if !nodata_valid[i] {
            let v = default_nd & wm;
            proof { assert(((default_nd & wm) & wm) == (default_nd & wm)) by (bit_vector); }
            v
        } else {
            let co_i: Option<u64> = match cat_overlay {
                Some(co) => co[i],
                None => None,
            };
            match co_i {
                Some(cr) => {
                    let v = cr & wm;
                    proof { assert(((cr & wm) & wm) == (cr & wm)) by (bit_vector); }
                    v
                }
                None => {
                    if !valid[i] {
                        let v = bg_or_nd & wm;
                        proof { assert(((bg_or_nd & wm) & wm) == (bg_or_nd & wm)) by (bit_vector); }
                        v
                    } else {
                        int_signed_to_raw_rev0(dt, recon_vals[i])
                    }
                }
            }
        };
        out.push(v_raw);
        i += 1;
    }
    proof {
        assert(out@ =~= Seq::new(n as nat, |k: int| {
            let co_k: Option<u64> = match cat_overlay {
                Some(co) => co@[k],
                None => None,
            };
            if !nodata_valid@[k] {
                default_nd & wm
            } else {
                match co_k {
                    Some(cr) => cr & wm,
                    None => {
                        if !valid@[k] {
                            bg_or_nd & wm
                        } else {
                            int_signed_to_raw_rev0_spec(dt, recon_vals@[k])
                        }
                    }
                }
            }
        }));
    }
    out
}

fn make_none_u64_vec_rev0(n: usize) -> (v: Vec<Option<u64>>)
    ensures
        v@ == Seq::new(n as nat, |_i: int| None::<u64>),
{
    let mut v: Vec<Option<u64>> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            v@.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] v@[k]).is_none(),
        decreases n - i,
    {
        v.push(None);
        i += 1;
    }
    proof { assert(v@ =~= Seq::new(n as nat, |_i: int| None::<u64>)); }
    v
}

pub struct LosslessFloatHdrSpec {
    pub orig_eff_width: u32,
    pub float_meta_opt: Option<(Dtype, FloatTransformMeta)>,
    pub nan_payloads: Seq<u64>,
    pub ulp_errs: Seq<i64>,
    pub float_signs: Seq<bool>,
}

struct LosslessFloatHdrRev0 {
    orig_eff_width: u32,
    float_meta_opt: Option<(Dtype, FloatTransformMeta)>,
    nan_payloads: Vec<u64>,
    ulp_errs: Vec<i64>,
    float_signs: Vec<bool>,
}

impl LosslessFloatHdrRev0 {
    spec fn spec_view(&self) -> LosslessFloatHdrSpec {
        LosslessFloatHdrSpec {
            orig_eff_width: self.orig_eff_width,
            float_meta_opt: self.float_meta_opt,
            nan_payloads: self.nan_payloads@,
            ulp_errs: self.ulp_errs@,
            float_signs: self.float_signs@,
        }
    }

    spec fn wf(&self, dt: Rev0Dtype) -> bool {
        1 <= self.orig_eff_width <= 64
            && match self.float_meta_opt {
                Some((fdt, fm)) => {
                    dt.is_float_spec()
                    && fdt.is_float_spec()
                    && fm.wf(fdt)
                    && self.orig_eff_width == fm.eff_width
                }
                None => !dt.is_float_spec() && self.orig_eff_width == dt.bit_width_spec(),
            }
    }
}

#[verifier::opaque]
pub open spec fn decode_lossless_float_hdr_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    eff_shape: Seq<usize>,
    dt: Rev0Dtype,
    has_nodata: bool,
    nodata: NodataValue,
    nodata_valid: Seq<bool>,
    valid: Seq<bool>,
) -> Option<(LosslessFloatHdrSpec, int)> {
    let w = dt.bit_width_spec();
    if !dt.is_float_spec() {
        Some((
            LosslessFloatHdrSpec {
                orig_eff_width: w,
                float_meta_opt: None,
                nan_payloads: Seq::empty(),
                ulp_errs: Seq::empty(),
                float_signs: Seq::empty(),
            },
            pos,
        ))
    } else {
        match dt.to_base_dtype_spec() {
            None => None,
            Some(fdt) => {
                let has_nan_nd = has_nodata && matches!(nodata, NodataValue::FloatNaN);
                match decode_float_transform_meta_rev0_spec(bb, pos, fdt, has_nan_nd) {
                    None => None,
                    Some((fmeta, p5)) => {
                        let np_opt: Option<(Seq<u64>, int)> =
                            if has_nan_nd && !fmeta.all_nans_canonical {
                                let n_inv = count_bool_loop_spec(nodata_valid, false, 0, 0);
                                decode_nan_payloads_rev0_spec(bb, p5, fdt, n_inv)
                            } else {
                                Some((Seq::empty(), p5))
                            };
                        match np_opt {
                            None => None,
                            Some((nan_p, p6)) => {
                                let ulp_opt: Option<(Seq<i64>, int)> =
                                    if fmeta.is_decimal_scale && !fmeta.all_ulp_zero {
                                        let fw = fdt.bit_width_spec();
                                        let kh = k_header_bits_spec(fw, 0);
                                        let ku_opt: Option<(u32, int)> = if kh > 0 {
                                            if p6 < 0 || p6 + (kh as int) > bb.len() {
                                                None
                                            } else {
                                                Some((
                                                    wbits(bb, p6, kh as nat) as u32,
                                                    p6 + (kh as int),
                                                ))
                                            }
                                        } else {
                                            Some((0u32, p6))
                                        };
                                        match ku_opt {
                                            None => None,
                                            Some((k_ulp, p7)) => {
                                                if k_ulp >= fw {
                                                    None
                                                } else {
                                                    read_ulp_errs_spec(bb, p7, valid, k_ulp, fw, n)
                                                }
                                            }
                                        }
                                    } else {
                                        Some((Seq::empty(), p6))
                                    };
                                match ulp_opt {
                                    None => None,
                                    Some((ulp_e, p7)) => {
                                        let fs_opt: Option<(Seq<bool>, int)> = if fmeta.is_sign_mag {
                                            let n_fg = count_bool_loop_spec(valid, true, 0, 0);
                                            if n_fg == n {
                                                decode_mask_spec(bb, p7, n as nat, eff_shape)
                                            } else if n_fg > 0 {
                                                match decode_mask_spec(
                                                    bb,
                                                    p7,
                                                    n_fg as nat,
                                                    seq![n_fg],
                                                ) {
                                                    None => None,
                                                    Some((cs, p8)) => match expand_compact_signs_loop_spec(
                                                        valid,
                                                        cs,
                                                        0,
                                                        0,
                                                        n,
                                                        Seq::empty(),
                                                    ) {
                                                        Some(es) => Some((es, p8)),
                                                        None => None,
                                                    },
                                                }
                                            } else {
                                                Some((Seq::new(n as nat, |_i: int| false), p7))
                                            }
                                        } else {
                                            Some((Seq::empty(), p7))
                                        };
                                        match fs_opt {
                                            None => None,
                                            Some((f_signs, p8)) => Some((
                                                LosslessFloatHdrSpec {
                                                    orig_eff_width: fmeta.eff_width,
                                                    float_meta_opt: Some((fdt, fmeta)),
                                                    nan_payloads: nan_p,
                                                    ulp_errs: ulp_e,
                                                    float_signs: f_signs,
                                                },
                                                p8,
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
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(60))]
fn read_lossless_float_hdr_rev0_exec(
    reader: &mut BitReader<'_>,
    n: usize,
    eff_shape: &[usize],
    dt: Rev0Dtype,
    has_nodata: bool,
    nodata: NodataValue,
    nodata_valid: &[bool],
    valid: &[bool],
) -> (res: Result<LosslessFloatHdrRev0, LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        nodata_valid@.len() == n,
        valid@.len() == n,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(fh) => {
                fh.wf(dt)
                && decode_lossless_float_hdr_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    dt,
                    has_nodata,
                    nodata,
                    nodata_valid@,
                    valid@,
                ) == Some((fh.spec_view(), final(reader).pos() as int))
            }
            Err(_) => {
                decode_lossless_float_hdr_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    dt,
                    has_nodata,
                    nodata,
                    nodata_valid@,
                    valid@,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_lossless_float_hdr_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let ghost bb = bytes_bits(old(reader).data_spec());
    let w = dt.bit_width();
    if !dt.is_float() {
        let nan_payloads: Vec<u64> = Vec::new();
        let ulp_errs: Vec<i64> = Vec::new();
        let float_signs: Vec<bool> = Vec::new();
        proof {
            assert(nan_payloads@ =~= Seq::empty());
            assert(ulp_errs@ =~= Seq::empty());
            assert(float_signs@ =~= Seq::empty());
        }
        return Ok(LosslessFloatHdrRev0 {
            orig_eff_width: w,
            float_meta_opt: None,
            nan_payloads,
            ulp_errs,
            float_signs,
        });
    }
    let fdt = match dt.to_base_dtype() {
        Some(f) => f,
        None => return Err(LpcodecError::UnsupportedDtype),
    };
    let has_nan_nd = has_nodata && matches!(nodata, NodataValue::FloatNaN);
    let fmeta = read_float_transform_meta_rev0(reader, fdt, has_nan_nd)?;
    let nan_payloads: Vec<u64> = if has_nan_nd && !fmeta.all_nans_canonical {
        let n_inv = count_bool_exec(nodata_valid, false);
        read_nan_payloads_rev0(reader, fdt, n_inv)?
    } else {
        let v: Vec<u64> = Vec::new();
        proof { assert(v@ =~= Seq::empty()); }
        v
    };
    let ulp_errs: Vec<i64> = if fmeta.is_decimal_scale && !fmeta.all_ulp_zero {
        let fw = fdt.bit_width();
        let kh = k_header_bits(fw, 0);
        let k_ulp: u32 = if kh > 0 {
            let ghost p_ku = reader.pos() as int;
            let ku64 = reader.read_bits(kh)?;
            proof {
                lemma_wbits_bound(bb, p_ku, kh as nat);
                lemma_pow2_eq_u64_shift(kh);
                assert(1u32 <= kh && kh <= 6u32 && ku64 < (1u64 << kh) ==> ku64 < 64u64)
                    by (bit_vector);
            }
            ku64 as u32
        } else {
            0u32
        };
        if k_ulp >= fw {
            return Err(LpcodecError::InvalidHeader("ulp k out of range"));
        }
        read_ulp_errs_exec(reader, valid, k_ulp, fw, n)?
    } else {
        let v: Vec<i64> = Vec::new();
        proof { assert(v@ =~= Seq::empty()); }
        v
    };
    let float_signs: Vec<bool> = if fmeta.is_sign_mag {
        let n_fg = count_bool_exec(valid, true);
        if n_fg == n {
            decode_mask(reader, n, eff_shape)?
        } else if n_fg > 0 {
            let mut s1: Vec<usize> = Vec::with_capacity(1);
            s1.push(n_fg);
            proof { assert(s1@ =~= seq![n_fg]); }
            let compact_signs = decode_mask(reader, n_fg, s1.as_slice())?;
            expand_compact_signs_exec(valid, compact_signs.as_slice(), n)?
        } else {
            make_bool_vec(n, false)
        }
    } else {
        let v: Vec<bool> = Vec::new();
        proof { assert(v@ =~= Seq::empty()); }
        v
    };
    Ok(LosslessFloatHdrRev0 {
        orig_eff_width: fmeta.eff_width,
        float_meta_opt: Some((fdt, fmeta)),
        nan_payloads,
        ulp_errs,
        float_signs,
    })
}

#[verifier::opaque]
pub open spec fn decode_lossless_int_gcd_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    is_float: bool,
    orig_eff_width: u32,
    chunk_int_mult: Option<u64>,
) -> Option<(Option<(i64, u64, u32)>, int)> {
    if is_float {
        Some((None, pos))
    } else if pos < 0 || pos + 1 > bb.len() {
        None
    } else if bb[pos] == 0 {
        Some((None, pos + 1))
    } else if pos + 1 + (orig_eff_width as int) > bb.len() {
        None
    } else {
        let base_raw = wbits(bb, pos + 1, orig_eff_width as nat) as u64;
        let base = sign_extend_spec(base_raw, orig_eff_width);
        match decode_unsigned_subexp_spec(bb, pos + 1 + (orig_eff_width as int), 3, 6) {
            None => None,
            Some((qw_m2, p6)) => {
                let qw: u32 = ((qw_m2 as nat) + 2) as u32;
                if qw > orig_eff_width || qw > 64 {
                    None
                } else {
                    let mult_opt: Option<(u64, int)> = match chunk_int_mult {
                        Some(cm) => {
                            if p6 < 0 || p6 + 1 > bb.len() {
                                None
                            } else if bb[p6] != 0 {
                                Some((cm, p6 + 1))
                            } else {
                                match decode_unsigned_subexp_spec(bb, p6 + 1, 4, 64) {
                                    None => None,
                                    Some((mo, p7)) => {
                                        let mn: nat = (mo as nat) + 2;
                                        if mn > u64::MAX as nat {
                                            None
                                        } else {
                                            Some((mn as u64, p7))
                                        }
                                    }
                                }
                            }
                        }
                        None => match decode_unsigned_subexp_spec(bb, p6, 4, 64) {
                            None => None,
                            Some((mo, p7)) => {
                                let mn: nat = (mo as nat) + 2;
                                if mn > u64::MAX as nat {
                                    None
                                } else {
                                    Some((mn as u64, p7))
                                }
                            }
                        },
                    };
                    match mult_opt {
                        None => None,
                        Some((mult, p7)) => Some((Some((base, mult, qw)), p7)),
                    }
                }
            }
        }
    }
}

fn read_lossless_int_gcd_rev0_exec(
    reader: &mut BitReader<'_>,
    is_float: bool,
    orig_eff_width: u32,
    chunk_int_mult: Option<u64>,
) -> (res: Result<Option<(i64, u64, u32)>, LpcodecError>)
    requires
        old(reader).wf(),
        1 <= orig_eff_width <= 64,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(gm) => {
                (match gm {
                    Some((_, _, qw)) => 2 <= qw <= orig_eff_width,
                    None => true,
                })
                && decode_lossless_int_gcd_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    is_float,
                    orig_eff_width,
                    chunk_int_mult,
                ) == Some((gm, final(reader).pos() as int))
            }
            Err(_) => {
                decode_lossless_int_gcd_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    is_float,
                    orig_eff_width,
                    chunk_int_mult,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_lossless_int_gcd_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    if is_float {
        return Ok(None);
    }
    let has_gcd = reader.read_bit()?;
    if !has_gcd {
        return Ok(None);
    }
    let base_raw = reader.read_bits(orig_eff_width)?;
    let base = sign_extend(base_raw, orig_eff_width);
    let qw_m2 = read_unsigned_subexp(reader, 3, 6)?;
    proof {
        lemma_pow2_eq_u64_shift(6);
        assert((1u64 << 6u32) == 64u64) by (bit_vector);
    }
    let q_width: u32 = (qw_m2 as u32) + 2;
    if q_width > orig_eff_width || q_width > 64 {
        return Err(LpcodecError::InvalidHeader("gcd q_width exceeds eff_width"));
    }
    let mult: u64 = match chunk_int_mult {
        Some(cm) => {
            if reader.read_bit()? {
                cm
            } else {
                let mo = read_unsigned_subexp(reader, 4, 64)?;
                match mo.checked_add(2) {
                    Some(v) => v,
                    None => return Err(LpcodecError::InvalidHeader("gcd multiplier overflow")),
                }
            }
        }
        None => {
            let mo = read_unsigned_subexp(reader, 4, 64)?;
            match mo.checked_add(2) {
                Some(v) => v,
                None => return Err(LpcodecError::InvalidHeader("gcd multiplier overflow")),
            }
        }
    };
    Ok(Some((base, mult, q_width)))
}

#[verifier::opaque]
pub open spec fn decode_lossless_lp_subchunk_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    eff_shape: Seq<usize>,
    dt: Rev0Dtype,
    nodata: NodataValue,
    cat_dict: Option<Rev0CategoricalDictView>,
    chunk_int_mult: Option<u64>,
) -> Option<(Seq<u64>, int)> {
    let hn_opt: Option<(bool, int)> = match nodata {
        NodataValue::None => Some((false, pos)),
        _ => {
            if pos < 0 || pos + 1 > bb.len() {
                None
            } else {
                Some((bb[pos] != 0, pos + 1))
            }
        }
    };
    match hn_opt {
        None => None,
        Some((has_nodata, p1)) => {
            let nv_opt: Option<(Seq<bool>, int)> = if has_nodata {
                decode_mask_spec(bb, p1, n as nat, eff_shape)
            } else {
                Some((Seq::new(n as nat, |_i: int| true), p1))
            };
            match nv_opt {
                None => None,
                Some((nodata_valid, p2)) => {
                    let co_opt: Option<(Seq<Option<u64>>, int)> = match cat_dict {
                        Some(cd) => {
                            if cd.is_semantic_protected {
                                if cd.symbols.len() == 0 || cd.symbols.len() > 4096 {
                                    None
                                } else {
                                    decode_semantic_cat_overlay_rev0_spec(
                                        bb,
                                        p2,
                                        n,
                                        nodata_valid,
                                        eff_shape,
                                        cd.symbols,
                                    )
                                }
                            } else {
                                Some((Seq::new(n as nat, |_i: int| None::<u64>), p2))
                            }
                        }
                        None => Some((Seq::new(n as nat, |_i: int| None::<u64>), p2)),
                    };
                    match co_opt {
                        None => None,
                        Some((cat_overlay, p3)) => {
                            let has_any_cat = has_any_some_loop_spec(cat_overlay, 0);
                            let cont_valid = Seq::new(n as nat, |i: int| {
                                nodata_valid[i] && cat_overlay[i].is_none()
                            });
                            let w = dt.bit_width_spec();
                            let wm = dt.width_mask_spec();
                            if p3 < 0 || p3 + 1 > bb.len() {
                                None
                            } else {
                                let has_bg = bb[p3] != 0;
                                let bg_opt: Option<(Option<u64>, Seq<bool>, int)> = if has_bg {
                                    if p3 + 1 + (w as int) > bb.len() {
                                        None
                                    } else {
                                        let bg = (wbits(bb, p3 + 1, w as nat) as u64) & wm;
                                        match decode_mask_spec(
                                            bb,
                                            p3 + 1 + (w as int),
                                            n as nat,
                                            eff_shape,
                                        ) {
                                            None => None,
                                            Some((fg_mask, p4)) => {
                                                if !fg_subset_cont_loop_spec(fg_mask, cont_valid, 0)
                                                {
                                                    None
                                                } else {
                                                    Some((Some(bg), fg_mask, p4))
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    Some((None, cont_valid, p3 + 1))
                                };
                                match bg_opt {
                                    None => None,
                                    Some((bg_raw, valid, p4)) => match decode_lossless_float_hdr_rev0_spec(
                                        bb, p4, n, eff_shape, dt, has_nodata, nodata, nodata_valid, valid,
                                    ) {
                                        None => None,
                                        Some((fh, p5)) => match decode_lossless_int_gcd_rev0_spec(
                                            bb,
                                            p5,
                                            dt.is_float_spec(),
                                            fh.orig_eff_width,
                                            chunk_int_mult,
                                        ) {
                                            None => None,
                                            Some((gcd_meta, p6)) => {
                                                let orig_eff_width = fh.orig_eff_width;
                                                let float_meta_opt = fh.float_meta_opt;
                                                let nan_payloads = fh.nan_payloads;
                                                let ulp_errs = fh.ulp_errs;
                                                let float_signs = fh.float_signs;
                                                let eff_width: u32 = match gcd_meta {
                                                    Some((_, _, qw)) => qw,
                                                    None => orig_eff_width,
                                                };
                                                let skip_zero_corner =
                                                    gcd_meta.is_some() && n > 0 && valid[0];
                                                let sgk_opt: Option<(bool, int)> =
                                                    if has_nodata || has_any_cat {
                                                        if p6 < 0 || p6 + 1 > bb.len() {
                                                            None
                                                        } else {
                                                            Some((bb[p6] != 0, p6 + 1))
                                                        }
                                                    } else {
                                                        Some((false, p6))
                                                    };
                                                match sgk_opt {
                                                    None => None,
                                                    Some((short_gap_kalman, p7)) => {
                                                        match decode_lp_cascade_rev0_spec(
                                                            bb,
                                                            p7,
                                                            eff_shape,
                                                            valid,
                                                            eff_width,
                                                            short_gap_kalman,
                                                            skip_zero_corner,
                                                        ) {
                                                            None => None,
                                                            Some((rv0, p8)) => {
                                                                let recon_vals = match gcd_meta {
                                                                    Some((base, mult, _)) => {
                                                                        invert_int_gcd_scale_rev0_spec(
                                                                            rv0,
                                                                            valid,
                                                                            base,
                                                                            mult,
                                                                            orig_eff_width,
                                                                        )
                                                                    }
                                                                    None => rv0,
                                                                };
                                                                let def_nd = default_nodata_bits_rev0_spec(
                                                                    dt, nodata,
                                                                );
                                                                let bg_or_nd: u64 = match bg_raw {
                                                                    Some(b) => b,
                                                                    None => def_nd,
                                                                };
                                                                match float_meta_opt {
                                                                    Some((fdt, fmeta)) => {
                                                                        let fmeta_fg = FloatTransformMeta {
                                                                            all_nans_canonical: true,
                                                                            ..fmeta
                                                                        };
                                                                        match float_inverse_seq_rev0_spec(
                                                                            recon_vals,
                                                                            valid,
                                                                            fdt,
                                                                            NodataValue::None,
                                                                            fmeta_fg,
                                                                            Seq::empty(),
                                                                            ulp_errs,
                                                                            float_signs,
                                                                        ) {
                                                                            None => None,
                                                                            Some(fg_raw) => {
                                                                                let is_fn_nc = matches!(
                                                                                    nodata,
                                                                                    NodataValue::FloatNaN
                                                                                ) && !fmeta.all_nans_canonical;
                                                                                match assemble_lossless_float_loop_spec(
                                                                                    nodata_valid,
                                                                                    is_fn_nc,
                                                                                    nan_payloads,
                                                                                    cat_overlay,
                                                                                    valid,
                                                                                    bg_or_nd,
                                                                                    fg_raw,
                                                                                    def_nd,
                                                                                    wm,
                                                                                    0,
                                                                                    0,
                                                                                    n,
                                                                                    Seq::empty(),
                                                                                ) {
                                                                                    Some(out) => Some((out, p8)),
                                                                                    None => None,
                                                                                }
                                                                            }
                                                                        }
                                                                    }
                                                                    None => {
                                                                        let out = Seq::new(n as nat, |i: int| {
                                                                            if !nodata_valid[i] {
                                                                                def_nd & wm
                                                                            } else {
                                                                                match cat_overlay[i] {
                                                                                    Some(cr) => cr & wm,
                                                                                    None => {
                                                                                        if !valid[i] {
                                                                                            bg_or_nd & wm
                                                                                        } else {
                                                                                            int_signed_to_raw_rev0_spec(
                                                                                                dt,
                                                                                                recon_vals[i],
                                                                                            )
                                                                                        }
                                                                                    }
                                                                                }
                                                                            }
                                                                        });
                                                                        Some((out, p8))
                                                                    }
                                                                }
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
        }
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn decode_lossless_lp_subchunk_rev0(
    reader: &mut BitReader<'_>,
    n: usize,
    eff_shape: &[usize],
    dt: Rev0Dtype,
    nodata: NodataValue,
    cat_dict: &Option<Rev0CategoricalDict>,
    chunk_int_mult: Option<u64>,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        eff_shape@.len() <= 15,
        n as nat == shape_prod_spec(eff_shape@, eff_shape@.len() as int),
        match cat_dict {
            Some(cd) => cd.wf(dt),
            None => true,
        },
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(out) => {
                out@.len() == n
                && (forall|k: int| 0 <= k < n ==> (#[trigger] out@[k] & dt.width_mask_spec()) == out@[k])
                && decode_lossless_lp_subchunk_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    dt,
                    nodata,
                    match cat_dict {
                        Some(cd) => Some(cd.spec_view()),
                        None => None,
                    },
                    chunk_int_mult,
                ) == Some((out@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_lossless_lp_subchunk_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    dt,
                    nodata,
                    match cat_dict {
                        Some(cd) => Some(cd.spec_view()),
                        None => None,
                    },
                    chunk_int_mult,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_lossless_lp_subchunk_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let has_nodata = match nodata {
        NodataValue::None => false,
        _ => reader.read_bit()?,
    };
    let nodata_valid: Vec<bool> = if has_nodata {
        decode_mask(reader, n, eff_shape)?
    } else {
        make_bool_vec(n, true)
    };
    let cat_overlay_opt: Option<Vec<Option<u64>>> = match cat_dict {
        Some(cd) => {
            if cd.is_semantic_protected {
                if cd.symbols.len() == 0 || cd.symbols.len() > 4096 {
                    return Err(LpcodecError::InvalidHeader("invalid semantic cat dict len"));
                }
                Some(decode_semantic_cat_overlay_rev0(
                    reader,
                    n,
                    nodata_valid.as_slice(),
                    eff_shape,
                    cd,
                    dt,
                )?)
            } else {
                None
            }
        }
        None => None,
    };
    let w = dt.bit_width();
    let wm = dt.width_mask();
    let has_bg = reader.read_bit()?;
    if !has_nodata && cat_overlay_opt.is_none() && !has_bg && !dt.is_float() {
        let ghost all_true_seq = nodata_valid@;
        proof {
            reveal(decode_lossless_float_hdr_rev0_spec);
            let none_co = Seq::new(n as nat, |_k: int| None::<u64>);
            assert(!has_any_some_loop_spec(none_co, 0)) by {
                reveal(has_any_some_loop_spec);
            };
            assert(all_true_seq =~= Seq::new(n as nat, |k: int| all_true_seq[k] && none_co[k].is_none()));
        }
        let gcd_meta = read_lossless_int_gcd_rev0_exec(
            reader,
            false,
            w,
            chunk_int_mult,
        )?;
        let eff_width: u32 = match gcd_meta {
            Some((_, _, qw)) => qw,
            None => w,
        };
        let skip_zero_corner = gcd_meta.is_some() && n > 0;
        let mut recon_vals = decode_lp_cascade_rev0(
            reader,
            eff_shape,
            nodata_valid,
            eff_width,
            false,
            skip_zero_corner,
        )?;
        if let Some((base, mult, _)) = gcd_meta {
            let all_v = make_bool_vec(n, true);
            proof { assert(all_v@ =~= all_true_seq); }
            invert_int_gcd_scale_rev0(
                &mut recon_vals,
                all_v.as_slice(),
                base,
                mult,
                w,
            );
        }
        let xor_sign: u64 = if dt.is_unsigned_int() {
            1u64 << (w - 1)
        } else {
            0u64
        };
        proof {
            assert((1u64 << 63u32) == 0x8000_0000_0000_0000u64) by (bit_vector);
        }
        let mut out: Vec<u64> = Vec::with_capacity(n);
        let mut i: usize = 0;
        while i < n
            invariant
                0 <= i <= n,
                dt.is_canonical_spec(),
                !dt.is_float_spec(),
                w == dt.bit_width_spec(),
                wm == dt.width_mask_spec(),
                xor_sign == (if dt.is_unsigned_int_spec() {
                    if w >= 64 { 0x8000_0000_0000_0000u64 } else { 1u64 << ((w - 1) as u32) }
                } else {
                    0u64
                }),
                recon_vals@.len() == n,
                out@.len() == i,
                forall|k: int| 0 <= k < i ==> (#[trigger] out@[k] & wm) == out@[k],
                forall|k: int| 0 <= k < i ==>
                    #[trigger] out@[k] == int_signed_to_raw_rev0_spec(dt, recon_vals@[k]),
            decreases n - i,
        {
            let rv = recon_vals[i];
            #[cfg_attr(verus_only, verifier::truncate)]
            let u: u64 = rv as u64;
            let v = (u ^ xor_sign) & wm;
            proof {
                assert(((u ^ xor_sign) & wm) & wm == ((u ^ xor_sign) & wm)) by (bit_vector);
                if !dt.is_unsigned_int_spec() {
                    assert((u ^ 0u64) == u) by (bit_vector);
                }
            }
            out.push(v);
            i += 1;
        }
        proof {
            let none_co = Seq::new(n as nat, |_k: int| None::<u64>);
            let default_nd = default_nodata_bits_rev0_spec(dt, nodata);
            assert(out@ =~= Seq::new(n as nat, |k: int| {
                if !all_true_seq[k] {
                    default_nd & wm
                } else {
                    match none_co[k] {
                        Some(cr) => cr & wm,
                        None => {
                            if !all_true_seq[k] {
                                default_nd & wm
                            } else {
                                int_signed_to_raw_rev0_spec(dt, recon_vals@[k])
                            }
                        }
                    }
                }
            }));
        }
        return Ok(out);
    }
    let (has_any_cat, cont_valid): (bool, Vec<bool>) = match &cat_overlay_opt {
        Some(co) => derive_cont_valid_exec(nodata_valid.as_slice(), co.as_slice()),
        None => {
            let cv = crate::decoder::clone_bool_slice(nodata_valid.as_slice());
            proof {
                let none_co = Seq::new(n as nat, |_k: int| None::<u64>);
                assert(!has_any_some_loop_spec(none_co, 0)) by {
                    reveal(has_any_some_loop_spec);
                };
                assert(cv@ =~= Seq::new(n as nat, |k: int| nodata_valid@[k] && none_co[k].is_none()));
            }
            (false, cv)
        }
    };

    let mut bg_raw: Option<u64> = None;
    let valid: Vec<bool> = if has_bg {
        let bg = reader.read_bits(w)? & wm;
        let fg_mask = decode_mask(reader, n, eff_shape)?;
        check_fg_subset_cont_exec(fg_mask.as_slice(), cont_valid.as_slice())?;
        bg_raw = Some(bg);
        fg_mask
    } else {
        cont_valid
    };

    let fh = read_lossless_float_hdr_rev0_exec(
        reader,
        n,
        eff_shape,
        dt,
        has_nodata,
        nodata,
        nodata_valid.as_slice(),
        valid.as_slice(),
    )?;
    let orig_eff_width = fh.orig_eff_width;
    let float_meta_opt = fh.float_meta_opt;
    let nan_payloads = fh.nan_payloads;
    let ulp_errs = fh.ulp_errs;
    let float_signs = fh.float_signs;

    let gcd_meta = read_lossless_int_gcd_rev0_exec(
        reader,
        dt.is_float(),
        orig_eff_width,
        chunk_int_mult,
    )?;

    let eff_width: u32 = match gcd_meta {
        Some((_, _, qw)) => qw,
        None => orig_eff_width,
    };
    let skip_zero_corner = gcd_meta.is_some() && n > 0 && valid[0];
    let short_gap_kalman = if has_nodata || has_any_cat {
        reader.read_bit()?
    } else {
        false
    };
    let valid_copy = crate::decoder::clone_bool_slice(valid.as_slice());
    let mut recon_vals = decode_lp_cascade_rev0(
        reader,
        eff_shape,
        valid_copy,
        eff_width,
        short_gap_kalman,
        skip_zero_corner,
    )?;

    if let Some((base, mult, _)) = gcd_meta {
        invert_int_gcd_scale_rev0(
            &mut recon_vals,
            valid.as_slice(),
            base,
            mult,
            orig_eff_width,
        );
    }

    let default_nd = default_nodata_bits_rev0(dt, nodata);
    let bg_or_nd: u64 = match bg_raw {
        Some(b) => b,
        None => default_nd,
    };

    let cat_overlay_slice: Option<&[Option<u64>]> = match &cat_overlay_opt {
        Some(co) => Some(co.as_slice()),
        None => None,
    };

    if let Some((fdt, fmeta)) = float_meta_opt {
        let fmeta_fg = FloatTransformMeta {
            all_nans_canonical: true,
            ..fmeta
        };
        proof { assert(fmeta_fg.wf(fdt)); }
        let fg_raw = float_inverse_seq_rev0_exec(
            recon_vals.as_slice(),
            valid.as_slice(),
            fdt,
            fmeta_fg,
            ulp_errs.as_slice(),
            float_signs.as_slice(),
        )?;
        let is_fn_nc = matches!(nodata, NodataValue::FloatNaN) && !fmeta.all_nans_canonical;
        assemble_lossless_float_out_exec(
            nodata_valid.as_slice(),
            is_fn_nc,
            nan_payloads.as_slice(),
            cat_overlay_slice,
            valid.as_slice(),
            bg_or_nd,
            fg_raw,
            default_nd,
            wm,
            n,
        )
    } else {
        Ok(assemble_lossless_int_out_exec(
            dt,
            nodata_valid.as_slice(),
            cat_overlay_slice,
            valid.as_slice(),
            bg_or_nd,
            recon_vals.as_slice(),
            default_nd,
            wm,
            n,
        ))
    }
}

#[verifier::opaque]
pub open spec fn d_to_u_q8_rev0_spec(d: i64, step: u64) -> i64 {
    if step == 0 {
        0i64
    } else {
        let q: int = if d >= 0 {
            (((d as nat) * 256nat) / (step as nat)) as int
        } else {
            -((((-(d as int)) as nat) * 256nat / (step as nat)) as int)
        };
        if q < (i64::MIN as int) {
            i64::MIN
        } else if q > (i64::MAX as int) {
            i64::MAX
        } else {
            q as i64
        }
    }
}

/// Precompute exact 40-bit reciprocal `ceil(2^40 / step)` for `3 <= step <= 65_535` (returns `0`
/// otherwise to signal scalar fallback in `d_to_u_q8_inv40_rev0`).
#[inline]
fn inv40_for_step_rev0(step: u64) -> (inv: u64)
    ensures
        step >= 3 && step <= 65_535 ==> (
            (inv as nat) * (step as nat) >= 0x100_0000_0000nat
            && (inv as nat) * (step as nat) < 0x100_0000_0000nat + (step as nat)
        ),
        !(step >= 3 && step <= 65_535) ==> inv == 0u64,
{
    if step >= 3 && step <= 65_535 {
        let p40: u64 = 0x100_0000_0000u64;
        let inv: u64 = (p40 + step - 1u64) / step;
        proof {
            let num: nat = ((p40 as nat) + (step as nat) - 1nat) as nat;
            let st: nat = step as nat;
            let q: nat = num / st;
            let r: nat = num % st;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(num as int, st as int);
            vstd::arithmetic::div_mod::lemma_mod_bound(num as int, st as int);
            assert((inv as nat) == q);
            assert(num == st * q + r);
            assert(q * st <= num && q * st + st > num) by (nonlinear_arith)
                requires num == st * q + r, r < st;
        }
        inv
    } else {
        0u64
    }
}

/// Division-free `d_to_u_q8_rev0` using precomputed `inv40 = ceil(2^40 / step)`:
/// `(|d| * 256) / step == (|d| * inv40) >> 32` for `3 <= step <= 65_535` and `|d| <= step / 2`.
#[inline(always)]
fn d_to_u_q8_inv40_rev0(d: i64, step: u64, inv40: u64) -> (res: i64)
    requires
        step >= 3 && step <= 65_535 ==> (
            (inv40 as nat) * (step as nat) >= 0x100_0000_0000nat
            && (inv40 as nat) * (step as nat) < 0x100_0000_0000nat + (step as nat)
        ),
    ensures
        res == d_to_u_q8_rev0_spec(d, step),
        step >= 1 && -((step / 2u64) as int) <= (d as int) && (d as int) <= ((step / 2u64) as int)
            ==> -128 <= res && res <= 128,
{
    if step >= 3 && step <= 65_535 {
        let half: i64 = (step / 2u64) as i64;
        if d >= -half && d <= half {
            proof { reveal(d_to_u_q8_rev0_spec); }
            let mag: u64 = if d >= 0 { d as u64 } else { (0i64 - d) as u64 };
            proof {
                assert((mag as nat) * (inv40 as nat) <= u64::MAX as nat) by (nonlinear_arith)
                    requires
                        mag <= 32_767u64,
                        step >= 3u64,
                        step <= 65_535u64,
                        (inv40 as nat) * (step as nat) < 0x100_0000_0000nat + (step as nat);
            }
            let prod: u64 = mag * inv40;
            let q: u64 = prod >> 32u32;
            proof {
                let st: nat = step as nat;
                let mn: nat = mag as nat;
                let num: nat = mn * 256nat;
                let qt: nat = num / st;
                let rem: nat = num % st;
                let iv: nat = inv40 as nat;
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(num as int, st as int);
                assert(mn <= st / 2);
                assert(qt <= 128nat) by (nonlinear_arith)
                    requires num == mn * 256nat, mn * 2 <= st, num == st * qt + rem, rem < st;
                let r: nat = (iv * st - 0x100_0000_0000nat) as nat;
                assert(r < st);
                assert(iv * st == 0x100_0000_0000nat + r);
                assert((mn * iv) * 256nat == num * iv) by (nonlinear_arith)
                    requires num == mn * 256nat;
                assert(num * iv == qt * 0x100_0000_0000nat + qt * r + rem * iv) by (nonlinear_arith)
                    requires num == st * qt + rem, iv * st == 0x100_0000_0000nat + r;
                assert(rem * iv <= (st - 1nat) * iv) by (nonlinear_arith)
                    requires rem + 1 <= st;
                assert((st - 1nat) * iv == 0x100_0000_0000nat + r - iv) by (nonlinear_arith)
                    requires iv * st == 0x100_0000_0000nat + r, st >= 3;
                assert((qt + 1nat) * r < iv) by (nonlinear_arith)
                    requires qt <= 128nat, r < st, st <= 65_535nat, iv * st >= 0x100_0000_0000nat;
                assert(qt * 0x100_0000_0000nat <= num * iv && num * iv < (qt + 1nat) * 0x100_0000_0000nat)
                    by (nonlinear_arith)
                    requires
                        num * iv == qt * 0x100_0000_0000nat + qt * r + rem * iv,
                        rem * iv <= 0x100_0000_0000nat + r - iv,
                        (qt + 1nat) * r < iv;
                assert(qt * 0x1_0000_0000nat <= mn * iv && mn * iv < (qt + 1nat) * 0x1_0000_0000nat)
                    by (nonlinear_arith)
                    requires
                        (mn * iv) * 256nat == num * iv,
                        qt * 0x100_0000_0000nat <= num * iv,
                        num * iv < (qt + 1nat) * 0x100_0000_0000nat;
                assert((prod >> 32u32) == prod / 0x1_0000_0000u64) by (bit_vector);
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                    prod as int, 0x1_0000_0000int, qt as int, (prod as int) - (qt as int) * 0x1_0000_0000int,
                );
                assert(q as nat == qt);
            }
            proof {
                assert(q as nat <= 128nat) by (nonlinear_arith)
                    requires
                        step >= 3u64,
                        mag <= step / 2u64,
                        q as nat == ((mag as nat) * 256nat) / (step as nat);
            }
            return if d >= 0 { q as i64 } else { 0i64 - (q as i64) };
        }
    }
    d_to_u_q8_rev0(d, step)
}

proof fn lemma_d_to_u_q8_rev0_bounds(d: i64, step: u64)
    requires
        step >= 1,
        -((step / 2u64) as int) <= (d as int) && (d as int) <= ((step / 2u64) as int),
    ensures
        -128 <= d_to_u_q8_rev0_spec(d, step) && d_to_u_q8_rev0_spec(d, step) <= 128,
{
    reveal(d_to_u_q8_rev0_spec);
    let mag: nat = if d >= 0 { d as nat } else { (-(d as int)) as nat };
    assert(mag <= (step / 2u64) as nat);
    let q: nat = (mag * 256nat) / (step as nat);
    assert(q <= 128nat) by (nonlinear_arith)
        requires
            step >= 1u64,
            mag <= (step / 2u64) as nat,
            q == (mag * 256nat) / (step as nat);
}

fn d_to_u_q8_rev0(d: i64, step: u64) -> (res: i64)
    ensures
        res == d_to_u_q8_rev0_spec(d, step),
        step >= 1 && -((step / 2u64) as int) <= (d as int) && (d as int) <= ((step / 2u64) as int)
            ==> -128 <= res && res <= 128,
{
    proof {
        reveal(d_to_u_q8_rev0_spec);
        if step >= 1 && -((step / 2u64) as int) <= (d as int) && (d as int) <= ((step / 2u64) as int) {
            lemma_d_to_u_q8_rev0_bounds(d, step);
        }
    }
    if step == 0 {
        return 0;
    }
    if d >= -0x00FF_FFFFi64 && d <= 0x00FF_FFFFi64 && step <= (u32::MAX as u64) {
        let st32: u32 = step as u32;
        if d >= 0 {
            let d32: u32 = d as u32;
            let num32: u32 = d32 << 8u32;
            let q32: u32 = num32 / st32;
            proof {
                assert((d32 << 8u32) == d32 * 256u32) by (bit_vector)
                    requires d32 <= 0x00FF_FFFFu32;
                assert((num32 as nat) == (d as nat) * 256nat);
                assert((q32 as nat) == (num32 as nat) / (step as nat));
            }
            return q32 as i64;
        } else {
            let mag32: u32 = (0i64 - d) as u32;
            let num32: u32 = mag32 << 8u32;
            let q32: u32 = num32 / st32;
            proof {
                assert((mag32 << 8u32) == mag32 * 256u32) by (bit_vector)
                    requires mag32 <= 0x00FF_FFFFu32;
                assert((num32 as nat) == (mag32 as nat) * 256nat);
                assert((q32 as nat) == (num32 as nat) / (step as nat));
            }
            return 0i64 - (q32 as i64);
        }
    }
    if d >= -0x00FF_FFFF_FFFF_FFFFi64 && d <= 0x00FF_FFFF_FFFF_FFFFi64 {
        if d >= 0 {
            let d64: u64 = d as u64;
            let num64: u64 = d64 << 8u32;
            let q64: u64 = num64 / step;
            proof {
                assert((d64 << 8u32) == d64 * 256u64) by (bit_vector)
                    requires d64 <= 0x00FF_FFFF_FFFF_FFFFu64;
                assert((num64 as nat) == (d as nat) * 256nat);
                assert((q64 as nat) <= (num64 as nat)) by (nonlinear_arith)
                    requires step >= 1, q64 as nat == (num64 as nat) / (step as nat);
            }
            return if q64 > (i64::MAX as u64) { i64::MAX } else { q64 as i64 };
        } else {
            let mag64: u64 = (0i64 - d) as u64;
            let num64: u64 = mag64 << 8u32;
            let q64: u64 = num64 / step;
            proof {
                assert(mag64 <= 0x00FF_FFFF_FFFF_FFFFu64);
                assert((mag64 << 8u32) == mag64 * 256u64) by (bit_vector)
                    requires mag64 <= 0x00FF_FFFF_FFFF_FFFFu64;
                assert((num64 as nat) == (mag64 as nat) * 256nat);
                assert((q64 as nat) <= (num64 as nat)) by (nonlinear_arith)
                    requires step >= 1, q64 as nat == (num64 as nat) / (step as nat);
            }
            return if q64 >= 0x8000_0000_0000_0000u64 {
                i64::MIN
            } else {
                0i64 - (q64 as i64)
            };
        }
    }
    let st_u128: u128 = step as u128;
    let q: i128 = if d >= 0 {
        let num_u: u128 = (d as u128) * 256u128;
        let qu: u128 = num_u / st_u128;
        qu as i128
    } else {
        let mag_d: u128 = (0i128 - (d as i128)) as u128;
        proof {
            assert(mag_d <= 0x8000_0000_0000_0000u128) by (nonlinear_arith)
                requires i64::MIN <= d < 0, mag_d == ((0i128 - (d as i128)) as u128);
        }
        let num_u: u128 = mag_d * 256u128;
        let qu: u128 = num_u / st_u128;
        proof {
            assert(qu <= num_u && num_u <= 0x80_0000_0000_0000_0000u128) by (nonlinear_arith)
                requires st_u128 >= 1u128, qu == num_u / st_u128,
                         mag_d <= 0x8000_0000_0000_0000u128, num_u == mag_d * 256u128;
        }
        0i128 - (qu as i128)
    };
    if q < (i64::MIN as i128) {
        i64::MIN
    } else if q > (i64::MAX as i128) {
        i64::MAX
    } else {
        q as i64
    }
}

#[verifier::opaque]
pub open spec fn dyadic_u_odd_to_q8_rev0_spec(u_odd: i64, bb: u32) -> i64 {
    let num: i128 = ((u_odd as int) * 128) as i128;
    let sh: i128 = num >> bb;
    if sh < (i64::MIN as i128) {
        i64::MIN
    } else if sh > (i64::MAX as i128) {
        i64::MAX
    } else {
        sh as i64
    }
}

#[inline]
fn dyadic_u_odd_to_q8_rev0(u_odd: i64, bb: u32) -> (res: i64)
    requires
        1 <= bb <= 16,
    ensures
        res == dyadic_u_odd_to_q8_rev0_spec(u_odd, bb),
        -((1u64 << bb) as int) < (u_odd as int) && (u_odd as int) < ((1u64 << bb) as int)
            ==> -128 <= res && res <= 128,
{
    proof {
        reveal(dyadic_u_odd_to_q8_rev0_spec);
        assert(-0x40_0000_0000_0000_0000i128 <= (u_odd as i128) * 128i128 <= 0x40_0000_0000_0000_0000i128)
            by (nonlinear_arith)
            requires i64::MIN <= u_odd <= i64::MAX;
    }
    let num: i128 = (u_odd as i128) * 128i128;
    let sh: i128 = num >> bb;
    proof {
        assert(
            (1u32 <= bb && bb <= 16u32
                && -((1i128 << bb) as i128) < (u_odd as i128)
                && (u_odd as i128) < ((1i128 << bb) as i128)
                && num == mul(u_odd as i128, 128i128)
                && sh == (num >> bb))
            ==> (-128i128 <= sh && sh <= 128i128)
        ) by (bit_vector);
        assert(1u32 <= bb && bb <= 16u32 ==> ((1u64 << bb) as i128) == (1i128 << bb))
            by (bit_vector);
    }
    if sh < (i64::MIN as i128) {
        i64::MIN
    } else if sh > (i64::MAX as i128) {
        i64::MAX
    } else {
        sh as i64
    }
}

#[verifier::opaque]
pub open spec fn dither_dyadic_odd_rev0_spec(r64: u64, bb: u32) -> i64 {
    let mask: u64 = ((1u64 << bb) - 1) as u64;
    let d_u: u64 = r64 & mask;
    let two_b: int = (1u64 << bb) as int;
    (2 * (d_u as int) + 1 - two_b) as i64
}

#[inline]
fn dither_dyadic_odd_rev0(r64: u64, bb: u32) -> (u_odd: i64)
    requires
        1 <= bb <= 16,
    ensures
        u_odd == dither_dyadic_odd_rev0_spec(r64, bb),
        -((1u64 << bb) as int) < (u_odd as int) && (u_odd as int) < ((1u64 << bb) as int),
{
    proof {
        reveal(dither_dyadic_odd_rev0_spec);
        assert(1u32 <= bb && bb <= 16u32 ==> (1u64 << bb) >= 2u64 && (1u64 << bb) <= 65536u64)
            by (bit_vector);
    }
    let mask: u64 = (1u64 << bb) - 1u64;
    let d_u: u64 = r64 & mask;
    proof {
        assert(1u32 <= bb && bb <= 16u32 && mask == sub(1u64 << bb, 1u64) && d_u == (r64 & mask)
            ==> d_u <= mask && d_u <= 65535u64 && (1u64 << bb) <= 65536u64)
            by (bit_vector);
    }
    let two_b: i64 = (1u64 << bb) as i64;
    2 * (d_u as i64) + 1 - two_b
}

#[verifier::opaque]
pub open spec fn dither_dyadic_odd_top_rev0_spec(r64: u64, bb: u32) -> i64 {
    let r_top: u64 = r64 >> ((64 - bb) as u32);
    let two_b: int = (1u64 << bb) as int;
    (2 * (r_top as int) + 1 - two_b) as i64
}

#[inline]
fn dither_dyadic_odd_top_rev0(r64: u64, bb: u32) -> (u_odd: i64)
    requires
        1 <= bb <= 16,
    ensures
        u_odd == dither_dyadic_odd_top_rev0_spec(r64, bb),
        -((1u64 << bb) as int) < (u_odd as int) && (u_odd as int) < ((1u64 << bb) as int),
{
    proof { reveal(dither_dyadic_odd_top_rev0_spec); }
    let r_top: u64 = r64 >> (64 - bb);
    proof {
        assert(1u32 <= bb && bb <= 16u32 && r_top == (r64 >> sub(64u32, bb))
            ==> r_top < (1u64 << bb) && r_top <= 65535u64 && (1u64 << bb) <= 65536u64)
            by (bit_vector);
    }
    let two_b: i64 = (1u64 << bb) as i64;
    2 * (r_top as i64) + 1 - two_b
}

#[verifier::opaque]
pub open spec fn float_abs_dither_recon_rev0_spec(
    dt: Dtype,
    q: i64,
    sbits: u64,
    bb: u32,
    r64: u64,
) -> u64 {
    let lo_cap: i64 = -0x1000_0000_0000i64;
    let hi_cap: i64 = 0x1000_0000_0000i64;
    let qc: i64 = if q < lo_cap { lo_cap } else if q > hi_cap { hi_cap } else { q };
    let u_odd = dither_dyadic_odd_rev0_spec(r64, bb);
    let sh: u32 = (bb + 1) as u32;
    let shifted128: i128 = (qc as i128) << sh;
    let diff: int = (shifted128 as int) - (u_odd as int);
    let num64: i64 = if diff < (i64::MIN as int) {
        i64::MIN
    } else if diff > (i64::MAX as int) {
        i64::MAX
    } else {
        diff as i64
    };
    soft_ieee_mul_i64_spec(num64, sbits, dt)
}

#[inline]
pub(crate) fn float_abs_dither_recon_rev0(dt: Dtype, q: i64, sbits: u64, bb: u32, r64: u64) -> (res: u64)
    requires
        dt.is_float_spec(),
        1 <= bb <= 16,
    ensures
        res == float_abs_dither_recon_rev0_spec(dt, q, sbits, bb, r64),
{
    proof { reveal(float_abs_dither_recon_rev0_spec); }
    let lo_cap: i64 = -0x1000_0000_0000i64;
    let hi_cap: i64 = 0x1000_0000_0000i64;
    let qc: i64 = if q < lo_cap {
        lo_cap
    } else if q > hi_cap {
        hi_cap
    } else {
        q
    };
    let u_odd = dither_dyadic_odd_rev0(r64, bb);
    let sh: u32 = bb + 1;
    proof {
        assert((1u64 << bb) <= 65536u64) by (bit_vector)
            requires 1 <= bb <= 16;
        assert(-0x1000_0000_0000i64 <= qc && qc <= 0x1000_0000_0000i64 && 2u32 <= sh && sh <= 17u32
            ==> -0x2000_0000_0000_0000i64 <= (qc << sh)
                && (qc << sh) <= 0x2000_0000_0000_0000i64
                && ((qc << sh) as i128) == ((qc as i128) << sh))
            by (bit_vector);
    }
    let num64: i64 = (qc << sh) - u_odd;
    soft_ieee_mul_i64(num64, sbits, dt)
}

#[verifier::opaque]
pub open spec fn float_abs_no_dither_recon_rev0_spec(
    dt: Dtype,
    q: i64,
    sbits: u64,
    bb: u32,
) -> u64 {
    let lo_cap: i64 = -0x1000_0000_0000i64;
    let hi_cap: i64 = 0x1000_0000_0000i64;
    let qc: i64 = if q < lo_cap { lo_cap } else if q > hi_cap { hi_cap } else { q };
    let sh: u32 = (bb + 1) as u32;
    let num128: i128 = (qc as i128) << sh;
    let num64: i64 = num128 as i64;
    soft_ieee_mul_i64_spec(num64, sbits, dt)
}

#[inline]
fn float_abs_no_dither_recon_rev0(dt: Dtype, q: i64, sbits: u64, bb: u32) -> (res: u64)
    requires
        dt.is_float_spec(),
        1 <= bb <= 16,
    ensures
        res == float_abs_no_dither_recon_rev0_spec(dt, q, sbits, bb),
{
    proof { reveal(float_abs_no_dither_recon_rev0_spec); }
    let lo_cap: i64 = -0x1000_0000_0000i64;
    let hi_cap: i64 = 0x1000_0000_0000i64;
    let qc: i64 = if q < lo_cap {
        lo_cap
    } else if q > hi_cap {
        hi_cap
    } else {
        q
    };
    let sh: u32 = bb + 1;
    proof {
        assert(-0x1000_0000_0000i64 <= qc && qc <= 0x1000_0000_0000i64 && 2u32 <= sh && sh <= 17u32
            ==> -0x2000_0000_0000_0000i64 <= (qc << sh)
                && (qc << sh) <= 0x2000_0000_0000_0000i64
                && ((qc << sh) as i128) == ((qc as i128) << sh))
            by (bit_vector);
    }
    let num64: i64 = qc << sh;
    soft_ieee_mul_i64(num64, sbits, dt)
}

#[verifier::opaque]
pub open spec fn has_any_false_loop_spec(flags: Seq<bool>, i: nat) -> bool
    decreases flags.len() - i,
{
    if i >= flags.len() {
        false
    } else if !flags[i as int] {
        true
    } else {
        has_any_false_loop_spec(flags, i + 1)
    }
}

fn clone_and_has_any_false_exec(flags: &[bool]) -> (res: (bool, Vec<bool>))
    ensures
        res.0 == has_any_false_loop_spec(flags@, 0),
        res.1@ == flags@,
{
    let n = flags.len();
    let ghost init_f = has_any_false_loop_spec(flags@, 0);
    let mut any_f = false;
    let mut cp: Vec<bool> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == flags@.len(),
            cp@.len() == i,
            forall|k: int| 0 <= k < i ==> #[trigger] cp@[k] == flags@[k],
            init_f == (any_f || has_any_false_loop_spec(flags@, i as nat)),
            init_f == has_any_false_loop_spec(flags@, 0),
        decreases n - i,
    {
        let ghost pre_f = any_f;
        let b = flags[i];
        if !b {
            any_f = true;
        }
        cp.push(b);
        proof {
            assert(has_any_false_loop_spec(flags@, i as nat)
                == (!b || has_any_false_loop_spec(flags@, (i + 1) as nat))) by {
                reveal(has_any_false_loop_spec);
            };
            assert((pre_f || has_any_false_loop_spec(flags@, i as nat))
                == (any_f || has_any_false_loop_spec(flags@, (i + 1) as nat)));
        }
        i += 1;
    }
    proof {
        assert(!has_any_false_loop_spec(flags@, n as nat)) by { reveal(has_any_false_loop_spec); };
        assert(cp@ =~= flags@);
    }
    (any_f, cp)
}

#[verifier::opaque]
pub open spec fn decode_q_adaptive_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    u_q8_perm: Seq<i64>,
    fg_valid: Seq<bool>,
    eff_shape: Seq<usize>,
    eff_strides: Seq<usize>,
    scale: Rev0DitherScaleSpec,
) -> Option<(Seq<i64>, int)> {
    let n = u_q8_perm.len() as usize;
    if (u_q8_perm.len() as nat) > ((usize::MAX / 32) as nat) || pos < 0 || pos + 1 > bb.len() {
        None
    } else if bb[pos] != 0 {
        decode_dither_cond_rev0_spec(
            bb,
            pos + 1,
            u_q8_perm,
            fg_valid,
            eff_shape,
            eff_strides,
            scale,
        )
    } else if pos + 7 > bb.len() {
        None
    } else {
        let r6 = wbits(bb, pos + 1, 6nat) as u64;
        let qw_m2 = (r6 & 63u64) as u32;
        let q_width: u32 = (qw_m2 + 2) as u32;
        if q_width > 64 {
            None
        } else {
            let has_any_inv = has_any_false_loop_spec(fg_valid, 0);
            let sgk_opt: Option<(bool, int)> = if has_any_inv {
                if pos + 8 > bb.len() {
                    None
                } else {
                    Some((bb[pos + 7] != 0, pos + 8))
                }
            } else {
                Some((false, pos + 7))
            };
            match sgk_opt {
                None => None,
                Some((sgk, p2)) => {
                    decode_lp_cascade_rev0_spec(bb, p2, eff_shape, fg_valid, q_width, sgk, false)
                }
            }
        }
    }
}

fn decode_q_adaptive_rev0<'a>(
    reader: &mut BitReader<'_>,
    u_q8_perm: &[i16],
    fg_valid: &[bool],
    eff_shape: &[usize],
    eff_strides: &[usize],
    scale: Rev0DitherScale<'a>,
) -> (res: Result<Vec<i64>, LpcodecError>)
    requires
        old(reader).wf(),
        u_q8_perm@.len() == fg_valid@.len(),
        eff_shape@.len() == eff_strides@.len(),
        eff_shape@.len() <= 15,
        u_q8_perm@.len() as nat == shape_prod_spec(eff_shape@, eff_shape@.len() as int),
        scale.wf(u_q8_perm@.len()),
        forall|a: int| #![trigger eff_strides@[a]] 0 <= a < eff_strides@.len() ==>
            1 <= (eff_strides@[a] as nat) <= u_q8_perm@.len() + 1,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(qv) => {
                qv@.len() == u_q8_perm@.len()
                && decode_q_adaptive_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    u_q8_i16_to_i64_seq(u_q8_perm@),
                    fg_valid@,
                    eff_shape@,
                    eff_strides@,
                    scale.spec_view(),
                ) == Some((qv@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_q_adaptive_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    u_q8_i16_to_i64_seq(u_q8_perm@),
                    fg_valid@,
                    eff_shape@,
                    eff_strides@,
                    scale.spec_view(),
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_q_adaptive_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let n = u_q8_perm.len();
    if n > (usize::MAX / 32) {
        return Err(LpcodecError::InvalidHeader("lossy tile exceeds dither_cond limit"));
    }
    let is_dither_cond = reader.read_bit()?;
    if is_dither_cond {
        match scale {
            Rev0DitherScale::Uniform => {
                decode_dither_cond_uniform_rev0(reader, u_q8_perm, fg_valid, eff_shape, eff_strides)
            }
            _ => decode_dither_cond_rev0(reader, u_q8_perm, fg_valid, eff_shape, eff_strides, scale),
        }
    } else {
        let r6 = reader.read_bits(6)?;
        let qw_raw = r6 & 63u64;
        proof {
            assert(qw_raw == (r6 & 63u64) ==> qw_raw <= 63u64) by (bit_vector);
        }
        let qw_m2 = qw_raw as u32;
        let q_width = qw_m2 + 2;
        if q_width > 64 {
            return Err(LpcodecError::InvalidHeader("invalid lossy cascade q_width"));
        }
        let inv_pair = clone_and_has_any_false_exec(fg_valid);
        let has_any_inv = inv_pair.0;
        let fg_copy = inv_pair.1;
        let short_gap_kalman = if has_any_inv { reader.read_bit()? } else { false };
        decode_lp_cascade_rev0(
            reader,
            eff_shape,
            fg_copy,
            q_width,
            short_gap_kalman,
            false,
        )
    }
}

pub struct Rev0LossyMasksSpec {
    pub nodata_valid: Seq<bool>,
    pub all_canon: bool,
    pub nan_payloads: Seq<u64>,
    pub cat_overlay: Seq<Option<u64>>,
    pub bg_raw: Option<u64>,
    pub fg_non_bg: Seq<bool>,
    pub outlier_mask: Seq<bool>,
    pub pt_words: Seq<u64>,
    pub fg_valid: Seq<bool>,
}

struct Rev0LossyMasks {
    n: usize,
    nodata_valid: Option<Vec<bool>>,
    all_canon: bool,
    nan_payloads: Vec<u64>,
    cat_overlay: Option<Vec<Option<u64>>>,
    bg_raw: Option<u64>,
    fg_non_bg: Option<Vec<bool>>,
    outlier_mask: Option<Vec<bool>>,
    pt_words: Vec<u64>,
    fg_valid: Vec<bool>,
}

impl Rev0LossyMasks {
    spec fn nodata_valid_spec(&self) -> Seq<bool> {
        match self.nodata_valid {
            Some(v) => v@,
            None => Seq::new(self.n as nat, |_k: int| true),
        }
    }

    spec fn cat_overlay_spec(&self) -> Seq<Option<u64>> {
        match self.cat_overlay {
            Some(v) => v@,
            None => Seq::new(self.n as nat, |_k: int| None::<u64>),
        }
    }

    spec fn fg_non_bg_spec(&self) -> Seq<bool> {
        match self.fg_non_bg {
            Some(v) => v@,
            None => self.nodata_valid_spec(),
        }
    }

    spec fn outlier_mask_spec(&self) -> Seq<bool> {
        match self.outlier_mask {
            Some(v) => v@,
            None => Seq::new(self.n as nat, |_k: int| false),
        }
    }

    spec fn wf(&self, n: usize) -> bool {
        self.n == n
        && self.fg_valid@.len() == n
        && (match self.nodata_valid { Some(v) => v@.len() == n, None => true })
        && (match self.cat_overlay { Some(v) => v@.len() == n, None => true })
        && (match self.fg_non_bg { Some(v) => v@.len() == n, None => true })
        && (match self.outlier_mask { Some(v) => v@.len() == n, None => true })
    }

    spec fn spec_view(&self) -> Rev0LossyMasksSpec {
        Rev0LossyMasksSpec {
            nodata_valid: self.nodata_valid_spec(),
            all_canon: self.all_canon,
            nan_payloads: self.nan_payloads@,
            cat_overlay: self.cat_overlay_spec(),
            bg_raw: self.bg_raw,
            fg_non_bg: self.fg_non_bg_spec(),
            outlier_mask: self.outlier_mask_spec(),
            pt_words: self.pt_words@,
            fg_valid: self.fg_valid@,
        }
    }
}

fn derive_fg_valid_exec(fg_non_bg: &[bool], outlier_mask: &[bool]) -> (out: Vec<bool>)
    requires
        fg_non_bg@.len() == outlier_mask@.len(),
    ensures
        out@ == Seq::new(fg_non_bg@.len(), |i: int| fg_non_bg@[i] && !outlier_mask@[i]),
{
    let n = fg_non_bg.len();
    let mut out: Vec<bool> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == fg_non_bg@.len(),
            outlier_mask@.len() == n,
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> #[trigger] out@[k] == (fg_non_bg@[k] && !outlier_mask@[k]),
        decreases n - i,
    {
        out.push(fg_non_bg[i] && !outlier_mask[i]);
        i += 1;
    }
    proof {
        assert(out@ =~= Seq::new(fg_non_bg@.len(), |k: int| fg_non_bg@[k] && !outlier_mask@[k]));
    }
    out
}

#[verifier::opaque]
pub open spec fn decode_lossy_masks_and_pt_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    eff_shape: Seq<usize>,
    dt: Rev0Dtype,
    nodata: NodataValue,
    allow_lossy_bg: bool,
    cat_dict: Option<Rev0CategoricalDictView>,
) -> Option<(Rev0LossyMasksSpec, int)> {
    let w = dt.bit_width_spec();
    let wm = dt.width_mask_spec();
    let hn_opt: Option<(bool, int)> = match nodata {
        NodataValue::None => Some((false, pos)),
        _ => {
            if pos < 0 || pos + 1 > bb.len() {
                None
            } else {
                Some((bb[pos] != 0, pos + 1))
            }
        }
    };
    match hn_opt {
        None => None,
        Some((has_nodata, p1)) => {
            let nv_opt: Option<(Seq<bool>, int)> = if has_nodata {
                decode_mask_spec(bb, p1, n as nat, eff_shape)
            } else {
                Some((Seq::new(n as nat, |_i: int| true), p1))
            };
            match nv_opt {
                None => None,
                Some((nodata_valid, p2)) => {
                    let nan_opt: Option<(bool, Seq<u64>, int)> =
                        if dt.is_float_spec() && has_nodata && matches!(nodata, NodataValue::FloatNaN) {
                            match dt.to_base_dtype_spec() {
                                None => None,
                                Some(fdt) => {
                                    if p2 < 0 || p2 + 1 > bb.len() {
                                        None
                                    } else {
                                        let ac = bb[p2] != 0;
                                        if !ac {
                                            let n_nan = count_bool_loop_spec(nodata_valid, false, 0, 0);
                                            match decode_nan_payloads_rev0_spec(bb, p2 + 1, fdt, n_nan) {
                                                Some((np, p3)) => Some((false, np, p3)),
                                                None => None,
                                            }
                                        } else {
                                            Some((true, Seq::empty(), p2 + 1))
                                        }
                                    }
                                }
                            }
                        } else {
                            Some((true, Seq::empty(), p2))
                        };
                    match nan_opt {
                        None => None,
                        Some((all_canon, nan_payloads, p3)) => {
                            let co_opt: Option<(Seq<Option<u64>>, int)> = match cat_dict {
                                Some(cd) => {
                                    if cd.is_semantic_protected {
                                        if cd.symbols.len() == 0 || cd.symbols.len() > 4096 {
                                            None
                                        } else {
                                            decode_semantic_cat_overlay_rev0_spec(
                                                bb,
                                                p3,
                                                n,
                                                nodata_valid,
                                                eff_shape,
                                                cd.symbols,
                                            )
                                        }
                                    } else {
                                        Some((Seq::new(n as nat, |_i: int| None::<u64>), p3))
                                    }
                                }
                                None => Some((Seq::new(n as nat, |_i: int| None::<u64>), p3)),
                            };
                            match co_opt {
                                None => None,
                                Some((cat_overlay, p4)) => {
                                    let cont_valid = Seq::new(n as nat, |i: int| {
                                        nodata_valid[i] && cat_overlay[i].is_none()
                                    });
                                    let hb_opt: Option<(bool, int)> = if allow_lossy_bg {
                                        if p4 < 0 || p4 + 1 > bb.len() {
                                            None
                                        } else {
                                            Some((bb[p4] != 0, p4 + 1))
                                        }
                                    } else {
                                        Some((false, p4))
                                    };
                                    match hb_opt {
                                        None => None,
                                        Some((has_bg, p5)) => {
                                            let bg_opt: Option<(Option<u64>, Seq<bool>, int)> = if has_bg {
                                                if p5 < 0 || p5 + (w as int) > bb.len() {
                                                    None
                                                } else {
                                                    let bg = (wbits(bb, p5, w as nat) as u64) & wm;
                                                    match decode_mask_spec(
                                                        bb,
                                                        p5 + (w as int),
                                                        n as nat,
                                                        eff_shape,
                                                    ) {
                                                        None => None,
                                                        Some((fg, p6)) => {
                                                            if !fg_subset_cont_loop_spec(fg, cont_valid, 0) {
                                                                None
                                                            } else {
                                                                Some((Some(bg), fg, p6))
                                                            }
                                                        }
                                                    }
                                                }
                                            } else {
                                                Some((None, cont_valid, p5))
                                            };
                                            match bg_opt {
                                                None => None,
                                                Some((bg_raw, fg_non_bg, p6)) => {
                                                    if p6 < 0 || p6 + 1 > bb.len() {
                                                        None
                                                    } else {
                                                        let has_outliers = bb[p6] != 0;
                                                        let pt_opt: Option<(Seq<bool>, Seq<u64>, int)> =
                                                            if has_outliers {
                                                                match decode_mask_spec(
                                                                    bb,
                                                                    p6 + 1,
                                                                    n as nat,
                                                                    eff_shape,
                                                                ) {
                                                                    None => None,
                                                                    Some((om, p7)) => {
                                                                        let n_pt = count_bool_loop_spec(
                                                                            om, true, 0, 0,
                                                                        );
                                                                        match read_raw_pal_spec(
                                                                            bb, p7, w, wm, n_pt,
                                                                        ) {
                                                                            Some((pts, p8)) => Some((om, pts, p8)),
                                                                            None => None,
                                                                        }
                                                                    }
                                                                }
                                                            } else {
                                                                Some((
                                                                    Seq::new(n as nat, |_i: int| false),
                                                                    Seq::empty(),
                                                                    p6 + 1,
                                                                ))
                                                            };
                                                        match pt_opt {
                                                            None => None,
                                                            Some((outlier_mask, pt_words, p7)) => {
                                                                let fg_valid = Seq::new(n as nat, |i: int| {
                                                                    fg_non_bg[i] && !outlier_mask[i]
                                                                });
                                                                Some((
                                                                    Rev0LossyMasksSpec {
                                                                        nodata_valid,
                                                                        all_canon,
                                                                        nan_payloads,
                                                                        cat_overlay,
                                                                        bg_raw,
                                                                        fg_non_bg,
                                                                        outlier_mask,
                                                                        pt_words,
                                                                        fg_valid,
                                                                    },
                                                                    p7,
                                                                ))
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
            }
        }
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(150))]
fn read_lossy_masks_and_pt_rev0(
    reader: &mut BitReader<'_>,
    n: usize,
    eff_shape: &[usize],
    dt: Rev0Dtype,
    nodata: NodataValue,
    allow_lossy_bg: bool,
    cat_dict: &Option<Rev0CategoricalDict>,
) -> (res: Result<Rev0LossyMasks, LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        match cat_dict {
            Some(cd) => cd.wf(dt),
            None => true,
        },
        eff_shape@.len() <= 15,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(m) => {
                m.wf(n)
                && decode_lossy_masks_and_pt_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    dt,
                    nodata,
                    allow_lossy_bg,
                    match cat_dict {
                        Some(cd) => Some(cd.spec_view()),
                        None => None,
                    },
                ) == Some((m.spec_view(), final(reader).pos() as int))
            }
            Err(_) => {
                decode_lossy_masks_and_pt_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    dt,
                    nodata,
                    allow_lossy_bg,
                    match cat_dict {
                        Some(cd) => Some(cd.spec_view()),
                        None => None,
                    },
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_lossy_masks_and_pt_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let w = dt.bit_width();
    let wm = dt.width_mask();
    let has_nodata = match nodata {
        NodataValue::None => false,
        _ => reader.read_bit()?,
    };
    let nodata_valid: Option<Vec<bool>> = if has_nodata {
        Some(decode_mask(reader, n, eff_shape)?)
    } else {
        None
    };
    let ghost nv_seq: Seq<bool> = match &nodata_valid {
        Some(v) => v@,
        None => Seq::new(n as nat, |_k: int| true),
    };
    let mut all_canon = true;
    let mut nan_payloads: Vec<u64> = Vec::new();
    proof { assert(nan_payloads@ =~= Seq::empty()); }
    if dt.is_float() && has_nodata && matches!(nodata, NodataValue::FloatNaN) {
        let fdt = match dt.to_base_dtype() {
            Some(f) => f,
            None => return Err(LpcodecError::UnsupportedDtype),
        };
        all_canon = reader.read_bit()?;
        if !all_canon {
            let n_nan = match &nodata_valid {
                Some(nv) => count_bool_exec(nv.as_slice(), false),
                None => 0usize,
            };
            nan_payloads = read_nan_payloads_rev0(reader, fdt, n_nan)?;
        }
    }
    let cat_overlay: Option<Vec<Option<u64>>> = match cat_dict {
        Some(cd) => {
            if cd.is_semantic_protected {
                if cd.symbols.len() == 0 || cd.symbols.len() > 4096 {
                    return Err(LpcodecError::InvalidHeader("invalid semantic cat dict len"));
                }
                let ov = match &nodata_valid {
                    Some(nv) => decode_semantic_cat_overlay_rev0(
                        reader,
                        n,
                        nv.as_slice(),
                        eff_shape,
                        cd,
                        dt,
                    )?,
                    None => {
                        let all_t = make_bool_vec(n, true);
                        decode_semantic_cat_overlay_rev0(
                            reader,
                            n,
                            all_t.as_slice(),
                            eff_shape,
                            cd,
                            dt,
                        )?
                    }
                };
                Some(ov)
            } else {
                None
            }
        }
        None => None,
    };
    let ghost co_seq: Seq<Option<u64>> = match &cat_overlay {
        Some(v) => v@,
        None => Seq::new(n as nat, |_k: int| None::<u64>),
    };
    let cont_valid_opt: Option<Vec<bool>> = match &cat_overlay {
        Some(co) => match &nodata_valid {
            Some(nv) => Some(derive_cont_valid_exec(nv.as_slice(), co.as_slice()).1),
            None => {
                let all_t = make_bool_vec(n, true);
                Some(derive_cont_valid_exec(all_t.as_slice(), co.as_slice()).1)
            }
        },
        None => None,
    };
    let ghost cv_seq: Seq<bool> = Seq::new(n as nat, |k: int| nv_seq[k] && co_seq[k].is_none());
    proof {
        match &cont_valid_opt {
            Some(v) => { assert(v@ =~= cv_seq); }
            None => { assert(nv_seq =~= cv_seq); }
        }
    }
    let has_bg = if allow_lossy_bg { reader.read_bit()? } else { false };
    let mut bg_raw: Option<u64> = None;
    let fg_non_bg: Option<Vec<bool>> = if has_bg {
        let bg = reader.read_bits(w)? & wm;
        let fg = decode_mask(reader, n, eff_shape)?;
        match &cont_valid_opt {
            Some(cv) => check_fg_subset_cont_exec(fg.as_slice(), cv.as_slice())?,
            None => match &nodata_valid {
                Some(nv) => check_fg_subset_cont_exec(fg.as_slice(), nv.as_slice())?,
                None => {
                    let all_t = make_bool_vec(n, true);
                    proof { assert(all_t@ =~= cv_seq); }
                    check_fg_subset_cont_exec(fg.as_slice(), all_t.as_slice())?;
                }
            },
        }
        bg_raw = Some(bg);
        Some(fg)
    } else {
        cont_valid_opt
    };
    let ghost fnb_seq: Seq<bool> = match &fg_non_bg {
        Some(v) => v@,
        None => nv_seq,
    };
    let has_outliers = reader.read_bit()?;
    let outlier_mask: Option<Vec<bool>>;
    let pt_words: Vec<u64>;
    if has_outliers {
        let om = decode_mask(reader, n, eff_shape)?;
        let n_pt = count_bool_exec(om.as_slice(), true);
        let pts = read_raw_pal_exec(reader, w, wm, n_pt)?;
        outlier_mask = Some(om);
        pt_words = pts;
    } else {
        outlier_mask = None;
        let empty_pt: Vec<u64> = Vec::new();
        proof { assert(empty_pt@ =~= Seq::empty()); }
        pt_words = empty_pt;
    }
    let fnb_slice: Option<&[bool]> = match &fg_non_bg {
        Some(fnb) => Some(fnb.as_slice()),
        None => match &nodata_valid {
            Some(nv) => Some(nv.as_slice()),
            None => None,
        },
    };
    let fg_valid: Vec<bool> = match (&outlier_mask, fnb_slice) {
        (Some(om), Some(fnb)) => derive_fg_valid_exec(fnb, om.as_slice()),
        (Some(om), None) => {
            let all_t = make_bool_vec(n, true);
            derive_fg_valid_exec(all_t.as_slice(), om.as_slice())
        }
        (None, Some(fnb)) => crate::decoder::clone_bool_slice(fnb),
        (None, None) => make_bool_vec(n, true),
    };
    let res_m = Rev0LossyMasks {
        n,
        nodata_valid,
        all_canon,
        nan_payloads,
        cat_overlay,
        bg_raw,
        fg_non_bg,
        outlier_mask,
        pt_words,
        fg_valid,
    };
    proof {
        assert(res_m.nodata_valid_spec() =~= nv_seq);
        assert(res_m.cat_overlay_spec() =~= co_seq);
        assert(res_m.fg_non_bg_spec() =~= fnb_seq);
        assert(res_m.fg_valid@ =~= Seq::new(n as nat, |k: int| fnb_seq[k] && !res_m.outlier_mask_spec()[k]));
        let sp = decode_lossy_masks_and_pt_rev0_spec(
            bytes_bits(old(reader).data_spec()),
            old(reader).pos() as int,
            n,
            eff_shape@,
            dt,
            nodata,
            allow_lossy_bg,
            match cat_dict {
                Some(cd) => Some(cd.spec_view()),
                None => None,
            },
        );
        match sp {
            Some((ms, p_end)) => {
                assert(res_m.nodata_valid_spec() =~= ms.nodata_valid);
                assert(res_m.cat_overlay_spec() =~= ms.cat_overlay);
                assert(res_m.fg_non_bg_spec() =~= ms.fg_non_bg);
                assert(res_m.outlier_mask_spec() =~= ms.outlier_mask);
                assert(res_m.fg_valid@ =~= ms.fg_valid);
                assert(res_m.spec_view() == ms);
                assert(p_end == reader.pos() as int);
            }
            None => {
                assert(false);
            }
        }
    }
    Ok(res_m)
}

#[verifier::opaque]
pub open spec fn nudge_undithered_fg_loop_spec(
    dt: Rev0Dtype,
    nodata: NodataValue,
    cat_dict: Option<Rev0CategoricalDictView>,
    valid_range: ResolvedValidRange,
    rc0: u64,
    up_cur: Option<u64>,
    dn_cur: Option<u64>,
    rem: nat,
) -> u64
    decreases rem,
{
    if rem == 0 {
        rc0
    } else {
        let next_up = match up_cur {
            Some(u) => match raw_step_next_up_rev0_spec(dt, u) {
                Some(u1) => {
                    if raw_within_valid_range_rev0_spec(dt, u1, valid_range) {
                        Some(u1)
                    } else {
                        None
                    }
                }
                None => None,
            },
            None => None,
        };
        match next_up {
            Some(u1)
                if !is_nodata_raw_rev0_spec(dt, nodata, u1)
                    && !is_semantic_cat_raw_rev0_spec(cat_dict, dt, u1) =>
            {
                u1
            }
            _ => {
                let next_dn = match dn_cur {
                    Some(d) => match raw_step_next_down_rev0_spec(dt, d) {
                        Some(d1) => {
                            if raw_within_valid_range_rev0_spec(dt, d1, valid_range) {
                                Some(d1)
                            } else {
                                None
                            }
                        }
                        None => None,
                    },
                    None => None,
                };
                match next_dn {
                    Some(d1)
                        if !is_nodata_raw_rev0_spec(dt, nodata, d1)
                            && !is_semantic_cat_raw_rev0_spec(cat_dict, dt, d1) =>
                    {
                        d1
                    }
                    _ => {
                        if next_up.is_none() && next_dn.is_none() {
                            rc0
                        } else {
                            nudge_undithered_fg_loop_spec(
                                dt,
                                nodata,
                                cat_dict,
                                valid_range,
                                rc0,
                                next_up,
                                next_dn,
                                (rem - 1) as nat,
                            )
                        }
                    }
                }
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn finalize_lossy_fg_elem_rev0_spec(
    dt: Rev0Dtype,
    nodata: NodataValue,
    cat_dict: Option<Rev0CategoricalDictView>,
    valid_range: ResolvedValidRange,
    has_active_dither: bool,
    raw: u64,
) -> u64 {
    let rc0 = clamp_raw_to_valid_range_spec(dt, raw & dt.width_mask_spec(), valid_range);
    if has_active_dither {
        rc0
    } else if !is_nodata_raw_rev0_spec(dt, nodata, rc0)
        && !is_semantic_cat_raw_rev0_spec(cat_dict, dt, rc0)
    {
        rc0
    } else {
        let max_steps: nat = match cat_dict {
            Some(cd) => {
                if cd.is_semantic_protected {
                    cd.symbols.len() + 2
                } else {
                    2
                }
            }
            None => 2,
        };
        nudge_undithered_fg_loop_spec(
            dt,
            nodata,
            cat_dict,
            valid_range,
            rc0,
            Some(rc0),
            Some(rc0),
            max_steps,
        )
    }
}

fn finalize_lossy_fg_elem_rev0(
    dt: Rev0Dtype,
    nodata: NodataValue,
    cat_dict: &Option<Rev0CategoricalDict>,
    valid_range: ResolvedValidRange,
    has_active_dither: bool,
    raw: u64,
) -> (res: u64)
    requires
        dt.is_canonical_spec(),
        valid_range.wf(dt),
        match cat_dict {
            Some(cd) => cd.wf(dt),
            None => true,
        },
    ensures
        (res & dt.width_mask_spec()) == res,
        res == finalize_lossy_fg_elem_rev0_spec(
            dt,
            nodata,
            match cat_dict {
                Some(cd) => Some(cd.spec_view()),
                None => None,
            },
            valid_range,
            has_active_dither,
            raw,
        ),
{
    proof { reveal(finalize_lossy_fg_elem_rev0_spec); }
    let wm = dt.width_mask();
    let rc0 = clamp_raw_to_valid_range(dt, raw & wm, valid_range);
    if has_active_dither {
        return rc0;
    }
    if !is_nodata_raw_rev0(dt, nodata, rc0) && !is_semantic_cat_raw_rev0(cat_dict, dt, rc0) {
        return rc0;
    }
    let ghost cd_view = match cat_dict {
        Some(cd) => Some(cd.spec_view()),
        None => None,
    };
    let max_steps: usize = match cat_dict {
        Some(cd) => {
            if cd.is_semantic_protected {
                cd.symbols.len() + 2
            } else {
                2
            }
        }
        None => 2,
    };
    let ghost init_res = nudge_undithered_fg_loop_spec(
        dt, nodata, cd_view, valid_range, rc0, Some(rc0), Some(rc0), max_steps as nat,
    );
    let mut up_cur: Option<u64> = Some(rc0);
    let mut dn_cur: Option<u64> = Some(rc0);
    let mut rem: usize = max_steps;
    while rem > 0
        invariant
            dt.is_canonical_spec(),
            valid_range.wf(dt),
            match cat_dict {
                Some(cd) => cd.wf(dt),
                None => true,
            },
            (rc0 & wm) == rc0,
            wm == dt.width_mask_spec(),
            cd_view == (match cat_dict {
                Some(cd) => Some(cd.spec_view()),
                None => None,
            }),
            match up_cur {
                Some(u) => (u & wm) == u,
                None => true,
            },
            match dn_cur {
                Some(d) => (d & wm) == d,
                None => true,
            },
            init_res == finalize_lossy_fg_elem_rev0_spec(
                dt, nodata, cd_view, valid_range, has_active_dither, raw,
            ),
            init_res == nudge_undithered_fg_loop_spec(
                dt, nodata, cd_view, valid_range, rc0, up_cur, dn_cur, rem as nat,
            ),
        decreases rem,
    {
        let ghost pre_up = up_cur;
        let ghost pre_dn = dn_cur;
        let ghost pre_rem = rem;
        let next_up: Option<u64> = match up_cur {
            Some(u) => match raw_step_next_up_rev0(dt, u) {
                Some(u1) => {
                    if raw_within_valid_range_rev0(dt, u1, valid_range) {
                        Some(u1)
                    } else {
                        None
                    }
                }
                None => None,
            },
            None => None,
        };
        if let Some(u1) = next_up {
            if !is_nodata_raw_rev0(dt, nodata, u1) && !is_semantic_cat_raw_rev0(cat_dict, dt, u1) {
                proof {
                    reveal_with_fuel(nudge_undithered_fg_loop_spec, 2);
                    assert(nudge_undithered_fg_loop_spec(
                        dt, nodata, cd_view, valid_range, rc0, pre_up, pre_dn, pre_rem as nat,
                    ) == u1);
                    assert(u1 == init_res);
                }
                return u1;
            }
        }
        let next_dn: Option<u64> = match dn_cur {
            Some(d) => match raw_step_next_down_rev0(dt, d) {
                Some(d1) => {
                    if raw_within_valid_range_rev0(dt, d1, valid_range) {
                        Some(d1)
                    } else {
                        None
                    }
                }
                None => None,
            },
            None => None,
        };
        if let Some(d1) = next_dn {
            if !is_nodata_raw_rev0(dt, nodata, d1) && !is_semantic_cat_raw_rev0(cat_dict, dt, d1) {
                proof {
                    reveal_with_fuel(nudge_undithered_fg_loop_spec, 2);
                    assert(nudge_undithered_fg_loop_spec(
                        dt, nodata, cd_view, valid_range, rc0, pre_up, pre_dn, pre_rem as nat,
                    ) == d1);
                    assert(d1 == init_res);
                }
                return d1;
            }
        }
        if next_up.is_none() && next_dn.is_none() {
            proof {
                reveal_with_fuel(nudge_undithered_fg_loop_spec, 2);
                assert(nudge_undithered_fg_loop_spec(
                    dt, nodata, cd_view, valid_range, rc0, pre_up, pre_dn, pre_rem as nat,
                ) == rc0);
                assert(rc0 == init_res);
            }
            return rc0;
        }
        up_cur = next_up;
        dn_cur = next_dn;
        rem -= 1;
        proof {
            reveal_with_fuel(nudge_undithered_fg_loop_spec, 2);
            assert(nudge_undithered_fg_loop_spec(
                dt, nodata, cd_view, valid_range, rc0, pre_up, pre_dn, pre_rem as nat,
            ) == nudge_undithered_fg_loop_spec(
                dt, nodata, cd_view, valid_range, rc0, up_cur, dn_cur, rem as nat,
            ));
        }
    }
    proof {
        reveal_with_fuel(nudge_undithered_fg_loop_spec, 2);
        assert(nudge_undithered_fg_loop_spec(
            dt, nodata, cd_view, valid_range, rc0, up_cur, dn_cur, 0,
        ) == rc0);
        assert(rc0 == init_res);
    }
    rc0
}

#[verifier::opaque]
pub open spec fn assemble_lossy_output_loop_spec(
    dt: Rev0Dtype,
    nodata: NodataValue,
    cat_dict: Option<Rev0CategoricalDictView>,
    valid_range: ResolvedValidRange,
    has_active_dither: bool,
    nodata_valid: Seq<bool>,
    is_float_nan_noncanon: bool,
    nan_payloads: Seq<u64>,
    cat_overlay: Seq<Option<u64>>,
    bg_or_nd: u64,
    fg_non_bg: Seq<bool>,
    outlier_mask: Seq<bool>,
    pt_words: Seq<u64>,
    fg_recon_raw: Seq<u64>,
    default_nd: u64,
    wm: u64,
    i: nat,
    nan_i: usize,
    pt_i: usize,
    n: usize,
    acc: Seq<u64>,
) -> Option<Seq<u64>>
    decreases (n as nat) - i,
{
    if i >= n as nat {
        Some(acc)
    } else if !nodata_valid[i as int] {
        if is_float_nan_noncanon {
            if (nan_i as int) >= nan_payloads.len() {
                None
            } else {
                assemble_lossy_output_loop_spec(
                    dt,
                    nodata,
                    cat_dict,
                    valid_range,
                    has_active_dither,
                    nodata_valid,
                    is_float_nan_noncanon,
                    nan_payloads,
                    cat_overlay,
                    bg_or_nd,
                    fg_non_bg,
                    outlier_mask,
                    pt_words,
                    fg_recon_raw,
                    default_nd,
                    wm,
                    i + 1,
                    (nan_i + 1) as usize,
                    pt_i,
                    n,
                    acc.push(nan_payloads[nan_i as int] & wm),
                )
            }
        } else {
            assemble_lossy_output_loop_spec(
                dt,
                nodata,
                cat_dict,
                valid_range,
                has_active_dither,
                nodata_valid,
                is_float_nan_noncanon,
                nan_payloads,
                cat_overlay,
                bg_or_nd,
                fg_non_bg,
                outlier_mask,
                pt_words,
                fg_recon_raw,
                default_nd,
                wm,
                i + 1,
                nan_i,
                pt_i,
                n,
                acc.push(default_nd & wm),
            )
        }
    } else {
        match cat_overlay[i as int] {
            Some(cr) => assemble_lossy_output_loop_spec(
                dt,
                nodata,
                cat_dict,
                valid_range,
                has_active_dither,
                nodata_valid,
                is_float_nan_noncanon,
                nan_payloads,
                cat_overlay,
                bg_or_nd,
                fg_non_bg,
                outlier_mask,
                pt_words,
                fg_recon_raw,
                default_nd,
                wm,
                i + 1,
                nan_i,
                pt_i,
                n,
                acc.push(cr & wm),
            ),
            None => {
                if !fg_non_bg[i as int] {
                    assemble_lossy_output_loop_spec(
                        dt,
                        nodata,
                        cat_dict,
                        valid_range,
                        has_active_dither,
                        nodata_valid,
                        is_float_nan_noncanon,
                        nan_payloads,
                        cat_overlay,
                        bg_or_nd,
                        fg_non_bg,
                        outlier_mask,
                        pt_words,
                        fg_recon_raw,
                        default_nd,
                        wm,
                        i + 1,
                        nan_i,
                        pt_i,
                        n,
                        acc.push(bg_or_nd & wm),
                    )
                } else if outlier_mask[i as int] {
                    if (pt_i as int) >= pt_words.len() {
                        None
                    } else {
                        let pt = pt_words[pt_i as int] & wm;
                        assemble_lossy_output_loop_spec(
                            dt,
                            nodata,
                            cat_dict,
                            valid_range,
                            has_active_dither,
                            nodata_valid,
                            is_float_nan_noncanon,
                            nan_payloads,
                            cat_overlay,
                            bg_or_nd,
                            fg_non_bg,
                            outlier_mask,
                            pt_words,
                            fg_recon_raw,
                            default_nd,
                            wm,
                            i + 1,
                            nan_i,
                            (pt_i + 1) as usize,
                            n,
                            acc.push(clamp_raw_to_valid_range_spec(dt, pt, valid_range)),
                        )
                    }
                } else {
                    let rh = fg_recon_raw[i as int] & wm;
                    assemble_lossy_output_loop_spec(
                        dt,
                        nodata,
                        cat_dict,
                        valid_range,
                        has_active_dither,
                        nodata_valid,
                        is_float_nan_noncanon,
                        nan_payloads,
                        cat_overlay,
                        bg_or_nd,
                        fg_non_bg,
                        outlier_mask,
                        pt_words,
                        fg_recon_raw,
                        default_nd,
                        wm,
                        i + 1,
                        nan_i,
                        pt_i,
                        n,
                        acc.push(finalize_lossy_fg_elem_rev0_spec(
                            dt,
                            nodata,
                            cat_dict,
                            valid_range,
                            has_active_dither,
                            rh,
                        )),
                    )
                }
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn assemble_lossy_output_rev0_spec(
    n: usize,
    dt: Rev0Dtype,
    nodata: NodataValue,
    cat_dict: Option<Rev0CategoricalDictView>,
    valid_range: ResolvedValidRange,
    has_active_dither: bool,
    masks: Rev0LossyMasksSpec,
    fg_recon_raw: Seq<u64>,
) -> Option<Seq<u64>> {
    let wm = dt.width_mask_spec();
    let def_nd = default_nodata_bits_rev0_spec(dt, nodata);
    let bg_or_nd: u64 = match masks.bg_raw {
        Some(b) => clamp_raw_to_valid_range_spec(dt, b & wm, valid_range),
        None => def_nd,
    };
    let is_fn_nc = dt.is_float_spec() && matches!(nodata, NodataValue::FloatNaN) && !masks.all_canon;
    assemble_lossy_output_loop_spec(
        dt,
        nodata,
        cat_dict,
        valid_range,
        has_active_dither,
        masks.nodata_valid,
        is_fn_nc,
        masks.nan_payloads,
        masks.cat_overlay,
        bg_or_nd,
        masks.fg_non_bg,
        masks.outlier_mask,
        masks.pt_words,
        fg_recon_raw,
        def_nd,
        wm,
        0,
        0,
        0,
        n,
        Seq::empty(),
    )
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
fn assemble_lossy_output_rev0(
    n: usize,
    dt: Rev0Dtype,
    nodata: NodataValue,
    cat_dict: &Option<Rev0CategoricalDict>,
    valid_range: ResolvedValidRange,
    has_active_dither: bool,
    masks: &Rev0LossyMasks,
    fg_recon_raw: Vec<u64>,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        dt.is_canonical_spec(),
        valid_range.wf(dt),
        match cat_dict {
            Some(cd) => cd.wf(dt),
            None => true,
        },
        masks.wf(n),
        fg_recon_raw@.len() == n,
    ensures
        match res {
            Ok(out) => {
                out@.len() == n
                && (forall|k: int| 0 <= k < n ==> (#[trigger] out@[k] & dt.width_mask_spec()) == out@[k])
                && assemble_lossy_output_rev0_spec(
                    n,
                    dt,
                    nodata,
                    match cat_dict {
                        Some(cd) => Some(cd.spec_view()),
                        None => None,
                    },
                    valid_range,
                    has_active_dither,
                    masks.spec_view(),
                    fg_recon_raw@,
                ) == Some(out@)
            }
            Err(_) => {
                assemble_lossy_output_rev0_spec(
                    n,
                    dt,
                    nodata,
                    match cat_dict {
                        Some(cd) => Some(cd.spec_view()),
                        None => None,
                    },
                    valid_range,
                    has_active_dither,
                    masks.spec_view(),
                    fg_recon_raw@,
                ).is_none()
            }
        },
{
    proof { reveal(assemble_lossy_output_rev0_spec); }
    let ghost orig_fg: Seq<u64> = fg_recon_raw@;
    let mut buf: Vec<u64> = fg_recon_raw;
    let wm = dt.width_mask();
    let default_nd = default_nodata_bits_rev0(dt, nodata);
    let bg_or_nd: u64 = match masks.bg_raw {
        Some(b) => clamp_raw_to_valid_range(dt, b & wm, valid_range),
        None => default_nd,
    };
    let is_fn_nc = dt.is_float() && matches!(nodata, NodataValue::FloatNaN) && !masks.all_canon;
    let ghost cd_view = match cat_dict {
        Some(cd) => Some(cd.spec_view()),
        None => None,
    };
    let ghost init_a = assemble_lossy_output_loop_spec(
        dt,
        nodata,
        cd_view,
        valid_range,
        has_active_dither,
        masks.nodata_valid_spec(),
        is_fn_nc,
        masks.nan_payloads@,
        masks.cat_overlay_spec(),
        bg_or_nd,
        masks.fg_non_bg_spec(),
        masks.outlier_mask_spec(),
        masks.pt_words@,
        orig_fg,
        default_nd,
        wm,
        0,
        0,
        0,
        n,
        Seq::empty(),
    );
    proof { assert(buf@.subrange(0, 0) =~= Seq::empty()); }
    if masks.nodata_valid.is_none()
        && masks.cat_overlay.is_none()
        && masks.fg_non_bg.is_none()
        && masks.outlier_mask.is_none()
        && valid_range.is_none()
        && has_active_dither
    {
        let mut i: usize = 0;
        while i < n
            invariant
                0 <= i <= n,
                dt.is_canonical_spec(),
                valid_range.wf(dt),
                valid_range.min_raw.is_none() && valid_range.max_raw.is_none(),
                has_active_dither,
                masks.wf(n),
                masks.nodata_valid.is_none(),
                masks.cat_overlay.is_none(),
                masks.fg_non_bg.is_none(),
                masks.outlier_mask.is_none(),
                wm == dt.width_mask_spec(),
                orig_fg == fg_recon_raw@,
                orig_fg.len() == n,
                buf@.len() == n,
                forall|k: int| i <= k < n ==> buf@[k] == orig_fg[k],
                forall|k: int| 0 <= k < i ==> (#[trigger] buf@[k] & wm) == buf@[k],
                init_a
                    == assemble_lossy_output_loop_spec(
                        dt,
                        nodata,
                        cd_view,
                        valid_range,
                        has_active_dither,
                        masks.nodata_valid_spec(),
                        is_fn_nc,
                        masks.nan_payloads@,
                        masks.cat_overlay_spec(),
                        bg_or_nd,
                        masks.fg_non_bg_spec(),
                        masks.outlier_mask_spec(),
                        masks.pt_words@,
                        orig_fg,
                        default_nd,
                        wm,
                        i as nat,
                        0,
                        0,
                        n,
                        buf@.subrange(0, i as int),
                    ),
                init_a
                    == assemble_lossy_output_rev0_spec(
                        n,
                        dt,
                        nodata,
                        cd_view,
                        valid_range,
                        has_active_dither,
                        masks.spec_view(),
                        orig_fg,
                    ),
            decreases n - i,
        {
            let ghost pre_o = buf@.subrange(0, i as int);
            let fg_i = buf[i];
            let v_raw = fg_i & wm;
            buf.set(i, v_raw);
            proof {
                assert(((fg_i & wm) & wm) == (fg_i & wm)) by (bit_vector);
                assert(buf@.subrange(0, (i + 1) as int) =~= pre_o.push(v_raw));
                reveal(finalize_lossy_fg_elem_rev0_spec);
                reveal(crate::rev0_prim::clamp_raw_to_valid_range_spec);
                assert(finalize_lossy_fg_elem_rev0_spec(
                    dt, nodata, cd_view, valid_range, has_active_dither, v_raw,
                ) == v_raw);
                assert(assemble_lossy_output_loop_spec(
                    dt, nodata, cd_view, valid_range, has_active_dither,
                    masks.nodata_valid_spec(), is_fn_nc, masks.nan_payloads@,
                    masks.cat_overlay_spec(), bg_or_nd, masks.fg_non_bg_spec(),
                    masks.outlier_mask_spec(), masks.pt_words@, orig_fg, default_nd, wm,
                    i as nat, 0, 0, n, pre_o,
                ) == assemble_lossy_output_loop_spec(
                    dt, nodata, cd_view, valid_range, has_active_dither,
                    masks.nodata_valid_spec(), is_fn_nc, masks.nan_payloads@,
                    masks.cat_overlay_spec(), bg_or_nd, masks.fg_non_bg_spec(),
                    masks.outlier_mask_spec(), masks.pt_words@, orig_fg, default_nd, wm,
                    (i + 1) as nat, 0, 0, n, buf@.subrange(0, (i + 1) as int),
                )) by { reveal(assemble_lossy_output_loop_spec); };
            }
            i += 1;
        }
        proof {
            assert(buf@.subrange(0, n as int) =~= buf@);
            assert(assemble_lossy_output_loop_spec(
                dt, nodata, cd_view, valid_range, has_active_dither,
                masks.nodata_valid_spec(), is_fn_nc, masks.nan_payloads@,
                masks.cat_overlay_spec(), bg_or_nd, masks.fg_non_bg_spec(),
                masks.outlier_mask_spec(), masks.pt_words@, orig_fg, default_nd, wm,
                n as nat, 0, 0, n, buf@,
            ) == Some(buf@)) by { reveal(assemble_lossy_output_loop_spec); };
        }
        return Ok(buf);
    }
    let mut nan_i: usize = 0;
    let mut pt_i: usize = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            nan_i <= i,
            pt_i <= i,
            dt.is_canonical_spec(),
            valid_range.wf(dt),
            match cat_dict {
                Some(cd) => cd.wf(dt),
                None => true,
            },
            cd_view == (match cat_dict {
                Some(cd) => Some(cd.spec_view()),
                None => None,
            }),
            wm == dt.width_mask_spec(),
            masks.wf(n),
            orig_fg == fg_recon_raw@,
            orig_fg.len() == n,
            buf@.len() == n,
            forall|k: int| i <= k < n ==> buf@[k] == orig_fg[k],
            forall|k: int| 0 <= k < i ==> (#[trigger] buf@[k] & wm) == buf@[k],
            init_a
                == assemble_lossy_output_loop_spec(
                    dt,
                    nodata,
                    cd_view,
                    valid_range,
                    has_active_dither,
                    masks.nodata_valid_spec(),
                    is_fn_nc,
                    masks.nan_payloads@,
                    masks.cat_overlay_spec(),
                    bg_or_nd,
                    masks.fg_non_bg_spec(),
                    masks.outlier_mask_spec(),
                    masks.pt_words@,
                    orig_fg,
                    default_nd,
                    wm,
                    i as nat,
                    nan_i,
                    pt_i,
                    n,
                    buf@.subrange(0, i as int),
                ),
            init_a
                == assemble_lossy_output_rev0_spec(
                    n,
                    dt,
                    nodata,
                    cd_view,
                    valid_range,
                    has_active_dither,
                    masks.spec_view(),
                    orig_fg,
                ),
        decreases n - i,
    {
        let ghost pre_o = buf@.subrange(0, i as int);
        let ghost pre_ni = nan_i;
        let ghost pre_pi = pt_i;
        let nv_i: bool = match &masks.nodata_valid {
            Some(nv) => nv[i],
            None => true,
        };
        let v_raw: u64 = if !nv_i {
            if is_fn_nc {
                if nan_i >= masks.nan_payloads.len() {
                    proof {
                        assert(assemble_lossy_output_loop_spec(
                            dt, nodata, cd_view, valid_range, has_active_dither,
                            masks.nodata_valid_spec(), is_fn_nc, masks.nan_payloads@,
                            masks.cat_overlay_spec(), bg_or_nd, masks.fg_non_bg_spec(),
                            masks.outlier_mask_spec(), masks.pt_words@, orig_fg, default_nd, wm,
                            i as nat, pre_ni, pre_pi, n, pre_o,
                        ).is_none()) by { reveal(assemble_lossy_output_loop_spec); };
                    }
                    return Err(LpcodecError::TruncatedInput);
                }
                let np_raw = masks.nan_payloads[nan_i];
                let np = np_raw & wm;
                nan_i += 1;
                proof { assert(((np_raw & wm) & wm) == (np_raw & wm)) by (bit_vector); }
                np
            } else {
                let d = default_nd & wm;
                proof { assert(((default_nd & wm) & wm) == (default_nd & wm)) by (bit_vector); }
                d
            }
        } else {
            let co_i: Option<u64> = match &masks.cat_overlay {
                Some(co) => co[i],
                None => None,
            };
            match co_i {
                Some(cr) => {
                    let c = cr & wm;
                    proof { assert(((cr & wm) & wm) == (cr & wm)) by (bit_vector); }
                    c
                }
                None => {
                    let fnb_i: bool = match &masks.fg_non_bg {
                        Some(fnb) => fnb[i],
                        None => nv_i,
                    };
                    let om_i: bool = match &masks.outlier_mask {
                        Some(om) => om[i],
                        None => false,
                    };
                    if !fnb_i {
                        let b = bg_or_nd & wm;
                        proof { assert(((bg_or_nd & wm) & wm) == (bg_or_nd & wm)) by (bit_vector); }
                        b
                    } else if om_i {
                        if pt_i >= masks.pt_words.len() {
                            proof {
                                assert(assemble_lossy_output_loop_spec(
                                    dt, nodata, cd_view, valid_range, has_active_dither,
                                    masks.nodata_valid_spec(), is_fn_nc,
                                    masks.nan_payloads@, masks.cat_overlay_spec(), bg_or_nd,
                                    masks.fg_non_bg_spec(), masks.outlier_mask_spec(), masks.pt_words@,
                                    orig_fg, default_nd, wm, i as nat, pre_ni, pre_pi, n,
                                    pre_o,
                                ).is_none()) by { reveal(assemble_lossy_output_loop_spec); };
                            }
                            return Err(LpcodecError::TruncatedInput);
                        }
                        let pt = masks.pt_words[pt_i] & wm;
                        pt_i += 1;
                        clamp_raw_to_valid_range(dt, pt, valid_range)
                    } else {
                        let fg_i = buf[i];
                        let rh = fg_i & wm;
                        proof { assert(((fg_i & wm) & wm) == (fg_i & wm)) by (bit_vector); }
                        finalize_lossy_fg_elem_rev0(
                            dt,
                            nodata,
                            cat_dict,
                            valid_range,
                            has_active_dither,
                            rh,
                        )
                    }
                }
            }
        };
        buf.set(i, v_raw);
        proof {
            assert(buf@.subrange(0, (i + 1) as int) =~= pre_o.push(v_raw));
            assert(assemble_lossy_output_loop_spec(
                dt, nodata, cd_view, valid_range, has_active_dither,
                masks.nodata_valid_spec(), is_fn_nc, masks.nan_payloads@,
                masks.cat_overlay_spec(), bg_or_nd, masks.fg_non_bg_spec(),
                masks.outlier_mask_spec(), masks.pt_words@, orig_fg, default_nd, wm,
                i as nat, pre_ni, pre_pi, n, pre_o,
            ) == assemble_lossy_output_loop_spec(
                dt, nodata, cd_view, valid_range, has_active_dither,
                masks.nodata_valid_spec(), is_fn_nc, masks.nan_payloads@,
                masks.cat_overlay_spec(), bg_or_nd, masks.fg_non_bg_spec(),
                masks.outlier_mask_spec(), masks.pt_words@, orig_fg, default_nd, wm,
                (i + 1) as nat, nan_i, pt_i, n, buf@.subrange(0, (i + 1) as int),
            )) by { reveal(assemble_lossy_output_loop_spec); };
        }
        i += 1;
    }
    proof {
        assert(buf@.subrange(0, n as int) =~= buf@);
        assert(assemble_lossy_output_loop_spec(
            dt, nodata, cd_view, valid_range, has_active_dither,
            masks.nodata_valid_spec(), is_fn_nc, masks.nan_payloads@,
            masks.cat_overlay_spec(), bg_or_nd, masks.fg_non_bg_spec(),
            masks.outlier_mask_spec(), masks.pt_words@, orig_fg, default_nd, wm,
            n as nat, nan_i, pt_i, n, buf@,
        ) == Some(buf@)) by { reveal(assemble_lossy_output_loop_spec); };
    }
    Ok(buf)
}

#[verifier::opaque]
pub open spec fn float_rel_wire_from_q_spec(
    v: i64,
    mag_mask_s: u64,
    drop: u32,
    sign_shift: u32,
) -> u64 {
    if v >= 0 {
        (((v as u64) & mag_mask_s) << drop) as u64
    } else {
        ((1u64 << sign_shift) | ((((!v) as u64) & mag_mask_s) << drop)) as u64
    }
}

#[inline]
fn float_rel_wire_from_q_exec(
    v: i64,
    mag_mask_s: u64,
    drop: u32,
    sign_shift: u32,
) -> (res: u64)
    requires
        drop < 64,
        sign_shift < 64,
    ensures
        res == float_rel_wire_from_q_spec(v, mag_mask_s, drop, sign_shift),
{
    proof { reveal(float_rel_wire_from_q_spec); }
    #[cfg_attr(verus_only, verifier::truncate)]
    let vu = v as u64;
    if v >= 0 {
        (vu & mag_mask_s) << drop
    } else {
        #[cfg_attr(verus_only, verifier::truncate)]
        let nvu = (!v) as u64;
        (1u64 << sign_shift) | ((nvu & mag_mask_s) << drop)
    }
}

#[verifier::opaque]
pub open spec fn decode_lossy_float_rel_fg_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    eff_shape: Seq<usize>,
    dt: Rev0Dtype,
    nodata: NodataValue,
    keepbits: u32,
    fg_valid: Seq<bool>,
    r64_perm_opt: Option<Seq<u64>>,
) -> Option<(Seq<u64>, int)> {
    if !dt.is_float_spec() {
        None
    } else {
        match (dt.to_base_dtype_spec(), r64_perm_opt) {
            (Some(fdt), Some(r64s)) => {
                let fw = fdt.bit_width_spec();
                let m = mantissa_bits_spec(fdt);
                if keepbits == 0 || keepbits >= m || m >= fw {
                    None
                } else {
                    let drop: u32 = (m - keepbits) as u32;
                    let q_width: u32 = (fw - drop) as u32;
                    if q_width < 2 || q_width > 64 {
                        None
                    } else {
                        let has_any_inv = has_any_false_loop_spec(fg_valid, 0);
                        let sgk_opt: Option<(bool, int)> = if has_any_inv {
                            if pos < 0 || pos + 1 > bb.len() {
                                None
                            } else {
                                Some((bb[pos] != 0, pos + 1))
                            }
                        } else {
                            Some((false, pos))
                        };
                        match sgk_opt {
                            None => None,
                            Some((sgk, p1)) => match decode_lp_cascade_rev0_spec(
                                bb, p1, eff_shape, fg_valid, q_width, sgk, false,
                            ) {
                                None => None,
                                Some((q_perm, p2)) => {
                                    let qw1: u32 = (q_width - 1) as u32;
                                    let mag_mask_s: u64 = ((1u64 << qw1) - 1) as u64;
                                    let sign_shift: u32 = (fw - 1) as u32;
                                    let out = Seq::new(n as nat, |i: int| {
                                        let wire = float_rel_wire_from_q_spec(
                                            q_perm[i],
                                            mag_mask_s,
                                            drop,
                                            sign_shift,
                                        );
                                        float_rel_dither_recon_spec(
                                            fdt, nodata, wire, drop, r64s[i],
                                        )
                                    });
                                    Some((out, p2))
                                }
                            },
                        }
                    }
                }
            }
            _ => None,
        }
    }
}

fn decode_lossy_float_rel_fg_exec(
    reader: &mut BitReader<'_>,
    n: usize,
    eff_shape: &[usize],
    dt: Rev0Dtype,
    nodata: NodataValue,
    keepbits: u32,
    fg_valid: &[bool],
    r64_perm_opt: Option<Vec<u64>>,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        eff_shape@.len() <= 15,
        fg_valid@.len() == n,
        n as nat == shape_prod_spec(eff_shape@, eff_shape@.len() as int),
        match r64_perm_opt {
            Some(rv) => rv@.len() == n,
            None => true,
        },
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(out) => {
                out@.len() == n
                && decode_lossy_float_rel_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    dt,
                    nodata,
                    keepbits,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ) == Some((out@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_lossy_float_rel_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    dt,
                    nodata,
                    keepbits,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_lossy_float_rel_fg_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    if !dt.is_float() {
        return Err(LpcodecError::InvalidHeader("float_rel on integer dtype"));
    }
    let fdt = match dt.to_base_dtype() {
        Some(f) => f,
        None => return Err(LpcodecError::InvalidHeader("float_rel on integer dtype")),
    };
    let r64s = match r64_perm_opt {
        Some(rv) => rv,
        None => return Err(LpcodecError::InvalidHeader("missing chunk_key for float_rel")),
    };
    let fw = fdt.bit_width();
    let m = mantissa_bits(fdt);
    if keepbits == 0 || keepbits >= m || m >= fw {
        return Err(LpcodecError::InvalidHeader("invalid float_rel keepbits"));
    }
    let drop: u32 = m - keepbits;
    let q_width: u32 = fw - drop;
    if q_width < 2 || q_width > 64 {
        return Err(LpcodecError::InvalidHeader("invalid float_rel q_width"));
    }
    let inv_pair = clone_and_has_any_false_exec(fg_valid);
    let has_any_inv = inv_pair.0;
    let fg_copy = inv_pair.1;
    let short_gap_kalman = if has_any_inv { reader.read_bit()? } else { false };
    let q_perm = decode_lp_cascade_rev0(
        reader,
        eff_shape,
        fg_copy,
        q_width,
        short_gap_kalman,
        false,
    )?;
    let qw1: u32 = q_width - 1;
    proof {
        assert((1u64 << qw1) >= 1u64) by (bit_vector)
            requires 1u32 <= qw1 <= 63u32;
    }
    let mag_mask_s: u64 = (1u64 << qw1) - 1;
    let sign_shift: u32 = fw - 1;
    let mut fg_recon_raw: Vec<u64> = r64s;
    let ghost orig_r64: Seq<u64> = fg_recon_raw@;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            fdt.is_float_spec(),
            q_perm@.len() == n,
            orig_r64.len() == n,
            fg_recon_raw@.len() == n,
            drop == mantissa_bits_spec(fdt) - keepbits,
            1 <= drop < mantissa_bits_spec(fdt),
            mantissa_bits_spec(fdt) == crate::quant::float_mant_bits_spec(fdt),
            sign_shift < 64,
            forall|k: int| i <= k < n ==> fg_recon_raw@[k] == orig_r64[k],
            forall|k: int| 0 <= k < i ==> #[trigger] fg_recon_raw@[k] == float_rel_dither_recon_spec(
                fdt,
                nodata,
                float_rel_wire_from_q_spec(q_perm@[k], mag_mask_s, drop, sign_shift),
                drop,
                orig_r64[k],
            ),
        decreases n - i,
    {
        let wire = float_rel_wire_from_q_exec(q_perm[i], mag_mask_s, drop, sign_shift);
        let rec = float_rel_dither_recon(fdt, nodata, wire, drop, fg_recon_raw[i]);
        fg_recon_raw.set(i, rec);
        i += 1;
    }
    proof {
        assert(fg_recon_raw@ =~= Seq::new(n as nat, |k: int| {
            let wire = float_rel_wire_from_q_spec(q_perm@[k], mag_mask_s, drop, sign_shift);
            float_rel_dither_recon_spec(fdt, nodata, wire, drop, r64s@[k])
        }));
    }
    Ok(fg_recon_raw)
}

#[verifier::opaque]
pub open spec fn decode_lossy_shot_compand_fg_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    eff_shape: Seq<usize>,
    eff_strides: Seq<usize>,
    dt: Rev0Dtype,
    scale_sub_bits: u64,
    b_bits: u32,
    keepbits: u32,
    q_knee: u64,
    fg_valid: Seq<bool>,
    r64_perm_opt: Option<Seq<u64>>,
) -> Option<(Seq<u64>, int)> {
    if !dt.is_float_spec() {
        None
    } else {
        match dt.to_base_dtype_spec() {
            None => None,
            Some(fdt) => {
                let m = mantissa_bits_spec(fdt);
                let w = dt.bit_width_spec();
                if keepbits > m || b_bits == 0 || b_bits > 16 || q_knee == 0 || q_knee >= (1u64 << 44) {
                    None
                } else {
                    let drop: u32 = (m - keepbits) as u32;
                    let sh_k: u32 = (b_bits + 1) as u32;
                    let w1: u32 = (w - 1) as u32;
                    let mag_mask: u64 = ((1u64 << w1) - 1) as u64;
                    let qk_shifted: i64 = ((q_knee as i128) << sh_k) as i64;
                    let x_knee_raw: u64 = soft_ieee_mul_i64_spec(qk_shifted, scale_sub_bits, fdt) & mag_mask;
                    let u_q8_perm = Seq::new(n as nat, |i: int| {
                        if fg_valid[i] {
                            match r64_perm_opt {
                                Some(r64s) => dyadic_u_odd_to_q8_rev0_spec(
                                    dither_dyadic_odd_top_rev0_spec(r64s[i], b_bits),
                                    b_bits,
                                ),
                                None => 0i64,
                            }
                        } else {
                            0i64
                        }
                    });
                    match decode_q_adaptive_rev0_spec(
                        bb,
                        pos,
                        u_q8_perm,
                        fg_valid,
                        eff_shape,
                        eff_strides,
                        Rev0DitherScaleSpec::Uniform,
                    ) {
                        None => None,
                        Some((q_perm, p1)) => {
                            let use_dither = r64_perm_opt.is_some();
                            let out = Seq::new(n as nat, |i: int| {
                                let r64 = match r64_perm_opt {
                                    Some(rv) => rv[i],
                                    None => 0u64,
                                };
                                compand_dither_recon_raw_spec(
                                    fdt,
                                    q_perm[i],
                                    scale_sub_bits,
                                    b_bits,
                                    drop,
                                    q_knee,
                                    x_knee_raw,
                                    use_dither,
                                    r64,
                                )
                            });
                            Some((out, p1))
                        }
                    }
                }
            }
        }
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
fn decode_lossy_shot_compand_fg_exec(
    reader: &mut BitReader<'_>,
    n: usize,
    eff_shape: &[usize],
    eff_strides: &[usize],
    dt: Rev0Dtype,
    scale_sub_bits: u64,
    b_bits: u32,
    keepbits: u32,
    q_knee: u64,
    fg_valid: &[bool],
    r64_perm_opt: Option<Vec<u64>>,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        eff_shape@.len() == eff_strides@.len(),
        eff_shape@.len() <= 15,
        fg_valid@.len() == n,
        n as nat == shape_prod_spec(eff_shape@, eff_shape@.len() as int),
        forall|a: int| #![trigger eff_strides@[a]] 0 <= a < eff_strides@.len() ==>
            1 <= (eff_strides@[a] as nat) <= (n as nat) + 1,
        match r64_perm_opt {
            Some(rv) => rv@.len() == n,
            None => true,
        },
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(out) => {
                out@.len() == n
                && decode_lossy_shot_compand_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    scale_sub_bits,
                    b_bits,
                    keepbits,
                    q_knee,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ) == Some((out@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_lossy_shot_compand_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    scale_sub_bits,
                    b_bits,
                    keepbits,
                    q_knee,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ).is_none()
            }
        },
{
    proof { reveal(decode_lossy_shot_compand_fg_spec); }
    if !dt.is_float() {
        return Err(LpcodecError::InvalidHeader("shot_compand on integer dtype"));
    }
    let fdt = match dt.to_base_dtype() {
        Some(f) => f,
        None => return Err(LpcodecError::InvalidHeader("shot_compand on integer dtype")),
    };
    let m = mantissa_bits(fdt);
    let w = dt.bit_width();
    if keepbits > m || b_bits == 0 || b_bits > 16 || q_knee == 0 || q_knee >= (1u64 << 44) {
        return Err(LpcodecError::InvalidHeader("invalid shot_compand parameters"));
    }
    let drop: u32 = m - keepbits;
    let sh_k: u32 = b_bits + 1;
    let w1: u32 = w - 1;
    proof {
        assert((1u64 << w1) >= 1u64) by (bit_vector)
            requires w1 <= 63u32;
        assert(q_knee <= 0x1000_0000_0000u64 && sh_k <= 17u32
            ==> ((q_knee as i128) << sh_k) <= 0x2000_0000_0000_0000i128)
            by (bit_vector);
    }
    let mag_mask: u64 = (1u64 << w1) - 1;
    #[cfg_attr(verus_only, verifier::truncate)]
    let qk_shifted: i64 = ((q_knee as i128) << sh_k) as i64;
    let x_knee_raw: u64 = soft_ieee_mul_i64(qk_shifted, scale_sub_bits, fdt) & mag_mask;

    let ghost opt_r64 = match &r64_perm_opt {
        Some(rv) => Some(rv@),
        None => None,
    };
    let mut u_q8_perm: Vec<i16> = Vec::with_capacity(n);
    let mut i0: usize = 0;
    while i0 < n
        invariant
            0 <= i0 <= n,
            fg_valid@.len() == n,
            1 <= b_bits <= 16,
            match r64_perm_opt {
                Some(rv) => rv@.len() == n && opt_r64 == Some(rv@),
                None => opt_r64.is_none(),
            },
            u_q8_perm@.len() == i0,
            forall|k: int| 0 <= k < i0 ==> (#[trigger] u_q8_perm@[k] as i64) == (
                if fg_valid@[k] {
                    match opt_r64 {
                        Some(r64s) => dyadic_u_odd_to_q8_rev0_spec(
                            dither_dyadic_odd_top_rev0_spec(r64s[k], b_bits),
                            b_bits,
                        ),
                        None => 0i64,
                    }
                } else {
                    0i64
                }
            ),
        decreases n - i0,
    {
        let u_i: i64 = if fg_valid[i0] {
            match &r64_perm_opt {
                Some(r64s) => {
                    let u_odd = dither_dyadic_odd_top_rev0(r64s[i0], b_bits);
                    dyadic_u_odd_to_q8_rev0(u_odd, b_bits)
                }
                None => 0i64,
            }
        } else {
            0i64
        };
        u_q8_perm.push(u_i as i16);
        i0 += 1;
    }
    proof {
        assert(u_q8_i16_to_i64_seq(u_q8_perm@) =~= Seq::new(n as nat, |k: int| {
            if fg_valid@[k] {
                match opt_r64 {
                    Some(r64s) => dyadic_u_odd_to_q8_rev0_spec(
                        dither_dyadic_odd_top_rev0_spec(r64s[k], b_bits),
                        b_bits,
                    ),
                    None => 0i64,
                }
            } else {
                0i64
            }
        }));
    }
    let q_perm = decode_q_adaptive_rev0(
        reader,
        u_q8_perm.as_slice(),
        fg_valid,
        eff_shape,
        eff_strides,
        Rev0DitherScale::Uniform,
    )?;
    let fg_recon_raw: Vec<u64> = match r64_perm_opt {
        Some(mut rv) => {
            let ghost orig_rv = rv@;
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    fdt.is_float_spec(),
                    q_perm@.len() == n,
                    1 <= b_bits <= 16,
                    drop <= 52,
                    1 <= q_knee < (1u64 << 44),
                    orig_rv.len() == n,
                    rv@.len() == n,
                    opt_r64 == Some(orig_rv),
                    forall|k: int| i <= k < n ==> rv@[k] == orig_rv[k],
                    forall|k: int| 0 <= k < i ==> #[trigger] rv@[k] == compand_dither_recon_raw_spec(
                        fdt,
                        q_perm@[k],
                        scale_sub_bits,
                        b_bits,
                        drop,
                        q_knee,
                        x_knee_raw,
                        true,
                        orig_rv[k],
                    ),
                decreases n - i,
            {
                let rec = compand_dither_recon_raw(
                    fdt,
                    q_perm[i],
                    scale_sub_bits,
                    b_bits,
                    drop,
                    q_knee,
                    x_knee_raw,
                    true,
                    rv[i],
                );
                rv.set(i, rec);
                i += 1;
            }
            rv
        }
        None => {
            let mut out: Vec<u64> = Vec::with_capacity(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    fdt.is_float_spec(),
                    q_perm@.len() == n,
                    1 <= b_bits <= 16,
                    drop <= 52,
                    1 <= q_knee < (1u64 << 44),
                    opt_r64.is_none(),
                    out@.len() == i,
                    forall|k: int| 0 <= k < i ==> #[trigger] out@[k] == compand_dither_recon_raw_spec(
                        fdt,
                        q_perm@[k],
                        scale_sub_bits,
                        b_bits,
                        drop,
                        q_knee,
                        x_knee_raw,
                        false,
                        0u64,
                    ),
                decreases n - i,
            {
                let rec = compand_dither_recon_raw(
                    fdt,
                    q_perm[i],
                    scale_sub_bits,
                    b_bits,
                    drop,
                    q_knee,
                    x_knee_raw,
                    false,
                    0u64,
                );
                out.push(rec);
                i += 1;
            }
            out
        }
    };
    proof {
        let use_dither = opt_r64.is_some();
        assert(fg_recon_raw@ =~= Seq::new(n as nat, |k: int| {
            let r64 = match opt_r64 {
                Some(rv) => rv[k],
                None => 0u64,
            };
            compand_dither_recon_raw_spec(
                fdt,
                q_perm@[k],
                scale_sub_bits,
                b_bits,
                drop,
                q_knee,
                x_knee_raw,
                use_dither,
                r64,
            )
        }));
    }
    Ok(fg_recon_raw)
}

#[verifier::opaque]
pub open spec fn decode_lossy_int_uniform_fg_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    eff_shape: Seq<usize>,
    eff_strides: Seq<usize>,
    dt: Rev0Dtype,
    step: u64,
    fg_valid: Seq<bool>,
    r64_perm_opt: Option<Seq<u64>>,
) -> Option<(Seq<u64>, int)> {
    if dt.is_float_spec() || step < 3 {
        None
    } else {
        let d_vec = Seq::new(n as nat, |i: int| {
            if fg_valid[i] {
                match r64_perm_opt {
                    Some(r64s) => dither_int_mulhi64_spec(r64s[i], step),
                    None => 0i64,
                }
            } else {
                0i64
            }
        });
        let u_q8_perm = Seq::new(n as nat, |i: int| {
            if fg_valid[i] && r64_perm_opt.is_some() {
                d_to_u_q8_rev0_spec(d_vec[i], step)
            } else {
                0i64
            }
        });
        match decode_q_adaptive_rev0_spec(
            bb,
            pos,
            u_q8_perm,
            fg_valid,
            eff_shape,
            eff_strides,
            Rev0DitherScaleSpec::Uniform,
        ) {
            None => None,
            Some((q_perm, p1)) => {
                let out = Seq::new(n as nat, |i: int| {
                    int_dither_recon_rev0_spec(dt, q_perm[i], step, d_vec[i])
                });
                Some((out, p1))
            }
        }
    }
}

pub struct Rev0WideTripletSpec {
    pub has_wide: Seq<u64>,
    pub lo_wide: Seq<u64>,
    pub hi_wide: Seq<u64>,
}

pub(crate) struct Rev0WideTriplet {
    pub has_wide: Vec<u64>,
    pub lo_wide: Vec<u64>,
    pub hi_wide: Vec<u64>,
}

impl Rev0WideTriplet {
    pub(crate) open spec fn spec_view(&self) -> Rev0WideTripletSpec {
        Rev0WideTripletSpec {
            has_wide: self.has_wide@,
            lo_wide: self.lo_wide@,
            hi_wide: self.hi_wide@,
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_lossy_int_uniform_fg_wide_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    eff_shape: Seq<usize>,
    eff_strides: Seq<usize>,
    dt: Rev0Dtype,
    step: u64,
    fg_valid: Seq<bool>,
    r64_perm_opt: Option<Seq<u64>>,
    want_wide: bool,
) -> Option<Rev0WideTripletSpec> {
    if !want_wide || dt.is_float_spec() || step < 3 || r64_perm_opt.is_none() {
        None
    } else {
        let d_vec = Seq::new(n as nat, |i: int| {
            if fg_valid[i] {
                match r64_perm_opt {
                    Some(r64s) => dither_int_mulhi64_spec(r64s[i], step),
                    None => 0i64,
                }
            } else {
                0i64
            }
        });
        let u_q8_perm = Seq::new(n as nat, |i: int| {
            if fg_valid[i] && r64_perm_opt.is_some() {
                d_to_u_q8_rev0_spec(d_vec[i], step)
            } else {
                0i64
            }
        });
        match decode_q_adaptive_rev0_spec(
            bb, pos, u_q8_perm, fg_valid, eff_shape, eff_strides, Rev0DitherScaleSpec::Uniform,
        ) {
            None => None,
            Some((q_perm, _p1)) => Some(Rev0WideTripletSpec {
                has_wide: Seq::new(n as nat, |i: int| if fg_valid[i] { 1u64 } else { 0u64 }),
                lo_wide: Seq::new(n as nat, |i: int| {
                    if fg_valid[i] {
                        (int_dither_recon_wide_rev0_spec(dt, q_perm[i], step, d_vec[i]) as u128) as u64
                    } else {
                        0u64
                    }
                }),
                hi_wide: Seq::new(n as nat, |i: int| {
                    if fg_valid[i] {
                        ((int_dither_recon_wide_rev0_spec(dt, q_perm[i], step, d_vec[i]) as u128) >> 64u32) as u64
                    } else {
                        0u64
                    }
                }),
            }),
        }
    }
}

fn decode_lossy_int_uniform_fg_ext_exec(
    reader: &mut BitReader<'_>,
    n: usize,
    eff_shape: &[usize],
    eff_strides: &[usize],
    dt: Rev0Dtype,
    step: u64,
    fg_valid: &[bool],
    r64_perm_opt: Option<Vec<u64>>,
    want_wide: bool,
) -> (res: Result<(Vec<u64>, Option<Rev0WideTriplet>), LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        eff_shape@.len() == eff_strides@.len(),
        eff_shape@.len() <= 15,
        fg_valid@.len() == n,
        n as nat == shape_prod_spec(eff_shape@, eff_shape@.len() as int),
        forall|a: int| #![trigger eff_strides@[a]] 0 <= a < eff_strides@.len() ==>
            1 <= (eff_strides@[a] as nat) <= (n as nat) + 1,
        match r64_perm_opt {
            Some(rv) => rv@.len() == n,
            None => true,
        },
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok((out, wide_opt)) => {
                out@.len() == n
                && decode_lossy_int_uniform_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    step,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ) == Some((out@, final(reader).pos() as int))
                && (!want_wide ==> wide_opt.is_none())
                && match wide_opt {
                    Some(wt) => {
                        wt.has_wide@.len() == n
                        && wt.lo_wide@.len() == n
                        && wt.hi_wide@.len() == n
                        && decode_lossy_int_uniform_fg_wide_spec(
                            bytes_bits(old(reader).data_spec()),
                            old(reader).pos() as int,
                            n,
                            eff_shape@,
                            eff_strides@,
                            dt,
                            step,
                            fg_valid@,
                            match r64_perm_opt {
                                Some(rv) => Some(rv@),
                                None => None,
                            },
                            want_wide,
                        ) == Some(wt.spec_view())
                    }
                    None => decode_lossy_int_uniform_fg_wide_spec(
                        bytes_bits(old(reader).data_spec()),
                        old(reader).pos() as int,
                        n,
                        eff_shape@,
                        eff_strides@,
                        dt,
                        step,
                        fg_valid@,
                        match r64_perm_opt {
                            Some(rv) => Some(rv@),
                            None => None,
                        },
                        want_wide,
                    ).is_none(),
                }
            }
            Err(_) => {
                decode_lossy_int_uniform_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    step,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_lossy_int_uniform_fg_spec);
        reveal(decode_lossy_int_uniform_fg_wide_spec);
    }
    if dt.is_float() || step < 3 {
        return Err(LpcodecError::InvalidHeader("invalid int_uniform spec"));
    }
    let ghost opt_r64 = match &r64_perm_opt {
        Some(rv) => Some(rv@),
        None => None,
    };
    let step_inv40 = inv40_for_step_rev0(step);
    let mut d_vec: Vec<i64> = Vec::with_capacity(n);
    let mut u_q8_perm: Vec<i16> = Vec::with_capacity(n);
    let mut i0: usize = 0;
    while i0 < n
        invariant
            0 <= i0 <= n,
            step >= 3,
            step >= 3 && step <= 65_535 ==> (
                (step_inv40 as nat) * (step as nat) >= 0x100_0000_0000nat
                && (step_inv40 as nat) * (step as nat) < 0x100_0000_0000nat + (step as nat)
            ),
            fg_valid@.len() == n,
            match r64_perm_opt {
                Some(rv) => rv@.len() == n && opt_r64 == Some(rv@),
                None => opt_r64.is_none(),
            },
            d_vec@.len() == i0,
            u_q8_perm@.len() == i0,
            forall|k: int| 0 <= k < i0 ==> #[trigger] d_vec@[k] == (
                if fg_valid@[k] {
                    match opt_r64 {
                        Some(r64s) => dither_int_mulhi64_spec(r64s[k], step),
                        None => 0i64,
                    }
                } else {
                    0i64
                }
            ),
            forall|k: int| 0 <= k < i0 ==> (#[trigger] u_q8_perm@[k] as i64) == (
                if fg_valid@[k] && opt_r64.is_some() {
                    d_to_u_q8_rev0_spec(d_vec@[k], step)
                } else {
                    0i64
                }
            ),
        decreases n - i0,
    {
        if fg_valid[i0] {
            match &r64_perm_opt {
                Some(r64s) => {
                    let d = dither_int_mulhi64(r64s[i0], step);
                    d_vec.push(d);
                    u_q8_perm.push(d_to_u_q8_inv40_rev0(d, step, step_inv40) as i16);
                }
                None => {
                    d_vec.push(0i64);
                    u_q8_perm.push(0i16);
                }
            }
        } else {
            d_vec.push(0i64);
            u_q8_perm.push(0i16);
        }
        i0 += 1;
    }
    let ghost d_spec = Seq::new(n as nat, |k: int| {
        if fg_valid@[k] {
            match opt_r64 {
                Some(r64s) => dither_int_mulhi64_spec(r64s[k], step),
                None => 0i64,
            }
        } else {
            0i64
        }
    });
    proof {
        assert(d_vec@ =~= d_spec);
        assert(u_q8_i16_to_i64_seq(u_q8_perm@) =~= Seq::new(n as nat, |k: int| {
            if fg_valid@[k] && opt_r64.is_some() {
                d_to_u_q8_rev0_spec(d_spec[k], step)
            } else {
                0i64
            }
        }));
    }
    let q_perm = decode_q_adaptive_rev0(
        reader,
        u_q8_perm.as_slice(),
        fg_valid,
        eff_shape,
        eff_strides,
        Rev0DitherScale::Uniform,
    )?;
    let has_r64 = r64_perm_opt.is_some();
    let use_precomp = dt.bit_width() <= 32 && step >= 2 && step <= 0xFFFF_FFFFu64;
    let qcap_uni = int_dither_step_qcap_rev0(dt, step);
    let fg_recon_raw: Vec<u64> = match r64_perm_opt {
        Some(mut rv) => {
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    dt.is_canonical_spec(),
                    !dt.is_float_spec(),
                    use_precomp == (dt.bit_width_spec() <= 32 && step >= 2 && step <= 0xFFFF_FFFFu64),
                    qcap_uni == int_dither_step_qcap_rev0_spec(dt, step),
                    q_perm@.len() == n,
                    d_vec@.len() == n,
                    rv@.len() == n,
                    forall|k: int| 0 <= k < i ==> #[trigger] rv@[k] == int_dither_recon_rev0_spec(
                        dt,
                        q_perm@[k],
                        step,
                        d_vec@[k],
                    ),
                decreases n - i,
            {
                let di = d_vec[i];
                let r = if use_precomp && -0x1_0000_0000i64 <= di && di <= 0x1_0000_0000i64 {
                    int_dither_recon_precomp_rev0(dt, q_perm[i], step, di, qcap_uni)
                } else {
                    int_dither_recon_rev0(dt, q_perm[i], step, di)
                };
                rv.set(i, r);
                i += 1;
            }
            rv
        }
        None => {
            let mut out: Vec<u64> = Vec::with_capacity(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    dt.is_canonical_spec(),
                    !dt.is_float_spec(),
                    use_precomp == (dt.bit_width_spec() <= 32 && step >= 2 && step <= 0xFFFF_FFFFu64),
                    qcap_uni == int_dither_step_qcap_rev0_spec(dt, step),
                    q_perm@.len() == n,
                    d_vec@.len() == n,
                    out@.len() == i,
                    forall|k: int| 0 <= k < i ==> #[trigger] out@[k] == int_dither_recon_rev0_spec(
                        dt,
                        q_perm@[k],
                        step,
                        d_vec@[k],
                    ),
                decreases n - i,
            {
                let di = d_vec[i];
                let r = if use_precomp && -0x1_0000_0000i64 <= di && di <= 0x1_0000_0000i64 {
                    int_dither_recon_precomp_rev0(dt, q_perm[i], step, di, qcap_uni)
                } else {
                    int_dither_recon_rev0(dt, q_perm[i], step, di)
                };
                out.push(r);
                i += 1;
            }
            out
        }
    };
    let wide_opt: Option<Rev0WideTriplet> = if want_wide && has_r64 {
        let mut hw: Vec<u64> = Vec::with_capacity(n);
        let mut lw: Vec<u64> = Vec::with_capacity(n);
        let mut hiw: Vec<u64> = Vec::with_capacity(n);
        let mut wi: usize = 0;
        while wi < n
            invariant
                0 <= wi <= n,
                dt.is_canonical_spec(),
                !dt.is_float_spec(),
                step >= 3,
                fg_valid@.len() == n,
                q_perm@.len() == n,
                d_vec@.len() == n,
                hw@.len() == wi,
                lw@.len() == wi,
                hiw@.len() == wi,
                forall|k: int| 0 <= k < wi ==> #[trigger] hw@[k] == (if fg_valid@[k] { 1u64 } else { 0u64 }),
                forall|k: int| 0 <= k < wi ==> #[trigger] lw@[k] == (
                    if fg_valid@[k] {
                        (int_dither_recon_wide_rev0_spec(dt, q_perm@[k], step, d_vec@[k]) as u128) as u64
                    } else {
                        0u64
                    }
                ),
                forall|k: int| 0 <= k < wi ==> #[trigger] hiw@[k] == (
                    if fg_valid@[k] {
                        ((int_dither_recon_wide_rev0_spec(dt, q_perm@[k], step, d_vec@[k]) as u128) >> 64u32) as u64
                    } else {
                        0u64
                    }
                ),
            decreases n - wi,
        {
            if fg_valid[wi] {
                let wv = int_dither_recon_wide_rev0(dt, q_perm[wi], step, d_vec[wi]);
                #[cfg_attr(verus_only, verifier::truncate)]
                let wu: u128 = wv as u128;
                #[cfg_attr(verus_only, verifier::truncate)]
                let lo_u: u64 = wu as u64;
                #[cfg_attr(verus_only, verifier::truncate)]
                let hi_u: u64 = (wu >> 64) as u64;
                hw.push(1);
                lw.push(lo_u);
                hiw.push(hi_u);
            } else {
                hw.push(0);
                lw.push(0);
                hiw.push(0);
            }
            wi += 1;
        }
        proof {
            assert(hw@ =~= Seq::new(n as nat, |k: int| if fg_valid@[k] { 1u64 } else { 0u64 }));
            assert(lw@ =~= Seq::new(n as nat, |k: int| {
                if fg_valid@[k] {
                    (int_dither_recon_wide_rev0_spec(dt, q_perm@[k], step, d_vec@[k]) as u128) as u64
                } else {
                    0u64
                }
            }));
            assert(hiw@ =~= Seq::new(n as nat, |k: int| {
                if fg_valid@[k] {
                    ((int_dither_recon_wide_rev0_spec(dt, q_perm@[k], step, d_vec@[k]) as u128) >> 64u32) as u64
                } else {
                    0u64
                }
            }));
        }
        Some(Rev0WideTriplet {
            has_wide: hw,
            lo_wide: lw,
            hi_wide: hiw,
        })
    } else {
        None
    };
    proof {
        assert(fg_recon_raw@ =~= Seq::new(n as nat, |k: int| {
            int_dither_recon_rev0_spec(dt, q_perm@[k], step, d_vec@[k])
        }));
    }
    Ok((fg_recon_raw, wide_opt))
}

fn decode_lossy_int_uniform_fg_exec(
    reader: &mut BitReader<'_>,
    n: usize,
    eff_shape: &[usize],
    eff_strides: &[usize],
    dt: Rev0Dtype,
    step: u64,
    fg_valid: &[bool],
    r64_perm_opt: Option<Vec<u64>>,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        eff_shape@.len() == eff_strides@.len(),
        eff_shape@.len() <= 15,
        fg_valid@.len() == n,
        n as nat == shape_prod_spec(eff_shape@, eff_shape@.len() as int),
        forall|a: int| #![trigger eff_strides@[a]] 0 <= a < eff_strides@.len() ==>
            1 <= (eff_strides@[a] as nat) <= (n as nat) + 1,
        match r64_perm_opt {
            Some(rv) => rv@.len() == n,
            None => true,
        },
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(out) => {
                out@.len() == n
                && decode_lossy_int_uniform_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    step,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ) == Some((out@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_lossy_int_uniform_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    step,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ).is_none()
            }
        },
{
    let (fg_recon_raw, _) = decode_lossy_int_uniform_fg_ext_exec(
        reader, n, eff_shape, eff_strides, dt, step, fg_valid, r64_perm_opt, false,
    )?;
    Ok(fg_recon_raw)
}

#[verifier::opaque]
pub open spec fn decode_lossy_float_abs_fg_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    eff_shape: Seq<usize>,
    eff_strides: Seq<usize>,
    dt: Rev0Dtype,
    scale_sub_bits: u64,
    b_bits: u32,
    fg_valid: Seq<bool>,
    r64_perm_opt: Option<Seq<u64>>,
) -> Option<(Seq<u64>, int)> {
    match dt.to_base_dtype_spec() {
        Some(fdt) => {
            if !fdt.is_float_spec() || b_bits == 0 || b_bits > 16 {
                None
            } else {
                let u_q8_perm = Seq::new(n as nat, |i: int| {
                    if fg_valid[i] {
                        match r64_perm_opt {
                            Some(r64s) => dyadic_u_odd_to_q8_rev0_spec(
                                dither_dyadic_odd_rev0_spec(r64s[i], b_bits),
                                b_bits,
                            ),
                            None => 0i64,
                        }
                    } else {
                        0i64
                    }
                });
                match decode_q_adaptive_rev0_spec(
                    bb,
                    pos,
                    u_q8_perm,
                    fg_valid,
                    eff_shape,
                    eff_strides,
                    Rev0DitherScaleSpec::Uniform,
                ) {
                    None => None,
                    Some((q_perm, p1)) => {
                        let out = Seq::new(n as nat, |i: int| match r64_perm_opt {
                            Some(rv) => float_abs_dither_recon_rev0_spec(
                                fdt,
                                q_perm[i],
                                scale_sub_bits,
                                b_bits,
                                rv[i],
                            ),
                            None => float_abs_no_dither_recon_rev0_spec(
                                fdt,
                                q_perm[i],
                                scale_sub_bits,
                                b_bits,
                            ),
                        });
                        Some((out, p1))
                    }
                }
            }
        }
        None => None,
    }
}

fn decode_lossy_float_abs_fg_exec(
    reader: &mut BitReader<'_>,
    n: usize,
    eff_shape: &[usize],
    eff_strides: &[usize],
    dt: Rev0Dtype,
    scale_sub_bits: u64,
    b_bits: u32,
    fg_valid: &[bool],
    r64_perm_opt: Option<Vec<u64>>,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        eff_shape@.len() == eff_strides@.len(),
        eff_shape@.len() <= 15,
        fg_valid@.len() == n,
        n as nat == shape_prod_spec(eff_shape@, eff_shape@.len() as int),
        forall|a: int| #![trigger eff_strides@[a]] 0 <= a < eff_strides@.len() ==>
            1 <= (eff_strides@[a] as nat) <= (n as nat) + 1,
        match r64_perm_opt {
            Some(rv) => rv@.len() == n,
            None => true,
        },
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(out) => {
                out@.len() == n
                && decode_lossy_float_abs_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    scale_sub_bits,
                    b_bits,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ) == Some((out@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_lossy_float_abs_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    scale_sub_bits,
                    b_bits,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ).is_none()
            }
        },
{
    proof { reveal(decode_lossy_float_abs_fg_spec); }
    let fdt = match dt.to_base_dtype() {
        Some(f) => {
            if !f.is_float() {
                return Err(LpcodecError::InvalidHeader("float_abs on integer dtype"));
            }
            f
        }
        None => return Err(LpcodecError::InvalidHeader("float_abs on integer dtype")),
    };
    if b_bits == 0 || b_bits > 16 {
        return Err(LpcodecError::InvalidHeader("invalid float_abs b_bits"));
    }
    let ghost opt_r64 = match &r64_perm_opt {
        Some(rv) => Some(rv@),
        None => None,
    };
    let mut u_q8_perm: Vec<i16> = Vec::with_capacity(n);
    let mut i0: usize = 0;
    while i0 < n
        invariant
            0 <= i0 <= n,
            1 <= b_bits <= 16,
            fg_valid@.len() == n,
            match r64_perm_opt {
                Some(rv) => rv@.len() == n && opt_r64 == Some(rv@),
                None => opt_r64.is_none(),
            },
            u_q8_perm@.len() == i0,
            forall|k: int| 0 <= k < i0 ==> (#[trigger] u_q8_perm@[k] as i64) == (
                if fg_valid@[k] {
                    match opt_r64 {
                        Some(r64s) => dyadic_u_odd_to_q8_rev0_spec(
                            dither_dyadic_odd_rev0_spec(r64s[k], b_bits),
                            b_bits,
                        ),
                        None => 0i64,
                    }
                } else {
                    0i64
                }
            ),
        decreases n - i0,
    {
        if fg_valid[i0] {
            match &r64_perm_opt {
                Some(r64s) => {
                    let u_odd = dither_dyadic_odd_rev0(r64s[i0], b_bits);
                    u_q8_perm.push(dyadic_u_odd_to_q8_rev0(u_odd, b_bits) as i16);
                }
                None => u_q8_perm.push(0i16),
            }
        } else {
            u_q8_perm.push(0i16);
        }
        i0 += 1;
    }
    proof {
        assert(u_q8_i16_to_i64_seq(u_q8_perm@) =~= Seq::new(n as nat, |k: int| {
            if fg_valid@[k] {
                match opt_r64 {
                    Some(r64s) => dyadic_u_odd_to_q8_rev0_spec(
                        dither_dyadic_odd_rev0_spec(r64s[k], b_bits),
                        b_bits,
                    ),
                    None => 0i64,
                }
            } else {
                0i64
            }
        }));
    }
    let q_perm = decode_q_adaptive_rev0(
        reader,
        u_q8_perm.as_slice(),
        fg_valid,
        eff_shape,
        eff_strides,
        Rev0DitherScale::Uniform,
    )?;
    let fg_recon_raw: Vec<u64> = match r64_perm_opt {
        Some(mut rv) => {
            let ghost orig_rv = rv@;
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    fdt.is_float_spec(),
                    1 <= b_bits <= 16,
                    q_perm@.len() == n,
                    orig_rv.len() == n,
                    rv@.len() == n,
                    opt_r64 == Some(orig_rv),
                    forall|k: int| i <= k < n ==> rv@[k] == orig_rv[k],
                    forall|k: int| 0 <= k < i ==> #[trigger] rv@[k] == float_abs_dither_recon_rev0_spec(
                        fdt,
                        q_perm@[k],
                        scale_sub_bits,
                        b_bits,
                        orig_rv[k],
                    ),
                decreases n - i,
            {
                let rec = float_abs_dither_recon_rev0(fdt, q_perm[i], scale_sub_bits, b_bits, rv[i]);
                rv.set(i, rec);
                i += 1;
            }
            rv
        }
        None => {
            let mut out: Vec<u64> = Vec::with_capacity(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    fdt.is_float_spec(),
                    1 <= b_bits <= 16,
                    q_perm@.len() == n,
                    opt_r64.is_none(),
                    out@.len() == i,
                    forall|k: int| 0 <= k < i ==> #[trigger] out@[k] == float_abs_no_dither_recon_rev0_spec(
                        fdt,
                        q_perm@[k],
                        scale_sub_bits,
                        b_bits,
                    ),
                decreases n - i,
            {
                let rec = float_abs_no_dither_recon_rev0(fdt, q_perm[i], scale_sub_bits, b_bits);
                out.push(rec);
                i += 1;
            }
            out
        }
    };
    proof {
        assert(fg_recon_raw@ =~= Seq::new(n as nat, |k: int| match opt_r64 {
            Some(rv) => float_abs_dither_recon_rev0_spec(
                fdt,
                q_perm@[k],
                scale_sub_bits,
                b_bits,
                rv[k],
            ),
            None => float_abs_no_dither_recon_rev0_spec(fdt, q_perm@[k], scale_sub_bits, b_bits),
        }));
    }
    Ok(fg_recon_raw)
}

#[verifier::opaque]
pub open spec fn gather_orig_slice_gidx_loop_spec(
    origin_ax: usize,
    cd: usize,
    st_ax: usize,
    slice_len: usize,
    idx: nat,
    n: usize,
    acc: Seq<u64>,
) -> Option<Seq<u64>>
    decreases (n as nat) - idx,
{
    if idx >= n as nat {
        Some(acc)
    } else if cd == 0 {
        None
    } else {
        let lc: usize = (((idx as usize) / st_ax) % cd) as usize;
        let gc_nat: nat = (origin_ax as nat) + (lc as nat);
        if gc_nat > usize::MAX as nat || gc_nat >= (slice_len as nat) {
            None
        } else {
            gather_orig_slice_gidx_loop_spec(
                origin_ax,
                cd,
                st_ax,
                slice_len,
                idx + 1,
                n,
                acc.push(gc_nat as u64),
            )
        }
    }
}

#[verifier::opaque]
pub open spec fn gather_perm_slice_gidx_rev0_spec(
    origin: Seq<usize>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    axis: usize,
    slice_len: usize,
    n: usize,
) -> Option<Seq<u64>> {
    if (axis as int) >= origin.len() {
        None
    } else {
        match compute_positive_strides_rev0_spec(clipped, n) {
            None => None,
            Some(clip_strides) => match gather_orig_slice_gidx_loop_spec(
                origin[axis as int],
                clipped[axis as int],
                clip_strides[axis as int],
                slice_len,
                0,
                n,
                Seq::empty(),
            ) {
                None => None,
                Some(orig_g) => Some(permute_tile_u64_rev0_spec(orig_g, clipped, perm)),
            },
        }
    }
}

fn gather_orig_slice_gidx_loop_exec(
    origin_ax: usize,
    cd: usize,
    st_ax: usize,
    slice_len: usize,
    n: usize,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        st_ax >= 1,
    ensures
        match res {
            Ok(v) => {
                v@.len() == n
                && (forall|k: int| 0 <= k < n ==> (#[trigger] v@[k] as nat) < (slice_len as nat))
                && gather_orig_slice_gidx_loop_spec(
                    origin_ax,
                    cd,
                    st_ax,
                    slice_len,
                    0,
                    n,
                    Seq::empty(),
                ) == Some(v@)
            }
            Err(_) => {
                gather_orig_slice_gidx_loop_spec(
                    origin_ax,
                    cd,
                    st_ax,
                    slice_len,
                    0,
                    n,
                    Seq::empty(),
                ).is_none()
            }
        },
{
    let ghost init_g =
        gather_orig_slice_gidx_loop_spec(origin_ax, cd, st_ax, slice_len, 0, n, Seq::empty());
    let mut orig_g: Vec<u64> = Vec::with_capacity(n);
    proof { assert(orig_g@ =~= Seq::empty()); }
    if n == 0 {
        proof { reveal(gather_orig_slice_gidx_loop_spec); }
        return Ok(orig_g);
    }
    if cd == 0 {
        proof {
            assert(gather_orig_slice_gidx_loop_spec(
                origin_ax, cd, st_ax, slice_len, 0nat, n, Seq::empty(),
            ).is_none()) by { reveal(gather_orig_slice_gidx_loop_spec); };
        }
        return Err(LpcodecError::InvalidHeader("zero clipped dim in exact_slices"));
    }
    let mut idx: usize = 0;
    let mut sub: usize = 0;
    let mut lc: usize = 0;
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(0, st_ax as int, 0, 0);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(0, cd as int, 0, 0);
    }
    while idx < n
        invariant
            0 <= idx <= n,
            st_ax >= 1,
            cd >= 1,
            sub < st_ax,
            lc < cd,
            sub as int == (idx as int) % (st_ax as int),
            lc as int == ((idx as int) / (st_ax as int)) % (cd as int),
            orig_g@.len() == idx,
            forall|k: int| 0 <= k < idx ==> (#[trigger] orig_g@[k] as nat) < (slice_len as nat),
            init_g
                == gather_orig_slice_gidx_loop_spec(
                    origin_ax,
                    cd,
                    st_ax,
                    slice_len,
                    idx as nat,
                    n,
                    orig_g@,
                ),
            init_g
                == gather_orig_slice_gidx_loop_spec(
                    origin_ax,
                    cd,
                    st_ax,
                    slice_len,
                    0,
                    n,
                    Seq::empty(),
                ),
        decreases n - idx,
    {
        let ghost pre_g = orig_g@;
        let gc = match origin_ax.checked_add(lc) {
            Some(v) => v,
            None => {
                proof {
                    assert(gather_orig_slice_gidx_loop_spec(
                        origin_ax, cd, st_ax, slice_len, idx as nat, n, pre_g,
                    ).is_none()) by { reveal(gather_orig_slice_gidx_loop_spec); };
                }
                return Err(LpcodecError::InvalidHeader("slice coord overflow"));
            }
        };
        if gc >= slice_len {
            proof {
                assert(gather_orig_slice_gidx_loop_spec(
                    origin_ax, cd, st_ax, slice_len, idx as nat, n, pre_g,
                ).is_none()) by { reveal(gather_orig_slice_gidx_loop_spec); };
            }
            return Err(LpcodecError::InvalidHeader("slice index out of bounds"));
        }
        let g64 = gc as u64;
        orig_g.push(g64);
        let ghost pre_idx = idx as int;
        let ghost pre_sub = sub as int;
        let ghost pre_lc = lc as int;
        proof {
            assert(orig_g@ =~= pre_g.push(g64));
            assert(gather_orig_slice_gidx_loop_spec(
                origin_ax, cd, st_ax, slice_len, idx as nat, n, pre_g,
            ) == gather_orig_slice_gidx_loop_spec(
                origin_ax, cd, st_ax, slice_len, (idx + 1) as nat, n, orig_g@,
            )) by { reveal(gather_orig_slice_gidx_loop_spec); };
        }
        idx += 1;
        sub += 1;
        if sub == st_ax {
            sub = 0;
            lc += 1;
            if lc == cd {
                lc = 0;
            }
            proof {
                let q = pre_idx / (st_ax as int);
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(pre_idx, st_ax as int);
                assert(pre_idx + 1 == (q + 1) * (st_ax as int) + 0) by (nonlinear_arith)
                    requires pre_idx == (st_ax as int) * q + pre_sub, pre_sub + 1 == st_ax as int;
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                    pre_idx + 1, st_ax as int, q + 1, 0,
                );
                let q2 = q / (cd as int);
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(q, cd as int);
                if pre_lc + 1 == cd as int {
                    assert(q + 1 == (q2 + 1) * (cd as int) + 0) by (nonlinear_arith)
                        requires q == (cd as int) * q2 + pre_lc, pre_lc + 1 == cd as int;
                    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                        q + 1, cd as int, q2 + 1, 0,
                    );
                } else {
                    assert(q + 1 == q2 * (cd as int) + (pre_lc + 1)) by (nonlinear_arith)
                        requires q == (cd as int) * q2 + pre_lc;
                    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                        q + 1, cd as int, q2, pre_lc + 1,
                    );
                }
            }
        } else {
            proof {
                let q = pre_idx / (st_ax as int);
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(pre_idx, st_ax as int);
                assert(pre_idx + 1 == q * (st_ax as int) + (pre_sub + 1)) by (nonlinear_arith)
                    requires pre_idx == (st_ax as int) * q + pre_sub;
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                    pre_idx + 1, st_ax as int, q, pre_sub + 1,
                );
            }
        }
    }
    proof {
        assert(gather_orig_slice_gidx_loop_spec(
            origin_ax, cd, st_ax, slice_len, n as nat, n, orig_g@,
        ) == Some(orig_g@)) by { reveal(gather_orig_slice_gidx_loop_spec); };
    }
    Ok(orig_g)
}

proof fn lemma_gather_orig_slice_gidx_eq_seq(
    origin_ax: usize,
    cd: usize,
    st_ax: usize,
    slice_len: usize,
    idx: nat,
    n: usize,
    acc: Seq<u64>,
)
    requires
        cd >= 1,
        st_ax >= 1,
        idx <= n,
        acc.len() == idx,
        (origin_ax as nat) + ((cd - 1) as nat) < (slice_len as nat),
        (origin_ax as nat) + ((cd - 1) as nat) <= usize::MAX as nat,
        forall|i: int| 0 <= i < idx ==>
            #[trigger] acc[i] == ((origin_ax as nat) + (((i as nat) / (st_ax as nat)) % (cd as nat))) as u64,
    ensures
        gather_orig_slice_gidx_loop_spec(origin_ax, cd, st_ax, slice_len, idx, n, acc)
            == Some(Seq::new(n as nat, |i: int| ((origin_ax as nat) + (((i as nat) / (st_ax as nat)) % (cd as nat))) as u64)),
    decreases (n as nat) - idx,
{
    reveal_with_fuel(gather_orig_slice_gidx_loop_spec, 2);
    let target = Seq::new(n as nat, |i: int| ((origin_ax as nat) + (((i as nat) / (st_ax as nat)) % (cd as nat))) as u64);
    if idx >= n as nat {
        assert(acc =~= target);
    } else {
        let lc: usize = (((idx as usize) / st_ax) % cd) as usize;
        assert(lc < cd);
        let gc_nat: nat = (origin_ax as nat) + (lc as nat);
        lemma_gather_orig_slice_gidx_eq_seq(
            origin_ax, cd, st_ax, slice_len, idx + 1, n, acc.push(gc_nat as u64),
        );
    }
}

proof fn lemma_suffix_prod_le_from(shape: Seq<usize>, start: int, mid: int)
    requires
        0 <= start <= mid <= shape.len(),
        forall|d: int| 0 <= d < shape.len() ==> shape[d] >= 1,
    ensures
        crate::order::shape_suffix_prod(shape, mid) <= crate::order::shape_suffix_prod(shape, start),
    decreases mid - start,
{
    if start < mid {
        lemma_suffix_prod_le_from(shape, start + 1, mid);
        let sub = crate::order::shape_suffix_prod(shape, start + 1);
        assert((shape[start] as nat) * sub >= sub) by (nonlinear_arith)
            requires shape[start] >= 1;
    }
}

fn gather_perm_slice_gidx_rev0(
    origin: &[usize],
    clipped: &[usize],
    perm: &[usize],
    axis: usize,
    slice_len: usize,
    n: usize,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        clipped@.len() == origin@.len(),
        perm@.len() == origin@.len(),
        crate::order::is_valid_perm(perm@, clipped@.len()),
        n as nat == shape_prod_spec(clipped@, clipped@.len() as int),
    ensures
        match res {
            Ok(pg) => {
                pg@.len() == n
                && gather_perm_slice_gidx_rev0_spec(
                    origin@,
                    clipped@,
                    perm@,
                    axis,
                    slice_len,
                    n,
                ) == Some(pg@)
            }
            Err(_) => {
                gather_perm_slice_gidx_rev0_spec(
                    origin@,
                    clipped@,
                    perm@,
                    axis,
                    slice_len,
                    n,
                ).is_none()
            }
        },
{
    proof { reveal(gather_perm_slice_gidx_rev0_spec); }
    if axis >= origin.len() {
        return Err(LpcodecError::InvalidHeader("invalid exact_slices axis"));
    }
    let ndim = clipped.len();
    let clip_strides = compute_positive_strides_rev0(clipped, n)?;
    if n == 0 {
        let empty = gather_orig_slice_gidx_loop_exec(
            origin[axis],
            clipped[axis],
            clip_strides[axis],
            slice_len,
            0,
        )?;
        return Ok(permute_tile_u64_rev0(empty.as_slice(), clipped, perm));
    }
    proof {
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(clipped@, ndim as int);
        crate::order::lemma_shape_prod_eq_suffix_prod(clipped@);
        crate::order::lemma_perm_shape_prod_eq(clipped@, perm@);
    }
    let cd_ax = clipped[axis];
    let max_ok = match origin[axis].checked_add(cd_ax - 1) {
        Some(m) => m < slice_len,
        None => false,
    };
    if !max_ok {
        let orig_g = gather_orig_slice_gidx_loop_exec(
            origin[axis],
            cd_ax,
            clip_strides[axis],
            slice_len,
            n,
        )?;
        return Ok(permute_tile_u64_rev0(orig_g.as_slice(), clipped, perm));
    }

    // Find `p_ax` such that `perm[p_ax] == axis` and compute `p_st = shape_suffix_prod(pshape, p_ax + 1)`.
    let mut p_ax: usize = 0;
    let mut found = false;
    while p_ax < ndim && !found
        invariant
            0 <= p_ax <= ndim,
            ndim == perm@.len(),
            axis < ndim,
            crate::order::is_valid_perm(perm@, ndim as nat),
            found ==> (p_ax < ndim && perm@[p_ax as int] == axis),
            !found ==> forall|k: int| 0 <= k < p_ax ==> perm@[k] != axis,
        decreases ndim - p_ax, if !found { 1int } else { 0int },
    {
        if perm[p_ax] == axis {
            found = true;
        } else {
            p_ax += 1;
        }
    }
    proof {
        assert(found) by {
            if !found {
                crate::order::lemma_perm_surjective_at(perm@, ndim as nat, axis as int);
                let d0 = choose|d: int| 0 <= d < ndim && perm@[d] == axis;
                assert(perm@[d0] != axis);
            }
        };
    }
    let ghost pshape = crate::order::perm_shape_spec(clipped@, perm@);
    let mut p_st: usize = 1;
    let mut k: usize = ndim;
    while k > p_ax + 1
        invariant
            p_ax + 1 <= k <= ndim,
            p_ax < ndim,
            ndim == clipped@.len(),
            perm@.len() == ndim,
            crate::order::is_valid_perm(perm@, ndim as nat),
            pshape == crate::order::perm_shape_spec(clipped@, perm@),
            crate::order::shape_suffix_prod(pshape, 0) == n as nat,
            forall|d: int| 0 <= d < ndim ==> clipped@[d] >= 1,
            p_st >= 1,
            p_st as nat == crate::order::shape_suffix_prod(pshape, k as int),
        decreases k - (p_ax + 1),
    {
        k -= 1;
        let d_len = clipped[perm[k]];
        proof {
            lemma_suffix_prod_le_from(pshape, 0, k as int);
            assert((d_len as nat) * (p_st as nat) >= 1nat) by (nonlinear_arith)
                requires d_len >= 1, p_st >= 1;
            assert((d_len as nat) * (p_st as nat) == crate::order::shape_suffix_prod(pshape, k as int)
                && crate::order::shape_suffix_prod(pshape, k as int) <= n as nat);
        }
        p_st = d_len * p_st;
    }

    proof {
        lemma_gather_orig_slice_gidx_eq_seq(
            origin@[axis as int], cd_ax, clip_strides@[axis as int], slice_len, 0, n, Seq::empty(),
        );
        lemma_gather_orig_slice_gidx_eq_seq(
            origin@[axis as int], cd_ax, p_st, slice_len, 0, n, Seq::empty(),
        );
    }
    let perm_g = gather_orig_slice_gidx_loop_exec(origin[axis], cd_ax, p_st, slice_len, n)?;
    proof {
        let orig_seq = Seq::new(n as nat, |i: int|
            ((origin@[axis as int] as nat) + (((i as nat) / (clip_strides@[axis as int] as nat)) % (cd_ax as nat))) as u64
        );
        let exp_perm = permute_tile_u64_rev0_spec(orig_seq, clipped@, perm@);
        assert forall|j: int| 0 <= j < n implies perm_g@[j] == exp_perm[j] by {
            crate::order::lemma_perm_to_orig_bound(clipped@, perm@, j as nat);
            crate::order::lemma_perm_to_orig_coord(clipped@, perm@, j as nat, p_ax as int);
            let oi = crate::order::perm_to_orig_flat(clipped@, perm@, j as nat);
            assert(crate::order::coord_at(oi, clipped@, axis as int) == (oi / (clip_strides@[axis as int] as nat)) % (cd_ax as nat));
            assert(crate::order::coord_at(j as nat, pshape, p_ax as int) == ((j as nat) / (p_st as nat)) % (cd_ax as nat));
        };
        assert(perm_g@ =~= exp_perm);
    }
    Ok(perm_g)
}

#[verifier::opaque]
pub open spec fn map_gidx_to_steps_loop_spec(
    perm_gidx: Seq<u64>,
    steps: Seq<u64>,
    i: nat,
    n: usize,
    acc: Seq<u64>,
) -> Option<Seq<u64>>
    decreases (n as nat) - i,
{
    if i >= n as nat {
        Some(acc)
    } else {
        let gc: usize = perm_gidx[i as int] as usize;
        if (gc as nat) != (perm_gidx[i as int] as nat) || (gc as int) >= steps.len() {
            None
        } else {
            map_gidx_to_steps_loop_spec(perm_gidx, steps, i + 1, n, acc.push(steps[gc as int]))
        }
    }
}

fn map_gidx_to_steps_exec(perm_gidx: &[u64], steps: &[u64], n: usize) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        perm_gidx@.len() == n,
    ensures
        match res {
            Ok(es) => {
                es@.len() == n
                && map_gidx_to_steps_loop_spec(perm_gidx@, steps@, 0, n, Seq::empty()) == Some(es@)
            }
            Err(_) => map_gidx_to_steps_loop_spec(perm_gidx@, steps@, 0, n, Seq::empty()).is_none(),
        },
{
    let ghost init_m = map_gidx_to_steps_loop_spec(perm_gidx@, steps@, 0, n, Seq::empty());
    let mut es: Vec<u64> = Vec::with_capacity(n);
    proof { assert(es@ =~= Seq::empty()); }
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            perm_gidx@.len() == n,
            es@.len() == i,
            init_m == map_gidx_to_steps_loop_spec(perm_gidx@, steps@, i as nat, n, es@),
            init_m == map_gidx_to_steps_loop_spec(perm_gidx@, steps@, 0, n, Seq::empty()),
        decreases n - i,
    {
        let ghost pre_e = es@;
        let g64 = perm_gidx[i];
        #[cfg_attr(verus_only, verifier::truncate)]
        let gc = g64 as usize;
        if (gc as u64) != g64 || gc >= steps.len() {
            proof {
                assert(map_gidx_to_steps_loop_spec(perm_gidx@, steps@, i as nat, n, pre_e).is_none())
                    by { reveal(map_gidx_to_steps_loop_spec); };
            }
            return Err(LpcodecError::InvalidHeader("permuted slice step out of bounds"));
        }
        let st = steps[gc];
        es.push(st);
        proof {
            assert(es@ =~= pre_e.push(st));
            assert(map_gidx_to_steps_loop_spec(perm_gidx@, steps@, i as nat, n, pre_e)
                == map_gidx_to_steps_loop_spec(perm_gidx@, steps@, (i + 1) as nat, n, es@))
                by { reveal(map_gidx_to_steps_loop_spec); };
        }
        i += 1;
    }
    proof {
        assert(map_gidx_to_steps_loop_spec(perm_gidx@, steps@, n as nat, n, es@) == Some(es@))
            by { reveal(map_gidx_to_steps_loop_spec); };
    }
    Ok(es)
}

#[verifier::opaque]
pub open spec fn decode_lossy_exact_slices_int_fg_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    eff_shape: Seq<usize>,
    eff_strides: Seq<usize>,
    dt: Rev0Dtype,
    axis: usize,
    steps: Seq<u64>,
    fg_valid: Seq<bool>,
    r64_perm_opt: Option<Seq<u64>>,
) -> Option<(Seq<u64>, int)> {
    if dt.is_float_spec() || (axis as int) >= origin.len() {
        None
    } else {
        match gather_perm_slice_gidx_rev0_spec(origin, clipped, perm, axis, steps.len() as usize, n)
        {
            None => None,
            Some(perm_gidx) => match map_gidx_to_steps_loop_spec(perm_gidx, steps, 0, n, Seq::empty()) {
                None => None,
                Some(elem_steps) => {
                    let d_vec = Seq::new(n as nat, |i: int| {
                        let st = elem_steps[i];
                        if fg_valid[i] && st >= 3 {
                            match r64_perm_opt {
                                Some(r64s) => dither_int_mulhi64_spec(r64s[i], st),
                                None => 0i64,
                            }
                        } else {
                            0i64
                        }
                    });
                    let u_q8_perm = Seq::new(n as nat, |i: int| {
                        let st = elem_steps[i];
                        if fg_valid[i] && st >= 3 && r64_perm_opt.is_some() {
                            d_to_u_q8_rev0_spec(d_vec[i], st)
                        } else {
                            0i64
                        }
                    });
                    match decode_q_adaptive_rev0_spec(
                        bb,
                        pos,
                        u_q8_perm,
                        fg_valid,
                        eff_shape,
                        eff_strides,
                        Rev0DitherScaleSpec::Uniform,
                    ) {
                        None => None,
                        Some((q_perm, p1)) => {
                            let out = Seq::new(n as nat, |i: int| {
                                let st = elem_steps[i];
                                if st <= 1 {
                                    int_signed_to_raw_rev0_spec(dt, q_perm[i])
                                } else {
                                    int_dither_recon_rev0_spec(dt, q_perm[i], st, d_vec[i])
                                }
                            });
                            Some((out, p1))
                        }
                    }
                }
            },
        }
    }
}

pub open spec fn build_wide_triplet_var_steps_spec(
    n: usize,
    dt: Rev0Dtype,
    fg_valid: Seq<bool>,
    elem_steps: Seq<u64>,
    q_perm: Seq<i64>,
    d_vec: Seq<i64>,
) -> Rev0WideTripletSpec {
    Rev0WideTripletSpec {
        has_wide: Seq::new(n as nat, |i: int| {
            if fg_valid[i] && elem_steps[i] >= 3 { 1u64 } else { 0u64 }
        }),
        lo_wide: Seq::new(n as nat, |i: int| {
            if fg_valid[i] && elem_steps[i] >= 3 {
                (int_dither_recon_wide_rev0_spec(dt, q_perm[i], elem_steps[i], d_vec[i]) as u128) as u64
            } else {
                0u64
            }
        }),
        hi_wide: Seq::new(n as nat, |i: int| {
            if fg_valid[i] && elem_steps[i] >= 3 {
                ((int_dither_recon_wide_rev0_spec(dt, q_perm[i], elem_steps[i], d_vec[i]) as u128) >> 64u32) as u64
            } else {
                0u64
            }
        }),
    }
}

fn build_wide_triplet_var_steps_exec(
    n: usize,
    dt: Rev0Dtype,
    fg_valid: &[bool],
    elem_steps: &[u64],
    q_perm: &[i64],
    d_vec: &[i64],
) -> (wt: Rev0WideTriplet)
    requires
        dt.is_canonical_spec(),
        !dt.is_float_spec(),
        fg_valid@.len() == n,
        elem_steps@.len() == n,
        q_perm@.len() == n,
        d_vec@.len() == n,
    ensures
        wt.has_wide@.len() == n,
        wt.lo_wide@.len() == n,
        wt.hi_wide@.len() == n,
        wt.spec_view()
            == build_wide_triplet_var_steps_spec(
                n, dt, fg_valid@, elem_steps@, q_perm@, d_vec@,
            ),
{
    let mut hw: Vec<u64> = Vec::with_capacity(n);
    let mut lw: Vec<u64> = Vec::with_capacity(n);
    let mut hiw: Vec<u64> = Vec::with_capacity(n);
    let mut wi: usize = 0;
    while wi < n
        invariant
            0 <= wi <= n,
            dt.is_canonical_spec(),
            !dt.is_float_spec(),
            fg_valid@.len() == n,
            elem_steps@.len() == n,
            q_perm@.len() == n,
            d_vec@.len() == n,
            hw@.len() == wi,
            lw@.len() == wi,
            hiw@.len() == wi,
            forall|k: int| 0 <= k < wi ==> #[trigger] hw@[k] == (
                if fg_valid@[k] && elem_steps@[k] >= 3 { 1u64 } else { 0u64 }
            ),
            forall|k: int| 0 <= k < wi ==> #[trigger] lw@[k] == (
                if fg_valid@[k] && elem_steps@[k] >= 3 {
                    (int_dither_recon_wide_rev0_spec(dt, q_perm@[k], elem_steps@[k], d_vec@[k]) as u128) as u64
                } else {
                    0u64
                }
            ),
            forall|k: int| 0 <= k < wi ==> #[trigger] hiw@[k] == (
                if fg_valid@[k] && elem_steps@[k] >= 3 {
                    ((int_dither_recon_wide_rev0_spec(dt, q_perm@[k], elem_steps@[k], d_vec@[k]) as u128) >> 64u32) as u64
                } else {
                    0u64
                }
            ),
        decreases n - wi,
    {
        let st = elem_steps[wi];
        if fg_valid[wi] && st >= 3 {
            let wv = int_dither_recon_wide_rev0(dt, q_perm[wi], st, d_vec[wi]);
            #[cfg_attr(verus_only, verifier::truncate)]
            let wu: u128 = wv as u128;
            #[cfg_attr(verus_only, verifier::truncate)]
            let lo_u: u64 = wu as u64;
            #[cfg_attr(verus_only, verifier::truncate)]
            let hi_u: u64 = (wu >> 64) as u64;
            hw.push(1);
            lw.push(lo_u);
            hiw.push(hi_u);
        } else {
            hw.push(0);
            lw.push(0);
            hiw.push(0);
        }
        wi += 1;
    }
    proof {
        assert(hw@ =~= Seq::new(n as nat, |k: int| {
            if fg_valid@[k] && elem_steps@[k] >= 3 { 1u64 } else { 0u64 }
        }));
        assert(lw@ =~= Seq::new(n as nat, |k: int| {
            if fg_valid@[k] && elem_steps@[k] >= 3 {
                (int_dither_recon_wide_rev0_spec(dt, q_perm@[k], elem_steps@[k], d_vec@[k]) as u128) as u64
            } else {
                0u64
            }
        }));
        assert(hiw@ =~= Seq::new(n as nat, |k: int| {
            if fg_valid@[k] && elem_steps@[k] >= 3 {
                ((int_dither_recon_wide_rev0_spec(dt, q_perm@[k], elem_steps@[k], d_vec@[k]) as u128) >> 64u32) as u64
            } else {
                0u64
            }
        }));
    }
    Rev0WideTriplet {
        has_wide: hw,
        lo_wide: lw,
        hi_wide: hiw,
    }
}

#[verifier::opaque]
pub open spec fn decode_lossy_exact_slices_int_fg_wide_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    eff_shape: Seq<usize>,
    eff_strides: Seq<usize>,
    dt: Rev0Dtype,
    axis: usize,
    steps: Seq<u64>,
    fg_valid: Seq<bool>,
    r64_perm_opt: Option<Seq<u64>>,
    want_wide: bool,
) -> Option<Rev0WideTripletSpec> {
    if !want_wide || dt.is_float_spec() || (axis as int) >= origin.len() || r64_perm_opt.is_none() {
        None
    } else {
        match gather_perm_slice_gidx_rev0_spec(origin, clipped, perm, axis, steps.len() as usize, n) {
            None => None,
            Some(perm_gidx) => match map_gidx_to_steps_loop_spec(perm_gidx, steps, 0, n, Seq::empty()) {
                None => None,
                Some(elem_steps) => {
                    let d_vec = Seq::new(n as nat, |i: int| {
                        let st = elem_steps[i];
                        if fg_valid[i] && st >= 3 {
                            match r64_perm_opt {
                                Some(r64s) => dither_int_mulhi64_spec(r64s[i], st),
                                None => 0i64,
                            }
                        } else {
                            0i64
                        }
                    });
                    let u_q8_perm = Seq::new(n as nat, |i: int| {
                        let st = elem_steps[i];
                        if fg_valid[i] && st >= 3 && r64_perm_opt.is_some() {
                            d_to_u_q8_rev0_spec(d_vec[i], st)
                        } else {
                            0i64
                        }
                    });
                    match decode_q_adaptive_rev0_spec(
                        bb, pos, u_q8_perm, fg_valid, eff_shape, eff_strides, Rev0DitherScaleSpec::Uniform,
                    ) {
                        None => None,
                        Some((q_perm, _p1)) => Some(build_wide_triplet_var_steps_spec(
                            n, dt, fg_valid, elem_steps, q_perm, d_vec,
                        )),
                    }
                }
            },
        }
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
fn decode_lossy_exact_slices_int_fg_ext_exec(
    reader: &mut BitReader<'_>,
    n: usize,
    origin: &[usize],
    clipped: &[usize],
    perm: &[usize],
    eff_shape: &[usize],
    eff_strides: &[usize],
    dt: Rev0Dtype,
    axis: usize,
    steps: &[u64],
    fg_valid: &[bool],
    r64_perm_opt: Option<Vec<u64>>,
    want_wide: bool,
) -> (res: Result<(Vec<u64>, Option<Rev0WideTriplet>), LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        clipped@.len() == origin@.len(),
        perm@.len() == origin@.len(),
        crate::order::is_valid_perm(perm@, clipped@.len()),
        n as nat == shape_prod_spec(clipped@, clipped@.len() as int),
        eff_shape@.len() == eff_strides@.len(),
        eff_shape@.len() <= 15,
        fg_valid@.len() == n,
        n as nat == shape_prod_spec(eff_shape@, eff_shape@.len() as int),
        forall|a: int| #![trigger eff_strides@[a]] 0 <= a < eff_strides@.len() ==>
            1 <= (eff_strides@[a] as nat) <= (n as nat) + 1,
        match r64_perm_opt {
            Some(rv) => rv@.len() == n,
            None => true,
        },
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok((out, wide_opt)) => {
                out@.len() == n
                && decode_lossy_exact_slices_int_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    origin@,
                    clipped@,
                    perm@,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    axis,
                    steps@,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ) == Some((out@, final(reader).pos() as int))
                && (!want_wide ==> wide_opt.is_none())
                && match wide_opt {
                    Some(wt) => {
                        wt.has_wide@.len() == n
                        && wt.lo_wide@.len() == n
                        && wt.hi_wide@.len() == n
                        && decode_lossy_exact_slices_int_fg_wide_spec(
                            bytes_bits(old(reader).data_spec()),
                            old(reader).pos() as int,
                            n,
                            origin@,
                            clipped@,
                            perm@,
                            eff_shape@,
                            eff_strides@,
                            dt,
                            axis,
                            steps@,
                            fg_valid@,
                            match r64_perm_opt {
                                Some(rv) => Some(rv@),
                                None => None,
                            },
                            want_wide,
                        ) == Some(wt.spec_view())
                    }
                    None => decode_lossy_exact_slices_int_fg_wide_spec(
                        bytes_bits(old(reader).data_spec()),
                        old(reader).pos() as int,
                        n,
                        origin@,
                        clipped@,
                        perm@,
                        eff_shape@,
                        eff_strides@,
                        dt,
                        axis,
                        steps@,
                        fg_valid@,
                        match r64_perm_opt {
                            Some(rv) => Some(rv@),
                            None => None,
                        },
                        want_wide,
                    ).is_none(),
                }
            }
            Err(_) => {
                decode_lossy_exact_slices_int_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    origin@,
                    clipped@,
                    perm@,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    axis,
                    steps@,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_lossy_exact_slices_int_fg_spec);
        reveal(decode_lossy_exact_slices_int_fg_wide_spec);
    }
    if dt.is_float() || axis >= origin.len() {
        return Err(LpcodecError::InvalidHeader("invalid exact_slices_int spec"));
    }
    let perm_gidx = gather_perm_slice_gidx_rev0(origin, clipped, perm, axis, steps.len(), n)?;
    let elem_steps = map_gidx_to_steps_exec(perm_gidx.as_slice(), steps, n)?;
    let mut step_inv40: Vec<u64> = Vec::with_capacity(steps.len());
    let mut step_qcap: Vec<u64> = Vec::with_capacity(steps.len());
    let mut si: usize = 0;
    while si < steps.len()
        invariant
            0 <= si <= steps@.len(),
            dt.is_canonical_spec(),
            !dt.is_float_spec(),
            step_inv40@.len() == si,
            step_qcap@.len() == si,
            forall|k: int| #![trigger step_inv40@[k]] 0 <= k < si ==> ({
                let st = steps@[k];
                let iv = step_inv40@[k];
                (st >= 3 && st <= 65_535 ==> (
                    (iv as nat) * (st as nat) >= 0x100_0000_0000nat
                    && (iv as nat) * (st as nat) < 0x100_0000_0000nat + (st as nat)
                ))
            }),
            forall|k: int| #![trigger step_qcap@[k]] 0 <= k < si ==>
                step_qcap@[k] == int_dither_step_qcap_rev0_spec(dt, steps@[k]),
        decreases steps@.len() - si,
    {
        step_inv40.push(inv40_for_step_rev0(steps[si]));
        step_qcap.push(int_dither_step_qcap_rev0(dt, steps[si]));
        si += 1;
    }
    let ghost opt_r64 = match &r64_perm_opt {
        Some(rv) => Some(rv@),
        None => None,
    };
    let mut d_vec: Vec<i64> = Vec::with_capacity(n);
    let mut u_q8_perm: Vec<i16> = Vec::with_capacity(n);
    let mut i0: usize = 0;
    while i0 < n
        invariant
            0 <= i0 <= n,
            fg_valid@.len() == n,
            perm_gidx@.len() == n,
            elem_steps@.len() == n,
            step_inv40@.len() == steps@.len(),
            forall|k: int| #![trigger step_inv40@[k]] 0 <= k < steps@.len() ==> ({
                let st = steps@[k];
                let iv = step_inv40@[k];
                (st >= 3 && st <= 65_535 ==> (
                    (iv as nat) * (st as nat) >= 0x100_0000_0000nat
                    && (iv as nat) * (st as nat) < 0x100_0000_0000nat + (st as nat)
                ))
            }),
            match r64_perm_opt {
                Some(rv) => rv@.len() == n && opt_r64 == Some(rv@),
                None => opt_r64.is_none(),
            },
            d_vec@.len() == i0,
            u_q8_perm@.len() == i0,
            forall|k: int| 0 <= k < i0 ==> #[trigger] d_vec@[k] == ({
                let st = elem_steps@[k];
                if fg_valid@[k] && st >= 3 {
                    match opt_r64 {
                        Some(r64s) => dither_int_mulhi64_spec(r64s[k], st),
                        None => 0i64,
                    }
                } else {
                    0i64
                }
            }),
            forall|k: int| 0 <= k < i0 ==> (#[trigger] u_q8_perm@[k] as i64) == ({
                let st = elem_steps@[k];
                if fg_valid@[k] && st >= 3 && opt_r64.is_some() {
                    d_to_u_q8_rev0_spec(d_vec@[k], st)
                } else {
                    0i64
                }
            }),
        decreases n - i0,
    {
        let st = elem_steps[i0];
        if fg_valid[i0] && st >= 3 {
            match &r64_perm_opt {
                Some(r64s) => {
                    let d = dither_int_mulhi64(r64s[i0], st);
                    let gi = perm_gidx[i0];
                    d_vec.push(d);
                    if gi < (step_inv40.len() as u64) && steps[gi as usize] == st {
                        let iv = step_inv40[gi as usize];
                        u_q8_perm.push(d_to_u_q8_inv40_rev0(d, st, iv) as i16);
                    } else {
                        u_q8_perm.push(d_to_u_q8_rev0(d, st) as i16);
                    }
                }
                None => {
                    d_vec.push(0i64);
                    u_q8_perm.push(0i16);
                }
            }
        } else {
            d_vec.push(0i64);
            u_q8_perm.push(0i16);
        }
        i0 += 1;
    }
    let ghost d_spec = Seq::new(n as nat, |k: int| {
        let st = elem_steps@[k];
        if fg_valid@[k] && st >= 3 {
            match opt_r64 {
                Some(r64s) => dither_int_mulhi64_spec(r64s[k], st),
                None => 0i64,
            }
        } else {
            0i64
        }
    });
    proof {
        assert(d_vec@ =~= d_spec);
        assert(u_q8_i16_to_i64_seq(u_q8_perm@) =~= Seq::new(n as nat, |k: int| {
            let st = elem_steps@[k];
            if fg_valid@[k] && st >= 3 && opt_r64.is_some() {
                d_to_u_q8_rev0_spec(d_spec[k], st)
            } else {
                0i64
            }
        }));
    }
    let q_perm = decode_q_adaptive_rev0(
        reader,
        u_q8_perm.as_slice(),
        fg_valid,
        eff_shape,
        eff_strides,
        Rev0DitherScale::Uniform,
    )?;
    let has_r64 = r64_perm_opt.is_some();
    let w_le_32 = dt.bit_width() <= 32;
    let fg_recon_raw: Vec<u64> = match r64_perm_opt {
        Some(mut rv) => {
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    dt.is_canonical_spec(),
                    !dt.is_float_spec(),
                    w_le_32 == (dt.bit_width_spec() <= 32),
                    perm_gidx@.len() == n,
                    step_qcap@.len() == steps@.len(),
                    forall|k: int| #![trigger step_qcap@[k]] 0 <= k < steps@.len() ==>
                        step_qcap@[k] == int_dither_step_qcap_rev0_spec(dt, steps@[k]),
                    q_perm@.len() == n,
                    elem_steps@.len() == n,
                    d_vec@.len() == n,
                    rv@.len() == n,
                    forall|k: int| 0 <= k < i ==> #[trigger] rv@[k] == ({
                        let st = elem_steps@[k];
                        if st <= 1 {
                            int_signed_to_raw_rev0_spec(dt, q_perm@[k])
                        } else {
                            int_dither_recon_rev0_spec(dt, q_perm@[k], st, d_vec@[k])
                        }
                    }),
                decreases n - i,
            {
                let st = elem_steps[i];
                if st <= 1 {
                    rv.set(i, int_signed_to_raw_rev0(dt, q_perm[i]));
                } else {
                    let di = d_vec[i];
                    let gi = perm_gidx[i];
                    let r = if w_le_32
                        && st <= 0xFFFF_FFFFu64
                        && -0x1_0000_0000i64 <= di
                        && di <= 0x1_0000_0000i64
                        && gi < (step_qcap.len() as u64)
                        && steps[gi as usize] == st
                    {
                        int_dither_recon_precomp_rev0(dt, q_perm[i], st, di, step_qcap[gi as usize])
                    } else {
                        int_dither_recon_rev0(dt, q_perm[i], st, di)
                    };
                    rv.set(i, r);
                }
                i += 1;
            }
            rv
        }
        None => {
            let mut out: Vec<u64> = Vec::with_capacity(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    dt.is_canonical_spec(),
                    !dt.is_float_spec(),
                    w_le_32 == (dt.bit_width_spec() <= 32),
                    perm_gidx@.len() == n,
                    step_qcap@.len() == steps@.len(),
                    forall|k: int| #![trigger step_qcap@[k]] 0 <= k < steps@.len() ==>
                        step_qcap@[k] == int_dither_step_qcap_rev0_spec(dt, steps@[k]),
                    q_perm@.len() == n,
                    elem_steps@.len() == n,
                    d_vec@.len() == n,
                    out@.len() == i,
                    forall|k: int| 0 <= k < i ==> #[trigger] out@[k] == ({
                        let st = elem_steps@[k];
                        if st <= 1 {
                            int_signed_to_raw_rev0_spec(dt, q_perm@[k])
                        } else {
                            int_dither_recon_rev0_spec(dt, q_perm@[k], st, d_vec@[k])
                        }
                    }),
                decreases n - i,
            {
                let st = elem_steps[i];
                if st <= 1 {
                    out.push(int_signed_to_raw_rev0(dt, q_perm[i]));
                } else {
                    let di = d_vec[i];
                    let gi = perm_gidx[i];
                    let r = if w_le_32
                        && st <= 0xFFFF_FFFFu64
                        && -0x1_0000_0000i64 <= di
                        && di <= 0x1_0000_0000i64
                        && gi < (step_qcap.len() as u64)
                        && steps[gi as usize] == st
                    {
                        int_dither_recon_precomp_rev0(dt, q_perm[i], st, di, step_qcap[gi as usize])
                    } else {
                        int_dither_recon_rev0(dt, q_perm[i], st, di)
                    };
                    out.push(r);
                }
                i += 1;
            }
            out
        }
    };
    let wide_opt: Option<Rev0WideTriplet> = if want_wide && has_r64 {
        Some(build_wide_triplet_var_steps_exec(
            n,
            dt,
            fg_valid,
            elem_steps.as_slice(),
            q_perm.as_slice(),
            d_vec.as_slice(),
        ))
    } else {
        None
    };
    proof {
        assert(fg_recon_raw@ =~= Seq::new(n as nat, |k: int| {
            let st = elem_steps@[k];
            if st <= 1 {
                int_signed_to_raw_rev0_spec(dt, q_perm@[k])
            } else {
                int_dither_recon_rev0_spec(dt, q_perm@[k], st, d_vec@[k])
            }
        }));
    }
    Ok((fg_recon_raw, wide_opt))
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
fn decode_lossy_exact_slices_int_fg_exec(
    reader: &mut BitReader<'_>,
    n: usize,
    origin: &[usize],
    clipped: &[usize],
    perm: &[usize],
    eff_shape: &[usize],
    eff_strides: &[usize],
    dt: Rev0Dtype,
    axis: usize,
    steps: &[u64],
    fg_valid: &[bool],
    r64_perm_opt: Option<Vec<u64>>,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        clipped@.len() == origin@.len(),
        perm@.len() == origin@.len(),
        crate::order::is_valid_perm(perm@, clipped@.len()),
        n as nat == shape_prod_spec(clipped@, clipped@.len() as int),
        eff_shape@.len() == eff_strides@.len(),
        eff_shape@.len() <= 15,
        fg_valid@.len() == n,
        n as nat == shape_prod_spec(eff_shape@, eff_shape@.len() as int),
        forall|a: int| #![trigger eff_strides@[a]] 0 <= a < eff_strides@.len() ==>
            1 <= (eff_strides@[a] as nat) <= (n as nat) + 1,
        match r64_perm_opt {
            Some(rv) => rv@.len() == n,
            None => true,
        },
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(out) => {
                out@.len() == n
                && decode_lossy_exact_slices_int_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    origin@,
                    clipped@,
                    perm@,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    axis,
                    steps@,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ) == Some((out@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_lossy_exact_slices_int_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    origin@,
                    clipped@,
                    perm@,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    axis,
                    steps@,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ).is_none()
            }
        },
{
    let (fg_recon_raw, _) = decode_lossy_exact_slices_int_fg_ext_exec(
        reader, n, origin, clipped, perm, eff_shape, eff_strides, dt, axis, steps, fg_valid,
        r64_perm_opt, false,
    )?;
    Ok(fg_recon_raw)
}

#[verifier::opaque]
pub open spec fn map_gidx_to_scales_loop_spec(
    perm_gidx: Seq<u64>,
    scales: Seq<Option<(u64, u32)>>,
    i: nat,
    n: usize,
    acc: Seq<Option<(u64, u32)>>,
) -> Option<Seq<Option<(u64, u32)>>>
    decreases (n as nat) - i,
{
    if i >= n as nat {
        Some(acc)
    } else {
        let gc: usize = perm_gidx[i as int] as usize;
        if (gc as nat) != (perm_gidx[i as int] as nat) || (gc as int) >= scales.len() {
            None
        } else {
            let sc = scales[gc as int];
            match sc {
                Some((_, bb)) => {
                    if bb == 0 || bb > 16 {
                        None
                    } else {
                        map_gidx_to_scales_loop_spec(perm_gidx, scales, i + 1, n, acc.push(sc))
                    }
                }
                None => map_gidx_to_scales_loop_spec(perm_gidx, scales, i + 1, n, acc.push(None)),
            }
        }
    }
}

fn map_gidx_to_scales_exec(
    perm_gidx: &[u64],
    scales: &[Option<(u64, u32)>],
    n: usize,
) -> (res: Result<Vec<Option<(u64, u32)>>, LpcodecError>)
    requires
        perm_gidx@.len() == n,
    ensures
        match res {
            Ok(es) => {
                es@.len() == n
                && (forall|k: int| 0 <= k < n ==> match #[trigger] es@[k] {
                    Some((_, bb)) => 1 <= bb <= 16,
                    None => true,
                })
                && map_gidx_to_scales_loop_spec(perm_gidx@, scales@, 0, n, Seq::empty())
                    == Some(es@)
            }
            Err(_) => {
                map_gidx_to_scales_loop_spec(perm_gidx@, scales@, 0, n, Seq::empty()).is_none()
            }
        },
{
    let ghost init_m = map_gidx_to_scales_loop_spec(perm_gidx@, scales@, 0, n, Seq::empty());
    let mut es: Vec<Option<(u64, u32)>> = Vec::with_capacity(n);
    proof { assert(es@ =~= Seq::empty()); }
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            perm_gidx@.len() == n,
            es@.len() == i,
            forall|k: int| 0 <= k < i ==> match #[trigger] es@[k] {
                Some((_, bb)) => 1 <= bb <= 16,
                None => true,
            },
            init_m == map_gidx_to_scales_loop_spec(perm_gidx@, scales@, i as nat, n, es@),
            init_m == map_gidx_to_scales_loop_spec(perm_gidx@, scales@, 0, n, Seq::empty()),
        decreases n - i,
    {
        let ghost pre_e = es@;
        let g64 = perm_gidx[i];
        #[cfg_attr(verus_only, verifier::truncate)]
        let gc = g64 as usize;
        if (gc as u64) != g64 || gc >= scales.len() {
            proof {
                assert(map_gidx_to_scales_loop_spec(perm_gidx@, scales@, i as nat, n, pre_e).is_none())
                    by { reveal(map_gidx_to_scales_loop_spec); };
            }
            return Err(LpcodecError::InvalidHeader("permuted slice scale out of bounds"));
        }
        let sc = scales[gc];
        if let Some((_, bb)) = sc {
            if bb == 0 || bb > 16 {
                proof {
                    assert(map_gidx_to_scales_loop_spec(perm_gidx@, scales@, i as nat, n, pre_e).is_none())
                        by { reveal(map_gidx_to_scales_loop_spec); };
                }
                return Err(LpcodecError::InvalidHeader("invalid slice b_bits"));
            }
        }
        es.push(sc);
        proof {
            assert(es@ =~= pre_e.push(sc));
            assert(map_gidx_to_scales_loop_spec(perm_gidx@, scales@, i as nat, n, pre_e)
                == map_gidx_to_scales_loop_spec(perm_gidx@, scales@, (i + 1) as nat, n, es@))
                by { reveal(map_gidx_to_scales_loop_spec); };
        }
        i += 1;
    }
    proof {
        assert(map_gidx_to_scales_loop_spec(perm_gidx@, scales@, n as nat, n, es@) == Some(es@))
            by { reveal(map_gidx_to_scales_loop_spec); };
    }
    Ok(es)
}

#[verifier::opaque]
pub open spec fn decode_lossy_exact_slices_float_fg_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    eff_shape: Seq<usize>,
    eff_strides: Seq<usize>,
    dt: Rev0Dtype,
    axis: usize,
    scales: Seq<Option<(u64, u32)>>,
    fg_valid: Seq<bool>,
    r64_perm_opt: Option<Seq<u64>>,
) -> Option<(Seq<u64>, int)> {
    match dt.to_base_dtype_spec() {
        None => None,
        Some(fdt) => {
            if !fdt.is_float_spec() || (axis as int) >= origin.len() {
                None
            } else {
                match gather_perm_slice_gidx_rev0_spec(
                    origin,
                    clipped,
                    perm,
                    axis,
                    scales.len() as usize,
                    n,
                ) {
                    None => None,
                    Some(perm_gidx) => {
                        match map_gidx_to_scales_loop_spec(perm_gidx, scales, 0, n, Seq::empty()) {
                            None => None,
                            Some(elem_scales) => {
                                let u_q8_perm = Seq::new(n as nat, |i: int| {
                                    if fg_valid[i] {
                                        match (elem_scales[i], r64_perm_opt) {
                                            (Some((_, b)), Some(r64s)) => {
                                                dyadic_u_odd_to_q8_rev0_spec(
                                                    dither_dyadic_odd_rev0_spec(r64s[i], b),
                                                    b,
                                                )
                                            }
                                            _ => 0i64,
                                        }
                                    } else {
                                        0i64
                                    }
                                });
                                match decode_q_adaptive_rev0_spec(
                                    bb,
                                    pos,
                                    u_q8_perm,
                                    fg_valid,
                                    eff_shape,
                                    eff_strides,
                                    Rev0DitherScaleSpec::Uniform,
                                ) {
                                    None => None,
                                    Some((q_perm, p1)) => {
                                        let out = Seq::new(n as nat, |i: int| match elem_scales[i] {
                                            None => 0u64,
                                            Some((sb, b)) => match r64_perm_opt {
                                                Some(rv) => float_abs_dither_recon_rev0_spec(
                                                    fdt, q_perm[i], sb, b, rv[i],
                                                ),
                                                None => float_abs_no_dither_recon_rev0_spec(
                                                    fdt, q_perm[i], sb, b,
                                                ),
                                            },
                                        });
                                        Some((out, p1))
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

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
fn decode_lossy_exact_slices_float_fg_exec(
    reader: &mut BitReader<'_>,
    n: usize,
    origin: &[usize],
    clipped: &[usize],
    perm: &[usize],
    eff_shape: &[usize],
    eff_strides: &[usize],
    dt: Rev0Dtype,
    axis: usize,
    scales: &[Option<(u64, u32)>],
    fg_valid: &[bool],
    r64_perm_opt: Option<Vec<u64>>,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        clipped@.len() == origin@.len(),
        perm@.len() == origin@.len(),
        crate::order::is_valid_perm(perm@, clipped@.len()),
        n as nat == shape_prod_spec(clipped@, clipped@.len() as int),
        eff_shape@.len() == eff_strides@.len(),
        eff_shape@.len() <= 15,
        fg_valid@.len() == n,
        n as nat == shape_prod_spec(eff_shape@, eff_shape@.len() as int),
        forall|a: int| #![trigger eff_strides@[a]] 0 <= a < eff_strides@.len() ==>
            1 <= (eff_strides@[a] as nat) <= (n as nat) + 1,
        match r64_perm_opt {
            Some(rv) => rv@.len() == n,
            None => true,
        },
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(out) => {
                out@.len() == n
                && decode_lossy_exact_slices_float_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    origin@,
                    clipped@,
                    perm@,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    axis,
                    scales@,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ) == Some((out@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_lossy_exact_slices_float_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    origin@,
                    clipped@,
                    perm@,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    axis,
                    scales@,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ).is_none()
            }
        },
{
    proof { reveal(decode_lossy_exact_slices_float_fg_spec); }
    let fdt = match dt.to_base_dtype() {
        Some(f) => {
            if !f.is_float() {
                return Err(LpcodecError::InvalidHeader("exact_slices_float on int dtype"));
            }
            f
        }
        None => return Err(LpcodecError::InvalidHeader("exact_slices_float on int dtype")),
    };
    if axis >= origin.len() {
        return Err(LpcodecError::InvalidHeader("invalid exact_slices_float axis"));
    }
    let perm_gidx = gather_perm_slice_gidx_rev0(origin, clipped, perm, axis, scales.len(), n)?;
    let elem_scales = map_gidx_to_scales_exec(perm_gidx.as_slice(), scales, n)?;
    let ghost opt_r64 = match &r64_perm_opt {
        Some(rv) => Some(rv@),
        None => None,
    };
    let mut u_q8_perm: Vec<i16> = Vec::with_capacity(n);
    let mut i0: usize = 0;
    while i0 < n
        invariant
            0 <= i0 <= n,
            fg_valid@.len() == n,
            elem_scales@.len() == n,
            forall|k: int| 0 <= k < n ==> match #[trigger] elem_scales@[k] {
                Some((_, b)) => 1 <= b <= 16,
                None => true,
            },
            match r64_perm_opt {
                Some(rv) => rv@.len() == n && opt_r64 == Some(rv@),
                None => opt_r64.is_none(),
            },
            u_q8_perm@.len() == i0,
            forall|k: int| 0 <= k < i0 ==> (#[trigger] u_q8_perm@[k] as i64) == (
                if fg_valid@[k] {
                    match (elem_scales@[k], opt_r64) {
                        (Some((_, b)), Some(r64s)) => dyadic_u_odd_to_q8_rev0_spec(
                            dither_dyadic_odd_rev0_spec(r64s[k], b),
                            b,
                        ),
                        _ => 0i64,
                    }
                } else {
                    0i64
                }
            ),
        decreases n - i0,
    {
        let u_i: i64 = if fg_valid[i0] {
            let sc_i = elem_scales[i0];
            match (sc_i, &r64_perm_opt) {
                (Some((_, b)), Some(r64s)) => {
                    let u_odd = dither_dyadic_odd_rev0(r64s[i0], b);
                    dyadic_u_odd_to_q8_rev0(u_odd, b)
                }
                _ => 0i64,
            }
        } else {
            0i64
        };
        u_q8_perm.push(u_i as i16);
        i0 += 1;
    }
    proof {
        assert(u_q8_i16_to_i64_seq(u_q8_perm@) =~= Seq::new(n as nat, |k: int| {
            if fg_valid@[k] {
                match (elem_scales@[k], opt_r64) {
                    (Some((_, b)), Some(r64s)) => dyadic_u_odd_to_q8_rev0_spec(
                        dither_dyadic_odd_rev0_spec(r64s[k], b),
                        b,
                    ),
                    _ => 0i64,
                }
            } else {
                0i64
            }
        }));
    }
    let q_perm = decode_q_adaptive_rev0(
        reader,
        u_q8_perm.as_slice(),
        fg_valid,
        eff_shape,
        eff_strides,
        Rev0DitherScale::Uniform,
    )?;
    let fg_recon_raw: Vec<u64> = match r64_perm_opt {
        Some(mut rv) => {
            let ghost orig_rv = rv@;
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    fdt.is_float_spec(),
                    q_perm@.len() == n,
                    elem_scales@.len() == n,
                    forall|k: int| 0 <= k < n ==> match #[trigger] elem_scales@[k] {
                        Some((_, b)) => 1 <= b <= 16,
                        None => true,
                    },
                    orig_rv.len() == n,
                    rv@.len() == n,
                    opt_r64 == Some(orig_rv),
                    forall|k: int| i <= k < n ==> rv@[k] == orig_rv[k],
                    forall|k: int| 0 <= k < i ==> #[trigger] rv@[k] == (match elem_scales@[k] {
                        None => 0u64,
                        Some((sb, b)) => float_abs_dither_recon_rev0_spec(fdt, q_perm@[k], sb, b, orig_rv[k]),
                    }),
                decreases n - i,
            {
                let sc_i = elem_scales[i];
                let rec: u64 = match sc_i {
                    None => 0u64,
                    Some((sb, b)) => float_abs_dither_recon_rev0(fdt, q_perm[i], sb, b, rv[i]),
                };
                rv.set(i, rec);
                i += 1;
            }
            rv
        }
        None => {
            let mut out: Vec<u64> = Vec::with_capacity(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    fdt.is_float_spec(),
                    q_perm@.len() == n,
                    elem_scales@.len() == n,
                    forall|k: int| 0 <= k < n ==> match #[trigger] elem_scales@[k] {
                        Some((_, b)) => 1 <= b <= 16,
                        None => true,
                    },
                    opt_r64.is_none(),
                    out@.len() == i,
                    forall|k: int| 0 <= k < i ==> #[trigger] out@[k] == (match elem_scales@[k] {
                        None => 0u64,
                        Some((sb, b)) => float_abs_no_dither_recon_rev0_spec(fdt, q_perm@[k], sb, b),
                    }),
                decreases n - i,
            {
                let sc_i = elem_scales[i];
                let rec: u64 = match sc_i {
                    None => 0u64,
                    Some((sb, b)) => float_abs_no_dither_recon_rev0(fdt, q_perm[i], sb, b),
                };
                out.push(rec);
                i += 1;
            }
            out
        }
    };
    proof {
        assert(fg_recon_raw@ =~= Seq::new(n as nat, |k: int| match elem_scales@[k] {
            None => 0u64,
            Some((sb, b)) => match opt_r64 {
                Some(rv) => float_abs_dither_recon_rev0_spec(fdt, q_perm@[k], sb, b, rv[k]),
                None => float_abs_no_dither_recon_rev0_spec(fdt, q_perm@[k], sb, b),
            },
        }));
    }
    Ok(fg_recon_raw)
}

#[verifier::opaque]
pub open spec fn is_uniform_u64_fg_loop_spec(
    vals: Seq<u64>,
    fg_valid: Seq<bool>,
    first: Option<u64>,
    i: nat,
) -> bool
    decreases vals.len() - i,
{
    if i >= vals.len() {
        true
    } else if !fg_valid[i as int] {
        is_uniform_u64_fg_loop_spec(vals, fg_valid, first, i + 1)
    } else {
        match first {
            None => is_uniform_u64_fg_loop_spec(vals, fg_valid, Some(vals[i as int]), i + 1),
            Some(f0) => {
                if f0 != vals[i as int] {
                    false
                } else {
                    is_uniform_u64_fg_loop_spec(vals, fg_valid, first, i + 1)
                }
            }
        }
    }
}

fn check_uniform_u64_fg_exec(vals: &[u64], fg_valid: &[bool]) -> (u: bool)
    requires
        vals@.len() == fg_valid@.len(),
    ensures
        u == is_uniform_u64_fg_loop_spec(vals@, fg_valid@, None, 0),
{
    let n = vals.len();
    let ghost init_u = is_uniform_u64_fg_loop_spec(vals@, fg_valid@, None, 0);
    let mut first: Option<u64> = None;
    let mut u = true;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == vals@.len(),
            fg_valid@.len() == n,
            init_u == (u && is_uniform_u64_fg_loop_spec(vals@, fg_valid@, first, i as nat)),
            init_u == is_uniform_u64_fg_loop_spec(vals@, fg_valid@, None, 0),
        decreases n - i,
    {
        let ghost pre_u = u;
        let ghost pre_f = first;
        if fg_valid[i] {
            match first {
                None => first = Some(vals[i]),
                Some(f0) => {
                    if f0 != vals[i] {
                        u = false;
                    }
                }
            }
        }
        proof {
            if !pre_u {
                assert(!u);
            } else {
                assert(is_uniform_u64_fg_loop_spec(vals@, fg_valid@, pre_f, i as nat)
                    == (u && is_uniform_u64_fg_loop_spec(vals@, fg_valid@, first, (i + 1) as nat)))
                    by { reveal(is_uniform_u64_fg_loop_spec); };
            }
        }
        i += 1;
    }
    proof {
        assert(is_uniform_u64_fg_loop_spec(vals@, fg_valid@, first, n as nat))
            by { reveal(is_uniform_u64_fg_loop_spec); };
    }
    u
}

#[verifier::opaque]
pub open spec fn is_uniform_u8_fg_loop_spec(
    vals: Seq<u8>,
    fg_valid: Seq<bool>,
    first: Option<u8>,
    i: nat,
) -> bool
    decreases vals.len() - i,
{
    if i >= vals.len() {
        true
    } else if !fg_valid[i as int] {
        is_uniform_u8_fg_loop_spec(vals, fg_valid, first, i + 1)
    } else {
        match first {
            None => is_uniform_u8_fg_loop_spec(vals, fg_valid, Some(vals[i as int]), i + 1),
            Some(f0) => {
                if f0 != vals[i as int] {
                    false
                } else {
                    is_uniform_u8_fg_loop_spec(vals, fg_valid, first, i + 1)
                }
            }
        }
    }
}

fn check_uniform_u8_fg_exec(vals: &[u8], fg_valid: &[bool]) -> (u: bool)
    requires
        vals@.len() == fg_valid@.len(),
    ensures
        u == is_uniform_u8_fg_loop_spec(vals@, fg_valid@, None, 0),
{
    let n = vals.len();
    let ghost init_u = is_uniform_u8_fg_loop_spec(vals@, fg_valid@, None, 0);
    let mut first: Option<u8> = None;
    let mut u = true;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == vals@.len(),
            fg_valid@.len() == n,
            init_u == (u && is_uniform_u8_fg_loop_spec(vals@, fg_valid@, first, i as nat)),
            init_u == is_uniform_u8_fg_loop_spec(vals@, fg_valid@, None, 0),
        decreases n - i,
    {
        let ghost pre_u = u;
        let ghost pre_f = first;
        if fg_valid[i] {
            match first {
                None => first = Some(vals[i]),
                Some(f0) => {
                    if f0 != vals[i] {
                        u = false;
                    }
                }
            }
        }
        proof {
            if !pre_u {
                assert(!u);
            } else {
                assert(is_uniform_u8_fg_loop_spec(vals@, fg_valid@, pre_f, i as nat)
                    == (u && is_uniform_u8_fg_loop_spec(vals@, fg_valid@, first, (i + 1) as nat)))
                    by { reveal(is_uniform_u8_fg_loop_spec); };
            }
        }
        i += 1;
    }
    proof {
        assert(is_uniform_u8_fg_loop_spec(vals@, fg_valid@, first, n as nat))
            by { reveal(is_uniform_u8_fg_loop_spec); };
    }
    u
}

#[verifier::opaque]
pub open spec fn decode_lossy_smooth_knot_int_fg_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    eff_shape: Seq<usize>,
    eff_strides: Seq<usize>,
    dt: Rev0Dtype,
    axis_modes: Seq<AxisKnotMode>,
    knot_shape: Seq<usize>,
    knots: Seq<u8>,
    base_half: u64,
    fg_valid: Seq<bool>,
    r64_perm_opt: Option<Seq<u64>>,
) -> Option<(Seq<u64>, int)> {
    if dt.is_float_spec() || base_half == 0 {
        None
    } else {
        match eval_subchunk_knot_levels_perm_rev0_spec(
            axis_modes, knot_shape, knots, origin, clipped, perm, n,
        ) {
            None => None,
            Some(q4_levels) => {
                let elem_steps = Seq::new(n as nat, |i: int| {
                    int_q4_step_spec(dt, base_half, q4_levels[i])
                });
                let is_unif = is_uniform_u64_fg_loop_spec(elem_steps, fg_valid, None, 0);
                let d_vec = Seq::new(n as nat, |i: int| {
                    let st = elem_steps[i];
                    if fg_valid[i] && st >= 3 {
                        match r64_perm_opt {
                            Some(r64s) => dither_int_mulhi64_spec(r64s[i], st),
                            None => 0i64,
                        }
                    } else {
                        0i64
                    }
                });
                let u_q8_perm = Seq::new(n as nat, |i: int| {
                    let st = elem_steps[i];
                    if fg_valid[i] && st >= 3 && r64_perm_opt.is_some() {
                        d_to_u_q8_rev0_spec(d_vec[i], st)
                    } else {
                        0i64
                    }
                });
                let scale = if is_unif {
                    Rev0DitherScaleSpec::Uniform
                } else {
                    Rev0DitherScaleSpec::IntStep {
                        dt,
                        steps: elem_steps,
                        d_vec,
                    }
                };
                match decode_q_adaptive_rev0_spec(
                    bb, pos, u_q8_perm, fg_valid, eff_shape, eff_strides, scale,
                ) {
                    None => None,
                    Some((q_perm, p1)) => {
                        let out = Seq::new(n as nat, |i: int| {
                            let st = elem_steps[i];
                            if st <= 1 {
                                int_signed_to_raw_rev0_spec(dt, q_perm[i])
                            } else {
                                int_dither_recon_rev0_spec(dt, q_perm[i], st, d_vec[i])
                            }
                        });
                        Some((out, p1))
                    }
                }
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_lossy_smooth_knot_int_fg_wide_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    eff_shape: Seq<usize>,
    eff_strides: Seq<usize>,
    dt: Rev0Dtype,
    axis_modes: Seq<AxisKnotMode>,
    knot_shape: Seq<usize>,
    knots: Seq<u8>,
    base_half: u64,
    fg_valid: Seq<bool>,
    r64_perm_opt: Option<Seq<u64>>,
    want_wide: bool,
) -> Option<Rev0WideTripletSpec> {
    if !want_wide || dt.is_float_spec() || base_half == 0 || r64_perm_opt.is_none() {
        None
    } else {
        match eval_subchunk_knot_levels_perm_rev0_spec(
            axis_modes, knot_shape, knots, origin, clipped, perm, n,
        ) {
            None => None,
            Some(q4_levels) => {
                let elem_steps = Seq::new(n as nat, |i: int| {
                    int_q4_step_spec(dt, base_half, q4_levels[i])
                });
                let is_unif = is_uniform_u64_fg_loop_spec(elem_steps, fg_valid, None, 0);
                let d_vec = Seq::new(n as nat, |i: int| {
                    let st = elem_steps[i];
                    if fg_valid[i] && st >= 3 {
                        match r64_perm_opt {
                            Some(r64s) => dither_int_mulhi64_spec(r64s[i], st),
                            None => 0i64,
                        }
                    } else {
                        0i64
                    }
                });
                let u_q8_perm = Seq::new(n as nat, |i: int| {
                    let st = elem_steps[i];
                    if fg_valid[i] && st >= 3 && r64_perm_opt.is_some() {
                        d_to_u_q8_rev0_spec(d_vec[i], st)
                    } else {
                        0i64
                    }
                });
                let scale = if is_unif {
                    Rev0DitherScaleSpec::Uniform
                } else {
                    Rev0DitherScaleSpec::IntStep {
                        dt,
                        steps: elem_steps,
                        d_vec,
                    }
                };
                match decode_q_adaptive_rev0_spec(
                    bb, pos, u_q8_perm, fg_valid, eff_shape, eff_strides, scale,
                ) {
                    None => None,
                    Some((q_perm, _p1)) => Some(build_wide_triplet_var_steps_spec(
                        n, dt, fg_valid, elem_steps, q_perm, d_vec,
                    )),
                }
            }
        }
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
fn decode_lossy_smooth_knot_int_fg_ext_exec(
    reader: &mut BitReader<'_>,
    n: usize,
    origin: &[usize],
    clipped: &[usize],
    perm: &[usize],
    eff_shape: &[usize],
    eff_strides: &[usize],
    dt: Rev0Dtype,
    axis_modes: &[AxisKnotMode],
    knot_shape: &[usize],
    knots: &[u8],
    base_half: u64,
    fg_valid: &[bool],
    r64_perm_opt: Option<Vec<u64>>,
    want_wide: bool,
) -> (res: Result<(Vec<u64>, Option<Rev0WideTriplet>), LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        clipped@.len() == origin@.len(),
        perm@.len() == origin@.len(),
        crate::order::is_valid_perm(perm@, clipped@.len()),
        n as nat == shape_prod_spec(clipped@, clipped@.len() as int),
        eff_shape@.len() == eff_strides@.len(),
        eff_shape@.len() <= 15,
        fg_valid@.len() == n,
        n as nat == shape_prod_spec(eff_shape@, eff_shape@.len() as int),
        forall|a: int| #![trigger eff_strides@[a]] 0 <= a < eff_strides@.len() ==>
            1 <= (eff_strides@[a] as nat) <= (n as nat) + 1,
        match r64_perm_opt {
            Some(rv) => rv@.len() == n,
            None => true,
        },
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok((out, wide_opt)) => {
                out@.len() == n
                && decode_lossy_smooth_knot_int_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    origin@,
                    clipped@,
                    perm@,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    axis_modes@,
                    knot_shape@,
                    knots@,
                    base_half,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ) == Some((out@, final(reader).pos() as int))
                && (!want_wide ==> wide_opt.is_none())
                && match wide_opt {
                    Some(wt) => {
                        wt.has_wide@.len() == n
                        && wt.lo_wide@.len() == n
                        && wt.hi_wide@.len() == n
                        && decode_lossy_smooth_knot_int_fg_wide_spec(
                            bytes_bits(old(reader).data_spec()),
                            old(reader).pos() as int,
                            n,
                            origin@,
                            clipped@,
                            perm@,
                            eff_shape@,
                            eff_strides@,
                            dt,
                            axis_modes@,
                            knot_shape@,
                            knots@,
                            base_half,
                            fg_valid@,
                            match r64_perm_opt {
                                Some(rv) => Some(rv@),
                                None => None,
                            },
                            want_wide,
                        ) == Some(wt.spec_view())
                    }
                    None => decode_lossy_smooth_knot_int_fg_wide_spec(
                        bytes_bits(old(reader).data_spec()),
                        old(reader).pos() as int,
                        n,
                        origin@,
                        clipped@,
                        perm@,
                        eff_shape@,
                        eff_strides@,
                        dt,
                        axis_modes@,
                        knot_shape@,
                        knots@,
                        base_half,
                        fg_valid@,
                        match r64_perm_opt {
                            Some(rv) => Some(rv@),
                            None => None,
                        },
                        want_wide,
                    ).is_none(),
                }
            }
            Err(_) => {
                decode_lossy_smooth_knot_int_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    origin@,
                    clipped@,
                    perm@,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    axis_modes@,
                    knot_shape@,
                    knots@,
                    base_half,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_lossy_smooth_knot_int_fg_spec);
        reveal(decode_lossy_smooth_knot_int_fg_wide_spec);
    }
    if dt.is_float() || base_half == 0 {
        return Err(LpcodecError::InvalidHeader("invalid smooth_knot_int spec"));
    }
    let q4_levels = eval_subchunk_knot_levels_perm_rev0(
        axis_modes, knot_shape, knots, origin, clipped, perm, n,
    )?;
    let ghost opt_r64 = match &r64_perm_opt {
        Some(rv) => Some(rv@),
        None => None,
    };
    let mut elem_steps: Vec<u64> = Vec::with_capacity(n);
    let mut d_vec: Vec<i64> = Vec::with_capacity(n);
    let mut u_q8_perm: Vec<i16> = Vec::with_capacity(n);
    let mut i0: usize = 0;
    while i0 < n
        invariant
            0 <= i0 <= n,
            dt.is_canonical_spec(),
            !dt.is_float_spec(),
            base_half >= 1,
            q4_levels@.len() == n,
            fg_valid@.len() == n,
            match r64_perm_opt {
                Some(rv) => rv@.len() == n && opt_r64 == Some(rv@),
                None => opt_r64.is_none(),
            },
            elem_steps@.len() == i0,
            d_vec@.len() == i0,
            u_q8_perm@.len() == i0,
            forall|k: int| 0 <= k < i0 ==> #[trigger] elem_steps@[k] == int_q4_step_spec(dt, base_half, q4_levels@[k]),
            forall|k: int| 0 <= k < i0 ==> #[trigger] d_vec@[k] == ({
                let st = elem_steps@[k];
                if fg_valid@[k] && st >= 3 {
                    match opt_r64 {
                        Some(r64s) => dither_int_mulhi64_spec(r64s[k], st),
                        None => 0i64,
                    }
                } else {
                    0i64
                }
            }),
            forall|k: int| 0 <= k < i0 ==> (#[trigger] u_q8_perm@[k] as i64) == ({
                let st = elem_steps@[k];
                if fg_valid@[k] && st >= 3 && opt_r64.is_some() {
                    d_to_u_q8_rev0_spec(d_vec@[k], st)
                } else {
                    0i64
                }
            }),
        decreases n - i0,
    {
        let st = int_q4_step(dt, base_half, q4_levels[i0]);
        elem_steps.push(st);
        if fg_valid[i0] && st >= 3 {
            match &r64_perm_opt {
                Some(r64s) => {
                    let d = dither_int_mulhi64(r64s[i0], st);
                    d_vec.push(d);
                    u_q8_perm.push(d_to_u_q8_rev0(d, st) as i16);
                }
                None => {
                    d_vec.push(0i64);
                    u_q8_perm.push(0i16);
                }
            }
        } else {
            d_vec.push(0i64);
            u_q8_perm.push(0i16);
        }
        i0 += 1;
    }
    let ghost es_spec = Seq::new(n as nat, |k: int| int_q4_step_spec(dt, base_half, q4_levels@[k]));
    let ghost d_spec = Seq::new(n as nat, |k: int| {
        let st = es_spec[k];
        if fg_valid@[k] && st >= 3 {
            match opt_r64 {
                Some(r64s) => dither_int_mulhi64_spec(r64s[k], st),
                None => 0i64,
            }
        } else {
            0i64
        }
    });
    proof {
        assert(elem_steps@ =~= es_spec);
        assert(d_vec@ =~= d_spec);
        assert(u_q8_i16_to_i64_seq(u_q8_perm@) =~= Seq::new(n as nat, |k: int| {
            let st = es_spec[k];
            if fg_valid@[k] && st >= 3 && opt_r64.is_some() {
                d_to_u_q8_rev0_spec(d_spec[k], st)
            } else {
                0i64
            }
        }));
    }
    let is_uniform_tile = check_uniform_u64_fg_exec(elem_steps.as_slice(), fg_valid);
    let scale = if is_uniform_tile {
        Rev0DitherScale::Uniform
    } else {
        Rev0DitherScale::IntStep {
            dt,
            steps: elem_steps.as_slice(),
            d_vec: d_vec.as_slice(),
        }
    };
    let q_perm = decode_q_adaptive_rev0(
        reader,
        u_q8_perm.as_slice(),
        fg_valid,
        eff_shape,
        eff_strides,
        scale,
    )?;
    let has_r64 = r64_perm_opt.is_some();
    let fg_recon_raw: Vec<u64> = match r64_perm_opt {
        Some(mut rv) => {
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    dt.is_canonical_spec(),
                    !dt.is_float_spec(),
                    q_perm@.len() == n,
                    elem_steps@.len() == n,
                    d_vec@.len() == n,
                    rv@.len() == n,
                    forall|k: int| 0 <= k < i ==> #[trigger] rv@[k] == ({
                        let st = elem_steps@[k];
                        if st <= 1 {
                            int_signed_to_raw_rev0_spec(dt, q_perm@[k])
                        } else {
                            int_dither_recon_rev0_spec(dt, q_perm@[k], st, d_vec@[k])
                        }
                    }),
                decreases n - i,
            {
                let st = elem_steps[i];
                if st <= 1 {
                    rv.set(i, int_signed_to_raw_rev0(dt, q_perm[i]));
                } else {
                    rv.set(i, int_dither_recon_rev0(dt, q_perm[i], st, d_vec[i]));
                }
                i += 1;
            }
            rv
        }
        None => {
            let mut out: Vec<u64> = Vec::with_capacity(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    dt.is_canonical_spec(),
                    !dt.is_float_spec(),
                    q_perm@.len() == n,
                    elem_steps@.len() == n,
                    d_vec@.len() == n,
                    out@.len() == i,
                    forall|k: int| 0 <= k < i ==> #[trigger] out@[k] == ({
                        let st = elem_steps@[k];
                        if st <= 1 {
                            int_signed_to_raw_rev0_spec(dt, q_perm@[k])
                        } else {
                            int_dither_recon_rev0_spec(dt, q_perm@[k], st, d_vec@[k])
                        }
                    }),
                decreases n - i,
            {
                let st = elem_steps[i];
                if st <= 1 {
                    out.push(int_signed_to_raw_rev0(dt, q_perm[i]));
                } else {
                    out.push(int_dither_recon_rev0(dt, q_perm[i], st, d_vec[i]));
                }
                i += 1;
            }
            out
        }
    };
    let wide_opt: Option<Rev0WideTriplet> = if want_wide && has_r64 {
        Some(build_wide_triplet_var_steps_exec(
            n,
            dt,
            fg_valid,
            elem_steps.as_slice(),
            q_perm.as_slice(),
            d_vec.as_slice(),
        ))
    } else {
        None
    };
    proof {
        assert(fg_recon_raw@ =~= Seq::new(n as nat, |k: int| {
            let st = elem_steps@[k];
            if st <= 1 {
                int_signed_to_raw_rev0_spec(dt, q_perm@[k])
            } else {
                int_dither_recon_rev0_spec(dt, q_perm@[k], st, d_vec@[k])
            }
        }));
    }
    Ok((fg_recon_raw, wide_opt))
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
fn decode_lossy_smooth_knot_int_fg_exec(
    reader: &mut BitReader<'_>,
    n: usize,
    origin: &[usize],
    clipped: &[usize],
    perm: &[usize],
    eff_shape: &[usize],
    eff_strides: &[usize],
    dt: Rev0Dtype,
    axis_modes: &[AxisKnotMode],
    knot_shape: &[usize],
    knots: &[u8],
    base_half: u64,
    fg_valid: &[bool],
    r64_perm_opt: Option<Vec<u64>>,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        clipped@.len() == origin@.len(),
        perm@.len() == origin@.len(),
        crate::order::is_valid_perm(perm@, clipped@.len()),
        n as nat == shape_prod_spec(clipped@, clipped@.len() as int),
        eff_shape@.len() == eff_strides@.len(),
        eff_shape@.len() <= 15,
        fg_valid@.len() == n,
        n as nat == shape_prod_spec(eff_shape@, eff_shape@.len() as int),
        forall|a: int| #![trigger eff_strides@[a]] 0 <= a < eff_strides@.len() ==>
            1 <= (eff_strides@[a] as nat) <= (n as nat) + 1,
        match r64_perm_opt {
            Some(rv) => rv@.len() == n,
            None => true,
        },
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(out) => {
                out@.len() == n
                && decode_lossy_smooth_knot_int_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    origin@,
                    clipped@,
                    perm@,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    axis_modes@,
                    knot_shape@,
                    knots@,
                    base_half,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ) == Some((out@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_lossy_smooth_knot_int_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    origin@,
                    clipped@,
                    perm@,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    axis_modes@,
                    knot_shape@,
                    knots@,
                    base_half,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ).is_none()
            }
        },
{
    let (fg_recon_raw, _) = decode_lossy_smooth_knot_int_fg_ext_exec(
        reader, n, origin, clipped, perm, eff_shape, eff_strides, dt, axis_modes, knot_shape,
        knots, base_half, fg_valid, r64_perm_opt, false,
    )?;
    Ok(fg_recon_raw)
}

#[verifier::opaque]
pub open spec fn decode_lossy_smooth_knot_float_fg_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    eff_shape: Seq<usize>,
    eff_strides: Seq<usize>,
    dt: Rev0Dtype,
    axis_modes: Seq<AxisKnotMode>,
    knot_shape: Seq<usize>,
    knots: Seq<u8>,
    base_sbits: u64,
    b_bits: u32,
    fg_valid: Seq<bool>,
    r64_perm_opt: Option<Seq<u64>>,
) -> Option<(Seq<u64>, int)> {
    match dt.to_base_dtype_spec() {
        None => None,
        Some(fdt) => {
            if !dt.is_float_spec() || !fdt.is_float_spec() || b_bits == 0 || b_bits > 16 {
                None
            } else {
                match eval_subchunk_knot_levels_perm_rev0_spec(
                    axis_modes, knot_shape, knots, origin, clipped, perm, n,
                ) {
                    None => None,
                    Some(q4_levels) => {
                        let m = mantissa_bits_spec(fdt);
                        let r0_q4: u8 = ((base_sbits >> ((m - 4) as u32)) & 15u64) as u8;
                        let is_unif = is_uniform_u8_fg_loop_spec(q4_levels, fg_valid, None, 0);
                        let u_q8_perm = Seq::new(n as nat, |i: int| {
                            if fg_valid[i] {
                                match r64_perm_opt {
                                    Some(r64s) => dyadic_u_odd_to_q8_rev0_spec(
                                        dither_dyadic_odd_rev0_spec(r64s[i], b_bits),
                                        b_bits,
                                    ),
                                    None => 0i64,
                                }
                            } else {
                                0i64
                            }
                        });
                        let scale = if is_unif {
                            Rev0DitherScaleSpec::Uniform
                        } else {
                            Rev0DitherScaleSpec::FloatQ4 {
                                q4_levels,
                                r0: r0_q4,
                            }
                        };
                        match decode_q_adaptive_rev0_spec(
                            bb, pos, u_q8_perm, fg_valid, eff_shape, eff_strides, scale,
                        ) {
                            None => None,
                            Some((q_perm, p1)) => {
                                let out = Seq::new(n as nat, |i: int| {
                                    let sb = float_q4_sbits_spec(dt, base_sbits, q4_levels[i]);
                                    match r64_perm_opt {
                                        Some(rv) => float_abs_dither_recon_rev0_spec(
                                            fdt, q_perm[i], sb, b_bits, rv[i],
                                        ),
                                        None => float_abs_no_dither_recon_rev0_spec(
                                            fdt, q_perm[i], sb, b_bits,
                                        ),
                                    }
                                });
                                Some((out, p1))
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
fn decode_lossy_smooth_knot_float_fg_exec(
    reader: &mut BitReader<'_>,
    n: usize,
    origin: &[usize],
    clipped: &[usize],
    perm: &[usize],
    eff_shape: &[usize],
    eff_strides: &[usize],
    dt: Rev0Dtype,
    axis_modes: &[AxisKnotMode],
    knot_shape: &[usize],
    knots: &[u8],
    base_sbits: u64,
    b_bits: u32,
    fg_valid: &[bool],
    r64_perm_opt: Option<Vec<u64>>,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        clipped@.len() == origin@.len(),
        perm@.len() == origin@.len(),
        crate::order::is_valid_perm(perm@, clipped@.len()),
        n as nat == shape_prod_spec(clipped@, clipped@.len() as int),
        eff_shape@.len() == eff_strides@.len(),
        eff_shape@.len() <= 15,
        fg_valid@.len() == n,
        n as nat == shape_prod_spec(eff_shape@, eff_shape@.len() as int),
        forall|a: int| #![trigger eff_strides@[a]] 0 <= a < eff_strides@.len() ==>
            1 <= (eff_strides@[a] as nat) <= (n as nat) + 1,
        match r64_perm_opt {
            Some(rv) => rv@.len() == n,
            None => true,
        },
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(out) => {
                out@.len() == n
                && decode_lossy_smooth_knot_float_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    origin@,
                    clipped@,
                    perm@,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    axis_modes@,
                    knot_shape@,
                    knots@,
                    base_sbits,
                    b_bits,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ) == Some((out@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_lossy_smooth_knot_float_fg_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    origin@,
                    clipped@,
                    perm@,
                    eff_shape@,
                    eff_strides@,
                    dt,
                    axis_modes@,
                    knot_shape@,
                    knots@,
                    base_sbits,
                    b_bits,
                    fg_valid@,
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ).is_none()
            }
        },
{
    proof { reveal(decode_lossy_smooth_knot_float_fg_spec); }
    if !dt.is_float() {
        return Err(LpcodecError::InvalidHeader("smooth_knot_float on int dtype"));
    }
    let fdt = match dt.to_base_dtype() {
        Some(f) => f,
        None => return Err(LpcodecError::InvalidHeader("smooth_knot_float on int dtype")),
    };
    if b_bits == 0 || b_bits > 16 {
        return Err(LpcodecError::InvalidHeader("invalid smooth_knot_float b_bits"));
    }
    let q4_levels = eval_subchunk_knot_levels_perm_rev0(
        axis_modes, knot_shape, knots, origin, clipped, perm, n,
    )?;
    let m = mantissa_bits(fdt);
    let r0_q4: u8 = ((base_sbits >> (m - 4)) & 15) as u8;
    let ghost opt_r64 = match &r64_perm_opt {
        Some(rv) => Some(rv@),
        None => None,
    };
    let mut u_q8_perm: Vec<i16> = Vec::with_capacity(n);
    let mut i0: usize = 0;
    while i0 < n
        invariant
            0 <= i0 <= n,
            1 <= b_bits <= 16,
            q4_levels@.len() == n,
            fg_valid@.len() == n,
            match r64_perm_opt {
                Some(rv) => rv@.len() == n && opt_r64 == Some(rv@),
                None => opt_r64.is_none(),
            },
            u_q8_perm@.len() == i0,
            forall|k: int| 0 <= k < i0 ==> (#[trigger] u_q8_perm@[k] as i64) == (
                if fg_valid@[k] {
                    match opt_r64 {
                        Some(r64s) => dyadic_u_odd_to_q8_rev0_spec(
                            dither_dyadic_odd_rev0_spec(r64s[k], b_bits),
                            b_bits,
                        ),
                        None => 0i64,
                    }
                } else {
                    0i64
                }
            ),
        decreases n - i0,
    {
        if fg_valid[i0] {
            match &r64_perm_opt {
                Some(r64s) => {
                    let u_odd = dither_dyadic_odd_rev0(r64s[i0], b_bits);
                    u_q8_perm.push(dyadic_u_odd_to_q8_rev0(u_odd, b_bits) as i16);
                }
                None => u_q8_perm.push(0i16),
            }
        } else {
            u_q8_perm.push(0i16);
        }
        i0 += 1;
    }
    proof {
        assert(u_q8_i16_to_i64_seq(u_q8_perm@) =~= Seq::new(n as nat, |k: int| {
            if fg_valid@[k] {
                match opt_r64 {
                    Some(r64s) => dyadic_u_odd_to_q8_rev0_spec(
                        dither_dyadic_odd_rev0_spec(r64s[k], b_bits),
                        b_bits,
                    ),
                    None => 0i64,
                }
            } else {
                0i64
            }
        }));
    }
    let is_uniform_tile = check_uniform_u8_fg_exec(q4_levels.as_slice(), fg_valid);
    let scale = if is_uniform_tile {
        Rev0DitherScale::Uniform
    } else {
        Rev0DitherScale::FloatQ4 {
            q4_levels: q4_levels.as_slice(),
            r0: r0_q4,
        }
    };
    let q_perm = decode_q_adaptive_rev0(
        reader,
        u_q8_perm.as_slice(),
        fg_valid,
        eff_shape,
        eff_strides,
        scale,
    )?;
    let fg_recon_raw: Vec<u64> = match r64_perm_opt {
        Some(mut rv) => {
            let ghost orig_rv = rv@;
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    dt.is_canonical_spec(),
                    dt.is_float_spec(),
                    fdt.is_float_spec(),
                    1 <= b_bits <= 16,
                    q_perm@.len() == n,
                    q4_levels@.len() == n,
                    orig_rv.len() == n,
                    rv@.len() == n,
                    opt_r64 == Some(orig_rv),
                    forall|k: int| i <= k < n ==> rv@[k] == orig_rv[k],
                    forall|k: int| 0 <= k < i ==> #[trigger] rv@[k] == ({
                        let sb = float_q4_sbits_spec(dt, base_sbits, q4_levels@[k]);
                        float_abs_dither_recon_rev0_spec(fdt, q_perm@[k], sb, b_bits, orig_rv[k])
                    }),
                decreases n - i,
            {
                let sb = float_q4_sbits(dt, base_sbits, q4_levels[i]);
                let rec = float_abs_dither_recon_rev0(fdt, q_perm[i], sb, b_bits, rv[i]);
                rv.set(i, rec);
                i += 1;
            }
            rv
        }
        None => {
            let mut out: Vec<u64> = Vec::with_capacity(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    dt.is_canonical_spec(),
                    dt.is_float_spec(),
                    fdt.is_float_spec(),
                    1 <= b_bits <= 16,
                    q_perm@.len() == n,
                    q4_levels@.len() == n,
                    opt_r64.is_none(),
                    out@.len() == i,
                    forall|k: int| 0 <= k < i ==> #[trigger] out@[k] == ({
                        let sb = float_q4_sbits_spec(dt, base_sbits, q4_levels@[k]);
                        float_abs_no_dither_recon_rev0_spec(fdt, q_perm@[k], sb, b_bits)
                    }),
                decreases n - i,
            {
                let sb = float_q4_sbits(dt, base_sbits, q4_levels[i]);
                let rec = float_abs_no_dither_recon_rev0(fdt, q_perm[i], sb, b_bits);
                out.push(rec);
                i += 1;
            }
            out
        }
    };
    proof {
        assert(fg_recon_raw@ =~= Seq::new(n as nat, |k: int| {
            let sb = float_q4_sbits_spec(dt, base_sbits, q4_levels@[k]);
            match opt_r64 {
                Some(rv) => float_abs_dither_recon_rev0_spec(fdt, q_perm@[k], sb, b_bits, rv[k]),
                None => float_abs_no_dither_recon_rev0_spec(fdt, q_perm@[k], sb, b_bits),
            }
        }));
    }
    Ok(fg_recon_raw)
}

#[verifier::opaque]
pub open spec fn decode_lossy_lp_subchunk_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    eff_shape: Seq<usize>,
    dt: Rev0Dtype,
    nodata: NodataValue,
    spec: Rev0LossySpecView,
    valid_range: ResolvedValidRange,
    allow_lossy_bg: bool,
    cat_dict: Option<Rev0CategoricalDictView>,
    r64_perm_opt: Option<Seq<u64>>,
) -> Option<(Seq<u64>, int)> {
    if n == 0 {
        Some((Seq::empty(), pos))
    } else {
        match compute_positive_strides_rev0_spec(eff_shape, n) {
            None => None,
            Some(eff_strides) => match decode_lossy_masks_and_pt_rev0_spec(
                bb,
                pos,
                n,
                eff_shape,
                dt,
                nodata,
                allow_lossy_bg,
                cat_dict,
            ) {
                None => None,
                Some((masks, p1)) => {
                    let fg_opt: Option<(Seq<u64>, int)> = match spec {
                        Rev0LossySpecView::FloatRel { keepbits, .. } => {
                            decode_lossy_float_rel_fg_spec(
                                bb,
                                p1,
                                n,
                                eff_shape,
                                dt,
                                nodata,
                                keepbits,
                                masks.fg_valid,
                                r64_perm_opt,
                            )
                        }
                        Rev0LossySpecView::FloatShotCompand {
                            scale_sub_bits,
                            b_bits,
                            keepbits,
                            q_knee,
                        } => decode_lossy_shot_compand_fg_spec(
                            bb,
                            p1,
                            n,
                            eff_shape,
                            eff_strides,
                            dt,
                            scale_sub_bits,
                            b_bits,
                            keepbits,
                            q_knee,
                            masks.fg_valid,
                            r64_perm_opt,
                        ),
                        Rev0LossySpecView::IntUniform { step } => decode_lossy_int_uniform_fg_spec(
                            bb,
                            p1,
                            n,
                            eff_shape,
                            eff_strides,
                            dt,
                            step,
                            masks.fg_valid,
                            r64_perm_opt,
                        ),
                        Rev0LossySpecView::FloatAbsUniform {
                            scale_sub_bits,
                            b_bits,
                        } => decode_lossy_float_abs_fg_spec(
                            bb,
                            p1,
                            n,
                            eff_shape,
                            eff_strides,
                            dt,
                            scale_sub_bits,
                            b_bits,
                            masks.fg_valid,
                            r64_perm_opt,
                        ),
                        Rev0LossySpecView::ExactSlicesInt { axis, steps } => {
                            decode_lossy_exact_slices_int_fg_spec(
                                bb,
                                p1,
                                n,
                                origin,
                                clipped,
                                perm,
                                eff_shape,
                                eff_strides,
                                dt,
                                axis,
                                steps,
                                masks.fg_valid,
                                r64_perm_opt,
                            )
                        }
                        Rev0LossySpecView::ExactSlicesFloat { axis, scales } => {
                            decode_lossy_exact_slices_float_fg_spec(
                                bb,
                                p1,
                                n,
                                origin,
                                clipped,
                                perm,
                                eff_shape,
                                eff_strides,
                                dt,
                                axis,
                                scales,
                                masks.fg_valid,
                                r64_perm_opt,
                            )
                        }
                        Rev0LossySpecView::SmoothKnotInt {
                            axis_modes,
                            knot_shape,
                            knots,
                            base_half,
                        } => decode_lossy_smooth_knot_int_fg_spec(
                            bb,
                            p1,
                            n,
                            origin,
                            clipped,
                            perm,
                            eff_shape,
                            eff_strides,
                            dt,
                            axis_modes,
                            knot_shape,
                            knots,
                            base_half,
                            masks.fg_valid,
                            r64_perm_opt,
                        ),
                        Rev0LossySpecView::SmoothKnotFloat {
                            axis_modes,
                            knot_shape,
                            knots,
                            base_sbits,
                            b_bits,
                        } => decode_lossy_smooth_knot_float_fg_spec(
                            bb,
                            p1,
                            n,
                            origin,
                            clipped,
                            perm,
                            eff_shape,
                            eff_strides,
                            dt,
                            axis_modes,
                            knot_shape,
                            knots,
                            base_sbits,
                            b_bits,
                            masks.fg_valid,
                            r64_perm_opt,
                        ),
                    };
                    match fg_opt {
                        None => None,
                        Some((fg_recon_raw, p2)) => match assemble_lossy_output_rev0_spec(
                            n,
                            dt,
                            nodata,
                            cat_dict,
                            valid_range,
                            r64_perm_opt.is_some(),
                            masks,
                            fg_recon_raw,
                        ) {
                            Some(out) => Some((out, p2)),
                            None => None,
                        },
                    }
                }
            },
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_lossy_lp_subchunk_wide_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    eff_shape: Seq<usize>,
    dt: Rev0Dtype,
    nodata: NodataValue,
    spec: Rev0LossySpecView,
    allow_lossy_bg: bool,
    cat_dict: Option<Rev0CategoricalDictView>,
    r64_perm_opt: Option<Seq<u64>>,
    want_wide: bool,
) -> Option<Rev0WideTripletSpec> {
    if !want_wide || n == 0 {
        None
    } else {
        match compute_positive_strides_rev0_spec(eff_shape, n) {
            None => None,
            Some(eff_strides) => match decode_lossy_masks_and_pt_rev0_spec(
                bb, pos, n, eff_shape, dt, nodata, allow_lossy_bg, cat_dict,
            ) {
                None => None,
                Some((masks, p1)) => match spec {
                    Rev0LossySpecView::IntUniform { step } => decode_lossy_int_uniform_fg_wide_spec(
                        bb, p1, n, eff_shape, eff_strides, dt, step, masks.fg_valid, r64_perm_opt, want_wide,
                    ),
                    Rev0LossySpecView::ExactSlicesInt { axis, steps } => {
                        decode_lossy_exact_slices_int_fg_wide_spec(
                            bb, p1, n, origin, clipped, perm, eff_shape, eff_strides, dt, axis, steps,
                            masks.fg_valid, r64_perm_opt, want_wide,
                        )
                    }
                    Rev0LossySpecView::SmoothKnotInt {
                        axis_modes,
                        knot_shape,
                        knots,
                        base_half,
                    } => decode_lossy_smooth_knot_int_fg_wide_spec(
                        bb, p1, n, origin, clipped, perm, eff_shape, eff_strides, dt, axis_modes,
                        knot_shape, knots, base_half, masks.fg_valid, r64_perm_opt, want_wide,
                    ),
                    _ => None,
                },
            },
        }
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_lossy_lp_subchunk_ext_rev0(
    reader: &mut BitReader<'_>,
    n: usize,
    origin: &[usize],
    clipped: &[usize],
    perm: &[usize],
    eff_shape: &[usize],
    dt: Rev0Dtype,
    nodata: NodataValue,
    spec: &Rev0LossySpec,
    valid_range: ResolvedValidRange,
    allow_lossy_bg: bool,
    cat_dict: &Option<Rev0CategoricalDict>,
    r64_perm_opt: Option<Vec<u64>>,
    want_wide: bool,
) -> (res: Result<(Vec<u64>, Option<Rev0WideTriplet>), LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        valid_range.wf(dt),
        match cat_dict {
            Some(cd) => cd.wf(dt),
            None => true,
        },
        clipped@.len() == origin@.len(),
        perm@.len() == origin@.len(),
        crate::order::is_valid_perm(perm@, clipped@.len()),
        n as nat == shape_prod_spec(clipped@, clipped@.len() as int),
        eff_shape@.len() <= 15,
        n as nat == shape_prod_spec(eff_shape@, eff_shape@.len() as int),
        match r64_perm_opt {
            Some(rv) => rv@.len() == n,
            None => true,
        },
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok((out, wide_opt)) => {
                out@.len() == n
                && (forall|k: int| 0 <= k < n ==> (#[trigger] out@[k] & dt.width_mask_spec()) == out@[k])
                && decode_lossy_lp_subchunk_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    origin@,
                    clipped@,
                    perm@,
                    eff_shape@,
                    dt,
                    nodata,
                    spec.spec_view(),
                    valid_range,
                    allow_lossy_bg,
                    match cat_dict {
                        Some(cd) => Some(cd.spec_view()),
                        None => None,
                    },
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ) == Some((out@, final(reader).pos() as int))
                && (!want_wide ==> wide_opt.is_none())
                && match wide_opt {
                    Some(wt) => {
                        wt.has_wide@.len() == n
                        && wt.lo_wide@.len() == n
                        && wt.hi_wide@.len() == n
                        && decode_lossy_lp_subchunk_wide_rev0_spec(
                            bytes_bits(old(reader).data_spec()),
                            old(reader).pos() as int,
                            n,
                            origin@,
                            clipped@,
                            perm@,
                            eff_shape@,
                            dt,
                            nodata,
                            spec.spec_view(),
                            allow_lossy_bg,
                            match cat_dict {
                                Some(cd) => Some(cd.spec_view()),
                                None => None,
                            },
                            match r64_perm_opt {
                                Some(rv) => Some(rv@),
                                None => None,
                            },
                            want_wide,
                        ) == Some(wt.spec_view())
                    }
                    None => decode_lossy_lp_subchunk_wide_rev0_spec(
                        bytes_bits(old(reader).data_spec()),
                        old(reader).pos() as int,
                        n,
                        origin@,
                        clipped@,
                        perm@,
                        eff_shape@,
                        dt,
                        nodata,
                        spec.spec_view(),
                        allow_lossy_bg,
                        match cat_dict {
                            Some(cd) => Some(cd.spec_view()),
                            None => None,
                        },
                        match r64_perm_opt {
                            Some(rv) => Some(rv@),
                            None => None,
                        },
                        want_wide,
                    ).is_none(),
                }
            }
            Err(_) => {
                decode_lossy_lp_subchunk_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    origin@,
                    clipped@,
                    perm@,
                    eff_shape@,
                    dt,
                    nodata,
                    spec.spec_view(),
                    valid_range,
                    allow_lossy_bg,
                    match cat_dict {
                        Some(cd) => Some(cd.spec_view()),
                        None => None,
                    },
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_lossy_lp_subchunk_rev0_spec);
        reveal(decode_lossy_lp_subchunk_wide_rev0_spec);
    }
    if n == 0 {
        let v: Vec<u64> = Vec::new();
        proof { assert(v@ =~= Seq::empty()); }
        return Ok((v, None));
    }
    let eff_strides = compute_positive_strides_rev0(eff_shape, n)?;
    let masks = read_lossy_masks_and_pt_rev0(
        reader,
        n,
        eff_shape,
        dt,
        nodata,
        allow_lossy_bg,
        cat_dict,
    )?;
    let has_active_dither = r64_perm_opt.is_some();
    let (fg_recon_raw, wide_opt): (Vec<u64>, Option<Rev0WideTriplet>) = match spec {
        Rev0LossySpec::FloatRel { keepbits, .. } => (
            decode_lossy_float_rel_fg_exec(
                reader,
                n,
                eff_shape,
                dt,
                nodata,
                *keepbits,
                masks.fg_valid.as_slice(),
                r64_perm_opt,
            )?,
            None,
        ),
        Rev0LossySpec::FloatShotCompand {
            scale_sub_bits,
            b_bits,
            keepbits,
            q_knee,
        } => (
            decode_lossy_shot_compand_fg_exec(
                reader,
                n,
                eff_shape,
                eff_strides.as_slice(),
                dt,
                *scale_sub_bits,
                *b_bits,
                *keepbits,
                *q_knee,
                masks.fg_valid.as_slice(),
                r64_perm_opt,
            )?,
            None,
        ),
        Rev0LossySpec::IntUniform { step } => decode_lossy_int_uniform_fg_ext_exec(
            reader,
            n,
            eff_shape,
            eff_strides.as_slice(),
            dt,
            *step,
            masks.fg_valid.as_slice(),
            r64_perm_opt,
            want_wide,
        )?,
        Rev0LossySpec::FloatAbsUniform {
            scale_sub_bits,
            b_bits,
        } => (
            decode_lossy_float_abs_fg_exec(
                reader,
                n,
                eff_shape,
                eff_strides.as_slice(),
                dt,
                *scale_sub_bits,
                *b_bits,
                masks.fg_valid.as_slice(),
                r64_perm_opt,
            )?,
            None,
        ),
        Rev0LossySpec::ExactSlicesInt { axis, steps } => decode_lossy_exact_slices_int_fg_ext_exec(
            reader,
            n,
            origin,
            clipped,
            perm,
            eff_shape,
            eff_strides.as_slice(),
            dt,
            *axis,
            steps.as_slice(),
            masks.fg_valid.as_slice(),
            r64_perm_opt,
            want_wide,
        )?,
        Rev0LossySpec::ExactSlicesFloat { axis, scales } => (
            decode_lossy_exact_slices_float_fg_exec(
                reader,
                n,
                origin,
                clipped,
                perm,
                eff_shape,
                eff_strides.as_slice(),
                dt,
                *axis,
                scales.as_slice(),
                masks.fg_valid.as_slice(),
                r64_perm_opt,
            )?,
            None,
        ),
        Rev0LossySpec::SmoothKnotInt {
            axis_modes,
            knot_shape,
            knots,
            base_half,
        } => decode_lossy_smooth_knot_int_fg_ext_exec(
            reader,
            n,
            origin,
            clipped,
            perm,
            eff_shape,
            eff_strides.as_slice(),
            dt,
            axis_modes.as_slice(),
            knot_shape.as_slice(),
            knots.as_slice(),
            *base_half,
            masks.fg_valid.as_slice(),
            r64_perm_opt,
            want_wide,
        )?,
        Rev0LossySpec::SmoothKnotFloat {
            axis_modes,
            knot_shape,
            knots,
            base_sbits,
            b_bits,
        } => (
            decode_lossy_smooth_knot_float_fg_exec(
                reader,
                n,
                origin,
                clipped,
                perm,
                eff_shape,
                eff_strides.as_slice(),
                dt,
                axis_modes.as_slice(),
                knot_shape.as_slice(),
                knots.as_slice(),
                *base_sbits,
                *b_bits,
                masks.fg_valid.as_slice(),
                r64_perm_opt,
            )?,
            None,
        ),
    };
    let out = assemble_lossy_output_rev0(
        n,
        dt,
        nodata,
        cat_dict,
        valid_range,
        has_active_dither,
        &masks,
        fg_recon_raw,
    )?;
    Ok((out, wide_opt))
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn decode_lossy_lp_subchunk_rev0(
    reader: &mut BitReader<'_>,
    n: usize,
    origin: &[usize],
    clipped: &[usize],
    perm: &[usize],
    eff_shape: &[usize],
    dt: Rev0Dtype,
    nodata: NodataValue,
    spec: &Rev0LossySpec,
    valid_range: ResolvedValidRange,
    allow_lossy_bg: bool,
    cat_dict: &Option<Rev0CategoricalDict>,
    r64_perm_opt: Option<Vec<u64>>,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        valid_range.wf(dt),
        match cat_dict {
            Some(cd) => cd.wf(dt),
            None => true,
        },
        clipped@.len() == origin@.len(),
        perm@.len() == origin@.len(),
        crate::order::is_valid_perm(perm@, clipped@.len()),
        n as nat == shape_prod_spec(clipped@, clipped@.len() as int),
        eff_shape@.len() <= 15,
        n as nat == shape_prod_spec(eff_shape@, eff_shape@.len() as int),
        match r64_perm_opt {
            Some(rv) => rv@.len() == n,
            None => true,
        },
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(out) => {
                out@.len() == n
                && (forall|k: int| 0 <= k < n ==> (#[trigger] out@[k] & dt.width_mask_spec()) == out@[k])
                && decode_lossy_lp_subchunk_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    origin@,
                    clipped@,
                    perm@,
                    eff_shape@,
                    dt,
                    nodata,
                    spec.spec_view(),
                    valid_range,
                    allow_lossy_bg,
                    match cat_dict {
                        Some(cd) => Some(cd.spec_view()),
                        None => None,
                    },
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ) == Some((out@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_lossy_lp_subchunk_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    origin@,
                    clipped@,
                    perm@,
                    eff_shape@,
                    dt,
                    nodata,
                    spec.spec_view(),
                    valid_range,
                    allow_lossy_bg,
                    match cat_dict {
                        Some(cd) => Some(cd.spec_view()),
                        None => None,
                    },
                    match r64_perm_opt {
                        Some(rv) => Some(rv@),
                        None => None,
                    },
                ).is_none()
            }
        },
{
    let (out, _) = decode_lossy_lp_subchunk_ext_rev0(
        reader, n, origin, clipped, perm, eff_shape, dt, nodata, spec, valid_range,
        allow_lossy_bg, cat_dict, r64_perm_opt, false,
    )?;
    Ok(out)
}

pub open spec fn chunk_lp_uses_lossy_subchunk_rev0_spec(
    lossy_spec: Option<Rev0LossySpecView>,
    dt: Rev0Dtype,
    chunk_key: Option<[u32; 4]>,
) -> bool {
    match lossy_spec {
        None => false,
        Some(Rev0LossySpecView::FloatRel { keepbits, .. }) => match dt.to_base_dtype_spec() {
            Some(fdt) => fdt.is_float_spec() && keepbits < mantissa_bits_spec(fdt) && chunk_key.is_some(),
            None => false,
        },
        Some(_) => true,
    }
}

pub(crate) fn chunk_lp_uses_lossy_subchunk_rev0(
    lossy_spec: &Option<Rev0LossySpec>,
    dt: Rev0Dtype,
    chunk_key: Option<[u32; 4]>,
) -> (res: bool)
    requires
        dt.is_canonical_spec(),
    ensures
        res == chunk_lp_uses_lossy_subchunk_rev0_spec(
            match lossy_spec {
                Some(ls) => Some(ls.spec_view()),
                None => None,
            },
            dt,
            chunk_key,
        ),
{
    match lossy_spec {
        None => false,
        Some(Rev0LossySpec::FloatRel { keepbits, .. }) => match dt.to_base_dtype() {
            Some(fdt) => fdt.is_float() && *keepbits < mantissa_bits(fdt) && chunk_key.is_some(),
            None => false,
        },
        Some(_) => true,
    }
}

pub open spec fn elem_post_clamp_rev0_spec(
    dt: Rev0Dtype,
    nodata: NodataValue,
    cat_dict: Option<Rev0CategoricalDictView>,
    vr: ResolvedValidRange,
    raw: u64,
) -> u64 {
    let rc = raw & dt.width_mask_spec();
    if !(vr.min_raw.is_none() && vr.max_raw.is_none())
        && !is_nodata_raw_rev0_spec(dt, nodata, rc)
        && !is_semantic_cat_raw_rev0_spec(cat_dict, dt, rc)
    {
        clamp_raw_to_valid_range_spec(dt, rc, vr)
    } else {
        rc
    }
}

fn apply_post_clamp_vec_rev0(
    src: &[u64],
    dt: Rev0Dtype,
    nodata: NodataValue,
    cat_dict: &Option<Rev0CategoricalDict>,
    vr: ResolvedValidRange,
) -> (out: Vec<u64>)
    requires
        dt.is_canonical_spec(),
        vr.wf(dt),
    ensures
        out@.len() == src@.len(),
        forall|k: int| 0 <= k < out@.len() ==> (#[trigger] out@[k] & dt.width_mask_spec()) == out@[k],
        out@ == Seq::new(src@.len(), |i: int| {
            elem_post_clamp_rev0_spec(
                dt,
                nodata,
                match cat_dict {
                    Some(cd) => Some(cd.spec_view()),
                    None => None,
                },
                vr,
                src@[i],
            )
        }),
{
    let n = src.len();
    let wm = dt.width_mask();
    let ghost cd_view = match cat_dict {
        Some(cd) => Some(cd.spec_view()),
        None => None,
    };
    let mut out: Vec<u64> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == src@.len(),
            dt.is_canonical_spec(),
            vr.wf(dt),
            wm == dt.width_mask_spec(),
            cd_view == (match cat_dict {
                Some(cd) => Some(cd.spec_view()),
                None => None,
            }),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] out@[k] & wm) == out@[k],
            forall|k: int| 0 <= k < i ==> #[trigger] out@[k] == elem_post_clamp_rev0_spec(
                dt, nodata, cd_view, vr, src@[k],
            ),
        decreases n - i,
    {
        let raw_i = src[i];
        let rc = raw_i & wm;
        proof { assert(((raw_i & wm) & wm) == (raw_i & wm)) by (bit_vector); }
        let v: u64 = if !vr.is_none()
            && !is_nodata_raw_rev0(dt, nodata, rc)
            && !is_semantic_cat_raw_rev0(cat_dict, dt, rc)
        {
            clamp_raw_to_valid_range(dt, rc, vr)
        } else {
            rc
        };
        out.push(v);
        i += 1;
    }
    proof {
        assert(out@ =~= Seq::new(src@.len(), |k: int| {
            elem_post_clamp_rev0_spec(dt, nodata, cd_view, vr, src@[k])
        }));
    }
    out
}

#[verifier::opaque]
pub open spec fn decode_raw_packed_slice_rev0_spec(
    raw_slice: Seq<u8>,
    dt: Rev0Dtype,
    nodata: NodataValue,
    cat_dict: Option<Rev0CategoricalDictView>,
    vr: ResolvedValidRange,
    n: usize,
) -> Option<Seq<u64>> {
    let req_nat = packed_byte_len_spec(dt, n as nat);
    if req_nat > usize::MAX as nat
        || raw_slice.len() != req_nat
        || raw_slice.len() > (usize::MAX / 8) as nat
        || !packed_padding_zero_spec(raw_slice, dt, n as nat)
    {
        None
    } else {
        Some(Seq::new(n as nat, |i: int| {
            let r = read_packed_elem_spec(raw_slice, dt, i as nat);
            elem_post_clamp_rev0_spec(dt, nodata, cat_dict, vr, r)
        }))
    }
}

pub(crate) fn decode_raw_packed_slice_rev0(
    raw_slice: &[u8],
    dt: Rev0Dtype,
    nodata: NodataValue,
    cat_dict: &Option<Rev0CategoricalDict>,
    vr: ResolvedValidRange,
    n: usize,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        dt.is_canonical_spec(),
        vr.wf(dt),
    ensures
        match res {
            Ok(orig) => {
                orig@.len() == n
                && (forall|k: int| 0 <= k < n ==> (#[trigger] orig@[k] & dt.width_mask_spec()) == orig@[k])
                && decode_raw_packed_slice_rev0_spec(
                    raw_slice@,
                    dt,
                    nodata,
                    match cat_dict {
                        Some(cd) => Some(cd.spec_view()),
                        None => None,
                    },
                    vr,
                    n,
                ) == Some(orig@)
            }
            Err(_) => {
                decode_raw_packed_slice_rev0_spec(
                    raw_slice@,
                    dt,
                    nodata,
                    match cat_dict {
                        Some(cd) => Some(cd.spec_view()),
                        None => None,
                    },
                    vr,
                    n,
                ).is_none()
            }
        },
{
    proof { reveal(decode_raw_packed_slice_rev0_spec); }
    let req = match packed_byte_len_checked(dt, n) {
        Some(v) => v,
        None => return Err(LpcodecError::InvalidHeader("raw subchunk byte overflow")),
    };
    if raw_slice.len() != req {
        return Err(if raw_slice.len() < req {
            LpcodecError::TruncatedInput
        } else {
            LpcodecError::InvalidHeader("trailing bytes in raw subchunk")
        });
    }
    if raw_slice.len() > (usize::MAX / 8) {
        return Err(LpcodecError::InvalidHeader("raw subchunk exceeds bit-index limit"));
    }
    verify_packed_padding_zero(raw_slice, dt, n)?;
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(
            ((n as nat) * (dt.bit_width_spec() as nat) + 7) as int,
            8,
        );
        assert((n as nat) * (dt.bit_width_spec() as nat) <= 8 * raw_slice@.len()) by (nonlinear_arith)
            requires raw_slice@.len() == ((n as nat) * (dt.bit_width_spec() as nat) + 7) / 8;
    }
    let ghost cd_view = match cat_dict {
        Some(cd) => Some(cd.spec_view()),
        None => None,
    };
    let wm = dt.width_mask();
    let mut orig: Vec<u64> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            dt.is_canonical_spec(),
            vr.wf(dt),
            wm == dt.width_mask_spec(),
            raw_slice@.len() * 8 <= usize::MAX,
            (n as nat) * (dt.bit_width_spec() as nat) <= 8 * raw_slice@.len(),
            cd_view == (match cat_dict {
                Some(cd) => Some(cd.spec_view()),
                None => None,
            }),
            orig@.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] orig@[k] & wm) == orig@[k],
            forall|k: int| 0 <= k < i ==> #[trigger] orig@[k] == elem_post_clamp_rev0_spec(
                dt,
                nodata,
                cd_view,
                vr,
                read_packed_elem_spec(raw_slice@, dt, k as nat),
            ),
        decreases n - i,
    {
        proof {
            assert(((i as nat) + 1) * (dt.bit_width_spec() as nat)
                <= (n as nat) * (dt.bit_width_spec() as nat))
                by (nonlinear_arith)
                requires i < n;
        }
        let r = read_packed_elem(raw_slice, dt, i);
        let rc = r & wm;
        proof { assert((r & wm) == r && ((r & wm) & wm) == (r & wm)) by (bit_vector) requires (r & wm) == r; }
        let v = if !vr.is_none()
            && !is_nodata_raw_rev0(dt, nodata, rc)
            && !is_semantic_cat_raw_rev0(cat_dict, dt, rc)
        {
            clamp_raw_to_valid_range(dt, rc, vr)
        } else {
            rc
        };
        orig.push(v);
        i += 1;
    }
    proof {
        assert(orig@ =~= Seq::new(n as nat, |k: int| {
            let r = read_packed_elem_spec(raw_slice@, dt, k as nat);
            elem_post_clamp_rev0_spec(dt, nodata, cd_view, vr, r)
        }));
    }
    Ok(orig)
}

#[verifier::opaque]
pub open spec fn decode_all_nodata_subchunk_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    dt: Rev0Dtype,
    nodata: NodataValue,
) -> Option<(Seq<u64>, int)> {
    let default_nd = default_nodata_bits_rev0_spec(dt, nodata);
    let wm = dt.width_mask_spec();
    if dt.is_float_spec() && matches!(nodata, NodataValue::FloatNaN) {
        match dt.to_base_dtype_spec() {
            None => None,
            Some(fdt) => {
                if pos < 0 || pos + 1 > bb.len() {
                    None
                } else if bb[pos] != 0 {
                    Some((Seq::new(n as nat, |_i: int| default_nd), pos + 1))
                } else {
                    match decode_nan_payloads_rev0_spec(bb, pos + 1, fdt, n) {
                        Some((np, p1)) => {
                            Some((Seq::new(n as nat, |i: int| np[i] & wm), p1))
                        }
                        None => None,
                    }
                }
            }
        }
    } else {
        Some((Seq::new(n as nat, |_i: int| default_nd), pos))
    }
}

fn decode_all_nodata_subchunk_rev0(
    reader: &mut BitReader<'_>,
    n: usize,
    dt: Rev0Dtype,
    nodata: NodataValue,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(v) => {
                v@.len() == n
                && decode_all_nodata_subchunk_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    dt,
                    nodata,
                ) == Some((v@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_all_nodata_subchunk_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    dt,
                    nodata,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_all_nodata_subchunk_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let default_nd = default_nodata_bits_rev0(dt, nodata);
    let wm = dt.width_mask();
    if dt.is_float() && matches!(nodata, NodataValue::FloatNaN) {
        let fdt = match dt.to_base_dtype() {
            Some(f) => f,
            None => return Err(LpcodecError::UnsupportedDtype),
        };
        let all_canon = reader.read_bit()?;
        if all_canon {
            Ok(make_u64_vec(n, default_nd))
        } else {
            let np = read_nan_payloads_rev0(reader, fdt, n)?;
            let mut out: Vec<u64> = Vec::with_capacity(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    np@.len() == n,
                    out@.len() == i,
                    forall|k: int| 0 <= k < i ==> #[trigger] out@[k] == (np@[k] & wm),
                decreases n - i,
            {
                out.push(np[i] & wm);
                i += 1;
            }
            proof { assert(out@ =~= Seq::new(n as nat, |k: int| np@[k] & wm)); }
            Ok(out)
        }
    } else {
        Ok(make_u64_vec(n, default_nd))
    }
}

#[verifier::opaque]
pub open spec fn assemble_constant_loop_spec(
    valid: Seq<bool>,
    val_raw: u64,
    all_canon: bool,
    nan_payloads: Seq<u64>,
    default_nd: u64,
    wm: u64,
    i: nat,
    ni: usize,
    n: usize,
    acc: Seq<u64>,
) -> Option<Seq<u64>>
    decreases (n as nat) - i,
{
    if i >= n as nat {
        Some(acc)
    } else if valid[i as int] {
        assemble_constant_loop_spec(
            valid,
            val_raw,
            all_canon,
            nan_payloads,
            default_nd,
            wm,
            i + 1,
            ni,
            n,
            acc.push(val_raw),
        )
    } else if !all_canon {
        if (ni as int) >= nan_payloads.len() {
            None
        } else {
            assemble_constant_loop_spec(
                valid,
                val_raw,
                all_canon,
                nan_payloads,
                default_nd,
                wm,
                i + 1,
                (ni + 1) as usize,
                n,
                acc.push(nan_payloads[ni as int] & wm),
            )
        }
    } else {
        assemble_constant_loop_spec(
            valid,
            val_raw,
            all_canon,
            nan_payloads,
            default_nd,
            wm,
            i + 1,
            ni,
            n,
            acc.push(default_nd),
        )
    }
}

fn assemble_constant_out_exec(
    valid: &[bool],
    val_raw: u64,
    all_canon: bool,
    nan_payloads: &[u64],
    default_nd: u64,
    wm: u64,
    n: usize,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        valid@.len() == n,
    ensures
        match res {
            Ok(out) => {
                out@.len() == n
                && assemble_constant_loop_spec(
                    valid@,
                    val_raw,
                    all_canon,
                    nan_payloads@,
                    default_nd,
                    wm,
                    0,
                    0,
                    n,
                    Seq::empty(),
                ) == Some(out@)
            }
            Err(_) => {
                assemble_constant_loop_spec(
                    valid@,
                    val_raw,
                    all_canon,
                    nan_payloads@,
                    default_nd,
                    wm,
                    0,
                    0,
                    n,
                    Seq::empty(),
                ).is_none()
            }
        },
{
    let ghost init_c = assemble_constant_loop_spec(
        valid@,
        val_raw,
        all_canon,
        nan_payloads@,
        default_nd,
        wm,
        0,
        0,
        n,
        Seq::empty(),
    );
    let mut pvec: Vec<u64> = Vec::with_capacity(n);
    proof { assert(pvec@ =~= Seq::empty()); }
    let mut ni: usize = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            ni <= i,
            valid@.len() == n,
            pvec@.len() == i,
            init_c
                == assemble_constant_loop_spec(
                    valid@,
                    val_raw,
                    all_canon,
                    nan_payloads@,
                    default_nd,
                    wm,
                    i as nat,
                    ni,
                    n,
                    pvec@,
                ),
            init_c
                == assemble_constant_loop_spec(
                    valid@,
                    val_raw,
                    all_canon,
                    nan_payloads@,
                    default_nd,
                    wm,
                    0,
                    0,
                    n,
                    Seq::empty(),
                ),
        decreases n - i,
    {
        let ghost pre_p = pvec@;
        let ghost pre_ni = ni;
        let v: u64 = if valid[i] {
            val_raw
        } else if !all_canon {
            if ni >= nan_payloads.len() {
                proof {
                    assert(assemble_constant_loop_spec(
                        valid@, val_raw, all_canon, nan_payloads@, default_nd, wm, i as nat,
                        pre_ni, n, pre_p,
                    ).is_none()) by { reveal(assemble_constant_loop_spec); };
                }
                return Err(LpcodecError::TruncatedInput);
            }
            let np = nan_payloads[ni] & wm;
            ni += 1;
            np
        } else {
            default_nd
        };
        pvec.push(v);
        proof {
            assert(pvec@ =~= pre_p.push(v));
            assert(assemble_constant_loop_spec(
                valid@, val_raw, all_canon, nan_payloads@, default_nd, wm, i as nat, pre_ni, n,
                pre_p,
            ) == assemble_constant_loop_spec(
                valid@, val_raw, all_canon, nan_payloads@, default_nd, wm, (i + 1) as nat, ni, n,
                pvec@,
            )) by { reveal(assemble_constant_loop_spec); };
        }
        i += 1;
    }
    proof {
        assert(assemble_constant_loop_spec(
            valid@, val_raw, all_canon, nan_payloads@, default_nd, wm, n as nat, ni, n, pvec@,
        ) == Some(pvec@)) by { reveal(assemble_constant_loop_spec); };
    }
    Ok(pvec)
}

#[verifier::opaque]
pub open spec fn decode_constant_subchunk_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    n: usize,
    eff_shape: Seq<usize>,
    dt: Rev0Dtype,
    nodata: NodataValue,
) -> Option<(Seq<u64>, int)> {
    let chunk_has_nd = !matches!(nodata, NodataValue::None);
    let hn_opt: Option<(bool, int)> = if !chunk_has_nd {
        Some((false, pos))
    } else if pos < 0 || pos + 1 > bb.len() {
        None
    } else {
        Some((bb[pos] != 0, pos + 1))
    };
    match hn_opt {
        None => None,
        Some((has_nodata, p1)) => {
            let v_opt: Option<(Seq<bool>, int)> = if has_nodata {
                decode_mask_spec(bb, p1, n as nat, eff_shape)
            } else {
                Some((Seq::new(n as nat, |_i: int| true), p1))
            };
            match v_opt {
                None => None,
                Some((valid, p2)) => {
                    let nan_opt: Option<(bool, Seq<u64>, int)> =
                        if dt.is_float_spec() && has_nodata && matches!(nodata, NodataValue::FloatNaN) {
                            match dt.to_base_dtype_spec() {
                                None => None,
                                Some(fdt) => {
                                    if p2 < 0 || p2 + 1 > bb.len() {
                                        None
                                    } else {
                                        let ac = bb[p2] != 0;
                                        if !ac {
                                            let n_inv = count_bool_loop_spec(valid, false, 0, 0);
                                            match decode_nan_payloads_rev0_spec(bb, p2 + 1, fdt, n_inv) {
                                                Some((np, p3)) => Some((false, np, p3)),
                                                None => None,
                                            }
                                        } else {
                                            Some((true, Seq::empty(), p2 + 1))
                                        }
                                    }
                                }
                            }
                        } else {
                            Some((true, Seq::empty(), p2))
                        };
                    match nan_opt {
                        None => None,
                        Some((all_canon, nan_payloads, p3)) => {
                            let w = dt.bit_width_spec();
                            let wm = dt.width_mask_spec();
                            if p3 < 0 || p3 + (w as int) > bb.len() {
                                None
                            } else {
                                let val_raw = (wbits(bb, p3, w as nat) as u64) & wm;
                                let def_nd = default_nodata_bits_rev0_spec(dt, nodata);
                                match assemble_constant_loop_spec(
                                    valid,
                                    val_raw,
                                    all_canon,
                                    nan_payloads,
                                    def_nd,
                                    wm,
                                    0,
                                    0,
                                    n,
                                    Seq::empty(),
                                ) {
                                    Some(out) => Some((out, p3 + (w as int))),
                                    None => None,
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn decode_constant_subchunk_rev0(
    reader: &mut BitReader<'_>,
    n: usize,
    eff_shape: &[usize],
    dt: Rev0Dtype,
    nodata: NodataValue,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        old(reader).wf(),
        dt.is_canonical_spec(),
        eff_shape@.len() <= 15,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(out) => {
                out@.len() == n
                && decode_constant_subchunk_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    dt,
                    nodata,
                ) == Some((out@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_constant_subchunk_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    n,
                    eff_shape@,
                    dt,
                    nodata,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_constant_subchunk_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let chunk_has_nd = !matches!(nodata, NodataValue::None);
    let has_nodata = if !chunk_has_nd {
        false
    } else {
        reader.read_bit()?
    };
    let valid: Vec<bool> = if has_nodata {
        decode_mask(reader, n, eff_shape)?
    } else {
        make_bool_vec(n, true)
    };
    let mut all_canon = true;
    let mut nan_payloads: Vec<u64> = Vec::new();
    proof { assert(nan_payloads@ =~= Seq::empty()); }
    if dt.is_float() && has_nodata && matches!(nodata, NodataValue::FloatNaN) {
        let fdt = match dt.to_base_dtype() {
            Some(f) => f,
            None => return Err(LpcodecError::UnsupportedDtype),
        };
        all_canon = reader.read_bit()?;
        if !all_canon {
            let n_inv = count_bool_exec(valid.as_slice(), false);
            nan_payloads = read_nan_payloads_rev0(reader, fdt, n_inv)?;
        }
    }
    let w = dt.bit_width();
    let wm = dt.width_mask();
    let val_raw = reader.read_bits(w)? & wm;
    let default_nd = default_nodata_bits_rev0(dt, nodata);
    assemble_constant_out_exec(
        valid.as_slice(),
        val_raw,
        all_canon,
        nan_payloads.as_slice(),
        default_nd,
        wm,
        n,
    )
}

/// Complete, pure, total, FPU-free mathematical specification of `decode_one_subchunk_rev0`.
#[verifier::opaque]
pub open spec fn spec_decode_one_subchunk_rev0(
    sc_bytes: Seq<u8>,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    full_strides: Seq<usize>,
    hdr: Rev0TileHdrSpec,
) -> Option<Seq<u64>> {
    let n_nat = shape_prod_spec(clipped, clipped.len() as int);
    if n_nat > usize::MAX as nat
        || n_nat > ((isize::MAX as usize) / 8) as nat
        || sc_bytes.len() > (usize::MAX / 8) as nat
    {
        None
    } else {
        let n = n_nat as usize;
        let dt = hdr.dtype;
        let nodata = hdr.nodata;
        let chunk_has_nd = !matches!(nodata, NodataValue::None);
        let bb = bytes_bits(sc_bytes);
        match decode_sc_mode_rev0_spec(bb, 0, chunk_has_nd) {
            None => None,
            Some((sc_mode, p1)) => {
                if sc_mode == Rev0ScMode::Raw {
                    if !align_zero_padded_spec(bb, p1) {
                        None
                    } else {
                        let off = ((p1 as nat) + 7) / 8;
                        if off > sc_bytes.len() {
                            None
                        } else {
                            let raw_slice = sc_bytes.subrange(off as int, sc_bytes.len() as int);
                            decode_raw_packed_slice_rev0_spec(
                                raw_slice,
                                dt,
                                nodata,
                                hdr.cat_dict,
                                hdr.valid_range,
                                n,
                            )
                        }
                    }
                } else {
                    match effective_shape_from_seqs_spec(hdr.perm, hdr.groups, clipped) {
                        None => None,
                        Some(eff_shape) => {
                            if eff_shape.len() > 15
                                || shape_prod_spec(eff_shape, eff_shape.len() as int) != n_nat
                            {
                                None
                            } else {
                                let perm = hdr.perm;
                                let pm_opt: Option<(Seq<u64>, int)> = match sc_mode {
                                    Rev0ScMode::AllNodata => {
                                        decode_all_nodata_subchunk_rev0_spec(bb, p1, n, dt, nodata)
                                    }
                                    Rev0ScMode::Palette => decode_palette_subchunk_rev0_spec(
                                        bb,
                                        p1,
                                        n,
                                        eff_shape,
                                        dt,
                                        nodata,
                                        hdr.cat_dict,
                                    ),
                                    Rev0ScMode::Constant => decode_constant_subchunk_rev0_spec(
                                        bb, p1, n, eff_shape, dt, nodata,
                                    ),
                                    Rev0ScMode::Lp => {
                                        let is_lossy = chunk_lp_uses_lossy_subchunk_rev0_spec(
                                            hdr.lossy_spec,
                                            dt,
                                            hdr.chunk_key,
                                        );
                                        if is_lossy {
                                            match hdr.lossy_spec {
                                                None => None,
                                                Some(lspec) => {
                                                    let r64_opt_res: Option<Option<Seq<u64>>> =
                                                        match hdr.chunk_key {
                                                            Some(ck) => match fill_subchunk_global_r64_perm_rev0_spec(
                                                                ck,
                                                                full_strides,
                                                                origin,
                                                                clipped,
                                                                perm,
                                                                n,
                                                            ) {
                                                                Some(rv) => Some(Some(rv)),
                                                                None => None,
                                                            },
                                                            None => Some(None),
                                                        };
                                                    match r64_opt_res {
                                                        None => None,
                                                        Some(r64_perm_opt) => {
                                                            decode_lossy_lp_subchunk_rev0_spec(
                                                                bb,
                                                                p1,
                                                                n,
                                                                origin,
                                                                clipped,
                                                                perm,
                                                                eff_shape,
                                                                dt,
                                                                nodata,
                                                                lspec,
                                                                hdr.valid_range,
                                                                hdr.allow_lossy_bg,
                                                                hdr.cat_dict,
                                                                r64_perm_opt,
                                                            )
                                                        }
                                                    }
                                                }
                                            }
                                        } else {
                                            decode_lossless_lp_subchunk_rev0_spec(
                                                bb,
                                                p1,
                                                n,
                                                eff_shape,
                                                dt,
                                                nodata,
                                                hdr.cat_dict,
                                                hdr.chunk_int_mult,
                                            )
                                        }
                                    }
                                    Rev0ScMode::Raw => None,
                                };
                                match pm_opt {
                                    None => None,
                                    Some((perm_raw, p_end)) => {
                                        if !finish_exact_spec(bb, p_end) {
                                            None
                                        } else {
                                            let out_orig = unpermute_tile_u64_rev0_spec(
                                                perm_raw, clipped, perm,
                                            );
                                            Some(Seq::new(n as nat, |i: int| {
                                                elem_post_clamp_rev0_spec(
                                                    dt,
                                                    nodata,
                                                    hdr.cat_dict,
                                                    hdr.valid_range,
                                                    out_orig[i],
                                                )
                                            }))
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
pub open spec fn spec_decode_one_subchunk_wide_rev0(
    sc_bytes: Seq<u8>,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    full_strides: Seq<usize>,
    hdr: Rev0TileHdrSpec,
) -> Option<Rev0WideTripletSpec> {
    let n_nat = shape_prod_spec(clipped, clipped.len() as int);
    if n_nat > usize::MAX as nat
        || n_nat > ((isize::MAX as usize) / 8) as nat
        || sc_bytes.len() > (usize::MAX / 8) as nat
    {
        None
    } else {
        let n = n_nat as usize;
        let dt = hdr.dtype;
        let nodata = hdr.nodata;
        let chunk_has_nd = !matches!(nodata, NodataValue::None);
        let bb = bytes_bits(sc_bytes);
        match decode_sc_mode_rev0_spec(bb, 0, chunk_has_nd) {
            None => None,
            Some((sc_mode, p1)) => {
                if sc_mode != Rev0ScMode::Lp {
                    None
                } else {
                    match effective_shape_from_seqs_spec(hdr.perm, hdr.groups, clipped) {
                        None => None,
                        Some(eff_shape) => {
                            if eff_shape.len() > 15
                                || shape_prod_spec(eff_shape, eff_shape.len() as int) != n_nat
                            {
                                None
                            } else {
                                let perm = hdr.perm;
                                let is_lossy = chunk_lp_uses_lossy_subchunk_rev0_spec(
                                    hdr.lossy_spec,
                                    dt,
                                    hdr.chunk_key,
                                );
                                if !is_lossy {
                                    None
                                } else {
                                    match hdr.lossy_spec {
                                        None => None,
                                        Some(lspec) => {
                                            let r64_opt_res: Option<Option<Seq<u64>>> =
                                                match hdr.chunk_key {
                                                    Some(ck) => match fill_subchunk_global_r64_perm_rev0_spec(
                                                        ck, full_strides, origin, clipped, perm, n,
                                                    ) {
                                                        Some(rv) => Some(Some(rv)),
                                                        None => None,
                                                    },
                                                    None => Some(None),
                                                };
                                            match r64_opt_res {
                                                None => None,
                                                Some(r64_perm_opt) => match decode_lossy_lp_subchunk_wide_rev0_spec(
                                                    bb, p1, n, origin, clipped, perm, eff_shape, dt,
                                                    nodata, lspec, hdr.allow_lossy_bg, hdr.cat_dict,
                                                    r64_perm_opt, true,
                                                ) {
                                                    None => None,
                                                    Some(wt) => Some(Rev0WideTripletSpec {
                                                        has_wide: unpermute_tile_u64_rev0_spec(
                                                            wt.has_wide, clipped, perm,
                                                        ),
                                                        lo_wide: unpermute_tile_u64_rev0_spec(
                                                            wt.lo_wide, clipped, perm,
                                                        ),
                                                        hi_wide: unpermute_tile_u64_rev0_spec(
                                                            wt.hi_wide, clipped, perm,
                                                        ),
                                                    }),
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
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn decode_one_subchunk_ext_rev0(
    sc_bytes: &[u8],
    origin: &[usize],
    clipped: &[usize],
    full_strides: &[usize],
    hdr: &Rev0TileHdr,
    want_wide: bool,
) -> (res: Result<(Vec<u64>, Option<Rev0WideTriplet>), LpcodecError>)
    requires
        hdr.wf(),
        origin@.len() == hdr.ndim,
        clipped@.len() == hdr.ndim,
        full_strides@.len() == hdr.ndim,
    ensures
        match res {
            Ok((out, wide_opt)) => {
                out@.len() as nat == shape_prod_spec(clipped@, clipped@.len() as int)
                && out@.len() <= (isize::MAX as usize) / 8
                && (forall|k: int| 0 <= k < out@.len() ==> (#[trigger] out@[k] & hdr.dtype.width_mask_spec()) == out@[k])
                && spec_decode_one_subchunk_rev0(
                    sc_bytes@,
                    origin@,
                    clipped@,
                    full_strides@,
                    hdr.spec_view(),
                ) == Some(out@)
                && (!want_wide ==> wide_opt.is_none())
                && (want_wide ==> match wide_opt {
                    Some(wt) => {
                        wt.has_wide@.len() == out@.len()
                        && wt.lo_wide@.len() == out@.len()
                        && wt.hi_wide@.len() == out@.len()
                        && spec_decode_one_subchunk_wide_rev0(
                            sc_bytes@,
                            origin@,
                            clipped@,
                            full_strides@,
                            hdr.spec_view(),
                        ) == Some(wt.spec_view())
                    }
                    None => spec_decode_one_subchunk_wide_rev0(
                        sc_bytes@,
                        origin@,
                        clipped@,
                        full_strides@,
                        hdr.spec_view(),
                    ).is_none(),
                })
            }
            Err(_) => {
                spec_decode_one_subchunk_rev0(
                    sc_bytes@,
                    origin@,
                    clipped@,
                    full_strides@,
                    hdr.spec_view(),
                ).is_none()
            }
        },
{
    proof {
        reveal(spec_decode_one_subchunk_rev0);
        reveal(spec_decode_one_subchunk_wide_rev0);
    }
    let n = checked_shape_product_rev0(clipped)?;
    if n > (isize::MAX as usize) / 8 {
        return Err(LpcodecError::InvalidHeader("subchunk exceeds allocation limit"));
    }
    if sc_bytes.len() > (usize::MAX / 8) {
        return Err(LpcodecError::InvalidHeader("subchunk exceeds bit-index limit"));
    }
    let dt = hdr.dtype;
    let nodata = hdr.nodata;
    let chunk_has_nd = !matches!(nodata, NodataValue::None);
    let mut reader = BitReader::new(sc_bytes);
    let sc_mode = read_sc_mode_rev0(&mut reader, chunk_has_nd)?;

    if matches!(sc_mode, Rev0ScMode::Raw) {
        let off = reader.align_to_byte_offset()?;
        let raw_slice = &sc_bytes[off..];
        proof { assert(raw_slice@ =~= sc_bytes@.subrange(off as int, sc_bytes@.len() as int)); }
        let out = decode_raw_packed_slice_rev0(
            raw_slice,
            dt,
            nodata,
            &hdr.cat_dict,
            hdr.valid_range,
            n,
        )?;
        return Ok((out, None));
    }

    let eff_shape = hdr.plan.effective_shape_checked_wf(clipped)?;
    if eff_shape.len() > 15 {
        return Err(LpcodecError::InvalidHeader("effective shape exceeds 15D"));
    }
    let n_eff = checked_shape_product_rev0(eff_shape.as_slice())?;
    if n_eff != n {
        return Err(LpcodecError::InvalidHeader("effective shape product mismatch"));
    }

    let perm_slice = hdr.plan.perm();
    let (perm_raw, perm_wide_opt): (Vec<u64>, Option<Rev0WideTriplet>) = match sc_mode {
        Rev0ScMode::AllNodata => (decode_all_nodata_subchunk_rev0(&mut reader, n, dt, nodata)?, None),
        Rev0ScMode::Palette => (
            decode_palette_subchunk_rev0(
                &mut reader,
                n,
                eff_shape.as_slice(),
                dt,
                nodata,
                &hdr.cat_dict,
            )?,
            None,
        ),
        Rev0ScMode::Constant => (
            decode_constant_subchunk_rev0(&mut reader, n, eff_shape.as_slice(), dt, nodata)?,
            None,
        ),
        Rev0ScMode::Lp => {
            let is_lossy =
                chunk_lp_uses_lossy_subchunk_rev0(&hdr.lossy_spec, dt, hdr.chunk_key);
            if is_lossy {
                let lspec = match &hdr.lossy_spec {
                    Some(s) => s,
                    None => return Err(LpcodecError::InvalidHeader("missing ChunkLossySpec")),
                };
                let r64_perm_opt: Option<Vec<u64>> = match hdr.chunk_key {
                    Some(ck) => {
                        let rv = fill_subchunk_global_r64_perm_rev0(
                            ck,
                            full_strides,
                            origin,
                            clipped,
                            perm_slice,
                            n,
                        )?;
                        Some(rv)
                    }
                    None => None,
                };
                decode_lossy_lp_subchunk_ext_rev0(
                    &mut reader,
                    n,
                    origin,
                    clipped,
                    perm_slice,
                    eff_shape.as_slice(),
                    dt,
                    nodata,
                    lspec,
                    hdr.valid_range,
                    hdr.allow_lossy_bg,
                    &hdr.cat_dict,
                    r64_perm_opt,
                    want_wide,
                )?
            } else {
                (
                    decode_lossless_lp_subchunk_rev0(
                        &mut reader,
                        n,
                        eff_shape.as_slice(),
                        dt,
                        nodata,
                        &hdr.cat_dict,
                        hdr.chunk_int_mult,
                    )?,
                    None,
                )
            }
        }
        Rev0ScMode::Raw => {
            return Err(LpcodecError::InvalidHeader("unreachable raw mode"));
        }
    };

    reader.finish_exact()?;
    proof {
        assert forall|k: int| 0 <= k < perm_raw@.len() implies (#[trigger] perm_raw@[k] & u64::MAX) == perm_raw@[k] by {
            let v = perm_raw@[k];
            assert((v & u64::MAX) == v) by (bit_vector);
        };
    }
    let out_orig = {
        let mut is_id = true;
        let mut pd: usize = 0;
        while pd < clipped.len() && is_id
            invariant
                0 <= pd <= clipped@.len(),
                perm_slice@.len() == clipped@.len(),
                is_id ==> forall|k: int| 0 <= k < pd ==> #[trigger] perm_slice@[k] == k as usize,
            decreases clipped@.len() - pd,
        {
            if perm_slice[pd] != pd {
                is_id = false;
            }
            pd += 1;
        }
        if is_id {
            proof {
                if perm_raw@.len() > 0 {
                    crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(clipped@, clipped@.len() as int);
                    crate::order::lemma_shape_prod_eq_suffix_prod(clipped@);
                    crate::order::lemma_unpermute_identity_eq(perm_raw@, clipped@, perm_slice@);
                }
                assert(perm_raw@ =~= unpermute_tile_u64_rev0_spec(perm_raw@, clipped@, perm_slice@));
            }
            perm_raw
        } else {
            unpermute_tile_u64_rev0(perm_raw.as_slice(), clipped, perm_slice)
        }
    };
    let out_clamped = if hdr.valid_range.is_none() && matches!(sc_mode, Rev0ScMode::Lp) {
        proof {
            let wm = dt.width_mask_spec();
            let cd_view = match hdr.cat_dict {
                Some(ref cd) => Some(cd.spec_view()),
                None => None,
            };
            assert forall|k: int| 0 <= k < out_orig@.len() implies
                (#[trigger] out_orig@[k] & wm) == out_orig@[k]
                && out_orig@[k] == elem_post_clamp_rev0_spec(dt, nodata, cd_view, hdr.valid_range, out_orig@[k])
            by {
                crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(clipped@, clipped@.len() as int);
                crate::order::lemma_shape_prod_eq_suffix_prod(clipped@);
                let p_idx = crate::order::lemma_perm_to_orig_surjective(clipped@, perm_slice@, k as nat);
                assert(out_orig@[k] == perm_raw@[p_idx as int]);
                assert((perm_raw@[p_idx as int] & wm) == perm_raw@[p_idx as int]);
            };
            assert(out_orig@ =~= Seq::new(out_orig@.len(), |i: int| {
                elem_post_clamp_rev0_spec(dt, nodata, cd_view, hdr.valid_range, out_orig@[i])
            }));
        }
        out_orig
    } else {
        apply_post_clamp_vec_rev0(out_orig.as_slice(), dt, nodata, &hdr.cat_dict, hdr.valid_range)
    };
    let wide_orig_opt: Option<Rev0WideTriplet> = match perm_wide_opt {
        None => None,
        Some(wt) => {
            proof {
                assert forall|k: int| 0 <= k < wt.has_wide@.len() implies (#[trigger] wt.has_wide@[k] & u64::MAX) == wt.has_wide@[k] by {
                    let v = wt.has_wide@[k];
                    assert((v & u64::MAX) == v) by (bit_vector);
                };
                assert forall|k: int| 0 <= k < wt.lo_wide@.len() implies (#[trigger] wt.lo_wide@[k] & u64::MAX) == wt.lo_wide@[k] by {
                    let v = wt.lo_wide@[k];
                    assert((v & u64::MAX) == v) by (bit_vector);
                };
                assert forall|k: int| 0 <= k < wt.hi_wide@.len() implies (#[trigger] wt.hi_wide@[k] & u64::MAX) == wt.hi_wide@[k] by {
                    let v = wt.hi_wide@[k];
                    assert((v & u64::MAX) == v) by (bit_vector);
                };
            }
            let hw = unpermute_tile_u64_rev0(wt.has_wide.as_slice(), clipped, perm_slice);
            let lw = unpermute_tile_u64_rev0(wt.lo_wide.as_slice(), clipped, perm_slice);
            let hiw = unpermute_tile_u64_rev0(wt.hi_wide.as_slice(), clipped, perm_slice);
            Some(Rev0WideTriplet {
                has_wide: hw,
                lo_wide: lw,
                hi_wide: hiw,
            })
        }
    };
    Ok((out_clamped, wide_orig_opt))
}

/// Verified Revision-0 sub-chunk decoder, proved both sound and complete (`Ok <=> Some`, `Err <=> None`)
/// against `spec_decode_one_subchunk_rev0`!
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn decode_one_subchunk_rev0(
    sc_bytes: &[u8],
    origin: &[usize],
    clipped: &[usize],
    full_strides: &[usize],
    hdr: &Rev0TileHdr,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        hdr.wf(),
        origin@.len() == hdr.ndim,
        clipped@.len() == hdr.ndim,
        full_strides@.len() == hdr.ndim,
    ensures
        match res {
            Ok(out) => {
                out@.len() as nat == shape_prod_spec(clipped@, clipped@.len() as int)
                && out@.len() <= (isize::MAX as usize) / 8
                && (forall|k: int| 0 <= k < out@.len() ==> (#[trigger] out@[k] & hdr.dtype.width_mask_spec()) == out@[k])
                && spec_decode_one_subchunk_rev0(
                    sc_bytes@,
                    origin@,
                    clipped@,
                    full_strides@,
                    hdr.spec_view(),
                ) == Some(out@)
            }
            Err(_) => {
                spec_decode_one_subchunk_rev0(
                    sc_bytes@,
                    origin@,
                    clipped@,
                    full_strides@,
                    hdr.spec_view(),
                ).is_none()
            }
        },
{
    let (out, _) = decode_one_subchunk_ext_rev0(sc_bytes, origin, clipped, full_strides, hdr, false)?;
    Ok(out)
}

/// Unified tile specification covering both `CHUNK_MODE_RAW` single-tile chunks (`hdr.chunk_is_raw`)
/// and tiled `Rev0ScMode` sub-chunks (`!hdr.chunk_is_raw`).
#[verifier::opaque]
pub open spec fn spec_decode_dir_tile_rev0(
    sc_bytes: Seq<u8>,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    full_strides: Seq<usize>,
    hdr: Rev0TileHdrSpec,
) -> Option<Seq<u64>> {
    if hdr.chunk_is_raw {
        let n_nat = shape_prod_spec(clipped, clipped.len() as int);
        if n_nat > usize::MAX as nat || n_nat > ((isize::MAX as usize) / 8) as nat {
            None
        } else {
            decode_raw_packed_slice_rev0_spec(
                sc_bytes,
                hdr.dtype,
                NodataValue::None,
                None,
                ResolvedValidRange {
                    min_raw: None,
                    max_raw: None,
                },
                n_nat as usize,
            )
        }
    } else {
        spec_decode_one_subchunk_rev0(sc_bytes, origin, clipped, full_strides, hdr)
    }
}

/// Fused Revision-0 sub-chunk decoder + unpermute + LE byte packer for standard `Dtype`s.
/// Eliminates the intermediate `unpermute_tile_u64_rev0` (`128 KiB/tile`) allocation and copy
/// pass on non-identity `dim_order` tiles while proving byte-exact equivalence to
/// `u64_elems_to_le_bytes_spec(spec_decode_one_subchunk_rev0(...), bdt)`.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(120))]
pub(crate) fn decode_one_subchunk_packed_rev0(
    sc_bytes: &[u8],
    origin: &[usize],
    clipped: &[usize],
    full_strides: &[usize],
    hdr: &Rev0TileHdr,
    bdt: Dtype,
) -> (res: Result<(Vec<u8>, usize, Ghost<Seq<u64>>), LpcodecError>)
    requires
        hdr.wf(),
        hdr.dtype == Rev0Dtype::from_base_dtype_spec(bdt),
        origin@.len() == hdr.ndim,
        clipped@.len() == hdr.ndim,
        full_strides@.len() == hdr.ndim,
    ensures
        match res {
            Ok((packed, n_tile, raw_g)) => {
                n_tile == raw_g@.len()
                && raw_g@.len() as nat == shape_prod_spec(clipped@, clipped@.len() as int)
                && raw_g@.len() <= (isize::MAX as usize) / 8
                && (forall|k: int| 0 <= k < raw_g@.len() ==> (#[trigger] raw_g@[k] & hdr.dtype.width_mask_spec()) == raw_g@[k])
                && packed@ == crate::tile_proof::u64_elems_to_le_bytes_spec(raw_g@, bdt)
                && spec_decode_one_subchunk_rev0(
                    sc_bytes@,
                    origin@,
                    clipped@,
                    full_strides@,
                    hdr.spec_view(),
                ) == Some(raw_g@)
            }
            Err(_) => {
                spec_decode_one_subchunk_rev0(
                    sc_bytes@,
                    origin@,
                    clipped@,
                    full_strides@,
                    hdr.spec_view(),
                ).is_none()
            }
        },
{
    proof { reveal(spec_decode_one_subchunk_rev0); }
    let n = checked_shape_product_rev0(clipped)?;
    if n > (isize::MAX as usize) / 8 {
        return Err(LpcodecError::InvalidHeader("subchunk exceeds allocation limit"));
    }
    if sc_bytes.len() > (usize::MAX / 8) {
        return Err(LpcodecError::InvalidHeader("subchunk exceeds bit-index limit"));
    }
    let dt = hdr.dtype;
    let nodata = hdr.nodata;
    let chunk_has_nd = !matches!(nodata, NodataValue::None);
    let mut reader = BitReader::new(sc_bytes);
    let sc_mode = read_sc_mode_rev0(&mut reader, chunk_has_nd)?;

    if matches!(sc_mode, Rev0ScMode::Raw) {
        let off = reader.align_to_byte_offset()?;
        let raw_slice = &sc_bytes[off..];
        proof {
            assert(raw_slice@ =~= sc_bytes@.subrange(off as int, sc_bytes@.len() as int));
            assert((n as nat) * (bdt.byte_width_spec() as nat) <= usize::MAX as nat) by (nonlinear_arith)
                requires n <= (isize::MAX as usize) / 8, 1 <= bdt.byte_width_spec() <= 8;
        }
        let out = decode_raw_packed_slice_rev0(
            raw_slice,
            dt,
            nodata,
            &hdr.cat_dict,
            hdr.valid_range,
            n,
        )?;
        let packed = crate::tile_proof::pack_u64_to_le_bytes(out.as_slice(), bdt);
        return Ok((packed, n, Ghost(out@)));
    }

    let eff_shape = hdr.plan.effective_shape_checked_wf(clipped)?;
    if eff_shape.len() > 15 {
        return Err(LpcodecError::InvalidHeader("effective shape exceeds 15D"));
    }
    let n_eff = checked_shape_product_rev0(eff_shape.as_slice())?;
    if n_eff != n {
        return Err(LpcodecError::InvalidHeader("effective shape product mismatch"));
    }

    let perm_slice = hdr.plan.perm();
    let perm_raw: Vec<u64> = match sc_mode {
        Rev0ScMode::AllNodata => decode_all_nodata_subchunk_rev0(&mut reader, n, dt, nodata)?,
        Rev0ScMode::Palette => decode_palette_subchunk_rev0(
            &mut reader,
            n,
            eff_shape.as_slice(),
            dt,
            nodata,
            &hdr.cat_dict,
        )?,
        Rev0ScMode::Constant => decode_constant_subchunk_rev0(
            &mut reader,
            n,
            eff_shape.as_slice(),
            dt,
            nodata,
        )?,
        Rev0ScMode::Lp => {
            let is_lossy =
                chunk_lp_uses_lossy_subchunk_rev0(&hdr.lossy_spec, dt, hdr.chunk_key);
            if is_lossy {
                let lspec = match &hdr.lossy_spec {
                    Some(s) => s,
                    None => return Err(LpcodecError::InvalidHeader("missing ChunkLossySpec")),
                };
                let r64_perm_opt: Option<Vec<u64>> = match hdr.chunk_key {
                    Some(ck) => {
                        let rv = fill_subchunk_global_r64_perm_rev0(
                            ck,
                            full_strides,
                            origin,
                            clipped,
                            perm_slice,
                            n,
                        )?;
                        Some(rv)
                    }
                    None => None,
                };
                decode_lossy_lp_subchunk_rev0(
                    &mut reader,
                    n,
                    origin,
                    clipped,
                    perm_slice,
                    eff_shape.as_slice(),
                    dt,
                    nodata,
                    lspec,
                    hdr.valid_range,
                    hdr.allow_lossy_bg,
                    &hdr.cat_dict,
                    r64_perm_opt,
                )?
            } else {
                decode_lossless_lp_subchunk_rev0(
                    &mut reader,
                    n,
                    eff_shape.as_slice(),
                    dt,
                    nodata,
                    &hdr.cat_dict,
                    hdr.chunk_int_mult,
                )?
            }
        }
        Rev0ScMode::Raw => {
            return Err(LpcodecError::InvalidHeader("unreachable raw mode"));
        }
    };

    reader.finish_exact()?;
    let perm_clamped: Vec<u64> = if hdr.valid_range.is_none() && matches!(sc_mode, Rev0ScMode::Lp) {
        perm_raw
    } else {
        apply_post_clamp_vec_rev0(perm_raw.as_slice(), dt, nodata, &hdr.cat_dict, hdr.valid_range)
    };
    proof {
        assert((n as nat) * (bdt.byte_width_spec() as nat) <= usize::MAX as nat) by (nonlinear_arith)
            requires n <= (isize::MAX as usize) / 8, 1 <= bdt.byte_width_spec() <= 8;
        if n > 0 {
            crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(clipped@, clipped@.len() as int);
            crate::order::lemma_shape_prod_eq_suffix_prod(clipped@);
        }
    }
    let packed = match crate::order::unpermute_and_pack_u64_checked(
        perm_clamped.as_slice(),
        clipped,
        perm_slice,
        bdt,
    ) {
        Ok(p) => p,
        Err(e) => {
            proof { assert(false); }
            return Err(e);
        }
    };
    let ghost out_orig = unpermute_tile_u64_rev0_spec(perm_raw@, clipped@, perm_slice@);
    let ghost cd_view = match hdr.cat_dict {
        Some(ref cd) => Some(cd.spec_view()),
        None => None,
    };
    let ghost out_clamped = Seq::new(out_orig.len(), |i: int| {
        elem_post_clamp_rev0_spec(dt, nodata, cd_view, hdr.valid_range, out_orig[i])
    });
    proof {
        let wm = dt.width_mask_spec();
        if n > 0 {
            assert forall|k: int| 0 <= k < n implies
                #[trigger] crate::order::unpermute_u64_spec(perm_clamped@, clipped@, perm_slice@)[k] == out_clamped[k]
                && (out_clamped[k] & wm) == out_clamped[k]
            by {
                let p_idx = crate::order::lemma_perm_to_orig_surjective(clipped@, perm_slice@, k as nat);
                assert(out_orig[k] == perm_raw@[p_idx as int]);
                assert(crate::order::unpermute_u64_spec(perm_clamped@, clipped@, perm_slice@)[k] == perm_clamped@[p_idx as int]);
                if hdr.valid_range.min_raw.is_none() && hdr.valid_range.max_raw.is_none() && matches!(sc_mode, Rev0ScMode::Lp) {
                    assert((perm_raw@[p_idx as int] & wm) == perm_raw@[p_idx as int]);
                    assert(elem_post_clamp_rev0_spec(dt, nodata, cd_view, hdr.valid_range, perm_raw@[p_idx as int]) == perm_raw@[p_idx as int]);
                } else {
                    assert(perm_clamped@[p_idx as int] == elem_post_clamp_rev0_spec(dt, nodata, cd_view, hdr.valid_range, perm_raw@[p_idx as int]));
                }
            };
            assert(crate::order::unpermute_u64_spec(perm_clamped@, clipped@, perm_slice@) =~= out_clamped);
        } else {
            assert(crate::order::unpermute_u64_spec(perm_clamped@, clipped@, perm_slice@) =~= out_clamped);
            crate::tile_proof::lemma_u64_elems_to_le_bytes_len(out_clamped, bdt);
            assert(packed@ =~= crate::tile_proof::u64_elems_to_le_bytes_spec(out_clamped, bdt));
        }
        match spec_decode_one_subchunk_rev0(sc_bytes@, origin@, clipped@, full_strides@, hdr.spec_view()) {
            Some(sp_out) => { assert(sp_out =~= out_clamped); }
            None => { assert(false); }
        }
    }
    Ok((packed, n, Ghost(out_clamped)))
}

pub(crate) fn decode_dir_tile_packed_rev0(
    sc_bytes: &[u8],
    origin: &[usize],
    clipped: &[usize],
    full_strides: &[usize],
    hdr: &Rev0TileHdr,
    bdt: Dtype,
) -> (res: Result<(Vec<u8>, usize, Ghost<Seq<u64>>), LpcodecError>)
    requires
        hdr.wf(),
        hdr.dtype == Rev0Dtype::from_base_dtype_spec(bdt),
        origin@.len() == hdr.ndim,
        clipped@.len() == hdr.ndim,
        full_strides@.len() == hdr.ndim,
    ensures
        match res {
            Ok((packed, n_tile, raw_g)) => {
                n_tile == raw_g@.len()
                && raw_g@.len() as nat == shape_prod_spec(clipped@, clipped@.len() as int)
                && raw_g@.len() <= (isize::MAX as usize) / 8
                && (forall|k: int| 0 <= k < raw_g@.len() ==> (#[trigger] raw_g@[k] & hdr.dtype.width_mask_spec()) == raw_g@[k])
                && packed@ == crate::tile_proof::u64_elems_to_le_bytes_spec(raw_g@, bdt)
                && spec_decode_dir_tile_rev0(
                    sc_bytes@,
                    origin@,
                    clipped@,
                    full_strides@,
                    hdr.spec_view(),
                ) == Some(raw_g@)
            }
            Err(_) => {
                spec_decode_dir_tile_rev0(
                    sc_bytes@,
                    origin@,
                    clipped@,
                    full_strides@,
                    hdr.spec_view(),
                ).is_none()
            }
        },
{
    proof { reveal(spec_decode_dir_tile_rev0); }
    if hdr.chunk_is_raw {
        let n = checked_shape_product_rev0(clipped)?;
        if n > (isize::MAX as usize) / 8 {
            return Err(LpcodecError::InvalidHeader("raw tile exceeds allocation limit"));
        }
        let none_cd: Option<Rev0CategoricalDict> = None;
        let vr_none = ResolvedValidRange {
            min_raw: None,
            max_raw: None,
        };
        proof {
            assert(vr_none.wf(hdr.dtype));
            assert((n as nat) * (bdt.byte_width_spec() as nat) <= usize::MAX as nat) by (nonlinear_arith)
                requires n <= (isize::MAX as usize) / 8, 1 <= bdt.byte_width_spec() <= 8;
        }
        let out = decode_raw_packed_slice_rev0(
            sc_bytes,
            hdr.dtype,
            NodataValue::None,
            &none_cd,
            vr_none,
            n,
        )?;
        let packed = crate::tile_proof::pack_u64_to_le_bytes(out.as_slice(), bdt);
        Ok((packed, n, Ghost(out@)))
    } else {
        decode_one_subchunk_packed_rev0(sc_bytes, origin, clipped, full_strides, hdr, bdt)
    }
}

pub(crate) fn decode_dir_tile_rev0(
    sc_bytes: &[u8],
    origin: &[usize],
    clipped: &[usize],
    full_strides: &[usize],
    hdr: &Rev0TileHdr,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        hdr.wf(),
        origin@.len() == hdr.ndim,
        clipped@.len() == hdr.ndim,
        full_strides@.len() == hdr.ndim,
    ensures
        match res {
            Ok(out) => {
                out@.len() as nat == shape_prod_spec(clipped@, clipped@.len() as int)
                && out@.len() <= (isize::MAX as usize) / 8
                && (forall|k: int| 0 <= k < out@.len() ==> (#[trigger] out@[k] & hdr.dtype.width_mask_spec()) == out@[k])
                && spec_decode_dir_tile_rev0(
                    sc_bytes@,
                    origin@,
                    clipped@,
                    full_strides@,
                    hdr.spec_view(),
                ) == Some(out@)
            }
            Err(_) => {
                spec_decode_dir_tile_rev0(
                    sc_bytes@,
                    origin@,
                    clipped@,
                    full_strides@,
                    hdr.spec_view(),
                ).is_none()
            }
        },
{
    proof { reveal(spec_decode_dir_tile_rev0); }
    if hdr.chunk_is_raw {
        let n = checked_shape_product_rev0(clipped)?;
        if n > (isize::MAX as usize) / 8 {
            return Err(LpcodecError::InvalidHeader("raw tile exceeds allocation limit"));
        }
        let none_cd: Option<Rev0CategoricalDict> = None;
        let vr_none = ResolvedValidRange {
            min_raw: None,
            max_raw: None,
        };
        proof { assert(vr_none.wf(hdr.dtype)); }
        decode_raw_packed_slice_rev0(
            sc_bytes,
            hdr.dtype,
            NodataValue::None,
            &none_cd,
            vr_none,
            n,
        )
    } else {
        decode_one_subchunk_rev0(sc_bytes, origin, clipped, full_strides, hdr)
    }
}

/// Pure, total tile-level reader-side `out_dtype` conversion specification:
/// - Preserves unclipped `i128` signed subtractive-dither foreground values (`int_dither_recon_wide_rev0`)
///   when `!src_dtype.is_float_spec() && src_dtype != out_spec.out_dtype && hdr.valid_range` is unset
///   and `hdr.chunk_key` is active (avoiding `[T_min, T_max]` rail-clamping bias on `U8`/`I16 -> F32/I32`);
/// - Reduces identically to `crate::cast::spec_cast_tile_elems` whenever `src_dtype == out_spec.out_dtype`,
///   `src_dtype.is_float_spec()`, `hdr.chunk_is_raw`, `hdr.chunk_key.is_none()`, or `hdr.valid_range` is active.
#[verifier::opaque]
pub open spec fn spec_cast_dir_tile_rev0(
    sc_bytes: Seq<u8>,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    full_strides: Seq<usize>,
    hdr: Rev0TileHdrSpec,
    src_dtype: crate::dtype::Dtype,
    tid: usize,
    out_spec: crate::dtype::DecodeOutputSpec,
    tile_raw: Seq<u64>,
) -> Seq<u64> {
    if src_dtype.is_float_spec()
        || src_dtype == out_spec.out_dtype
        || !(hdr.valid_range.min_raw.is_none() && hdr.valid_range.max_raw.is_none())
        || hdr.chunk_is_raw
        || hdr.chunk_key.is_none()
    {
        crate::cast::spec_cast_tile_elems(src_dtype, out_spec, hdr.nodata, tid as u64, tile_raw)
    } else {
        match spec_decode_one_subchunk_wide_rev0(sc_bytes, origin, clipped, full_strides, hdr) {
            None => crate::cast::spec_cast_tile_elems(
                src_dtype, out_spec, hdr.nodata, tid as u64, tile_raw,
            ),
            Some(wt) => {
                if wt.has_wide.len() != tile_raw.len()
                    || wt.lo_wide.len() != tile_raw.len()
                    || wt.hi_wide.len() != tile_raw.len()
                {
                    crate::cast::spec_cast_tile_elems(
                        src_dtype, out_spec, hdr.nodata, tid as u64, tile_raw,
                    )
                } else {
                    Seq::new(tile_raw.len(), |k: int| {
                        let rk = crate::cast::rounding_rand_u64_spec(
                            out_spec.rounding, tid as u64, k as nat,
                        );
                        if wt.has_wide[k] != 0u64 {
                            let wu: u128 = ((wt.hi_wide[k] as u128) << 64u32) | (wt.lo_wide[k] as u128);
                            crate::cast::spec_cast_wide_int_elem(
                                src_dtype, hdr.nodata, wu as i128, out_spec, rk,
                            )
                        } else {
                            crate::cast::spec_cast_elem(
                                src_dtype, out_spec, hdr.nodata, tile_raw[k], rk,
                            )
                        }
                    })
                }
            }
        }
    }
}

pub(crate) proof fn lemma_spec_cast_dir_tile_rev0_props(
    sc_bytes: Seq<u8>,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    full_strides: Seq<usize>,
    hdr: Rev0TileHdrSpec,
    src_dtype: crate::dtype::Dtype,
    tid: usize,
    out_spec: crate::dtype::DecodeOutputSpec,
    tile_raw: Seq<u64>,
)
    requires
        out_spec.is_supported_from_spec(src_dtype),
    ensures
        ({
            let cast_s = spec_cast_dir_tile_rev0(
                sc_bytes, origin, clipped, full_strides, hdr, src_dtype, tid, out_spec, tile_raw,
            );
            cast_s.len() == tile_raw.len()
            && (forall|k: int| 0 <= k < cast_s.len() ==>
                (#[trigger] cast_s[k] & out_spec.out_dtype.width_mask_spec()) == cast_s[k])
            && ((src_dtype.is_float_spec()
                || src_dtype == out_spec.out_dtype
                || !(hdr.valid_range.min_raw.is_none() && hdr.valid_range.max_raw.is_none())
                || hdr.chunk_is_raw
                || hdr.chunk_key.is_none())
                ==> cast_s
                    == crate::cast::spec_cast_tile_elems(
                        src_dtype, out_spec, hdr.nodata, tid as u64, tile_raw,
                    ))
        }),
{
    reveal(spec_cast_dir_tile_rev0);
    reveal(crate::cast::spec_cast_tile_elems);
    let cast_s = spec_cast_dir_tile_rev0(
        sc_bytes, origin, clipped, full_strides, hdr, src_dtype, tid, out_spec, tile_raw,
    );
    assert forall|k: int| 0 <= k < cast_s.len() implies
        (#[trigger] cast_s[k] & out_spec.out_dtype.width_mask_spec()) == cast_s[k]
    by {
        let rk = crate::cast::rounding_rand_u64_spec(out_spec.rounding, tid as u64, k as nat);
        crate::cast::lemma_cast_elem_width_and_identity(
            src_dtype, out_spec, hdr.nodata, tile_raw[k], rk,
        );
        if !(src_dtype.is_float_spec()
            || src_dtype == out_spec.out_dtype
            || !(hdr.valid_range.min_raw.is_none() && hdr.valid_range.max_raw.is_none())
            || hdr.chunk_is_raw
            || hdr.chunk_key.is_none())
        {
            if let Some(wt) = spec_decode_one_subchunk_wide_rev0(
                sc_bytes, origin, clipped, full_strides, hdr,
            ) {
                if wt.has_wide.len() == tile_raw.len()
                    && wt.lo_wide.len() == tile_raw.len()
                    && wt.hi_wide.len() == tile_raw.len()
                    && wt.has_wide[k] != 0u64
                {
                    let wu: u128 = ((wt.hi_wide[k] as u128) << 64u32) | (wt.lo_wide[k] as u128);
                    crate::cast::lemma_spec_cast_wide_int_elem_masked(
                        src_dtype, hdr.nodata, wu as i128, out_spec, rk,
                    );
                }
            }
        }
    };
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_dir_tile_cast_rev0(
    sc_bytes: &[u8],
    origin: &[usize],
    clipped: &[usize],
    full_strides: &[usize],
    hdr: &Rev0TileHdr,
    src_dtype: crate::dtype::Dtype,
    tid: usize,
    out_spec: crate::dtype::DecodeOutputSpec,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        hdr.wf(),
        origin@.len() == hdr.ndim,
        clipped@.len() == hdr.ndim,
        full_strides@.len() == hdr.ndim,
        out_spec.is_supported_from_spec(src_dtype),
    ensures
        match res {
            Ok(cast_out) => {
                match spec_decode_dir_tile_rev0(
                    sc_bytes@, origin@, clipped@, full_strides@, hdr.spec_view(),
                ) {
                    Some(raw_seq) => {
                        cast_out@.len() == raw_seq.len()
                        && raw_seq.len() as nat == shape_prod_spec(clipped@, clipped@.len() as int)
                        && raw_seq.len() <= (isize::MAX as usize) / 8
                        && (forall|k: int| 0 <= k < cast_out@.len() ==>
                            (#[trigger] cast_out@[k] & out_spec.out_dtype.width_mask_spec()) == cast_out@[k])
                        && cast_out@ == spec_cast_dir_tile_rev0(
                            sc_bytes@, origin@, clipped@, full_strides@, hdr.spec_view(),
                            src_dtype, tid, out_spec, raw_seq,
                        )
                    }
                    None => false,
                }
            }
            Err(_) => {
                spec_decode_dir_tile_rev0(
                    sc_bytes@, origin@, clipped@, full_strides@, hdr.spec_view(),
                ).is_none()
            }
        },
{
    proof {
        reveal(spec_decode_dir_tile_rev0);
        reveal(spec_cast_dir_tile_rev0);
        reveal(crate::cast::spec_cast_tile_elems);
    }
    if src_dtype.is_float()
        || src_dtype.eq_dtype(out_spec.out_dtype)
        || !hdr.valid_range.is_none()
        || hdr.chunk_is_raw
        || hdr.chunk_key.is_none()
    {
        let mut raw = decode_dir_tile_rev0(sc_bytes, origin, clipped, full_strides, hdr)?;
        crate::cast::cast_tile_elems_in_place(src_dtype, out_spec, hdr.nodata, tid as u64, &mut raw);
        return Ok(raw);
    }

    let (mut raw, wide_opt) =
        decode_one_subchunk_ext_rev0(sc_bytes, origin, clipped, full_strides, hdr, true)?;
    let ghost raw_orig = raw@;
    let len = raw.len();
    match wide_opt {
        None => {
            crate::cast::cast_tile_elems_in_place(src_dtype, out_spec, hdr.nodata, tid as u64, &mut raw);
            Ok(raw)
        }
        Some(wt) => {
            let mut k: usize = 0;
            while k < len
                invariant
                    0 <= k <= len,
                    len == raw_orig.len(),
                    raw@.len() == len,
                    wt.has_wide@.len() == len,
                    wt.lo_wide@.len() == len,
                    wt.hi_wide@.len() == len,
                    !src_dtype.is_float_spec(),
                    out_spec.is_supported_from_spec(src_dtype),
                    forall|j: int| k as int <= j < len as int ==> raw@[j] == raw_orig[j],
                    forall|j: int| 0 <= j < k as int ==> (
                        (#[trigger] raw@[j] & out_spec.out_dtype.width_mask_spec()) == raw@[j]
                        && raw@[j] == ({
                            let rj = crate::cast::rounding_rand_u64_spec(
                                out_spec.rounding, tid as u64, j as nat,
                            );
                            if wt.has_wide@[j] != 0u64 {
                                let wu: u128 = ((wt.hi_wide@[j] as u128) << 64u32) | (wt.lo_wide@[j] as u128);
                                crate::cast::spec_cast_wide_int_elem(
                                    src_dtype, hdr.nodata, wu as i128, out_spec, rj,
                                )
                            } else {
                                crate::cast::spec_cast_elem(
                                    src_dtype, out_spec, hdr.nodata, raw_orig[j], rj,
                                )
                            }
                        })
                    ),
                decreases len - k,
            {
                let rk = crate::cast::rounding_rand_u64(out_spec.rounding, tid as u64, k);
                let v_out = if wt.has_wide[k] != 0 {
                    let wu: u128 = ((wt.hi_wide[k] as u128) << 64) | (wt.lo_wide[k] as u128);
                    #[cfg_attr(verus_only, verifier::truncate)]
                    let wi: i128 = wu as i128;
                    crate::cast::cast_wide_int_elem(src_dtype, hdr.nodata, wi, out_spec, rk)
                } else {
                    crate::cast::cast_elem(src_dtype, out_spec, hdr.nodata, raw[k], rk)
                };
                raw.set(k, v_out);
                k += 1;
            }
            proof {
                assert(raw@ =~= Seq::new(len as nat, |j: int| {
                    let rj = crate::cast::rounding_rand_u64_spec(
                        out_spec.rounding, tid as u64, j as nat,
                    );
                    if wt.has_wide@[j] != 0u64 {
                        let wu: u128 = ((wt.hi_wide@[j] as u128) << 64u32) | (wt.lo_wide@[j] as u128);
                        crate::cast::spec_cast_wide_int_elem(
                            src_dtype, hdr.nodata, wu as i128, out_spec, rj,
                        )
                    } else {
                        crate::cast::spec_cast_elem(
                            src_dtype, out_spec, hdr.nodata, raw_orig[j], rj,
                        )
                    }
                }));
            }
            Ok(raw)
        }
    }
}

proof fn lemma_elem_post_clamp_masked(
    dt: Rev0Dtype,
    nodata: NodataValue,
    cat_dict: Option<Rev0CategoricalDictView>,
    vr: ResolvedValidRange,
    x: u64,
)
    requires
        vr.wf(dt),
    ensures
        (elem_post_clamp_rev0_spec(dt, nodata, cat_dict, vr, x) & dt.width_mask_spec())
            == elem_post_clamp_rev0_spec(dt, nodata, cat_dict, vr, x),
{
    let wm = dt.width_mask_spec();
    let rc = x & wm;
    assert(((x & wm) & wm) == (x & wm)) by (bit_vector);
    if !(vr.min_raw.is_none() && vr.max_raw.is_none())
        && !is_nodata_raw_rev0_spec(dt, nodata, rc)
        && !is_semantic_cat_raw_rev0_spec(cat_dict, dt, rc)
    {
        if !(dt.is_float_spec() && !crate::rev0_prim::raw_float_is_finite_rev0_spec(dt, rc)) {
            let cur1 = match vr.min_raw {
                Some(lo) => {
                    assert((lo & wm) == lo);
                    if crate::rev0_prim::raw_total_order_key_spec(dt, rc)
                        < crate::rev0_prim::raw_total_order_key_spec(dt, lo)
                    {
                        lo
                    } else {
                        rc
                    }
                }
                None => rc,
            };
            assert((cur1 & wm) == cur1);
            let cur2 = match vr.max_raw {
                Some(hi) => {
                    assert((hi & wm) == hi);
                    if crate::rev0_prim::raw_total_order_key_spec(dt, cur1)
                        > crate::rev0_prim::raw_total_order_key_spec(dt, hi)
                    {
                        hi
                    } else {
                        cur1
                    }
                }
                None => cur1,
            };
            assert((cur2 & wm) == cur2);
        }
    }
}

/// Pure length & bit-mask lemma on `spec_decode_dir_tile_rev0` for proof-block callers.
pub(crate) proof fn lemma_spec_decode_dir_tile_rev0_props(
    sc_bytes: Seq<u8>,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    full_strides: Seq<usize>,
    hdr: Rev0TileHdrSpec,
    raw: Seq<u64>,
)
    requires
        hdr.wf(),
        spec_decode_dir_tile_rev0(sc_bytes, origin, clipped, full_strides, hdr) == Some(raw),
    ensures
        raw.len() == shape_prod_spec(clipped, clipped.len() as int),
        raw.len() <= ((isize::MAX as usize) / 8) as nat,
        forall|k: int| 0 <= k < raw.len() ==> (#[trigger] raw[k] & hdr.dtype.width_mask_spec()) == raw[k],
{
    reveal(spec_decode_dir_tile_rev0);
    reveal(spec_decode_one_subchunk_rev0);
    reveal(decode_raw_packed_slice_rev0_spec);
    let dt = hdr.dtype;
    let wm = dt.width_mask_spec();
    let vr_none = ResolvedValidRange {
        min_raw: None,
        max_raw: None,
    };
    assert(vr_none.wf(dt));
    assert forall|k: int| 0 <= k < raw.len() implies (#[trigger] raw[k] & wm) == raw[k] by {
        if hdr.chunk_is_raw {
            let r = read_packed_elem_spec(sc_bytes, dt, k as nat);
            lemma_elem_post_clamp_masked(dt, NodataValue::None, None, vr_none, r);
        } else {
            let chunk_has_nd = !matches!(hdr.nodata, NodataValue::None);
            let bb = bytes_bits(sc_bytes);
            let sc_pair = decode_sc_mode_rev0_spec(bb, 0, chunk_has_nd).unwrap();
            let sc_mode = sc_pair.0;
            let p1 = sc_pair.1;
            if sc_mode == Rev0ScMode::Raw {
                let off = ((p1 as nat) + 7) / 8;
                let raw_slice = sc_bytes.subrange(off as int, sc_bytes.len() as int);
                let r = read_packed_elem_spec(raw_slice, dt, k as nat);
                lemma_elem_post_clamp_masked(dt, hdr.nodata, hdr.cat_dict, hdr.valid_range, r);
            } else {
                let eff_shape =
                    effective_shape_from_seqs_spec(hdr.perm, hdr.groups, clipped).unwrap();
                let perm = hdr.perm;
                let pm_opt: Option<(Seq<u64>, int)> = match sc_mode {
                    Rev0ScMode::AllNodata => {
                        decode_all_nodata_subchunk_rev0_spec(bb, p1, raw.len() as usize, dt, hdr.nodata)
                    }
                    Rev0ScMode::Palette => decode_palette_subchunk_rev0_spec(
                        bb, p1, raw.len() as usize, eff_shape, dt, hdr.nodata, hdr.cat_dict,
                    ),
                    Rev0ScMode::Constant => decode_constant_subchunk_rev0_spec(
                        bb, p1, raw.len() as usize, eff_shape, dt, hdr.nodata,
                    ),
                    Rev0ScMode::Lp => {
                        if chunk_lp_uses_lossy_subchunk_rev0_spec(hdr.lossy_spec, dt, hdr.chunk_key) {
                            let lspec = hdr.lossy_spec.unwrap();
                            let r64_perm_opt: Option<Seq<u64>> = match hdr.chunk_key {
                                Some(ck) => Some(
                                    fill_subchunk_global_r64_perm_rev0_spec(
                                        ck, full_strides, origin, clipped, perm, raw.len() as usize,
                                    ).unwrap(),
                                ),
                                None => None,
                            };
                            decode_lossy_lp_subchunk_rev0_spec(
                                bb, p1, raw.len() as usize, origin, clipped, perm, eff_shape, dt,
                                hdr.nodata, lspec, hdr.valid_range, hdr.allow_lossy_bg, hdr.cat_dict,
                                r64_perm_opt,
                            )
                        } else {
                            decode_lossless_lp_subchunk_rev0_spec(
                                bb, p1, raw.len() as usize, eff_shape, dt, hdr.nodata, hdr.cat_dict,
                                hdr.chunk_int_mult,
                            )
                        }
                    }
                    Rev0ScMode::Raw => None,
                };
                let perm_raw = pm_opt.unwrap().0;
                let out_orig = unpermute_tile_u64_rev0_spec(perm_raw, clipped, perm);
                lemma_elem_post_clamp_masked(dt, hdr.nodata, hdr.cat_dict, hdr.valid_range, out_orig[k]);
            }
        }
    };
}

/// Bridge lemma: on standard byte-aligned `Dtype` (`8/16/32/64`-bit), `read_packed_elem_spec`
/// equals `le_bytes_to_u64_spec(bytes, dtype, idx * bw)`.
pub(crate) proof fn lemma_read_packed_elem_eq_le_bytes(
    bytes: Seq<u8>,
    dtype: Dtype,
    idx: nat,
)
    requires
        (idx + 1) * (dtype.byte_width_spec() as nat) <= bytes.len(),
    ensures
        read_packed_elem_spec(bytes, Rev0Dtype::from_base_dtype_spec(dtype), idx)
            == le_bytes_to_u64_spec(bytes, dtype, (idx as int) * (dtype.byte_width_spec() as int)),
{
    let bb = bytes_bits(bytes);
    lemma_bytes_bits(bytes);
    vstd::arithmetic::power2::lemma2_to64();
    let bw = dtype.byte_width_spec() as int;
    let p: int = (idx as int) * bw;
    match dtype {
        Dtype::I8 | Dtype::U8 => {
            assert((idx * 8nat) as int == 8 * p);
            assert(wbits(bb, 8 * p, 8) == bytes[p] as nat);
        }
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
            assert((idx * 16nat) as int == 8 * p);
            lemma_wbits_split(bb, 8 * p, 8, 8);
            let b0 = bytes[p] as u64;
            let b1 = bytes[p + 1] as u64;
            assert(wbits(bb, 8 * p, 8) == b0 as nat);
            assert(wbits(bb, 8 * (p + 1), 8) == b1 as nat);
            assert((b0 as u128) + 0x100u128 * (b1 as u128) == (b0 | (b1 << 8u64)) as u128)
                by (bit_vector)
                requires b0 <= 255u64, b1 <= 255u64;
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 => {
            assert((idx * 32nat) as int == 8 * p);
            lemma_wbits_split(bb, 8 * p, 8, 24);
            lemma_wbits_split(bb, 8 * p + 8, 8, 16);
            lemma_wbits_split(bb, 8 * p + 16, 8, 8);
            let b0 = bytes[p] as u64;
            let b1 = bytes[p + 1] as u64;
            let b2 = bytes[p + 2] as u64;
            let b3 = bytes[p + 3] as u64;
            assert(wbits(bb, 8 * p, 8) == b0 as nat);
            assert(wbits(bb, 8 * (p + 1), 8) == b1 as nat);
            assert(wbits(bb, 8 * (p + 2), 8) == b2 as nat);
            assert(wbits(bb, 8 * (p + 3), 8) == b3 as nat);
            assert(
                (b0 as u128)
                    + 0x100u128
                        * ((b1 as u128) + 0x100u128 * ((b2 as u128) + 0x100u128 * (b3 as u128)))
                    == (b0 | (b1 << 8u64) | (b2 << 16u64) | (b3 << 24u64)) as u128
            ) by (bit_vector)
                requires b0 <= 255u64, b1 <= 255u64, b2 <= 255u64, b3 <= 255u64;
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 => {
            assert((idx * 64nat) as int == 8 * p);
            lemma_wbits_split(bb, 8 * p, 8, 56);
            lemma_wbits_split(bb, 8 * p + 8, 8, 48);
            lemma_wbits_split(bb, 8 * p + 16, 8, 40);
            lemma_wbits_split(bb, 8 * p + 24, 8, 32);
            lemma_wbits_split(bb, 8 * p + 32, 8, 24);
            lemma_wbits_split(bb, 8 * p + 40, 8, 16);
            lemma_wbits_split(bb, 8 * p + 48, 8, 8);
            let b0 = bytes[p] as u64;
            let b1 = bytes[p + 1] as u64;
            let b2 = bytes[p + 2] as u64;
            let b3 = bytes[p + 3] as u64;
            let b4 = bytes[p + 4] as u64;
            let b5 = bytes[p + 5] as u64;
            let b6 = bytes[p + 6] as u64;
            let b7 = bytes[p + 7] as u64;
            assert(wbits(bb, 8 * p, 8) == b0 as nat);
            assert(wbits(bb, 8 * (p + 1), 8) == b1 as nat);
            assert(wbits(bb, 8 * (p + 2), 8) == b2 as nat);
            assert(wbits(bb, 8 * (p + 3), 8) == b3 as nat);
            assert(wbits(bb, 8 * (p + 4), 8) == b4 as nat);
            assert(wbits(bb, 8 * (p + 5), 8) == b5 as nat);
            assert(wbits(bb, 8 * (p + 6), 8) == b6 as nat);
            assert(wbits(bb, 8 * (p + 7), 8) == b7 as nat);
            assert(
                (b0 as u128)
                    + 0x100u128
                        * ((b1 as u128)
                            + 0x100u128
                                * ((b2 as u128)
                                    + 0x100u128
                                        * ((b3 as u128)
                                            + 0x100u128
                                                * ((b4 as u128)
                                                    + 0x100u128
                                                        * ((b5 as u128)
                                                            + 0x100u128
                                                                * ((b6 as u128)
                                                                    + 0x100u128 * (b7 as u128)))))))
                    == (b0
                        | (b1 << 8u64)
                        | (b2 << 16u64)
                        | (b3 << 24u64)
                        | (b4 << 32u64)
                        | (b5 << 40u64)
                        | (b6 << 48u64)
                        | (b7 << 56u64)) as u128
            ) by (bit_vector)
                requires
                    b0 <= 255u64, b1 <= 255u64, b2 <= 255u64, b3 <= 255u64,
                    b4 <= 255u64, b5 <= 255u64, b6 <= 255u64, b7 <= 255u64;
        }
    }
}

/// Verified `Rev0ScMode::Raw` single-tile encoder for standard byte-aligned `Dtype`s (`1 + n * bw` bytes):
/// writes tag byte `0x0F` (`chunk_has_nd`) or `0x07` (`!chunk_has_nd`) + `pack_u64_to_le_bytes(words, dtype)`,
/// and deductively proves `spec_decode_one_subchunk_rev0(out@, origin, clipped, full_strides, hdr) == Some(...)`!
pub(crate) fn encode_raw_subchunk_std_rev0(
    words: &[u64],
    dtype: Dtype,
    chunk_has_nd: bool,
) -> (out: Vec<u8>)
    requires
        words@.len() * dtype.byte_width_spec() < usize::MAX,
    ensures
        out@.len() == 1 + words@.len() * dtype.byte_width_spec(),
        out@[0] == (if chunk_has_nd { 0x0Fu8 } else { 0x07u8 }),
        out@.subrange(1, out@.len() as int) =~= crate::tile_proof::u64_elems_to_le_bytes_spec(words@, dtype),
        forall|origin: Seq<usize>, clipped: Seq<usize>, full_strides: Seq<usize>, hdr: Rev0TileHdrSpec|
            #![trigger spec_decode_one_subchunk_rev0(out@, origin, clipped, full_strides, hdr)]
            (hdr.wf()
                && !hdr.chunk_is_raw
                && hdr.dtype == Rev0Dtype::from_base_dtype_spec(dtype)
                && chunk_has_nd == (!matches!(hdr.nodata, NodataValue::None))
                && words@.len() == shape_prod_spec(clipped, clipped.len() as int)
                && words@.len() <= ((isize::MAX as usize) / 8) as nat
                && out@.len() <= (usize::MAX / 8) as nat)
            ==> spec_decode_one_subchunk_rev0(out@, origin, clipped, full_strides, hdr)
                == Some(Seq::new(words@.len(), |i: int| {
                    elem_post_clamp_rev0_spec(
                        hdr.dtype,
                        hdr.nodata,
                        hdr.cat_dict,
                        hdr.valid_range,
                        words@[i] & dtype.width_mask_spec(),
                    )
                })),
{
    let packed = crate::tile_proof::pack_u64_to_le_bytes(words, dtype);
    let plen = packed.len();
    proof {
        crate::tile_proof::lemma_u64_elems_to_le_bytes_len(words@, dtype);
    }
    let tag: u8 = if chunk_has_nd { 0x0Fu8 } else { 0x07u8 };
    let mut out: Vec<u8> = Vec::with_capacity(1 + plen);
    out.push(tag);
    let ghost hdr_bytes = seq![tag];
    proof { assert(out@ =~= hdr_bytes); }
    let mut bi: usize = 0;
    while bi < plen
        invariant
            0 <= bi <= plen,
            plen == packed@.len(),
            out@.len() == 1 + bi,
            out@[0] == tag,
            forall|k: int| 1 <= k < 1 + bi ==> #[trigger] out@[k] == packed@[k - 1],
        decreases plen - bi,
    {
        let b = packed[bi];
        out.push(b);
        bi += 1;
    }
    proof {
        assert(out@.subrange(0, 1) =~= hdr_bytes);
        assert(out@.subrange(1, out@.len() as int) =~= packed@);
        assert(out@ =~= hdr_bytes + packed@);
        lemma_bytes_bits_concat(hdr_bytes, packed@);
        lemma_bytes_bits(hdr_bytes);
        lemma_bytes_bits(out@);
        assert(hdr_bytes.subrange(1, 1) =~= Seq::<u8>::empty());
        assert(bytes_bits(Seq::<u8>::empty()) =~= Seq::<nat>::empty());
        let bb = bytes_bits(out@);
        let bb_h = bytes_bits(hdr_bytes);
        assert(bb_h =~= crate::bitstream::bits_of(tag as nat, 8));
        assert(bb.subrange(0, 8) =~= bb_h);
        let p1: int = if chunk_has_nd { 4 } else { 3 };
        vstd::arithmetic::power2::lemma2_to64();
        if chunk_has_nd {
            crate::bitstream::lemma_bits_of_split(15nat, 4, 4);
            crate::bitstream::lemma_bits_of_ones(4);
            crate::bitstream::lemma_bits_of_zeros(4);
            crate::bitstream::lemma_bits_of(0nat, 4);
            assert(15nat / 16nat == 0nat);
            assert(bb_h =~= crate::bitstream::ones_seq(4) + crate::bitstream::zeros_seq(4));
            assert(bb[0] == 1nat && bb[1] == 1nat && bb[2] == 1nat && bb[3] == 1nat);
            assert(bb_h.subrange(4, 8) =~= crate::bitstream::bits_of(0nat, 4));
            crate::bitstream::lemma_wbits_bits_of(bb_h, 4, 0, 4);
            crate::bitstream::lemma_wbits_prefix(bb_h, bytes_bits(packed@), 4, 4);
            assert(wbits(bb, 4, 4) == 0nat);
            assert(align_zero_padded_spec(bb, 4));
        } else {
            crate::bitstream::lemma_bits_of_split(7nat, 3, 5);
            crate::bitstream::lemma_bits_of_ones(3);
            crate::bitstream::lemma_bits_of_zeros(5);
            crate::bitstream::lemma_bits_of(0nat, 5);
            assert(7nat / 8nat == 0nat);
            assert(bb_h =~= crate::bitstream::ones_seq(3) + crate::bitstream::zeros_seq(5));
            assert(bb[0] == 1nat && bb[1] == 1nat && bb[2] == 1nat);
            assert(bb_h.subrange(3, 8) =~= crate::bitstream::bits_of(0nat, 5));
            crate::bitstream::lemma_wbits_bits_of(bb_h, 3, 0, 5);
            crate::bitstream::lemma_wbits_prefix(bb_h, bytes_bits(packed@), 3, 5);
            assert(wbits(bb, 3, 5) == 0nat);
            assert(align_zero_padded_spec(bb, 3));
        }
        assert(decode_sc_mode_rev0_spec(bb, 0, chunk_has_nd) == Some((Rev0ScMode::Raw, p1))) by {
            reveal(decode_sc_mode_rev0_spec);
        };
        let dt_r = Rev0Dtype::from_base_dtype_spec(dtype);
        let w_nat = dt_r.bit_width_spec() as nat;
        let bw_nat = dtype.byte_width_spec() as nat;
        assert(w_nat == 8 * bw_nat);
        let n = words@.len();
        let nb: nat = n * bw_nat;
        assert(n * w_nat == 8 * nb) by (nonlinear_arith)
            requires w_nat == 8 * bw_nat, nb == n * bw_nat;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse((n * w_nat) as int, 8, nb as int, 0);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse((n * w_nat + 7) as int, 8, nb as int, 7);
        assert(packed_byte_len_spec(dt_r, n) == packed@.len());
        assert(packed_padding_zero_spec(packed@, dt_r, n));

        assert forall|origin: Seq<usize>, clipped: Seq<usize>, full_strides: Seq<usize>, hdr: Rev0TileHdrSpec|
            #![trigger spec_decode_one_subchunk_rev0(out@, origin, clipped, full_strides, hdr)]
            (hdr.wf()
                && !hdr.chunk_is_raw
                && hdr.dtype == dt_r
                && chunk_has_nd == (!matches!(hdr.nodata, NodataValue::None))
                && words@.len() == shape_prod_spec(clipped, clipped.len() as int)
                && words@.len() <= ((isize::MAX as usize) / 8) as nat
                && out@.len() <= (usize::MAX / 8) as nat)
        implies spec_decode_one_subchunk_rev0(out@, origin, clipped, full_strides, hdr)
            == Some(Seq::new(words@.len(), |i: int| {
                elem_post_clamp_rev0_spec(
                    hdr.dtype,
                    hdr.nodata,
                    hdr.cat_dict,
                    hdr.valid_range,
                    words@[i] & dtype.width_mask_spec(),
                )
            }))
        by {
            reveal(spec_decode_one_subchunk_rev0);
            reveal(decode_raw_packed_slice_rev0_spec);
            assert(((p1 as nat) + 7) / 8 == 1nat);
            assert(out@.subrange(1, out@.len() as int) =~= packed@);
            assert forall|i: int| 0 <= i < words@.len() implies
                read_packed_elem_spec(packed@, dt_r, i as nat) == (words@[i] & dtype.width_mask_spec())
            by {
                assert(((i as nat) + 1) * bw_nat <= (words@.len()) * bw_nat) by (nonlinear_arith)
                    requires 0 <= i < words@.len(), bw_nat >= 1;
                lemma_read_packed_elem_eq_le_bytes(packed@, dtype, i as nat);
                crate::tile_proof::lemma_u64_elems_to_le_bytes_at(words@, dtype, i as nat);
            };
            assert(Seq::new(words@.len(), |i: int| {
                let r = read_packed_elem_spec(packed@, dt_r, i as nat);
                elem_post_clamp_rev0_spec(dt_r, hdr.nodata, hdr.cat_dict, hdr.valid_range, r)
            }) =~= Seq::new(words@.len(), |i: int| {
                elem_post_clamp_rev0_spec(
                    hdr.dtype,
                    hdr.nodata,
                    hdr.cat_dict,
                    hdr.valid_range,
                    words@[i] & dtype.width_mask_spec(),
                )
            }));
        };
    }
    out
}

} // verus!
