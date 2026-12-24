//! Constructively verified single-pass `"LPCodec2"` Revision-0 lossless LP cascade & sub-chunk
//! encoder (`0` `unsafe`, `0` `assume`, `0` `admit`, `0` FPU), proved directly against
//! `decode_lp_cascade_rev0_spec` without post-hoc chunk decoding.

use vstd::prelude::*;

use crate::bitstream::BitWriter;
#[cfg(verus_only)]
use crate::bitstream::{
    bits_of, is_bits, lemma_bits_of, lemma_wbits_bits_of, lemma_wbits_prefix, lemma_wbits_subrange,
};
use crate::cascade_exec::{
    apply_ar2_rev0_forward_layer, apply_channel_refs_forward_layer, derive_peel_masks,
    peel_rev0_undiff_forward,
};
#[cfg(verus_only)]
use crate::cascade_proofs::{
    eq_on_valid, lemma_ar2_rev0_exec_inverse_ext_valid, lemma_ar2_rev0_exec_roundtrip,
    lemma_channel_refs_layer_inverse_ext_valid, lemma_channel_refs_layer_roundtrip,
    lemma_eq_on_valid_refl, lemma_eq_on_valid_trans, lemma_masked_eq_on_valid,
    lemma_peel_rev0_layer_inverse_ext_valid, lemma_peel_rev0_layer_roundtrip,
};
use crate::decoder::{Layer, SliceKMode};
use crate::layer_entropy::{LayerEntropyChoice, write_layer_residuals};
#[cfg(verus_only)]
use crate::layer_entropy::{layer_cw_ok, lemma_k_hdr_bits_covers, lemma_layer_cw_decode};
use crate::predictor::Ar2Coefs;
use crate::rev0_lp_cascade::{
    MAX_CHANNEL_SLICES_REV0, Rev0BodyPass, Rev0PassHeader, channel_ref_idx_bits_rev0,
    checked_shape_product_rev0,
};
#[cfg(verus_only)]
use crate::rev0_lp_cascade::{
    LayerSpec, Rev0BodyPassSpec, Rev0PassHeaderSpec, channel_ref_idx_bits_rev0_spec,
    channel_refs_wf_rev0_spec, decode_channel_refs_loop_rev0_spec, decode_channel_refs_rev0_spec,
    decode_corner_rev0_spec, decode_layers_loop_spec, decode_lp_cascade_rev0_spec,
    decode_one_pass_header_rev0_spec, decode_pass_headers_loop_rev0_spec,
    invert_cascade_from_rev0_spec, invert_one_pass_rev0_spec, map_ar2_rev0_inv_layers_spec,
    map_channel_refs_inv_layers_spec, reverse_layer_specs,
};
use crate::rev0_prim::write_lossless_ar2_q4;
#[cfg(verus_only)]
use crate::rev0_prim::{
    decode_lossless_ar2_q4_spec, lemma_lossless_ar2_q4_prefix_roundtrip, lossless_ar2_q4_bits,
};
use crate::subexp::{k_header_bits, write_signed_subexp};
#[cfg(verus_only)]
use crate::subexp::{
    decode_signed_subexp_spec, in_signed_width, k_header_bits_spec,
    lemma_signed_subexp_prefix_roundtrip, sign_extend_spec, signed_subexp_bits,
};

verus! {

/// Plain untrusted hint for a single pass of the Revision-0 lossless LP cascade.
#[derive(Debug, Clone)]
pub(crate) struct Rev0PassHint {
    pub(crate) use_delta: bool,
    pub(crate) use_channel: bool,
    pub(crate) body_ar2: Ar2Coefs,
    pub(crate) channel_refs: Vec<(usize, i32)>,
    pub(crate) undiff_coefs: Ar2Coefs,
}

/// Plain untrusted hint for a single residual layer's entropy coding.
#[derive(Debug, Clone)]
pub(crate) struct Rev0LayerEntropyHint {
    pub(crate) use_rice: bool,
    pub(crate) mode: SliceKMode,
    pub(crate) ks: Vec<u32>,
}

/// Sanitize a candidate `Ar2Coefs` strictly into `coefs.is_valid_q4()`.
#[inline]
pub(crate) fn sanitize_lossless_ar2_q4_exec(c: Ar2Coefs) -> (out: Ar2Coefs)
    ensures
        out.is_valid_q4(),
{
    if (c.c1 == 16 && c.c2 == 0)
        || (c.c1 >= -32 && c.c1 <= 32 && c.c2 > -16 && c.c2 < 16
            && c.c1 + c.c2 < 16 && c.c1 - c.c2 < 16 && c.c1 + c.c2 > -16 && c.c1 - c.c2 > -16)
    {
        c
    } else {
        Ar2Coefs { c1: 0, c2: 0 }
    }
}

/// Sanitize candidate channel references strictly into `channel_refs_wf_rev0_spec` and `g in [-64, 63]` (7-bit signed).
pub(crate) fn sanitize_channel_refs_rev0_exec(
    hint: &[(usize, i32)],
    c_len: usize,
) -> (out: Vec<(usize, i32)>)
    requires
        c_len >= 1,
        c_len <= MAX_CHANNEL_SLICES_REV0,
    ensures
        channel_refs_wf_rev0_spec(out@, c_len),
        forall|k: int| #![trigger out@[k]] 0 <= k < out@.len() ==> in_signed_width(out@[k].1 as i64, 7u32),
        forall|k: int| #![trigger out@[k]] 0 <= k < out@.len() && out@[k].1 == 0 ==> out@[k].0 == k as usize,
{
    let n_refs = c_len - 1;
    let mut out: Vec<(usize, i32)> = Vec::with_capacity(n_refs);
    let mut k: usize = 0;
    while k < n_refs
        invariant
            0 <= k <= n_refs,
            n_refs == c_len - 1,
            c_len <= MAX_CHANNEL_SLICES_REV0,
            out@.len() == k,
            forall|j: int| #![trigger out@[j]] 0 <= j < k ==> (
                out@[j].0 < (j + 1) as usize
                && -64 <= out@[j].1 <= 63
                && in_signed_width(out@[j].1 as i64, 7u32)
                && (out@[j].1 == 0 ==> out@[j].0 == j as usize)
            ),
        decreases n_refs - k,
    {
        let (rc, g) = if k < hint.len() {
            let (hrc, hg) = hint[k];
            let sg = if hg < -64 {
                -64i32
            } else if hg > 63 {
                63i32
            } else {
                hg
            };
            let src = if sg == 0 || hrc > k { k } else { hrc };
            (src, sg)
        } else {
            (k, 0i32)
        };
        proof {
            let g64: i64 = g as i64;
            assert((((g64 as u64) << 57u32) as i64) >> 57u32 == g64) by (bit_vector)
                requires -64i64 <= g64 && g64 <= 63i64;
        }
        out.push((rc, g));
        k += 1;
    }
    out
}

/// Pure bit-sequence specification for `write_channel_refs_rev0_exec`.
pub open spec fn channel_refs_loop_bits_rev0(
    refs: Seq<(usize, i32)>,
    has_non_adj: bool,
    c: nat,
    c_len: usize,
) -> Seq<nat>
    decreases (c_len as nat) - c,
{
    if c >= c_len as nat {
        Seq::empty()
    } else {
        let (rc, g) = refs[(c - 1) as int];
        let entry: Seq<nat> = if g == 0 {
            seq![0nat]
        } else {
            let g_bits = seq![1nat] + signed_subexp_bits(g as i64, 4, 7);
            if has_non_adj && c >= 2 {
                if rc as nat == c - 1 {
                    g_bits + seq![1nat]
                } else {
                    let nbits = channel_ref_idx_bits_rev0_spec(c as usize);
                    g_bits + seq![0nat] + bits_of(rc as nat, nbits as nat)
                }
            } else {
                g_bits
            }
        };
        entry + channel_refs_loop_bits_rev0(refs, has_non_adj, c + 1, c_len)
    }
}

pub open spec fn channel_refs_bits_rev0(refs: Seq<(usize, i32)>, c_len: usize) -> Seq<nat> {
    let has_non_adj = exists|k: int|
        0 <= k < refs.len() && refs[k].1 != 0 && refs[k].0 < (k as usize);
    if c_len >= 3 {
        seq![if has_non_adj { 1nat } else { 0nat }]
            + channel_refs_loop_bits_rev0(refs, has_non_adj, 1, c_len)
    } else {
        channel_refs_loop_bits_rev0(refs, false, 1, c_len)
    }
}

proof fn lemma_subrange_slice_eq(bb: Seq<nat>, cw: Seq<nat>, pos: int, a: int, b: int)
    requires
        0 <= pos,
        pos + cw.len() <= bb.len(),
        bb.subrange(pos, pos + cw.len()) =~= cw,
        0 <= a <= b <= cw.len(),
    ensures
        bb.subrange(pos + a, pos + b) =~= cw.subrange(a, b),
{
    assert forall|i: int| 0 <= i < b - a implies bb.subrange(pos + a, pos + b)[i] == cw.subrange(a, b)[i] by {
        assert(bb[pos + a + i] == bb.subrange(pos, pos + cw.len())[a + i]);
    };
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
proof fn lemma_channel_refs_loop_prefix_roundtrip(
    bb: Seq<nat>,
    pos: int,
    refs: Seq<(usize, i32)>,
    has_non_adj: bool,
    c: nat,
    c_len: usize,
    acc: Seq<(usize, i32)>,
)
    requires
        is_bits(bb),
        1 <= c <= c_len,
        c_len <= MAX_CHANNEL_SLICES_REV0,
        channel_refs_wf_rev0_spec(refs, c_len),
        forall|k: int| #![trigger refs[k]] 0 <= k < refs.len() ==> in_signed_width(refs[k].1 as i64, 7u32),
        !has_non_adj ==> forall|k: int| #![trigger refs[k]] 0 <= k < refs.len() && refs[k].1 != 0 ==> refs[k].0 == k as usize,
        forall|k: int| #![trigger refs[k]] 0 <= k < refs.len() && refs[k].1 == 0 ==> refs[k].0 == k as usize,
        acc =~= refs.subrange(0, (c - 1) as int),
        0 <= pos,
        pos + channel_refs_loop_bits_rev0(refs, has_non_adj, c, c_len).len() <= bb.len(),
        bb.subrange(pos, pos + channel_refs_loop_bits_rev0(refs, has_non_adj, c, c_len).len())
            =~= channel_refs_loop_bits_rev0(refs, has_non_adj, c, c_len),
    ensures
        decode_channel_refs_loop_rev0_spec(bb, pos, has_non_adj, c, c_len, acc)
            == Some((refs, pos + channel_refs_loop_bits_rev0(refs, has_non_adj, c, c_len).len())),
    decreases (c_len as nat) - c,
{
    let cw = channel_refs_loop_bits_rev0(refs, has_non_adj, c, c_len);
    if c >= c_len as nat {
        reveal(decode_channel_refs_loop_rev0_spec);
        assert(acc =~= refs);
    } else {
        let (rc, g) = refs[(c - 1) as int];
        let rest = channel_refs_loop_bits_rev0(refs, has_non_adj, c + 1, c_len);
        let next_acc = acc.push((rc, g));
        assert(next_acc =~= refs.subrange(0, c as int));
        let p_next: int = if g == 0 {
            assert(cw[0] == 0nat);
            assert(bb[pos] == bb.subrange(pos, pos + cw.len())[0]);
            assert(rc == (c - 1) as usize);
            lemma_subrange_slice_eq(bb, cw, pos, 1, cw.len() as int);
            assert(cw.subrange(1, cw.len() as int) =~= rest);
            assert(decode_channel_refs_loop_rev0_spec(bb, pos, has_non_adj, c, c_len, acc)
                == decode_channel_refs_loop_rev0_spec(bb, pos + 1, has_non_adj, c + 1, c_len, next_acc)) by {
                reveal_with_fuel(decode_channel_refs_loop_rev0_spec, 1);
            };
            pos + 1
        } else {
            let g_cw = signed_subexp_bits(g as i64, 4, 7);
            let glen = g_cw.len() as int;
            assert(cw[0] == 1nat);
            assert(bb[pos] == bb.subrange(pos, pos + cw.len())[0]);
            lemma_subrange_slice_eq(bb, cw, pos, 1, 1 + glen);
            assert(cw.subrange(1, 1 + glen) =~= g_cw);
            lemma_signed_subexp_prefix_roundtrip(bb, pos + 1, g as i64, 4, 7);
            let p1 = pos + 1 + glen;
            if has_non_adj && c >= 2 {
                if rc as nat == c - 1 {
                    assert(cw[1 + glen] == 1nat);
                    assert(bb[p1] == bb.subrange(pos, pos + cw.len())[1 + glen]);
                    lemma_subrange_slice_eq(bb, cw, pos, 2 + glen, cw.len() as int);
                    assert(cw.subrange(2 + glen, cw.len() as int) =~= rest);
                    assert(decode_channel_refs_loop_rev0_spec(bb, pos, has_non_adj, c, c_len, acc)
                        == decode_channel_refs_loop_rev0_spec(bb, p1 + 1, has_non_adj, c + 1, c_len, next_acc)) by {
                        reveal_with_fuel(decode_channel_refs_loop_rev0_spec, 1);
                    };
                    p1 + 1
                } else {
                    let nbits = channel_ref_idx_bits_rev0_spec(c as usize);
                    assert(cw[1 + glen] == 0nat);
                    assert(bb[p1] == bb.subrange(pos, pos + cw.len())[1 + glen]);
                    let r_cw = bits_of(rc as nat, nbits as nat);
                    lemma_bits_of(rc as nat, nbits as nat);
                    lemma_subrange_slice_eq(bb, cw, pos, 2 + glen, 2 + glen + nbits as int);
                    assert(cw.subrange(2 + glen, 2 + glen + nbits as int) =~= r_cw);
                    if nbits > 0 {
                        assert((rc as nat) < (1u64 << nbits) as nat) by {
                            assert((rc as nat) < c - 1 && 3 <= c && c <= 32);
                            if c <= 3 {
                                assert(nbits == 1u32 && rc < 2usize);
                                assert((1u64 << 1u32) == 2u64) by (bit_vector);
                            } else if c <= 5 {
                                assert(nbits == 2u32 && rc < 4usize);
                                assert((1u64 << 2u32) == 4u64) by (bit_vector);
                            } else if c <= 9 {
                                assert(nbits == 3u32 && rc < 8usize);
                                assert((1u64 << 3u32) == 8u64) by (bit_vector);
                            } else if c <= 17 {
                                assert(nbits == 4u32 && rc < 16usize);
                                assert((1u64 << 4u32) == 16u64) by (bit_vector);
                            } else {
                                assert(nbits == 5u32 && rc < 32usize);
                                assert((1u64 << 5u32) == 32u64) by (bit_vector);
                            }
                        };
                        crate::bitstream::lemma_pow2_eq_u64_shift(nbits);
                        vstd::arithmetic::div_mod::lemma_small_mod(rc as nat, vstd::arithmetic::power2::pow2(nbits as nat));
                        lemma_wbits_bits_of(bb, p1 + 1, rc as u64, nbits as nat);
                    } else {
                        assert(c == 2 && rc == 0usize);
                    }
                    let p2 = p1 + 1 + nbits as int;
                    lemma_subrange_slice_eq(bb, cw, pos, 2 + glen + nbits as int, cw.len() as int);
                    assert(cw.subrange(2 + glen + nbits as int, cw.len() as int) =~= rest);
                    assert(decode_channel_refs_loop_rev0_spec(bb, pos, has_non_adj, c, c_len, acc)
                        == decode_channel_refs_loop_rev0_spec(bb, p2, has_non_adj, c + 1, c_len, next_acc)) by {
                        reveal_with_fuel(decode_channel_refs_loop_rev0_spec, 1);
                        assert(bb[pos] == 1nat && bb[p1] == 0nat);
                        assert(decode_signed_subexp_spec(bb, pos + 1, 4, 7) == Some((g as i64, p1)));
                        assert(-1024 <= (g as i64) <= 1024);
                        if nbits > 0 {
                            assert(crate::bitstream::wbits(bb, p1 + 1, nbits as nat) as usize == rc);
                        }
                        assert(rc < (c as usize) - 1);
                    };
                    p2
                }
            } else {
                assert(rc == (c - 1) as usize);
                lemma_subrange_slice_eq(bb, cw, pos, 1 + glen, cw.len() as int);
                assert(cw.subrange(1 + glen, cw.len() as int) =~= rest);
                assert(decode_channel_refs_loop_rev0_spec(bb, pos, has_non_adj, c, c_len, acc)
                    == decode_channel_refs_loop_rev0_spec(bb, p1, has_non_adj, c + 1, c_len, next_acc)) by {
                    reveal_with_fuel(decode_channel_refs_loop_rev0_spec, 1);
                };
                p1
            }
        };
        assert(p_next + rest.len() == pos + cw.len());
        lemma_channel_refs_loop_prefix_roundtrip(bb, p_next, refs, has_non_adj, c + 1, c_len, next_acc);
    }
}

pub(crate) fn write_channel_refs_rev0_exec(
    writer: &mut BitWriter,
    refs: &[(usize, i32)],
    c_len: usize,
) -> (cw: Ghost<Seq<nat>>)
    requires
        old(writer).wf(),
        c_len >= 1,
        c_len <= MAX_CHANNEL_SLICES_REV0,
        channel_refs_wf_rev0_spec(refs@, c_len),
        forall|k: int| #![trigger refs@[k]] 0 <= k < refs@.len() ==> in_signed_width(refs@[k].1 as i64, 7u32),
        forall|k: int| #![trigger refs@[k]] 0 <= k < refs@.len() && refs@[k].1 == 0 ==> refs@[k].0 == k as usize,
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits() + cw@,
        cw@ =~= channel_refs_bits_rev0(refs@, c_len),
        forall|bb: Seq<nat>, pos: int|
            is_bits(bb) && 0 <= pos && pos + cw@.len() <= bb.len()
            && bb.subrange(pos, pos + cw@.len()) =~= cw@
            ==> #[trigger] decode_channel_refs_rev0_spec(bb, pos, c_len) == Some((refs@, pos + cw@.len())),
{
    let mut has_non_adj = false;
    let mut ki: usize = 0;
    while ki < refs.len()
        invariant
            0 <= ki <= refs@.len(),
            has_non_adj <==> exists|k: int| 0 <= k < ki && refs@[k].1 != 0 && refs@[k].0 < (k as usize),
        decreases refs@.len() - ki,
    {
        if refs[ki].1 != 0 && refs[ki].0 < ki {
            has_non_adj = true;
        }
        ki += 1;
    }
    let ghost start_bits = writer.bits();
    if c_len >= 3 {
        writer.write_bit(has_non_adj);
    } else {
        proof {
            assert(!has_non_adj) by {
                if has_non_adj {
                    let k0 = choose|k: int| 0 <= k < refs@.len() && refs@[k].1 != 0 && refs@[k].0 < (k as usize);
                    assert(k0 == 0);
                }
            };
        }
    }
    let ghost after_flag = writer.bits();
    let mut c: usize = 1;
    while c < c_len
        invariant
            1 <= c <= c_len,
            c_len <= MAX_CHANNEL_SLICES_REV0,
            writer.wf(),
            channel_refs_wf_rev0_spec(refs@, c_len),
            forall|k: int| #![trigger refs@[k]] 0 <= k < refs@.len() ==> in_signed_width(refs@[k].1 as i64, 7u32),
            forall|k: int| #![trigger refs@[k]] 0 <= k < refs@.len() && refs@[k].1 == 0 ==> refs@[k].0 == k as usize,
            has_non_adj <==> exists|k: int| 0 <= k < refs@.len() && refs@[k].1 != 0 && refs@[k].0 < (k as usize),
            c_len < 3 ==> !has_non_adj,
            writer.bits() + channel_refs_loop_bits_rev0(refs@, has_non_adj, c as nat, c_len)
                =~= after_flag + channel_refs_loop_bits_rev0(refs@, has_non_adj, 1, c_len),
        decreases c_len - c,
    {
        let (rc, g) = refs[c - 1];
        if g == 0 {
            writer.write_bit(false);
        } else {
            writer.write_bit(true);
            write_signed_subexp(writer, g as i64, 4, 7);
            if has_non_adj && c >= 2 {
                if rc == c - 1 {
                    writer.write_bit(true);
                } else {
                    writer.write_bit(false);
                    let nbits = channel_ref_idx_bits_rev0(c);
                    if nbits > 0 {
                        writer.write_bits(rc as u64, nbits);
                    }
                }
            }
        }
        c += 1;
    }
    let ghost cw = channel_refs_bits_rev0(refs@, c_len);
    proof {
        assert(writer.bits() =~= start_bits + cw);
        assert forall|bb: Seq<nat>, pos: int|
            is_bits(bb) && 0 <= pos && pos + cw.len() <= bb.len()
            && bb.subrange(pos, pos + cw.len()) =~= cw
        implies #[trigger] decode_channel_refs_rev0_spec(bb, pos, c_len) == Some((refs@, pos + cw.len()))
        by {
            reveal(decode_channel_refs_rev0_spec);
            if c_len >= 3 {
                assert(cw[0] == if has_non_adj { 1nat } else { 0nat });
                assert(bb[pos] == bb.subrange(pos, pos + cw.len())[0]);
                let rest = channel_refs_loop_bits_rev0(refs@, has_non_adj, 1, c_len);
                lemma_subrange_slice_eq(bb, cw, pos, 1, cw.len() as int);
                assert(cw.subrange(1, cw.len() as int) =~= rest);
                lemma_channel_refs_loop_prefix_roundtrip(bb, pos + 1, refs@, has_non_adj, 1, c_len, Seq::empty());
            } else {
                lemma_channel_refs_loop_prefix_roundtrip(bb, pos, refs@, false, 1, c_len, Seq::empty());
            }
        };
    }
    Ghost(cw)
}

#[cfg_attr(verus_only, verifier::rlimit(40))]
proof fn lemma_one_pass_header_rev0_cw_decode(
    bb: Seq<nat>,
    pos: int,
    cw: Seq<nat>,
    len_ch: int,
    len_delta: int,
    len_body: int,
    len_uc: int,
    hdr: Rev0PassHeaderSpec,
    eff_shape: Seq<usize>,
    p: usize,
    had_diff_before: bool,
    cur_u_valid: Option<Seq<bool>>,
    saved_slot: Option<Seq<bool>>,
    pushed_opt: Option<LayerSpec>,
    next_u_valid: Option<Seq<bool>>,
)
    requires
        is_bits(bb),
        0 <= pos,
        0 <= len_ch <= 1,
        0 <= len_delta <= 1,
        0 <= len_body,
        0 <= len_uc,
        cw.len() == len_ch + len_delta + len_body + len_uc,
        pos + cw.len() <= bb.len(),
        p < eff_shape.len(),
        hdr.axis_len == eff_shape[p as int],
        hdr.axis_len > 1,
        hdr.has_undiff == cur_u_valid.is_some(),
        ({
            let m = eff_shape.len();
            let axis_len = hdr.axis_len;
            let tail_slice = eff_shape.subrange((p + 1) as int, m as int);
            let tail_prod = crate::dtype::shape_prod_spec(tail_slice, tail_slice.len() as int);
            let can_channel = (p + 1 == m) && axis_len <= MAX_CHANNEL_SLICES_REV0 && had_diff_before;
            let is_ch = matches!(hdr.body, Rev0BodyPassSpec::Channel(_));
            let p1 = pos + len_ch;
            let p2 = p1 + len_delta;
            let p3 = p2 + len_body;
            let p4 = p3 + len_uc;
            &&& (can_channel ==> (len_ch == 1 && (bb[pos] != 0) == is_ch))
            &&& (!can_channel ==> (len_ch == 0 && !is_ch))
            &&& (hdr.has_undiff ==> (len_delta == 1 && (bb[p1] != 0) == hdr.use_delta))
            &&& (!hdr.has_undiff ==> (len_delta == 0 && !hdr.use_delta && len_uc == 0 && hdr.undiff_coefs.c1 == 0 && hdr.undiff_coefs.c2 == 0))
            &&& (!had_diff_before ==> (len_body == 0 && matches!(hdr.body, Rev0BodyPassSpec::Identity)))
            &&& (had_diff_before ==> match hdr.body {
                Rev0BodyPassSpec::Identity => decode_lossless_ar2_q4_spec(bb, p2) == Some((Ar2Coefs { c1: 0, c2: 0 }, p3)),
                Rev0BodyPassSpec::Homogeneous(c) => (c.c1 != 0 || c.c2 != 0) && decode_lossless_ar2_q4_spec(bb, p2) == Some((c, p3)),
                Rev0BodyPassSpec::Channel(refs) => can_channel && decode_channel_refs_rev0_spec(bb, p2, axis_len) == Some((refs, p3)),
            })
            &&& (hdr.has_undiff ==> decode_lossless_ar2_q4_spec(bb, p3) == Some((hdr.undiff_coefs, p4)))
            &&& tail_prod <= usize::MAX as nat
            &&& match cur_u_valid {
                None => saved_slot.is_none() && pushed_opt.is_none() && next_u_valid.is_none(),
                Some(u_valid) => {
                    let tail_len = tail_prod as usize;
                    let cur_total = (axis_len as nat) * (tail_len as nat);
                    &&& cur_total <= usize::MAX as nat
                    &&& u_valid.len() == cur_total
                    &&& if hdr.use_delta {
                        tail_len > 0
                        && ({
                            let (nv, bv) = crate::cascade_proofs::peel_validity_masks_spec(u_valid, axis_len as nat, tail_len as nat);
                            saved_slot == Some(u_valid)
                            && pushed_opt == Some(LayerSpec { start_axis: p, vals: Seq::new(cur_total, |_i: int| 0i64), valid: bv })
                            && next_u_valid == Some(nv)
                        })
                    } else {
                        saved_slot.is_none()
                        && pushed_opt == Some(LayerSpec { start_axis: p, vals: Seq::new(cur_total, |_i: int| 0i64), valid: u_valid })
                        && next_u_valid.is_none()
                    }
                }
            }
        }),
    ensures
        decode_one_pass_header_rev0_spec(bb, pos, eff_shape, p, cur_u_valid, had_diff_before)
            == Some((hdr, saved_slot, pushed_opt, next_u_valid, pos + cw.len())),
{
}

/// Pure bit-sequence specification for a single Revision-0 pass header.
pub open spec fn one_pass_header_bits_rev0(
    hdr: Rev0PassHeaderSpec,
    eff_shape: Seq<usize>,
    p: usize,
    had_diff_before: bool,
) -> Seq<nat> {
    if hdr.axis_len <= 1 {
        Seq::empty()
    } else {
        let m = eff_shape.len();
        let can_channel = (p + 1 == m) && hdr.axis_len <= MAX_CHANNEL_SLICES_REV0 && had_diff_before;
        let is_ch = matches!(hdr.body, Rev0BodyPassSpec::Channel(_));
        let ch_seq: Seq<nat> = if can_channel { seq![if is_ch { 1nat } else { 0nat }] } else { Seq::empty() };
        let delta_seq: Seq<nat> = if hdr.has_undiff { seq![if hdr.use_delta { 1nat } else { 0nat }] } else { Seq::empty() };
        let body_seq: Seq<nat> = if had_diff_before {
            match hdr.body {
                Rev0BodyPassSpec::Channel(refs) => channel_refs_bits_rev0(refs, hdr.axis_len),
                Rev0BodyPassSpec::Homogeneous(c) => lossless_ar2_q4_bits(c),
                Rev0BodyPassSpec::Identity => lossless_ar2_q4_bits(Ar2Coefs { c1: 0, c2: 0 }),
            }
        } else {
            Seq::empty()
        };
        let uc_seq: Seq<nat> = if hdr.has_undiff {
            lossless_ar2_q4_bits(hdr.undiff_coefs)
        } else {
            Seq::empty()
        };
        ch_seq + delta_seq + body_seq + uc_seq
    }
}

/// Write a single Revision-0 pass header (`is_ch`, `use_delta`, `body`, `undiff_coefs`),
/// emitting `one_pass_header_bits_rev0`.
pub(crate) fn write_one_pass_header_rev0_exec(
    writer: &mut BitWriter,
    hdr: &Rev0PassHeader,
    eff_shape: &[usize],
    p: usize,
    had_diff_before: bool,
) -> (cw: Ghost<Seq<nat>>)
    requires
        old(writer).wf(),
        p < eff_shape@.len(),
        eff_shape@.len() <= 15,
        hdr.axis_len == eff_shape@[p as int],
        hdr.axis_len > 1 ==> ({
            let m = eff_shape@.len();
            let axis_len = hdr.axis_len;
            let can_channel = (p + 1 == m) && axis_len <= MAX_CHANNEL_SLICES_REV0 && had_diff_before;
            &&& (hdr.has_undiff ==> hdr.undiff_coefs.is_valid_q4())
            &&& match hdr.body {
                Rev0BodyPass::Identity => true,
                Rev0BodyPass::Homogeneous(c) => had_diff_before && c.is_valid_q4() && (c.c1 != 0 || c.c2 != 0),
                Rev0BodyPass::Channel(ref refs) =>
                    can_channel
                    && channel_refs_wf_rev0_spec(refs@, axis_len)
                    && (forall|k: int| #![trigger refs@[k]] 0 <= k < refs@.len() ==> in_signed_width(refs@[k].1 as i64, 7u32))
                    && (forall|k: int| #![trigger refs@[k]] 0 <= k < refs@.len() && refs@[k].1 == 0 ==> refs@[k].0 == k as usize),
            }
        }),
    ensures
        final(writer).wf(),
        cw@ =~= one_pass_header_bits_rev0(hdr.spec_view(), eff_shape@, p, had_diff_before),
        final(writer).bits() =~= old(writer).bits() + cw@,
{
    let ghost start_bits = writer.bits();
    let m = eff_shape.len();
    let axis_len = hdr.axis_len;
    if axis_len <= 1 {
        let ghost cw: Seq<nat> = Seq::empty();
        proof { assert(writer.bits() =~= start_bits + cw); }
        return Ghost(cw);
    }
    let can_channel = (p + 1 == m) && axis_len <= MAX_CHANNEL_SLICES_REV0 && had_diff_before;
    let is_ch = matches!(hdr.body, Rev0BodyPass::Channel(_));
    if can_channel {
        writer.write_bit(is_ch);
    }
    if hdr.has_undiff {
        writer.write_bit(hdr.use_delta);
    }
    if had_diff_before {
        match &hdr.body {
            Rev0BodyPass::Channel(refs) => {
                let _ = write_channel_refs_rev0_exec(writer, refs.as_slice(), axis_len);
            }
            Rev0BodyPass::Homogeneous(c) => {
                write_lossless_ar2_q4(writer, *c);
            }
            Rev0BodyPass::Identity => {
                write_lossless_ar2_q4(writer, Ar2Coefs { c1: 0, c2: 0 });
            }
        }
    }
    if hdr.has_undiff {
        write_lossless_ar2_q4(writer, hdr.undiff_coefs);
    }
    let ghost cw = one_pass_header_bits_rev0(hdr.spec_view(), eff_shape@, p, had_diff_before);
    proof {
        assert(writer.bits() =~= start_bits + cw);
    }
    Ghost(cw)
}

pub(crate) open spec fn undiff_valid_opt_spec(undiff: Option<Layer>) -> Option<Seq<bool>> {
    match undiff {
        None => None,
        Some(u) => Some(u.valid@),
    }
}

/// Write the optional 0D corner anchor value, proved prefix-roundtrip exact against `decode_corner_rev0_spec`.
pub(crate) fn write_corner_rev0_exec(
    writer: &mut BitWriter,
    undiff: &Option<Layer>,
    m: usize,
    eff_width: u32,
    skip_zero_corner_anchor: bool,
) -> (cw: Ghost<Seq<nat>>)
    requires
        old(writer).wf(),
        1 <= eff_width <= 64,
        match undiff {
            None => true,
            Some(u) => {
                u.start_axis == m
                && u.vals@.len() == u.valid@.len()
                && (u.valid@.len() > 0 && u.valid@[0] ==> in_signed_width(u.vals@[0], eff_width))
                && (skip_zero_corner_anchor && u.valid@.len() > 0 && u.valid@[0] ==> u.vals@[0] == 0i64)
            }
        },
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits() + cw@,
        forall|bb: Seq<nat>, pos: int|
            is_bits(bb) && 0 <= pos && pos + cw@.len() <= bb.len()
            && bb.subrange(pos, pos + cw@.len()) =~= cw@
            ==> match #[trigger] decode_corner_rev0_spec(
                bb,
                pos,
                undiff_valid_opt_spec(*undiff),
                m,
                eff_width,
                skip_zero_corner_anchor,
            ) {
                Some((u0_opt, end_p)) => {
                    end_p == pos + cw@.len()
                    && match (undiff, u0_opt) {
                        (None, None) => true,
                        (Some(u), Some(u0)) =>
                            u0.start_axis == m
                            && u0.valid == u.valid@
                            && u0.vals.len() == u.vals@.len()
                            && (u.valid@.len() <= 1 ==> eq_on_valid(u0.vals, u.vals@, u.valid@)),
                        _ => false,
                    }
                }
                None => false,
            },
{
    let ghost start_bits = writer.bits();
    let ghost mut cw: Seq<nat> = Seq::empty();
    if let Some(u) = undiff {
        if !u.valid.is_empty() && u.valid[0] && !skip_zero_corner_anchor {
            let v0 = u.vals[0];
            writer.write_bits(v0 as u64, eff_width);
            proof {
                cw = bits_of(v0 as u64 as nat, eff_width as nat);
                lemma_bits_of(v0 as u64 as nat, eff_width as nat);
                assert forall|bb: Seq<nat>, pos: int|
                    is_bits(bb) && 0 <= pos && pos + cw.len() <= bb.len()
                    && bb.subrange(pos, pos + cw.len()) =~= cw
                implies match #[trigger] decode_corner_rev0_spec(
                    bb, pos, Some(u.valid@), m, eff_width, skip_zero_corner_anchor,
                ) {
                    Some((Some(u0), end_p)) =>
                        end_p == pos + cw.len()
                        && u0.start_axis == m
                        && u0.valid == u.valid@
                        && u0.vals.len() == u.vals@.len()
                        && (u.valid@.len() <= 1 ==> eq_on_valid(u0.vals, u.vals@, u.valid@)),
                    _ => false,
                } by {
                    lemma_wbits_bits_of(bb, pos, v0 as u64, eff_width as nat);
                    let raw = crate::bitstream::wbits(bb, pos, eff_width as nat) as u64;
                    assert(sign_extend_spec(raw, eff_width) == v0) by {
                        if eff_width == 64 {
                            vstd::arithmetic::power2::lemma2_to64();
                            vstd::arithmetic::div_mod::lemma_small_mod(v0 as u64 as nat, vstd::arithmetic::power2::pow2(64));
                            assert(raw == v0 as u64);
                            assert((v0 as u64) as i64 == v0) by (bit_vector);
                        } else {
                            crate::bitstream::lemma_pow2_eq_u64_shift(eff_width);
                            let mask: u64 = ((1u64 << eff_width) - 1) as u64;
                            crate::bitstream::lemma_u64_mask_mod(v0 as u64, eff_width);
                            assert(raw == ((v0 as u64) & mask));
                            let shift: u32 = (64 - eff_width) as u32;
                            assert(((((v0 as u64) & mask) << shift) as i64) >> shift == ((((v0 as u64) << shift) as i64) >> shift))
                                by (bit_vector)
                                requires 1 <= eff_width < 64, shift == sub(64u32, eff_width), mask == sub(1u64 << eff_width, 1u64);
                        }
                    };
                    let zeros = Seq::new(u.valid@.len(), |_i: int| 0i64);
                    let u0_vals = zeros.update(0, v0);
                    assert(u0_vals.len() == u.vals@.len() && u.vals@.len() == u.valid@.len());
                    if u.valid@.len() <= 1 {
                        reveal(eq_on_valid);
                        assert forall|k: int| 0 <= k < u.valid@.len() && u.valid@[k] implies u0_vals[k] == u.vals@[k] by {
                            assert(k == 0);
                        };
                        assert(eq_on_valid(u0_vals, u.vals@, u.valid@));
                    }
                    assert(decode_corner_rev0_spec(bb, pos, Some(u.valid@), m, eff_width, skip_zero_corner_anchor)
                        == Some((Some(LayerSpec { start_axis: m, vals: u0_vals, valid: u.valid@ }), pos + cw.len())));
                };
            }
        } else {
            proof {
                assert forall|bb: Seq<nat>, pos: int|
                    is_bits(bb) && 0 <= pos && pos + cw.len() <= bb.len()
                    && bb.subrange(pos, pos + cw.len()) =~= cw
                implies match #[trigger] decode_corner_rev0_spec(
                    bb, pos, undiff_valid_opt_spec(*undiff), m, eff_width, skip_zero_corner_anchor,
                ) {
                    Some((Some(u0), end_p)) =>
                        end_p == pos + cw.len()
                        && u0.start_axis == m
                        && u0.valid == u.valid@
                        && u0.vals.len() == u.vals@.len()
                        && (u.valid@.len() <= 1 ==> eq_on_valid(u0.vals, u.vals@, u.valid@)),
                    _ => false,
                } by {
                    let zeros = Seq::new(u.valid@.len(), |_i: int| 0i64);
                    assert(zeros.len() == u.vals@.len() && u.vals@.len() == u.valid@.len());
                    if u.valid@.len() <= 1 {
                        reveal(eq_on_valid);
                        assert forall|k: int| 0 <= k < u.valid@.len() && u.valid@[k] implies zeros[k] == u.vals@[k] by {
                            assert(k == 0);
                        };
                        assert(eq_on_valid(zeros, u.vals@, u.valid@));
                    }
                    assert(decode_corner_rev0_spec(bb, pos, undiff_valid_opt_spec(*undiff), m, eff_width, skip_zero_corner_anchor)
                        == Some((Some(LayerSpec { start_axis: m, vals: zeros, valid: u.valid@ }), pos + cw.len())));
                };
            }
        }
    }
    proof {
        assert(writer.bits() =~= start_bits + cw);
    }
    Ghost(cw)
}

pub(crate) open spec fn empty_layers_spec(diff_layers: Seq<Layer>, count: nat) -> Seq<LayerSpec> {
    Seq::new(count, |li: int| LayerSpec {
        start_axis: diff_layers[li].start_axis,
        vals: Seq::new(diff_layers[li].valid@.len(), |_i: int| 0i64),
        valid: diff_layers[li].valid@,
    })
}

/// Write all `diff_layers` in forward order (`0..diff_layers.len()`), matching
/// `decode_layers_loop_spec(bb, pos, reverse_layer_specs(empty_layers), Seq::empty(), ...)`.
#[cfg_attr(verus_only, verifier::rlimit(60))]
pub(crate) fn write_layers_rev0_exec(
    writer: &mut BitWriter,
    diff_layers: &[Layer],
    eff_shape: &[usize],
    eff_width: u32,
    k_hdr_bits: u32,
    choices: Vec<LayerEntropyChoice>,
) -> (cw: Ghost<Seq<nat>>)
    requires
        old(writer).wf(),
        1 <= eff_width <= 64,
        k_hdr_bits == k_header_bits_spec(eff_width, 0),
        forall|li: int| #![trigger diff_layers@[li]] 0 <= li < diff_layers@.len() ==> ({
            let l = diff_layers@[li];
            let lshape = eff_shape@.subrange(l.start_axis as int, eff_shape@.len() as int);
            &&& l.start_axis < eff_shape@.len()
            &&& l.vals@.len() == l.valid@.len()
            &&& l.vals@.len() as nat == crate::dtype::shape_prod_spec(lshape, lshape.len() as int)
            &&& forall|i: int| 0 <= i < l.vals@.len() && l.valid@[i] ==> in_signed_width(l.vals@[i], eff_width)
        }),
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits() + cw@,
        forall|bb: Seq<nat>, pos: int|
            is_bits(bb) && 0 <= pos && pos + cw@.len() <= bb.len()
            && bb.subrange(pos, pos + cw@.len()) =~= cw@
            ==> match #[trigger] decode_layers_loop_spec(
                bb, pos, reverse_layer_specs(empty_layers_spec(diff_layers@, diff_layers@.len())), Seq::empty(), eff_shape@, eff_width, k_hdr_bits,
            ) {
                Some((dec_layers, end_p)) => {
                    end_p == pos + cw@.len()
                    && dec_layers.len() == diff_layers@.len()
                    && forall|li: int| #![trigger dec_layers[li]] 0 <= li < dec_layers.len() ==> (
                        dec_layers[li].start_axis == diff_layers@[li].start_axis
                        && dec_layers[li].valid == diff_layers@[li].valid@
                        && dec_layers[li].vals.len() == diff_layers@[li].vals@.len()
                        && eq_on_valid(dec_layers[li].vals, diff_layers@[li].vals@, diff_layers@[li].valid@)
                    )
                }
                None => false,
            },
{
    proof {
        lemma_k_hdr_bits_covers(eff_width, k_hdr_bits);
        reveal(decode_layers_loop_spec);
    }
    let ghost start_bits = writer.bits();
    let n_layers = diff_layers.len();
    let mut rev_choices = choices;
    rev_choices.reverse();
    let ghost mut total_cw: Seq<nat> = Seq::empty();
    let mut li: usize = 0;
    while li < n_layers
        invariant
            0 <= li <= n_layers,
            n_layers == diff_layers@.len(),
            writer.wf(),
            1 <= eff_width <= 64,
            k_hdr_bits == k_header_bits_spec(eff_width, 0),
            k_hdr_bits <= 6,
            (eff_width as nat) <= vstd::arithmetic::power2::pow2(k_hdr_bits as nat),
            writer.bits() =~= start_bits + total_cw,
            forall|k: int| #![trigger diff_layers@[k]] 0 <= k < n_layers ==> ({
                let l = diff_layers@[k];
                let lshape = eff_shape@.subrange(l.start_axis as int, eff_shape@.len() as int);
                &&& l.start_axis < eff_shape@.len()
                &&& l.vals@.len() == l.valid@.len()
                &&& l.vals@.len() as nat == crate::dtype::shape_prod_spec(lshape, lshape.len() as int)
                &&& forall|i: int| 0 <= i < l.vals@.len() && l.valid@[i] ==> in_signed_width(l.vals@[i], eff_width)
            }),
            forall|bb: Seq<nat>, pos: int|
                is_bits(bb) && 0 <= pos && pos + total_cw.len() <= bb.len()
                && bb.subrange(pos, pos + total_cw.len()) =~= total_cw
                ==> match #[trigger] decode_layers_loop_spec(
                    bb, pos, reverse_layer_specs(empty_layers_spec(diff_layers@, li as nat)), Seq::empty(), eff_shape@, eff_width, k_hdr_bits,
                ) {
                    Some((dec_layers, end_p)) => {
                        end_p == pos + total_cw.len()
                        && dec_layers.len() == li
                        && forall|k: int| #![trigger dec_layers[k]] 0 <= k < li ==> (
                            dec_layers[k].start_axis == diff_layers@[k].start_axis
                            && dec_layers[k].valid == diff_layers@[k].valid@
                            && dec_layers[k].vals.len() == diff_layers@[k].vals@.len()
                            && eq_on_valid(dec_layers[k].vals, diff_layers@[k].vals@, diff_layers@[k].valid@)
                        )
                    }
                    None => false,
                },
        decreases n_layers - li,
    {
        let layer = &diff_layers[li];
        let choice = match rev_choices.pop() {
            Some(c) => c,
            None => LayerEntropyChoice::Dense {
                use_rice: false,
                slice_mode: SliceKMode::Single,
                ks: Vec::new(),
            },
        };
        let ghost pre_bits = writer.bits();
        let ghost pre_cw = total_cw;
        write_layer_residuals(
            writer,
            layer,
            eff_shape,
            eff_width,
            k_hdr_bits,
            choice,
        );
        let ghost lcw = writer.bits().subrange(pre_bits.len() as int, writer.bits().len() as int);
        proof {
            total_cw = pre_cw + lcw;
            assert(writer.bits() =~= pre_bits + lcw);
            assert(writer.bits() =~= start_bits + total_cw);
            let lshape_seq = eff_shape@.subrange(layer.start_axis as int, eff_shape@.len() as int);
            let empty_pre = empty_layers_spec(diff_layers@, li as nat);
            let new_empty = LayerSpec {
                start_axis: layer.start_axis,
                vals: Seq::new(layer.valid@.len(), |_i: int| 0i64),
                valid: layer.valid@,
            };
            let empty_next = empty_layers_spec(diff_layers@, (li + 1) as nat);
            assert(reverse_layer_specs(empty_next) =~= seq![new_empty] + reverse_layer_specs(empty_pre));
            assert forall|bb: Seq<nat>, pos: int|
                is_bits(bb) && 0 <= pos && pos + total_cw.len() <= bb.len()
                && bb.subrange(pos, pos + total_cw.len()) =~= total_cw
            implies match #[trigger] decode_layers_loop_spec(
                bb, pos, reverse_layer_specs(empty_next), Seq::empty(), eff_shape@, eff_width, k_hdr_bits,
            ) {
                Some((dec_layers, end_p)) => {
                    end_p == pos + total_cw.len()
                    && dec_layers.len() == li + 1
                    && forall|k: int| #![trigger dec_layers[k]] 0 <= k < li + 1 ==> (
                        dec_layers[k].start_axis == diff_layers@[k].start_axis
                        && dec_layers[k].valid == diff_layers@[k].valid@
                        && dec_layers[k].vals.len() == diff_layers@[k].vals@.len()
                        && eq_on_valid(dec_layers[k].vals, diff_layers@[k].vals@, diff_layers@[k].valid@)
                    )
                }
                None => false,
            } by {
                lemma_subrange_slice_eq(bb, total_cw, pos, 0, pre_cw.len() as int);
                assert(total_cw.subrange(0, pre_cw.len() as int) =~= pre_cw);
                let mid = pos + pre_cw.len() as int;
                lemma_subrange_slice_eq(bb, total_cw, pos, pre_cw.len() as int, total_cw.len() as int);
                assert(total_cw.subrange(pre_cw.len() as int, total_cw.len() as int) =~= lcw);
                let (dec_pre, p_mid) = decode_layers_loop_spec(
                    bb, pos, reverse_layer_specs(empty_pre), Seq::empty(), eff_shape@, eff_width, k_hdr_bits,
                ).unwrap();
                assert(p_mid == mid);
                lemma_decode_layers_loop_concat_one(
                    bb, pos, reverse_layer_specs(empty_pre), new_empty, Seq::empty(),
                    eff_shape@, eff_width, k_hdr_bits,
                );
                lemma_layer_cw_decode(bb, mid, lcw, layer.vals@, layer.valid@, lshape_seq, eff_width, k_hdr_bits);
                lemma_masked_eq_on_valid(layer.vals@, layer.valid@);
                let (v_last, p_end) = crate::layer_entropy::decode_layer_residuals_spec(
                    bb, mid, layer.valid@, lshape_seq, eff_width, k_hdr_bits,
                ).unwrap();
                assert(p_end == pos + total_cw.len());
                assert(eq_on_valid(v_last, layer.vals@, layer.valid@));
                let last_spec = LayerSpec { start_axis: layer.start_axis, vals: v_last, valid: layer.valid@ };
                assert(decode_layers_loop_spec(
                    bb, mid, seq![new_empty], dec_pre, eff_shape@, eff_width, k_hdr_bits,
                ) == Some((dec_pre.push(last_spec), p_end))) by {
                    reveal_with_fuel(decode_layers_loop_spec, 2);
                    assert(seq![new_empty].subrange(0, 0) =~= Seq::empty());
                };
                let dec_next = dec_pre.push(last_spec);
                assert forall|k: int| #![trigger dec_next[k]] 0 <= k < li + 1 implies (
                    dec_next[k].start_axis == diff_layers@[k].start_axis
                    && dec_next[k].valid == diff_layers@[k].valid@
                    && dec_next[k].vals.len() == diff_layers@[k].vals@.len()
                    && eq_on_valid(dec_next[k].vals, diff_layers@[k].vals@, diff_layers@[k].valid@)
                ) by {
                    if k < li {
                        assert(dec_next[k] == dec_pre[k]);
                    }
                };
            };
        }
        li += 1;
    }
    Ghost(total_cw)
}

proof fn lemma_decode_layers_loop_concat_one(
    bb: Seq<nat>,
    pos: int,
    prefix_rev: Seq<LayerSpec>,
    last_layer: LayerSpec,
    acc: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    eff_width: u32,
    k_hdr_bits: u32,
)
    requires
        decode_layers_loop_spec(bb, pos, prefix_rev, acc, eff_shape, eff_width, k_hdr_bits).is_some(),
    ensures
        ({
            let (dec_pre, p_mid) = decode_layers_loop_spec(bb, pos, prefix_rev, acc, eff_shape, eff_width, k_hdr_bits).unwrap();
            decode_layers_loop_spec(bb, pos, seq![last_layer] + prefix_rev, acc, eff_shape, eff_width, k_hdr_bits)
                == decode_layers_loop_spec(bb, p_mid, seq![last_layer], dec_pre, eff_shape, eff_width, k_hdr_bits)
        }),
    decreases prefix_rev.len(),
{
    reveal_with_fuel(decode_layers_loop_spec, 1);
    if prefix_rev.len() == 0 {
        assert(seq![last_layer] + prefix_rev =~= seq![last_layer]);
    } else {
        let top = prefix_rev[prefix_rev.len() - 1];
        let rest = prefix_rev.subrange(0, (prefix_rev.len() - 1) as int);
        let joined = seq![last_layer] + prefix_rev;
        assert(joined[joined.len() - 1] == top);
        assert(joined.subrange(0, (joined.len() - 1) as int) =~= seq![last_layer] + rest);
        let lshape = eff_shape.subrange(top.start_axis as int, eff_shape.len() as int);
        let (vals, p_next) = crate::layer_entropy::decode_layer_residuals_spec(
            bb, pos, top.valid, lshape, eff_width, k_hdr_bits,
        ).unwrap();
        let next_acc = acc.push(LayerSpec { start_axis: top.start_axis, vals, valid: top.valid });
        lemma_decode_layers_loop_concat_one(
            bb, p_next, rest, last_layer, next_acc, eff_shape, eff_width, k_hdr_bits,
        );
    }
}

/// Componentwise `eq_on_valid` equivalence for cascade state `(undiff, diff_layers)`.
pub open spec fn layers_eq_on_valid(d1: Seq<LayerSpec>, d2: Seq<LayerSpec>) -> bool {
    d1.len() == d2.len()
        && forall|k: int| #![trigger d1[k]] #![trigger d2[k]] 0 <= k < d1.len() ==> (
            d1[k].start_axis == d2[k].start_axis
            && d1[k].valid == d2[k].valid
            && eq_on_valid(d1[k].vals, d2[k].vals, d1[k].valid)
        )
}

pub open spec fn opt_layer_eq_on_valid(u1: Option<LayerSpec>, u2: Option<LayerSpec>) -> bool {
    match (u1, u2) {
        (None, None) => true,
        (Some(a), Some(b)) =>
            a.start_axis == b.start_axis
            && a.valid == b.valid
            && eq_on_valid(a.vals, b.vals, a.valid),
        _ => false,
    }
}

pub(crate) open spec fn layer_to_spec(l: Layer) -> LayerSpec {
    LayerSpec {
        start_axis: l.start_axis,
        vals: l.vals@,
        valid: l.valid@,
    }
}

pub(crate) open spec fn layers_to_spec(ls: Seq<Layer>) -> Seq<LayerSpec> {
    Seq::new(ls.len(), |i: int| layer_to_spec(ls[i]))
}

pub(crate) open spec fn opt_layer_to_spec(u: Option<Layer>) -> Option<LayerSpec> {
    match u {
        None => None,
        Some(l) => Some(layer_to_spec(l)),
    }
}

/// Extensionality of `invert_one_pass_rev0_spec` under `eq_on_valid`.
#[cfg_attr(verus_only, verifier::rlimit(80))]
proof fn lemma_invert_one_pass_rev0_ext_valid(
    hdr: Rev0PassHeaderSpec,
    saved_slot: Option<Seq<bool>>,
    u1: Option<LayerSpec>,
    d1: Seq<LayerSpec>,
    u2: Option<LayerSpec>,
    d2: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    p_inv: usize,
    eff_width: u32,
    short_gap_kalman: bool,
)
    requires
        p_inv < eff_shape.len(),
        1 <= eff_width <= 64,
        hdr.axis_len == eff_shape[p_inv as int],
        hdr.undiff_coefs.is_valid_q4(),
        opt_layer_eq_on_valid(u1, u2),
        layers_eq_on_valid(d1, d2),
        forall|k: int| #![trigger d1[k]] 0 <= k < d1.len() ==> ({
            let lshape = eff_shape.subrange(d1[k].start_axis as int, eff_shape.len() as int);
            d1[k].start_axis <= p_inv
            && d1[k].vals.len() == d1[k].valid.len()
            && d1[k].vals.len() as nat == crate::dtype::shape_prod_spec(lshape, lshape.len() as int)
        }),
        match hdr.body {
            Rev0BodyPassSpec::Identity => true,
            Rev0BodyPassSpec::Homogeneous(c) => c.is_valid_q4(),
            Rev0BodyPassSpec::Channel(refs) =>
                p_inv + 1 == eff_shape.len()
                && hdr.axis_len >= 2
                && channel_refs_wf_rev0_spec(refs, hdr.axis_len),
        },
        (hdr.axis_len > 1 && hdr.has_undiff && hdr.use_delta) ==> ({
            let tail_slice = eff_shape.subrange((p_inv + 1) as int, eff_shape.len() as int);
            let tail_len = crate::dtype::shape_prod_spec(tail_slice, tail_slice.len() as int);
            let last_idx = (d1.len() - 1) as int;
            d1.len() > 0 && saved_slot.is_some() && u1.is_some()
                && (u1.unwrap().valid, d1[last_idx].valid)
                    == crate::cascade_proofs::peel_validity_masks_spec(saved_slot.unwrap(), hdr.axis_len as nat, tail_len)
        }),
        invert_one_pass_rev0_spec(hdr, saved_slot, u1, d1, eff_shape, p_inv, eff_width, short_gap_kalman).is_some(),
    ensures
        invert_one_pass_rev0_spec(hdr, saved_slot, u2, d2, eff_shape, p_inv, eff_width, short_gap_kalman).is_some(),
        ({
            let (ou1, od1) = invert_one_pass_rev0_spec(hdr, saved_slot, u1, d1, eff_shape, p_inv, eff_width, short_gap_kalman).unwrap();
            let (ou2, od2) = invert_one_pass_rev0_spec(hdr, saved_slot, u2, d2, eff_shape, p_inv, eff_width, short_gap_kalman).unwrap();
            opt_layer_eq_on_valid(ou1, ou2) && layers_eq_on_valid(od1, od2)
        }),
{
    reveal(eq_on_valid);
    let tail_slice = eff_shape.subrange((p_inv + 1) as int, eff_shape.len() as int);
    let tail_prod = crate::dtype::shape_prod_spec(tail_slice, tail_slice.len() as int);
    let tail_len = tail_prod as usize;
    if hdr.axis_len <= 1 {
        return;
    }
    let (u_out1, rem1, u_out2, rem2) = if hdr.has_undiff {
        let last_idx = (d1.len() - 1) as int;
        let b1 = d1[last_idx];
        let b2 = d2[last_idx];
        let r1 = d1.subrange(0, last_idx);
        let r2 = d2.subrange(0, last_idx);
        assert(layers_eq_on_valid(r1, r2));
        if hdr.use_delta {
            let nu1 = u1.unwrap();
            let nu2 = u2.unwrap();
            let pv = saved_slot.unwrap();
            lemma_peel_rev0_layer_inverse_ext_valid(
                nu1.vals, nu2.vals, nu1.valid, b1.vals, b2.vals, b1.valid, pv,
                hdr.axis_len as nat, tail_len as nat, hdr.undiff_coefs, eff_width, short_gap_kalman,
            );
            let rec1 = crate::cascade_proofs::peel_rev0_layer_inverse_spec(
                nu1.vals, nu1.valid, b1.vals, pv, hdr.axis_len as nat, tail_len as nat, hdr.undiff_coefs, eff_width, short_gap_kalman,
            );
            let rec2 = crate::cascade_proofs::peel_rev0_layer_inverse_spec(
                nu2.vals, nu2.valid, b2.vals, pv, hdr.axis_len as nat, tail_len as nat, hdr.undiff_coefs, eff_width, short_gap_kalman,
            );
            (
                Some(LayerSpec { start_axis: p_inv, vals: rec1, valid: pv }),
                r1,
                Some(LayerSpec { start_axis: p_inv, vals: rec2, valid: pv }),
                r2,
            )
        } else {
            lemma_ar2_rev0_exec_inverse_ext_valid(
                b1.vals, b2.vals, b1.valid, eff_shape, p_inv as int, hdr.undiff_coefs, eff_width, short_gap_kalman,
            );
            let rec1 = crate::cascade_proofs::ar2_rev0_layer_exec_inverse_spec(
                b1.vals, b1.valid, eff_shape, p_inv as int, hdr.undiff_coefs, eff_width, short_gap_kalman,
            );
            let rec2 = crate::cascade_proofs::ar2_rev0_layer_exec_inverse_spec(
                b2.vals, b2.valid, eff_shape, p_inv as int, hdr.undiff_coefs, eff_width, short_gap_kalman,
            );
            (
                Some(LayerSpec { start_axis: b1.start_axis, vals: rec1, valid: b1.valid }),
                r1,
                Some(LayerSpec { start_axis: b2.start_axis, vals: rec2, valid: b2.valid }),
                r2,
            )
        }
    } else {
        (u1, d1, u2, d2)
    };
    assert(opt_layer_eq_on_valid(u_out1, u_out2));
    match hdr.body {
        Rev0BodyPassSpec::Identity => {}
        Rev0BodyPassSpec::Homogeneous(c) => {
            let od1 = map_ar2_rev0_inv_layers_spec(rem1, eff_shape, p_inv as int, c, eff_width, short_gap_kalman);
            let od2 = map_ar2_rev0_inv_layers_spec(rem2, eff_shape, p_inv as int, c, eff_width, short_gap_kalman);
            assert forall|k: int| #![trigger od1[k]] #![trigger od2[k]] 0 <= k < od1.len() implies (
                od1[k].start_axis == od2[k].start_axis
                && od1[k].valid == od2[k].valid
                && eq_on_valid(od1[k].vals, od2[k].vals, od1[k].valid)
            ) by {
                lemma_ar2_rev0_exec_inverse_ext_valid(
                    rem1[k].vals, rem2[k].vals, rem1[k].valid, eff_shape, p_inv as int, c, eff_width, short_gap_kalman,
                );
            };
        }
        Rev0BodyPassSpec::Channel(refs) => {
            let od1 = map_channel_refs_inv_layers_spec(rem1, hdr.axis_len as nat, refs, eff_width);
            let od2 = map_channel_refs_inv_layers_spec(rem2, hdr.axis_len as nat, refs, eff_width);
            assert forall|k: int| #![trigger od1[k]] #![trigger od2[k]] 0 <= k < od1.len() implies (
                od1[k].start_axis == od2[k].start_axis
                && od1[k].valid == od2[k].valid
                && eq_on_valid(od1[k].vals, od2[k].vals, od1[k].valid)
            ) by {
                let lshape = eff_shape.subrange(rem1[k].start_axis as int, eff_shape.len() as int);
                assert(lshape.len() >= 1 && lshape[lshape.len() - 1] == hdr.axis_len);
                crate::order::lemma_shape_prod_eq_suffix_prod(lshape);
                assert(rem1[k].vals.len() as nat % (hdr.axis_len as nat) == 0) by {
                    lemma_suffix_prod_div_last_rev0(lshape);
                };
                lemma_channel_refs_layer_inverse_ext_valid(
                    rem1[k].vals, rem2[k].vals, rem1[k].valid, hdr.axis_len as nat, refs, eff_width,
                );
            };
        }
    }
}

proof fn lemma_suffix_prod_div_last_rev0(shape: Seq<usize>)
    requires
        shape.len() >= 1,
        shape[shape.len() - 1] >= 1,
    ensures
        crate::order::shape_suffix_prod(shape, 0) % (shape[shape.len() - 1] as nat) == 0,
{
    lemma_suffix_prod_div_last_rev0_from(shape, 0);
}

proof fn lemma_suffix_prod_div_last_rev0_from(shape: Seq<usize>, start: int)
    requires
        shape.len() >= 1,
        0 <= start < shape.len(),
        shape[shape.len() - 1] >= 1,
    ensures
        crate::order::shape_suffix_prod(shape, start) % (shape[shape.len() - 1] as nat) == 0,
    decreases shape.len() - start,
{
    let last_v = shape[shape.len() - 1] as nat;
    if start == shape.len() - 1 {
        assert(crate::order::shape_suffix_prod(shape, shape.len() as int) == 1nat);
        assert(last_v * 1nat == last_v);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(last_v as int, last_v as int, 1, 0);
    } else {
        lemma_suffix_prod_div_last_rev0_from(shape, start + 1);
        let sub = crate::order::shape_suffix_prod(shape, start + 1);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(sub as int, last_v as int);
        let q = sub / last_v;
        let d = shape[start] as nat;
        assert(d * sub == (d * q) * last_v) by (nonlinear_arith)
            requires sub == last_v * q + 0;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse((d * sub) as int, last_v as int, (d * q) as int, 0);
    }
}

fn map_ar2_rev0_fwd_layers_exec(
    diff_layers: &mut Vec<Layer>,
    eff_shape: &[usize],
    p: usize,
    c: Ar2Coefs,
    eff_width: u32,
    short_gap_kalman: bool,
)
    requires
        p < eff_shape@.len(),
        1 <= eff_width <= 64,
        c.is_valid_q4(),
        forall|k: int| #![trigger old(diff_layers)@[k]] 0 <= k < old(diff_layers)@.len() ==> ({
            let l = old(diff_layers)@[k];
            let lshape = eff_shape@.subrange(l.start_axis as int, eff_shape@.len() as int);
            l.start_axis < p
            && l.vals@.len() == l.valid@.len()
            && l.vals@.len() as nat == crate::dtype::shape_prod_spec(lshape, lshape.len() as int)
            && forall|i: int| 0 <= i < l.vals@.len() && l.valid@[i] ==> in_signed_width(l.vals@[i], eff_width)
        }),
    ensures
        final(diff_layers)@.len() == old(diff_layers)@.len(),
        forall|k: int| #![trigger final(diff_layers)@[k]] 0 <= k < final(diff_layers)@.len() ==> ({
            let l = final(diff_layers)@[k];
            let ol = old(diff_layers)@[k];
            l.start_axis == ol.start_axis
            && l.valid@ == ol.valid@
            && l.vals@.len() == ol.vals@.len()
            && l.vals@ == crate::cascade_proofs::ar2_rev0_layer_exec_forward_spec(
                ol.vals@, ol.valid@, eff_shape@, p as int, c, eff_width, short_gap_kalman,
            )
            && forall|i: int| 0 <= i < l.vals@.len() && l.valid@[i] ==> in_signed_width(l.vals@[i], eff_width)
        }),
{
    let ghost pre = old(diff_layers)@;
    let m = eff_shape.len();
    let mut li: usize = 0;
    while li < diff_layers.len()
        invariant
            0 <= li <= diff_layers@.len(),
            diff_layers@.len() == pre.len(),
            p < m,
            m == eff_shape@.len(),
            1 <= eff_width <= 64,
            c.is_valid_q4(),
            forall|k: int| #![trigger diff_layers@[k]] 0 <= k < li ==> ({
                let l = diff_layers@[k];
                let ol = pre[k];
                l.start_axis == ol.start_axis
                && l.valid@ == ol.valid@
                && l.vals@.len() == ol.vals@.len()
                && l.vals@ == crate::cascade_proofs::ar2_rev0_layer_exec_forward_spec(
                    ol.vals@, ol.valid@, eff_shape@, p as int, c, eff_width, short_gap_kalman,
                )
                && forall|i: int| 0 <= i < l.vals@.len() && l.valid@[i] ==> in_signed_width(l.vals@[i], eff_width)
            }),
            forall|k: int| #![trigger diff_layers@[k]] li <= k < diff_layers@.len() ==> ({
                let l = diff_layers@[k];
                let ol = pre[k];
                let lshape = eff_shape@.subrange(l.start_axis as int, m as int);
                l == ol
                && l.start_axis < p
                && l.vals@.len() == l.valid@.len()
                && l.vals@.len() as nat == crate::dtype::shape_prod_spec(lshape, lshape.len() as int)
                && forall|i: int| 0 <= i < l.vals@.len() && l.valid@[i] ==> in_signed_width(l.vals@[i], eff_width)
            }),
        decreases diff_layers@.len() - li,
    {
        let mut l = diff_layers.remove(li);
        apply_ar2_rev0_forward_layer(&mut l, eff_shape, p, c, eff_width, short_gap_kalman);
        diff_layers.insert(li, l);
        li += 1;
    }
}

fn map_channel_refs_fwd_layers_exec(
    diff_layers: &mut Vec<Layer>,
    eff_shape: &[usize],
    p: usize,
    axis_len: usize,
    refs: &[(usize, i32)],
    eff_width: u32,
)
    requires
        p + 1 == eff_shape@.len(),
        axis_len == eff_shape@[p as int],
        axis_len >= 2,
        1 <= eff_width <= 64,
        channel_refs_wf_rev0_spec(refs@, axis_len),
        forall|k: int| #![trigger old(diff_layers)@[k]] 0 <= k < old(diff_layers)@.len() ==> ({
            let l = old(diff_layers)@[k];
            let lshape = eff_shape@.subrange(l.start_axis as int, eff_shape@.len() as int);
            l.start_axis < p
            && l.vals@.len() == l.valid@.len()
            && l.vals@.len() as nat == crate::dtype::shape_prod_spec(lshape, lshape.len() as int)
            && forall|i: int| 0 <= i < l.vals@.len() && l.valid@[i] ==> in_signed_width(l.vals@[i], eff_width)
        }),
    ensures
        final(diff_layers)@.len() == old(diff_layers)@.len(),
        forall|k: int| #![trigger final(diff_layers)@[k]] 0 <= k < final(diff_layers)@.len() ==> ({
            let l = final(diff_layers)@[k];
            let ol = old(diff_layers)@[k];
            l.start_axis == ol.start_axis
            && l.valid@ == ol.valid@
            && l.vals@.len() == ol.vals@.len()
            && l.vals@ == crate::cascade_proofs::channel_refs_layer_forward_spec(
                ol.vals@, ol.valid@, axis_len as nat, refs@, eff_width,
            )
            && forall|i: int| 0 <= i < l.vals@.len() && l.valid@[i] ==> in_signed_width(l.vals@[i], eff_width)
        }),
{
    let ghost pre = old(diff_layers)@;
    let m = eff_shape.len();
    let mut li: usize = 0;
    while li < diff_layers.len()
        invariant
            0 <= li <= diff_layers@.len(),
            diff_layers@.len() == pre.len(),
            p + 1 == m,
            m == eff_shape@.len(),
            axis_len == eff_shape@[p as int],
            axis_len >= 2,
            1 <= eff_width <= 64,
            channel_refs_wf_rev0_spec(refs@, axis_len),
            forall|k: int| #![trigger diff_layers@[k]] 0 <= k < li ==> ({
                let l = diff_layers@[k];
                let ol = pre[k];
                l.start_axis == ol.start_axis
                && l.valid@ == ol.valid@
                && l.vals@.len() == ol.vals@.len()
                && l.vals@ == crate::cascade_proofs::channel_refs_layer_forward_spec(
                    ol.vals@, ol.valid@, axis_len as nat, refs@, eff_width,
                )
                && forall|i: int| 0 <= i < l.vals@.len() && l.valid@[i] ==> in_signed_width(l.vals@[i], eff_width)
            }),
            forall|k: int| #![trigger diff_layers@[k]] li <= k < diff_layers@.len() ==> ({
                let l = diff_layers@[k];
                let ol = pre[k];
                let lshape = eff_shape@.subrange(l.start_axis as int, m as int);
                l == ol
                && l.start_axis < p
                && l.vals@.len() == l.valid@.len()
                && l.vals@.len() as nat == crate::dtype::shape_prod_spec(lshape, lshape.len() as int)
                && forall|i: int| 0 <= i < l.vals@.len() && l.valid@[i] ==> in_signed_width(l.vals@[i], eff_width)
            }),
        decreases diff_layers@.len() - li,
    {
        let mut l = diff_layers.remove(li);
        proof {
            let lshape = eff_shape@.subrange(l.start_axis as int, m as int);
            crate::order::lemma_shape_prod_eq_suffix_prod(lshape);
            lemma_suffix_prod_div_last_rev0(lshape);
        }
        apply_channel_refs_forward_layer(&mut l, axis_len, refs, eff_width);
        diff_layers.insert(li, l);
        li += 1;
    }
}

/// Constructively verified single-pass Revision-0 lossless LP cascade encoder.
///
/// Runs the forward N-D cascade (`apply_ar2_rev0_forward_layer`, `apply_channel_refs_forward_layer`,
/// `peel_rev0_undiff_forward`) ONCE using untrusted `pass_hints` + `layer_choices`, writes pass
/// headers + corner anchor + residual layers, and deductively proves that
/// `decode_lp_cascade_rev0_spec` recovers `init_vals` identically on every valid element!
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(240))]
pub(crate) fn encode_lp_cascade_rev0_verified(
    writer: &mut BitWriter,
    init_vals: Vec<i64>,
    init_valid: Vec<bool>,
    eff_shape: &[usize],
    eff_width: u32,
    short_gap_kalman: bool,
    skip_zero_corner_anchor: bool,
    pass_hints: &[Rev0PassHint],
    layer_choices: Vec<LayerEntropyChoice>,
) -> (cw: Ghost<Seq<nat>>)
    requires
        old(writer).wf(),
        eff_shape@.len() <= 15,
        1 <= eff_width <= 64,
        init_vals@.len() == init_valid@.len(),
        init_vals@.len() as nat == crate::dtype::shape_prod_spec(eff_shape@, eff_shape@.len() as int),
        forall|i: int| 0 <= i < init_vals@.len() && init_valid@[i] ==> in_signed_width(init_vals@[i], eff_width),
        skip_zero_corner_anchor && init_valid@.len() > 0 ==> (init_valid@[0] && init_vals@[0] == 0i64),
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits() + cw@,
        forall|bb: Seq<nat>, pos: int|
            is_bits(bb) && 0 <= pos && pos + cw@.len() <= bb.len()
            && bb.subrange(pos, pos + cw@.len()) =~= cw@
            ==> match #[trigger] decode_lp_cascade_rev0_spec(
                bb, pos, eff_shape@, init_valid@, eff_width, short_gap_kalman, skip_zero_corner_anchor,
            ) {
                Some((rec, end_p)) =>
                    end_p == pos + cw@.len()
                    && rec.len() == init_valid@.len()
                    && eq_on_valid(rec, init_vals@, init_valid@),
                None => false,
            },
{
    let ghost start_bits = writer.bits();
    let n = init_vals.len();
    let m = eff_shape.len();
    if n == 0 {
        let ghost cw: Seq<nat> = Seq::empty();
        proof {
            assert(writer.bits() =~= start_bits + cw);
            assert forall|bb: Seq<nat>, pos: int|
                is_bits(bb) && 0 <= pos && pos + cw.len() <= bb.len()
                && bb.subrange(pos, pos + cw.len()) =~= cw
            implies match #[trigger] decode_lp_cascade_rev0_spec(
                bb, pos, eff_shape@, init_valid@, eff_width, short_gap_kalman, skip_zero_corner_anchor,
            ) {
                Some((rec, end_p)) =>
                    end_p == pos + cw.len()
                    && rec.len() == init_valid@.len()
                    && eq_on_valid(rec, init_vals@, init_valid@),
                None => false,
            } by {
                reveal(decode_lp_cascade_rev0_spec);
                reveal(eq_on_valid);
            };
        }
        return Ghost(cw);
    }

    let ghost init_vals_seq = init_vals@;
    let ghost init_valid_seq = init_valid@;
    let mut undiff: Option<Layer> = Some(Layer {
        start_axis: 0,
        vals: init_vals,
        valid: init_valid,
    });
    let mut diff_layers: Vec<Layer> = Vec::new();
    let mut headers: Vec<Rev0PassHeader> = Vec::with_capacity(m);
    let ghost mut headers_spec: Seq<Rev0PassHeaderSpec> = Seq::empty();
    let ghost mut saved_spec: Seq<Option<Seq<bool>>> = Seq::empty();
    let ghost mut hdr_cw: Seq<nat> = Seq::empty();

    proof {
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(eff_shape@, m as int);
        crate::order::lemma_shape_prod_eq_suffix_prod(eff_shape@);
        assert(eff_shape@.subrange(0, m as int) =~= eff_shape@);
        assert(empty_layers_spec(diff_layers@, 0) =~= Seq::empty());
        assert forall|u_dec: Option<LayerSpec>, d_dec: Seq<LayerSpec>|
            opt_layer_eq_on_valid(opt_layer_to_spec(undiff), u_dec)
            && layers_eq_on_valid(layers_to_spec(diff_layers@), d_dec)
        implies match #[trigger] invert_cascade_from_rev0_spec(
            headers_spec, saved_spec, u_dec, d_dec, eff_shape@, eff_width, short_gap_kalman, 0,
        ) {
            Some((Some(u_fin), rem_d)) =>
                rem_d.len() == 0
                && u_fin.vals.len() == n
                && eq_on_valid(u_fin.vals, init_vals_seq, init_valid_seq),
            _ => false,
        } by {
            reveal(invert_cascade_from_rev0_spec);
            reveal(eq_on_valid);
        };
    }

    let mut p: usize = 0;
    while p < m
        invariant
            0 <= p <= m,
            m == eff_shape@.len(),
            m <= 15,
            n == init_vals_seq.len(),
            n == init_valid_seq.len(),
            n > 0,
            n as nat == crate::dtype::shape_prod_spec(eff_shape@, m as int),
            n as nat == crate::order::shape_suffix_prod(eff_shape@, 0),
            forall|d: int| 0 <= d < m ==> eff_shape@[d] >= 1,
            1 <= eff_width <= 64,
            writer.wf(),
            writer.bits() =~= start_bits + hdr_cw,
            headers@.len() == p,
            headers_spec.len() == p,
            saved_spec.len() == p,
            match undiff {
                None => true,
                Some(ref u) => {
                    let tail = eff_shape@.subrange(p as int, m as int);
                    u.start_axis == p
                    && u.vals@.len() == u.valid@.len()
                    && u.vals@.len() as nat == crate::dtype::shape_prod_spec(tail, tail.len() as int)
                    && (forall|i: int| 0 <= i < u.vals@.len() && u.valid@[i] ==> in_signed_width(u.vals@[i], eff_width))
                    && (skip_zero_corner_anchor && u.valid@.len() > 0 ==> (u.valid@[0] && u.vals@[0] == 0i64))
                }
            },
            forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==> ({
                let l = diff_layers@[k];
                let lshape = eff_shape@.subrange(l.start_axis as int, m as int);
                l.start_axis < p
                && l.vals@.len() == l.valid@.len()
                && l.vals@.len() as nat == crate::dtype::shape_prod_spec(lshape, lshape.len() as int)
                && forall|i: int| 0 <= i < l.vals@.len() && l.valid@[i] ==> in_signed_width(l.vals@[i], eff_width)
            }),
            forall|bb: Seq<nat>, pos: int|
                is_bits(bb) && 0 <= pos && pos + hdr_cw.len() <= bb.len()
                && bb.subrange(pos, pos + hdr_cw.len()) =~= hdr_cw
                ==> #[trigger] decode_pass_headers_loop_rev0_spec(
                    bb, pos, eff_shape@, Some(init_valid_seq), Seq::empty(), Seq::empty(), Seq::empty(), 0,
                ) == decode_pass_headers_loop_rev0_spec(
                    bb, pos + hdr_cw.len(), eff_shape@, undiff_valid_opt_spec(undiff),
                    headers_spec, saved_spec, empty_layers_spec(diff_layers@, diff_layers@.len()), p as int,
                ),
            forall|u_dec: Option<LayerSpec>, d_dec: Seq<LayerSpec>|
                opt_layer_eq_on_valid(opt_layer_to_spec(undiff), u_dec)
                && layers_eq_on_valid(layers_to_spec(diff_layers@), d_dec)
                ==> match #[trigger] invert_cascade_from_rev0_spec(
                    headers_spec, saved_spec, u_dec, d_dec, eff_shape@, eff_width, short_gap_kalman, p as int,
                ) {
                    Some((Some(u_fin), rem_d)) =>
                        rem_d.len() == 0
                        && u_fin.vals.len() == n
                        && eq_on_valid(u_fin.vals, init_vals_seq, init_valid_seq),
                    _ => false,
                },
        decreases m - p,
    {
        let axis_len = eff_shape[p];
        let tail_slice = &eff_shape[(p + 1)..];
        proof {
            assert(tail_slice@ =~= eff_shape@.subrange((p + 1) as int, m as int));
            crate::order::lemma_shape_prod_eq_suffix_prod(tail_slice@);
            lemma_subrange_suffix_prod_le(eff_shape@, (p + 1) as int, m as int);
            let cur_tail = eff_shape@.subrange(p as int, m as int);
            crate::order::lemma_shape_prod_eq_suffix_prod(cur_tail);
            lemma_subrange_suffix_prod_eq(eff_shape@, p as int, 0);
            lemma_subrange_suffix_prod_eq(eff_shape@, (p + 1) as int, 0);
            crate::order::lemma_suffix_prod_pos(eff_shape@, (p + 1) as int);
            assert(crate::dtype::shape_prod_spec(cur_tail, cur_tail.len() as int)
                == (axis_len as nat) * crate::dtype::shape_prod_spec(tail_slice@, tail_slice@.len() as int));
            if axis_len <= 1 {
                assert(axis_len == 1usize);
                assert(1nat * crate::dtype::shape_prod_spec(tail_slice@, tail_slice@.len() as int)
                    == crate::dtype::shape_prod_spec(tail_slice@, tail_slice@.len() as int));
            }
        }
        let tail_len = checked_shape_product_rev0(tail_slice).unwrap();
        proof {
            let cur_tail = eff_shape@.subrange(p as int, m as int);
            lemma_subrange_suffix_prod_le(eff_shape@, p as int, m as int);
            assert((axis_len as nat) * (tail_len as nat) <= (n as nat));
            assert((axis_len as nat) * (tail_len as nat) <= usize::MAX as nat);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(usize::MAX as int, tail_len as int);
            assert(axis_len <= usize::MAX / tail_len) by (nonlinear_arith)
                requires
                    tail_len >= 1,
                    (axis_len as nat) * (tail_len as nat) <= usize::MAX as nat,
                    (usize::MAX as int) == (tail_len as int) * ((usize::MAX / tail_len) as int)
                        + ((usize::MAX as int) % (tail_len as int)),
                    ((usize::MAX as int) % (tail_len as int)) < (tail_len as int);
        }
        let had_diff_before = !diff_layers.is_empty();
        let ghost pre_u_spec = opt_layer_to_spec(undiff);
        let ghost pre_d_spec = layers_to_spec(diff_layers@);
        let ghost pre_uv = undiff_valid_opt_spec(undiff);
        let ghost pre_empty = empty_layers_spec(diff_layers@, diff_layers@.len());
        let ghost pre_headers_spec = headers_spec;
        let ghost pre_saved_spec = saved_spec;
        let ghost pre_hdr_cw = hdr_cw;

        if axis_len <= 1 {
            let hdr = Rev0PassHeader {
                axis_len,
                has_undiff: false,
                use_delta: false,
                body: Rev0BodyPass::Identity,
                undiff_coefs: Ar2Coefs { c1: 0, c2: 0 },
            };
            if let Some(mut u) = undiff.take() {
                u.start_axis = p + 1;
                undiff = Some(u);
            }
            let _ = write_one_pass_header_rev0_exec(writer, &hdr, eff_shape, p, had_diff_before);
            let ghost hspec = hdr.spec_view();
            headers.push(hdr);
            proof {
                headers_spec = pre_headers_spec.push(hspec);
                saved_spec = pre_saved_spec.push(None);
                assert forall|bb: Seq<nat>, pos: int|
                    is_bits(bb) && 0 <= pos && pos + hdr_cw.len() <= bb.len()
                    && bb.subrange(pos, pos + hdr_cw.len()) =~= hdr_cw
                implies #[trigger] decode_pass_headers_loop_rev0_spec(
                    bb, pos, eff_shape@, Some(init_valid_seq), Seq::empty(), Seq::empty(), Seq::empty(), 0,
                ) == decode_pass_headers_loop_rev0_spec(
                    bb, pos + hdr_cw.len(), eff_shape@, undiff_valid_opt_spec(undiff),
                    headers_spec, saved_spec, empty_layers_spec(diff_layers@, diff_layers@.len()), (p + 1) as int,
                ) by {
                    reveal_with_fuel(decode_pass_headers_loop_rev0_spec, 1);
                };
                assert forall|u_dec: Option<LayerSpec>, d_dec: Seq<LayerSpec>|
                    opt_layer_eq_on_valid(opt_layer_to_spec(undiff), u_dec)
                    && layers_eq_on_valid(layers_to_spec(diff_layers@), d_dec)
                implies match #[trigger] invert_cascade_from_rev0_spec(
                    headers_spec, saved_spec, u_dec, d_dec, eff_shape@, eff_width, short_gap_kalman, (p + 1) as int,
                ) {
                    Some((Some(u_fin), rem_d)) =>
                        rem_d.len() == 0
                        && u_fin.vals.len() == n
                        && eq_on_valid(u_fin.vals, init_vals_seq, init_valid_seq),
                    _ => false,
                } by {
                    reveal_with_fuel(invert_cascade_from_rev0_spec, 1);
                    let (u_prev, d_prev) = invert_one_pass_rev0_spec(
                        hspec, None, u_dec, d_dec, eff_shape@, p, eff_width, short_gap_kalman,
                    ).unwrap();
                    assert(opt_layer_eq_on_valid(pre_u_spec, u_prev));
                    assert(layers_eq_on_valid(pre_d_spec, d_prev));
                    lemma_invert_cascade_prefix_agree(
                        pre_headers_spec, headers_spec, pre_saved_spec, saved_spec,
                        u_prev, d_prev, eff_shape@, eff_width, short_gap_kalman, p as int,
                    );
                };
            }
            p += 1;
            continue;
        }

        // Sanitize untrusted hint for pass `p`.
        let can_channel = (p + 1 == m) && axis_len <= MAX_CHANNEL_SLICES_REV0 && had_diff_before;
        let has_undiff = undiff.is_some();
        let (use_delta, body, undiff_coefs) = if p < pass_hints.len() {
            let ph = &pass_hints[p];
            let ud = has_undiff && ph.use_delta;
            let bd = if !had_diff_before {
                Rev0BodyPass::Identity
            } else if can_channel && ph.use_channel {
                let refs = sanitize_channel_refs_rev0_exec(ph.channel_refs.as_slice(), axis_len);
                Rev0BodyPass::Channel(refs)
            } else {
                let c = sanitize_lossless_ar2_q4_exec(ph.body_ar2);
                if c.c1 == 0 && c.c2 == 0 {
                    Rev0BodyPass::Identity
                } else {
                    Rev0BodyPass::Homogeneous(c)
                }
            };
            let uc = if has_undiff {
                sanitize_lossless_ar2_q4_exec(ph.undiff_coefs)
            } else {
                Ar2Coefs { c1: 0, c2: 0 }
            };
            (ud, bd, uc)
        } else {
            (false, Rev0BodyPass::Identity, Ar2Coefs { c1: 0, c2: 0 })
        };

        // 1. Transform existing `diff_layers` along axis `p`.
        match &body {
            Rev0BodyPass::Identity => {}
            Rev0BodyPass::Homogeneous(c) => {
                map_ar2_rev0_fwd_layers_exec(&mut diff_layers, eff_shape, p, *c, eff_width, short_gap_kalman);
            }
            Rev0BodyPass::Channel(refs) => {
                map_channel_refs_fwd_layers_exec(&mut diff_layers, eff_shape, p, axis_len, refs.as_slice(), eff_width);
            }
        }

        // 2. Transform `undiff` along axis `p`.
        let ghost mut saved_slot: Option<Seq<bool>> = None;
        let ghost mut pushed_empty: Option<LayerSpec> = None;
        if let Some(mut u) = undiff.take() {
            if use_delta {
                proof {
                    saved_slot = Some(u.valid@);
                }
                let (next_u_layer, body_layer) = peel_rev0_undiff_forward(
                    &u,
                    p,
                    axis_len,
                    tail_len,
                    undiff_coefs,
                    eff_width,
                    short_gap_kalman,
                );
                proof {
                    if skip_zero_corner_anchor && next_u_layer.valid@.len() > 0 {
                        assert(u.valid@.len() == (axis_len as nat) * (tail_len as nat) && u.valid@.len() >= 1) by (nonlinear_arith)
                            requires axis_len >= 2, tail_len >= 1, u.valid@.len() == (axis_len as nat) * (tail_len as nat);
                        lemma_peel_preserves_zero_corner(
                            u.vals@, u.valid@, axis_len as nat, tail_len as nat, undiff_coefs, eff_width, short_gap_kalman,
                        );
                    }
                    pushed_empty = Some(LayerSpec {
                        start_axis: p,
                        vals: Seq::new(body_layer.valid@.len(), |_i: int| 0i64),
                        valid: body_layer.valid@,
                    });
                }
                undiff = Some(next_u_layer);
                diff_layers.push(body_layer);
            } else {
                apply_ar2_rev0_forward_layer(
                    &mut u,
                    eff_shape,
                    p,
                    undiff_coefs,
                    eff_width,
                    short_gap_kalman,
                );
                proof {
                    pushed_empty = Some(LayerSpec {
                        start_axis: p,
                        vals: Seq::new(u.valid@.len(), |_i: int| 0i64),
                        valid: u.valid@,
                    });
                }
                diff_layers.push(u);
                undiff = None;
            }
        }

        let hdr = Rev0PassHeader {
            axis_len,
            has_undiff,
            use_delta,
            body,
            undiff_coefs,
        };
        let g_hcw = write_one_pass_header_rev0_exec(writer, &hdr, eff_shape, p, had_diff_before);
        let ghost hspec = hdr.spec_view();
        headers.push(hdr);
        proof {
            let step_cw = g_hcw@;
            hdr_cw = pre_hdr_cw + step_cw;
            headers_spec = pre_headers_spec.push(hspec);
            saved_spec = pre_saved_spec.push(saved_slot);
            assert(writer.bits() =~= start_bits + hdr_cw);
            // Prove header-loop advancement.
            assert forall|bb: Seq<nat>, pos: int|
                is_bits(bb) && 0 <= pos && pos + hdr_cw.len() <= bb.len()
                && bb.subrange(pos, pos + hdr_cw.len()) =~= hdr_cw
            implies #[trigger] decode_pass_headers_loop_rev0_spec(
                bb, pos, eff_shape@, Some(init_valid_seq), Seq::empty(), Seq::empty(), Seq::empty(), 0,
            ) == decode_pass_headers_loop_rev0_spec(
                bb, pos + hdr_cw.len(), eff_shape@, undiff_valid_opt_spec(undiff),
                headers_spec, saved_spec, empty_layers_spec(diff_layers@, diff_layers@.len()), (p + 1) as int,
            ) by {
                lemma_subrange_slice_eq(bb, hdr_cw, pos, 0, pre_hdr_cw.len() as int);
                assert(hdr_cw.subrange(0, pre_hdr_cw.len() as int) =~= pre_hdr_cw);
                let mid = pos + pre_hdr_cw.len() as int;
                lemma_subrange_slice_eq(bb, hdr_cw, pos, pre_hdr_cw.len() as int, hdr_cw.len() as int);
                assert(hdr_cw.subrange(pre_hdr_cw.len() as int, hdr_cw.len() as int) =~= step_cw);
                lemma_one_pass_header_bits_decode(
                    bb, mid, step_cw, hspec, eff_shape@, p, had_diff_before,
                    pre_uv, saved_slot, pushed_empty, undiff_valid_opt_spec(undiff),
                );
                let next_empty = empty_layers_spec(diff_layers@, diff_layers@.len());
                assert(next_empty =~= match pushed_empty { Some(l) => pre_empty.push(l), None => pre_empty });
                lemma_step_hdr_loop_inv(
                    bb, pos, pre_hdr_cw, step_cw, hdr_cw, hspec, eff_shape@, p, had_diff_before,
                    init_valid_seq, pre_uv, undiff_valid_opt_spec(undiff), saved_slot, pushed_empty,
                    pre_headers_spec, headers_spec, pre_saved_spec, saved_spec, pre_empty, next_empty,
                );
            };
            // Prove inductive cascade-inversion invariant for `p + 1`.
            let cur_u_spec = opt_layer_to_spec(undiff);
            let cur_d_spec = layers_to_spec(diff_layers@);
            lemma_forward_pass_inverts_to_prev(
                hspec, saved_slot, pre_u_spec, pre_d_spec, cur_u_spec, cur_d_spec,
                eff_shape@, p, eff_width, short_gap_kalman,
            );
            assert forall|u_dec: Option<LayerSpec>, d_dec: Seq<LayerSpec>|
                opt_layer_eq_on_valid(cur_u_spec, u_dec)
                && layers_eq_on_valid(cur_d_spec, d_dec)
            implies match #[trigger] invert_cascade_from_rev0_spec(
                headers_spec, saved_spec, u_dec, d_dec, eff_shape@, eff_width, short_gap_kalman, (p + 1) as int,
            ) {
                Some((Some(u_fin), rem_d)) =>
                    rem_d.len() == 0
                    && u_fin.vals.len() == n
                    && eq_on_valid(u_fin.vals, init_vals_seq, init_valid_seq),
                _ => false,
            } by {
                lemma_step_cascade_inv(
                    hspec, saved_slot, pre_headers_spec, headers_spec, pre_saved_spec, saved_spec,
                    pre_u_spec, pre_d_spec, cur_u_spec, cur_d_spec, u_dec, d_dec,
                    eff_shape@, p, eff_width, short_gap_kalman, init_vals_seq, init_valid_seq,
                );
            };
        }
        p += 1;
    }

    // Write 0D corner anchor and all residual layers in forward order.
    let g_corner = write_corner_rev0_exec(writer, &undiff, m, eff_width, skip_zero_corner_anchor);
    let k_hdr_bits = k_header_bits(eff_width, 0);
    let g_layers = write_layers_rev0_exec(
        writer, diff_layers.as_slice(), eff_shape, eff_width, k_hdr_bits, layer_choices,
    );
    let ghost total_cw = hdr_cw + g_corner@ + g_layers@;
    proof {
        assert(writer.bits() =~= start_bits + total_cw);
        assert forall|bb: Seq<nat>, pos: int|
            is_bits(bb) && 0 <= pos && pos + total_cw.len() <= bb.len()
            && bb.subrange(pos, pos + total_cw.len()) =~= total_cw
        implies match #[trigger] decode_lp_cascade_rev0_spec(
            bb, pos, eff_shape@, init_valid_seq, eff_width, short_gap_kalman, skip_zero_corner_anchor,
        ) {
            Some((rec, end_p)) =>
                end_p == pos + total_cw.len()
                && rec.len() == init_valid_seq.len()
                && eq_on_valid(rec, init_vals_seq, init_valid_seq),
            None => false,
        } by {
            reveal(decode_lp_cascade_rev0_spec);
            let l1 = hdr_cw.len() as int;
            let l2 = g_corner@.len() as int;
            let l3 = g_layers@.len() as int;
            lemma_subrange_slice_eq(bb, total_cw, pos, 0, l1);
            assert(total_cw.subrange(0, l1) =~= hdr_cw);
            lemma_subrange_slice_eq(bb, total_cw, pos, l1, l1 + l2);
            assert(total_cw.subrange(l1, l1 + l2) =~= g_corner@);
            lemma_subrange_slice_eq(bb, total_cw, pos, l1 + l2, l1 + l2 + l3);
            assert(total_cw.subrange(l1 + l2, l1 + l2 + l3) =~= g_layers@);
            reveal_with_fuel(decode_pass_headers_loop_rev0_spec, 1);
            let (u_dec, _) = decode_corner_rev0_spec(
                bb, pos + l1, undiff_valid_opt_spec(undiff), m, eff_width, skip_zero_corner_anchor,
            ).unwrap();
            let (d_dec, _) = decode_layers_loop_spec(
                bb, pos + l1 + l2, reverse_layer_specs(empty_layers_spec(diff_layers@, diff_layers@.len())),
                Seq::empty(), eff_shape@, eff_width, k_hdr_bits,
            ).unwrap();
            if let Some(ref u) = undiff {
                assert(eff_shape@.subrange(m as int, m as int) =~= Seq::empty());
                assert(u.valid@.len() == 1);
            }
            reveal(eq_on_valid);
            assert(opt_layer_eq_on_valid(opt_layer_to_spec(undiff), u_dec));
            assert(layers_eq_on_valid(layers_to_spec(diff_layers@), d_dec));
        };
    }
    Ghost(total_cw)
}

proof fn lemma_subrange_suffix_prod_le(shape: Seq<usize>, start: int, m: int)
    requires
        m == shape.len(),
        0 <= start <= m,
        forall|d: int| 0 <= d < m ==> shape[d] >= 1,
    ensures
        crate::order::shape_suffix_prod(shape.subrange(start, m), 0)
            <= crate::order::shape_suffix_prod(shape, 0),
{
    lemma_subrange_suffix_prod_eq(shape, start, 0);
    lemma_suffix_prod_le_from_rev0(shape, 0, start);
}

proof fn lemma_subrange_suffix_prod_eq(shape: Seq<usize>, start: int, off: int)
    requires
        0 <= start <= shape.len(),
        0 <= off <= shape.len() - start,
    ensures
        crate::order::shape_suffix_prod(shape.subrange(start, shape.len() as int), off)
            == crate::order::shape_suffix_prod(shape, start + off),
    decreases (shape.len() - start) - off,
{
    if off < shape.len() - start {
        lemma_subrange_suffix_prod_eq(shape, start, off + 1);
    }
}

proof fn lemma_suffix_prod_le_from_rev0(shape: Seq<usize>, start: int, mid: int)
    requires
        0 <= start <= mid <= shape.len(),
        forall|d: int| 0 <= d < shape.len() ==> shape[d] >= 1,
    ensures
        crate::order::shape_suffix_prod(shape, mid) <= crate::order::shape_suffix_prod(shape, start),
    decreases mid - start,
{
    if start < mid {
        lemma_suffix_prod_le_from_rev0(shape, start + 1, mid);
        let sub = crate::order::shape_suffix_prod(shape, start + 1);
        assert((shape[start] as nat) * sub >= sub) by (nonlinear_arith)
            requires shape[start] >= 1;
    }
}

proof fn lemma_invert_cascade_prefix_agree(
    h1: Seq<Rev0PassHeaderSpec>,
    h2: Seq<Rev0PassHeaderSpec>,
    s1: Seq<Option<Seq<bool>>>,
    s2: Seq<Option<Seq<bool>>>,
    undiff: Option<LayerSpec>,
    diff_layers: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    eff_width: u32,
    short_gap_kalman: bool,
    p_top: int,
)
    requires
        0 <= p_top <= h1.len(),
        p_top <= h2.len(),
        p_top <= s1.len(),
        p_top <= s2.len(),
        forall|k: int| 0 <= k < p_top ==> h1[k] == h2[k] && s1[k] == s2[k],
    ensures
        invert_cascade_from_rev0_spec(h1, s1, undiff, diff_layers, eff_shape, eff_width, short_gap_kalman, p_top)
            == invert_cascade_from_rev0_spec(h2, s2, undiff, diff_layers, eff_shape, eff_width, short_gap_kalman, p_top),
    decreases p_top,
{
    reveal_with_fuel(invert_cascade_from_rev0_spec, 1);
    if p_top > 0 {
        match invert_one_pass_rev0_spec(
            h1[p_top - 1], s1[p_top - 1], undiff, diff_layers, eff_shape, (p_top - 1) as usize, eff_width, short_gap_kalman,
        ) {
            Some((u_prev, d_prev)) => {
                lemma_invert_cascade_prefix_agree(
                    h1, h2, s1, s2, u_prev, d_prev, eff_shape, eff_width, short_gap_kalman, p_top - 1,
                );
            }
            None => {}
        }
    }
}

proof fn lemma_opt_layer_eq_trans(a: Option<LayerSpec>, b: Option<LayerSpec>, c: Option<LayerSpec>)
    requires
        opt_layer_eq_on_valid(a, b),
        opt_layer_eq_on_valid(b, c),
    ensures
        opt_layer_eq_on_valid(a, c),
{
    match (a, b, c) {
        (Some(x), Some(y), Some(z)) => {
            lemma_eq_on_valid_trans(x.vals, y.vals, z.vals, x.valid);
        }
        _ => {}
    }
}

proof fn lemma_layers_eq_trans(a: Seq<LayerSpec>, b: Seq<LayerSpec>, c: Seq<LayerSpec>)
    requires
        layers_eq_on_valid(a, b),
        layers_eq_on_valid(b, c),
    ensures
        layers_eq_on_valid(a, c),
{
    assert forall|k: int| #![trigger a[k]] #![trigger c[k]] 0 <= k < a.len() implies (
        a[k].start_axis == c[k].start_axis
        && a[k].valid == c[k].valid
        && eq_on_valid(a[k].vals, c[k].vals, a[k].valid)
    ) by {
        lemma_eq_on_valid_trans(a[k].vals, b[k].vals, c[k].vals, a[k].valid);
    };
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(160))]
proof fn lemma_one_pass_header_bits_decode(
    bb: Seq<nat>,
    pos: int,
    cw: Seq<nat>,
    hdr: Rev0PassHeaderSpec,
    eff_shape: Seq<usize>,
    p: usize,
    had_diff_before: bool,
    cur_u_valid: Option<Seq<bool>>,
    saved_slot: Option<Seq<bool>>,
    pushed_opt: Option<LayerSpec>,
    next_u_valid: Option<Seq<bool>>,
)
    requires
        is_bits(bb),
        0 <= pos,
        pos + cw.len() <= bb.len(),
        bb.subrange(pos, pos + cw.len()) =~= cw,
        cw =~= one_pass_header_bits_rev0(hdr, eff_shape, p, had_diff_before),
        p < eff_shape.len(),
        hdr.axis_len == eff_shape[p as int],
        hdr.axis_len > 1,
        hdr.has_undiff == cur_u_valid.is_some(),
        ({
            let m = eff_shape.len();
            let axis_len = hdr.axis_len;
            let tail_slice = eff_shape.subrange((p + 1) as int, m as int);
            let tail_prod = crate::dtype::shape_prod_spec(tail_slice, tail_slice.len() as int);
            let can_channel = (p + 1 == m) && axis_len <= MAX_CHANNEL_SLICES_REV0 && had_diff_before;
            &&& tail_prod <= usize::MAX as nat
            &&& hdr.undiff_coefs.is_valid_q4()
            &&& (!hdr.has_undiff ==> !hdr.use_delta && hdr.undiff_coefs.c1 == 0 && hdr.undiff_coefs.c2 == 0)
            &&& (!had_diff_before ==> matches!(hdr.body, Rev0BodyPassSpec::Identity))
            &&& match hdr.body {
                Rev0BodyPassSpec::Identity => true,
                Rev0BodyPassSpec::Homogeneous(c) => had_diff_before && c.is_valid_q4() && (c.c1 != 0 || c.c2 != 0),
                Rev0BodyPassSpec::Channel(refs) =>
                    can_channel
                    && channel_refs_wf_rev0_spec(refs, axis_len)
                    && (forall|k: int| #![trigger refs[k]] 0 <= k < refs.len() ==> in_signed_width(refs[k].1 as i64, 7u32))
                    && (forall|k: int| #![trigger refs[k]] 0 <= k < refs.len() && refs[k].1 == 0 ==> refs[k].0 == k as usize),
            }
            &&& match cur_u_valid {
                None => saved_slot.is_none() && pushed_opt.is_none() && next_u_valid.is_none(),
                Some(u_valid) => {
                    let tail_len = tail_prod as usize;
                    let cur_total = (axis_len as nat) * (tail_len as nat);
                    &&& cur_total <= usize::MAX as nat
                    &&& u_valid.len() == cur_total
                    &&& if hdr.use_delta {
                        tail_len > 0
                        && ({
                            let (nv, bv) = crate::cascade_proofs::peel_validity_masks_spec(u_valid, axis_len as nat, tail_len as nat);
                            saved_slot == Some(u_valid)
                            && pushed_opt == Some(LayerSpec { start_axis: p, vals: Seq::new(cur_total, |_i: int| 0i64), valid: bv })
                            && next_u_valid == Some(nv)
                        })
                    } else {
                        saved_slot.is_none()
                        && pushed_opt == Some(LayerSpec { start_axis: p, vals: Seq::new(cur_total, |_i: int| 0i64), valid: u_valid })
                        && next_u_valid.is_none()
                    }
                }
            }
        }),
    ensures
        decode_one_pass_header_rev0_spec(bb, pos, eff_shape, p, cur_u_valid, had_diff_before)
            == Some((hdr, saved_slot, pushed_opt, next_u_valid, pos + cw.len())),
{
    let m = eff_shape.len();
    let axis_len = hdr.axis_len;
    let can_channel = (p + 1 == m) && axis_len <= MAX_CHANNEL_SLICES_REV0 && had_diff_before;
    let is_ch = matches!(hdr.body, Rev0BodyPassSpec::Channel(_));
    let ch_seq: Seq<nat> = if can_channel { seq![if is_ch { 1nat } else { 0nat }] } else { Seq::empty() };
    let delta_seq: Seq<nat> = if hdr.has_undiff { seq![if hdr.use_delta { 1nat } else { 0nat }] } else { Seq::empty() };
    let body_seq: Seq<nat> = if had_diff_before {
        match hdr.body {
            Rev0BodyPassSpec::Channel(refs) => channel_refs_bits_rev0(refs, axis_len),
            Rev0BodyPassSpec::Homogeneous(c) => lossless_ar2_q4_bits(c),
            Rev0BodyPassSpec::Identity => lossless_ar2_q4_bits(Ar2Coefs { c1: 0, c2: 0 }),
        }
    } else {
        Seq::empty()
    };
    let uc_seq: Seq<nat> = if hdr.has_undiff { lossless_ar2_q4_bits(hdr.undiff_coefs) } else { Seq::empty() };
    let len_ch: int = ch_seq.len() as int;
    let len_delta: int = delta_seq.len() as int;
    let len_body: int = body_seq.len() as int;
    let len_uc: int = uc_seq.len() as int;
    let p1 = pos + len_ch;
    let p2 = p1 + len_delta;
    let p3 = p2 + len_body;
    if can_channel {
        assert(cw[0] == if is_ch { 1nat } else { 0nat });
        assert(bb[pos] == bb.subrange(pos, pos + cw.len())[0]);
    }
    if hdr.has_undiff {
        assert(cw[len_ch] == if hdr.use_delta { 1nat } else { 0nat });
        assert(bb[p1] == bb.subrange(pos, pos + cw.len())[len_ch]);
    }
    assert(had_diff_before ==> match hdr.body {
        Rev0BodyPassSpec::Identity => decode_lossless_ar2_q4_spec(bb, p2) == Some((Ar2Coefs { c1: 0, c2: 0 }, p3)),
        Rev0BodyPassSpec::Homogeneous(c) => (c.c1 != 0 || c.c2 != 0) && decode_lossless_ar2_q4_spec(bb, p2) == Some((c, p3)),
        Rev0BodyPassSpec::Channel(refs) => can_channel && decode_channel_refs_rev0_spec(bb, p2, axis_len) == Some((refs, p3)),
    }) by {
        if had_diff_before {
            lemma_subrange_slice_eq(bb, cw, pos, len_ch + len_delta, len_ch + len_delta + len_body);
            assert(cw.subrange(len_ch + len_delta, len_ch + len_delta + len_body) =~= body_seq);
            match hdr.body {
                Rev0BodyPassSpec::Channel(refs) => {
                    let has_non_adj = exists|k: int| 0 <= k < refs.len() && refs[k].1 != 0 && refs[k].0 < (k as usize);
                    reveal(decode_channel_refs_rev0_spec);
                    if axis_len >= 3 {
                        assert(body_seq[0] == if has_non_adj { 1nat } else { 0nat });
                        assert(bb[p2] == bb.subrange(p2, p2 + body_seq.len())[0]);
                        let rest = channel_refs_loop_bits_rev0(refs, has_non_adj, 1, axis_len);
                        lemma_subrange_slice_eq(bb, body_seq, p2, 1, body_seq.len() as int);
                        assert(body_seq.subrange(1, body_seq.len() as int) =~= rest);
                        lemma_channel_refs_loop_prefix_roundtrip(bb, p2 + 1, refs, has_non_adj, 1, axis_len, Seq::empty());
                    } else {
                        assert(!has_non_adj) by {
                            if has_non_adj {
                                let k0 = choose|k: int| 0 <= k < refs.len() && refs[k].1 != 0 && refs[k].0 < (k as usize);
                                assert(k0 == 0);
                            }
                        };
                        lemma_channel_refs_loop_prefix_roundtrip(bb, p2, refs, false, 1, axis_len, Seq::empty());
                    }
                }
                Rev0BodyPassSpec::Homogeneous(c) => {
                    lemma_lossless_ar2_q4_prefix_roundtrip(bb, p2, c);
                }
                Rev0BodyPassSpec::Identity => {
                    lemma_lossless_ar2_q4_prefix_roundtrip(bb, p2, Ar2Coefs { c1: 0, c2: 0 });
                }
            }
        }
    };
    assert(hdr.has_undiff ==> decode_lossless_ar2_q4_spec(bb, p3) == Some((hdr.undiff_coefs, p3 + len_uc))) by {
        if hdr.has_undiff {
            lemma_subrange_slice_eq(bb, cw, pos, len_ch + len_delta + len_body, cw.len() as int);
            assert(cw.subrange(len_ch + len_delta + len_body, cw.len() as int) =~= uc_seq);
            lemma_lossless_ar2_q4_prefix_roundtrip(bb, p3, hdr.undiff_coefs);
        }
    };
    lemma_one_pass_header_rev0_cw_decode(
        bb, pos, cw, len_ch, len_delta, len_body, len_uc,
        hdr, eff_shape, p, had_diff_before,
        cur_u_valid, saved_slot, pushed_opt, next_u_valid,
    );
}

proof fn lemma_peel_preserves_zero_corner(
    vals: Seq<i64>,
    valid: Seq<bool>,
    axis_len: nat,
    tail_len: nat,
    coefs: Ar2Coefs,
    eff_width: u32,
    short_gap_kalman: bool,
)
    requires
        axis_len >= 2,
        tail_len >= 1,
        vals.len() == axis_len * tail_len,
        valid.len() == axis_len * tail_len,
        valid[0],
        vals[0] == 0i64,
    ensures
        ({
            let (nu_vals, nu_valid, _, _) = crate::cascade_proofs::peel_rev0_layer_forward_spec(
                vals, valid, axis_len, tail_len, coefs, eff_width, short_gap_kalman,
            );
            nu_valid.len() == tail_len && nu_vals.len() == tail_len
                && nu_valid[0] && nu_vals[0] == 0i64
        }),
{
    reveal(crate::cascade_proofs::peel_rev0_layer_forward_spec);
    assert(axis_len * tail_len >= 1) by (nonlinear_arith)
        requires axis_len >= 2, tail_len >= 1;
    let fv0 = crate::cascade_proofs::extract_fiber_bool(valid, 0, axis_len, tail_len as int, 0);
    assert(fv0[0] == valid[0 * (tail_len as int) + 0]);
    assert(0 * (tail_len as int) + 0 == 0);
    assert(fv0[0]);
    assert(crate::cascade_proofs::first_valid_from(fv0, 0) == Some(0int));
    let (nu_vals, nu_valid, _, _) = crate::cascade_proofs::peel_rev0_layer_forward_spec(
        vals, valid, axis_len, tail_len, coefs, eff_width, short_gap_kalman,
    );
    assert(nu_valid[0] == crate::cascade_proofs::first_valid_from(fv0, 0).is_some());
    assert(nu_vals[0] == vals[0 * (tail_len as int) + 0]);
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
proof fn lemma_step_hdr_loop_inv(
    bb: Seq<nat>,
    pos: int,
    pre_hdr_cw: Seq<nat>,
    step_cw: Seq<nat>,
    hdr_cw: Seq<nat>,
    hspec: Rev0PassHeaderSpec,
    eff_shape: Seq<usize>,
    p: usize,
    had_diff_before: bool,
    init_valid_seq: Seq<bool>,
    pre_uv: Option<Seq<bool>>,
    next_uv: Option<Seq<bool>>,
    saved_slot: Option<Seq<bool>>,
    pushed_empty: Option<LayerSpec>,
    pre_headers_spec: Seq<Rev0PassHeaderSpec>,
    headers_spec: Seq<Rev0PassHeaderSpec>,
    pre_saved_spec: Seq<Option<Seq<bool>>>,
    saved_spec: Seq<Option<Seq<bool>>>,
    pre_empty: Seq<LayerSpec>,
    next_empty: Seq<LayerSpec>,
)
    requires
        is_bits(bb),
        0 <= pos,
        hdr_cw == pre_hdr_cw + step_cw,
        pos + hdr_cw.len() <= bb.len(),
        bb.subrange(pos, pos + hdr_cw.len()) =~= hdr_cw,
        p < eff_shape.len(),
        headers_spec == pre_headers_spec.push(hspec),
        saved_spec == pre_saved_spec.push(saved_slot),
        had_diff_before == (pre_empty.len() > 0),
        next_empty =~= match pushed_empty { Some(l) => pre_empty.push(l), None => pre_empty },
        decode_pass_headers_loop_rev0_spec(
            bb, pos, eff_shape, Some(init_valid_seq), Seq::empty(), Seq::empty(), Seq::empty(), 0,
        ) == decode_pass_headers_loop_rev0_spec(
            bb, pos + pre_hdr_cw.len(), eff_shape, pre_uv,
            pre_headers_spec, pre_saved_spec, pre_empty, p as int,
        ),
        decode_one_pass_header_rev0_spec(
            bb, pos + pre_hdr_cw.len(), eff_shape, p, pre_uv, had_diff_before,
        ) == Some((hspec, saved_slot, pushed_empty, next_uv, pos + hdr_cw.len())),
    ensures
        decode_pass_headers_loop_rev0_spec(
            bb, pos, eff_shape, Some(init_valid_seq), Seq::empty(), Seq::empty(), Seq::empty(), 0,
        ) == decode_pass_headers_loop_rev0_spec(
            bb, pos + hdr_cw.len(), eff_shape, next_uv,
            headers_spec, saved_spec, next_empty, (p + 1) as int,
        ),
{
    reveal_with_fuel(decode_pass_headers_loop_rev0_spec, 1);
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
proof fn lemma_step_cascade_inv(
    hspec: Rev0PassHeaderSpec,
    saved_slot: Option<Seq<bool>>,
    pre_headers_spec: Seq<Rev0PassHeaderSpec>,
    headers_spec: Seq<Rev0PassHeaderSpec>,
    pre_saved_spec: Seq<Option<Seq<bool>>>,
    saved_spec: Seq<Option<Seq<bool>>>,
    pre_u_spec: Option<LayerSpec>,
    pre_d_spec: Seq<LayerSpec>,
    cur_u_spec: Option<LayerSpec>,
    cur_d_spec: Seq<LayerSpec>,
    u_dec: Option<LayerSpec>,
    d_dec: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    p: usize,
    eff_width: u32,
    short_gap_kalman: bool,
    init_vals_seq: Seq<i64>,
    init_valid_seq: Seq<bool>,
)
    requires
        p < eff_shape.len(),
        1 <= eff_width <= 64,
        hspec.axis_len == eff_shape[p as int],
        hspec.axis_len > 1,
        hspec.undiff_coefs.is_valid_q4(),
        pre_headers_spec.len() == p,
        headers_spec == pre_headers_spec.push(hspec),
        pre_saved_spec.len() == p,
        saved_spec == pre_saved_spec.push(saved_slot),
        opt_layer_eq_on_valid(cur_u_spec, u_dec),
        layers_eq_on_valid(cur_d_spec, d_dec),
        forall|k: int| #![trigger cur_d_spec[k]] 0 <= k < cur_d_spec.len() ==> ({
            let lshape = eff_shape.subrange(cur_d_spec[k].start_axis as int, eff_shape.len() as int);
            cur_d_spec[k].start_axis <= p
            && cur_d_spec[k].vals.len() == cur_d_spec[k].valid.len()
            && cur_d_spec[k].vals.len() as nat == crate::dtype::shape_prod_spec(lshape, lshape.len() as int)
        }),
        match hspec.body {
            Rev0BodyPassSpec::Identity => true,
            Rev0BodyPassSpec::Homogeneous(c) => c.is_valid_q4(),
            Rev0BodyPassSpec::Channel(refs) =>
                p + 1 == eff_shape.len()
                && hspec.axis_len >= 2
                && channel_refs_wf_rev0_spec(refs, hspec.axis_len),
        },
        (hspec.has_undiff && hspec.use_delta) ==> ({
            let tail_slice = eff_shape.subrange((p + 1) as int, eff_shape.len() as int);
            let tail_len = crate::dtype::shape_prod_spec(tail_slice, tail_slice.len() as int);
            let last_idx = (cur_d_spec.len() - 1) as int;
            cur_d_spec.len() > 0 && saved_slot.is_some() && cur_u_spec.is_some()
                && (cur_u_spec.unwrap().valid, cur_d_spec[last_idx].valid)
                    == crate::cascade_proofs::peel_validity_masks_spec(saved_slot.unwrap(), hspec.axis_len as nat, tail_len)
        }),
        invert_one_pass_rev0_spec(hspec, saved_slot, cur_u_spec, cur_d_spec, eff_shape, p, eff_width, short_gap_kalman).is_some(),
        ({
            let (iu_cur, id_cur) = invert_one_pass_rev0_spec(hspec, saved_slot, cur_u_spec, cur_d_spec, eff_shape, p, eff_width, short_gap_kalman).unwrap();
            opt_layer_eq_on_valid(pre_u_spec, iu_cur) && layers_eq_on_valid(pre_d_spec, id_cur)
        }),
        forall|u_p: Option<LayerSpec>, d_p: Seq<LayerSpec>|
            opt_layer_eq_on_valid(pre_u_spec, u_p) && layers_eq_on_valid(pre_d_spec, d_p)
            ==> match #[trigger] invert_cascade_from_rev0_spec(
                pre_headers_spec, pre_saved_spec, u_p, d_p, eff_shape, eff_width, short_gap_kalman, p as int,
            ) {
                Some((Some(u_fin), rem_d)) =>
                    rem_d.len() == 0
                    && u_fin.vals.len() == init_valid_seq.len()
                    && eq_on_valid(u_fin.vals, init_vals_seq, init_valid_seq),
                _ => false,
            },
    ensures
        match invert_cascade_from_rev0_spec(
            headers_spec, saved_spec, u_dec, d_dec, eff_shape, eff_width, short_gap_kalman, (p + 1) as int,
        ) {
            Some((Some(u_fin), rem_d)) =>
                rem_d.len() == 0
                && u_fin.vals.len() == init_valid_seq.len()
                && eq_on_valid(u_fin.vals, init_vals_seq, init_valid_seq),
            _ => false,
        },
{
    reveal_with_fuel(invert_cascade_from_rev0_spec, 1);
    lemma_invert_one_pass_rev0_ext_valid(
        hspec, saved_slot, cur_u_spec, cur_d_spec, u_dec, d_dec,
        eff_shape, p, eff_width, short_gap_kalman,
    );
    let (iu_cur, id_cur) = invert_one_pass_rev0_spec(
        hspec, saved_slot, cur_u_spec, cur_d_spec, eff_shape, p, eff_width, short_gap_kalman,
    ).unwrap();
    let (iu_dec, id_dec) = invert_one_pass_rev0_spec(
        hspec, saved_slot, u_dec, d_dec, eff_shape, p, eff_width, short_gap_kalman,
    ).unwrap();
    lemma_opt_layer_eq_trans(pre_u_spec, iu_cur, iu_dec);
    lemma_layers_eq_trans(pre_d_spec, id_cur, id_dec);
    lemma_invert_cascade_prefix_agree(
        pre_headers_spec, headers_spec, pre_saved_spec, saved_spec,
        iu_dec, id_dec, eff_shape, eff_width, short_gap_kalman, p as int,
    );
}

#[cfg_attr(verus_only, verifier::rlimit(80))]
proof fn lemma_forward_pass_inverts_to_prev(
    hdr: Rev0PassHeaderSpec,
    saved_slot: Option<Seq<bool>>,
    pre_u: Option<LayerSpec>,
    pre_d: Seq<LayerSpec>,
    cur_u: Option<LayerSpec>,
    cur_d: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    p: usize,
    eff_width: u32,
    short_gap_kalman: bool,
)
    requires
        p < eff_shape.len(),
        1 <= eff_width <= 64,
        hdr.axis_len == eff_shape[p as int],
        hdr.axis_len > 1,
        hdr.has_undiff == pre_u.is_some(),
        hdr.undiff_coefs.is_valid_q4(),
        forall|d: int| 0 <= d < eff_shape.len() ==> eff_shape[d] >= 1,
        ({
            let tail_slice = eff_shape.subrange((p + 1) as int, eff_shape.len() as int);
            let tail_prod = crate::dtype::shape_prod_spec(tail_slice, tail_slice.len() as int);
            let tail_len = tail_prod as usize;
            &&& tail_prod <= usize::MAX as nat
            &&& tail_len >= 1
            &&& match pre_u {
                None => cur_u.is_none() && saved_slot.is_none() && cur_d.len() == pre_d.len(),
                Some(pu) => {
                    let cur_total = (hdr.axis_len as nat) * (tail_len as nat);
                    &&& cur_total <= usize::MAX as nat
                    &&& pu.start_axis == p
                    &&& pu.vals.len() == cur_total
                    &&& pu.valid.len() == cur_total
                    &&& (forall|i: int| 0 <= i < pu.vals.len() && pu.valid[i] ==> in_signed_width(pu.vals[i], eff_width))
                    &&& cur_d.len() == pre_d.len() + 1
                    &&& if hdr.use_delta {
                        saved_slot == Some(pu.valid)
                        && cur_u.is_some()
                        && ({
                            let nu = cur_u.unwrap();
                            let bp = cur_d[pre_d.len() as int];
                            let (nv, bv) = crate::cascade_proofs::peel_validity_masks_spec(pu.valid, hdr.axis_len as nat, tail_len as nat);
                            nu.start_axis == p + 1
                            && nu.valid == nv
                            && bp.start_axis == p
                            && bp.valid == bv
                            && (nu.vals, nu.valid, bp.vals, bp.valid) == crate::cascade_proofs::peel_rev0_layer_forward_spec(
                                pu.vals, pu.valid, hdr.axis_len as nat, tail_len as nat, hdr.undiff_coefs, eff_width, short_gap_kalman,
                            )
                        })
                    } else {
                        saved_slot.is_none()
                        && cur_u.is_none()
                        && ({
                            let bp = cur_d[pre_d.len() as int];
                            bp.start_axis == p
                            && bp.valid == pu.valid
                            && bp.vals == crate::cascade_proofs::ar2_rev0_layer_exec_forward_spec(
                                pu.vals, pu.valid, eff_shape, p as int, hdr.undiff_coefs, eff_width, short_gap_kalman,
                            )
                        })
                    }
                }
            }
            &&& forall|k: int| 0 <= k < pre_d.len() ==> ({
                let ol = #[trigger] pre_d[k];
                let nl = cur_d[k];
                let lshape = eff_shape.subrange(ol.start_axis as int, eff_shape.len() as int);
                ol.start_axis < p
                && ol.vals.len() == ol.valid.len()
                && ol.vals.len() as nat == crate::dtype::shape_prod_spec(lshape, lshape.len() as int)
                && (forall|i: int| 0 <= i < ol.vals.len() && ol.valid[i] ==> in_signed_width(ol.vals[i], eff_width))
                && nl.start_axis == ol.start_axis
                && nl.valid == ol.valid
                && match hdr.body {
                    Rev0BodyPassSpec::Identity => nl.vals == ol.vals,
                    Rev0BodyPassSpec::Homogeneous(c) =>
                        c.is_valid_q4()
                        && nl.vals == crate::cascade_proofs::ar2_rev0_layer_exec_forward_spec(
                            ol.vals, ol.valid, eff_shape, p as int, c, eff_width, short_gap_kalman,
                        ),
                    Rev0BodyPassSpec::Channel(refs) =>
                        p + 1 == eff_shape.len()
                        && channel_refs_wf_rev0_spec(refs, hdr.axis_len)
                        && nl.vals == crate::cascade_proofs::channel_refs_layer_forward_spec(
                            ol.vals, ol.valid, hdr.axis_len as nat, refs, eff_width,
                        ),
                }
            })
        }),
    ensures
        invert_one_pass_rev0_spec(hdr, saved_slot, cur_u, cur_d, eff_shape, p, eff_width, short_gap_kalman).is_some(),
        ({
            let (ou, od) = invert_one_pass_rev0_spec(hdr, saved_slot, cur_u, cur_d, eff_shape, p, eff_width, short_gap_kalman).unwrap();
            opt_layer_eq_on_valid(pre_u, ou) && layers_eq_on_valid(pre_d, od)
        }),
{
    reveal(eq_on_valid);
    let tail_slice = eff_shape.subrange((p + 1) as int, eff_shape.len() as int);
    let tail_len = crate::dtype::shape_prod_spec(tail_slice, tail_slice.len() as int) as usize;
    let rem = if hdr.has_undiff {
        cur_d.subrange(0, pre_d.len() as int)
    } else {
        cur_d
    };
    if let Some(pu) = pre_u {
        let bp = cur_d[pre_d.len() as int];
        if hdr.use_delta {
            let nu = cur_u.unwrap();
            lemma_peel_rev0_layer_roundtrip(
                pu.vals, pu.valid, hdr.axis_len as nat, tail_len as nat, hdr.undiff_coefs, eff_width, short_gap_kalman,
            );
        } else {
            lemma_ar2_rev0_exec_roundtrip(
                pu.vals, pu.valid, eff_shape, p as int, hdr.undiff_coefs, eff_width, short_gap_kalman,
            );
        }
    }
    match hdr.body {
        Rev0BodyPassSpec::Identity => {
            assert forall|k: int| 0 <= k < pre_d.len() implies (
                pre_d[k].start_axis == rem[k].start_axis
                && pre_d[k].valid == rem[k].valid
                && eq_on_valid(pre_d[k].vals, rem[k].vals, pre_d[k].valid)
            ) by {
                lemma_eq_on_valid_refl(pre_d[k].vals, pre_d[k].valid);
            };
        }
        Rev0BodyPassSpec::Homogeneous(c) => {
            let od = map_ar2_rev0_inv_layers_spec(rem, eff_shape, p as int, c, eff_width, short_gap_kalman);
            assert forall|k: int| #![trigger pre_d[k]] #![trigger od[k]] 0 <= k < pre_d.len() implies (
                pre_d[k].start_axis == od[k].start_axis
                && pre_d[k].valid == od[k].valid
                && eq_on_valid(pre_d[k].vals, od[k].vals, pre_d[k].valid)
            ) by {
                lemma_ar2_rev0_exec_roundtrip(
                    pre_d[k].vals, pre_d[k].valid, eff_shape, p as int, c, eff_width, short_gap_kalman,
                );
            };
        }
        Rev0BodyPassSpec::Channel(refs) => {
            let od = map_channel_refs_inv_layers_spec(rem, hdr.axis_len as nat, refs, eff_width);
            assert forall|k: int| #![trigger pre_d[k]] #![trigger od[k]] 0 <= k < pre_d.len() implies (
                pre_d[k].start_axis == od[k].start_axis
                && pre_d[k].valid == od[k].valid
                && eq_on_valid(pre_d[k].vals, od[k].vals, pre_d[k].valid)
            ) by {
                let lshape = eff_shape.subrange(pre_d[k].start_axis as int, eff_shape.len() as int);
                crate::order::lemma_shape_prod_eq_suffix_prod(lshape);
                lemma_suffix_prod_div_last_rev0(lshape);
                lemma_channel_refs_layer_roundtrip(
                    pre_d[k].vals, pre_d[k].valid, hdr.axis_len as nat, refs, eff_width,
                );
            };
        }
    }
}

} // verus!
