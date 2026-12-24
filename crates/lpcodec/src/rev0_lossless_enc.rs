//! Constructively verified single-pass `"LPCodec2"` Revision-0 lossless LP cascade & sub-chunk
//! encoder (`0` `unsafe`, `0` `assume`, `0` `admit`, `0` FPU), proved directly against
//! `decode_lp_cascade_rev0_spec` without post-hoc chunk decoding.

use vstd::prelude::*;

use crate::bitstream::BitWriter;
#[cfg(verus_only)]
use crate::bitstream::{
    align_zero_padded_spec, bits_of, bytes_bits, finish_exact_spec, is_bits, lemma_bits_of,
    lemma_bytes_bits, lemma_bytes_bits_concat, lemma_finish_bits_exact, lemma_wbits_bits_of,
    lemma_wbits_prefix, lemma_wbits_subrange, wbits, zeros_seq,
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
use crate::decoder::{Layer, SliceKMode, parse_chunk_directory};
#[cfg(verus_only)]
use crate::decoder::{
    ChunkHeaderSpec, decode_all_subchunks_spec, global_elem_from_tiles_spec,
    global_elems_seq_spec, grid_tile_count_spec, parse_chunk_header_spec, seq_usize_prefix_sum,
    spec_decode_array, spec_decode_plan_tile,
};
use crate::dtype::{Dtype, NodataValue};
#[cfg(verus_only)]
use crate::dtype::{le_bytes_to_u64_spec, shape_prod_spec};
use crate::error::LpcodecError;
use crate::float_map::{FloatTransformMeta, exp_bits, mantissa_bits};
#[cfg(verus_only)]
use crate::float_map::{
    exp_bits_spec, float_inverse_at_spec, lemma_tz_squeeze_elem_roundtrip, mantissa_bits_spec,
};
use crate::layer_entropy::{LayerEntropyChoice, write_layer_residuals};
#[cfg(verus_only)]
use crate::layer_entropy::{layer_cw_ok, lemma_k_hdr_bits_covers, lemma_layer_cw_decode};
use crate::mask::encode_mask;
#[cfg(verus_only)]
use crate::mask::{decode_mask_spec, mask_cw_ok};
use crate::nd::{EncodeConfig, EncodeStats};
use crate::predictor::Ar2Coefs;
use crate::rev0_decoder::parse_ready_header_rev0;
use crate::rev0_lp_cascade::{
    MAX_CHANNEL_SLICES_REV0, Rev0BodyPass, Rev0PassHeader, channel_ref_idx_bits_rev0,
    checked_shape_product_rev0, tz_hdr_bits_rev0,
};
#[cfg(verus_only)]
use crate::rev0_lp_cascade::{
    LayerSpec, Rev0BodyPassSpec, Rev0PassHeaderSpec, channel_ref_idx_bits_rev0_spec,
    channel_refs_wf_rev0_spec, decode_channel_refs_loop_rev0_spec, decode_channel_refs_rev0_spec,
    decode_corner_rev0_spec, decode_float_transform_meta_rev0_spec, decode_layers_loop_spec,
    decode_lp_cascade_rev0_spec, decode_one_pass_header_rev0_spec,
    decode_pass_headers_loop_rev0_spec, invert_cascade_from_rev0_spec,
    invert_int_gcd_scale_rev0_spec, invert_one_pass_rev0_spec, map_ar2_rev0_inv_layers_spec,
    map_channel_refs_inv_layers_spec, reverse_layer_specs, tz_hdr_bits_rev0_spec,
};
use crate::rev0_prim::{DirWidth, Rev0Dtype, int_raw_to_signed_rev0, write_lossless_ar2_q4};
#[cfg(verus_only)]
use crate::rev0_prim::{
    decode_lossless_ar2_q4_spec, int_raw_to_signed_rev0_spec, int_signed_to_raw_rev0_spec,
    lemma_lossless_ar2_q4_prefix_roundtrip, lossless_ar2_q4_bits, packed_byte_len_spec,
    packed_padding_zero_spec, read_packed_elem_spec,
};
use crate::rev0_subchunk::{
    Rev0ScMode, Rev0TileHdr, decode_one_subchunk_rev0, default_nodata_bits_rev0,
    permute_tile_u64_rev0, read_sc_mode_rev0,
};
#[cfg(verus_only)]
use crate::rev0_subchunk::{
    Rev0TileHdrSpec, assemble_constant_loop_spec, assemble_lossless_float_loop_spec,
    decode_all_nodata_subchunk_rev0_spec, decode_constant_subchunk_rev0_spec, decode_lossless_float_hdr_rev0_spec,
    decode_lossless_int_gcd_rev0_spec, decode_lossless_lp_subchunk_rev0_spec,
    decode_raw_packed_slice_rev0_spec, decode_sc_mode_rev0_spec, default_nodata_bits_rev0_spec,
    elem_post_clamp_rev0_spec, fg_subset_cont_loop_spec, float_inverse_seq_rev0_spec,
    has_any_some_loop_spec, spec_decode_dir_tile_rev0, spec_decode_one_subchunk_rev0,
    unpermute_tile_u64_rev0_spec,
};
#[cfg(verus_only)]
use crate::order::effective_shape_from_seqs_spec;
use crate::subexp::{k_header_bits, sign_extend, write_signed_subexp, write_unsigned_subexp};
#[cfg(verus_only)]
use crate::subexp::{
    decode_signed_subexp_spec, decode_unsigned_subexp_spec, in_signed_width, k_header_bits_spec,
    lemma_signed_subexp_prefix_roundtrip, lemma_unsigned_subexp_prefix_roundtrip, sign_extend_spec,
    signed_subexp_bits, unsigned_subexp_bits,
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

/// Sanitize a candidate `Ar2Coefs` strictly into `coefs.is_valid_q4()`.
#[inline]
pub(crate) fn sanitize_lossless_ar2_q4_exec(c: Ar2Coefs) -> (out: Ar2Coefs)
    ensures
        out.is_valid_q4(),
{
    if (c.c1 == 16 && c.c2 == 0)
        || (c.c2 >= -15 && c.c2 <= 15
            && c.c1 >= -(15 - c.c2) && c.c1 <= (15 - c.c2))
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
#[cfg_attr(verus_only, verifier::rlimit(60))]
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

// =========================================================================
// Stage 4B: Chunk-level Ghost Scatter Proof & Sub-Chunk Mode Writers
// =========================================================================

pub(crate) open spec fn tile_decodes_ok_spec(
    encoded: Seq<u8>,
    hdr: ChunkHeaderSpec,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    tile_raws: Seq<Seq<u64>>,
    t: int,
) -> bool {
    let sc_off: int = (hdr.data_offset as int) + (seq_usize_prefix_sum(hdr.sc_lens, t) as int);
    let sc_len: int = hdr.sc_lens[t] as int;
    let clipped = crate::tile_proof::grid_tile_clipped_spec(
        hdr.shape, grid, clamped_sc, t as nat,
    );
    sc_off + sc_len <= encoded.len()
        && spec_decode_plan_tile(
            hdr, t as usize, clipped, encoded.subrange(sc_off, sc_off + sc_len),
        ) == Some(tile_raws[t])
}

proof fn lemma_decode_all_subchunks_from_tiles(
    encoded: Seq<u8>,
    hdr: ChunkHeaderSpec,
    grid: Seq<usize>,
    clamped_sc: Seq<usize>,
    tile_raws: Seq<Seq<u64>>,
    si: int,
)
    requires
        0 <= si <= hdr.sc_lens.len(),
        tile_raws.len() == hdr.sc_lens.len(),
        hdr.sc_lens.len() <= usize::MAX as nat,
        forall|t: int| 0 <= t < hdr.sc_lens.len() ==>
            #[trigger] tile_decodes_ok_spec(encoded, hdr, grid, clamped_sc, tile_raws, t),
    ensures
        decode_all_subchunks_spec(
            encoded, hdr, grid, clamped_sc, tile_raws.subrange(0, si), si,
        ) == Some(tile_raws),
    decreases hdr.sc_lens.len() - si,
{
    reveal_with_fuel(decode_all_subchunks_spec, 1);
    if si >= hdr.sc_lens.len() {
        assert(tile_raws.subrange(0, si) =~= tile_raws);
    } else {
        assert(tile_decodes_ok_spec(encoded, hdr, grid, clamped_sc, tile_raws, si));
        assert(tile_raws.subrange(0, si).push(tile_raws[si]) =~= tile_raws.subrange(0, si + 1));
        lemma_decode_all_subchunks_from_tiles(encoded, hdr, grid, clamped_sc, tile_raws, si + 1);
    }
}

/// Zero-runtime-cost ghost proof connecting constructively encoded tiles to `spec_decode_array`.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(120))]
pub(crate) proof fn lemma_constructive_chunk_decodes_to_input(
    encoded: Seq<u8>,
    data: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    num_elems: usize,
    hdr: ChunkHeaderSpec,
    tile_raws: Seq<Seq<u64>>,
)
    requires
        parse_chunk_header_spec(encoded, num_elems) == Some(hdr),
        hdr.dtype == dtype,
        hdr.shape == shape,
        hdr.num_elems == num_elems,
        num_elems > 0,
        shape.len() <= 15,
        hdr.sc_shape.len() == shape.len(),
        (num_elems as nat) == shape_prod_spec(shape, shape.len() as int),
        (num_elems as nat) * (dtype.byte_width_spec() as nat) == data.len(),
        (num_elems as nat) * (dtype.byte_width_spec() as nat) <= isize::MAX as nat,
        forall|d: int| 0 <= d < shape.len() ==> shape[d] >= 1 && hdr.sc_shape[d] >= 1,
        tile_raws.len() == hdr.sc_lens.len(),
        hdr.sc_lens.len() == crate::order::shape_suffix_prod(
            crate::tile_proof::grid_dims_spec(shape, hdr.sc_shape),
            0,
        ),
        hdr.sc_lens.len() <= usize::MAX as nat,
        ({
            let grid = crate::tile_proof::grid_dims_spec(shape, hdr.sc_shape);
            let clamped_sc = crate::tile_proof::clamped_sc_spec(shape, hdr.sc_shape);
            let bw = dtype.byte_width_spec() as int;
            forall|t: int| 0 <= t < hdr.sc_lens.len() ==> (
                #[trigger] tile_decodes_ok_spec(encoded, hdr, grid, clamped_sc, tile_raws, t)
                && ({
                    let origin = crate::tile_proof::grid_tile_origin_spec(grid, clamped_sc, t as nat);
                    let clipped = crate::tile_proof::grid_tile_clipped_spec(shape, grid, clamped_sc, t as nat);
                    tile_raws[t].len() as nat == shape_prod_spec(clipped, clipped.len() as int)
                    && (forall|k: int| 0 <= k < tile_raws[t].len() ==>
                        #[trigger] tile_raws[t][k] == le_bytes_to_u64_spec(
                            data,
                            dtype,
                            (crate::tile_proof::tile_global_idx(shape, origin, clipped, k as nat) as int) * bw,
                        ))
                })
            )
        }),
    ensures
        spec_decode_array(encoded, num_elems) == Some((dtype, shape, data)),
        forall|max_elems: usize|
            #![trigger spec_decode_array(encoded, max_elems)]
            max_elems >= num_elems ==>
                spec_decode_array(encoded, max_elems) == Some((dtype, shape, data)),
{
    let grid = crate::tile_proof::grid_dims_spec(shape, hdr.sc_shape);
    let clamped_sc = crate::tile_proof::clamped_sc_spec(shape, hdr.sc_shape);
    let bw = dtype.byte_width_spec() as int;
    assert(tile_raws.subrange(0, 0) =~= Seq::<Seq<u64>>::empty());
    lemma_decode_all_subchunks_from_tiles(encoded, hdr, grid, clamped_sc, tile_raws, 0);
    let elems = global_elems_seq_spec(tile_raws, shape, grid, clamped_sc, num_elems);
    crate::order::lemma_shape_prod_eq_suffix_prod(shape);
    assert forall|d: int| #![trigger shape[d]] 0 <= d < shape.len() implies (
        shape[d] >= 1
        && 1 <= clamped_sc[d] <= shape[d]
        && grid[d] >= 1
        && grid[d] as nat == ((shape[d] - 1) as nat) / (clamped_sc[d] as nat) + 1
        && grid[d] as nat == crate::tile_proof::nat_div((shape[d] - 1) as nat, clamped_sc[d] as nat) + 1
        && ((grid[d] - 1) as nat) * (clamped_sc[d] as nat) < (shape[d] as nat)
    ) by {
        reveal(crate::tile_proof::nat_div);
        let f = shape[d] as nat;
        let c = clamped_sc[d] as nat;
        let fm1: nat = (f - 1) as nat;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(fm1 as int, c as int);
        assert((fm1 / c) * c <= fm1);
    };
    assert forall|g: nat| g < elems.len() implies
        #[trigger] le_bytes_to_u64_spec(data, dtype, (g as int) * bw)
            == (elems[g as int] & dtype.width_mask_spec())
    by {
        reveal(global_elem_from_tiles_spec);
        assert(g < crate::order::shape_suffix_prod(shape, 0));
        let tid = crate::tile_proof::elem_tile_id_spec(shape, grid, clamped_sc, g);
        crate::tile_proof::lemma_elem_tile_id_bound(shape, grid, clamped_sc, g);
        let orig = crate::tile_proof::grid_tile_origin_spec(grid, clamped_sc, tid);
        let clip = crate::tile_proof::grid_tile_clipped_spec(shape, grid, clamped_sc, tid);
        crate::tile_proof::lemma_elem_in_tile_iff_id_eq(shape, grid, clamped_sc, g, tid);
        assert forall|d: int| 0 <= d < shape.len() implies #[trigger] clip[d] >= 1
            && (orig[d] as nat) + (clip[d] as nat) <= (shape[d] as nat)
        by {
            let tc_d = crate::order::coord_at(tid, grid, d);
            assert(tc_d < grid[d] as nat) by {
                crate::order::lemma_suffix_prod_pos(grid, d + 1);
                vstd::arithmetic::div_mod::lemma_mod_bound((tid / crate::order::shape_suffix_prod(grid, d + 1)) as int, grid[d] as int);
            };
            assert(tc_d * (clamped_sc[d] as nat) <= ((grid[d] - 1) as nat) * (clamped_sc[d] as nat))
                by (nonlinear_arith)
                requires tc_d <= (grid[d] - 1) as nat;
        };
        crate::tile_proof::lemma_tile_local_global_bijection(shape, orig, clip, g);
        let k = crate::tile_proof::tile_local_idx_spec(shape, orig, clip, g);
        crate::order::lemma_shape_prod_eq_suffix_prod(clip);
        assert(0 <= tid < hdr.sc_lens.len());
        assert(tile_decodes_ok_spec(encoded, hdr, grid, clamped_sc, tile_raws, tid as int));
        assert(0 <= k < tile_raws[tid as int].len());
        assert(crate::tile_proof::tile_global_idx(shape, orig, clip, k) == g);
        let sc_off: int = (hdr.data_offset as int) + (seq_usize_prefix_sum(hdr.sc_lens, tid as int) as int);
        let sc_len: int = hdr.sc_lens[tid as int] as int;
        crate::decoder::lemma_spec_decode_plan_tile_len(
            hdr, tid as usize, clip, encoded.subrange(sc_off, sc_off + sc_len), tile_raws[tid as int],
        );
        assert((tile_raws[tid as int][k as int] & dtype.width_mask_spec()) == tile_raws[tid as int][k as int]);
        assert(elems[g as int] == tile_raws[tid as int][k as int]);
        assert(tile_raws[tid as int][k as int] == le_bytes_to_u64_spec(data, dtype, (g as int) * bw));
    };
    crate::tile_proof::lemma_bytes_eq_u64_elems_pack(data, elems, dtype);
    assert(spec_decode_array(encoded, num_elems) == Some((dtype, shape, data))) by {
        reveal(spec_decode_array);
    };
    assert forall|max_elems: usize|
        #![trigger spec_decode_array(encoded, max_elems)]
        max_elems >= num_elems
    implies spec_decode_array(encoded, max_elems) == Some((dtype, shape, data))
    by {
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(encoded, num_elems, max_elems);
    };
}

/// Spec bit sequence for `Rev0ScMode`.
pub open spec fn sc_mode_bits_rev0(mode: Rev0ScMode, chunk_has_nodata: bool) -> Seq<nat> {
    match mode {
        Rev0ScMode::Lp => seq![0nat],
        Rev0ScMode::Constant => seq![1nat, 0nat],
        Rev0ScMode::AllNodata => seq![1nat, 1nat, 0nat],
        Rev0ScMode::Palette =>
            if chunk_has_nodata { seq![1nat, 1nat, 1nat, 0nat] } else { seq![1nat, 1nat, 0nat] },
        Rev0ScMode::Raw =>
            if chunk_has_nodata { seq![1nat, 1nat, 1nat, 1nat] } else { seq![1nat, 1nat, 1nat] },
    }
}

proof fn lemma_sc_mode_bits_decode(
    bb: Seq<nat>,
    pos: int,
    mode: Rev0ScMode,
    chunk_has_nodata: bool,
)
    requires
        is_bits(bb),
        0 <= pos,
        !(mode == Rev0ScMode::AllNodata && !chunk_has_nodata),
        pos + sc_mode_bits_rev0(mode, chunk_has_nodata).len() <= bb.len(),
        bb.subrange(pos, pos + sc_mode_bits_rev0(mode, chunk_has_nodata).len())
            =~= sc_mode_bits_rev0(mode, chunk_has_nodata),
    ensures
        decode_sc_mode_rev0_spec(bb, pos, chunk_has_nodata)
            == Some((mode, pos + sc_mode_bits_rev0(mode, chunk_has_nodata).len())),
{
    reveal(decode_sc_mode_rev0_spec);
    let cw = sc_mode_bits_rev0(mode, chunk_has_nodata);
    assert(bb[pos] == bb.subrange(pos, pos + cw.len())[0]);
    if cw.len() >= 2 {
        assert(bb[pos + 1] == bb.subrange(pos, pos + cw.len())[1]);
    }
    if cw.len() >= 3 {
        assert(bb[pos + 2] == bb.subrange(pos, pos + cw.len())[2]);
    }
    if cw.len() >= 4 {
        assert(bb[pos + 3] == bb.subrange(pos, pos + cw.len())[3]);
    }
}

fn write_sc_mode_rev0_exec(
    writer: &mut BitWriter,
    mode: Rev0ScMode,
    chunk_has_nodata: bool,
)
    requires
        old(writer).wf(),
        !(mode == Rev0ScMode::AllNodata && !chunk_has_nodata),
    ensures
        final(writer).wf(),
        final(writer).bits() =~= old(writer).bits() + sc_mode_bits_rev0(mode, chunk_has_nodata),
{
    match mode {
        Rev0ScMode::Lp => {
            writer.write_bit(false);
        }
        Rev0ScMode::Constant => {
            writer.write_bit(true);
            writer.write_bit(false);
        }
        Rev0ScMode::AllNodata => {
            writer.write_bit(true);
            writer.write_bit(true);
            writer.write_bit(false);
        }
        Rev0ScMode::Palette => {
            writer.write_bit(true);
            writer.write_bit(true);
            if chunk_has_nodata {
                writer.write_bit(true);
                writer.write_bit(false);
            } else {
                writer.write_bit(false);
            }
        }
        Rev0ScMode::Raw => {
            writer.write_bit(true);
            writer.write_bit(true);
            writer.write_bit(true);
            if chunk_has_nodata {
                writer.write_bit(true);
            }
        }
    }
}

/// Constructively verified `Rev0ScMode::Raw` sub-chunk encoder (infallible for any tile).
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(120))]
pub(crate) fn encode_raw_subchunk_rev0_verified(
    raw_orig: &[u64],
    origin: &[usize],
    clipped: &[usize],
    full_strides: &[usize],
    hdr: &Rev0TileHdr,
    bdt: Dtype,
) -> (out: Vec<u8>)
    requires
        hdr.wf(),
        hdr.dtype == Rev0Dtype::from_base_dtype_spec(bdt),
        raw_orig@.len() as nat == shape_prod_spec(clipped@, clipped@.len() as int),
        raw_orig@.len() <= ((isize::MAX as usize) / 8),
        (raw_orig@.len() as nat) * (bdt.byte_width_spec() as nat) + 1 <= (usize::MAX / 8) as nat,
        forall|i: int| 0 <= i < raw_orig@.len() ==>
            (#[trigger] raw_orig@[i] & bdt.width_mask_spec()) == raw_orig@[i],
        forall|i: int| 0 <= i < raw_orig@.len() ==>
            elem_post_clamp_rev0_spec(
                hdr.dtype, hdr.nodata,
                match hdr.cat_dict { Some(cd) => Some(cd.spec_view()), None => None },
                hdr.valid_range,
                #[trigger] raw_orig@[i],
            ) == raw_orig@[i],
    ensures
        spec_decode_one_subchunk_rev0(
            out@, origin@, clipped@, full_strides@, hdr.spec_view(),
        ) == Some(raw_orig@),
{
    let n = raw_orig.len();
    let bw = bdt.byte_width();
    let w = bdt.bit_width();
    let chunk_has_nd = !matches!(hdr.nodata, NodataValue::None);
    let mut writer = BitWriter::with_capacity_bytes(1 + n * bw);
    write_sc_mode_rev0_exec(&mut writer, Rev0ScMode::Raw, chunk_has_nd);
    let ghost p1_nat = writer.bits().len();
    writer.write_bit(false);
    writer.write_bit(false);
    writer.write_bit(false);
    writer.write_bit(false);
    if !chunk_has_nd {
        writer.write_bit(false);
    }
    let ghost pad_len: nat = if chunk_has_nd { 4nat } else { 5nat };
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == raw_orig@.len(),
            bw == bdt.byte_width_spec(),
            w == bdt.bit_width_spec(),
            w == 8 * bw,
            writer.wf(),
            p1_nat == sc_mode_bits_rev0(Rev0ScMode::Raw, chunk_has_nd).len(),
            p1_nat + pad_len == 8nat,
            writer.bits().len() == 8nat + (i as nat) * (w as nat),
            writer.bits().subrange(0, p1_nat as int) =~= sc_mode_bits_rev0(Rev0ScMode::Raw, chunk_has_nd),
            writer.bits().subrange(p1_nat as int, 8) =~= zeros_seq(pad_len),
            forall|k: int| 0 <= k < i ==>
                #[trigger] writer.bits().subrange(8 + k * (w as int), 8 + (k + 1) * (w as int))
                    =~= bits_of(raw_orig@[k] as nat, w as nat),
        decreases n - i,
    {
        let v = raw_orig[i];
        let ghost pre_bits = writer.bits();
        writer.write_bits(v, w);
        proof {
            lemma_bits_of(v as nat, w as nat);
            assert((i as nat + 1) * (w as nat) == (i as nat) * (w as nat) + (w as nat))
                by (nonlinear_arith);
            assert(writer.bits().subrange(0, p1_nat as int) =~= pre_bits.subrange(0, p1_nat as int));
            assert(writer.bits().subrange(p1_nat as int, 8) =~= pre_bits.subrange(p1_nat as int, 8));
            assert forall|k: int| 0 <= k < i implies
                #[trigger] writer.bits().subrange(8 + k * (w as int), 8 + (k + 1) * (w as int))
                    =~= bits_of(raw_orig@[k] as nat, w as nat)
            by {
                assert(writer.bits().subrange(8 + k * (w as int), 8 + (k + 1) * (w as int))
                    =~= pre_bits.subrange(8 + k * (w as int), 8 + (k + 1) * (w as int)));
            };
            assert(writer.bits().subrange(8 + (i as int) * (w as int), 8 + ((i as int) + 1) * (w as int))
                =~= bits_of(v as nat, w as nat));
        }
        i += 1;
    }
    let ghost wbits_all = writer.bits();
    let out = writer.finish();
    proof {
        let bb = bytes_bits(out@);
        lemma_bytes_bits(out@);
        assert((8nat + (n as nat) * (w as nat)) == 8nat * (1nat + (n as nat) * (bw as nat)))
            by (nonlinear_arith)
            requires w == 8 * bw;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            wbits_all.len() as int, 8, (1nat + (n as nat) * (bw as nat)) as int, 0,
        );
        assert(wbits_all.len() % 8 == 0);
        assert(bb =~= wbits_all);
        assert(out@.len() == 1 + (n as nat) * (bw as nat));
        assert(bb.subrange(0, p1_nat as int) =~= sc_mode_bits_rev0(Rev0ScMode::Raw, chunk_has_nd));
        lemma_sc_mode_bits_decode(bb, 0, Rev0ScMode::Raw, chunk_has_nd);
        assert(align_zero_padded_spec(bb, p1_nat as int)) by {
            let rem = (p1_nat as int) % 8;
            assert(rem == 3 || rem == 4);
            let pad = (8 - rem) as nat;
            assert(pad == pad_len);
            assert(bb.subrange(p1_nat as int, 8) =~= zeros_seq(pad));
            assert(wbits(bb, p1_nat as int, pad) == 0nat) by {
                let zs = bb.subrange(p1_nat as int, 8);
                assert(bb[p1_nat as int] == zs[0]);
                assert(bb[p1_nat as int + 1] == zs[1]);
                assert(bb[p1_nat as int + 2] == zs[2]);
                assert(bb[p1_nat as int + 3] == zs[3]);
                if pad == 5 {
                    assert(bb[p1_nat as int + 4] == zs[4]);
                    assert(wbits(bb, p1_nat as int + 5, 0nat) == 0nat);
                    assert(wbits(bb, p1_nat as int + 4, 1nat) == 0nat);
                    assert(wbits(bb, p1_nat as int + 3, 2nat) == 0nat);
                    assert(wbits(bb, p1_nat as int + 2, 3nat) == 0nat);
                    assert(wbits(bb, p1_nat as int + 1, 4nat) == 0nat);
                } else {
                    assert(wbits(bb, p1_nat as int + 4, 0nat) == 0nat);
                    assert(wbits(bb, p1_nat as int + 3, 1nat) == 0nat);
                    assert(wbits(bb, p1_nat as int + 2, 2nat) == 0nat);
                    assert(wbits(bb, p1_nat as int + 1, 3nat) == 0nat);
                }
            };
        };
        let raw_slice = out@.subrange(1, out@.len() as int);
        assert(out@ =~= out@.subrange(0, 1) + raw_slice);
        lemma_bytes_bits_concat(out@.subrange(0, 1), raw_slice);
        let rbb = bytes_bits(raw_slice);
        lemma_bytes_bits(raw_slice);
        assert(rbb =~= bb.subrange(8, bb.len() as int));
        assert((n as nat) * (w as nat) == 8nat * ((n as nat) * (bw as nat)))
            by (nonlinear_arith)
            requires w == 8 * bw;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            ((n as nat) * (w as nat)) as int, 8, ((n as nat) * (bw as nat)) as int, 0,
        );
        assert(hdr.dtype.bit_width_spec() == w);
        assert(raw_slice.len() == (n as nat) * (bw as nat));
        assert(packed_byte_len_spec(hdr.dtype, n as nat) == (n as nat) * (bw as nat));
        assert(packed_padding_zero_spec(raw_slice, hdr.dtype, n as nat));
        assert forall|k: int| 0 <= k < n implies
            #[trigger] read_packed_elem_spec(raw_slice, hdr.dtype, k as nat) == raw_orig@[k]
        by {
            assert((k + 1) * (w as int) == k * (w as int) + (w as int)) by (nonlinear_arith);
            assert((k + 1) * (w as int) <= (n as int) * (w as int)) by (nonlinear_arith)
                requires 0 <= k < n, w >= 1;
            assert(rbb.subrange(k * (w as int), (k + 1) * (w as int))
                =~= bb.subrange(8 + k * (w as int), 8 + (k + 1) * (w as int)));
            let rv = raw_orig@[k];
            if w < 64 {
                crate::bitstream::lemma_pow2_eq_u64_shift(w);
                let wm = bdt.width_mask_spec();
                assert(w == 8u32 || w == 16u32 || w == 32u32);
                assert(wm == ((1u64 << w) - 1u64)) by (bit_vector)
                    requires (w == 8u32 && wm == 0xffu64)
                        || (w == 16u32 && wm == 0xffffu64)
                        || (w == 32u32 && wm == 0xffff_ffffu64);
                assert(rv < (1u64 << w)) by (bit_vector)
                    requires (rv & wm) == rv, wm == ((1u64 << w) - 1u64), 1u32 <= w < 64u32;
                assert((rv as nat) < vstd::arithmetic::power2::pow2(w as nat));
            } else {
                vstd::arithmetic::power2::lemma2_to64();
                assert((rv as nat) < vstd::arithmetic::power2::pow2(64nat));
            }
            lemma_wbits_bits_of(rbb, k * (w as int), rv, w as nat);
        };
        let dec_raw = decode_raw_packed_slice_rev0_spec(
            raw_slice, hdr.dtype, hdr.nodata,
            hdr.spec_view().cat_dict,
            hdr.valid_range, n,
        );
        assert(dec_raw.is_some()) by {
            reveal(decode_raw_packed_slice_rev0_spec);
            assert(raw_slice.len() == packed_byte_len_spec(hdr.dtype, n as nat));
            assert(raw_slice.len() <= (usize::MAX / 8) as nat);
        };
        assert(dec_raw.unwrap() =~= raw_orig@) by {
            reveal(decode_raw_packed_slice_rev0_spec);
        };
        assert(spec_decode_one_subchunk_rev0(
            out@, origin@, clipped@, full_strides@, hdr.spec_view(),
        ) == Some(raw_orig@)) by {
            reveal(spec_decode_one_subchunk_rev0);
        };
    }
    out
}

/// Constructively verified `Rev0ScMode::AllNodata` sub-chunk encoder (returns `None` if any element
/// is valid or has a non-canonical NaN payload).
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(120))]
pub(crate) fn encode_all_nodata_subchunk_rev0_verified(
    raw_orig: &[u64],
    origin: &[usize],
    clipped: &[usize],
    full_strides: &[usize],
    hdr: &Rev0TileHdr,
    bdt: Dtype,
) -> (res: Option<Vec<u8>>)
    requires
        hdr.wf(),
        hdr.dtype == Rev0Dtype::from_base_dtype_spec(bdt),
        clipped@.len() == hdr.ndim,
        raw_orig@.len() as nat == shape_prod_spec(clipped@, clipped@.len() as int),
        raw_orig@.len() <= ((isize::MAX as usize) / 8),
        effective_shape_from_seqs_spec(hdr.plan.perm@, hdr.plan.groups@, clipped@).is_some(),
        ({
            let es = effective_shape_from_seqs_spec(hdr.plan.perm@, hdr.plan.groups@, clipped@).unwrap();
            es.len() <= 15 && shape_prod_spec(es, es.len() as int) == raw_orig@.len() as nat
        }),
        forall|i: int| 0 <= i < raw_orig@.len() ==>
            elem_post_clamp_rev0_spec(
                hdr.dtype, hdr.nodata,
                match hdr.cat_dict { Some(cd) => Some(cd.spec_view()), None => None },
                hdr.valid_range,
                #[trigger] raw_orig@[i],
            ) == raw_orig@[i],
    ensures
        match res {
            Some(out) => spec_decode_one_subchunk_rev0(
                out@, origin@, clipped@, full_strides@, hdr.spec_view(),
            ) == Some(raw_orig@),
            None => true,
        },
{
    if matches!(hdr.nodata, NodataValue::None) {
        return None;
    }
    let default_nd = default_nodata_bits_rev0(hdr.dtype, hdr.nodata);
    let n = raw_orig.len();
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == raw_orig@.len(),
            forall|k: int| 0 <= k < i ==> raw_orig@[k] == default_nd,
        decreases n - i,
    {
        if raw_orig[i] != default_nd {
            return None;
        }
        i += 1;
    }
    let mut writer = BitWriter::with_capacity_bytes(1);
    write_sc_mode_rev0_exec(&mut writer, Rev0ScMode::AllNodata, true);
    let is_f_nan = bdt.is_float() && matches!(hdr.nodata, NodataValue::FloatNaN);
    if is_f_nan {
        writer.write_bit(true);
    }
    let ghost wbits_all = writer.bits();
    let out = writer.finish();
    proof {
        let bb = bytes_bits(out@);
        lemma_bytes_bits(out@);
        lemma_finish_bits_exact(out@, wbits_all);
        let p1 = sc_mode_bits_rev0(Rev0ScMode::AllNodata, true).len() as int;
        assert(bb.subrange(0, p1) =~= sc_mode_bits_rev0(Rev0ScMode::AllNodata, true));
        lemma_sc_mode_bits_decode(bb, 0, Rev0ScMode::AllNodata, true);
        assert(hdr.dtype.to_base_dtype_spec() == Some(bdt));
        assert(hdr.dtype.is_float_spec() == bdt.is_float_spec());
        if is_f_nan {
            assert(wbits_all.len() == (p1 + 1) as nat);
            assert(wbits_all[p1] == 1nat);
            assert(bb[p1] == bb.subrange(0, wbits_all.len() as int)[p1]);
            assert(bb[p1] == 1nat);
        }
        let dec_opt = decode_all_nodata_subchunk_rev0_spec(bb, p1, n, hdr.dtype, hdr.nodata);
        assert(dec_opt.is_some()) by {
            reveal(decode_all_nodata_subchunk_rev0_spec);
        };
        let (perm_raw, p_end) = dec_opt.unwrap();
        assert(p_end == wbits_all.len() as int) by {
            reveal(decode_all_nodata_subchunk_rev0_spec);
        };
        assert(perm_raw =~= Seq::new(n as nat, |_k: int| default_nd)) by {
            reveal(decode_all_nodata_subchunk_rev0_spec);
        };
        if n > 0 {
            crate::order::lemma_shape_prod_eq_suffix_prod(clipped@);
            lemma_pos_shape_from_pos_prod(clipped@, 0);
            assert forall|j: int| 0 <= j < n implies
                perm_raw[j] == raw_orig@[crate::order::perm_to_orig_flat(clipped@, hdr.plan.perm@, j as nat) as int]
            by {
                crate::order::lemma_perm_to_orig_bound(clipped@, hdr.plan.perm@, j as nat);
            };
        }
        assert(out@.len() == 1);
        assert(p1 == 3int);
        assert(!matches!(hdr.nodata, NodataValue::None));
        lemma_unpermute_tile_of_permute_eq(raw_orig@, perm_raw, clipped@, hdr.plan.perm@);
        let dec_sc = spec_decode_one_subchunk_rev0(
            out@, origin@, clipped@, full_strides@, hdr.spec_view(),
        );
        assert(dec_sc.is_some()) by {
            reveal(spec_decode_one_subchunk_rev0);
        };
        assert(dec_sc.unwrap() =~= raw_orig@) by {
            reveal(spec_decode_one_subchunk_rev0);
        };
    }
    Some(out)
}

proof fn lemma_pos_shape_from_pos_prod(shape: Seq<usize>, start: int)
    requires
        0 <= start <= shape.len(),
        crate::order::shape_suffix_prod(shape, start) > 0,
    ensures
        forall|d: int| start <= d < shape.len() ==> shape[d] >= 1,
    decreases shape.len() - start,
{
    if start < shape.len() {
        assert(shape[start] >= 1) by {
            if shape[start] == 0 {
                assert(crate::order::shape_suffix_prod(shape, start) == 0);
            }
        };
        assert(crate::order::shape_suffix_prod(shape, start + 1) > 0) by {
            if crate::order::shape_suffix_prod(shape, start + 1) == 0 {
                assert((shape[start] as nat) * 0nat == 0nat);
            }
        };
        lemma_pos_shape_from_pos_prod(shape, start + 1);
    }
}

proof fn lemma_dot_from_coords_eq(
    j: nat,
    shape: Seq<usize>,
    start: int,
)
    requires
        0 <= start <= shape.len(),
        forall|d: int| 0 <= d < shape.len() ==> shape[d] >= 1,
    ensures
        crate::order::dot_from(
            Seq::new(shape.len(), |d: int| crate::order::coord_at(j, shape, d)),
            Seq::new(shape.len(), |d: int| crate::order::shape_suffix_prod(shape, d + 1)),
            start,
        ) == j % crate::order::shape_suffix_prod(shape, start),
    decreases shape.len() - start,
{
    if start == shape.len() {
        assert(crate::order::shape_suffix_prod(shape, start) == 1nat);
        assert(j % 1nat == 0nat);
    } else {
        lemma_dot_from_coords_eq(j, shape, start + 1);
        let st = crate::order::shape_suffix_prod(shape, start + 1);
        let s = shape[start] as nat;
        let tot = crate::order::shape_suffix_prod(shape, start);
        crate::order::lemma_suffix_prod_pos(shape, start + 1);
        assert(tot == s * st);
        let q = (j / st) % s;
        let r = j % st;
        assert(j % tot == q * st + r) by {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(j as int, st as int);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod((j / st) as int, s as int);
            let js = j / st;
            let k = js / s;
            assert(j == st * js + r);
            assert(js == s * k + q);
            assert(j == k * tot + (q * st + r)) by (nonlinear_arith)
                requires j == st * js + r, js == s * k + q, tot == s * st;
            assert(q * st + r < tot) by (nonlinear_arith)
                requires q + 1 <= s, r < st, tot == s * st;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                j as int, tot as int, k as int, (q * st + r) as int,
            );
        };
    }
}

proof fn lemma_unpermute_tile_of_permute_eq(
    raw_orig: Seq<u64>,
    perm_raw: Seq<u64>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
)
    requires
        crate::order::is_valid_perm(perm, clipped.len()),
        raw_orig.len() as nat == shape_prod_spec(clipped, clipped.len() as int),
        perm_raw.len() == raw_orig.len(),
        forall|j: int| 0 <= j < perm_raw.len() ==>
            perm_raw[j] == raw_orig[crate::order::perm_to_orig_flat(clipped, perm, j as nat) as int],
    ensures
        unpermute_tile_u64_rev0_spec(perm_raw, clipped, perm) =~= raw_orig,
{
    let n = raw_orig.len();
    if n > 0 {
        crate::order::lemma_shape_prod_eq_suffix_prod(clipped);
        lemma_pos_shape_from_pos_prod(clipped, 0);
        let pshape = crate::order::perm_shape_spec(clipped, perm);
        crate::order::lemma_perm_shape_prod_eq(clipped, perm);
        let out_orig = unpermute_tile_u64_rev0_spec(perm_raw, clipped, perm);
        assert forall|i: int| 0 <= i < n implies #[trigger] out_orig[i] == raw_orig[i] by {
            let j = crate::order::lemma_perm_to_orig_surjective(clipped, perm, i as nat);
            let oc = Seq::new(clipped.len(), |d: int| crate::order::coord_at(i as nat, clipped, d));
            let pc = Seq::new(perm.len(), |d: int| oc[perm[d] as int]);
            assert forall|d: int| 0 <= d < perm.len() implies
                pc[d] == crate::order::coord_at(j, pshape, d)
            by {
                crate::order::lemma_perm_to_orig_coord(clipped, perm, j, d);
                assert(crate::order::coord_at(i as nat, clipped, perm[d] as int) == crate::order::coord_at(j, pshape, d));
            };
            assert(pc =~= Seq::new(perm.len(), |d: int| crate::order::coord_at(j, pshape, d)));
            lemma_dot_from_coords_eq(j, pshape, 0);
            let pj = crate::order::orig_to_perm_flat(clipped, perm, i as nat);
            assert(pj == j);
            assert(out_orig[i] == perm_raw[j as int]);
            assert(perm_raw[j as int] == raw_orig[i]);
        };
    }
}

/// Verified single-tile fallback for rare lossless modes (`Palette`, `SemanticCat`, `DecimalScale`,
/// `SignSplitCenteredMag`, non-canonical NaNs): validates `cand_bytes` on just this single tile
/// using `decode_one_subchunk_rev0`, falling back to `encode_raw_subchunk_rev0_verified` if needed.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn encode_fallback_subchunk_rev0_verified(
    cand_bytes: Vec<u8>,
    raw_orig: &[u64],
    origin: &[usize],
    clipped: &[usize],
    full_strides: &[usize],
    hdr: &Rev0TileHdr,
    bdt: Dtype,
) -> (out: (Vec<u8>, Rev0ScMode))
    requires
        hdr.wf(),
        hdr.dtype == Rev0Dtype::from_base_dtype_spec(bdt),
        origin@.len() == hdr.ndim,
        clipped@.len() == hdr.ndim,
        full_strides@.len() == hdr.ndim,
        raw_orig@.len() as nat == shape_prod_spec(clipped@, clipped@.len() as int),
        raw_orig@.len() <= ((isize::MAX as usize) / 8),
        (raw_orig@.len() as nat) * (bdt.byte_width_spec() as nat) + 1 <= (usize::MAX / 8) as nat,
        forall|i: int| 0 <= i < raw_orig@.len() ==>
            (#[trigger] raw_orig@[i] & bdt.width_mask_spec()) == raw_orig@[i],
        forall|i: int| 0 <= i < raw_orig@.len() ==>
            elem_post_clamp_rev0_spec(
                hdr.dtype, hdr.nodata,
                match hdr.cat_dict { Some(cd) => Some(cd.spec_view()), None => None },
                hdr.valid_range,
                #[trigger] raw_orig@[i],
            ) == raw_orig@[i],
    ensures
        spec_decode_one_subchunk_rev0(
            out.0@, origin@, clipped@, full_strides@, hdr.spec_view(),
        ) == Some(raw_orig@),
{
    if let Ok(dec) = decode_one_subchunk_rev0(
        cand_bytes.as_slice(), origin, clipped, full_strides, hdr,
    ) {
        if dec.len() == raw_orig.len() {
            let mut eq = true;
            let mut i: usize = 0;
            while i < dec.len()
                invariant
                    0 <= i <= dec@.len(),
                    dec@.len() == raw_orig@.len(),
                    eq ==> forall|k: int| 0 <= k < i ==> dec@[k] == raw_orig@[k],
                decreases dec@.len() - i,
            {
                if dec[i] != raw_orig[i] {
                    eq = false;
                }
                i += 1;
            }
            if eq {
                proof { assert(dec@ =~= raw_orig@); }
                let mode = if cand_bytes.len() <= (usize::MAX / 8) {
                    let mut mr = crate::bitstream::BitReader::new(cand_bytes.as_slice());
                    let chunk_has_nd = !matches!(hdr.nodata, NodataValue::None);
                    match read_sc_mode_rev0(&mut mr, chunk_has_nd) {
                        Ok(m) => m,
                        Err(_) => Rev0ScMode::Lp,
                    }
                } else {
                    Rev0ScMode::Lp
                };
                return (cand_bytes, mode);
            }
        }
    }
    let raw_b = encode_raw_subchunk_rev0_verified(raw_orig, origin, clipped, full_strides, hdr, bdt);
    (raw_b, Rev0ScMode::Raw)
}

/// Plain untrusted hint for a constructive `Rev0ScMode::Lp` lossless sub-chunk.
#[derive(Debug, Clone)]
pub(crate) struct Rev0LosslessLpHint {
    pub(crate) dom_bg: Option<u64>,
    pub(crate) tz_squeeze: Option<(u32, u32)>,
    pub(crate) gcd_meta: Option<(i64, u64, u32)>,
    pub(crate) short_gap_kalman: bool,
    pub(crate) pass_hints: Vec<Rev0PassHint>,
    pub(crate) layer_choices: Vec<LayerEntropyChoice>,
}

/// Plain untrusted per-tile mode & parameter hint for the constructive lossless chunk encoder.
#[derive(Debug, Clone)]
pub(crate) enum Rev0LosslessTileHint {
    AllNodata,
    Constant,
    Raw,
    Lp(Rev0LosslessLpHint),
    FallbackBytes(Vec<u8>),
}

/// Plain untrusted chunk-level plan hint for the constructive lossless chunk encoder.
#[derive(Debug, Clone)]
pub(crate) struct Rev0LosslessChunkPlanHint {
    pub(crate) hdr_stub: Vec<u8>,
    pub(crate) sc_shape: Vec<usize>,
    pub(crate) perm: Vec<usize>,
    pub(crate) groups: Vec<usize>,
    pub(crate) chunk_int_mult: Option<u64>,
    pub(crate) has_cat_dict: bool,
    pub(crate) cat_symbols: Vec<u64>,
    pub(crate) cat_is_sem: bool,
    pub(crate) cached_tiles: Vec<(usize, Rev0LosslessTileHint)>,
}

proof fn lemma_has_any_some_all_none(co: Seq<Option<u64>>, i: nat)
    requires
        i <= co.len(),
        forall|k: int| 0 <= k < co.len() ==> co[k].is_none(),
    ensures
        !has_any_some_loop_spec(co, i),
    decreases co.len() - i,
{
    reveal_with_fuel(has_any_some_loop_spec, 1);
    if i < co.len() {
        lemma_has_any_some_all_none(co, i + 1);
    }
}

proof fn lemma_fg_subset_cont_true(fg: Seq<bool>, cont: Seq<bool>, i: nat)
    requires
        fg.len() == cont.len(),
        i <= fg.len(),
        forall|k: int| 0 <= k < fg.len() && fg[k] ==> cont[k],
    ensures
        fg_subset_cont_loop_spec(fg, cont, i),
    decreases fg.len() - i,
{
    reveal_with_fuel(fg_subset_cont_loop_spec, 1);
    if i < fg.len() {
        lemma_fg_subset_cont_true(fg, cont, i + 1);
    }
}

proof fn lemma_assemble_lossless_float_canonical(
    nodata_valid: Seq<bool>,
    cat_overlay: Seq<Option<u64>>,
    valid: Seq<bool>,
    bg_or_nd: u64,
    fg_raw: Seq<u64>,
    default_nd: u64,
    wm: u64,
    expected: Seq<u64>,
    i: nat,
    n: usize,
)
    requires
        n == expected.len(),
        nodata_valid.len() == n,
        cat_overlay.len() == n,
        valid.len() == n,
        fg_raw.len() == n,
        i <= n,
        forall|k: int| 0 <= k < n ==> cat_overlay[k].is_none(),
        forall|k: int| 0 <= k < n ==> (
            if !nodata_valid[k] {
                expected[k] == (default_nd & wm)
            } else if !valid[k] {
                expected[k] == (bg_or_nd & wm)
            } else {
                expected[k] == (fg_raw[k] & wm)
            }
        ),
    ensures
        assemble_lossless_float_loop_spec(
            nodata_valid, false, Seq::empty(), cat_overlay, valid,
            bg_or_nd, fg_raw, default_nd, wm, i, 0, n, expected.subrange(0, i as int),
        ) == Some(expected),
    decreases n - i,
{
    reveal_with_fuel(assemble_lossless_float_loop_spec, 1);
    if i >= n as nat {
        assert(expected.subrange(0, i as int) =~= expected);
    } else {
        assert(expected.subrange(0, i as int).push(expected[i as int]) =~= expected.subrange(0, (i + 1) as int));
        lemma_assemble_lossless_float_canonical(
            nodata_valid, cat_overlay, valid, bg_or_nd, fg_raw, default_nd, wm, expected, i + 1, n,
        );
    }
}

proof fn lemma_rev0_dtype_base_props(bdt: Dtype)
    ensures
        ({
            let dt = Rev0Dtype::from_base_dtype_spec(bdt);
            dt.is_canonical_spec()
            && dt.bit_width_spec() == bdt.bit_width_spec()
            && dt.width_mask_spec() == bdt.width_mask_spec()
            && dt.is_float_spec() == bdt.is_float_spec()
            && dt.to_base_dtype_spec() == Some(bdt)
        }),
{
    let dt = Rev0Dtype::from_base_dtype_spec(bdt);
    let w = dt.bit_width_spec();
    let wm = dt.width_mask_spec();
    let bwm = bdt.width_mask_spec();
    match bdt {
        Dtype::I8 | Dtype::U8 => {
            assert(w == 8u32 && bwm == 0xFFu64);
            assert((((1u64 << 8u32) - 1u64)) == 0xFFu64) by (bit_vector);
        }
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
            assert(w == 16u32 && bwm == 0xFFFFu64);
            assert((((1u64 << 16u32) - 1u64)) == 0xFFFFu64) by (bit_vector);
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 => {
            assert(w == 32u32 && bwm == 0xFFFF_FFFFu64);
            assert((((1u64 << 32u32) - 1u64)) == 0xFFFF_FFFFu64) by (bit_vector);
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 => {
            assert(w == 64u32 && bwm == u64::MAX);
        }
    }
    assert(wm == bwm);
}

proof fn lemma_raw_perm_masked(
    raw_orig: Seq<u64>,
    raw_perm: Seq<u64>,
    clipped: Seq<usize>,
    perm: Seq<usize>,
    wm: u64,
)
    requires
        crate::order::is_valid_perm(perm, clipped.len()),
        raw_orig.len() as nat == shape_prod_spec(clipped, clipped.len() as int),
        raw_perm.len() == raw_orig.len(),
        forall|j: int| 0 <= j < raw_perm.len() ==>
            raw_perm[j] == raw_orig[crate::order::perm_to_orig_flat(clipped, perm, j as nat) as int],
        forall|i: int| 0 <= i < raw_orig.len() ==> (#[trigger] raw_orig[i] & wm) == raw_orig[i],
    ensures
        forall|j: int| 0 <= j < raw_perm.len() ==> (#[trigger] raw_perm[j] & wm) == raw_perm[j],
{
    if raw_orig.len() > 0 {
        crate::order::lemma_shape_prod_eq_suffix_prod(clipped);
        lemma_pos_shape_from_pos_prod(clipped, 0);
        assert forall|j: int| 0 <= j < raw_perm.len() implies (#[trigger] raw_perm[j] & wm) == raw_perm[j] by {
            crate::order::lemma_perm_to_orig_bound(clipped, perm, j as nat);
            let oi = crate::order::perm_to_orig_flat(clipped, perm, j as nat) as int;
            assert(raw_perm[j] == raw_orig[oi]);
        };
    }
}

proof fn lemma_assemble_constant_canonical(
    valid: Seq<bool>,
    val_raw: u64,
    default_nd: u64,
    wm: u64,
    expected: Seq<u64>,
    i: nat,
    n: usize,
)
    requires
        n == expected.len(),
        valid.len() == n,
        i <= n,
        forall|k: int| 0 <= k < n ==> (
            if valid[k] { expected[k] == val_raw } else { expected[k] == default_nd }
        ),
    ensures
        assemble_constant_loop_spec(
            valid, val_raw, true, Seq::empty(), default_nd, wm, i, 0, n, expected.subrange(0, i as int),
        ) == Some(expected),
    decreases n - i,
{
    reveal_with_fuel(assemble_constant_loop_spec, 1);
    if i >= n as nat {
        assert(expected.subrange(0, i as int) =~= expected);
    } else {
        assert(expected.subrange(0, i as int).push(expected[i as int]) =~= expected.subrange(0, (i + 1) as int));
        lemma_assemble_constant_canonical(valid, val_raw, default_nd, wm, expected, i + 1, n);
    }
}

proof fn lemma_int_raw_signed_roundtrip(dt: Rev0Dtype, bdt: Dtype, raw: u64)
    requires
        dt == Rev0Dtype::from_base_dtype_spec(bdt),
        !bdt.is_float_spec(),
        (raw & bdt.width_mask_spec()) == raw,
    ensures
        int_signed_to_raw_rev0_spec(dt, int_raw_to_signed_rev0_spec(dt, raw)) == raw,
{
    lemma_rev0_dtype_base_props(bdt);
    let w = dt.bit_width_spec();
    let wm = dt.width_mask_spec();
    let masked = raw & wm;
    assert(masked == raw);
    if dt.is_unsigned_int_spec() {
        let sb: u64 = if w >= 64 { 0x8000_0000_0000_0000u64 } else { 1u64 << ((w - 1) as u32) };
        let shifted = masked ^ sb;
        let se = sign_extend_spec(shifted, w);
        if w == 64 {
            assert(((shifted as i64) as u64) == shifted) by (bit_vector);
            assert(((se as u64) & wm) == shifted) by (bit_vector)
                requires (se as u64) == shifted, wm == u64::MAX;
        } else {
            let s = (64 - w) as u32;
            let se_u: u64 = (((shifted << s) as i64) >> s) as u64;
            assert(se == (((shifted << s) as i64) >> s));
            assert((se_u & wm) == (shifted & wm)) by (bit_vector)
                requires se_u == ((((shifted << s) as i64) >> s) as u64),
                    (w == 8u32 && s == 56u32 && wm == 0xffu64)
                    || (w == 16u32 && s == 48u32 && wm == 0xffffu64)
                    || (w == 32u32 && s == 32u32 && wm == 0xffff_ffffu64);
            assert((shifted & wm) == shifted) by (bit_vector)
                requires (masked & wm) == masked, shifted == (masked ^ sb),
                    (w == 8u32 && sb == (1u64 << 7u32) && wm == 0xffu64)
                    || (w == 16u32 && sb == (1u64 << 15u32) && wm == 0xffffu64)
                    || (w == 32u32 && sb == (1u64 << 31u32) && wm == 0xffff_ffffu64);
            assert(((se as u64) & wm) == shifted);
        }
        assert((((se as u64) ^ sb) & wm) == masked) by (bit_vector)
            requires ((se as u64) & wm) == shifted, shifted == (masked ^ sb), (masked & wm) == masked;
    } else {
        let se = sign_extend_spec(masked, w);
        if w == 64 {
            assert(((masked as i64) as u64) == masked) by (bit_vector);
        } else {
            let s = (64 - w) as u32;
            assert(((((masked << s) as i64) >> s) as u64 & wm) == masked) by (bit_vector)
                requires (masked & wm) == masked,
                    (w == 8u32 && s == 56u32 && wm == 0xffu64)
                    || (w == 16u32 && s == 48u32 && wm == 0xffffu64)
                    || (w == 32u32 && s == 32u32 && wm == 0xffff_ffffu64);
        }
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(180))]
proof fn lemma_constant_subchunk_finish_decode(
    out: Seq<u8>,
    wbits_all: Seq<nat>,
    p1: int,
    p2: int,
    p3: int,
    p4: int,
    raw_orig: Seq<u64>,
    raw_perm: Seq<u64>,
    valid: Seq<bool>,
    cv: u64,
    default_nd: u64,
    has_nodata: bool,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    eff_shape: Seq<usize>,
    full_strides: Seq<usize>,
    hdr: Rev0TileHdrSpec,
    bdt: Dtype,
)
    requires
        hdr.wf(),
        hdr.dtype == Rev0Dtype::from_base_dtype_spec(bdt),
        clipped.len() == hdr.ndim,
        raw_orig.len() as nat == shape_prod_spec(clipped, clipped.len() as int),
        raw_orig.len() <= ((isize::MAX as usize) / 8),
        raw_perm.len() == raw_orig.len(),
        valid.len() == raw_orig.len(),
        out.len() <= (usize::MAX / 8),
        default_nd == default_nodata_bits_rev0_spec(hdr.dtype, hdr.nodata),
        (cv & bdt.width_mask_spec()) == cv,
        forall|j: int| 0 <= j < raw_perm.len() ==>
            raw_perm[j] == raw_orig[crate::order::perm_to_orig_flat(clipped, hdr.perm, j as nat) as int],
        effective_shape_from_seqs_spec(hdr.perm, hdr.groups, clipped) == Some(eff_shape),
        eff_shape.len() <= 15,
        shape_prod_spec(eff_shape, eff_shape.len() as int) == raw_orig.len() as nat,
        forall|i: int| 0 <= i < raw_orig.len() ==>
            elem_post_clamp_rev0_spec(
                hdr.dtype, hdr.nodata, hdr.cat_dict, hdr.valid_range, #[trigger] raw_orig[i],
            ) == raw_orig[i],
        forall|k: int| 0 <= k < raw_perm.len() ==> (
            if valid[k] { raw_perm[k] == cv } else { raw_perm[k] == default_nd }
        ),
        ({
            let chunk_has_nd = !matches!(hdr.nodata, NodataValue::None);
            let is_f_nan = bdt.is_float_spec() && has_nodata && matches!(hdr.nodata, NodataValue::FloatNaN);
            let w = bdt.bit_width_spec();
            let pad: nat = if wbits_all.len() % 8 == 0 { 0 } else { (8 - wbits_all.len() % 8) as nat };
            bytes_bits(out) =~= wbits_all + zeros_seq(pad)
            && out.len() == (wbits_all.len() + 7) / 8
            && 0 <= p1 <= p2 <= p3 <= p4 <= wbits_all.len()
            && p1 == sc_mode_bits_rev0(Rev0ScMode::Constant, chunk_has_nd).len()
            && wbits_all.subrange(0, p1) =~= sc_mode_bits_rev0(Rev0ScMode::Constant, chunk_has_nd)
            && (!chunk_has_nd ==> !has_nodata && p2 == p1)
            && (chunk_has_nd ==> p2 == p1 + 1 && wbits_all[p1] == if has_nodata { 1nat } else { 0nat })
            && (has_nodata ==> mask_cw_ok(wbits_all.subrange(p2, p3), valid, eff_shape))
            && (!has_nodata ==> p3 == p2 && valid =~= Seq::new(raw_orig.len(), |_k: int| true))
            && (is_f_nan ==> p4 == p3 + 1 && wbits_all[p3] == 1nat)
            && (!is_f_nan ==> p4 == p3)
            && wbits_all.len() == p4 + (w as int)
            && wbits_all.subrange(p4, p4 + (w as int)) =~= bits_of(cv as nat, w as nat)
        }),
    ensures
        spec_decode_one_subchunk_rev0(out, origin, clipped, full_strides, hdr) == Some(raw_orig),
{
    lemma_rev0_dtype_base_props(bdt);
    let n = raw_orig.len() as usize;
    let w = bdt.bit_width_spec();
    let wm_r = hdr.dtype.width_mask_spec();
    let chunk_has_nd = !matches!(hdr.nodata, NodataValue::None);
    let is_f_nan = bdt.is_float_spec() && has_nodata && matches!(hdr.nodata, NodataValue::FloatNaN);
    let bb = bytes_bits(out);
    lemma_bytes_bits(out);
    lemma_finish_bits_exact(out, wbits_all);
    assert(bb.subrange(0, wbits_all.len() as int) =~= wbits_all);
    assert(bb.subrange(0, p1) =~= sc_mode_bits_rev0(Rev0ScMode::Constant, chunk_has_nd));
    lemma_sc_mode_bits_decode(bb, 0, Rev0ScMode::Constant, chunk_has_nd);
    if chunk_has_nd {
        assert(bb[p1] == wbits_all[p1]);
    }
    if has_nodata {
        assert(bb.subrange(p2, p3) =~= wbits_all.subrange(p2, p3));
        assert(decode_mask_spec(bb, p2, n as nat, eff_shape) == Some((valid, p3))) by {
            reveal(mask_cw_ok);
        };
    }
    if is_f_nan {
        assert(bb[p3] == wbits_all[p3]);
    }
    lemma_bits_of(cv as nat, w as nat);
    assert(bb.subrange(p4, p4 + (w as int)) =~= bits_of(cv as nat, w as nat));
    if w < 64 {
        crate::bitstream::lemma_pow2_eq_u64_shift(w);
        assert(w == 8u32 || w == 16u32 || w == 32u32);
        assert(wm_r == ((1u64 << w) - 1u64)) by (bit_vector)
            requires (w == 8u32 && wm_r == 0xffu64)
                || (w == 16u32 && wm_r == 0xffffu64)
                || (w == 32u32 && wm_r == 0xffff_ffffu64);
        assert(cv < (1u64 << w)) by (bit_vector)
            requires (cv & wm_r) == cv, wm_r == ((1u64 << w) - 1u64), 1u32 <= w < 64u32;
        assert((cv as nat) < vstd::arithmetic::power2::pow2(w as nat));
    } else {
        vstd::arithmetic::power2::lemma2_to64();
        assert((cv as nat) < vstd::arithmetic::power2::pow2(64nat));
    }
    lemma_wbits_bits_of(bb, p4, cv, w as nat);
    vstd::arithmetic::div_mod::lemma_small_mod(cv as nat, vstd::arithmetic::power2::pow2(w as nat));
    assert(wbits(bb, p4, w as nat) == cv as nat);
    assert(raw_perm.subrange(0, 0) =~= Seq::<u64>::empty());
    lemma_assemble_constant_canonical(valid, cv, default_nd, wm_r, raw_perm, 0, n);
    let dec_c = decode_constant_subchunk_rev0_spec(bb, p1, n, eff_shape, hdr.dtype, hdr.nodata);
    assert(p1 == 2int);
    assert(dec_c == Some((raw_perm, wbits_all.len() as int))) by {
        reveal(decode_constant_subchunk_rev0_spec);
    };
    lemma_unpermute_tile_of_permute_eq(raw_orig, raw_perm, clipped, hdr.perm);
    assert(spec_decode_one_subchunk_rev0(out, origin, clipped, full_strides, hdr) == Some(raw_orig)) by {
        reveal(spec_decode_one_subchunk_rev0);
    };
}

/// Constructively verified `Rev0ScMode::Constant` sub-chunk encoder (canonical NaNs only;
/// returns `None` if tile is not constant or has non-canonical NaNs).
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn encode_constant_subchunk_rev0_verified(
    raw_orig: &[u64],
    raw_perm: &[u64],
    origin: &[usize],
    clipped: &[usize],
    eff_shape: &[usize],
    full_strides: &[usize],
    hdr: &Rev0TileHdr,
    bdt: Dtype,
) -> (res: Option<Vec<u8>>)
    requires
        hdr.wf(),
        hdr.dtype == Rev0Dtype::from_base_dtype_spec(bdt),
        clipped@.len() == hdr.ndim,
        raw_orig@.len() as nat == shape_prod_spec(clipped@, clipped@.len() as int),
        raw_orig@.len() <= ((isize::MAX as usize) / 8),
        raw_perm@.len() == raw_orig@.len(),
        forall|j: int| 0 <= j < raw_perm@.len() ==>
            raw_perm@[j] == raw_orig@[crate::order::perm_to_orig_flat(clipped@, hdr.plan.perm@, j as nat) as int],
        effective_shape_from_seqs_spec(hdr.plan.perm@, hdr.plan.groups@, clipped@) == Some(eff_shape@),
        eff_shape@.len() <= 15,
        shape_prod_spec(eff_shape@, eff_shape@.len() as int) == raw_orig@.len() as nat,
        forall|i: int| 0 <= i < raw_orig@.len() ==>
            (#[trigger] raw_orig@[i] & bdt.width_mask_spec()) == raw_orig@[i],
        forall|i: int| 0 <= i < raw_orig@.len() ==>
            elem_post_clamp_rev0_spec(
                hdr.dtype, hdr.nodata,
                hdr.spec_view().cat_dict,
                hdr.valid_range,
                #[trigger] raw_orig@[i],
            ) == raw_orig@[i],
    ensures
        match res {
            Some(out) => spec_decode_one_subchunk_rev0(
                out@, origin@, clipped@, full_strides@, hdr.spec_view(),
            ) == Some(raw_orig@),
            None => true,
        },
{
    let n = raw_perm.len();
    if n == 0 {
        return None;
    }
    proof {
        lemma_rev0_dtype_base_props(bdt);
        lemma_raw_perm_masked(raw_orig@, raw_perm@, clipped@, hdr.plan.perm@, bdt.width_mask_spec());
    }
    let chunk_has_nd = !matches!(hdr.nodata, NodataValue::None);
    let default_nd = default_nodata_bits_rev0(hdr.dtype, hdr.nodata);
    let mut valid: Vec<bool> = Vec::with_capacity(n);
    let mut has_nodata = false;
    let mut const_val: Option<u64> = None;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == raw_perm@.len(),
            valid@.len() == i,
            !chunk_has_nd ==> !has_nodata,
            !has_nodata ==> forall|k: int| 0 <= k < i ==> valid@[k],
            forall|k: int| 0 <= k < n ==> (#[trigger] raw_perm@[k] & bdt.width_mask_spec()) == raw_perm@[k],
            forall|k: int| 0 <= k < i ==> (
                if !valid@[k] {
                    raw_perm@[k] == default_nd
                } else {
                    const_val == Some(raw_perm@[k])
                }
            ),
            match const_val {
                Some(cv) => (cv & bdt.width_mask_spec()) == cv,
                None => forall|k: int| 0 <= k < i ==> !valid@[k],
            },
        decreases n - i,
    {
        let r = raw_perm[i];
        let is_nd = chunk_has_nd && hdr.nodata.is_nodata_raw(bdt, r);
        if is_nd {
            if r != default_nd {
                return None;
            }
            has_nodata = true;
            valid.push(false);
        } else {
            match const_val {
                None => {
                    const_val = Some(r);
                }
                Some(cv) => {
                    if r != cv {
                        return None;
                    }
                }
            }
            valid.push(true);
        }
        i += 1;
    }
    let cv = match const_val {
        Some(v) => v,
        None => return None,
    };
    let w = bdt.bit_width();
    let mut writer = BitWriter::with_capacity_bytes(16);
    write_sc_mode_rev0_exec(&mut writer, Rev0ScMode::Constant, chunk_has_nd);
    let ghost b1 = writer.bits();
    let ghost p1 = b1.len() as int;
    if chunk_has_nd {
        writer.write_bit(has_nodata);
    }
    let ghost b2 = writer.bits();
    let ghost p2 = b2.len() as int;
    if has_nodata {
        encode_mask(&mut writer, valid.as_slice(), eff_shape);
    }
    let ghost b3 = writer.bits();
    let ghost p3 = b3.len() as int;
    let is_f_nan = bdt.is_float() && has_nodata && matches!(hdr.nodata, NodataValue::FloatNaN);
    if is_f_nan {
        writer.write_bit(true);
    }
    let ghost b4 = writer.bits();
    let ghost p4 = b4.len() as int;
    writer.write_bits(cv, w);
    let ghost wbits_all = writer.bits();
    let out = writer.finish();
    if out.len() > usize::MAX / 8 {
        return None;
    }
    proof {
        lemma_bits_of(cv as nat, w as nat);
        assert(b1 =~= sc_mode_bits_rev0(Rev0ScMode::Constant, chunk_has_nd));
        assert(b2.subrange(0, p1) =~= b1);
        assert(b3.subrange(0, p2) =~= b2);
        assert(b4.subrange(0, p3) =~= b3);
        assert(wbits_all.subrange(0, p4) =~= b4);
        assert(wbits_all.subrange(0, p1) =~= b1);
        if chunk_has_nd { assert(wbits_all[p1] == b2[p1]); }
        if has_nodata { assert(wbits_all.subrange(p2, p3) =~= b3.subrange(p2, p3)); }
        if is_f_nan { assert(wbits_all[p3] == b4[p3]); }
        assert(wbits_all.subrange(p4, p4 + (w as int)) =~= bits_of(cv as nat, w as nat));
        lemma_constant_subchunk_finish_decode(
            out@, wbits_all, p1, p2, p3, p4,
            raw_orig@, raw_perm@, valid@, cv, default_nd, has_nodata,
            origin@, clipped@, eff_shape@, full_strides@, hdr.spec_view(), bdt,
        );
    }
    Some(out)
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(60))]
proof fn lemma_tz_squeeze_hdr_decode(
    bb: Seq<nat>,
    pos: int,
    cw: Seq<nat>,
    p1_rel: int,
    p2_rel: int,
    bdt: Dtype,
    tz: u32,
    e_min: u32,
    has_nan_nd: bool,
    fmeta: FloatTransformMeta,
)
    requires
        is_bits(bb),
        bdt.is_float_spec(),
        tz <= mantissa_bits_spec(bdt),
        (e_min as u64) < (1u64 << exp_bits_spec(bdt)),
        0 <= pos,
        pos + cw.len() <= bb.len(),
        bb.subrange(pos, pos + cw.len()) =~= cw,
        ({
            let tb = tz_hdr_bits_rev0_spec(bdt);
            let eb = exp_bits_spec(bdt);
            p1_rel == (if tz > 0 { 2 + (tb as int) } else { 2int })
            && p2_rel == p1_rel + (if e_min > 0 { 1 + (eb as int) } else { 1int })
            && cw.len() == p2_rel + (if has_nan_nd { 1int } else { 0int })
            && cw[0] == 0nat
            && cw[1] == (if tz > 0 { 1nat } else { 0nat })
            && (tz > 0 ==> cw.subrange(2, 2 + (tb as int)) =~= bits_of((tz - 1) as nat, tb as nat))
            && cw[p1_rel] == (if e_min > 0 { 1nat } else { 0nat })
            && (e_min > 0 ==> cw.subrange(p1_rel + 1, p1_rel + 1 + (eb as int)) =~= bits_of(e_min as nat, eb as nat))
            && (has_nan_nd ==> cw[p2_rel] == 1nat)
            && fmeta == FloatTransformMeta {
                eff_width: (bdt.bit_width_spec() - tz) as u32,
                tz,
                e_min,
                all_nans_canonical: true,
                is_decimal_scale: false,
                all_ulp_zero: true,
                scale_bits: 0,
                is_sign_mag: false,
            }
        }),
    ensures
        decode_float_transform_meta_rev0_spec(bb, pos, bdt, has_nan_nd)
            == Some((fmeta, pos + cw.len())),
{
    reveal(decode_float_transform_meta_rev0_spec);
    let tb = tz_hdr_bits_rev0_spec(bdt);
    let eb = exp_bits_spec(bdt);
    assert(bb[pos] == cw[0]);
    assert(bb[pos + 1] == cw[1]);
    if tz > 0 {
        assert(bb.subrange(pos + 2, pos + 2 + (tb as int)) =~= cw.subrange(2, 2 + (tb as int)));
        crate::bitstream::lemma_pow2_eq_u64_shift(tb);
        assert(((tz - 1) as u64) < (1u64 << tb)) by (bit_vector)
            requires
                (tb == 4u32 && tz <= 10u32 && tz > 0u32)
                || (tb == 3u32 && tz <= 7u32 && tz > 0u32)
                || (tb == 5u32 && tz <= 23u32 && tz > 0u32)
                || (tb == 6u32 && tz <= 52u32 && tz > 0u32);
        assert(((tz - 1) as nat) < vstd::arithmetic::power2::pow2(tb as nat));
        lemma_wbits_bits_of(bb, pos + 2, (tz - 1) as u64, tb as nat);
        vstd::arithmetic::div_mod::lemma_small_mod((tz - 1) as nat, vstd::arithmetic::power2::pow2(tb as nat));
        assert(wbits(bb, pos + 2, tb as nat) == (tz - 1) as nat);
    }
    assert(bb[pos + p1_rel] == cw[p1_rel]);
    if e_min > 0 {
        assert(bb.subrange(pos + p1_rel + 1, pos + p1_rel + 1 + (eb as int))
            =~= cw.subrange(p1_rel + 1, p1_rel + 1 + (eb as int)));
        crate::bitstream::lemma_pow2_eq_u64_shift(eb);
        assert((e_min as nat) < vstd::arithmetic::power2::pow2(eb as nat));
        lemma_wbits_bits_of(bb, pos + p1_rel + 1, e_min as u64, eb as nat);
        vstd::arithmetic::div_mod::lemma_small_mod(e_min as nat, vstd::arithmetic::power2::pow2(eb as nat));
        assert(wbits(bb, pos + p1_rel + 1, eb as nat) == e_min as nat);
    }
    if has_nan_nd {
        assert(bb[pos + p2_rel] == cw[p2_rel]);
        assert(bb[pos + p2_rel] == 1nat);
    }
    assert(decode_float_transform_meta_rev0_spec(bb, pos, bdt, has_nan_nd)
        == Some((fmeta, pos + cw.len())));
}

/// Helper: write `TotalOrderTzSqueeze` float transform header bits and prove decoding.
#[cfg_attr(verus_only, verifier::rlimit(120))]
fn write_tz_squeeze_hdr_rev0_exec(
    writer: &mut BitWriter,
    bdt: Dtype,
    tz: u32,
    e_min: u32,
    has_nan_nd: bool,
) -> (res: Ghost<FloatTransformMeta>)
    requires
        old(writer).wf(),
        bdt.is_float_spec(),
        tz <= mantissa_bits_spec(bdt),
        (e_min as u64) < (1u64 << exp_bits_spec(bdt)),
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        res@.wf(bdt),
        !res@.is_decimal_scale && !res@.is_sign_mag && res@.all_nans_canonical,
        res@.tz == tz && res@.e_min == e_min,
        res@.eff_width == (bdt.bit_width_spec() - tz) as u32,
        forall|bb: Seq<nat>, pos: int|
            is_bits(bb) && 0 <= pos
            && pos + (final(writer).bits().len() - old(writer).bits().len()) <= bb.len()
            && bb.subrange(pos, pos + (final(writer).bits().len() - old(writer).bits().len()))
                =~= final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int)
            ==> #[trigger] decode_float_transform_meta_rev0_spec(bb, pos, bdt, has_nan_nd)
                == Some((res@, pos + (final(writer).bits().len() - old(writer).bits().len()))),
{
    let ghost p0 = writer.bits().len() as int;
    let tb = tz_hdr_bits_rev0(bdt);
    let eb = exp_bits(bdt);
    writer.write_bit(false);
    if tz > 0 {
        writer.write_bit(true);
        writer.write_bits((tz - 1) as u64, tb);
        proof { lemma_bits_of((tz - 1) as nat, tb as nat); }
    } else {
        writer.write_bit(false);
    }
    let ghost b_tz = writer.bits();
    let ghost p1_rel = b_tz.len() as int - p0;
    if e_min > 0 {
        writer.write_bit(true);
        writer.write_bits(e_min as u64, eb);
        proof { lemma_bits_of(e_min as nat, eb as nat); }
    } else {
        writer.write_bit(false);
    }
    let ghost b_em = writer.bits();
    let ghost p2_rel = b_em.len() as int - p0;
    if has_nan_nd {
        writer.write_bit(true);
    }
    let ghost cw = writer.bits().subrange(p0, writer.bits().len() as int);
    let ghost fmeta = FloatTransformMeta {
        eff_width: (bdt.bit_width_spec() - tz) as u32,
        tz,
        e_min,
        all_nans_canonical: true,
        is_decimal_scale: false,
        all_ulp_zero: true,
        scale_bits: 0,
        is_sign_mag: false,
    };
    proof {
        assert(cw.len() == p2_rel + if has_nan_nd { 1int } else { 0int });
        assert(cw[0] == 0nat);
        assert(cw[1] == if tz > 0 { 1nat } else { 0nat });
        if tz > 0 {
            assert(cw.subrange(2, 2 + (tb as int)) =~= bits_of((tz - 1) as nat, tb as nat));
        }
        assert(cw[p1_rel] == if e_min > 0 { 1nat } else { 0nat });
        if e_min > 0 {
            assert(cw.subrange(p1_rel + 1, p1_rel + 1 + (eb as int)) =~= bits_of(e_min as nat, eb as nat));
        }
        if has_nan_nd {
            assert(cw[p2_rel] == 1nat);
        }
        assert forall|bb: Seq<nat>, pos: int|
            is_bits(bb) && 0 <= pos && pos + cw.len() <= bb.len()
            && bb.subrange(pos, pos + cw.len()) =~= cw
        implies #[trigger] decode_float_transform_meta_rev0_spec(bb, pos, bdt, has_nan_nd)
            == Some((fmeta, pos + cw.len()))
        by {
            lemma_tz_squeeze_hdr_decode(bb, pos, cw, p1_rel, p2_rel, bdt, tz, e_min, has_nan_nd, fmeta);
        };
    }
    Ghost(fmeta)
}

/// Helper: write `IntMult` GCD header bits and prove decoding.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(120))]
fn write_int_gcd_hdr_rev0_exec(
    writer: &mut BitWriter,
    orig_eff_width: u32,
    chunk_int_mult: Option<u64>,
    gcd_meta: Option<(i64, u64, u32)>,
)
    requires
        old(writer).wf(),
        1 <= orig_eff_width <= 64,
        match gcd_meta {
            Some((base, mult, qw)) =>
                in_signed_width(base, orig_eff_width)
                && 2 <= qw <= orig_eff_width
                && mult >= 2,
            None => true,
        },
    ensures
        final(writer).wf(),
        old(writer).bits().len() <= final(writer).bits().len(),
        final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
        forall|bb: Seq<nat>, pos: int|
            is_bits(bb) && 0 <= pos
            && pos + (final(writer).bits().len() - old(writer).bits().len()) <= bb.len()
            && bb.subrange(pos, pos + (final(writer).bits().len() - old(writer).bits().len()))
                =~= final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int)
            ==> #[trigger] decode_lossless_int_gcd_rev0_spec(bb, pos, false, orig_eff_width, chunk_int_mult)
                == Some((gcd_meta, pos + (final(writer).bits().len() - old(writer).bits().len()))),
{
    let ghost p0 = writer.bits().len() as int;
    match gcd_meta {
        None => {
            writer.write_bit(false);
            let ghost cw = writer.bits().subrange(p0, writer.bits().len() as int);
            proof {
                assert forall|bb: Seq<nat>, pos: int|
                    is_bits(bb) && 0 <= pos && pos + cw.len() <= bb.len()
                    && bb.subrange(pos, pos + cw.len()) =~= cw
                implies #[trigger] decode_lossless_int_gcd_rev0_spec(bb, pos, false, orig_eff_width, chunk_int_mult)
                    == Some((None, pos + cw.len()))
                by {
                    reveal(decode_lossless_int_gcd_rev0_spec);
                    assert(bb[pos] == cw[0]);
                };
            }
        }
        Some((base, mult, qw)) => {
            writer.write_bit(true);
            #[cfg_attr(verus_only, verifier::truncate)]
            let base_u: u64 = base as u64;
            proof {
                if orig_eff_width < 64 {
                    assert((1u64 << orig_eff_width) >= 1u64) by (bit_vector)
                        requires orig_eff_width < 64u32;
                }
            }
            let wm: u64 = if orig_eff_width == 64 { u64::MAX } else { (1u64 << orig_eff_width) - 1u64 };
            let base_masked = base_u & wm;
            writer.write_bits(base_masked, orig_eff_width);
            proof { lemma_bits_of(base_masked as nat, orig_eff_width as nat); }
            let ghost b_base = writer.bits();
            let ghost p_qw = b_base.len() as int - p0;
            write_unsigned_subexp(writer, (qw - 2) as u64, 3, 6);
            let ghost b_qw = writer.bits();
            let ghost p_m = b_qw.len() as int - p0;
            match chunk_int_mult {
                Some(cm) => {
                    if mult == cm {
                        writer.write_bit(true);
                    } else {
                        writer.write_bit(false);
                        write_unsigned_subexp(writer, mult - 2, 4, 64);
                    }
                }
                None => {
                    write_unsigned_subexp(writer, mult - 2, 4, 64);
                }
            }
            let ghost cw = writer.bits().subrange(p0, writer.bits().len() as int);
            proof {
                assert(p_qw == 1 + (orig_eff_width as int));
                assert(cw[0] == 1nat);
                assert(cw.subrange(1, p_qw) =~= bits_of(base_masked as nat, orig_eff_width as nat));
                assert(cw.subrange(p_qw, p_m) =~= unsigned_subexp_bits((qw - 2) as u64, 3, 6));
                match chunk_int_mult {
                    Some(cm) => {
                        assert(cw[p_m] == if mult == cm { 1nat } else { 0nat });
                        if mult != cm {
                            assert(cw.subrange(p_m + 1, cw.len() as int) =~= unsigned_subexp_bits((mult - 2) as u64, 4, 64));
                        }
                    }
                    None => {
                        assert(cw.subrange(p_m, cw.len() as int) =~= unsigned_subexp_bits((mult - 2) as u64, 4, 64));
                    }
                }
                assert forall|bb: Seq<nat>, pos: int|
                    is_bits(bb) && 0 <= pos && pos + cw.len() <= bb.len()
                    && bb.subrange(pos, pos + cw.len()) =~= cw
                implies #[trigger] decode_lossless_int_gcd_rev0_spec(bb, pos, false, orig_eff_width, chunk_int_mult)
                    == Some((Some((base, mult, qw)), pos + cw.len()))
                by {
                    reveal(decode_lossless_int_gcd_rev0_spec);
                    assert(bb[pos] == cw[0]);
                    assert(bb.subrange(pos + 1, pos + p_qw) =~= cw.subrange(1, p_qw));
                    if orig_eff_width < 64 {
                        crate::bitstream::lemma_pow2_eq_u64_shift(orig_eff_width);
                        assert(base_masked < (1u64 << orig_eff_width)) by (bit_vector)
                            requires base_masked == (base_u & wm), wm == ((1u64 << orig_eff_width) - 1u64), 1u32 <= orig_eff_width < 64u32;
                        assert((base_masked as nat) < vstd::arithmetic::power2::pow2(orig_eff_width as nat));
                    } else {
                        vstd::arithmetic::power2::lemma2_to64();
                        assert((base_masked as nat) < vstd::arithmetic::power2::pow2(64nat));
                    }
                    lemma_wbits_bits_of(bb, pos + 1, base_masked, orig_eff_width as nat);
                    vstd::arithmetic::div_mod::lemma_small_mod(
                        base_masked as nat, vstd::arithmetic::power2::pow2(orig_eff_width as nat),
                    );
                    assert(wbits(bb, pos + 1, orig_eff_width as nat) == base_masked as nat);
                    assert(sign_extend_spec(base_masked, orig_eff_width) == base) by {
                        if orig_eff_width == 64 {
                            assert(base_masked == base_u) by (bit_vector)
                                requires base_masked == (base_u & wm), wm == u64::MAX;
                            assert(((base as u64) as i64) == base) by (bit_vector);
                        } else {
                            let s = (64 - orig_eff_width) as u32;
                            assert(sign_extend_spec(base_u, orig_eff_width) == (((base_u << s) as i64) >> s));
                            assert(sign_extend_spec(base_masked, orig_eff_width) == (((base_masked << s) as i64) >> s));
                            assert((((base_masked << s) as i64) >> s) == (((base_u << s) as i64) >> s)) by (bit_vector)
                                requires
                                    1u32 <= orig_eff_width < 64u32,
                                    s == (64u32 - orig_eff_width),
                                    wm == ((1u64 << orig_eff_width) - 1u64),
                                    base_masked == (base_u & wm);
                        }
                    };
                    assert(bb.subrange(pos + p_qw, pos + p_m) =~= cw.subrange(p_qw, p_m));
                    vstd::arithmetic::power2::lemma2_to64();
                    lemma_unsigned_subexp_prefix_roundtrip(bb, pos + p_qw, (qw - 2) as u64, 3, 6);
                    match chunk_int_mult {
                        Some(cm) => {
                            assert(bb[pos + p_m] == cw[p_m]);
                            if mult != cm {
                                assert(bb.subrange(pos + p_m + 1, pos + cw.len()) =~= cw.subrange(p_m + 1, cw.len() as int));
                                lemma_unsigned_subexp_prefix_roundtrip(bb, pos + p_m + 1, (mult - 2) as u64, 4, 64);
                            }
                        }
                        None => {
                            assert(bb.subrange(pos + p_m, pos + cw.len()) =~= cw.subrange(p_m, cw.len() as int));
                            lemma_unsigned_subexp_prefix_roundtrip(bb, pos + p_m, (mult - 2) as u64, 4, 64);
                        }
                    }
                };
            }
        }
    }
}

#[cfg_attr(verus_only, verifier::rlimit(80))]
fn prep_lossless_float_tz_exec(
    raw_perm: &[u64],
    valid: &[bool],
    bdt: Dtype,
    tz: u32,
    e_min: u32,
) -> (res: Option<Vec<i64>>)
    requires
        bdt.is_float_spec(),
        valid@.len() == raw_perm@.len(),
        tz <= mantissa_bits_spec(bdt),
        (e_min as u64) < (1u64 << exp_bits_spec(bdt)),
        forall|t: int| 0 <= t < raw_perm@.len() ==>
            (#[trigger] raw_perm@[t] & bdt.width_mask_spec()) == raw_perm@[t],
    ensures
        match res {
            Some(init_vals) => {
                let eff_w = (bdt.bit_width_spec() - tz) as u32;
                let fmeta = FloatTransformMeta {
                    eff_width: eff_w, tz, e_min,
                    all_nans_canonical: true, is_decimal_scale: false,
                    all_ulp_zero: true, scale_bits: 0, is_sign_mag: false,
                };
                init_vals@.len() == raw_perm@.len()
                && forall|t: int| 0 <= t < raw_perm@.len() && valid@[t] ==> (
                    in_signed_width(init_vals@[t], eff_w)
                    && float_inverse_at_spec(
                        init_vals@, valid@, bdt, NodataValue::None, fmeta,
                        Seq::empty(), Seq::empty(), Seq::empty(), t,
                    ) == Some(raw_perm@[t])
                )
            }
            None => true,
        },
{
    let n = raw_perm.len();
    let w = bdt.bit_width();
    let mb = mantissa_bits(bdt);
    let eb = exp_bits(bdt);
    let eff_width = w - tz;
    let w1: u32 = w - 1;
    proof {
        assert((1u64 << w1) >= 1u64) by (bit_vector) requires w1 < 64u32;
    }
    let mag_mask: u64 = (1u64 << w1) - 1u64;
    let m_eff: u32 = mb - tz;
    proof {
        if e_min > 0 {
            assert(((e_min as u64) << m_eff) >= 1u64) by (bit_vector)
                requires e_min > 0u32, (e_min as u64) < (1u64 << eb),
                    (eb == 5u32 && m_eff <= 10u32)
                    || (eb == 8u32 && m_eff <= 23u32)
                    || (eb == 11u32 && m_eff <= 52u32);
        }
    }
    let offset_s: u64 = if e_min > 0 { ((e_min as u64) << m_eff) - 1u64 } else { 0u64 };
    let mut init_vals: Vec<i64> = Vec::with_capacity(n);
    let mut k: usize = 0;
    while k < n
        invariant
            0 <= k <= n,
            n == raw_perm@.len(),
            valid@.len() == n,
            init_vals@.len() == k,
            bdt.is_float_spec(),
            w == bdt.bit_width_spec(),
            mb == mantissa_bits_spec(bdt),
            eb == exp_bits_spec(bdt),
            tz <= mb,
            (e_min as u64) < (1u64 << eb),
            w1 == (w - 1) as u32,
            mag_mask == ((1u64 << w1) - 1u64),
            m_eff == (mb - tz) as u32,
            offset_s == (if e_min > 0 { (((e_min as u64) << m_eff) - 1) as u64 } else { 0u64 }),
            eff_width == (w - tz) as u32,
            forall|t: int| 0 <= t < n ==> (#[trigger] raw_perm@[t] & bdt.width_mask_spec()) == raw_perm@[t],
            forall|t: int| 0 <= t < k && valid@[t] ==> (
                in_signed_width(init_vals@[t], eff_width)
                && ({
                    let fmeta = FloatTransformMeta {
                        eff_width, tz, e_min,
                        all_nans_canonical: true, is_decimal_scale: false,
                        all_ulp_zero: true, scale_bits: 0, is_sign_mag: false,
                    };
                    float_inverse_at_spec(
                        init_vals@, valid@, bdt, NodataValue::None, fmeta,
                        Seq::empty(), Seq::empty(), Seq::empty(), t,
                    ) == Some(raw_perm@[t])
                })
            ),
        decreases n - k,
    {
        if valid[k] {
            let r = raw_perm[k];
            let sign = (r >> w1) & 1u64;
            let mag = r & mag_mask;
            let mag_s = mag >> tz;
            if (mag_s << tz) != mag || (mag_s != 0 && mag_s <= offset_s) {
                return None;
            }
            let mag_sq: u64 = if mag_s == 0 { 0u64 } else { mag_s - offset_s };
            #[cfg_attr(verus_only, verifier::truncate)]
            let mag_sq_i: i64 = mag_sq as i64;
            let mapped: i64 = if sign == 0 { mag_sq_i } else { !mag_sq_i };
            proof {
                lemma_tz_squeeze_elem_roundtrip(r, bdt, tz, e_min);
            }
            init_vals.push(mapped);
        } else {
            init_vals.push(0i64);
        }
        k += 1;
    }
    Some(init_vals)
}

#[cfg_attr(verus_only, verifier::rlimit(80))]
fn prep_lossless_int_vals_exec(
    raw_perm: &[u64],
    valid: &[bool],
    dt: Rev0Dtype,
    bdt: Dtype,
    gcd_hint: Option<(i64, u64, u32)>,
) -> (res: Option<(Vec<i64>, Option<(i64, u64, u32)>, u32)>)
    requires
        dt == Rev0Dtype::from_base_dtype_spec(bdt),
        !bdt.is_float_spec(),
        valid@.len() == raw_perm@.len(),
    ensures
        match res {
            Some((init_vals, gcd_out, eff_width)) => {
                let w = bdt.bit_width_spec();
                init_vals@.len() == raw_perm@.len()
                && 1 <= eff_width <= w
                && (forall|t: int| 0 <= t < raw_perm@.len() && valid@[t] ==>
                    in_signed_width(init_vals@[t], eff_width))
                && match gcd_out {
                    Some((base, mult, qw)) => {
                        let base_u: u64 = base as u64;
                        in_signed_width(base, w)
                        && 2 <= qw <= w
                        && mult >= 2
                        && eff_width == qw
                        && (raw_perm@.len() > 0 && valid@[0] ==> init_vals@[0] == 0i64)
                        && forall|t: int| 0 <= t < raw_perm@.len() && valid@[t] ==> ({
                            let qu: u64 = init_vals@[t] as u64;
                            let prod: u64 = (((qu as int) * (mult as int)) % 0x1_0000_0000_0000_0000int) as u64;
                            let sum: u64 = (((base_u as int) + (prod as int)) % 0x1_0000_0000_0000_0000int) as u64;
                            sign_extend_spec(sum, w) == int_raw_to_signed_rev0_spec(dt, raw_perm@[t])
                        })
                    }
                    None => eff_width == w
                        && forall|t: int| 0 <= t < raw_perm@.len() && valid@[t] ==>
                            init_vals@[t] == int_raw_to_signed_rev0_spec(dt, raw_perm@[t]),
                }
            }
            None => true,
        },
{
    proof { lemma_rev0_dtype_base_props(bdt); }
    let n = raw_perm.len();
    let w = bdt.bit_width();
    let valid_gcd: Option<(i64, u64, u32)> = match gcd_hint {
        Some((base, mult, qw)) => {
            #[cfg_attr(verus_only, verifier::truncate)]
            let bu: u64 = base as u64;
            if qw >= 2 && qw <= w && mult >= 2 && sign_extend(bu, w) == base {
                Some((base, mult, qw))
            } else {
                None
            }
        }
        None => None,
    };
    if let Some((base, mult, qw)) = valid_gcd {
        let mut q_vals: Vec<i64> = Vec::with_capacity(n);
        #[cfg_attr(verus_only, verifier::truncate)]
        let base_u: u64 = base as u64;
        let mut ok = true;
        let mut k: usize = 0;
        while k < n && ok
            invariant
                0 <= k <= n,
                n == raw_perm@.len(),
                valid@.len() == n,
                ok ==> q_vals@.len() == k,
                dt.is_canonical_spec(),
                dt.bit_width_spec() == w,
                w == bdt.bit_width_spec(),
                2 <= qw <= w,
                mult >= 2,
                base_u == (base as u64),
                ok && k > 0 && valid@[0] ==> q_vals@[0] == 0i64,
                ok ==> forall|t: int| 0 <= t < k && valid@[t] ==> (
                    in_signed_width(q_vals@[t], qw)
                    && ({
                        let qu: u64 = q_vals@[t] as u64;
                        let prod: u64 = (((qu as int) * (mult as int)) % 0x1_0000_0000_0000_0000int) as u64;
                        let sum: u64 = (((base_u as int) + (prod as int)) % 0x1_0000_0000_0000_0000int) as u64;
                        sign_extend_spec(sum, w) == int_raw_to_signed_rev0_spec(dt, raw_perm@[t])
                    })
                ),
            decreases n - k,
        {
            if valid[k] {
                let s = int_raw_to_signed_rev0(dt, raw_perm[k]);
                let diff: i128 = (s as i128) - (base as i128);
                let m128: i128 = mult as i128;
                if diff % m128 != 0 {
                    ok = false;
                } else {
                    let q128 = diff / m128;
                    if q128 < (i64::MIN as i128) || q128 > (i64::MAX as i128) {
                        ok = false;
                    } else {
                        let q = q128 as i64;
                        #[cfg_attr(verus_only, verifier::truncate)]
                        let qu: u64 = q as u64;
                        let in_w = sign_extend(qu, qw) == q;
                        let prod_u = qu.wrapping_mul(mult);
                        let sum_u = base_u.wrapping_add(prod_u);
                        let recon = sign_extend(sum_u, w);
                        if !in_w || recon != s || (k == 0 && q != 0) {
                            ok = false;
                        } else {
                            q_vals.push(q);
                        }
                    }
                }
            } else {
                q_vals.push(0i64);
            }
            k += 1;
        }
        if ok {
            Some((q_vals, Some((base, mult, qw)), qw))
        } else {
            None
        }
    } else {
        let mut init_vals: Vec<i64> = Vec::with_capacity(n);
        let mut k: usize = 0;
        while k < n
            invariant
                0 <= k <= n,
                n == raw_perm@.len(),
                valid@.len() == n,
                init_vals@.len() == k,
                dt.is_canonical_spec(),
                dt.bit_width_spec() == w,
                w == bdt.bit_width_spec(),
                forall|t: int| 0 <= t < k && valid@[t] ==> (
                    in_signed_width(init_vals@[t], w)
                    && init_vals@[t] == int_raw_to_signed_rev0_spec(dt, raw_perm@[t])
                ),
            decreases n - k,
        {
            if valid[k] {
                init_vals.push(int_raw_to_signed_rev0(dt, raw_perm[k]));
            } else {
                init_vals.push(0i64);
            }
            k += 1;
        }
        Some((init_vals, None, w))
    }
}

fn build_lossless_lp_masks_exec(
    raw_perm: &[u64],
    dt: Rev0Dtype,
    bdt: Dtype,
    nodata: NodataValue,
    dom_bg: Option<u64>,
) -> (res: Option<(bool, Vec<bool>, Option<u64>, Vec<bool>)>)
    requires
        dt == Rev0Dtype::from_base_dtype_spec(bdt),
    ensures
        match res {
            Some((has_nodata, nodata_valid, bg_raw, valid)) => {
                let n = raw_perm@.len();
                let chunk_has_nd = !matches!(nodata, NodataValue::None);
                let default_nd = default_nodata_bits_rev0_spec(dt, nodata);
                nodata_valid@.len() == n
                && valid@.len() == n
                && (!chunk_has_nd ==> !has_nodata)
                && (!has_nodata ==> nodata_valid@ =~= Seq::new(n, |_k: int| true))
                && (forall|k: int| 0 <= k < n && !nodata_valid@[k] ==> raw_perm@[k] == default_nd)
                && (forall|k: int| 0 <= k < n && valid@[k] ==> nodata_valid@[k])
                && match bg_raw {
                    Some(bg) => (bg & bdt.width_mask_spec()) == bg
                        && forall|k: int| 0 <= k < n && nodata_valid@[k] && !valid@[k] ==> raw_perm@[k] == bg,
                    None => forall|k: int| 0 <= k < n ==> valid@[k] == nodata_valid@[k],
                }
            }
            None => true,
        },
{
    proof { lemma_rev0_dtype_base_props(bdt); }
    let n = raw_perm.len();
    let wm = bdt.width_mask();
    let chunk_has_nd = !matches!(nodata, NodataValue::None);
    let default_nd = default_nodata_bits_rev0(dt, nodata);
    let mut nodata_valid: Vec<bool> = Vec::with_capacity(n);
    let mut has_nodata = false;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == raw_perm@.len(),
            nodata_valid@.len() == i,
            !chunk_has_nd ==> !has_nodata,
            !has_nodata ==> forall|k: int| 0 <= k < i ==> nodata_valid@[k],
            forall|k: int| 0 <= k < i && !nodata_valid@[k] ==> raw_perm@[k] == default_nd,
        decreases n - i,
    {
        let r = raw_perm[i];
        let is_nd = chunk_has_nd && nodata.is_nodata_raw(bdt, r);
        if is_nd {
            if r != default_nd {
                return None;
            }
            has_nodata = true;
            nodata_valid.push(false);
        } else {
            nodata_valid.push(true);
        }
        i += 1;
    }
    let bg_raw: Option<u64> = match dom_bg {
        Some(bg) => Some(bg & wm),
        None => None,
    };
    let mut valid: Vec<bool> = Vec::with_capacity(n);
    let mut j: usize = 0;
    while j < n
        invariant
            0 <= j <= n,
            n == raw_perm@.len(),
            nodata_valid@.len() == n,
            valid@.len() == j,
            forall|k: int| 0 <= k < j && valid@[k] ==> nodata_valid@[k],
            match bg_raw {
                Some(bg) => forall|k: int| 0 <= k < j && nodata_valid@[k] && !valid@[k] ==> raw_perm@[k] == bg,
                None => forall|k: int| 0 <= k < j ==> valid@[k] == nodata_valid@[k],
            },
        decreases n - j,
    {
        let nv = nodata_valid[j];
        let fg = match bg_raw {
            Some(bg) => nv && raw_perm[j] != bg,
            None => nv,
        };
        valid.push(fg);
        j += 1;
    }
    proof {
        if !has_nodata {
            assert(nodata_valid@ =~= Seq::new(n as nat, |_k: int| true));
        }
        if let Some(bg) = bg_raw {
            let raw_bg = dom_bg.unwrap();
            let bwm = bdt.width_mask_spec();
            assert((bg & bwm) == bg) by (bit_vector)
                requires bg == (raw_bg & wm), wm == bwm;
        }
    }
    Some((has_nodata, nodata_valid, bg_raw, valid))
}

/// Constructively verified single-pass `Rev0ScMode::Lp` lossless sub-chunk encoder.
///
/// Covers all standard integer tiles (with optional `nodata`, `dom_bg`, `IntMult` GCD, and
/// `ShortGapKalman`) and `TotalOrderTzSqueeze` float tiles (with optional canonical-NaN `nodata`,
/// `dom_bg`, and `ShortGapKalman`). Returns `None` for rare modes (`SemanticCat`, `DecimalScale`,
/// `SignSplitCenteredMag`, non-canonical NaNs) so the caller can use `encode_fallback_subchunk_rev0_verified`.
proof fn lemma_prefix_trans(a: Seq<nat>, b: Seq<nat>, c: Seq<nat>)
    requires
        a.len() <= b.len() <= c.len(),
        b.subrange(0, a.len() as int) =~= a,
        c.subrange(0, b.len() as int) =~= b,
    ensures
        c.subrange(0, a.len() as int) =~= a,
{
}

proof fn lemma_subrange_of_prefix(a: Seq<nat>, b: Seq<nat>, lo: int, hi: int)
    requires
        0 <= lo <= hi <= a.len() <= b.len(),
        b.subrange(0, a.len() as int) =~= a,
    ensures
        b.subrange(lo, hi) =~= a.subrange(lo, hi),
{
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(120))]
pub(crate) fn encode_lossless_lp_subchunk_rev0_verified(
    raw_orig: &[u64],
    raw_perm: &[u64],
    origin: &[usize],
    clipped: &[usize],
    eff_shape: &[usize],
    full_strides: &[usize],
    hdr: &Rev0TileHdr,
    bdt: Dtype,
    hint: Rev0LosslessLpHint,
) -> (res: Option<Vec<u8>>)
    requires
        hdr.wf(),
        hdr.dtype == Rev0Dtype::from_base_dtype_spec(bdt),
        hdr.lossy_spec.is_none(),
        clipped@.len() == hdr.ndim,
        raw_orig@.len() as nat == shape_prod_spec(clipped@, clipped@.len() as int),
        raw_orig@.len() <= ((isize::MAX as usize) / 8),
        raw_perm@.len() == raw_orig@.len(),
        forall|j: int| 0 <= j < raw_perm@.len() ==>
            raw_perm@[j] == raw_orig@[crate::order::perm_to_orig_flat(clipped@, hdr.plan.perm@, j as nat) as int],
        effective_shape_from_seqs_spec(hdr.plan.perm@, hdr.plan.groups@, clipped@) == Some(eff_shape@),
        eff_shape@.len() <= 15,
        shape_prod_spec(eff_shape@, eff_shape@.len() as int) == raw_orig@.len() as nat,
        forall|i: int| 0 <= i < raw_orig@.len() ==>
            (#[trigger] raw_orig@[i] & bdt.width_mask_spec()) == raw_orig@[i],
        forall|i: int| 0 <= i < raw_orig@.len() ==>
            elem_post_clamp_rev0_spec(
                hdr.dtype, hdr.nodata,
                hdr.spec_view().cat_dict,
                hdr.valid_range,
                #[trigger] raw_orig@[i],
            ) == raw_orig@[i],
    ensures
        match res {
            Some(out) => spec_decode_one_subchunk_rev0(
                out@, origin@, clipped@, full_strides@, hdr.spec_view(),
            ) == Some(raw_orig@),
            None => true,
        },
{
    if let Some(cd) = &hdr.cat_dict {
        if cd.is_semantic_protected {
            return None;
        }
    }
    proof {
        lemma_rev0_dtype_base_props(bdt);
        lemma_raw_perm_masked(raw_orig@, raw_perm@, clipped@, hdr.plan.perm@, bdt.width_mask_spec());
    }
    let n = raw_perm.len();
    let w = bdt.bit_width();
    let chunk_has_nd = !matches!(hdr.nodata, NodataValue::None);
    let default_nd = default_nodata_bits_rev0(hdr.dtype, hdr.nodata);
    if (default_nd & bdt.width_mask()) != default_nd {
        return None;
    }

    // 1–2. Build `nodata_valid` & foreground `valid` masks (incorporating optional `dom_bg`).
    let (has_nodata, nodata_valid, bg_raw, valid) = match build_lossless_lp_masks_exec(
        raw_perm, hdr.dtype, bdt, hdr.nodata, hint.dom_bg,
    ) {
        Some(v) => v,
        None => return None,
    };

    // 3. Map foreground elements into signed `init_vals: Vec<i64>` of width `eff_width`.
    let is_float = bdt.is_float();
    let mut tz_out: u32 = 0;
    let mut emin_out: u32 = 0;
    let mut orig_eff_width: u32 = w;
    let mut gcd_out: Option<(i64, u64, u32)> = None;
    let mut eff_width: u32 = w;
    let init_vals: Vec<i64> = if is_float {
        let (tz, e_min) = match hint.tz_squeeze {
            Some(p) => p,
            None => return None,
        };
        let mb = mantissa_bits(bdt);
        let eb = exp_bits(bdt);
        if tz > mb || (e_min as u64) >= (1u64 << eb) {
            return None;
        }
        tz_out = tz;
        emin_out = e_min;
        orig_eff_width = w - tz;
        eff_width = orig_eff_width;
        match prep_lossless_float_tz_exec(raw_perm, valid.as_slice(), bdt, tz, e_min) {
            Some(v) => v,
            None => return None,
        }
    } else {
        match prep_lossless_int_vals_exec(raw_perm, valid.as_slice(), hdr.dtype, bdt, hint.gcd_meta) {
            Some((v, g, ew)) => {
                gcd_out = g;
                eff_width = ew;
                v
            }
            None => return None,
        }
    };

    // 4. Write sub-chunk bitstream: ScMode::Lp + nodata + dom_bg + float/gcd hdr + sgk + LP cascade!
    let mut writer = BitWriter::with_capacity_bytes(64);
    write_sc_mode_rev0_exec(&mut writer, Rev0ScMode::Lp, chunk_has_nd);
    let ghost b1 = writer.bits();
    let ghost p1 = b1.len() as int;
    if chunk_has_nd {
        writer.write_bit(has_nodata);
    }
    let ghost b2 = writer.bits();
    let ghost p2 = b2.len() as int;
    if has_nodata {
        encode_mask(&mut writer, nodata_valid.as_slice(), eff_shape);
    }
    let ghost b3 = writer.bits();
    let ghost p3 = b3.len() as int;
    let ghost mut b_bg = writer.bits();
    match bg_raw {
        Some(bg) => {
            writer.write_bit(true);
            writer.write_bits(bg, w);
            proof {
                lemma_bits_of(bg as nat, w as nat);
                b_bg = writer.bits();
            }
            encode_mask(&mut writer, valid.as_slice(), eff_shape);
        }
        None => {
            writer.write_bit(false);
        }
    }
    let ghost b4 = writer.bits();
    let ghost p4 = b4.len() as int;
    let ghost mut fmeta_opt_ghost: Option<FloatTransformMeta> = None;
    if is_float {
        let has_nan_nd = has_nodata && matches!(hdr.nodata, NodataValue::FloatNaN);
        let fm = write_tz_squeeze_hdr_rev0_exec(&mut writer, bdt, tz_out, emin_out, has_nan_nd);
        proof { fmeta_opt_ghost = Some(fm@); }
    }
    let ghost b5 = writer.bits();
    let ghost p5 = b5.len() as int;
    if !is_float {
        write_int_gcd_hdr_rev0_exec(&mut writer, orig_eff_width, hdr.chunk_int_mult, gcd_out);
    }
    let ghost b6 = writer.bits();
    let ghost p6 = b6.len() as int;
    let sgk = if has_nodata { hint.short_gap_kalman } else { false };
    if has_nodata {
        writer.write_bit(sgk);
    }
    let ghost b7 = writer.bits();
    let ghost p7 = b7.len() as int;
    let skip_zero_corner = gcd_out.is_some() && n > 0 && valid[0];
    let ghost init_vals_seq = init_vals@;
    let valid_copy = crate::decoder::clone_bool_slice(valid.as_slice());
    let _ = encode_lp_cascade_rev0_verified(
        &mut writer,
        init_vals,
        valid_copy,
        eff_shape,
        eff_width,
        sgk,
        skip_zero_corner,
        hint.pass_hints.as_slice(),
        hint.layer_choices,
    );
    let ghost wbits_all = writer.bits();
    let out = writer.finish();
    if out.len() > usize::MAX / 8 {
        return None;
    }
    proof {
        let bb = bytes_bits(out@);
        lemma_bytes_bits(out@);
        lemma_finish_bits_exact(out@, wbits_all);
        // Chain prefix agreement step-by-step via `lemma_prefix_trans` (avoids Z3 `=~=` blowup).
        lemma_prefix_trans(b6, b7, wbits_all);
        lemma_prefix_trans(b5, b6, wbits_all);
        lemma_prefix_trans(b4, b5, wbits_all);
        lemma_prefix_trans(b3, b4, wbits_all);
        lemma_prefix_trans(b2, b3, wbits_all);
        lemma_prefix_trans(b1, b2, wbits_all);
        assert(bb.subrange(0, wbits_all.len() as int) =~= wbits_all);
        if chunk_has_nd {
            assert(wbits_all[p1] == wbits_all.subrange(0, p2)[p1]);
        }
        if has_nodata {
            lemma_subrange_of_prefix(b3, wbits_all, p2, p3);
        }
        if let Some(bg) = bg_raw {
            lemma_subrange_of_prefix(b_bg, b4, p3 + 1, p3 + 1 + (w as int));
            lemma_subrange_of_prefix(b4, wbits_all, p3 + 1, p3 + 1 + (w as int));
            lemma_subrange_of_prefix(b4, wbits_all, p3 + 1 + (w as int), p4);
            assert(b_bg[p3] == 1nat);
            assert(b4[p3] == b4.subrange(0, b_bg.len() as int)[p3]);
            assert(wbits_all[p3] == wbits_all.subrange(0, p4)[p3]);
        } else {
            assert(b4[p3] == 0nat);
            assert(wbits_all[p3] == wbits_all.subrange(0, p4)[p3]);
        }
        let has_nan_nd = has_nodata && matches!(hdr.nodata, NodataValue::FloatNaN);
        lemma_subrange_of_prefix(b5, wbits_all, p4, p5);
        lemma_subrange_of_prefix(wbits_all, bb, p4, p5);
        lemma_subrange_of_prefix(b6, wbits_all, p5, p6);
        lemma_subrange_of_prefix(wbits_all, bb, p5, p6);
        if has_nodata { assert(wbits_all[p6] == b7[p6]); }
        lemma_subrange_of_prefix(wbits_all, bb, p7, wbits_all.len() as int);
        let dec_casc = decode_lp_cascade_rev0_spec(
            bb, p7, eff_shape@, valid@, eff_width, sgk, skip_zero_corner,
        );
        assert(dec_casc.is_some());
        let (rv0, p8) = dec_casc.unwrap();
        assert(p8 == wbits_all.len() as int);
        assert(rv0.len() == n);
        assert(eq_on_valid(rv0, init_vals_seq, valid@));
        if is_float {
            let fmeta = fmeta_opt_ghost.unwrap();
            assert(decode_float_transform_meta_rev0_spec(bb, p4, bdt, has_nan_nd) == Some((fmeta, p5)));
        } else {
            assert(decode_lossless_int_gcd_rev0_spec(bb, p5, false, orig_eff_width, hdr.chunk_int_mult)
                == Some((gcd_out, p6)));
        }
        lemma_lossless_lp_subchunk_finish_decode(
            out@, wbits_all, p1, p2, p3, p4, p5, p6, p7,
            raw_orig@, raw_perm@, nodata_valid@, valid@, init_vals_seq, rv0,
            default_nd, has_nodata, has_nan_nd,
            bg_raw, fmeta_opt_ghost, orig_eff_width,
            gcd_out, eff_width, sgk, skip_zero_corner,
            origin@, clipped@, eff_shape@, full_strides@, hdr.spec_view(), bdt,
        );
    }
    Some(out)
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
proof fn lemma_lossless_lp_body_decode(
    bb: Seq<nat>,
    p1: int,
    p2: int,
    p3: int,
    p4: int,
    p5: int,
    p6: int,
    p7: int,
    p8: int,
    n: usize,
    eff_shape: Seq<usize>,
    dt: Rev0Dtype,
    nodata: NodataValue,
    cat_dict: Option<crate::rev0_categorical::Rev0CategoricalDictView>,
    chunk_int_mult: Option<u64>,
    has_nodata: bool,
    nodata_valid: Seq<bool>,
    bg_raw: Option<u64>,
    valid: Seq<bool>,
    fh: crate::rev0_subchunk::LosslessFloatHdrSpec,
    gcd_out: Option<(i64, u64, u32)>,
    eff_width: u32,
    sgk: bool,
    skip_zero_corner: bool,
    rv0: Seq<i64>,
    raw_perm: Seq<u64>,
)
    requires
        0 <= p1 <= p2 <= p3 <= p4 <= p5 <= p6 <= p7 <= p8 <= bb.len(),
        nodata_valid.len() == n,
        valid.len() == n,
        rv0.len() == n,
        raw_perm.len() == n,
        match cat_dict { Some(cd) => !cd.is_semantic_protected, None => true },
        matches!(nodata, NodataValue::None) ==> (!has_nodata && p2 == p1),
        !matches!(nodata, NodataValue::None) ==> (p2 == p1 + 1 && (bb[p1] != 0) == has_nodata),
        has_nodata ==> decode_mask_spec(bb, p2, n as nat, eff_shape) == Some((nodata_valid, p3)),
        !has_nodata ==> (p3 == p2 && nodata_valid =~= Seq::new(n as nat, |_k: int| true)),
        match bg_raw {
            Some(bg) => {
                let w = dt.bit_width_spec();
                let wm = dt.width_mask_spec();
                bb[p3] != 0
                && p3 + 1 + (w as int) <= p4
                && ((wbits(bb, p3 + 1, w as nat) as u64) & wm) == bg
                && decode_mask_spec(bb, p3 + 1 + (w as int), n as nat, eff_shape) == Some((valid, p4))
                && fg_subset_cont_loop_spec(valid, nodata_valid, 0)
            }
            None => bb[p3] == 0 && p4 == p3 + 1 && valid =~= nodata_valid,
        },
        decode_lossless_float_hdr_rev0_spec(
            bb, p4, n, eff_shape, dt, has_nodata, nodata, nodata_valid, valid,
        ) == Some((fh, p5)),
        decode_lossless_int_gcd_rev0_spec(
            bb, p5, dt.is_float_spec(), fh.orig_eff_width, chunk_int_mult,
        ) == Some((gcd_out, p6)),
        eff_width == match gcd_out { Some((_, _, qw)) => qw, None => fh.orig_eff_width },
        skip_zero_corner == (gcd_out.is_some() && n > 0 && valid[0]),
        has_nodata ==> (p7 == p6 + 1 && (bb[p6] != 0) == sgk),
        !has_nodata ==> (p7 == p6 && !sgk),
        decode_lp_cascade_rev0_spec(
            bb, p7, eff_shape, valid, eff_width, sgk, skip_zero_corner,
        ) == Some((rv0, p8)),
        ({
            let recon_vals = match gcd_out {
                Some((base, mult, _)) => invert_int_gcd_scale_rev0_spec(rv0, valid, base, mult, fh.orig_eff_width),
                None => rv0,
            };
            let def_nd = default_nodata_bits_rev0_spec(dt, nodata);
            let bg_or_nd: u64 = match bg_raw { Some(b) => b, None => def_nd };
            let wm = dt.width_mask_spec();
            let none_co = Seq::new(n as nat, |_k: int| None::<u64>);
            match fh.float_meta_opt {
                Some((fdt, fmeta)) => {
                    let fmeta_fg = FloatTransformMeta { all_nans_canonical: true, ..fmeta };
                    fmeta.all_nans_canonical
                    && float_inverse_seq_rev0_spec(
                        recon_vals, valid, fdt, NodataValue::None, fmeta_fg,
                        Seq::empty(), fh.ulp_errs, fh.float_signs,
                    ).is_some()
                    && assemble_lossless_float_loop_spec(
                        nodata_valid, false, fh.nan_payloads, none_co, valid, bg_or_nd,
                        float_inverse_seq_rev0_spec(
                            recon_vals, valid, fdt, NodataValue::None, fmeta_fg,
                            Seq::empty(), fh.ulp_errs, fh.float_signs,
                        ).unwrap(),
                        def_nd, wm, 0, 0, n, Seq::empty(),
                    ) == Some(raw_perm)
                }
                None => forall|t: int| 0 <= t < n ==> (
                    if !nodata_valid[t] {
                        (def_nd & wm) == raw_perm[t]
                    } else if !valid[t] {
                        (bg_or_nd & wm) == raw_perm[t]
                    } else {
                        int_signed_to_raw_rev0_spec(dt, recon_vals[t]) == raw_perm[t]
                    }
                ),
            }
        }),
    ensures
        decode_lossless_lp_subchunk_rev0_spec(
            bb, p1, n, eff_shape, dt, nodata, cat_dict, chunk_int_mult,
        ) == Some((raw_perm, p8)),
{
    reveal(decode_lossless_lp_subchunk_rev0_spec);
    let none_co = Seq::new(n as nat, |_k: int| None::<u64>);
    lemma_has_any_some_all_none(none_co, 0);
    let cont_valid = Seq::new(n as nat, |k: int| nodata_valid[k] && none_co[k].is_none());
    assert(cont_valid =~= nodata_valid);
    let dec = decode_lossless_lp_subchunk_rev0_spec(
        bb, p1, n, eff_shape, dt, nodata, cat_dict, chunk_int_mult,
    );
    assert(dec.is_some());
    assert(dec.unwrap().1 == p8);
    assert(dec.unwrap().0 =~= raw_perm);
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(40))]
proof fn lemma_lp_float_values_eq(
    rv0: Seq<i64>,
    init_vals_seq: Seq<i64>,
    nodata_valid: Seq<bool>,
    valid: Seq<bool>,
    raw_perm: Seq<u64>,
    bdt: Dtype,
    fmeta: FloatTransformMeta,
    bg_or_nd: u64,
    default_nd: u64,
    wm_r: u64,
    n: usize,
)
    requires
        bdt.is_float_spec(),
        fmeta.wf(bdt),
        !fmeta.is_decimal_scale && !fmeta.is_sign_mag && fmeta.all_nans_canonical,
        wm_r == bdt.width_mask_spec(),
        rv0.len() == n && init_vals_seq.len() == n && nodata_valid.len() == n
            && valid.len() == n && raw_perm.len() == n,
        eq_on_valid(rv0, init_vals_seq, valid),
        forall|t: int| 0 <= t < n ==> (#[trigger] raw_perm[t] & wm_r) == raw_perm[t],
        forall|t: int| 0 <= t < n && !nodata_valid[t] ==> raw_perm[t] == default_nd,
        forall|t: int| 0 <= t < n && nodata_valid[t] && !valid[t] ==> raw_perm[t] == bg_or_nd,
        (default_nd & wm_r) == default_nd,
        (bg_or_nd & wm_r) == bg_or_nd,
        forall|t: int| 0 <= t < n && valid[t] ==>
            float_inverse_at_spec(
                init_vals_seq, valid, bdt, NodataValue::None, fmeta,
                Seq::empty(), Seq::empty(), Seq::empty(), t,
            ) == Some(raw_perm[t]),
    ensures
        ({
            let fmeta_fg = FloatTransformMeta { all_nans_canonical: true, ..fmeta };
            let none_co = Seq::new(n as nat, |_k: int| None::<u64>);
            float_inverse_seq_rev0_spec(
                rv0, valid, bdt, NodataValue::None, fmeta_fg,
                Seq::empty(), Seq::empty(), Seq::empty(),
            ).is_some()
            && assemble_lossless_float_loop_spec(
                nodata_valid, false, Seq::empty(), none_co, valid, bg_or_nd,
                float_inverse_seq_rev0_spec(
                    rv0, valid, bdt, NodataValue::None, fmeta_fg,
                    Seq::empty(), Seq::empty(), Seq::empty(),
                ).unwrap(),
                default_nd, wm_r, 0, 0, n, Seq::empty(),
            ) == Some(raw_perm)
        }),
{
    reveal(eq_on_valid);
    let fmeta_fg = FloatTransformMeta { all_nans_canonical: true, ..fmeta };
    assert(fmeta_fg == fmeta);
    assert forall|t: int| 0 <= t < n implies
        #[trigger] float_inverse_at_spec(
            rv0, valid, bdt, NodataValue::None, fmeta_fg,
            Seq::empty(), Seq::empty(), Seq::empty(), t,
        ).is_some()
        && (valid[t] ==> float_inverse_at_spec(
            rv0, valid, bdt, NodataValue::None, fmeta_fg,
            Seq::empty(), Seq::empty(), Seq::empty(), t,
        ) == Some(raw_perm[t]))
    by {
        if valid[t] {
            assert(rv0[t] == init_vals_seq[t]);
        }
    };
    reveal(float_inverse_seq_rev0_spec);
    let fg_raw = float_inverse_seq_rev0_spec(
        rv0, valid, bdt, NodataValue::None, fmeta_fg,
        Seq::empty(), Seq::empty(), Seq::empty(),
    ).unwrap();
    let none_co = Seq::new(n as nat, |_k: int| None::<u64>);
    assert(raw_perm.subrange(0, 0) =~= Seq::<u64>::empty());
    lemma_assemble_lossless_float_canonical(
        nodata_valid, none_co, valid, bg_or_nd, fg_raw, default_nd, wm_r, raw_perm, 0, n,
    );
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(40))]
proof fn lemma_lp_int_values_eq(
    rv0: Seq<i64>,
    init_vals_seq: Seq<i64>,
    nodata_valid: Seq<bool>,
    valid: Seq<bool>,
    raw_perm: Seq<u64>,
    dt: Rev0Dtype,
    bdt: Dtype,
    gcd_out: Option<(i64, u64, u32)>,
    bg_or_nd: u64,
    default_nd: u64,
    wm_r: u64,
    n: usize,
)
    requires
        dt == Rev0Dtype::from_base_dtype_spec(bdt),
        !bdt.is_float_spec(),
        wm_r == bdt.width_mask_spec(),
        rv0.len() == n && init_vals_seq.len() == n && nodata_valid.len() == n
            && valid.len() == n && raw_perm.len() == n,
        eq_on_valid(rv0, init_vals_seq, valid),
        forall|t: int| 0 <= t < n ==> (#[trigger] raw_perm[t] & wm_r) == raw_perm[t],
        forall|t: int| 0 <= t < n && !nodata_valid[t] ==> raw_perm[t] == default_nd,
        forall|t: int| 0 <= t < n && nodata_valid[t] && !valid[t] ==> raw_perm[t] == bg_or_nd,
        (default_nd & wm_r) == default_nd,
        (bg_or_nd & wm_r) == bg_or_nd,
        match gcd_out {
            Some((base, mult, _)) => {
                let base_u: u64 = base as u64;
                forall|t: int| 0 <= t < n && valid[t] ==> ({
                    let qu: u64 = init_vals_seq[t] as u64;
                    let prod: u64 = (((qu as int) * (mult as int)) % 0x1_0000_0000_0000_0000int) as u64;
                    let sum: u64 = (((base_u as int) + (prod as int)) % 0x1_0000_0000_0000_0000int) as u64;
                    sign_extend_spec(sum, bdt.bit_width_spec()) == int_raw_to_signed_rev0_spec(dt, raw_perm[t])
                })
            }
            None => forall|t: int| 0 <= t < n && valid[t] ==>
                init_vals_seq[t] == int_raw_to_signed_rev0_spec(dt, raw_perm[t]),
        },
    ensures
        ({
            let recon_vals = match gcd_out {
                Some((base, mult, _)) => invert_int_gcd_scale_rev0_spec(rv0, valid, base, mult, bdt.bit_width_spec()),
                None => rv0,
            };
            forall|t: int| 0 <= t < n ==> (
                if !nodata_valid[t] {
                    (default_nd & wm_r) == raw_perm[t]
                } else if !valid[t] {
                    (bg_or_nd & wm_r) == raw_perm[t]
                } else {
                    int_signed_to_raw_rev0_spec(dt, recon_vals[t]) == raw_perm[t]
                }
            )
        }),
{
    reveal(eq_on_valid);
    let recon_vals = match gcd_out {
        Some((base, mult, _)) => invert_int_gcd_scale_rev0_spec(rv0, valid, base, mult, bdt.bit_width_spec()),
        None => rv0,
    };
    assert forall|t: int| 0 <= t < n implies (
        if !nodata_valid[t] {
            (default_nd & wm_r) == raw_perm[t]
        } else if !valid[t] {
            (bg_or_nd & wm_r) == raw_perm[t]
        } else {
            int_signed_to_raw_rev0_spec(dt, recon_vals[t]) == raw_perm[t]
        }
    ) by {
        if valid[t] {
            assert(rv0[t] == init_vals_seq[t]);
            assert(recon_vals[t] == int_raw_to_signed_rev0_spec(dt, raw_perm[t]));
            lemma_int_raw_signed_roundtrip(dt, bdt, raw_perm[t]);
        }
    };
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(120))]
proof fn lemma_lossless_lp_subchunk_finish_decode(
    out: Seq<u8>,
    wbits_all: Seq<nat>,
    p1: int,
    p2: int,
    p3: int,
    p4: int,
    p5: int,
    p6: int,
    p7: int,
    raw_orig: Seq<u64>,
    raw_perm: Seq<u64>,
    nodata_valid: Seq<bool>,
    valid: Seq<bool>,
    init_vals_seq: Seq<i64>,
    rv0: Seq<i64>,
    default_nd: u64,
    has_nodata: bool,
    has_nan_nd: bool,
    bg_raw: Option<u64>,
    fmeta_opt_ghost: Option<FloatTransformMeta>,
    orig_eff_width: u32,
    gcd_out: Option<(i64, u64, u32)>,
    eff_width: u32,
    sgk: bool,
    skip_zero_corner: bool,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    eff_shape: Seq<usize>,
    full_strides: Seq<usize>,
    hdr: Rev0TileHdrSpec,
    bdt: Dtype,
)
    requires
        hdr.wf(),
        hdr.dtype == Rev0Dtype::from_base_dtype_spec(bdt),
        hdr.lossy_spec.is_none(),
        has_nan_nd == (has_nodata && matches!(hdr.nodata, NodataValue::FloatNaN)),
        match hdr.cat_dict { Some(cd) => !cd.is_semantic_protected, None => true },
        clipped.len() == hdr.ndim,
        raw_orig.len() as nat == shape_prod_spec(clipped, clipped.len() as int),
        raw_orig.len() <= ((isize::MAX as usize) / 8),
        raw_perm.len() == raw_orig.len(),
        nodata_valid.len() == raw_orig.len(),
        valid.len() == raw_orig.len(),
        init_vals_seq.len() == raw_orig.len(),
        rv0.len() == raw_orig.len(),
        out.len() <= (usize::MAX / 8),
        default_nd == default_nodata_bits_rev0_spec(hdr.dtype, hdr.nodata),
        (default_nd & bdt.width_mask_spec()) == default_nd,
        forall|j: int| 0 <= j < raw_perm.len() ==>
            raw_perm[j] == raw_orig[crate::order::perm_to_orig_flat(clipped, hdr.perm, j as nat) as int],
        forall|j: int| 0 <= j < raw_perm.len() ==>
            (#[trigger] raw_perm[j] & bdt.width_mask_spec()) == raw_perm[j],
        effective_shape_from_seqs_spec(hdr.perm, hdr.groups, clipped) == Some(eff_shape),
        eff_shape.len() <= 15,
        shape_prod_spec(eff_shape, eff_shape.len() as int) == raw_orig.len() as nat,
        forall|i: int| 0 <= i < raw_orig.len() ==>
            elem_post_clamp_rev0_spec(
                hdr.dtype, hdr.nodata, hdr.cat_dict, hdr.valid_range, #[trigger] raw_orig[i],
            ) == raw_orig[i],
        forall|k: int| 0 <= k < raw_perm.len() && !nodata_valid[k] ==> raw_perm[k] == default_nd,
        forall|k: int| 0 <= k < raw_perm.len() && valid[k] ==> nodata_valid[k],
        match bg_raw {
            Some(bg) => (bg & bdt.width_mask_spec()) == bg
                && forall|k: int| 0 <= k < raw_perm.len() && nodata_valid[k] && !valid[k] ==> raw_perm[k] == bg,
            None => forall|k: int| 0 <= k < raw_perm.len() ==> valid[k] == nodata_valid[k],
        },
        bytes_bits(out) =~= wbits_all + zeros_seq(if wbits_all.len() % 8 == 0 { 0 } else { (8 - wbits_all.len() % 8) as nat }),
        out.len() == (wbits_all.len() + 7) / 8,
        0 <= p1 <= p2 <= p3 <= p4 <= p5 <= p6 <= p7 <= wbits_all.len(),
        p1 == sc_mode_bits_rev0(Rev0ScMode::Lp, !matches!(hdr.nodata, NodataValue::None)).len(),
        wbits_all.subrange(0, p1) =~= sc_mode_bits_rev0(Rev0ScMode::Lp, !matches!(hdr.nodata, NodataValue::None)),
        matches!(hdr.nodata, NodataValue::None) ==> (!has_nodata && p2 == p1),
        !matches!(hdr.nodata, NodataValue::None) ==> (p2 == p1 + 1 && wbits_all[p1] == if has_nodata { 1nat } else { 0nat }),
        has_nodata ==> mask_cw_ok(wbits_all.subrange(p2, p3), nodata_valid, eff_shape),
        !has_nodata ==> (p3 == p2 && nodata_valid =~= Seq::new(raw_orig.len(), |_k: int| true)),
        match bg_raw {
            Some(bg) =>
                wbits_all[p3] == 1nat
                && p3 + 1 + (bdt.bit_width_spec() as int) <= p4
                && wbits_all.subrange(p3 + 1, p3 + 1 + (bdt.bit_width_spec() as int)) =~= bits_of(bg as nat, bdt.bit_width_spec() as nat)
                && mask_cw_ok(wbits_all.subrange(p3 + 1 + (bdt.bit_width_spec() as int), p4), valid, eff_shape),
            None => wbits_all[p3] == 0nat && p4 == p3 + 1,
        },
        bdt.is_float_spec() ==> (
            fmeta_opt_ghost.is_some()
            && gcd_out.is_none()
            && p6 == p5
            && eff_width == orig_eff_width
            && ({
                let fmeta = fmeta_opt_ghost.unwrap();
                fmeta.wf(bdt)
                && !fmeta.is_decimal_scale && !fmeta.is_sign_mag && fmeta.all_nans_canonical
                && fmeta.eff_width == orig_eff_width
                && decode_float_transform_meta_rev0_spec(bytes_bits(out), p4, bdt, has_nan_nd) == Some((fmeta, p5))
                && (forall|t: int| 0 <= t < raw_perm.len() && valid[t] ==>
                    float_inverse_at_spec(
                        init_vals_seq, valid, bdt, NodataValue::None, fmeta,
                        Seq::empty(), Seq::empty(), Seq::empty(), t,
                    ) == Some(raw_perm[t]))
            })
        ),
        !bdt.is_float_spec() ==> (
            p5 == p4
            && orig_eff_width == bdt.bit_width_spec()
            && decode_lossless_int_gcd_rev0_spec(
                bytes_bits(out), p5, false, orig_eff_width, hdr.chunk_int_mult,
            ) == Some((gcd_out, p6))
            && match gcd_out {
                Some((base, mult, qw)) => {
                    let base_u: u64 = base as u64;
                    eff_width == qw
                    && forall|t: int| 0 <= t < raw_perm.len() && valid[t] ==> ({
                        let qu: u64 = init_vals_seq[t] as u64;
                        let prod: u64 = (((qu as int) * (mult as int)) % 0x1_0000_0000_0000_0000int) as u64;
                        let sum: u64 = (((base_u as int) + (prod as int)) % 0x1_0000_0000_0000_0000int) as u64;
                        sign_extend_spec(sum, bdt.bit_width_spec()) == int_raw_to_signed_rev0_spec(hdr.dtype, raw_perm[t])
                    })
                }
                None => eff_width == bdt.bit_width_spec()
                    && forall|t: int| 0 <= t < raw_perm.len() && valid[t] ==>
                        init_vals_seq[t] == int_raw_to_signed_rev0_spec(hdr.dtype, raw_perm[t]),
            }
        ),
        has_nodata ==> (p7 == p6 + 1 && wbits_all[p6] == if sgk { 1nat } else { 0nat }),
        !has_nodata ==> (p7 == p6 && !sgk),
        skip_zero_corner == (gcd_out.is_some() && raw_orig.len() > 0 && valid[0]),
        decode_lp_cascade_rev0_spec(
            bytes_bits(out), p7, eff_shape, valid, eff_width, sgk, skip_zero_corner,
        ) == Some((rv0, wbits_all.len() as int)),
        eq_on_valid(rv0, init_vals_seq, valid),
    ensures
        spec_decode_one_subchunk_rev0(out, origin, clipped, full_strides, hdr) == Some(raw_orig),
{
    lemma_rev0_dtype_base_props(bdt);
    let n = raw_orig.len() as usize;
    let w = bdt.bit_width_spec();
    let wm_r = hdr.dtype.width_mask_spec();
    let is_float = bdt.is_float_spec();
    let chunk_has_nd = !matches!(hdr.nodata, NodataValue::None);
    let bb = bytes_bits(out);
    lemma_bytes_bits(out);
    lemma_finish_bits_exact(out, wbits_all);
    assert(bb.subrange(0, wbits_all.len() as int) =~= wbits_all);
    assert(bb.subrange(0, p1) =~= sc_mode_bits_rev0(Rev0ScMode::Lp, chunk_has_nd));
    lemma_sc_mode_bits_decode(bb, 0, Rev0ScMode::Lp, chunk_has_nd);
    if chunk_has_nd {
        assert(bb[p1] == wbits_all[p1]);
    }
    if has_nodata {
        assert(bb.subrange(p2, p3) =~= wbits_all.subrange(p2, p3));
        assert(decode_mask_spec(bb, p2, n as nat, eff_shape) == Some((nodata_valid, p3))) by {
            reveal(mask_cw_ok);
        };
    }
    let none_co = Seq::new(n as nat, |_k: int| None::<u64>);
    lemma_has_any_some_all_none(none_co, 0);
    let cont_valid = Seq::new(n as nat, |k: int| nodata_valid[k] && none_co[k].is_none());
    assert(cont_valid =~= nodata_valid);
    assert(bb[p3] == wbits_all[p3]);
    match bg_raw {
        Some(bg) => {
            lemma_bits_of(bg as nat, w as nat);
            assert(bb.subrange(p3 + 1, p3 + 1 + (w as int)) =~= bits_of(bg as nat, w as nat));
            if w < 64 {
                crate::bitstream::lemma_pow2_eq_u64_shift(w);
                assert(w == 8u32 || w == 16u32 || w == 32u32);
                assert(wm_r == ((1u64 << w) - 1u64)) by (bit_vector)
                    requires (w == 8u32 && wm_r == 0xffu64)
                        || (w == 16u32 && wm_r == 0xffffu64)
                        || (w == 32u32 && wm_r == 0xffff_ffffu64);
                assert(bg < (1u64 << w)) by (bit_vector)
                    requires (bg & wm_r) == bg, wm_r == ((1u64 << w) - 1u64), 1u32 <= w < 64u32;
                assert((bg as nat) < vstd::arithmetic::power2::pow2(w as nat));
            } else {
                vstd::arithmetic::power2::lemma2_to64();
                assert((bg as nat) < vstd::arithmetic::power2::pow2(64nat));
            }
            lemma_wbits_bits_of(bb, p3 + 1, bg, w as nat);
            vstd::arithmetic::div_mod::lemma_small_mod(bg as nat, vstd::arithmetic::power2::pow2(w as nat));
            assert(bb.subrange(p3 + 1 + (w as int), p4) =~= wbits_all.subrange(p3 + 1 + (w as int), p4));
            assert(decode_mask_spec(bb, p3 + 1 + (w as int), n as nat, eff_shape) == Some((valid, p4))) by {
                reveal(mask_cw_ok);
            };
            lemma_fg_subset_cont_true(valid, cont_valid, 0);
        }
        None => {
            assert(valid =~= cont_valid);
        }
    }
    if has_nodata {
        assert(bb[p6] == wbits_all[p6]);
    }
    let bg_or_nd: u64 = match bg_raw { Some(b) => b, None => default_nd };
    let fh_ghost = if is_float {
        let fmeta = fmeta_opt_ghost.unwrap();
        let fh = crate::rev0_subchunk::LosslessFloatHdrSpec {
            orig_eff_width,
            float_meta_opt: Some((bdt, fmeta)),
            nan_payloads: Seq::empty(),
            ulp_errs: Seq::empty(),
            float_signs: Seq::empty(),
        };
        assert(decode_lossless_float_hdr_rev0_spec(
            bb, p4, n, eff_shape, hdr.dtype, has_nodata, hdr.nodata, nodata_valid, valid,
        ) == Some((fh, p5))) by {
            reveal(decode_lossless_float_hdr_rev0_spec);
        };
        assert(decode_lossless_int_gcd_rev0_spec(bb, p5, true, orig_eff_width, hdr.chunk_int_mult)
            == Some((None, p5))) by {
            reveal(decode_lossless_int_gcd_rev0_spec);
        };
        lemma_lp_float_values_eq(
            rv0, init_vals_seq, nodata_valid, valid, raw_perm,
            bdt, fmeta, bg_or_nd, default_nd, wm_r, n,
        );
        fh
    } else {
        let fh = crate::rev0_subchunk::LosslessFloatHdrSpec {
            orig_eff_width: w,
            float_meta_opt: None,
            nan_payloads: Seq::empty(),
            ulp_errs: Seq::empty(),
            float_signs: Seq::empty(),
        };
        assert(decode_lossless_float_hdr_rev0_spec(
            bb, p4, n, eff_shape, hdr.dtype, has_nodata, hdr.nodata, nodata_valid, valid,
        ) == Some((fh, p4))) by {
            reveal(decode_lossless_float_hdr_rev0_spec);
        };
        lemma_lp_int_values_eq(
            rv0, init_vals_seq, nodata_valid, valid, raw_perm,
            hdr.dtype, bdt, gcd_out, bg_or_nd, default_nd, wm_r, n,
        );
        fh
    };

    lemma_lossless_lp_body_decode(
        bb, p1, p2, p3, p4, p5, p6, p7, wbits_all.len() as int,
        n, eff_shape, hdr.dtype, hdr.nodata, hdr.cat_dict, hdr.chunk_int_mult,
        has_nodata, nodata_valid, bg_raw, valid, fh_ghost, gcd_out, eff_width,
        sgk, skip_zero_corner, rv0, raw_perm,
    );
    lemma_unpermute_tile_of_permute_eq(raw_orig, raw_perm, clipped, hdr.perm);
    assert(spec_decode_one_subchunk_rev0(out, origin, clipped, full_strides, hdr) == Some(raw_orig)) by {
        reveal(spec_decode_one_subchunk_rev0);
    };
}

// =========================================================================
// Stage 4B.3: Postcondition-Free Hints & Verified Parallel Chunk Assembler
// =========================================================================

#[cfg_attr(verus_only, verifier::external_body)]
fn plan_lossless_chunk_rev0_hint(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
) -> Result<Rev0LosslessChunkPlanHint, LpcodecError> {
    crate::rev0_enc_engine::bridge::plan_lossless_chunk_rev0_outside(data, dtype, shape, config)
}

#[cfg_attr(verus_only, verifier::external_body)]
fn choose_lossless_tile_hint(
    ti: usize,
    raw_orig: &[u64],
    origin: &[usize],
    clipped: &[usize],
    full_shape: &[usize],
    full_strides: &[usize],
    plan: &Rev0LosslessChunkPlanHint,
    dtype: Dtype,
    config: &EncodeConfig,
) -> Rev0LosslessTileHint {
    crate::rev0_enc_engine::bridge::choose_lossless_tile_hint_outside(
        ti,
        raw_orig,
        origin,
        clipped,
        full_shape,
        full_strides,
        plan,
        dtype,
        config,
    )
}

#[cfg_attr(verus_only, verifier::external_body)]
fn write_lossless_header_rev0_hint(
    dtype: Dtype,
    shape: &[usize],
    plan: &Rev0LosslessChunkPlanHint,
    config: &EncodeConfig,
    num_tiles: usize,
    dir_width: DirWidth,
    payload_bytes: usize,
) -> Result<Vec<u8>, LpcodecError> {
    crate::rev0_enc_engine::bridge::write_lossless_header_rev0_outside(
        dtype,
        shape,
        plan,
        config,
        num_tiles,
        dir_width,
        payload_bytes,
    )
}

fn usize_slices_eq_ll(a: &[usize], b: &[usize]) -> (eq: bool)
    ensures
        eq <==> (a@ =~= b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            0 <= i <= a@.len(),
            a@.len() == b@.len(),
            forall|k: int| 0 <= k < i ==> a@[k] == b@[k],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

fn u64_slices_eq_ll(a: &[u64], b: &[u64]) -> (eq: bool)
    ensures
        eq <==> (a@ =~= b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            0 <= i <= a@.len(),
            a@.len() == b@.len(),
            forall|k: int| 0 <= k < i ==> a@[k] == b@[k],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

fn dtype_eq_ll(a: Dtype, b: Dtype) -> (eq: bool)
    ensures
        eq <==> (a == b),
{
    match (a, b) {
        (Dtype::I8, Dtype::I8)
        | (Dtype::I16, Dtype::I16)
        | (Dtype::I32, Dtype::I32)
        | (Dtype::I64, Dtype::I64)
        | (Dtype::U8, Dtype::U8)
        | (Dtype::U16, Dtype::U16)
        | (Dtype::U32, Dtype::U32)
        | (Dtype::U64, Dtype::U64)
        | (Dtype::F16, Dtype::F16)
        | (Dtype::BF16, Dtype::BF16)
        | (Dtype::F32, Dtype::F32)
        | (Dtype::F64, Dtype::F64) => true,
        _ => false,
    }
}

fn rev0_dtype_eq_ll(a: Rev0Dtype, b: Rev0Dtype) -> (eq: bool)
    ensures
        eq <==> (a == b),
{
    match (a, b) {
        (Rev0Dtype::I8, Rev0Dtype::I8)
        | (Rev0Dtype::I16, Rev0Dtype::I16)
        | (Rev0Dtype::I32, Rev0Dtype::I32)
        | (Rev0Dtype::I64, Rev0Dtype::I64)
        | (Rev0Dtype::U8, Rev0Dtype::U8)
        | (Rev0Dtype::U16, Rev0Dtype::U16)
        | (Rev0Dtype::U32, Rev0Dtype::U32)
        | (Rev0Dtype::U64, Rev0Dtype::U64)
        | (Rev0Dtype::F16, Rev0Dtype::F16)
        | (Rev0Dtype::BF16, Rev0Dtype::BF16)
        | (Rev0Dtype::F32, Rev0Dtype::F32)
        | (Rev0Dtype::F64, Rev0Dtype::F64) => true,
        (Rev0Dtype::IntBits(w1), Rev0Dtype::IntBits(w2)) => w1 == w2,
        (Rev0Dtype::UintBits(w1), Rev0Dtype::UintBits(w2)) => w1 == w2,
        _ => false,
    }
}

fn nodata_eq_ll(a: NodataValue, b: NodataValue) -> (eq: bool)
    ensures
        eq <==> (a == b),
{
    match (a, b) {
        (NodataValue::None, NodataValue::None) => true,
        (NodataValue::FloatNaN, NodataValue::FloatNaN) => true,
        (NodataValue::Bits(x), NodataValue::Bits(y)) => x == y,
        _ => false,
    }
}

/// Verified structural equality check for lossless `Rev0TileHdr` (`lossy_spec == None`, `chunk_key == None`, `!chunk_is_raw`).
fn tile_hdr_lossless_eq_exec(a: &Rev0TileHdr, b: &Rev0TileHdr) -> (eq: bool)
    ensures
        eq ==> a.spec_view() == b.spec_view(),
{
    if !rev0_dtype_eq_ll(a.dtype, b.dtype)
        || a.ndim != b.ndim
        || a.chunk_is_raw
        || b.chunk_is_raw
        || !nodata_eq_ll(a.nodata, b.nodata)
        || a.allow_lossy_bg != b.allow_lossy_bg
        || a.chunk_int_mult != b.chunk_int_mult
        || a.chunk_key.is_some()
        || b.chunk_key.is_some()
        || a.lossy_spec.is_some()
        || b.lossy_spec.is_some()
        || a.valid_range.min_raw != b.valid_range.min_raw
        || a.valid_range.max_raw != b.valid_range.max_raw
        || !usize_slices_eq_ll(a.plan.perm.as_slice(), b.plan.perm.as_slice())
        || !usize_slices_eq_ll(a.plan.groups.as_slice(), b.plan.groups.as_slice())
    {
        return false;
    }
    match (&a.cat_dict, &b.cat_dict) {
        (None, None) => true,
        (Some(ca), Some(cb)) => {
            ca.is_semantic_protected == cb.is_semantic_protected
                && u64_slices_eq_ll(ca.symbols.as_slice(), cb.symbols.as_slice())
        }
        _ => false,
    }
}

proof fn lemma_grid_tile_count_eq_prod(
    full_shape: Seq<usize>,
    sc_shape: Seq<usize>,
    k: int,
)
    requires
        full_shape.len() == sc_shape.len(),
        0 <= k <= full_shape.len(),
        forall|d: int| 0 <= d < full_shape.len() ==> full_shape[d] >= 1 && sc_shape[d] >= 1,
    ensures
        grid_tile_count_spec(full_shape, sc_shape, k)
            == shape_prod_spec(crate::tile_proof::grid_dims_spec(full_shape, sc_shape), k),
    decreases k,
{
    if k > 0 {
        lemma_grid_tile_count_eq_prod(full_shape, sc_shape, k - 1);
    }
}

proof fn lemma_shape_prod_push_prefix(s: Seq<usize>, x: usize, k: int)
    requires
        0 <= k <= s.len(),
    ensures
        shape_prod_spec(s.push(x), k) == shape_prod_spec(s, k),
    decreases k,
{
    if k > 0 {
        lemma_shape_prod_push_prefix(s, x, k - 1);
    }
}

proof fn lemma_prefix_sum_push_prefix(s: Seq<usize>, x: usize, k: int)
    requires
        0 <= k <= s.len(),
    ensures
        seq_usize_prefix_sum(s.push(x), k) == seq_usize_prefix_sum(s, k),
    decreases k,
{
    if k > 0 {
        lemma_prefix_sum_push_prefix(s, x, k - 1);
    }
}

proof fn lemma_prefix_sum_mono(s: Seq<usize>, a: int, b: int)
    requires
        0 <= a <= b <= s.len(),
    ensures
        seq_usize_prefix_sum(s, a) <= seq_usize_prefix_sum(s, b),
    decreases b - a,
{
    if a < b {
        lemma_prefix_sum_mono(s, a, b - 1);
    }
}

/// Append all encoded tile byte slices onto `encoded`, proving exact slice positions.
fn append_tiles_exec(
    encoded: &mut Vec<u8>,
    tile_bytes: &[Vec<u8>],
    tile_lens: &[usize],
)
    requires
        tile_bytes@.len() == tile_lens@.len(),
        forall|t: int| 0 <= t < tile_bytes@.len() ==> tile_lens@[t] == tile_bytes@[t]@.len(),
    ensures
        final(encoded)@.len() == old(encoded)@.len() + seq_usize_prefix_sum(tile_lens@, tile_lens@.len() as int),
        final(encoded)@.subrange(0, old(encoded)@.len() as int) =~= old(encoded)@,
        forall|t: int| #![trigger tile_bytes@[t]] 0 <= t < tile_bytes@.len() ==> ({
            let off = (old(encoded)@.len() as int) + (seq_usize_prefix_sum(tile_lens@, t) as int);
            off + (tile_lens@[t] as int) <= final(encoded)@.len()
            && final(encoded)@.subrange(off, off + (tile_lens@[t] as int)) =~= tile_bytes@[t]@
        }),
{
    let ghost data_offset = old(encoded)@.len() as int;
    let num_tiles = tile_bytes.len();
    let mut ai: usize = 0;
    while ai < num_tiles
        invariant
            0 <= ai <= num_tiles,
            data_offset == old(encoded)@.len() as int,
            0 <= data_offset,
            num_tiles == tile_bytes@.len(),
            num_tiles == tile_lens@.len(),
            encoded@.len() == (data_offset as nat) + seq_usize_prefix_sum(tile_lens@, ai as int),
            encoded@.subrange(0, data_offset) =~= old(encoded)@,
            forall|t: int| 0 <= t < num_tiles ==> tile_lens@[t] == tile_bytes@[t]@.len(),
            forall|t: int| #![trigger tile_bytes@[t]] 0 <= t < ai ==> ({
                let off = data_offset + (seq_usize_prefix_sum(tile_lens@, t) as int);
                off + (tile_lens@[t] as int) <= encoded@.len()
                && encoded@.subrange(off, off + (tile_lens@[t] as int)) =~= tile_bytes@[t]@
            }),
        decreases num_tiles - ai,
    {
        let ghost pre_enc = encoded@;
        let ghost cur_off = encoded@.len() as int;
        let tb = &tile_bytes[ai];
        let mut bi: usize = 0;
        while bi < tb.len()
            invariant
                0 <= bi <= tb@.len(),
                cur_off == pre_enc.len() as int,
                encoded@.len() == (cur_off as nat) + (bi as nat),
                encoded@.subrange(0, cur_off) =~= pre_enc,
                encoded@.subrange(cur_off, cur_off + (bi as int)) =~= tb@.subrange(0, bi as int),
            decreases tb@.len() - bi,
        {
            let ghost prev = encoded@;
            encoded.push(tb[bi]);
            proof {
                assert(encoded@.subrange(0, cur_off) =~= prev.subrange(0, cur_off));
                assert(encoded@.subrange(cur_off, cur_off + (bi as int) + 1)
                    =~= prev.subrange(cur_off, cur_off + (bi as int)).push(tb@[bi as int]));
                assert(tb@.subrange(0, (bi as int) + 1) =~= tb@.subrange(0, bi as int).push(tb@[bi as int]));
            }
            bi += 1;
        }
        proof {
            assert(encoded@.subrange(0, data_offset) =~= pre_enc.subrange(0, data_offset));
            assert(encoded@.subrange(cur_off, cur_off + (tb@.len() as int)) =~= tb@);
            assert(seq_usize_prefix_sum(tile_lens@, (ai + 1) as int)
                == seq_usize_prefix_sum(tile_lens@, ai as int) + (tile_lens@[ai as int] as nat));
            assert forall|t: int| #![trigger tile_bytes@[t]] 0 <= t < ai implies ({
                let off = data_offset + (seq_usize_prefix_sum(tile_lens@, t) as int);
                off + (tile_lens@[t] as int) <= encoded@.len()
                && encoded@.subrange(off, off + (tile_lens@[t] as int)) =~= tile_bytes@[t]@
            }) by {
                let off = data_offset + (seq_usize_prefix_sum(tile_lens@, t) as int);
                assert(encoded@.subrange(off, off + (tile_lens@[t] as int))
                    =~= pre_enc.subrange(off, off + (tile_lens@[t] as int)));
            };
        }
        ai += 1;
    }
}

/// Compute `(origin, clipped)` for grid tile `ti` matching `grid_tile_origin_spec` / `grid_tile_clipped_spec`.
fn grid_tile_coords_exec(
    shape: &[usize],
    grid: &[usize],
    grid_strides: &[usize],
    clamped_sc: &[usize],
    ti: usize,
) -> (res: (Vec<usize>, Vec<usize>))
    requires
        shape@.len() == grid@.len(),
        shape@.len() == grid_strides@.len(),
        shape@.len() == clamped_sc@.len(),
        forall|d: int| #![trigger shape@[d]] #![trigger grid@[d]] 0 <= d < shape@.len() ==> (
            shape@[d] >= 1
            && 1 <= clamped_sc@[d] <= shape@[d]
            && grid@[d] >= 1
            && ((grid@[d] - 1) as nat) * (clamped_sc@[d] as nat) < (shape@[d] as nat)
            && grid_strides@[d] as nat == crate::order::shape_suffix_prod(grid@, d + 1)
        ),
        (ti as nat) < crate::order::shape_suffix_prod(grid@, 0),
    ensures
        res.0@ =~= crate::tile_proof::grid_tile_origin_spec(grid@, clamped_sc@, ti as nat),
        res.1@ =~= crate::tile_proof::grid_tile_clipped_spec(shape@, grid@, clamped_sc@, ti as nat),
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] res.1@[d] >= 1
            && (res.0@[d] as nat) + (res.1@[d] as nat) <= (shape@[d] as nat),
{
    let ndim = shape.len();
    let mut origin: Vec<usize> = Vec::with_capacity(ndim);
    let mut clipped: Vec<usize> = Vec::with_capacity(ndim);
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            ndim == shape@.len(),
            ndim == grid@.len(),
            ndim == grid_strides@.len(),
            ndim == clamped_sc@.len(),
            origin@.len() == d,
            clipped@.len() == d,
            forall|k: int| #![trigger shape@[k]] #![trigger grid@[k]] 0 <= k < ndim ==> (
                shape@[k] >= 1
                && 1 <= clamped_sc@[k] <= shape@[k]
                && grid@[k] >= 1
                && ((grid@[k] - 1) as nat) * (clamped_sc@[k] as nat) < (shape@[k] as nat)
                && grid_strides@[k] as nat == crate::order::shape_suffix_prod(grid@, k + 1)
            ),
            forall|k: int| 0 <= k < d ==> (
                origin@[k] == crate::tile_proof::grid_tile_origin_spec(grid@, clamped_sc@, ti as nat)[k]
                && clipped@[k] == crate::tile_proof::grid_tile_clipped_spec(shape@, grid@, clamped_sc@, ti as nat)[k]
                && clipped@[k] >= 1
                && (origin@[k] as nat) + (clipped@[k] as nat) <= (shape@[k] as nat)
            ),
        decreases ndim - d,
    {
        let st = grid_strides[d];
        proof {
            let _ = shape@[d as int];
            assert forall|k: int| 0 <= k < grid@.len() implies grid@[k] >= 1 by {
                let _ = shape@[k];
            };
            crate::order::lemma_suffix_prod_pos(grid@, (d + 1) as int);
            assert(st >= 1);
        }
        let tc = (ti / st) % grid[d];
        proof {
            assert(tc as nat == crate::order::coord_at(ti as nat, grid@, d as int));
            assert((tc as nat) * (clamped_sc@[d as int] as nat) <= ((grid@[d as int] - 1) as nat) * (clamped_sc@[d as int] as nat))
                by (nonlinear_arith)
                requires tc < grid@[d as int];
        }
        let o = tc * clamped_sc[d];
        let rem = shape[d] - o;
        let c = if rem < clamped_sc[d] { rem } else { clamped_sc[d] };
        origin.push(o);
        clipped.push(c);
        d += 1;
    }
    (origin, clipped)
}

/// Dispatch one lossless tile to the matching constructively verified writer (or single-tile fallback).
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(120))]
fn encode_one_lossless_subchunk_rev0_verified(
    ti: usize,
    raw_orig: &[u64],
    origin: &[usize],
    clipped: &[usize],
    full_shape: &[usize],
    full_strides: &[usize],
    hdr: &Rev0TileHdr,
    plan_hint: &Rev0LosslessChunkPlanHint,
    bdt: Dtype,
    config: &EncodeConfig,
) -> (out: (Vec<u8>, Rev0ScMode))
    requires
        hdr.wf(),
        hdr.dtype == Rev0Dtype::from_base_dtype_spec(bdt),
        hdr.lossy_spec.is_none(),
        !hdr.chunk_is_raw,
        origin@.len() == hdr.ndim,
        clipped@.len() == hdr.ndim,
        full_strides@.len() == hdr.ndim,
        raw_orig@.len() as nat == shape_prod_spec(clipped@, clipped@.len() as int),
        raw_orig@.len() <= ((isize::MAX as usize) / 8),
        (raw_orig@.len() as nat) * (bdt.byte_width_spec() as nat) + 1 <= (usize::MAX / 8) as nat,
        forall|i: int| 0 <= i < raw_orig@.len() ==>
            (#[trigger] raw_orig@[i] & bdt.width_mask_spec()) == raw_orig@[i],
        forall|i: int| 0 <= i < raw_orig@.len() ==>
            elem_post_clamp_rev0_spec(
                hdr.dtype, hdr.nodata,
                hdr.spec_view().cat_dict,
                hdr.valid_range,
                #[trigger] raw_orig@[i],
            ) == raw_orig@[i],
    ensures
        spec_decode_one_subchunk_rev0(
            out.0@, origin@, clipped@, full_strides@, hdr.spec_view(),
        ) == Some(raw_orig@),
{
    let eff_shape_opt = hdr.plan.effective_shape_checked(clipped);
    let eff_shape = match eff_shape_opt {
        Ok(es) => {
            if es.len() > 15 {
                let b = encode_raw_subchunk_rev0_verified(raw_orig, origin, clipped, full_strides, hdr, bdt);
                return (b, Rev0ScMode::Raw);
            }
            match checked_shape_product_rev0(es.as_slice()) {
                Ok(p) if p == raw_orig.len() => es,
                _ => {
                    let b = encode_raw_subchunk_rev0_verified(raw_orig, origin, clipped, full_strides, hdr, bdt);
                    return (b, Rev0ScMode::Raw);
                }
            }
        }
        Err(_) => {
            let b = encode_raw_subchunk_rev0_verified(raw_orig, origin, clipped, full_strides, hdr, bdt);
            return (b, Rev0ScMode::Raw);
        }
    };
    let tile_hint = choose_lossless_tile_hint(
        ti, raw_orig, origin, clipped, full_shape, full_strides, plan_hint, bdt, config,
    );
    match tile_hint {
        Rev0LosslessTileHint::Raw => {
            let b = encode_raw_subchunk_rev0_verified(raw_orig, origin, clipped, full_strides, hdr, bdt);
            (b, Rev0ScMode::Raw)
        }
        Rev0LosslessTileHint::AllNodata => {
            match encode_all_nodata_subchunk_rev0_verified(
                raw_orig, origin, clipped, full_strides, hdr, bdt,
            ) {
                Some(b) => (b, Rev0ScMode::AllNodata),
                None => {
                    let b = encode_raw_subchunk_rev0_verified(raw_orig, origin, clipped, full_strides, hdr, bdt);
                    (b, Rev0ScMode::Raw)
                }
            }
        }
        Rev0LosslessTileHint::Constant => {
            let raw_perm = permute_tile_u64_rev0(raw_orig, clipped, hdr.plan.perm.as_slice());
            match encode_constant_subchunk_rev0_verified(
                raw_orig, raw_perm.as_slice(), origin, clipped, eff_shape.as_slice(), full_strides, hdr, bdt,
            ) {
                Some(b) => (b, Rev0ScMode::Constant),
                None => {
                    let b = encode_raw_subchunk_rev0_verified(raw_orig, origin, clipped, full_strides, hdr, bdt);
                    (b, Rev0ScMode::Raw)
                }
            }
        }
        Rev0LosslessTileHint::Lp(lp_hint) => {
            let raw_perm = permute_tile_u64_rev0(raw_orig, clipped, hdr.plan.perm.as_slice());
            match encode_lossless_lp_subchunk_rev0_verified(
                raw_orig, raw_perm.as_slice(), origin, clipped, eff_shape.as_slice(), full_strides, hdr, bdt, lp_hint,
            ) {
                Some(b) => (b, Rev0ScMode::Lp),
                None => {
                    let b = encode_raw_subchunk_rev0_verified(raw_orig, origin, clipped, full_strides, hdr, bdt);
                    (b, Rev0ScMode::Raw)
                }
            }
        }
        Rev0LosslessTileHint::FallbackBytes(cand_bytes) => {
            encode_fallback_subchunk_rev0_verified(
                cand_bytes, raw_orig, origin, clipped, full_strides, hdr, bdt,
            )
        }
    }
}

#[inline(always)]
fn tally_sc_mode_exec(
    tm: Rev0ScMode,
    mode_all_nodata: &mut usize,
    mode_constant: &mut usize,
    mode_palette: &mut usize,
    mode_raw: &mut usize,
    mode_lp: &mut usize,
)
    requires
        *old(mode_all_nodata) < usize::MAX,
        *old(mode_constant) < usize::MAX,
        *old(mode_palette) < usize::MAX,
        *old(mode_raw) < usize::MAX,
        *old(mode_lp) < usize::MAX,
    ensures
        *final(mode_all_nodata) <= *old(mode_all_nodata) + 1,
        *final(mode_constant) <= *old(mode_constant) + 1,
        *final(mode_palette) <= *old(mode_palette) + 1,
        *final(mode_raw) <= *old(mode_raw) + 1,
        *final(mode_lp) <= *old(mode_lp) + 1,
{
    match tm {
        Rev0ScMode::AllNodata => { *mode_all_nodata = *mode_all_nodata + 1; }
        Rev0ScMode::Constant => { *mode_constant = *mode_constant + 1; }
        Rev0ScMode::Palette => { *mode_palette = *mode_palette + 1; }
        Rev0ScMode::Raw => { *mode_raw = *mode_raw + 1; }
        Rev0ScMode::Lp => { *mode_lp = *mode_lp + 1; }
    }
}

#[cfg_attr(verus_only, verifier::rlimit(80))]
fn try_chunk_raw_bypass_rev0_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    num_elems: usize,
    sc_shape: &[usize],
    encoded_len: usize,
) -> (res: Option<(Vec<u8>, EncodeStats)>)
    requires
        shape@.len() <= 15,
        num_elems > 0,
        (num_elems as nat) == shape_prod_spec(shape@, shape@.len() as int),
        data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        data@.len() <= (usize::MAX / 16) as nat,
        sc_shape@.len() == shape@.len(),
    ensures
        match res {
            Some((raw_enc, raw_stats)) => {
                1 <= raw_stats.num_subchunks && raw_stats.num_subchunks <= num_elems
                && raw_enc@.len() <= 11 + 7 * shape@.len() + data@.len()
                && raw_enc@.len() <= 153 + 5 * (raw_stats.num_subchunks as nat) + data@.len()
                && (raw_stats.num_subchunks == 1 ==> raw_enc@.len() <= 154 + data@.len())
                && spec_decode_array(raw_enc@, num_elems) == Some((dtype, shape@, data@))
                && (forall|max_elems: usize|
                    #![trigger spec_decode_array(raw_enc@, max_elems)]
                    max_elems >= num_elems ==>
                        spec_decode_array(raw_enc@, max_elems) == Some((dtype, shape@, data@)))
            }
            None => true,
        },
{
    let ndim = shape.len();
    let mut sd: usize = 0;
    while sd < ndim
        invariant
            0 <= sd <= ndim,
            ndim == shape@.len(),
            forall|k: int| 0 <= k < sd ==> #[trigger] shape@[k] <= u32::MAX as usize,
        decreases ndim - sd,
    {
        if shape[sd] > u32::MAX as usize {
            return None;
        }
        sd += 1;
    }
    let mut sc_copy: Vec<usize> = Vec::with_capacity(ndim);
    let mut si: usize = 0;
    while si < ndim
        invariant
            0 <= si <= ndim,
            ndim == sc_shape@.len(),
            sc_copy@.len() == si,
        decreases ndim - si,
    {
        sc_copy.push(sc_shape[si]);
        si += 1;
    }
    let (raw_enc, raw_stats) = crate::rev0_encode::encode_chunk_raw_std_verified(
        data, dtype, shape, num_elems, sc_copy, 1, None,
    );
    if raw_enc.len() < encoded_len {
        Some((raw_enc, raw_stats))
    } else {
        None
    }
}

/// Constructively verified parallel Revision-0 lossless chunk encoder.
///
/// Encodes every tile constructively in parallel via `par::run`, assembles the chunk header +
/// directory + tiles, validates ONLY the ~30-byte header + directory via `parse_chunk_directory`,
/// and proves `spec_decode_array(encoded@, max_elems) == Some((dtype, shape@, data@))` with
/// **zero full-chunk decode, zero `dec_bytes` allocation, and zero `memcmp`**.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(240))]
pub(crate) fn encode_lossless_chunk_rev0_verified(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    num_elems: usize,
    config: &EncodeConfig,
) -> (res: Option<(Vec<u8>, EncodeStats)>)
    requires
        shape@.len() <= 15,
        num_elems > 0,
        (num_elems as nat) == shape_prod_spec(shape@, shape@.len() as int),
        data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        data@.len() <= (isize::MAX as usize),
        data@.len() + 1 <= (usize::MAX / 8),
        (num_elems as nat) <= ((isize::MAX as usize) / 8) as nat,
    ensures
        match res {
            Some((encoded, stats)) => {
                1 <= stats.num_subchunks && stats.num_subchunks <= num_elems
                && encoded@.len() <= 11 + 7 * shape@.len() + data@.len()
                && encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                && spec_decode_array(encoded@, num_elems) == Some((dtype, shape@, data@))
                && (forall|max_elems: usize|
                    #![trigger spec_decode_array(encoded@, max_elems)]
                    max_elems >= num_elems ==>
                        spec_decode_array(encoded@, max_elems) == Some((dtype, shape@, data@)))
            }
            None => true,
        },
{
    let plan_hint = match plan_lossless_chunk_rev0_hint(data, dtype, shape, config) {
        Ok(p) => p,
        Err(_) => return None,
    };
    let rdt = Rev0Dtype::from_base_dtype(dtype);
    let hdr = match parse_ready_header_rev0(plan_hint.hdr_stub.as_slice(), num_elems) {
        Ok(h) => h,
        Err(_) => return None,
    };
    if !rev0_dtype_eq_ll(hdr.tile.dtype, rdt)
        || hdr.tile.chunk_is_raw
        || hdr.tile.lossy_spec.is_some()
        || hdr.tile.chunk_key.is_some()
        || hdr.num_elems != num_elems
        || !usize_slices_eq_ll(hdr.shape.as_slice(), shape)
        || hdr.sc_shape.len() != shape.len()
        || hdr.tile.valid_range.min_raw.is_some()
        || hdr.tile.valid_range.max_raw.is_some()
    {
        return None;
    }
    proof {
        lemma_rev0_dtype_base_props(dtype);
        crate::order::lemma_shape_prod_eq_suffix_prod(shape@);
        lemma_pos_shape_from_pos_prod(shape@, 0);
    }
    let ndim = shape.len();
    let full_strides = match crate::order::compute_strides_checked(shape) {
        Some(s) => s,
        None => return None,
    };
    let mut clamped_sc: Vec<usize> = Vec::with_capacity(ndim);
    let mut grid: Vec<usize> = Vec::with_capacity(ndim);
    let mut num_tiles: usize = 1;
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            ndim == shape@.len(),
            ndim == hdr.sc_shape@.len(),
            clamped_sc@.len() == d,
            grid@.len() == d,
            forall|k: int| 0 <= k < ndim ==> shape@[k] >= 1 && hdr.sc_shape@[k] >= 1,
            forall|k: int| 0 <= k < d ==> (
                clamped_sc@[k] == crate::tile_proof::clamped_sc_spec(shape@, hdr.sc_shape@)[k]
                && grid@[k] == crate::tile_proof::grid_dims_spec(shape@, hdr.sc_shape@)[k]
                && 1 <= clamped_sc@[k] <= shape@[k]
                && grid@[k] >= 1
                && ((grid@[k] - 1) as nat) * (clamped_sc@[k] as nat) < (shape@[k] as nat)
            ),
            (num_tiles as nat) == crate::dtype::shape_prod_spec(grid@, d as int),
            num_tiles >= 1,
        decreases ndim - d,
    {
        let f = shape[d];
        let sc = hdr.sc_shape[d];
        if sc == 0 {
            return None;
        }
        let c = if sc > f { f } else { sc };
        let g = (f - 1) / c + 1;
        proof {
            let fm1: nat = (f - 1) as nat;
            let cn: nat = c as nat;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(fm1 as int, cn as int);
            assert((fm1 / cn) * cn <= fm1) by (nonlinear_arith)
                requires fm1 == cn * (fm1 / cn) + (fm1 % cn), fm1 % cn >= 0;
            lemma_shape_prod_push_prefix(grid@, g, d as int);
        }
        clamped_sc.push(c);
        grid.push(g);
        let prev_nt = num_tiles;
        num_tiles = match num_tiles.checked_mul(g) {
            Some(v) => v,
            None => return None,
        };
        proof {
            assert(num_tiles >= 1) by (nonlinear_arith)
                requires prev_nt >= 1, g >= 1, num_tiles == prev_nt * g;
        }
        d += 1;
    }
    if num_tiles == 0 || num_tiles > num_elems {
        return None;
    }
    proof {
        crate::order::lemma_shape_prod_eq_suffix_prod(grid@);
        assert(clamped_sc@ =~= crate::tile_proof::clamped_sc_spec(shape@, hdr.sc_shape@));
        assert(grid@ =~= crate::tile_proof::grid_dims_spec(shape@, hdr.sc_shape@));
        assert((num_tiles as nat) == crate::order::shape_suffix_prod(grid@, 0));
    }

    let grid_strides = match crate::order::compute_strides_checked(grid.as_slice()) {
        Some(s) => s,
        None => return None,
    };
    let eff_threads = crate::par::effective_threads(config.num_threads, num_elems);
    let hdr_tile_ref = &hdr.tile;
    let plan_ref = &plan_hint;
    let grid_ref = grid.as_slice();
    let gstrides_ref = grid_strides.as_slice();
    let csc_ref = clamped_sc.as_slice();
    let strides_ref = full_strides.as_slice();

    let encode_tile_fn = |ti: usize| -> (res: Option<(Vec<u8>, Rev0ScMode, Ghost<Seq<u64>>)>)
        requires
            ti < num_tiles,
        ensures
            match res {
                Some((tb, _tm, raw_g)) => {
                    let origin = crate::tile_proof::grid_tile_origin_spec(grid_ref@, csc_ref@, ti as nat);
                    let clipped = crate::tile_proof::grid_tile_clipped_spec(shape@, grid_ref@, csc_ref@, ti as nat);
                    spec_decode_one_subchunk_rev0(tb@, origin, clipped, strides_ref@, hdr_tile_ref.spec_view())
                        == Some(raw_g@)
                    && raw_g@.len() as nat == shape_prod_spec(clipped, clipped.len() as int)
                    && (forall|k: int| 0 <= k < raw_g@.len() ==>
                        #[trigger] raw_g@[k] == le_bytes_to_u64_spec(
                            data@,
                            dtype,
                            (crate::tile_proof::tile_global_idx(shape@, origin, clipped, k as nat) as int)
                                * (dtype.byte_width_spec() as int),
                        ))
                }
                None => true,
            }
    {
        let (origin, clipped) = grid_tile_coords_exec(shape, grid_ref, gstrides_ref, csc_ref, ti);
        proof {
            assert(hdr_tile_ref.dtype == Rev0Dtype::from_base_dtype_spec(dtype));
            crate::tile_proof::lemma_establish_tile_valid(
                shape@, strides_ref@, origin@, clipped@, num_elems,
            );
        }
        let raw_orig = match crate::tile_proof::extract_subchunk_raw_verified(
            data, dtype, shape, strides_ref, origin.as_slice(), clipped.as_slice(), num_elems,
        ) {
            Ok(v) => v,
            Err(_) => return None,
        };
        if raw_orig.len() > num_elems {
            return None;
        }
        proof {
            assert((raw_orig@.len() as nat) * (dtype.byte_width_spec() as nat)
                <= (num_elems as nat) * (dtype.byte_width_spec() as nat))
                by (nonlinear_arith)
                requires raw_orig@.len() <= num_elems, dtype.byte_width_spec() >= 1;
        }
        let (tb, tm) = encode_one_lossless_subchunk_rev0_verified(
            ti,
            raw_orig.as_slice(),
            origin.as_slice(),
            clipped.as_slice(),
            shape,
            strides_ref,
            hdr_tile_ref,
            plan_ref,
            dtype,
            config,
        );
        Some((tb, tm, Ghost(raw_orig@)))
    };

    let mut par_res = crate::par::run(num_tiles, eff_threads, &encode_tile_fn);
    let mut tile_bytes: Vec<Vec<u8>> = Vec::with_capacity(num_tiles);
    let mut tile_lens: Vec<usize> = Vec::with_capacity(num_tiles);
    let ghost mut tile_raws: Seq<Seq<u64>> = Seq::empty();
    let mut max_tile_len: usize = 0;
    let mut payload_bytes: usize = 0;
    let mut mode_all_nodata: usize = 0;
    let mut mode_constant: usize = 0;
    let mut mode_palette: usize = 0;
    let mut mode_raw: usize = 0;
    let mut mode_lp: usize = 0;
    let mut ti: usize = 0;
    while ti < num_tiles
        invariant
            0 <= ti <= num_tiles,
            par_res@.len() == num_tiles,
            tile_bytes@.len() == ti,
            tile_lens@.len() == ti,
            tile_raws.len() == ti,
            mode_all_nodata <= ti,
            mode_constant <= ti,
            mode_palette <= ti,
            mode_raw <= ti,
            mode_lp <= ti,
            payload_bytes as nat == seq_usize_prefix_sum(tile_lens@, ti as int),
            forall|t: usize| t < num_tiles ==> #[trigger] encode_tile_fn.requires((t,)),
            forall|t: usize, r: Option<(Vec<u8>, Rev0ScMode, Ghost<Seq<u64>>)>|
                t < num_tiles && #[trigger] encode_tile_fn.ensures((t,), r) ==> match r {
                    Some((tb, _tm, rg)) => {
                        let origin = crate::tile_proof::grid_tile_origin_spec(grid_ref@, csc_ref@, t as nat);
                        let clipped = crate::tile_proof::grid_tile_clipped_spec(shape@, grid_ref@, csc_ref@, t as nat);
                        spec_decode_one_subchunk_rev0(
                            tb@, origin, clipped, strides_ref@, hdr_tile_ref.spec_view(),
                        ) == Some(rg@)
                        && rg@.len() as nat == shape_prod_spec(clipped, clipped.len() as int)
                        && (forall|k: int| 0 <= k < rg@.len() ==>
                            #[trigger] rg@[k] == le_bytes_to_u64_spec(
                                data@,
                                dtype,
                                (crate::tile_proof::tile_global_idx(shape@, origin, clipped, k as nat) as int)
                                    * (dtype.byte_width_spec() as int),
                            ))
                    }
                    None => true,
                },
            forall|t: int| ti <= t < num_tiles ==> match #[trigger] par_res@[t] {
                Some(Some((tb, _tm, rg))) => {
                    let origin = crate::tile_proof::grid_tile_origin_spec(grid_ref@, csc_ref@, t as nat);
                    let clipped = crate::tile_proof::grid_tile_clipped_spec(shape@, grid_ref@, csc_ref@, t as nat);
                    spec_decode_one_subchunk_rev0(
                        tb@, origin, clipped, strides_ref@, hdr_tile_ref.spec_view(),
                    ) == Some(rg@)
                    && rg@.len() as nat == shape_prod_spec(clipped, clipped.len() as int)
                    && (forall|k: int| 0 <= k < rg@.len() ==>
                        #[trigger] rg@[k] == le_bytes_to_u64_spec(
                            data@,
                            dtype,
                            (crate::tile_proof::tile_global_idx(shape@, origin, clipped, k as nat) as int)
                                * (dtype.byte_width_spec() as int),
                        ))
                }
                _ => true,
            },
            forall|t: int| #![trigger tile_lens@[t]] #![trigger tile_bytes@[t]] #![trigger tile_raws[t]]
                0 <= t < ti ==> (
                tile_lens@[t] == tile_bytes@[t]@.len()
                && ({
                    let origin = crate::tile_proof::grid_tile_origin_spec(grid_ref@, csc_ref@, t as nat);
                    let clipped = crate::tile_proof::grid_tile_clipped_spec(shape@, grid_ref@, csc_ref@, t as nat);
                    spec_decode_one_subchunk_rev0(
                        tile_bytes@[t]@, origin, clipped, strides_ref@, hdr_tile_ref.spec_view(),
                    ) == Some(tile_raws[t])
                    && tile_raws[t].len() as nat == shape_prod_spec(clipped, clipped.len() as int)
                    && (forall|k: int| 0 <= k < tile_raws[t].len() ==>
                        #[trigger] tile_raws[t][k] == le_bytes_to_u64_spec(
                            data@,
                            dtype,
                            (crate::tile_proof::tile_global_idx(shape@, origin, clipped, k as nat) as int)
                                * (dtype.byte_width_spec() as int),
                        ))
                })
            ),
        decreases num_tiles - ti,
    {
        let ghost slot_g = par_res@[ti as int];
        let mut slot: Option<Option<(Vec<u8>, Rev0ScMode, Ghost<Seq<u64>>)>> = None;
        core::mem::swap(&mut par_res[ti], &mut slot);
        proof { assert(slot == slot_g); }
        let pair_opt = match slot {
            Some(Some(p)) => Some(p),
            _ => encode_tile_fn(ti),
        };
        let (tb, tm, rg) = match pair_opt {
            Some(p) => p,
            None => return None,
        };
        proof {
            let origin = crate::tile_proof::grid_tile_origin_spec(grid_ref@, csc_ref@, ti as nat);
            let clipped = crate::tile_proof::grid_tile_clipped_spec(shape@, grid_ref@, csc_ref@, ti as nat);
            assert(spec_decode_one_subchunk_rev0(
                tb@, origin, clipped, strides_ref@, hdr_tile_ref.spec_view(),
            ) == Some(rg@));
            assert(rg@.len() as nat == shape_prod_spec(clipped, clipped.len() as int));
            assert(forall|k: int| 0 <= k < rg@.len() ==>
                #[trigger] rg@[k] == le_bytes_to_u64_spec(
                    data@,
                    dtype,
                    (crate::tile_proof::tile_global_idx(shape@, origin, clipped, k as nat) as int)
                        * (dtype.byte_width_spec() as int),
                ));
        }
        tally_sc_mode_exec(
            tm,
            &mut mode_all_nodata,
            &mut mode_constant,
            &mut mode_palette,
            &mut mode_raw,
            &mut mode_lp,
        );
        let tlen = tb.len();
        if tlen > max_tile_len {
            max_tile_len = tlen;
        }
        payload_bytes = match payload_bytes.checked_add(tlen) {
            Some(v) => v,
            None => return None,
        };
        let ghost pre_lens = tile_lens@;
        let ghost pre_bytes = tile_bytes@;
        let ghost pre_raws = tile_raws;
        let ghost tb_g = tb@;
        tile_bytes.push(tb);
        tile_lens.push(tlen);
        proof {
            tile_raws = tile_raws.push(rg@);
            lemma_prefix_sum_push_prefix(pre_lens, tlen, ti as int);
            assert(seq_usize_prefix_sum(tile_lens@, (ti + 1) as int)
                == seq_usize_prefix_sum(pre_lens, ti as int) + (tlen as nat));
            assert forall|t: int| #![trigger tile_lens@[t]] #![trigger tile_bytes@[t]] #![trigger tile_raws[t]]
                0 <= t < (ti + 1) as int implies (
                tile_lens@[t] == tile_bytes@[t]@.len()
                && ({
                    let origin = crate::tile_proof::grid_tile_origin_spec(grid_ref@, csc_ref@, t as nat);
                    let clipped = crate::tile_proof::grid_tile_clipped_spec(shape@, grid_ref@, csc_ref@, t as nat);
                    spec_decode_one_subchunk_rev0(
                        tile_bytes@[t]@, origin, clipped, strides_ref@, hdr_tile_ref.spec_view(),
                    ) == Some(tile_raws[t])
                    && tile_raws[t].len() as nat == shape_prod_spec(clipped, clipped.len() as int)
                    && (forall|k: int| 0 <= k < tile_raws[t].len() ==>
                        #[trigger] tile_raws[t][k] == le_bytes_to_u64_spec(
                            data@,
                            dtype,
                            (crate::tile_proof::tile_global_idx(shape@, origin, clipped, k as nat) as int)
                                * (dtype.byte_width_spec() as int),
                        ))
                })
            ) by {
                if t < ti as int {
                    assert(tile_bytes@[t] == pre_bytes[t]);
                    assert(tile_lens@[t] == pre_lens[t]);
                    assert(tile_raws[t] == pre_raws[t]);
                } else {
                    assert(t == ti as int);
                    assert(tile_bytes@[t]@ == tb_g);
                    assert(tile_lens@[t] == tlen);
                    assert(tile_raws[t] == rg@);
                }
            };
        }
        ti += 1;
    }

    let dir_width = if max_tile_len <= u8::MAX as usize {
        DirWidth::U8
    } else if max_tile_len <= u16::MAX as usize {
        DirWidth::U16
    } else if max_tile_len <= u32::MAX as usize {
        DirWidth::U32
    } else {
        return None;
    };
    let entry_bytes: usize = match dir_width {
        DirWidth::U8 => 1,
        DirWidth::U16 => 2,
        DirWidth::U32 => 4,
    };
    let dir_bytes: usize = if num_tiles >= 2 {
        match num_tiles.checked_mul(entry_bytes) {
            Some(v) => v,
            None => return None,
        }
    } else {
        0
    };
    let body_bytes = match dir_bytes.checked_add(payload_bytes) {
        Some(v) => v,
        None => return None,
    };
    let mut encoded = match write_lossless_header_rev0_hint(
        dtype, shape, &plan_hint, config, num_tiles, dir_width, body_bytes,
    ) {
        Ok(h) => h,
        Err(_) => return None,
    };
    if num_tiles >= 2 {
        let mut i: usize = 0;
        while i < num_tiles
            invariant
                0 <= i <= num_tiles,
                tile_lens@.len() == num_tiles,
            decreases num_tiles - i,
        {
            let l = tile_lens[i];
            match dir_width {
                DirWidth::U8 => {
                    encoded.push((l & 0xFF) as u8);
                }
                DirWidth::U16 => {
                    encoded.push((l & 0xFF) as u8);
                    encoded.push(((l >> 8) & 0xFF) as u8);
                }
                DirWidth::U32 => {
                    encoded.push((l & 0xFF) as u8);
                    encoded.push(((l >> 8) & 0xFF) as u8);
                    encoded.push(((l >> 16) & 0xFF) as u8);
                    encoded.push(((l >> 24) & 0xFF) as u8);
                }
            }
            i += 1;
        }
    }
    let data_offset = encoded.len();
    append_tiles_exec(&mut encoded, tile_bytes.as_slice(), tile_lens.as_slice());

    // Exact chunk-level `CHUNK_MODE_RAW` bypass when `nodata == None` and `!has_cat_dict`
    // and the raw bypass packet is strictly smaller than the tiled chunk.
    if matches!(config.nodata, NodataValue::None)
        && hdr.tile.cat_dict.is_none()
        && data.len() <= (usize::MAX / 16)
        && encoded.len() > 8usize.saturating_add(data.len())
    {
        if let Some(raw_res) = try_chunk_raw_bypass_rev0_verified(
            data, dtype, shape, num_elems, hdr.sc_shape.as_slice(), encoded.len(),
        ) {
            return Some(raw_res);
        }
    }

    // Enforce worst-case size bounds (matching `encode_array_lossless_rev0` contract).
    let b1 = 11usize.checked_add(7usize.checked_mul(ndim)?)?.checked_add(data.len())?;
    let b2 = 153usize.checked_add(5usize.checked_mul(num_tiles)?)?.checked_add(data.len())?;
    if encoded.len() > b1 || encoded.len() > b2 || (num_tiles == 1 && encoded.len() > 154usize.checked_add(data.len())?) {
        return None;
    }

    // Parse ONLY the ~30-byte chunk header + directory (`< 1 us`) to establish `parse_chunk_header_spec`!
    let dir = match parse_chunk_directory(encoded.as_slice(), num_elems) {
        Ok(d) => d,
        Err(_) => return None,
    };
    if !dtype_eq_ll(dir.dtype(), dtype)
        || dir.num_elems() != num_elems
        || dir.data_offset() != data_offset
        || !usize_slices_eq_ll(dir.shape(), shape)
        || !usize_slices_eq_ll(dir.sc_shape(), hdr.sc_shape.as_slice())
        || !usize_slices_eq_ll(dir.sc_lens(), tile_lens.as_slice())
        || !tile_hdr_lossless_eq_exec(dir.tile_hdr(), &hdr.tile)
    {
        return None;
    }

    proof {
        let hspec = dir.to_spec();
        assert(hspec.tile_hdr == hdr.tile.spec_view());
        assert(hspec.sc_lens =~= tile_lens@);
        assert(hspec.sc_shape =~= hdr.sc_shape@);
        assert(grid_tile_count_spec(shape@, hspec.sc_shape, shape@.len() as int) == num_tiles as nat) by {
            lemma_grid_tile_count_eq_prod(shape@, hspec.sc_shape, shape@.len() as int);
            crate::order::lemma_shape_prod_eq_suffix_prod(grid@);
        };
        assert forall|t: int| 0 <= t < num_tiles implies
            #[trigger] tile_decodes_ok_spec(encoded@, hspec, grid@, clamped_sc@, tile_raws, t)
        by {
            let sc_off: int = (data_offset as int) + (seq_usize_prefix_sum(tile_lens@, t) as int);
            let sc_len: int = tile_lens@[t] as int;
            assert(encoded@.subrange(sc_off, sc_off + sc_len) =~= tile_bytes@[t]@);
            let origin = crate::tile_proof::grid_tile_origin_spec(grid@, clamped_sc@, t as nat);
            let clipped = crate::tile_proof::grid_tile_clipped_spec(shape@, grid@, clamped_sc@, t as nat);
            assert(strides_ref@ =~= Seq::new(shape@.len(), |dd: int| {
                crate::order::shape_suffix_prod(shape@, dd + 1) as usize
            }));
            assert(spec_decode_dir_tile_rev0(
                tile_bytes@[t]@, origin, clipped, strides_ref@, hspec.tile_hdr,
            ) == Some(tile_raws[t])) by {
                reveal(spec_decode_dir_tile_rev0);
            };
        };
        lemma_constructive_chunk_decodes_to_input(
            encoded@, data@, dtype, shape@, num_elems, hspec, tile_raws,
        );
    }

    let stats = EncodeStats {
        chosen_plan: hdr.tile.plan,
        subchunk_shape: hdr.sc_shape,
        num_subchunks: num_tiles,
        chunk_raw_bypass: false,
        mode_all_nodata,
        mode_constant,
        mode_palette,
        mode_raw,
        mode_lp,
        mode_dithered: 0,
        dither_chunk_key: None,
    };
    Some((encoded, stats))
}

} // verus!
