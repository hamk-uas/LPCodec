//! Formally verified `"LPCodec2"` Revision-0 chunk encoder, translation validator, and
//! constructive `CHUNK_MODE_RAW` / dither fallback proofs (`0` `unsafe`, `0` `assume`, `0` `admit`).

use crate::decoder::{
    ChunkDirectory, decode_array_with_threads, parse_chunk_directory,
};
#[cfg(verus_only)]
use crate::decoder::{
    decode_all_subchunks_spec, global_elem_from_tiles_spec, global_elems_seq_spec,
    grid_tile_count_spec, lemma_spec_decode_array_max_elems_monotone, parse_chunk_header_spec,
    spec_decode_array, spec_decode_plan_tile,
};
use crate::dither::{
    CompandDitherParams, DitherMode, DitherStream16, SubchunkDither, auto_dither_key_hint,
    check_compand_dither_or_exact_r64_exec, check_float_abs_dither_or_exact_r64_exec,
    check_float_rel_dither_or_exact_r64_exec, check_int_dither_or_exact_r64_exec,
    float_rel_dither_elem_exec,
};
#[cfg(verus_only)]
use crate::dither::{
    chunk_abs_dither_integrity_spec, chunk_rel_dither_integrity_spec, dither_u64_at_spec,
    float_abs_elem_dither_or_exact_spec, float_rel_dither_pure_elem_spec,
    float_rel_elem_dither_active_spec, float_rel_elem_dither_or_exact_spec,
    int_elem_dither_or_exact_spec,
};
use crate::dtype::{Dtype, NodataValue, read_raw_element, write_raw_element};
#[cfg(verus_only)]
use crate::dtype::{le_bytes_to_u64_spec, shape_prod_spec};
use crate::error::LpcodecError;
use crate::nd::{Effort, EncodeConfig, EncodeStats};
use crate::order::{DimPlan, OrderStrategy};
use crate::quant::{
    InvalidMapEntryPolicy, Tolerance, canonicalize_float_zero_raw,
    cat_and_valid_range_elem_check_exec, categorical_values_wf_exec, float_abs_elem_check_exec,
    float_rel_elem_check_exec, hetero_abs_elem_check_exec, hetero_tolerance_wf_exec,
    int_abs_elem_check_exec, nodata_wf_rev0_exec, normalize_nodata_rev0_exec,
    rev0_elem_contract_check_exec, signed_zero_config_wf_rev0_exec, tolerance_scalar_wf_rev0_exec,
    valid_range_forbids_neg_zero_exec, valid_range_wf_rev0_exec, zero_and_sign_elem_check_exec,
};
#[cfg(verus_only)]
use crate::quant::{
    canonicalize_float_zero_raw_spec, cat_and_valid_range_elem_ok, categorical_values_wf_spec,
    f64_bits_nonneg_finite_spec, float_abs_elem_ok, float_is_finite_spec, float_is_zero_spec,
    float_rel_elem_ok, float_sign_bit_spec, hetero_abs_elem_with_policy_ok,
    hetero_effective_psz_spec, hetero_tolerance_wf_spec, int_abs_elem_ok, nodata_wf_rev0_spec,
    normalize_nodata_rev0_spec, raw_elem_needs_abs_tol_spec, rev0_elem_contract_ok,
    signed_zero_config_wf_rev0_spec, tolerance_scalar_wf_rev0_spec,
    valid_range_forbids_neg_zero_spec, valid_range_wf_rev0_spec, zero_and_sign_elem_ok,
};
use crate::rev0_framing::{checked_rev0_shape_product, encode_chunk_raw_rev0};
#[cfg(verus_only)]
use crate::rev0_framing::{
    parse_raw_chunk_rev0_spec, rev0_shape_prod_spec, valid_raw_chunk_input_rev0,
};
use crate::rev0_prim::{
    ResolvedValidRange, Rev0Dtype, ValidRange, packed_byte_len_checked, read_packed_elem,
    verify_packed_padding_zero,
};
#[cfg(verus_only)]
use crate::rev0_prim::{packed_byte_len_spec, packed_padding_zero_spec, read_packed_elem_spec};
use vstd::prelude::*;

verus! {

/// Untrusted witness bundle produced by `dither_witness_for_elem_hint` and checked in `O(1)`
/// integer arithmetic by `dither::check_*_dither_or_exact_exec`.
#[derive(Clone, Copy)]
pub(crate) struct DitherElemWitness {
    pub int_step: u64,
    pub q: i64,
    pub sbits: u64,
    pub b_bits: u32,
    pub is_compand: bool,
    pub compand: CompandDitherParams,
    pub rel_wire: u64,
}

// =========================================================================
// 1. Postcondition-Free Heuristic Hints (`external_body`, zero `ensures`)
// =========================================================================

#[cfg_attr(verus_only, verifier::external_body)]
fn encode_chunk_rev0_hint(
    data: &[u8],
    dt: Rev0Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    subchunk_dither: Option<&[SubchunkDither]>,
) -> Result<(Vec<u8>, EncodeStats), LpcodecError> {
    crate::rev0_enc_engine::bridge::encode_chunk_rev0_outside(
        data,
        dt,
        shape,
        config,
        subchunk_dither,
    )
}

#[cfg_attr(verus_only, verifier::external_body)]
fn encode_hetero_rev0_hint(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    map_f64_le: &[u8],
    map_shape: &[usize],
    policy: InvalidMapEntryPolicy,
) -> Result<(Vec<u8>, EncodeStats), LpcodecError> {
    crate::rev0_enc_engine::bridge::encode_hetero_rev0_outside(
        data, dtype, shape, config, map_f64_le, map_shape, policy,
    )
}

#[cfg_attr(verus_only, verifier::external_body)]
fn reencode_rev0_hint(
    encoded: &[u8],
    max_elements: usize,
    config: &EncodeConfig,
) -> Result<(Vec<u8>, EncodeStats), LpcodecError> {
    crate::rev0_enc_engine::bridge::reencode_rev0_outside(encoded, max_elements, config)
}

#[cfg_attr(verus_only, verifier::external_body)]
fn mux_subchunk_frames_hint(frames: &[&[u8]]) -> Result<Vec<u8>, LpcodecError> {
    crate::rev0_enc_engine::bridge::mux_subchunk_frames_outside(frames)
}

#[cfg_attr(verus_only, verifier::external_body)]
fn encode_subchunk_frame_rev0_hint(
    frame_data: &[u8],
    dt: Rev0Dtype,
    frame_tail_shape: &[usize],
    frame_idx: usize,
    config: &EncodeConfig,
) -> Result<Vec<u8>, LpcodecError> {
    crate::rev0_enc_engine::bridge::encode_subchunk_frame_rev0_outside(
        frame_data,
        dt,
        frame_tail_shape,
        frame_idx,
        config,
    )
}

#[cfg_attr(verus_only, verifier::external_body)]
fn dither_witness_block_hint(
    dir: &ChunkDirectory,
    dtype: Dtype,
    data: &[u8],
    dec: &[u8],
    chunk_key: [u32; 4],
    start: usize,
    end: usize,
) -> Vec<DitherElemWitness> {
    crate::rev0_enc_engine::bridge::dither_witness_block_outside(
        dir, dtype, data, dec, chunk_key, start, end,
    )
}

pub(crate) const WITNESS_BLOCK_ELEMS: usize = 16_384;

pub(crate) open spec fn witness_block_count_spec(num_elems: usize) -> usize {
    if num_elems == 0 {
        0usize
    } else {
        (((num_elems - 1) as nat / (WITNESS_BLOCK_ELEMS as nat)) + 1) as usize
    }
}

#[inline]
fn witness_block_count(num_elems: usize) -> (nb: usize)
    ensures
        nb == witness_block_count_spec(num_elems),
        num_elems == 0 ==> nb == 0,
        num_elems > 0 ==> (
            1 <= nb
            && ((nb - 1) as nat) * (WITNESS_BLOCK_ELEMS as nat) < (num_elems as nat)
            && (nb as nat) * (WITNESS_BLOCK_ELEMS as nat) >= (num_elems as nat)
        ),
{
    if num_elems == 0 {
        0
    } else {
        let q = (num_elems - 1) / WITNESS_BLOCK_ELEMS;
        proof {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(
                (num_elems - 1) as int,
                WITNESS_BLOCK_ELEMS as int,
            );
            vstd::arithmetic::div_mod::lemma_div_nonincreasing(
                (num_elems - 1) as int,
                WITNESS_BLOCK_ELEMS as int,
            );
            assert((q as nat) < usize::MAX as nat);
            assert((q as nat) * (WITNESS_BLOCK_ELEMS as nat) <= (num_elems - 1) as nat)
                by (nonlinear_arith)
                requires
                    (num_elems - 1) as int
                        == (WITNESS_BLOCK_ELEMS as int) * (q as int)
                            + (((num_elems - 1) as int) % (WITNESS_BLOCK_ELEMS as int)),
                    (((num_elems - 1) as int) % (WITNESS_BLOCK_ELEMS as int)) >= 0;
            assert(((q + 1) as nat) * (WITNESS_BLOCK_ELEMS as nat) >= (num_elems as nat))
                by (nonlinear_arith)
                requires
                    (num_elems - 1) as int
                        == (WITNESS_BLOCK_ELEMS as int) * (q as int)
                            + (((num_elems - 1) as int) % (WITNESS_BLOCK_ELEMS as int)),
                    (((num_elems - 1) as int) % (WITNESS_BLOCK_ELEMS as int))
                        < (WITNESS_BLOCK_ELEMS as int);
        }
        q + 1
    }
}

#[inline]
fn witness_block_bounds(bi: usize, n_blocks: usize, num_elems: usize) -> (bounds: (usize, usize))
    requires
        bi < n_blocks,
        num_elems > 0,
        ((n_blocks - 1) as nat) * (WITNESS_BLOCK_ELEMS as nat) < (num_elems as nat),
    ensures
        bounds.0 <= bounds.1 <= num_elems,
        bounds.0 as nat == (bi as nat) * (WITNESS_BLOCK_ELEMS as nat),
        bounds.1 as nat == (
            if ((bi as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat) <= (num_elems as nat) {
                ((bi as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat)
            } else {
                num_elems as nat
            }
        ),
{
    proof {
        assert(
            (bi as nat) * (WITNESS_BLOCK_ELEMS as nat)
                <= ((n_blocks - 1) as nat) * (WITNESS_BLOCK_ELEMS as nat)
        ) by (nonlinear_arith)
            requires bi <= n_blocks - 1;
    }
    let start: usize = bi * WITNESS_BLOCK_ELEMS;
    let end: usize = if num_elems - start >= WITNESS_BLOCK_ELEMS {
        start + WITNESS_BLOCK_ELEMS
    } else {
        num_elems
    };
    proof {
        assert(
            ((bi as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat)
                == (start as nat) + (WITNESS_BLOCK_ELEMS as nat)
        ) by (nonlinear_arith)
            requires start as nat == (bi as nat) * (WITNESS_BLOCK_ELEMS as nat);
    }
    (start, end)
}

fn verify_blocks_parallel<F: Fn(usize) -> bool + Sync>(
    num_elems: usize,
    n_blocks: usize,
    eff_threads: usize,
    pred: Ghost<spec_fn(int) -> bool>,
    block_fn: &F,
) -> (all_ok: bool)
    requires
        n_blocks == witness_block_count_spec(num_elems),
        num_elems == 0 ==> n_blocks == 0,
        num_elems > 0 ==> (
            1 <= n_blocks
            && ((n_blocks - 1) as nat) * (WITNESS_BLOCK_ELEMS as nat) < (num_elems as nat)
            && (n_blocks as nat) * (WITNESS_BLOCK_ELEMS as nat) >= (num_elems as nat)
        ),
        forall|bi: usize| bi < n_blocks ==> #[trigger] block_fn.requires((bi,)),
        forall|bi: usize, ok: bool|
            (bi < n_blocks && #[trigger] block_fn.ensures((bi,), ok) && ok) ==> ({
                let s_nat: nat = (bi as nat) * (WITNESS_BLOCK_ELEMS as nat);
                let e_nat: nat = if ((bi as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat) <= (num_elems as nat) {
                    ((bi as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat)
                } else {
                    num_elems as nat
                };
                forall|k: int| (s_nat as int) <= k < (e_nat as int) ==> #[trigger] pred@(k)
            }),
    ensures
        all_ok ==> (forall|k: int| 0 <= k < num_elems as int ==> #[trigger] pred@(k)),
{
    let par_res = crate::par::run(n_blocks, eff_threads, block_fn);
    let mut all_ok = true;
    let mut bi: usize = 0;
    while bi < n_blocks && all_ok
        invariant
            0 <= bi <= n_blocks,
            par_res@.len() == n_blocks,
            num_elems == 0 ==> n_blocks == 0,
            num_elems > 0 ==> (
                1 <= n_blocks
                && ((n_blocks - 1) as nat) * (WITNESS_BLOCK_ELEMS as nat) < (num_elems as nat)
                && (n_blocks as nat) * (WITNESS_BLOCK_ELEMS as nat) >= (num_elems as nat)
            ),
            forall|j: int| 0 <= j < n_blocks ==> match #[trigger] par_res@[j] {
                Some(v) => block_fn.ensures((j as usize,), v),
                None => true,
            },
            forall|j: usize| j < n_blocks ==> #[trigger] block_fn.requires((j,)),
            forall|j: usize, ok: bool|
                (j < n_blocks && #[trigger] block_fn.ensures((j,), ok) && ok) ==> ({
                    let s_nat: nat = (j as nat) * (WITNESS_BLOCK_ELEMS as nat);
                    let e_nat: nat = if ((j as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat) <= (num_elems as nat) {
                        ((j as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat)
                    } else {
                        num_elems as nat
                    };
                    forall|k: int| (s_nat as int) <= k < (e_nat as int) ==> #[trigger] pred@(k)
                }),
            all_ok ==> ({
                let cov: nat = if (bi as nat) * (WITNESS_BLOCK_ELEMS as nat) <= (num_elems as nat) {
                    (bi as nat) * (WITNESS_BLOCK_ELEMS as nat)
                } else {
                    num_elems as nat
                };
                forall|k: int| 0 <= k < cov as int ==> #[trigger] pred@(k)
            }),
        decreases if all_ok { 1int } else { 0int }, n_blocks - bi,
    {
        let slot = par_res[bi];
        let blk_ok = match slot {
            Some(v) => {
                proof {
                    assert(par_res@[bi as int] == Some(v));
                    assert(block_fn.ensures((bi,), v));
                }
                v
            }
            None => block_fn(bi),
        };
        if !blk_ok {
            all_ok = false;
        } else {
            proof {
                assert(block_fn.ensures((bi,), true));
                assert((bi as nat) * (WITNESS_BLOCK_ELEMS as nat) <= ((n_blocks - 1) as nat) * (WITNESS_BLOCK_ELEMS as nat))
                    by (nonlinear_arith)
                    requires bi <= n_blocks - 1;
                let s_nat: nat = (bi as nat) * (WITNESS_BLOCK_ELEMS as nat);
                let e_nat: nat = if ((bi as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat) <= (num_elems as nat) {
                    ((bi as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat)
                } else {
                    num_elems as nat
                };
                assert(((bi + 1) as nat) == (bi as nat) + 1);
                assert forall|k: int| 0 <= k < e_nat as int implies #[trigger] pred@(k) by {
                    if k < s_nat as int {
                        assert(0 <= k < s_nat as int);
                    } else {
                        assert((s_nat as int) <= k < (e_nat as int));
                    }
                };
            }
            bi += 1;
        }
    }
    all_ok
}

// =========================================================================
// 2. Constructive `CHUNK_MODE_RAW` <-> `spec_decode_array` Bridge Theorems
// =========================================================================

pub(crate) proof fn lemma_rev0_shape_prod_eq_shape_prod(shape: Seq<usize>, k: int)
    requires
        0 <= k <= shape.len(),
    ensures
        rev0_shape_prod_spec(shape, k) == shape_prod_spec(shape, k),
    decreases k,
{
    if k > 0 {
        lemma_rev0_shape_prod_eq_shape_prod(shape, k - 1);
    }
}

proof fn lemma_elem_byte_end(i: int, num_elems: int, bw: int)
    requires
        0 <= i < num_elems,
        bw >= 1,
    ensures
        i * bw >= 0,
        i * bw + bw <= num_elems * bw,
        ((i as nat) + 1) * (bw as nat) <= (num_elems as nat) * (bw as nat),
        ((i as nat) * (bw as nat)) as int == i * bw,
        (i as nat) * (bw as nat) + (bw as nat) <= (num_elems as nat) * (bw as nat),
{
    assert(i * bw >= 0 && i * bw + bw <= num_elems * bw) by (nonlinear_arith)
        requires 0 <= i < num_elems, bw >= 1;
    assert(((i as nat) + 1) * (bw as nat) <= (num_elems as nat) * (bw as nat)
        && ((i as nat) * (bw as nat)) as int == i * bw
        && (i as nat) * (bw as nat) + (bw as nat) <= (num_elems as nat) * (bw as nat))
        by (nonlinear_arith)
        requires 0 <= i < num_elems, bw >= 1;
}

proof fn lemma_le_bytes_to_u64_masked(buf: Seq<u8>, dtype: Dtype, off: int)
    requires
        0 <= off,
        off + (dtype.byte_width_spec() as int) <= buf.len(),
    ensures
        (le_bytes_to_u64_spec(buf, dtype, off) & dtype.width_mask_spec())
            == le_bytes_to_u64_spec(buf, dtype, off),
{
    match dtype {
        Dtype::I8 | Dtype::U8 => {
            let b0 = buf[off];
            assert(((b0 as u64) & 0xFFu64) == (b0 as u64)) by (bit_vector);
        }
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
            let b0 = buf[off];
            let b1 = buf[off + 1];
            let v = (b0 as u64) | ((b1 as u64) << 8u64);
            assert((v & 0xFFFFu64) == v) by (bit_vector)
                requires v == ((b0 as u64) | ((b1 as u64) << 8u64));
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 => {
            let b0 = buf[off];
            let b1 = buf[off + 1];
            let b2 = buf[off + 2];
            let b3 = buf[off + 3];
            let v = (b0 as u64)
                | ((b1 as u64) << 8u64)
                | ((b2 as u64) << 16u64)
                | ((b3 as u64) << 24u64);
            assert((v & 0xFFFF_FFFFu64) == v) by (bit_vector)
                requires v == ((b0 as u64)
                    | ((b1 as u64) << 8u64)
                    | ((b2 as u64) << 16u64)
                    | ((b3 as u64) << 24u64));
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 => {
            let v = le_bytes_to_u64_spec(buf, dtype, off);
            assert((v & u64::MAX) == v) by (bit_vector);
        }
    }
}

proof fn lemma_grid_tile_count_self_one(shape: Seq<usize>, k: int)
    requires
        0 <= k <= shape.len(),
        forall|d: int| 0 <= d < shape.len() ==> #[trigger] shape[d] >= 1,
    ensures
        grid_tile_count_spec(shape, shape, k) == 1nat,
    decreases k,
{
    if k > 0 {
        lemma_grid_tile_count_self_one(shape, k - 1);
        let f = shape[k - 1] as nat;
        assert(f >= 1);
        vstd::arithmetic::div_mod::lemma_basic_div((f - 1) as int, f as int);
        assert(((f - 1) as nat) / f == 0nat);
        assert(1nat * 1nat == 1nat);
    }
}

proof fn lemma_ones_suffix_prod(grid: Seq<usize>, start: int)
    requires
        0 <= start <= grid.len(),
        forall|d: int| start <= d < grid.len() ==> #[trigger] grid[d] == 1usize,
    ensures
        crate::order::shape_suffix_prod(grid, start) == 1nat,
    decreases grid.len() - start,
{
    if start < grid.len() {
        assert(grid[start] == 1usize);
        lemma_ones_suffix_prod(grid, start + 1);
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) proof fn lemma_raw_chunk_decodes_via_spec_decode_array(
    encoded: Seq<u8>,
    buf: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    num_elems: usize,
    max_elements: usize,
)
    requires
        shape.len() <= 15,
        forall|d: int| 0 <= d < shape.len() ==> #[trigger] shape[d] <= u32::MAX as usize,
        num_elems as nat == shape_prod_spec(shape, shape.len() as int),
        max_elements >= num_elems,
        buf.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        buf.len() <= (usize::MAX / 16) as nat,
        encoded.len() <= 11 + 7 * shape.len() + buf.len(),
        parse_raw_chunk_rev0_spec(encoded, max_elements)
            == Some((Rev0Dtype::from_base_dtype_spec(dtype), shape, buf)),
    ensures
        spec_decode_array(encoded, max_elements) == Some((dtype, shape, buf)),
{
    reveal(parse_raw_chunk_rev0_spec);
    reveal(spec_decode_array);
    reveal(parse_chunk_header_spec);
    reveal(crate::rev0_decoder::parse_ready_header_rev0_spec);
    reveal(crate::rev0_decoder::parse_chunk_header_base_rev0_spec);

    let rdt = Rev0Dtype::from_base_dtype_spec(dtype);
    let bw = dtype.byte_width_spec() as nat;
    assert(1 <= bw <= 8);
    assert((num_elems as nat) <= buf.len()) by (nonlinear_arith)
        requires buf.len() == (num_elems as nat) * bw, bw >= 1;
    assert((usize::MAX / 16) as nat <= ((isize::MAX as usize) / 8) as nat) by (nonlinear_arith)
        requires (isize::MAX as usize) == (usize::MAX / 2);
    assert(num_elems as nat <= ((isize::MAX as usize) / 8) as nat);
    assert(buf.len() <= isize::MAX as nat);
    assert(encoded.len() <= (usize::MAX / 8) as nat) by (nonlinear_arith)
        requires
            encoded.len() <= 11 + 7 * shape.len() + buf.len(),
            shape.len() <= 15,
            buf.len() <= (usize::MAX / 16) as nat,
            usize::MAX >= 0xFFFF_FFFFusize;

    let bb = crate::bitstream::bytes_bits(encoded);
    crate::bitstream::lemma_bytes_bits(encoded);
    let dtp = crate::rev0_prim::decode_dtype_header_spec(bb, 64).unwrap();
    let p_dt = dtp.1;
    assert(dtp.0 == rdt);
    assert(encoded.subrange(0, 8) =~= crate::rev0_decoder::REV0_MAGIC@);
    crate::bitstream::lemma_wbits_bound(bb, p_dt, 4nat);
    vstd::arithmetic::power2::lemma2_to64();
    let ndim = crate::bitstream::wbits(bb, p_dt, 4nat) as usize;
    let shp = crate::rev0_framing::decode_rev0_dims_spec(bb, p_dt + 6, ndim as nat).unwrap();
    assert(shp.0 == shape);
    let p_dims = shp.1;
    lemma_rev0_shape_prod_eq_shape_prod(shape, shape.len() as int);
    let payload_off = (((p_dims as nat) + 7) / 8) as usize;
    assert((payload_off as nat) + buf.len() == encoded.len());
    assert(encoded.subrange(payload_off as int, encoded.len() as int) =~= buf);

    let ready = crate::rev0_decoder::parse_ready_header_rev0_spec(encoded, max_elements).unwrap();
    crate::rev0_decoder::lemma_parse_ready_header_rev0_props(encoded, max_elements, ready);
    assert(ready.tile.dtype.to_base_dtype_spec() == Some(dtype));
    assert(ready.shape == shape && ready.sc_shape == shape && ready.num_elems == num_elems);
    assert(ready.payload_offset == payload_off);

    if num_elems == 0 {
        assert(0nat * bw == 0nat) by (nonlinear_arith);
        assert(buf.len() == 0);
        assert(buf =~= Seq::<u8>::empty());
        assert(payload_off as nat == encoded.len());
        return;
    }

    crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape, shape.len() as int);
    lemma_grid_tile_count_self_one(shape, shape.len() as int);
    assert(buf.len() >= 1) by (nonlinear_arith)
        requires buf.len() == (num_elems as nat) * bw, num_elems >= 1, bw >= 1;
    assert((payload_off as nat) < encoded.len());

    let fdir = parse_chunk_header_spec(encoded, max_elements).unwrap();
    assert(fdir.sc_lens =~= seq![buf.len() as usize]);
    assert(crate::decoder::seq_usize_prefix_sum(fdir.sc_lens, 0) == 0nat);

    let clamped_sc = crate::tile_proof::clamped_sc_spec(shape, shape);
    let grid = crate::tile_proof::grid_dims_spec(shape, shape);
    assert forall|d: int| 0 <= d < shape.len() implies
        clamped_sc[d] == shape[d] && #[trigger] grid[d] == 1usize
    by {
        reveal(crate::tile_proof::nat_div);
        let f = shape[d] as nat;
        assert(f >= 1);
        vstd::arithmetic::div_mod::lemma_basic_div((f - 1) as int, f as int);
    };
    assert(clamped_sc =~= shape);
    lemma_ones_suffix_prod(grid, 0);

    let orig0 = crate::tile_proof::grid_tile_origin_spec(grid, clamped_sc, 0nat);
    let clip0 = crate::tile_proof::grid_tile_clipped_spec(shape, grid, clamped_sc, 0nat);
    assert forall|d: int| 0 <= d < shape.len() implies
        #[trigger] orig0[d] == 0usize
    by {
        let _ = grid[d];
        crate::order::lemma_suffix_prod_pos(grid, d + 1);
        assert(crate::order::coord_at(0nat, grid, d) == 0nat);
    };
    assert forall|d: int| 0 <= d < shape.len() implies
        #[trigger] clip0[d] == shape[d]
    by {
        let _ = grid[d];
        crate::order::lemma_suffix_prod_pos(grid, d + 1);
        assert(crate::order::coord_at(0nat, grid, d) == 0nat);
        assert(clamped_sc[d] == shape[d]);
    };
    assert(clip0 =~= shape);

    reveal(crate::rev0_subchunk::spec_decode_dir_tile_rev0);
    reveal(crate::rev0_subchunk::decode_raw_packed_slice_rev0_spec);
    let w_nat = rdt.bit_width_spec() as nat;
    assert(w_nat == 8 * bw);
    assert((num_elems as nat) * w_nat == 8 * buf.len()) by (nonlinear_arith)
        requires w_nat == 8 * bw, buf.len() == (num_elems as nat) * bw;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        ((num_elems as nat) * w_nat) as int, 8, buf.len() as int, 0,
    );
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        ((num_elems as nat) * w_nat + 7) as int, 8, buf.len() as int, 7,
    );
    assert(packed_byte_len_spec(rdt, num_elems as nat) == buf.len());
    assert(packed_padding_zero_spec(buf, rdt, num_elems as nat));

    let tile0 = spec_decode_plan_tile(fdir, 0usize, clip0, buf).unwrap();
    reveal(decode_all_subchunks_spec);
    let tile_raws = decode_all_subchunks_spec(encoded, fdir, grid, clamped_sc, Seq::empty(), 0)
        .unwrap();
    assert(tile_raws.len() == 1 && tile_raws[0] == tile0) by {
        assert(decode_all_subchunks_spec(
            encoded, fdir, grid, clamped_sc, seq![tile0], 1,
        ) == Some(seq![tile0]));
    };

    let elems = global_elems_seq_spec(tile_raws, shape, grid, clamped_sc, num_elems);
    crate::order::lemma_shape_prod_eq_suffix_prod(shape);
    assert forall|g: nat| g < elems.len() implies
        #[trigger] le_bytes_to_u64_spec(buf, dtype, (g as int) * (bw as int))
            == (elems[g as int] & dtype.width_mask_spec())
    by {
        reveal(global_elem_from_tiles_spec);
        reveal(crate::tile_proof::tile_local_idx_spec);
        assert forall|d: int| #![trigger shape[d]] 0 <= d < shape.len() implies (
            shape[d] >= 1
            && 1 <= clamped_sc[d] <= shape[d]
            && grid[d] >= 1
            && grid[d] as nat == crate::tile_proof::nat_div((shape[d] - 1) as nat, clamped_sc[d] as nat) + 1
            && ((grid[d] - 1) as nat) * (clamped_sc[d] as nat) < (shape[d] as nat)
        ) by {
            reveal(crate::tile_proof::nat_div);
            let f = shape[d] as nat;
            vstd::arithmetic::div_mod::lemma_basic_div((f - 1) as int, f as int);
        };
        crate::tile_proof::lemma_elem_tile_id_bound(shape, grid, clamped_sc, g);
        let tid = crate::tile_proof::elem_tile_id_spec(shape, grid, clamped_sc, g);
        assert(tid == 0nat);
        let lc = Seq::new(shape.len(), |d: int|
            (crate::order::coord_at(g, shape, d) - (orig0[d] as nat)) as nat
        );
        let coords = Seq::new(shape.len(), |d: int| crate::order::coord_at(g, shape, d));
        assert forall|d: int| 0 <= d < shape.len() implies lc[d] == coords[d] by {
            assert(orig0[d] == 0usize);
        };
        assert(lc =~= coords);
        crate::order::lemma_mixed_radix_reconstruct(g, shape, 0);
        vstd::arithmetic::div_mod::lemma_small_mod(g, crate::order::shape_suffix_prod(shape, 0));
        let k = crate::tile_proof::tile_local_idx_spec(shape, orig0, clip0, g);
        assert(k == g);
        lemma_elem_byte_end(g as int, num_elems as int, bw as int);
        crate::rev0_subchunk::lemma_read_packed_elem_eq_le_bytes(buf, dtype, g);
        let rg = le_bytes_to_u64_spec(buf, dtype, (g as int) * (bw as int));
        lemma_le_bytes_to_u64_masked(buf, dtype, (g as int) * (bw as int));
        assert((rg & rdt.width_mask_spec()) == rg) by {
            assert(sub(1u64 << 8u32, 1u64) == 0xFFu64) by (bit_vector);
            assert(sub(1u64 << 16u32, 1u64) == 0xFFFFu64) by (bit_vector);
            assert(sub(1u64 << 32u32, 1u64) == 0xFFFF_FFFFu64) by (bit_vector);
            assert(rdt.width_mask_spec() == dtype.width_mask_spec());
        };
        assert(tile0[g as int] == rg);
        assert(elems[g as int] == rg);
    };
    let packed_out = crate::tile_proof::u64_elems_to_le_bytes_spec(elems, dtype);
    crate::tile_proof::lemma_u64_elems_to_le_bytes_len(elems, dtype);
    assert forall|g: nat| g < elems.len() implies
        #[trigger] le_bytes_to_u64_spec(packed_out, dtype, (g as int) * (bw as int))
            == (elems[g as int] & dtype.width_mask_spec())
    by {
        crate::tile_proof::lemma_u64_elems_to_le_bytes_at(elems, dtype, g);
    };
    crate::tile_proof::lemma_bytes_eq_u64_elems_pack(buf, elems, dtype);
    assert(packed_out == buf);
}

pub(crate) fn clone_usize_slice_enc(s: &[usize]) -> (out: Vec<usize>)
    ensures
        out@ == s@,
{
    let n = s.len();
    let mut out: Vec<usize> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == s@.len(),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> out@[k] == s@[k],
        decreases n - i,
    {
        out.push(s[i]);
        i += 1;
    }
    proof { assert(out@ =~= s@); }
    out
}

pub(crate) fn usize_slices_eq_enc(a: &[usize], b: &[usize]) -> (eq: bool)
    ensures
        eq == (a@ == b@),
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
    proof { assert(a@ =~= b@); }
    true
}

pub(crate) fn u8_slices_eq_enc(a: &[u8], b: &[u8]) -> (eq: bool)
    ensures
        eq == (a@ == b@),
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
    proof { assert(a@ =~= b@); }
    true
}

/// Constructively verified total `CHUNK_MODE_RAW` encoder for standard `Dtype` arrays.
pub(crate) fn encode_chunk_raw_std_verified(
    buf: &[u8],
    dtype: Dtype,
    shape: &[usize],
    num_elems: usize,
    sc_shape_for_stats: Vec<usize>,
    num_subchunks_for_stats: usize,
    dither_chunk_key: Option<[u32; 4]>,
) -> (res: (Vec<u8>, EncodeStats))
    requires
        shape@.len() <= 15,
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] <= u32::MAX as usize,
        num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
        buf@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        buf@.len() <= (usize::MAX / 16) as nat,
        sc_shape_for_stats@.len() == shape@.len(),
        num_elems == 0 ==> num_subchunks_for_stats == 0,
        num_elems > 0 ==> (1 <= num_subchunks_for_stats && num_subchunks_for_stats <= num_elems),
    ensures
        res.0@.len() <= 11 + 7 * shape@.len() + buf@.len(),
        res.0@.len() <= 153 + 5 * (res.1.num_subchunks as nat) + buf@.len(),
        res.1.num_subchunks == num_subchunks_for_stats,
        res.1.subchunk_shape@ == sc_shape_for_stats@,
        res.1.dither_chunk_key == dither_chunk_key,
        (res.1.num_subchunks == 1 ==> res.0@.len() <= 154 + buf@.len()),
        (res.1.num_subchunks == 0 ==> res.0@.len() <= 153),
        forall|max_elems: usize|
            #![trigger spec_decode_array(res.0@, max_elems)]
            max_elems >= num_elems ==>
                spec_decode_array(res.0@, max_elems) == Some((dtype, shape@, buf@)),
{
    let rdt = Rev0Dtype::from_base_dtype(dtype);
    let bw = dtype.byte_width();
    proof {
        lemma_rev0_shape_prod_eq_shape_prod(shape@, shape@.len() as int);
        let w_nat = rdt.bit_width_spec() as nat;
        let bw_nat = bw as nat;
        assert(w_nat == 8 * bw_nat);
        assert((num_elems as nat) * w_nat == 8 * buf@.len()) by (nonlinear_arith)
            requires w_nat == 8 * bw_nat, buf@.len() == (num_elems as nat) * bw_nat;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            ((num_elems as nat) * w_nat) as int, 8, buf@.len() as int, 0,
        );
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            ((num_elems as nat) * w_nat + 7) as int, 8, buf@.len() as int, 7,
        );
        assert(packed_byte_len_spec(rdt, num_elems as nat) == buf@.len());
        assert(packed_padding_zero_spec(buf@, rdt, num_elems as nat));
        assert((usize::MAX / 16) as nat <= isize::MAX as nat) by (nonlinear_arith)
            requires (isize::MAX as usize) == (usize::MAX / 2);
        assert((buf@.len() + 128) * 8 <= usize::MAX as nat) by (nonlinear_arith)
            requires buf@.len() <= (usize::MAX / 16) as nat, usize::MAX >= 0xFFFF_FFFFusize;
        assert(valid_raw_chunk_input_rev0(buf@, rdt, shape@));
    }
    let encoded = encode_chunk_raw_rev0(buf, rdt, shape).unwrap();
    proof {
        if num_elems == 0 {
            assert(0nat * (bw as nat) == 0nat) by (nonlinear_arith);
            assert(buf@.len() == 0);
            assert(11 + 7 * shape@.len() <= 116) by (nonlinear_arith)
                requires shape@.len() <= 15;
        } else {
            assert(11 + 7 * shape@.len() <= 116) by (nonlinear_arith)
                requires shape@.len() <= 15;
        }
        assert forall|max_elems: usize|
            #![trigger spec_decode_array(encoded@, max_elems)]
            max_elems >= num_elems
        implies spec_decode_array(encoded@, max_elems) == Some((dtype, shape@, buf@))
        by {
            lemma_raw_chunk_decodes_via_spec_decode_array(
                encoded@, buf@, dtype, shape@, num_elems, max_elems,
            );
        };
    }
    let plan = DimPlan::identity(shape.len());
    let stats = EncodeStats {
        chosen_plan: plan,
        subchunk_shape: sc_shape_for_stats,
        num_subchunks: num_subchunks_for_stats,
        chunk_raw_bypass: num_elems > 0,
        mode_all_nodata: 0,
        mode_constant: 0,
        mode_palette: 0,
        mode_raw: if num_elems == 0 { 0 } else { 1 },
        mode_lp: 0,
        mode_dithered: 0,
        dither_chunk_key,
    };
    (encoded, stats)
}

// =========================================================================
// 3. Shared Runtime Input Shape / Subchunk / Plan Validator
// =========================================================================

pub(crate) fn validate_shape_and_config_std(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
) -> (res: Result<(usize, Vec<usize>, usize), LpcodecError>)
    ensures
        (crate::nd::valid_shape_and_order_spec(data@, dtype, shape@, *config)
            && matches!(config.valid_range, ValidRange::None)
            && config.categorical_values@.len() == 0) ==> res.is_ok(),
        crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config) ==> res.is_ok(),
        config.subchunk_target_elems == 0 ==> res.is_err(),
        !nodata_wf_rev0_spec(config.nodata, Rev0Dtype::from_base_dtype_spec(dtype)) ==> res.is_err(),
        !valid_range_wf_rev0_spec(Rev0Dtype::from_base_dtype_spec(dtype), config.valid_range)
            ==> res.is_err(),
        !categorical_values_wf_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.categorical_values@,
        ) ==> res.is_err(),
        match res {
            Ok((num_elems, def_sc, def_num_sc)) => {
                shape@.len() <= 15
                && config.subchunk_target_elems >= 1
                && (forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] <= u32::MAX as usize)
                && num_elems as nat == shape_prod_spec(shape@, shape@.len() as int)
                && data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat)
                && data@.len() <= (usize::MAX / 16) as nat
                && def_sc@.len() == shape@.len()
                && (num_elems == 0 ==> def_num_sc == 0)
                && (num_elems > 0 ==> (1 <= def_num_sc && def_num_sc <= num_elems))
                && nodata_wf_rev0_spec(config.nodata, Rev0Dtype::from_base_dtype_spec(dtype))
                && valid_range_wf_rev0_spec(Rev0Dtype::from_base_dtype_spec(dtype), config.valid_range)
                && categorical_values_wf_spec(
                    Rev0Dtype::from_base_dtype_spec(dtype),
                    config.categorical_values@,
                )
            }
            Err(_) => true,
        },
{
    let ndim = shape.len();
    if ndim > 15 {
        return Err(LpcodecError::InvalidConfig("ndim exceeds 15"));
    }
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            ndim == shape@.len(),
            forall|k: int| 0 <= k < d ==> #[trigger] shape@[k] <= u32::MAX as usize,
        decreases ndim - d,
    {
        if shape[d] > (u32::MAX as usize) {
            return Err(LpcodecError::InvalidConfig("shape dimension exceeds u32::MAX"));
        }
        d += 1;
    }
    proof {
        lemma_rev0_shape_prod_eq_shape_prod(shape@, ndim as int);
    }
    let bw = dtype.byte_width();
    let num_elems = match checked_rev0_shape_product(shape) {
        Ok(n) => n,
        Err(e) => {
            proof {
                let prod_n = shape_prod_spec(shape@, ndim as int);
                assert(prod_n > isize::MAX as nat);
                assert((usize::MAX / 16) as nat <= isize::MAX as nat) by (nonlinear_arith)
                    requires (isize::MAX as usize) == (usize::MAX / 2);
                assert(prod_n * (bw as nat) >= prod_n) by (nonlinear_arith)
                    requires bw >= 1;
            }
            return Err(e);
        }
    };
    if num_elems > (usize::MAX / 16) / bw {
        proof {
            assert((num_elems as nat) * (bw as nat) > (usize::MAX / 16) as nat) by (nonlinear_arith)
                requires bw >= 1, num_elems > (usize::MAX / 16) / bw;
        }
        return Err(LpcodecError::InvalidConfig("input byte count exceeds capacity"));
    }
    proof {
        assert((num_elems as nat) * (bw as nat) == (num_elems * bw) as nat
            && num_elems * bw <= usize::MAX / 16)
            by (nonlinear_arith)
            requires 1 <= bw <= 8, num_elems <= (usize::MAX / 16) / bw;
    }
    let expected_bytes = num_elems * bw;
    if data.len() != expected_bytes {
        return Err(LpcodecError::ShapeMismatch {
            expected: expected_bytes,
            actual: data.len(),
        });
    }
    let def_sc: Vec<usize> = match &config.subchunk_shape {
        Some(sc) => {
            if sc.len() != ndim {
                return Err(LpcodecError::InvalidConfig("subchunk_shape rank mismatch"));
            }
            let mut si: usize = 0;
            while si < ndim
                invariant
                    0 <= si <= ndim,
                    ndim == sc@.len(),
                    ndim == shape@.len(),
                    num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
                    config.subchunk_shape == Some(*sc),
                    forall|k: int| 0 <= k < si ==> (
                        #[trigger] sc@[k] <= u32::MAX as usize
                        && (num_elems > 0 ==> sc@[k] >= 1)
                    ),
                decreases ndim - si,
            {
                if sc[si] > (u32::MAX as usize) || (num_elems > 0 && sc[si] == 0) {
                    return Err(LpcodecError::InvalidConfig("invalid subchunk_shape extent"));
                }
                si += 1;
            }
            clone_usize_slice_enc(sc.as_slice())
        }
        None => clone_usize_slice_enc(shape),
    };
    if let Some(ref msc) = config.max_subchunk_shape {
        if msc.len() != ndim {
            return Err(LpcodecError::InvalidConfig("max_subchunk_shape rank mismatch"));
        }
    }
    if let OrderStrategy::Fixed(ref p) = config.order_strategy {
        p.validate(ndim)?;
    }
    if config.subchunk_target_elems == 0 {
        return Err(LpcodecError::InvalidConfig(
            "subchunk_target_elems must be >= 1",
        ));
    }
    let rdt = Rev0Dtype::from_base_dtype(dtype);
    if !nodata_wf_rev0_exec(config.nodata, rdt) {
        return Err(LpcodecError::InvalidConfig(
            "nodata sentinel is out of width or FloatNaN on non-float dtype",
        ));
    }
    if !valid_range_wf_rev0_exec(rdt, config.valid_range) {
        return Err(LpcodecError::InvalidConfig(
            "valid_range bounds are empty, non-finite, out of width, or inverted",
        ));
    }
    if !categorical_values_wf_exec(rdt, config.categorical_values.as_slice()) {
        return Err(LpcodecError::InvalidConfig(
            "categorical_values bit pattern exceeds dtype width, contains NaN, or exceeds 4096",
        ));
    }
    let def_num_sc: usize = if num_elems == 0 { 0 } else { 1 };
    Ok((num_elems, def_sc, def_num_sc))
}

fn check_cand_common(
    cand_enc: &[u8],
    cand_stats: &mut EncodeStats,
    dtype: Dtype,
    shape: &[usize],
    num_elems: usize,
    num_threads: usize,
    strict_lossless_cap: bool,
) -> (res: Option<(ChunkDirectory, Vec<u8>)>)
    requires
        shape@.len() <= 15,
        num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
        (num_elems as nat) * (dtype.byte_width_spec() as nat) <= (usize::MAX / 16) as nat,
    ensures
        match res {
            Some((dir, dec_bytes)) => {
                let data_len: nat = (num_elems as nat) * (dtype.byte_width_spec() as nat);
                (strict_lossless_cap ==> cand_enc@.len() <= 11 + 7 * shape@.len() + data_len)
                && cand_enc@.len() <= 153 + 5 * (final(cand_stats).num_subchunks as nat) + data_len
                && (final(cand_stats).num_subchunks == 1 ==> cand_enc@.len() <= 154 + data_len)
                && (final(cand_stats).num_subchunks == 0 ==> cand_enc@.len() <= 153)
                && (num_elems == 0 ==> final(cand_stats).num_subchunks == 0)
                && (num_elems > 0 ==> (
                    1 <= final(cand_stats).num_subchunks
                    && final(cand_stats).num_subchunks <= num_elems
                ))
                && final(cand_stats).dither_chunk_key == old(cand_stats).dither_chunk_key
                && dir.wf_spec()
                && dec_bytes@.len() == data_len
                && spec_decode_array(cand_enc@, num_elems) == Some((dtype, shape@, dec_bytes@))
                && (forall|max_elems: usize|
                    #![trigger spec_decode_array(cand_enc@, max_elems)]
                    max_elems >= num_elems ==>
                        spec_decode_array(cand_enc@, max_elems) == Some((dtype, shape@, dec_bytes@)))
            }
            None => true,
        },
{
    let ndim = shape.len();
    let bw = dtype.byte_width();
    proof {
        assert((num_elems as nat) * (bw as nat) <= (usize::MAX / 16) as nat);
    }
    let data_len = num_elems * bw;
    let dir = match parse_chunk_directory(cand_enc, num_elems) {
        Ok(d) => d,
        Err(_) => return None,
    };
    if !dir.dtype().eq_dtype(dtype) || !usize_slices_eq_enc(dir.shape(), shape) {
        return None;
    }
    let n_sc = dir.sc_lens().len();
    if num_elems == 0 {
        if n_sc != 0 || cand_enc.len() > 11 + 7 * ndim {
            return None;
        }
        proof {
            assert(11 + 7 * ndim <= 116) by (nonlinear_arith) requires ndim <= 15;
        }
    } else {
        if n_sc < 1 || n_sc > num_elems {
            return None;
        }
        if strict_lossless_cap {
            if cand_enc.len() > (11 + 7 * ndim) + data_len {
                return None;
            }
            proof {
                assert(11 + 7 * ndim <= 116) by (nonlinear_arith) requires ndim <= 15;
            }
        } else {
            if n_sc == 1 {
                if cand_enc.len() > 154 + data_len {
                    return None;
                }
            } else {
                let cap5 = match n_sc.checked_mul(5) {
                    Some(v) => v,
                    None => return None,
                };
                let cap_tot = match (153usize + cap5).checked_add(data_len) {
                    Some(v) => v,
                    None => return None,
                };
                if cand_enc.len() > cap_tot {
                    return None;
                }
            }
        }
    }
    let dec = match decode_array_with_threads(cand_enc, num_elems, num_threads) {
        Ok(a) => a,
        Err(_) => return None,
    };
    if !dec.dtype.eq_dtype(dtype)
        || !usize_slices_eq_enc(dec.shape.as_slice(), shape)
        || dec.data.len() != data_len
    {
        return None;
    }
    cand_stats.num_subchunks = n_sc;
    cand_stats.subchunk_shape = clone_usize_slice_enc(dir.sc_shape());
    cand_stats.chunk_raw_bypass = dir.is_chunk_raw();
    proof {
        assert forall|max_elems: usize|
            #![trigger spec_decode_array(cand_enc@, max_elems)]
            max_elems >= num_elems
        implies spec_decode_array(cand_enc@, max_elems) == Some((dtype, shape@, dec.data@))
        by {
            lemma_spec_decode_array_max_elems_monotone(cand_enc@, num_elems, max_elems);
        };
    }
    Some((dir, dec.data))
}

// =========================================================================
// 4. Verified Per-Mode Chunk Encoders (`Lossless`, `Relative`, `Absolute`, `Hetero`)
// =========================================================================

fn check_buf_cat_and_valid_range_exec(
    orig: &[u8],
    dec: &[u8],
    dtype: Dtype,
    nd: NodataValue,
    vr: crate::rev0_prim::ValidRange,
    cats: &[u64],
    num_elems: usize,
) -> (ok: bool)
    requires
        orig@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        dec@.len() == orig@.len(),
    ensures
        ok <==> (forall|i: int|
            #![trigger le_bytes_to_u64_spec(dec@, dtype, i * (dtype.byte_width_spec() as int))]
            #![trigger le_bytes_to_u64_spec(orig@, dtype, i * (dtype.byte_width_spec() as int))]
            0 <= i < num_elems as int ==> crate::quant::cat_and_valid_range_elem_ok(
                dtype,
                nd,
                vr,
                cats@,
                le_bytes_to_u64_spec(orig@, dtype, i * (dtype.byte_width_spec() as int)),
                le_bytes_to_u64_spec(dec@, dtype, i * (dtype.byte_width_spec() as int)),
            )),
{
    if cats.is_empty() && matches!(vr, crate::rev0_prim::ValidRange::None) {
        proof {
            let bw = dtype.byte_width_spec() as int;
            assert forall|i: int|
                #![trigger le_bytes_to_u64_spec(dec@, dtype, i * bw)]
                #![trigger le_bytes_to_u64_spec(orig@, dtype, i * bw)]
                0 <= i < num_elems as int
            implies crate::quant::cat_and_valid_range_elem_ok(
                dtype,
                nd,
                vr,
                cats@,
                le_bytes_to_u64_spec(orig@, dtype, i * bw),
                le_bytes_to_u64_spec(dec@, dtype, i * bw),
            ) by {
                let r0 = le_bytes_to_u64_spec(orig@, dtype, i * bw);
                let r1 = le_bytes_to_u64_spec(dec@, dtype, i * bw);
                assert(!crate::quant::seq_contains_u64_spec(cats@, r0)
                    && !crate::quant::seq_contains_u64_spec(cats@, r1));
            };
        }
        return true;
    }
    let bw = dtype.byte_width();
    let mut idx: usize = 0;
    while idx < num_elems
        invariant
            0 <= idx <= num_elems,
            bw == dtype.byte_width_spec(),
            1 <= bw <= 8,
            orig@.len() == (num_elems as nat) * (bw as nat),
            dec@.len() == orig@.len(),
            forall|i: int|
                #![trigger le_bytes_to_u64_spec(dec@, dtype, i * (bw as int))]
                #![trigger le_bytes_to_u64_spec(orig@, dtype, i * (bw as int))]
                0 <= i < idx as int ==> crate::quant::cat_and_valid_range_elem_ok(
                    dtype,
                    nd,
                    vr,
                    cats@,
                    le_bytes_to_u64_spec(orig@, dtype, i * (bw as int)),
                    le_bytes_to_u64_spec(dec@, dtype, i * (bw as int)),
                ),
        decreases num_elems - idx,
    {
        proof {
            assert((idx as nat) * (bw as nat) + (bw as nat) <= (num_elems as nat) * (bw as nat))
                by (nonlinear_arith)
                requires idx < num_elems, bw >= 1;
        }
        let r0 = read_raw_element(orig, dtype, idx);
        let r1 = read_raw_element(dec, dtype, idx);
        if !crate::quant::cat_and_valid_range_elem_check_exec(dtype, nd, vr, cats, r0, r1) {
            proof {
                let ii = idx as int;
                let _ = le_bytes_to_u64_spec(dec@, dtype, ii * (bw as int));
                let _ = le_bytes_to_u64_spec(orig@, dtype, ii * (bw as int));
            }
            return false;
        }
        idx += 1;
    }
    true
}

pub(crate) fn encode_array_lossless_rev0(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    subchunk_dither: Option<&[SubchunkDither]>,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        (subchunk_dither.is_none()
            && !(dtype.is_float_spec() && matches!(config.preserve_signed_zero, Some(false)))
            && crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config))
            ==> res.is_ok(),
        config.subchunk_target_elems == 0 ==> res.is_err(),
        !nodata_wf_rev0_spec(config.nodata, Rev0Dtype::from_base_dtype_spec(dtype)) ==> res.is_err(),
        !valid_range_wf_rev0_spec(Rev0Dtype::from_base_dtype_spec(dtype), config.valid_range)
            ==> res.is_err(),
        !categorical_values_wf_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.categorical_values@,
        ) ==> res.is_err(),
        (dtype.is_float_spec() && matches!(config.preserve_signed_zero, Some(false)))
            ==> res.is_err(),
        match res {
            Ok((encoded, stats)) => {
                let num_elems_nat = shape_prod_spec(shape@, shape@.len() as int);
                let bw = dtype.byte_width_spec() as int;
                let nd = config.nodata.normalize_for_dtype_spec(dtype);
                num_elems_nat <= usize::MAX as nat
                && ({
                    let num_elems = num_elems_nat as usize;
                    encoded@.len() <= 11 + 7 * shape@.len() + data@.len()
                    && encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && stats.num_subchunks <= num_elems)
                    && (match subchunk_dither {
                        Some(sd) => sd@.len() == stats.num_subchunks,
                        None => true,
                    })
                    && spec_decode_array(encoded@, num_elems) == Some((dtype, shape@, data@))
                    && (forall|max_elems: usize|
                        #![trigger spec_decode_array(encoded@, max_elems)]
                        max_elems >= num_elems ==>
                            spec_decode_array(encoded@, max_elems) == Some((dtype, shape@, data@)))
                    && (forall|i: int| #![trigger le_bytes_to_u64_spec(data@, dtype, i * bw)]
                        0 <= i < num_elems as int ==> ({
                            let r0 = le_bytes_to_u64_spec(data@, dtype, i * bw);
                            crate::quant::cat_and_valid_range_elem_ok(
                                dtype, nd, config.valid_range, config.categorical_values@, r0, r0,
                            )
                        }))
                })
            }
            Err(_) => true,
        },
{
    if dtype.is_float() && matches!(config.preserve_signed_zero, Some(false)) {
        return Err(LpcodecError::InvalidConfig(
            "Tolerance::Lossless on float contradicts preserve_signed_zero=Some(false); use Tolerance::LosslessUnsignedZero",
        ));
    }
    let (num_elems, def_sc, def_num_sc) = validate_shape_and_config_std(data, dtype, shape, config)?;
    let unclamped = config.valid_range.is_none() && config.categorical_values.is_empty();
    let nd = config.nodata.normalize_for_dtype(dtype);
    // Stage 4B constructive single-pass lossless encoder (zero post-hoc full-chunk decode,
    // zero `dec_bytes` allocation, zero `memcmp`!).
    if num_elems > 0
        && subchunk_dither.is_none()
        && unclamped
        && data.len() <= (isize::MAX as usize)
        && data.len() + 1 <= (usize::MAX / 8)
        && num_elems <= ((isize::MAX as usize) / 8)
    {
        if let Some((enc, stats)) = crate::rev0_lossless_enc::encode_lossless_chunk_rev0_verified(
            data, dtype, shape, num_elems, config,
        ) {
            proof {
                let bw = dtype.byte_width_spec() as int;
                assert forall|i: int| #![trigger le_bytes_to_u64_spec(data@, dtype, i * bw)]
                    0 <= i < num_elems as int
                implies ({
                    let r0 = le_bytes_to_u64_spec(data@, dtype, i * bw);
                    crate::quant::cat_and_valid_range_elem_ok(
                        dtype, nd, config.valid_range, config.categorical_values@, r0, r0,
                    )
                }) by {
                    let r0 = le_bytes_to_u64_spec(data@, dtype, i * bw);
                    assert(!crate::quant::seq_contains_u64_spec(config.categorical_values@, r0));
                };
            }
            return Ok((enc, stats));
        }
    }
    let rdt = Rev0Dtype::from_base_dtype(dtype);
    match encode_chunk_rev0_hint(data, rdt, shape, config, subchunk_dither) {
        Ok((cand_enc, mut cand_stats)) => {
            if let Some((_dir, dec_bytes)) = check_cand_common(
                cand_enc.as_slice(),
                &mut cand_stats,
                dtype,
                shape,
                num_elems,
                config.num_threads,
                true,
            ) {
                if u8_slices_eq_enc(dec_bytes.as_slice(), data)
                    && check_buf_cat_and_valid_range_exec(
                        data,
                        data,
                        dtype,
                        nd,
                        config.valid_range,
                        config.categorical_values.as_slice(),
                        num_elems,
                    )
                {
                    if let Some(sd) = subchunk_dither {
                        if sd.len() != cand_stats.num_subchunks {
                            return Err(LpcodecError::InvalidConfig(
                                "subchunk_dither slice length does not match subchunk count",
                            ));
                        }
                    }
                    return Ok((cand_enc, cand_stats));
                }
            }
        }
        Err(e) => {
            if !unclamped {
                return Err(e);
            }
        }
    }
    if !unclamped {
        return Err(LpcodecError::InvalidConfig(
            "lossless valid_range or categorical_values candidate failed verification",
        ));
    }
    let _ = check_buf_cat_and_valid_range_exec(
        data, data, dtype, nd, config.valid_range, config.categorical_values.as_slice(), num_elems,
    );
    let (raw_enc, raw_stats) = encode_chunk_raw_std_verified(
        data, dtype, shape, num_elems, def_sc, def_num_sc, None,
    );
    if let Some(sd) = subchunk_dither {
        if sd.len() != raw_stats.num_subchunks {
            return Err(LpcodecError::InvalidConfig(
                "subchunk_dither slice length does not match subchunk count",
            ));
        }
    }
    Ok((raw_enc, raw_stats))
}

fn build_canonicalized_float_zero_buf(
    data: &[u8],
    dtype: Dtype,
    nd: NodataValue,
    cats: &[u64],
    avoid_zero_nodata: bool,
    num_elems: usize,
) -> (out: Vec<u8>)
    requires
        dtype.is_float_spec(),
        data@.len() == (num_elems as nat) * (dtype.byte_width_spec() as nat),
        data@.len() <= (usize::MAX / 16) as nat,
    ensures
        out@.len() == data@.len(),
        forall|i: int| #![trigger le_bytes_to_u64_spec(out@, dtype, i * (dtype.byte_width_spec() as int))]
            0 <= i < num_elems as int ==> ({
                let bw = dtype.byte_width_spec() as int;
                let r0 = le_bytes_to_u64_spec(data@, dtype, i * bw);
                let r1 = le_bytes_to_u64_spec(out@, dtype, i * bw);
                r1 == (if nd.is_nodata_raw_spec(dtype, r0)
                    || crate::quant::seq_contains_u64_spec(cats@, r0)
                    || (avoid_zero_nodata
                        && (nd.is_nodata_raw_spec(dtype, 0u64)
                            || crate::quant::seq_contains_u64_spec(cats@, 0u64)))
                {
                    r0
                } else {
                    canonicalize_float_zero_raw_spec(dtype, r0)
                })
            }),
{
    let bw = dtype.byte_width();
    let zero_is_nd = avoid_zero_nodata
        && (nd.is_nodata_raw(dtype, 0) || crate::quant::slice_contains_u64_exec(cats, 0));
    let mut out = crate::decoder::make_u8_zeros(data.len());
    let mut i: usize = 0;
    while i < num_elems
        invariant
            0 <= i <= num_elems,
            dtype.is_float_spec(),
            bw == dtype.byte_width_spec(),
            zero_is_nd
                == (avoid_zero_nodata
                    && (nd.is_nodata_raw_spec(dtype, 0u64)
                        || crate::quant::seq_contains_u64_spec(cats@, 0u64))),
            data@.len() == (num_elems as nat) * (bw as nat),
            out@.len() == data@.len(),
            forall|k: int| #![trigger le_bytes_to_u64_spec(out@, dtype, k * (bw as int))]
                0 <= k < i as int ==> ({
                    let r0 = le_bytes_to_u64_spec(data@, dtype, k * (bw as int));
                    let r1 = le_bytes_to_u64_spec(out@, dtype, k * (bw as int));
                    r1 == (if nd.is_nodata_raw_spec(dtype, r0)
                        || crate::quant::seq_contains_u64_spec(cats@, r0)
                        || zero_is_nd
                    {
                        r0
                    } else {
                        canonicalize_float_zero_raw_spec(dtype, r0)
                    })
                }),
        decreases num_elems - i,
    {
        proof {
            lemma_elem_byte_end(i as int, num_elems as int, bw as int);
        }
        let r0 = read_raw_element(data, dtype, i);
        let r1 = if nd.is_nodata_raw(dtype, r0)
            || crate::quant::slice_contains_u64_exec(cats, r0)
            || zero_is_nd
        {
            r0
        } else {
            canonicalize_float_zero_raw(dtype, r0)
        };
        let ghost prev_out = out@;
        write_raw_element(out.as_mut_slice(), dtype, i, r1);
        i += 1;
        proof {
            let bwi = bw as int;
            let mod_lo = ((i - 1) as int) * bwi;
            let mod_hi = mod_lo + bwi;
            assert forall|k: int| #![trigger le_bytes_to_u64_spec(out@, dtype, k * bwi)]
                0 <= k < i as int
            implies ({
                let rk0 = le_bytes_to_u64_spec(data@, dtype, k * bwi);
                let rk1 = le_bytes_to_u64_spec(out@, dtype, k * bwi);
                rk1 == (if nd.is_nodata_raw_spec(dtype, rk0)
                    || crate::quant::seq_contains_u64_spec(cats@, rk0)
                    || zero_is_nd
                {
                    rk0
                } else {
                    canonicalize_float_zero_raw_spec(dtype, rk0)
                })
            }) by {
                if k < (i - 1) as int {
                    assert(k * bwi + bwi <= mod_lo) by (nonlinear_arith)
                        requires 0 <= k < (i - 1) as int, bwi >= 1, mod_lo == ((i - 1) as int) * bwi;
                    crate::tile_proof::lemma_le_bytes_frame(
                        prev_out, out@, dtype, k, mod_lo, mod_hi,
                    );
                }
            };
        }
    }
    out
}

pub(crate) fn encode_array_lossless_uz_rev0(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    subchunk_dither: Option<&[SubchunkDither]>,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        (subchunk_dither.is_none()
            && dtype.is_float_spec()
            && !matches!(config.preserve_signed_zero, Some(true))
            && crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config))
            ==> res.is_ok(),
        !dtype.is_float_spec() ==> res.is_err(),
        matches!(config.preserve_signed_zero, Some(true)) ==> res.is_err(),
        config.subchunk_target_elems == 0 ==> res.is_err(),
        !nodata_wf_rev0_spec(config.nodata, Rev0Dtype::from_base_dtype_spec(dtype)) ==> res.is_err(),
        !valid_range_wf_rev0_spec(Rev0Dtype::from_base_dtype_spec(dtype), config.valid_range)
            ==> res.is_err(),
        !categorical_values_wf_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.categorical_values@,
        ) ==> res.is_err(),
        match res {
            Ok((encoded, stats)) => {
                dtype.is_float_spec()
                && shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                && ({
                    let num_elems = shape_prod_spec(shape@, shape@.len() as int) as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 11 + 7 * shape@.len() + data@.len()
                    && encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && stats.num_subchunks <= num_elems)
                    && (match subchunk_dither {
                        Some(sd) => sd@.len() == stats.num_subchunks,
                        None => true,
                    })
                    && match spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    spec_decode_array(encoded@, max_elems) == Some((dtype, shape@, dec_bytes)))
                            && (forall|i: int| #![trigger le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> ({
                                    let r0 = le_bytes_to_u64_spec(data@, dtype, i * bw);
                                    let r1 = le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                    r1 == crate::quant::canonicalize_float_zero_safe_spec(
                                        dtype, nd, config.categorical_values@, false, r0,
                                    )
                                    && crate::quant::cat_and_valid_range_elem_ok(
                                        dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
                                    )
                                }))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    if !dtype.is_float() {
        return Err(LpcodecError::InvalidConfig(
            "LosslessUnsignedZero requires floating-point dtype",
        ));
    }
    if matches!(config.preserve_signed_zero, Some(true)) {
        return Err(LpcodecError::InvalidConfig(
            "Tolerance::LosslessUnsignedZero contradicts preserve_signed_zero=Some(true)",
        ));
    }
    let (num_elems, def_sc, def_num_sc) = validate_shape_and_config_std(data, dtype, shape, config)?;
    let unclamped = config.valid_range.is_none() && config.categorical_values.is_empty();
    let nd = config.nodata.normalize_for_dtype(dtype);
    let canon = build_canonicalized_float_zero_buf(
        data,
        dtype,
        nd,
        config.categorical_values.as_slice(),
        true,
        num_elems,
    );
    let rdt = Rev0Dtype::from_base_dtype(dtype);
    match encode_chunk_rev0_hint(data, rdt, shape, config, subchunk_dither) {
        Ok((cand_enc, mut cand_stats)) => {
            if let Some((_dir, dec_bytes)) = check_cand_common(
                cand_enc.as_slice(),
                &mut cand_stats,
                dtype,
                shape,
                num_elems,
                config.num_threads,
                true,
            ) {
                if u8_slices_eq_enc(dec_bytes.as_slice(), canon.as_slice())
                    && check_buf_cat_and_valid_range_exec(
                        data,
                        dec_bytes.as_slice(),
                        dtype,
                        nd,
                        config.valid_range,
                        config.categorical_values.as_slice(),
                        num_elems,
                    )
                {
                    if let Some(sd) = subchunk_dither {
                        if sd.len() != cand_stats.num_subchunks {
                            return Err(LpcodecError::InvalidConfig(
                                "subchunk_dither slice length does not match subchunk count",
                            ));
                        }
                    }
                    return Ok((cand_enc, cand_stats));
                }
            }
        }
        Err(e) => {
            if !unclamped {
                return Err(e);
            }
        }
    }
    if !unclamped {
        return Err(LpcodecError::InvalidConfig(
            "lossless_unsigned_zero valid_range or categorical_values candidate failed verification",
        ));
    }
    let _ = check_buf_cat_and_valid_range_exec(
        data, canon.as_slice(), dtype, nd, config.valid_range, config.categorical_values.as_slice(), num_elems,
    );
    let (raw_enc, raw_stats) = encode_chunk_raw_std_verified(
        canon.as_slice(), dtype, shape, num_elems, def_sc, def_num_sc, None,
    );
    if let Some(sd) = subchunk_dither {
        if sd.len() != raw_stats.num_subchunks {
            return Err(LpcodecError::InvalidConfig(
                "subchunk_dither slice length does not match subchunk count",
            ));
        }
    }
    Ok((raw_enc, raw_stats))
}

fn resolve_rel_dither_key_exec(
    dither: DitherMode,
    num_elems: usize,
) -> (ck_opt: Option<[u32; 4]>)
    ensures
        (num_elems == 0 || !matches!(dither, DitherMode::AutoWithRelative | DitherMode::SeededWithRelative(_)))
            ==> ck_opt.is_none(),
        (num_elems > 0 && matches!(dither, DitherMode::AutoWithRelative | DitherMode::SeededWithRelative(_)))
            ==> ck_opt.is_some(),
        num_elems > 0 ==> (match dither { DitherMode::SeededWithRelative(k) => ck_opt == Some(k), _ => true }),
{
    if num_elems == 0 {
        return None;
    }
    match dither {
        DitherMode::AutoWithRelative => Some(auto_dither_key_hint(&[])),
        DitherMode::SeededWithRelative(k) => Some(k),
        _ => None,
    }
}

fn resolve_abs_dither_key_exec(
    dither: DitherMode,
    num_elems: usize,
) -> (ck_opt: Option<[u32; 4]>)
    ensures
        (num_elems == 0 || matches!(dither, DitherMode::None)) ==> ck_opt.is_none(),
        (num_elems > 0 && !matches!(dither, DitherMode::None)) ==> ck_opt.is_some(),
        num_elems > 0 ==> (match dither {
            DitherMode::Seeded(k) | DitherMode::SeededWithRelative(k) => ck_opt == Some(k),
            _ => true,
        }),
{
    if num_elems == 0 {
        return None;
    }
    match dither {
        DitherMode::None => None,
        DitherMode::Auto | DitherMode::AutoWithRelative => Some(auto_dither_key_hint(&[])),
        DitherMode::Seeded(k) | DitherMode::SeededWithRelative(k) => Some(k),
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_array_relative_rev0(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    keepbits: u32,
    keep_signed_zero: bool,
    subchunk_dither: Option<&[SubchunkDither]>,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        (subchunk_dither.is_none()
            && dtype.is_float_spec()
            && !(keep_signed_zero && matches!(config.preserve_signed_zero, Some(false)))
            && !(!keep_signed_zero && matches!(config.preserve_signed_zero, Some(true)))
            && crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config))
            ==> res.is_ok(),
        !dtype.is_float_spec() ==> res.is_err(),
        (keep_signed_zero && matches!(config.preserve_signed_zero, Some(false))) ==> res.is_err(),
        (!keep_signed_zero && matches!(config.preserve_signed_zero, Some(true))) ==> res.is_err(),
        config.subchunk_target_elems == 0 ==> res.is_err(),
        !nodata_wf_rev0_spec(config.nodata, Rev0Dtype::from_base_dtype_spec(dtype)) ==> res.is_err(),
        !valid_range_wf_rev0_spec(Rev0Dtype::from_base_dtype_spec(dtype), config.valid_range)
            ==> res.is_err(),
        !categorical_values_wf_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.categorical_values@,
        ) ==> res.is_err(),
        match res {
            Ok((encoded, stats)) => {
                dtype.is_float_spec()
                && shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                && ({
                    let num_elems = shape_prod_spec(shape@, shape@.len() as int) as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    let unclamped = matches!(config.valid_range, ValidRange::None)
                        && config.categorical_values@.len() == 0;
                    let keep_eff_sz = keep_signed_zero
                        && !valid_range_forbids_neg_zero_spec(dtype, config.valid_range);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && stats.num_subchunks <= num_elems)
                    && (match subchunk_dither {
                        Some(sd) => sd@.len() == stats.num_subchunks,
                        None => true,
                    })
                    && match spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    spec_decode_array(encoded@, max_elems) == Some((dtype, shape@, dec_bytes)))
                            && (forall|i: int| #![trigger le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> ({
                                    let r0 = le_bytes_to_u64_spec(data@, dtype, i * bw);
                                    let r1 = le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                    float_rel_elem_ok(
                                        dtype,
                                        nd,
                                        crate::quant::canonicalize_float_zero_safe_spec(
                                            dtype, nd, config.categorical_values@, keep_eff_sz, r0,
                                        ),
                                        r1,
                                        keepbits,
                                    )
                                    && cat_and_valid_range_elem_ok(
                                        dtype,
                                        nd,
                                        config.valid_range,
                                        config.categorical_values@,
                                        r0,
                                        r1,
                                    )
                                    && zero_and_sign_elem_ok(
                                        dtype,
                                        nd,
                                        config.valid_range,
                                        config.categorical_values@,
                                        config.preserve_zero_in_lossy,
                                        !keep_signed_zero,
                                        keep_signed_zero && config.preserve_signed_zero == Some(true),
                                        r0,
                                        r1,
                                    )
                                }))
                            && ((unclamped && subchunk_dither.is_none()) ==> chunk_rel_dither_integrity_spec(
                                data@, dec_bytes, dtype, nd, shape@, stats.subchunk_shape@,
                                keepbits, keep_signed_zero,
                                config.dither, stats.dither_chunk_key,
                            ))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    if !dtype.is_float() {
        return Err(LpcodecError::InvalidConfig(
            "Relative tolerance requires floating-point dtype",
        ));
    }
    if (keep_signed_zero && matches!(config.preserve_signed_zero, Some(false)))
        || (!keep_signed_zero && matches!(config.preserve_signed_zero, Some(true)))
    {
        return Err(LpcodecError::InvalidConfig(
            "preserve_signed_zero contradicts Tolerance::Relative / RelativeUnsignedZero",
        ));
    }
    let (num_elems, def_sc, def_num_sc) = validate_shape_and_config_std(data, dtype, shape, config)?;
    let nd = config.nodata.normalize_for_dtype(dtype);
    let unclamped = config.valid_range.is_none() && config.categorical_values.is_empty();
    let keep_eff_sz =
        keep_signed_zero && !valid_range_forbids_neg_zero_exec(dtype, config.valid_range);
    proof {
        if matches!(config.valid_range, ValidRange::None) {
            assert(!valid_range_forbids_neg_zero_spec(dtype, config.valid_range));
            assert(keep_eff_sz == keep_signed_zero);
        }
    }
    let bw = dtype.byte_width();
    let rdt = Rev0Dtype::from_base_dtype(dtype);
    let m_bits: u32 = match dtype {
        Dtype::F16 => 10u32,
        Dtype::BF16 => 7u32,
        Dtype::F32 => 23u32,
        _ => 52u32,
    };

    match encode_chunk_rev0_hint(data, rdt, shape, config, subchunk_dither) {
        Ok((cand_enc, mut cand_stats)) => {
            if let Some((dir, dec_bytes)) = check_cand_common(
                cand_enc.as_slice(),
                &mut cand_stats,
                dtype,
                shape,
                num_elems,
                config.num_threads,
                false,
            ) {
                let need_rel_dith = unclamped
                    && subchunk_dither.is_none()
                    && num_elems > 0
                    && matches!(
                        config.dither,
                        DitherMode::AutoWithRelative | DitherMode::SeededWithRelative(_)
                    );
                let wire_key_ok: bool = if !need_rel_dith || dir.is_chunk_raw() || dir.tile_hdr.lossy_spec.is_none() {
                    true
                } else {
                    dir.chunk_dither_key() == cand_stats.dither_chunk_key
                };
                // Validate `dither_chunk_key` policy:
                let dither_key_ok: bool = if !wire_key_ok {
                    false
                } else if !unclamped || subchunk_dither.is_some() || num_elems == 0 {
                    true
                } else {
                    match config.dither {
                        DitherMode::AutoWithRelative => cand_stats.dither_chunk_key.is_some(),
                        DitherMode::SeededWithRelative(k) => cand_stats.dither_chunk_key == Some(k),
                        _ => true,
                    }
                };
                if dither_key_ok {
                    let pure_rel_mode = unclamped
                        && keepbits <= 50
                        && keepbits + 2 <= m_bits
                        && matches!(nd, NodataValue::None | NodataValue::FloatNaN);
                    let n_blocks = witness_block_count(num_elems);
                    let eff_threads = crate::par::effective_threads(config.num_threads, num_elems);
                    let dec_slice = dec_bytes.as_slice();
                    let dir_ref = &dir;
                    let ck_opt = cand_stats.dither_chunk_key;
                    let vr_val = config.valid_range;
                    let cats_slice = config.categorical_values.as_slice();
                    let pres_zero = config.preserve_zero_in_lossy;
                    let exp_keep_sz = keep_signed_zero && matches!(config.preserve_signed_zero, Some(true));
                    let lossy_wire_active = !dir.is_chunk_raw() && dir.tile_hdr.lossy_spec.is_some();
                    let check_rel_range = |start: usize, end: usize| -> (ok: bool)
                        requires
                            start <= end <= num_elems,
                            dtype.is_float_spec(),
                            bw == dtype.byte_width_spec(),
                            data@.len() == (num_elems as nat) * (bw as nat),
                            dec_slice@.len() == data@.len(),
                            need_rel_dith ==> (ck_opt.is_some() && keep_eff_sz == keep_signed_zero && cats_slice@.len() == 0),
                            pure_rel_mode == (
                                unclamped
                                && keepbits <= 50u32
                                && add(keepbits, 2u32) <= crate::quant::float_mant_bits_spec(dtype)
                                && matches!(nd, NodataValue::None | NodataValue::FloatNaN)
                            ),
                        ensures
                            ok ==> (forall|k: int| #![trigger le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int))]
                                start as int <= k < end as int ==> ({
                                    let r0 = le_bytes_to_u64_spec(data@, dtype, k * (bw as int));
                                    let r1 = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                                    float_rel_elem_ok(
                                        dtype,
                                        nd,
                                        if nd.is_nodata_raw_spec(dtype, r0)
                                            || crate::quant::seq_contains_u64_spec(cats_slice@, r0)
                                            || keep_eff_sz
                                            || nd.is_nodata_raw_spec(dtype, 0u64)
                                            || crate::quant::seq_contains_u64_spec(cats_slice@, 0u64)
                                        {
                                            r0
                                        } else {
                                            canonicalize_float_zero_raw_spec(dtype, r0)
                                        },
                                        r1,
                                        keepbits,
                                    )
                                    && cat_and_valid_range_elem_ok(
                                        dtype, nd, vr_val, cats_slice@, r0, r1,
                                    )
                                    && zero_and_sign_elem_ok(
                                        dtype, nd, vr_val, cats_slice@, pres_zero, !keep_signed_zero, exp_keep_sz, r0, r1,
                                    )
                                    && (need_rel_dith ==> ({
                                        let ck = ck_opt.unwrap();
                                        float_rel_elem_dither_or_exact_spec(
                                            dtype, nd, r0, r1, keepbits, keep_signed_zero, ck, k as nat,
                                        )
                                        && (pure_rel_mode ==> (
                                            r1 == float_rel_dither_pure_elem_spec(
                                                dtype, nd, r0, keepbits, keep_signed_zero,
                                                dither_u64_at_spec(ck, k as nat),
                                            )
                                            && ((!nd.is_nodata_raw_spec(dtype, r0)
                                                && 2u64 <= crate::quant::float_exp_spec(dtype, r0)
                                                && add(crate::quant::float_exp_spec(dtype, r0), 1u64) < crate::quant::float_exp_mask_spec(dtype))
                                                ==> float_rel_elem_dither_active_spec(
                                                    dtype, nd, r1, keepbits, ck, k as nat,
                                                ))
                                        ))
                                    }))
                                })),
                    {
                        let wits: Vec<DitherElemWitness> = if need_rel_dith && lossy_wire_active && !pure_rel_mode {
                            dither_witness_block_hint(dir_ref, dtype, data, dec_slice, ck_opt.unwrap(), start, end)
                        } else {
                            Vec::new()
                        };
                        let mut dstream = if need_rel_dith {
                            DitherStream16::new(ck_opt.unwrap())
                        } else {
                            DitherStream16::new([0u32; 4])
                        };
                        let mut rok = true;
                        let mut i: usize = start;
                        while i < end && rok
                            invariant
                                start <= i <= end <= num_elems,
                                dtype.is_float_spec(),
                                bw == dtype.byte_width_spec(),
                                data@.len() == (num_elems as nat) * (bw as nat),
                                dec_slice@.len() == data@.len(),
                                need_rel_dith ==> (ck_opt.is_some() && dstream.key_spec() == ck_opt.unwrap() && dstream.wf(ck_opt.unwrap()) && keep_eff_sz == keep_signed_zero && cats_slice@.len() == 0),
                                pure_rel_mode == (
                                    unclamped
                                    && keepbits <= 50u32
                                    && add(keepbits, 2u32) <= crate::quant::float_mant_bits_spec(dtype)
                                    && matches!(nd, NodataValue::None | NodataValue::FloatNaN)
                                ),
                                rok ==> (forall|k: int| #![trigger le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int))]
                                    start as int <= k < i as int ==> ({
                                        let r0 = le_bytes_to_u64_spec(data@, dtype, k * (bw as int));
                                        let r1 = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                                        float_rel_elem_ok(
                                            dtype,
                                            nd,
                                            if nd.is_nodata_raw_spec(dtype, r0)
                                                || crate::quant::seq_contains_u64_spec(cats_slice@, r0)
                                                || keep_eff_sz
                                                || nd.is_nodata_raw_spec(dtype, 0u64)
                                                || crate::quant::seq_contains_u64_spec(cats_slice@, 0u64)
                                            {
                                                r0
                                            } else {
                                                canonicalize_float_zero_raw_spec(dtype, r0)
                                            },
                                            r1,
                                            keepbits,
                                        )
                                        && cat_and_valid_range_elem_ok(
                                            dtype, nd, vr_val, cats_slice@, r0, r1,
                                        )
                                        && zero_and_sign_elem_ok(
                                            dtype, nd, vr_val, cats_slice@, pres_zero, !keep_signed_zero, exp_keep_sz, r0, r1,
                                        )
                                        && (need_rel_dith ==> ({
                                            let ck = ck_opt.unwrap();
                                            float_rel_elem_dither_or_exact_spec(
                                                dtype, nd, r0, r1, keepbits, keep_signed_zero, ck, k as nat,
                                            )
                                            && (pure_rel_mode ==> (
                                                r1 == float_rel_dither_pure_elem_spec(
                                                    dtype, nd, r0, keepbits, keep_signed_zero,
                                                    dither_u64_at_spec(ck, k as nat),
                                                )
                                                && ((!nd.is_nodata_raw_spec(dtype, r0)
                                                    && 2u64 <= crate::quant::float_exp_spec(dtype, r0)
                                                    && add(crate::quant::float_exp_spec(dtype, r0), 1u64) < crate::quant::float_exp_mask_spec(dtype))
                                                    ==> float_rel_elem_dither_active_spec(
                                                        dtype, nd, r1, keepbits, ck, k as nat,
                                                    ))
                                            ))
                                        }))
                                    })),
                            decreases if rok { 1int } else { 0int }, end - i,
                        {
                            proof {
                                lemma_elem_byte_end(i as int, num_elems as int, bw as int);
                            }
                            let r0 = read_raw_element(data, dtype, i);
                            let r1 = read_raw_element(dec_slice, dtype, i);
                            let r_eff = if nd.is_nodata_raw(dtype, r0)
                                || crate::quant::slice_contains_u64_exec(cats_slice, r0)
                                || keep_eff_sz
                                || nd.is_nodata_raw(dtype, 0)
                                || crate::quant::slice_contains_u64_exec(cats_slice, 0)
                            {
                                r0
                            } else {
                                canonicalize_float_zero_raw(dtype, r0)
                            };
                            if !float_rel_elem_check_exec(dtype, nd, r_eff, r1, keepbits)
                                || !cat_and_valid_range_elem_check_exec(
                                    dtype, nd, vr_val, cats_slice, r0, r1,
                                )
                                || !zero_and_sign_elem_check_exec(
                                    dtype, nd, vr_val, cats_slice, pres_zero, !keep_signed_zero, exp_keep_sz, r0, r1,
                                )
                            {
                                rok = false;
                            } else if need_rel_dith {
                                proof {
                                    assert(!crate::quant::seq_contains_u64_spec(cats_slice@, r0));
                                }
                                let ck = ck_opt.unwrap();
                                if !lossy_wire_active && r1 != r_eff {
                                    rok = false;
                                } else if pure_rel_mode {
                                    let expected_r1 = float_rel_dither_elem_exec(
                                        dtype, nd, r0, keepbits, keep_signed_zero, ck, i,
                                    );
                                    if r1 != expected_r1 {
                                        rok = false;
                                    }
                                } else {
                                    let wi = i - start;
                                    if wi >= wits.len() {
                                        rok = false;
                                    } else {
                                        let w = wits[wi];
                                        let r64 = dstream.get(i);
                                        if !check_float_rel_dither_or_exact_r64_exec(
                                            dtype, nd, r0, r1, keepbits, keep_signed_zero, w.rel_wire, r64, ck, i,
                                        ) {
                                            rok = false;
                                        }
                                    }
                                }
                            }
                            if rok {
                                i += 1;
                            }
                        }
                        rok
                    };
                    let ghost rel_pred = |k: int| -> bool {
                        let r0 = le_bytes_to_u64_spec(data@, dtype, k * (bw as int));
                        let r1 = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                        float_rel_elem_ok(
                            dtype,
                            nd,
                            if nd.is_nodata_raw_spec(dtype, r0)
                                || crate::quant::seq_contains_u64_spec(cats_slice@, r0)
                                || keep_eff_sz
                                || nd.is_nodata_raw_spec(dtype, 0u64)
                                || crate::quant::seq_contains_u64_spec(cats_slice@, 0u64)
                            {
                                r0
                            } else {
                                canonicalize_float_zero_raw_spec(dtype, r0)
                            },
                            r1,
                            keepbits,
                        )
                        && cat_and_valid_range_elem_ok(
                            dtype, nd, vr_val, cats_slice@, r0, r1,
                        )
                        && zero_and_sign_elem_ok(
                            dtype, nd, vr_val, cats_slice@, pres_zero, !keep_signed_zero, exp_keep_sz, r0, r1,
                        )
                        && (need_rel_dith ==> ({
                            let ck = ck_opt.unwrap();
                            float_rel_elem_dither_or_exact_spec(
                                dtype, nd, r0, r1, keepbits, keep_signed_zero, ck, k as nat,
                            )
                            && (pure_rel_mode ==> (
                                r1 == float_rel_dither_pure_elem_spec(
                                    dtype, nd, r0, keepbits, keep_signed_zero,
                                    dither_u64_at_spec(ck, k as nat),
                                )
                                && ((!nd.is_nodata_raw_spec(dtype, r0)
                                    && 2u64 <= crate::quant::float_exp_spec(dtype, r0)
                                    && add(crate::quant::float_exp_spec(dtype, r0), 1u64) < crate::quant::float_exp_mask_spec(dtype))
                                    ==> float_rel_elem_dither_active_spec(
                                        dtype, nd, r1, keepbits, ck, k as nat,
                                    ))
                            ))
                        }))
                    };
                    let block_fn = |bi: usize| -> (ok: bool)
                        requires
                            bi < n_blocks,
                        ensures
                            ok ==> ({
                                let s_nat: nat = (bi as nat) * (WITNESS_BLOCK_ELEMS as nat);
                                let e_nat: nat = if ((bi as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat) <= (num_elems as nat) {
                                    ((bi as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat)
                                } else {
                                    num_elems as nat
                                };
                                forall|k: int| (s_nat as int) <= k < (e_nat as int) ==> #[trigger] rel_pred(k)
                            }),
                    {
                        let (start, end) = witness_block_bounds(bi, n_blocks, num_elems);
                        let rok = check_rel_range(start, end);
                        proof {
                            if rok {
                                assert forall|k: int| start as int <= k < end as int implies #[trigger] rel_pred(k) by {
                                    let _ = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                                };
                            }
                        }
                        rok
                    };
                    let all_ok = verify_blocks_parallel(num_elems, n_blocks, eff_threads, Ghost(rel_pred), &block_fn);
                    proof {
                        if all_ok {
                            assert(dec_slice@ == dec_bytes@);
                            assert forall|k: int| #![trigger le_bytes_to_u64_spec(dec_bytes@, dtype, k * (bw as int))]
                                0 <= k < num_elems as int
                            implies rel_pred(k) by {
                                assert(rel_pred(k));
                            };
                        }
                    }
                    if all_ok {
                        if let Some(sd) = subchunk_dither {
                            if sd.len() != cand_stats.num_subchunks {
                                return Err(LpcodecError::InvalidConfig(
                                    "subchunk_dither slice length does not match subchunk count",
                                ));
                            }
                        }
                        return Ok((cand_enc, cand_stats));
                    }
                }
            }
        }
        Err(e) => {
            if !unclamped {
                return Err(e);
            }
        }
    }

    if !unclamped {
        return Err(LpcodecError::InvalidConfig(
            "relative valid_range or categorical_values candidate failed verification",
        ));
    }

    // Constructive total fallback:
    let ck_opt = if subchunk_dither.is_some() {
        None
    } else {
        resolve_rel_dither_key_exec(config.dither, num_elems)
    };
    let fb_buf: Vec<u8> = match ck_opt {
        None => {
            if keep_signed_zero {
                let mut cp = crate::decoder::make_u8_zeros(data.len());
                let mut bi: usize = 0;
                while bi < data.len()
                    invariant
                        0 <= bi <= data@.len(),
                        cp@.len() == data@.len(),
                        forall|k: int| 0 <= k < bi ==> cp@[k] == data@[k],
                    decreases data@.len() - bi,
                {
                    cp[bi] = data[bi];
                    bi += 1;
                }
                proof {
                    assert(cp@ =~= data@);
                    assert(!valid_range_forbids_neg_zero_spec(dtype, config.valid_range));
                    assert forall|i: int| #![trigger le_bytes_to_u64_spec(cp@, dtype, i * (bw as int))]
                        0 <= i < num_elems as int
                    implies (float_rel_elem_ok(
                        dtype,
                        nd,
                        le_bytes_to_u64_spec(data@, dtype, i * (bw as int)),
                        le_bytes_to_u64_spec(cp@, dtype, i * (bw as int)),
                        keepbits,
                    ) && zero_and_sign_elem_ok(
                        dtype,
                        nd,
                        config.valid_range,
                        config.categorical_values@,
                        config.preserve_zero_in_lossy,
                        !keep_signed_zero,
                        keep_signed_zero && config.preserve_signed_zero == Some(true),
                        le_bytes_to_u64_spec(data@, dtype, i * (bw as int)),
                        le_bytes_to_u64_spec(cp@, dtype, i * (bw as int)),
                    )) by {
                        lemma_elem_byte_end(i, num_elems as int, bw as int);
                        let r0 = le_bytes_to_u64_spec(data@, dtype, i * (bw as int));
                        lemma_le_bytes_to_u64_masked(data@, dtype, i * (bw as int));
                        crate::quant::lemma_float_rel_elem_ok_refl(dtype, nd, r0, keepbits);
                    };
                }
                cp
            } else {
                let cz = build_canonicalized_float_zero_buf(
                    data,
                    dtype,
                    nd,
                    config.categorical_values.as_slice(),
                    true,
                    num_elems,
                );
                proof {
                    assert(!valid_range_forbids_neg_zero_spec(dtype, config.valid_range));
                    assert forall|i: int| #![trigger le_bytes_to_u64_spec(cz@, dtype, i * (bw as int))]
                        0 <= i < num_elems as int
                    implies (float_rel_elem_ok(
                        dtype,
                        nd,
                        if nd.is_nodata_raw_spec(dtype, le_bytes_to_u64_spec(data@, dtype, i * (bw as int)))
                            || nd.is_nodata_raw_spec(dtype, 0u64)
                        {
                            le_bytes_to_u64_spec(data@, dtype, i * (bw as int))
                        } else {
                            canonicalize_float_zero_raw_spec(dtype, le_bytes_to_u64_spec(data@, dtype, i * (bw as int)))
                        },
                        le_bytes_to_u64_spec(cz@, dtype, i * (bw as int)),
                        keepbits,
                    ) && zero_and_sign_elem_ok(
                        dtype,
                        nd,
                        config.valid_range,
                        config.categorical_values@,
                        config.preserve_zero_in_lossy,
                        !keep_signed_zero,
                        keep_signed_zero && config.preserve_signed_zero == Some(true),
                        le_bytes_to_u64_spec(data@, dtype, i * (bw as int)),
                        le_bytes_to_u64_spec(cz@, dtype, i * (bw as int)),
                    )) by {
                        lemma_elem_byte_end(i, num_elems as int, bw as int);
                        let r0 = le_bytes_to_u64_spec(data@, dtype, i * (bw as int));
                        assert(!crate::quant::seq_contains_u64_spec(config.categorical_values@, r0));
                        assert(!crate::quant::seq_contains_u64_spec(config.categorical_values@, 0u64));
                        let r1 = le_bytes_to_u64_spec(cz@, dtype, i * (bw as int));
                        lemma_le_bytes_to_u64_masked(cz@, dtype, i * (bw as int));
                        crate::quant::lemma_float_rel_elem_ok_refl(dtype, nd, r1, keepbits);
                        if !nd.is_nodata_raw_spec(dtype, r0) {
                            let neg_z: u64 = 1u64 << sub(dtype.bit_width_spec(), 1u32);
                            if r0 == 0u64 {
                                match dtype {
                                    Dtype::F16 => { assert(((0u64 >> 10u32) & 0x1Fu64) == 0u64 && (0u64 & 0x3FFu64) == 0u64) by (bit_vector); }
                                    Dtype::BF16 => { assert(((0u64 >> 7u32) & 0xFFu64) == 0u64 && (0u64 & 0x7Fu64) == 0u64) by (bit_vector); }
                                    Dtype::F32 => { assert(((0u64 >> 23u32) & 0xFFu64) == 0u64 && (0u64 & 0x7F_FFFFu64) == 0u64) by (bit_vector); }
                                    _ => { assert(((0u64 >> 52u32) & 0x7FFu64) == 0u64 && (0u64 & 0x000F_FFFF_FFFF_FFFFu64) == 0u64) by (bit_vector); }
                                }
                                assert(float_is_zero_spec(dtype, r0));
                                assert(r1 == 0u64);
                            } else if r0 == neg_z && !nd.is_nodata_raw_spec(dtype, 0u64) {
                                match dtype {
                                    Dtype::F16 => { assert((((1u64 << 15u32) >> 10u32) & 0x1Fu64) == 0u64 && ((1u64 << 15u32) & 0x3FFu64) == 0u64) by (bit_vector); }
                                    Dtype::BF16 => { assert((((1u64 << 15u32) >> 7u32) & 0xFFu64) == 0u64 && ((1u64 << 15u32) & 0x7Fu64) == 0u64) by (bit_vector); }
                                    Dtype::F32 => { assert((((1u64 << 31u32) >> 23u32) & 0xFFu64) == 0u64 && ((1u64 << 31u32) & 0x7F_FFFFu64) == 0u64) by (bit_vector); }
                                    _ => { assert((((1u64 << 63u32) >> 52u32) & 0x7FFu64) == 0u64 && ((1u64 << 63u32) & 0x000F_FFFF_FFFF_FFFFu64) == 0u64) by (bit_vector); }
                                }
                                assert(float_is_zero_spec(dtype, r0));
                                assert(r1 == 0u64);
                            }
                        }
                    };
                }
                cz
            }
        }
        Some(ck) => {
            let mut out = crate::decoder::make_u8_zeros(data.len());
            let mut i: usize = 0;
            while i < num_elems
                invariant
                    0 <= i <= num_elems,
                    dtype.is_float_spec(),
                    matches!(config.valid_range, ValidRange::None),
                    config.categorical_values@.len() == 0,
                    bw == dtype.byte_width_spec(),
                    data@.len() == (num_elems as nat) * (bw as nat),
                    out@.len() == data@.len(),
                    forall|k: int| #![trigger le_bytes_to_u64_spec(out@, dtype, k * (bw as int))]
                        0 <= k < i as int ==> ({
                            let r0 = le_bytes_to_u64_spec(data@, dtype, k * (bw as int));
                            let r1 = le_bytes_to_u64_spec(out@, dtype, k * (bw as int));
                            float_rel_elem_ok(
                                dtype,
                                nd,
                                if nd.is_nodata_raw_spec(dtype, r0)
                                    || keep_signed_zero
                                    || nd.is_nodata_raw_spec(dtype, 0u64)
                                {
                                    r0
                                } else {
                                    canonicalize_float_zero_raw_spec(dtype, r0)
                                },
                                r1,
                                keepbits,
                            )
                            && float_rel_elem_dither_or_exact_spec(
                                dtype, nd, r0, r1, keepbits, keep_signed_zero, ck, k as nat,
                            )
                            && zero_and_sign_elem_ok(
                                dtype,
                                nd,
                                config.valid_range,
                                config.categorical_values@,
                                config.preserve_zero_in_lossy,
                                !keep_signed_zero,
                                keep_signed_zero && config.preserve_signed_zero == Some(true),
                                r0,
                                r1,
                            )
                            && ((keepbits <= 50u32
                                && add(keepbits, 2u32) <= crate::quant::float_mant_bits_spec(dtype)
                                && matches!(nd, NodataValue::None | NodataValue::FloatNaN))
                                ==> (
                                    r1 == float_rel_dither_pure_elem_spec(
                                        dtype, nd, r0, keepbits, keep_signed_zero,
                                        dither_u64_at_spec(ck, k as nat),
                                    )
                                    && ((!nd.is_nodata_raw_spec(dtype, r0)
                                        && 2u64 <= crate::quant::float_exp_spec(dtype, r0)
                                        && add(crate::quant::float_exp_spec(dtype, r0), 1u64) < crate::quant::float_exp_mask_spec(dtype))
                                        ==> float_rel_elem_dither_active_spec(
                                            dtype, nd, r1, keepbits, ck, k as nat,
                                        ))
                                ))
                        }),
                decreases num_elems - i,
            {
                proof {
                    lemma_elem_byte_end(i as int, num_elems as int, bw as int);
                }
                let r0 = read_raw_element(data, dtype, i);
                let r1 = float_rel_dither_elem_exec(
                    dtype,
                    nd,
                    r0,
                    keepbits,
                    keep_signed_zero,
                    ck,
                    i,
                );
                let ghost prev_out = out@;
                write_raw_element(out.as_mut_slice(), dtype, i, r1);
                i += 1;
                proof {
                    let bwi = bw as int;
                    let mod_lo = ((i - 1) as int) * bwi;
                    let mod_hi = mod_lo + bwi;
                    assert(!valid_range_forbids_neg_zero_spec(dtype, config.valid_range));
                    assert(!crate::quant::seq_contains_u64_spec(config.categorical_values@, r0));
                    if !nd.is_nodata_raw_spec(dtype, r0) {
                        match dtype {
                            Dtype::F16 => { assert(((0u64 >> 10u32) & 0x1Fu64) == 0u64 && (0u64 & 0x3FFu64) == 0u64) by (bit_vector); }
                            Dtype::BF16 => { assert(((0u64 >> 7u32) & 0xFFu64) == 0u64 && (0u64 & 0x7Fu64) == 0u64) by (bit_vector); }
                            Dtype::F32 => { assert(((0u64 >> 23u32) & 0xFFu64) == 0u64 && (0u64 & 0x7F_FFFFu64) == 0u64) by (bit_vector); }
                            _ => { assert(((0u64 >> 52u32) & 0x7FFu64) == 0u64 && (0u64 & 0x000F_FFFF_FFFF_FFFFu64) == 0u64) by (bit_vector); }
                        }
                        assert(float_is_zero_spec(dtype, 0u64));
                        let neg_z: u64 = 1u64 << sub(dtype.bit_width_spec(), 1u32);
                        if r0 == 0u64 {
                            let r_in = if keep_signed_zero { r0 } else { canonicalize_float_zero_raw_spec(dtype, r0) };
                            assert(r_in == 0u64);
                            assert(r1 == 0u64);
                        } else if r0 == neg_z {
                            match dtype {
                                Dtype::F16 => { assert((((1u64 << 15u32) >> 10u32) & 0x1Fu64) == 0u64 && ((1u64 << 15u32) & 0x3FFu64) == 0u64) by (bit_vector); }
                                Dtype::BF16 => { assert((((1u64 << 15u32) >> 7u32) & 0xFFu64) == 0u64 && ((1u64 << 15u32) & 0x7Fu64) == 0u64) by (bit_vector); }
                                Dtype::F32 => { assert((((1u64 << 31u32) >> 23u32) & 0xFFu64) == 0u64 && ((1u64 << 31u32) & 0x7F_FFFFu64) == 0u64) by (bit_vector); }
                                _ => { assert((((1u64 << 63u32) >> 52u32) & 0x7FFu64) == 0u64 && ((1u64 << 63u32) & 0x000F_FFFF_FFFF_FFFFu64) == 0u64) by (bit_vector); }
                            }
                            assert(float_is_zero_spec(dtype, r0));
                            if keep_signed_zero {
                                assert(r1 == neg_z);
                            } else {
                                assert(canonicalize_float_zero_raw_spec(dtype, r0) == 0u64);
                                if !nd.is_nodata_raw_spec(dtype, 0u64) {
                                    assert(r1 == 0u64);
                                }
                            }
                        }
                    }
                    assert forall|k: int| #![trigger le_bytes_to_u64_spec(out@, dtype, k * bwi)]
                        0 <= k < i as int
                    implies ({
                        let rk0 = le_bytes_to_u64_spec(data@, dtype, k * bwi);
                        let rk1 = le_bytes_to_u64_spec(out@, dtype, k * bwi);
                        float_rel_elem_ok(
                            dtype,
                            nd,
                            if nd.is_nodata_raw_spec(dtype, rk0)
                                || keep_signed_zero
                                || nd.is_nodata_raw_spec(dtype, 0u64)
                            {
                                rk0
                            } else {
                                canonicalize_float_zero_raw_spec(dtype, rk0)
                            },
                            rk1,
                            keepbits,
                        )
                        && float_rel_elem_dither_or_exact_spec(
                            dtype, nd, rk0, rk1, keepbits, keep_signed_zero, ck, k as nat,
                        )
                        && zero_and_sign_elem_ok(
                            dtype,
                            nd,
                            config.valid_range,
                            config.categorical_values@,
                            config.preserve_zero_in_lossy,
                            !keep_signed_zero,
                            keep_signed_zero && config.preserve_signed_zero == Some(true),
                            rk0,
                            rk1,
                        )
                        && ((keepbits <= 50u32
                            && add(keepbits, 2u32) <= crate::quant::float_mant_bits_spec(dtype)
                            && matches!(nd, NodataValue::None | NodataValue::FloatNaN))
                            ==> (
                                rk1 == float_rel_dither_pure_elem_spec(
                                    dtype, nd, rk0, keepbits, keep_signed_zero,
                                    dither_u64_at_spec(ck, k as nat),
                                )
                                && ((!nd.is_nodata_raw_spec(dtype, rk0)
                                    && 2u64 <= crate::quant::float_exp_spec(dtype, rk0)
                                    && add(crate::quant::float_exp_spec(dtype, rk0), 1u64) < crate::quant::float_exp_mask_spec(dtype))
                                    ==> float_rel_elem_dither_active_spec(
                                        dtype, nd, rk1, keepbits, ck, k as nat,
                                    ))
                            ))
                    }) by {
                        if k < (i - 1) as int {
                            assert(k * bwi + bwi <= mod_lo) by (nonlinear_arith)
                                requires 0 <= k < (i - 1) as int, bwi >= 1, mod_lo == ((i - 1) as int) * bwi;
                            crate::tile_proof::lemma_le_bytes_frame(
                                prev_out, out@, dtype, k, mod_lo, mod_hi,
                            );
                        }
                    };
                }
            }
            out
        }
    };

    let (raw_enc, raw_stats) = encode_chunk_raw_std_verified(
        fb_buf.as_slice(), dtype, shape, num_elems, def_sc, def_num_sc, ck_opt,
    );
    proof {
        assert(!valid_range_forbids_neg_zero_spec(dtype, config.valid_range));
        assert forall|i: int| #![trigger le_bytes_to_u64_spec(fb_buf@, dtype, i * (bw as int))]
            0 <= i < num_elems as int
        implies (cat_and_valid_range_elem_ok(
            dtype,
            nd,
            config.valid_range,
            config.categorical_values@,
            le_bytes_to_u64_spec(data@, dtype, i * (bw as int)),
            le_bytes_to_u64_spec(fb_buf@, dtype, i * (bw as int)),
        ) && zero_and_sign_elem_ok(
            dtype,
            nd,
            config.valid_range,
            config.categorical_values@,
            config.preserve_zero_in_lossy,
            !keep_signed_zero,
            keep_signed_zero && config.preserve_signed_zero == Some(true),
            le_bytes_to_u64_spec(data@, dtype, i * (bw as int)),
            le_bytes_to_u64_spec(fb_buf@, dtype, i * (bw as int)),
        )) by {
            let r0 = le_bytes_to_u64_spec(data@, dtype, i * (bw as int));
            let r1 = le_bytes_to_u64_spec(fb_buf@, dtype, i * (bw as int));
            assert(!crate::quant::seq_contains_u64_spec(config.categorical_values@, r0));
            assert(!crate::quant::seq_contains_u64_spec(config.categorical_values@, r1));
            if !nd.is_nodata_raw_spec(dtype, r0) && float_is_finite_spec(dtype, r0) && !keep_signed_zero && float_is_zero_spec(dtype, r0) {
                match dtype {
                    Dtype::F16 => { assert(((0u64 >> 10u32) & 0x1Fu64) == 0u64) by (bit_vector); }
                    Dtype::BF16 => { assert(((0u64 >> 7u32) & 0xFFu64) == 0u64) by (bit_vector); }
                    Dtype::F32 => { assert(((0u64 >> 23u32) & 0xFFu64) == 0u64) by (bit_vector); }
                    _ => { assert(((0u64 >> 52u32) & 0x7FFu64) == 0u64) by (bit_vector); }
                }
            }
        };
    }
    if let Some(sd) = subchunk_dither {
        if sd.len() != raw_stats.num_subchunks {
            return Err(LpcodecError::InvalidConfig(
                "subchunk_dither slice length does not match subchunk count",
            ));
        }
    }
    Ok((raw_enc, raw_stats))
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(70))]
pub(crate) fn encode_array_int_abs_rev0(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    step: u64,
    subchunk_dither: Option<&[SubchunkDither]>,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    requires
        !dtype.is_float_spec(),
        1u64 <= step && step <= dtype.width_mask_spec(),
    ensures
        (subchunk_dither.is_none()
            && crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config))
            ==> res.is_ok(),
        config.subchunk_target_elems == 0 ==> res.is_err(),
        !nodata_wf_rev0_spec(config.nodata, Rev0Dtype::from_base_dtype_spec(dtype)) ==> res.is_err(),
        !valid_range_wf_rev0_spec(Rev0Dtype::from_base_dtype_spec(dtype), config.valid_range)
            ==> res.is_err(),
        !categorical_values_wf_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.categorical_values@,
        ) ==> res.is_err(),
        match res {
            Ok((encoded, stats)) => {
                shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                && ({
                    let num_elems = shape_prod_spec(shape@, shape@.len() as int) as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && stats.num_subchunks <= num_elems)
                    && (match subchunk_dither {
                        Some(sd) => sd@.len() == stats.num_subchunks,
                        None => true,
                    })
                    && match spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    spec_decode_array(encoded@, max_elems) == Some((dtype, shape@, dec_bytes)))
                            && (forall|i: int| #![trigger le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> ({
                                    let r0 = le_bytes_to_u64_spec(data@, dtype, i * bw);
                                    let r1 = le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                    int_abs_elem_ok(dtype, nd, r0, r1, step)
                                    && cat_and_valid_range_elem_ok(
                                        dtype,
                                        nd,
                                        config.valid_range,
                                        config.categorical_values@,
                                        r0,
                                        r1,
                                    )
                                    && ((config.preserve_zero_in_lossy
                                        && !nd.is_nodata_raw_spec(dtype, r0)
                                        && r0 == 0u64) ==> r1 == 0u64)
                                }))
                            && ((matches!(config.valid_range, ValidRange::None) && subchunk_dither.is_none())
                                ==> chunk_abs_dither_integrity_spec(
                                    data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                    config.dither, config.preserve_signed_zero, stats.dither_chunk_key,
                                ))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    let (num_elems, def_sc, def_num_sc) = validate_shape_and_config_std(data, dtype, shape, config)?;
    let nd = config.nodata.normalize_for_dtype(dtype);
    let unclamped = config.valid_range.is_none() && config.categorical_values.is_empty();
    let bw = dtype.byte_width();
    let rdt = Rev0Dtype::from_base_dtype(dtype);

    match encode_chunk_rev0_hint(data, rdt, shape, config, subchunk_dither) {
        Ok((cand_enc, mut cand_stats)) => {
            if let Some((dir, dec_bytes)) = check_cand_common(
                cand_enc.as_slice(),
                &mut cand_stats,
                dtype,
                shape,
                num_elems,
                config.num_threads,
                false,
            ) {
                let need_abs_dith = config.valid_range.is_none()
                    && subchunk_dither.is_none()
                    && num_elems > 0
                    && !matches!(config.dither, DitherMode::None);
                let lossy_wire_active = !dir.is_chunk_raw() && dir.tile_hdr.lossy_spec.is_some();
                if need_abs_dith && !lossy_wire_active && cand_stats.dither_chunk_key.is_none() {
                    cand_stats.dither_chunk_key = resolve_abs_dither_key_exec(config.dither, num_elems);
                }
                let wire_key_ok: bool = if !need_abs_dith
                    || (!lossy_wire_active && dir.chunk_dither_key().is_none())
                {
                    true
                } else {
                    dir.chunk_dither_key() == cand_stats.dither_chunk_key
                };
                let dither_key_ok: bool = if !wire_key_ok {
                    false
                } else if !need_abs_dith {
                    true
                } else {
                    match config.dither {
                        DitherMode::Seeded(k) | DitherMode::SeededWithRelative(k) => {
                            cand_stats.dither_chunk_key == Some(k)
                        }
                        _ => cand_stats.dither_chunk_key.is_some(),
                    }
                };
                if dither_key_ok {
                    let n_blocks = witness_block_count(num_elems);
                    let eff_threads = crate::par::effective_threads(config.num_threads, num_elems);
                    let dec_slice = dec_bytes.as_slice();
                    let dir_ref = &dir;
                    let ck_opt = cand_stats.dither_chunk_key;
                    let pres_zero = config.preserve_zero_in_lossy;
                    let vr_val = config.valid_range;
                    let cats_slice = config.categorical_values.as_slice();
                    let check_int_range = |start: usize, end: usize| -> (ok: bool)
                        requires
                            start <= end <= num_elems,
                            !dtype.is_float_spec(),
                            1u64 <= step && step <= dtype.width_mask_spec(),
                            bw == dtype.byte_width_spec(),
                            data@.len() == (num_elems as nat) * (bw as nat),
                            dec_slice@.len() == data@.len(),
                            need_abs_dith ==> ck_opt.is_some(),
                        ensures
                            ok ==> (forall|k: int| #![trigger le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int))]
                                start as int <= k < end as int ==> ({
                                    let r0 = le_bytes_to_u64_spec(data@, dtype, k * (bw as int));
                                    let r1 = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                                    int_abs_elem_ok(dtype, nd, r0, r1, step)
                                    && cat_and_valid_range_elem_ok(
                                        dtype, nd, vr_val, cats_slice@, r0, r1,
                                    )
                                    && ((pres_zero
                                        && !nd.is_nodata_raw_spec(dtype, r0)
                                        && r0 == 0u64) ==> r1 == 0u64)
                                    && (need_abs_dith ==> int_elem_dither_or_exact_spec(
                                        dtype, r0, r1, ck_opt.unwrap(), k as nat,
                                    ))
                                })),
                    {
                        let wits: Vec<DitherElemWitness> = if need_abs_dith && lossy_wire_active {
                            dither_witness_block_hint(dir_ref, dtype, data, dec_slice, ck_opt.unwrap(), start, end)
                        } else {
                            Vec::new()
                        };
                        let mut dstream = if need_abs_dith {
                            DitherStream16::new(ck_opt.unwrap())
                        } else {
                            DitherStream16::new([0u32; 4])
                        };
                        let mut rok = true;
                        let mut i: usize = start;
                        while i < end && rok
                            invariant
                                start <= i <= end <= num_elems,
                                !dtype.is_float_spec(),
                                1u64 <= step && step <= dtype.width_mask_spec(),
                                bw == dtype.byte_width_spec(),
                                data@.len() == (num_elems as nat) * (bw as nat),
                                dec_slice@.len() == data@.len(),
                                need_abs_dith ==> (ck_opt.is_some() && dstream.key_spec() == ck_opt.unwrap() && dstream.wf(ck_opt.unwrap())),
                                rok ==> (forall|k: int| #![trigger le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int))]
                                    start as int <= k < i as int ==> ({
                                        let r0 = le_bytes_to_u64_spec(data@, dtype, k * (bw as int));
                                        let r1 = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                                        int_abs_elem_ok(dtype, nd, r0, r1, step)
                                        && cat_and_valid_range_elem_ok(
                                            dtype, nd, vr_val, cats_slice@, r0, r1,
                                        )
                                        && ((pres_zero
                                            && !nd.is_nodata_raw_spec(dtype, r0)
                                            && r0 == 0u64) ==> r1 == 0u64)
                                        && (need_abs_dith ==> int_elem_dither_or_exact_spec(
                                            dtype, r0, r1, ck_opt.unwrap(), k as nat,
                                        ))
                                    })),
                            decreases if rok { 1int } else { 0int }, end - i,
                        {
                            proof {
                                lemma_elem_byte_end(i as int, num_elems as int, bw as int);
                            }
                            let r0 = read_raw_element(data, dtype, i);
                            let r1 = read_raw_element(dec_slice, dtype, i);
                            let zero_ok = !pres_zero
                                || nd.is_nodata_raw(dtype, r0)
                                || r0 != 0
                                || r1 == 0;
                            if !zero_ok
                                || !int_abs_elem_check_exec(dtype, nd, r0, r1, step)
                                || !cat_and_valid_range_elem_check_exec(
                                    dtype, nd, vr_val, cats_slice, r0, r1,
                                )
                            {
                                rok = false;
                            } else if need_abs_dith {
                                let ck = ck_opt.unwrap();
                                if !lossy_wire_active {
                                    if r1 != r0 {
                                        rok = false;
                                    }
                                } else {
                                    let wi = i - start;
                                    if wi >= wits.len() {
                                        rok = false;
                                    } else {
                                        let w = wits[wi];
                                        let r64 = dstream.get(i);
                                        if !check_int_dither_or_exact_r64_exec(dtype, r0, r1, w.int_step, w.q, r64, ck, i) {
                                            rok = false;
                                        }
                                    }
                                }
                            }
                            if rok {
                                i += 1;
                            }
                        }
                        rok
                    };
                    let ghost int_pred = |k: int| -> bool {
                        let r0 = le_bytes_to_u64_spec(data@, dtype, k * (bw as int));
                        let r1 = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                        int_abs_elem_ok(dtype, nd, r0, r1, step)
                        && cat_and_valid_range_elem_ok(
                            dtype, nd, vr_val, cats_slice@, r0, r1,
                        )
                        && ((pres_zero
                            && !nd.is_nodata_raw_spec(dtype, r0)
                            && r0 == 0u64) ==> r1 == 0u64)
                        && (need_abs_dith ==> int_elem_dither_or_exact_spec(
                            dtype, r0, r1, ck_opt.unwrap(), k as nat,
                        ))
                    };
                    let block_fn = |bi: usize| -> (ok: bool)
                        requires
                            bi < n_blocks,
                        ensures
                            ok ==> ({
                                let s_nat: nat = (bi as nat) * (WITNESS_BLOCK_ELEMS as nat);
                                let e_nat: nat = if ((bi as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat) <= (num_elems as nat) {
                                    ((bi as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat)
                                } else {
                                    num_elems as nat
                                };
                                forall|k: int| (s_nat as int) <= k < (e_nat as int) ==> #[trigger] int_pred(k)
                            }),
                    {
                        let (start, end) = witness_block_bounds(bi, n_blocks, num_elems);
                        let rok = check_int_range(start, end);
                        proof {
                            if rok {
                                assert forall|k: int| start as int <= k < end as int implies #[trigger] int_pred(k) by {
                                    let _ = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                                };
                            }
                        }
                        rok
                    };
                    let all_ok = verify_blocks_parallel(num_elems, n_blocks, eff_threads, Ghost(int_pred), &block_fn);
                    proof {
                        if all_ok {
                            assert(dec_slice@ == dec_bytes@);
                            assert forall|k: int| #![trigger le_bytes_to_u64_spec(dec_bytes@, dtype, k * (bw as int))]
                                0 <= k < num_elems as int
                            implies int_pred(k) by {
                                assert(int_pred(k));
                            };
                        }
                    }
                    if all_ok {
                        if let Some(sd) = subchunk_dither {
                            if sd.len() != cand_stats.num_subchunks {
                                return Err(LpcodecError::InvalidConfig(
                                    "subchunk_dither slice length does not match subchunk count",
                                ));
                            }
                        }
                        return Ok((cand_enc, cand_stats));
                    }
                }
            }
        }
        Err(e) => {
            if !unclamped {
                return Err(e);
            }
        }
    }

    if !unclamped {
        return Err(LpcodecError::InvalidConfig(
            "int_abs valid_range or categorical_values candidate failed verification",
        ));
    }

    // Constructive total fallback (`r1 == r0` exact passthrough):
    let ck_opt = if subchunk_dither.is_some() {
        None
    } else {
        resolve_abs_dither_key_exec(config.dither, num_elems)
    };
    let (raw_enc, raw_stats) = encode_chunk_raw_std_verified(
        data, dtype, shape, num_elems, def_sc, def_num_sc, ck_opt,
    );
    proof {
        assert forall|i: int| #![trigger le_bytes_to_u64_spec(data@, dtype, i * (bw as int))]
            0 <= i < num_elems as int
        implies ({
            let r0 = le_bytes_to_u64_spec(data@, dtype, i * (bw as int));
            int_abs_elem_ok(dtype, nd, r0, r0, step)
            && cat_and_valid_range_elem_ok(
                dtype, nd, config.valid_range, config.categorical_values@, r0, r0,
            )
        }) by {
            lemma_elem_byte_end(i, num_elems as int, bw as int);
            let r0 = le_bytes_to_u64_spec(data@, dtype, i * (bw as int));
            lemma_le_bytes_to_u64_masked(data@, dtype, i * (bw as int));
            assert(!crate::quant::seq_contains_u64_spec(config.categorical_values@, r0));
        };
    }
    if let Some(sd) = subchunk_dither {
        if sd.len() != raw_stats.num_subchunks {
            return Err(LpcodecError::InvalidConfig(
                "subchunk_dither slice length does not match subchunk count",
            ));
        }
    }
    Ok((raw_enc, raw_stats))
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(70))]
pub(crate) fn encode_array_float_abs_rev0(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    clean_bits: u64,
    subchunk_dither: Option<&[SubchunkDither]>,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    requires
        dtype.is_float_spec(),
        float_is_finite_spec(Dtype::F64, clean_bits),
        !float_sign_bit_spec(Dtype::F64, clean_bits),
    ensures
        (subchunk_dither.is_none()
            && crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config))
            ==> res.is_ok(),
        config.subchunk_target_elems == 0 ==> res.is_err(),
        !nodata_wf_rev0_spec(config.nodata, Rev0Dtype::from_base_dtype_spec(dtype)) ==> res.is_err(),
        !valid_range_wf_rev0_spec(Rev0Dtype::from_base_dtype_spec(dtype), config.valid_range)
            ==> res.is_err(),
        !categorical_values_wf_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.categorical_values@,
        ) ==> res.is_err(),
        match res {
            Ok((encoded, stats)) => {
                shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                && ({
                    let num_elems = shape_prod_spec(shape@, shape@.len() as int) as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && stats.num_subchunks <= num_elems)
                    && (match subchunk_dither {
                        Some(sd) => sd@.len() == stats.num_subchunks,
                        None => true,
                    })
                    && match spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    spec_decode_array(encoded@, max_elems) == Some((dtype, shape@, dec_bytes)))
                            && (forall|i: int| #![trigger le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> ({
                                    let r0 = le_bytes_to_u64_spec(data@, dtype, i * bw);
                                    let r1 = le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                    float_abs_elem_ok(dtype, nd, r0, r1, clean_bits)
                                    && cat_and_valid_range_elem_ok(
                                        dtype,
                                        nd,
                                        config.valid_range,
                                        config.categorical_values@,
                                        r0,
                                        r1,
                                    )
                                    && zero_and_sign_elem_ok(
                                        dtype,
                                        nd,
                                        config.valid_range,
                                        config.categorical_values@,
                                        config.preserve_zero_in_lossy,
                                        config.preserve_signed_zero == Some(false),
                                        config.preserve_signed_zero == Some(true),
                                        r0,
                                        r1,
                                    )
                                }))
                            && ((matches!(config.valid_range, ValidRange::None) && subchunk_dither.is_none())
                                ==> chunk_abs_dither_integrity_spec(
                                    data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                    config.dither, config.preserve_signed_zero, stats.dither_chunk_key,
                                ))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    let (num_elems, def_sc, def_num_sc) = validate_shape_and_config_std(data, dtype, shape, config)?;
    let nd = config.nodata.normalize_for_dtype(dtype);
    let unclamped = config.valid_range.is_none() && config.categorical_values.is_empty();
    let bw = dtype.byte_width();
    let rdt = Rev0Dtype::from_base_dtype(dtype);
    let keep_sz: bool = match config.preserve_signed_zero {
        Some(b) => b,
        None => true,
    };
    let pres_zero = config.preserve_zero_in_lossy;
    let exp_uns_sz = matches!(config.preserve_signed_zero, Some(false));
    let exp_keep_sz = matches!(config.preserve_signed_zero, Some(true));

    match encode_chunk_rev0_hint(data, rdt, shape, config, subchunk_dither) {
        Ok((cand_enc, mut cand_stats)) => {
            if let Some((dir, dec_bytes)) = check_cand_common(
                cand_enc.as_slice(),
                &mut cand_stats,
                dtype,
                shape,
                num_elems,
                config.num_threads,
                false,
            ) {
                let need_abs_dith = config.valid_range.is_none()
                    && subchunk_dither.is_none()
                    && num_elems > 0
                    && !matches!(config.dither, DitherMode::None);
                let lossy_wire_active = !dir.is_chunk_raw() && dir.tile_hdr.lossy_spec.is_some();
                if need_abs_dith && !lossy_wire_active && cand_stats.dither_chunk_key.is_none() {
                    cand_stats.dither_chunk_key = resolve_abs_dither_key_exec(config.dither, num_elems);
                }
                let wire_key_ok: bool = if !need_abs_dith
                    || (!lossy_wire_active && dir.chunk_dither_key().is_none())
                {
                    true
                } else {
                    dir.chunk_dither_key() == cand_stats.dither_chunk_key
                };
                let dither_key_ok: bool = if !wire_key_ok {
                    false
                } else if !need_abs_dith {
                    true
                } else {
                    match config.dither {
                        DitherMode::Seeded(k) | DitherMode::SeededWithRelative(k) => {
                            cand_stats.dither_chunk_key == Some(k)
                        }
                        _ => cand_stats.dither_chunk_key.is_some(),
                    }
                };
                if dither_key_ok {
                    let n_blocks = witness_block_count(num_elems);
                    let eff_threads = crate::par::effective_threads(config.num_threads, num_elems);
                    let dec_slice = dec_bytes.as_slice();
                    let dir_ref = &dir;
                    let ck_opt = cand_stats.dither_chunk_key;
                    let vr_val = config.valid_range;
                    let cats_slice = config.categorical_values.as_slice();
                    let check_flt_range = |start: usize, end: usize| -> (ok: bool)
                        requires
                            start <= end <= num_elems,
                            dtype.is_float_spec(),
                            float_is_finite_spec(Dtype::F64, clean_bits),
                            !float_sign_bit_spec(Dtype::F64, clean_bits),
                            bw == dtype.byte_width_spec(),
                            data@.len() == (num_elems as nat) * (bw as nat),
                            dec_slice@.len() == data@.len(),
                            need_abs_dith ==> ck_opt.is_some(),
                        ensures
                            ok ==> (forall|k: int| #![trigger le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int))]
                                start as int <= k < end as int ==> ({
                                    let r0 = le_bytes_to_u64_spec(data@, dtype, k * (bw as int));
                                    let r1 = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                                    float_abs_elem_ok(dtype, nd, r0, r1, clean_bits)
                                    && cat_and_valid_range_elem_ok(
                                        dtype, nd, vr_val, cats_slice@, r0, r1,
                                    )
                                    && zero_and_sign_elem_ok(
                                        dtype, nd, vr_val, cats_slice@, pres_zero, exp_uns_sz, exp_keep_sz, r0, r1,
                                    )
                                    && (need_abs_dith ==> float_abs_elem_dither_or_exact_spec(
                                        dtype, r0, r1, keep_sz, ck_opt.unwrap(), k as nat,
                                    ))
                                })),
                    {
                        let wits: Vec<DitherElemWitness> = if need_abs_dith && lossy_wire_active {
                            dither_witness_block_hint(dir_ref, dtype, data, dec_slice, ck_opt.unwrap(), start, end)
                        } else {
                            Vec::new()
                        };
                        let mut dstream = if need_abs_dith {
                            DitherStream16::new(ck_opt.unwrap())
                        } else {
                            DitherStream16::new([0u32; 4])
                        };
                        let mut rok = true;
                        let mut i: usize = start;
                        while i < end && rok
                            invariant
                                start <= i <= end <= num_elems,
                                dtype.is_float_spec(),
                                float_is_finite_spec(Dtype::F64, clean_bits),
                                !float_sign_bit_spec(Dtype::F64, clean_bits),
                                bw == dtype.byte_width_spec(),
                                data@.len() == (num_elems as nat) * (bw as nat),
                                dec_slice@.len() == data@.len(),
                                need_abs_dith ==> (ck_opt.is_some() && dstream.key_spec() == ck_opt.unwrap() && dstream.wf(ck_opt.unwrap())),
                                rok ==> (forall|k: int| #![trigger le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int))]
                                    start as int <= k < i as int ==> ({
                                        let r0 = le_bytes_to_u64_spec(data@, dtype, k * (bw as int));
                                        let r1 = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                                        float_abs_elem_ok(dtype, nd, r0, r1, clean_bits)
                                        && cat_and_valid_range_elem_ok(
                                            dtype, nd, vr_val, cats_slice@, r0, r1,
                                        )
                                        && zero_and_sign_elem_ok(
                                            dtype, nd, vr_val, cats_slice@, pres_zero, exp_uns_sz, exp_keep_sz, r0, r1,
                                        )
                                        && (need_abs_dith ==> float_abs_elem_dither_or_exact_spec(
                                            dtype, r0, r1, keep_sz, ck_opt.unwrap(), k as nat,
                                        ))
                                    })),
                            decreases if rok { 1int } else { 0int }, end - i,
                        {
                            proof {
                                lemma_elem_byte_end(i as int, num_elems as int, bw as int);
                            }
                            let r0 = read_raw_element(data, dtype, i);
                            let r1 = read_raw_element(dec_slice, dtype, i);
                            if !float_abs_elem_check_exec(dtype, nd, r0, r1, clean_bits)
                                || !cat_and_valid_range_elem_check_exec(
                                    dtype, nd, vr_val, cats_slice, r0, r1,
                                )
                                || !zero_and_sign_elem_check_exec(
                                    dtype, nd, vr_val, cats_slice, pres_zero, exp_uns_sz, exp_keep_sz, r0, r1,
                                )
                            {
                                rok = false;
                            } else if need_abs_dith {
                                let ck = ck_opt.unwrap();
                                if !lossy_wire_active {
                                    let cz = canonicalize_float_zero_raw(dtype, r0);
                                    let exact_ok = r1 == r0
                                        || (!keep_sz && cz == 0 && r1 == 0);
                                    proof {
                                        if !keep_sz && cz == 0u64 && !float_is_zero_spec(dtype, r0) {
                                            assert(r0 == 0u64);
                                            match dtype {
                                                Dtype::F16 => { assert(((0u64 >> 10u32) & 0x1Fu64) == 0u64 && (0u64 & 0x3FFu64) == 0u64) by (bit_vector); }
                                                Dtype::BF16 => { assert(((0u64 >> 7u32) & 0xFFu64) == 0u64 && (0u64 & 0x7Fu64) == 0u64) by (bit_vector); }
                                                Dtype::F32 => { assert(((0u64 >> 23u32) & 0xFFu64) == 0u64 && (0u64 & 0x7F_FFFFu64) == 0u64) by (bit_vector); }
                                                _ => { assert(((0u64 >> 52u32) & 0x7FFu64) == 0u64 && (0u64 & 0x000F_FFFF_FFFF_FFFFu64) == 0u64) by (bit_vector); }
                                            }
                                            assert(float_is_zero_spec(dtype, r0));
                                        }
                                    }
                                    if !exact_ok {
                                        rok = false;
                                    }
                                } else {
                                    let wi = i - start;
                                    if wi >= wits.len() {
                                        rok = false;
                                    } else {
                                        let w = wits[wi];
                                        let r64 = dstream.get(i);
                                        let dith_ok = if w.is_compand {
                                            check_compand_dither_or_exact_r64_exec(
                                                dtype, r0, r1, keep_sz, w.compand, w.q, r64, ck, i,
                                            )
                                        } else {
                                            check_float_abs_dither_or_exact_r64_exec(
                                                dtype, r0, r1, keep_sz, w.sbits, w.b_bits, w.q, r64, ck, i,
                                            )
                                        };
                                        if !dith_ok {
                                            rok = false;
                                        }
                                    }
                                }
                            }
                            if rok {
                                i += 1;
                            }
                        }
                        rok
                    };
                    let ghost flt_pred = |k: int| -> bool {
                        let r0 = le_bytes_to_u64_spec(data@, dtype, k * (bw as int));
                        let r1 = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                        float_abs_elem_ok(dtype, nd, r0, r1, clean_bits)
                        && cat_and_valid_range_elem_ok(
                            dtype, nd, vr_val, cats_slice@, r0, r1,
                        )
                        && zero_and_sign_elem_ok(
                            dtype, nd, vr_val, cats_slice@, pres_zero, exp_uns_sz, exp_keep_sz, r0, r1,
                        )
                        && (need_abs_dith ==> float_abs_elem_dither_or_exact_spec(
                            dtype, r0, r1, keep_sz, ck_opt.unwrap(), k as nat,
                        ))
                    };
                    let block_fn = |bi: usize| -> (ok: bool)
                        requires
                            bi < n_blocks,
                        ensures
                            ok ==> ({
                                let s_nat: nat = (bi as nat) * (WITNESS_BLOCK_ELEMS as nat);
                                let e_nat: nat = if ((bi as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat) <= (num_elems as nat) {
                                    ((bi as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat)
                                } else {
                                    num_elems as nat
                                };
                                forall|k: int| (s_nat as int) <= k < (e_nat as int) ==> #[trigger] flt_pred(k)
                            }),
                    {
                        let (start, end) = witness_block_bounds(bi, n_blocks, num_elems);
                        let rok = check_flt_range(start, end);
                        proof {
                            if rok {
                                assert forall|k: int| start as int <= k < end as int implies #[trigger] flt_pred(k) by {
                                    let _ = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                                };
                            }
                        }
                        rok
                    };
                    let all_ok = verify_blocks_parallel(num_elems, n_blocks, eff_threads, Ghost(flt_pred), &block_fn);
                    proof {
                        if all_ok {
                            assert(dec_slice@ == dec_bytes@);
                            assert forall|k: int| #![trigger le_bytes_to_u64_spec(dec_bytes@, dtype, k * (bw as int))]
                                0 <= k < num_elems as int
                            implies flt_pred(k) by {
                                assert(flt_pred(k));
                            };
                        }
                    }
                    if all_ok {
                        if let Some(sd) = subchunk_dither {
                            if sd.len() != cand_stats.num_subchunks {
                                return Err(LpcodecError::InvalidConfig(
                                    "subchunk_dither slice length does not match subchunk count",
                                ));
                            }
                        }
                        return Ok((cand_enc, cand_stats));
                    }
                }
            }
        }
        Err(e) => {
            if !unclamped {
                return Err(e);
            }
        }
    }

    if !unclamped {
        return Err(LpcodecError::InvalidConfig(
            "float_abs valid_range or categorical_values candidate failed verification",
        ));
    }

    // Constructive total fallback (`r1 == r0` or `-0.0 -> +0.0` when `preserve_signed_zero == Some(false)`):
    let ck_opt = if subchunk_dither.is_some() {
        None
    } else {
        resolve_abs_dither_key_exec(config.dither, num_elems)
    };
    let fb_owned: Option<Vec<u8>> = if !keep_sz {
        Some(build_canonicalized_float_zero_buf(
            data,
            dtype,
            nd,
            config.categorical_values.as_slice(),
            true,
            num_elems,
        ))
    } else {
        None
    };
    let fb_slice: &[u8] = match &fb_owned {
        Some(v) => v.as_slice(),
        None => data,
    };
    let (raw_enc, raw_stats) = encode_chunk_raw_std_verified(
        fb_slice, dtype, shape, num_elems, def_sc, def_num_sc, ck_opt,
    );
    proof {
        assert(!valid_range_forbids_neg_zero_spec(dtype, config.valid_range));
        assert forall|i: int| #![trigger le_bytes_to_u64_spec(fb_slice@, dtype, i * (bw as int))]
            0 <= i < num_elems as int
        implies ({
            let r0 = le_bytes_to_u64_spec(data@, dtype, i * (bw as int));
            let r1 = le_bytes_to_u64_spec(fb_slice@, dtype, i * (bw as int));
            float_abs_elem_ok(dtype, nd, r0, r1, clean_bits)
            && cat_and_valid_range_elem_ok(
                dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
            )
            && zero_and_sign_elem_ok(
                dtype, nd, config.valid_range, config.categorical_values@, pres_zero, exp_uns_sz, exp_keep_sz, r0, r1,
            )
            && (ck_opt.is_some() ==> float_abs_elem_dither_or_exact_spec(
                dtype, r0, r1, keep_sz, ck_opt.unwrap(), i as nat,
            ))
        }) by {
            lemma_elem_byte_end(i, num_elems as int, bw as int);
            let r0 = le_bytes_to_u64_spec(data@, dtype, i * (bw as int));
            let r1 = le_bytes_to_u64_spec(fb_slice@, dtype, i * (bw as int));
            lemma_le_bytes_to_u64_masked(data@, dtype, i * (bw as int));
            lemma_le_bytes_to_u64_masked(fb_slice@, dtype, i * (bw as int));
            assert(crate::quant::float_scaled_int_spec(Dtype::F64, clean_bits) >= 0);
            assert(!crate::quant::seq_contains_u64_spec(config.categorical_values@, r0));
            assert(!crate::quant::seq_contains_u64_spec(config.categorical_values@, r1));
            if r1 != r0 {
                assert(!keep_sz && !nd.is_nodata_raw_spec(dtype, r0) && !nd.is_nodata_raw_spec(dtype, 0u64));
                assert(r1 == canonicalize_float_zero_raw_spec(dtype, r0));
                assert(float_is_zero_spec(dtype, r0));
                assert(r1 == 0u64);
                match dtype {
                    Dtype::F16 => { assert(((0u64 >> 10u32) & 0x1Fu64) == 0u64 && (0u64 & 0x3FFu64) == 0u64) by (bit_vector); }
                    Dtype::BF16 => { assert(((0u64 >> 7u32) & 0xFFu64) == 0u64 && (0u64 & 0x7Fu64) == 0u64) by (bit_vector); }
                    Dtype::F32 => { assert(((0u64 >> 23u32) & 0xFFu64) == 0u64 && (0u64 & 0x7F_FFFFu64) == 0u64) by (bit_vector); }
                    _ => { assert(((0u64 >> 52u32) & 0x7FFu64) == 0u64 && (0u64 & 0x000F_FFFF_FFFF_FFFFu64) == 0u64) by (bit_vector); }
                }
                assert(float_is_finite_spec(dtype, r0) && float_is_finite_spec(dtype, 0u64));
                let (_, sig0, sh0) = crate::quant::float_dyadic_shifted_spec(dtype, r0);
                let (_, sig1, sh1) = crate::quant::float_dyadic_shifted_spec(dtype, 0u64);
                assert(sig0 == 0nat && sig1 == 0nat);
                assert(0nat * vstd::arithmetic::power2::pow2(sh0) == 0nat) by (nonlinear_arith);
                assert(0nat * vstd::arithmetic::power2::pow2(sh1) == 0nat) by (nonlinear_arith);
                assert(crate::quant::float_scaled_int_spec(dtype, r0) == 0);
                assert(crate::quant::float_scaled_int_spec(dtype, 0u64) == 0);
            } else if !keep_sz && !nd.is_nodata_raw_spec(dtype, r0) && !nd.is_nodata_raw_spec(dtype, 0u64) {
                let neg_z: u64 = 1u64 << sub(dtype.bit_width_spec(), 1u32);
                if r0 == neg_z {
                    match dtype {
                        Dtype::F16 => { assert((((1u64 << 15u32) >> 10u32) & 0x1Fu64) == 0u64 && ((1u64 << 15u32) & 0x3FFu64) == 0u64 && (1u64 << 15u32) != 0u64) by (bit_vector); }
                        Dtype::BF16 => { assert((((1u64 << 15u32) >> 7u32) & 0xFFu64) == 0u64 && ((1u64 << 15u32) & 0x7Fu64) == 0u64 && (1u64 << 15u32) != 0u64) by (bit_vector); }
                        Dtype::F32 => { assert((((1u64 << 31u32) >> 23u32) & 0xFFu64) == 0u64 && ((1u64 << 31u32) & 0x7F_FFFFu64) == 0u64 && (1u64 << 31u32) != 0u64) by (bit_vector); }
                        _ => { assert((((1u64 << 63u32) >> 52u32) & 0x7FFu64) == 0u64 && ((1u64 << 63u32) & 0x000F_FFFF_FFFF_FFFFu64) == 0u64 && (1u64 << 63u32) != 0u64) by (bit_vector); }
                    }
                    assert(neg_z != 0u64);
                    assert(float_is_zero_spec(dtype, r0));
                    assert(canonicalize_float_zero_raw_spec(dtype, r0) == 0u64);
                    assert(r1 == 0u64);
                    assert(false);
                }
            }
        };
    }
    if let Some(sd) = subchunk_dither {
        if sd.len() != raw_stats.num_subchunks {
            return Err(LpcodecError::InvalidConfig(
                "subchunk_dither slice length does not match subchunk count",
            ));
        }
    }
    Ok((raw_enc, raw_stats))
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn encode_array_float_abs_and_rel_rev0(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    clean_bits: u64,
    keepbits: u32,
    subchunk_dither: Option<&[SubchunkDither]>,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    requires
        dtype.is_float_spec(),
        clean_bits > 0u64,
        float_is_finite_spec(Dtype::F64, clean_bits),
        !float_sign_bit_spec(Dtype::F64, clean_bits),
    ensures
        (subchunk_dither.is_none()
            && crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config))
            ==> res.is_ok(),
        config.subchunk_target_elems == 0 ==> res.is_err(),
        !nodata_wf_rev0_spec(config.nodata, Rev0Dtype::from_base_dtype_spec(dtype)) ==> res.is_err(),
        !valid_range_wf_rev0_spec(Rev0Dtype::from_base_dtype_spec(dtype), config.valid_range)
            ==> res.is_err(),
        !categorical_values_wf_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.categorical_values@,
        ) ==> res.is_err(),
        match res {
            Ok((encoded, stats)) => {
                shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
                && ({
                    let num_elems = shape_prod_spec(shape@, shape@.len() as int) as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    let keep_sz: bool = match config.preserve_signed_zero {
                        Some(b) => b,
                        None => true,
                    };
                    let keep_eff_sz = keep_sz && !valid_range_forbids_neg_zero_spec(dtype, config.valid_range);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && stats.num_subchunks <= num_elems)
                    && (match subchunk_dither {
                        Some(sd) => sd@.len() == stats.num_subchunks,
                        None => true,
                    })
                    && match spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    spec_decode_array(encoded@, max_elems) == Some((dtype, shape@, dec_bytes)))
                            && (forall|i: int| #![trigger le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> ({
                                    let r0 = le_bytes_to_u64_spec(data@, dtype, i * bw);
                                    let r1 = le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                    (float_abs_elem_ok(dtype, nd, r0, r1, clean_bits)
                                        || float_rel_elem_ok(
                                            dtype,
                                            nd,
                                            crate::quant::canonicalize_float_zero_safe_spec(
                                                dtype, nd, config.categorical_values@, keep_eff_sz, r0,
                                            ),
                                            r1,
                                            keepbits,
                                        ))
                                    && cat_and_valid_range_elem_ok(
                                        dtype,
                                        nd,
                                        config.valid_range,
                                        config.categorical_values@,
                                        r0,
                                        r1,
                                    )
                                    && zero_and_sign_elem_ok(
                                        dtype,
                                        nd,
                                        config.valid_range,
                                        config.categorical_values@,
                                        config.preserve_zero_in_lossy,
                                        config.preserve_signed_zero == Some(false),
                                        config.preserve_signed_zero == Some(true),
                                        r0,
                                        r1,
                                    )
                                }))
                            && ((matches!(config.valid_range, ValidRange::None) && subchunk_dither.is_none())
                                ==> chunk_abs_dither_integrity_spec(
                                    data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                    config.dither, config.preserve_signed_zero, stats.dither_chunk_key,
                                ))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    let (num_elems, def_sc, def_num_sc) = validate_shape_and_config_std(data, dtype, shape, config)?;
    let nd = config.nodata.normalize_for_dtype(dtype);
    let unclamped = config.valid_range.is_none() && config.categorical_values.is_empty();
    let bw = dtype.byte_width();
    let rdt = Rev0Dtype::from_base_dtype(dtype);
    let keep_sz: bool = match config.preserve_signed_zero {
        Some(b) => b,
        None => true,
    };
    let keep_eff_sz =
        keep_sz && !valid_range_forbids_neg_zero_exec(dtype, config.valid_range);
    let pres_zero = config.preserve_zero_in_lossy;
    let exp_uns_sz = matches!(config.preserve_signed_zero, Some(false));
    let exp_keep_sz = matches!(config.preserve_signed_zero, Some(true));

    match encode_chunk_rev0_hint(data, rdt, shape, config, subchunk_dither) {
        Ok((cand_enc, mut cand_stats)) => {
            if let Some((dir, dec_bytes)) = check_cand_common(
                cand_enc.as_slice(),
                &mut cand_stats,
                dtype,
                shape,
                num_elems,
                config.num_threads,
                false,
            ) {
                let need_abs_dith = config.valid_range.is_none()
                    && subchunk_dither.is_none()
                    && num_elems > 0
                    && !matches!(config.dither, DitherMode::None);
                let lossy_wire_active = !dir.is_chunk_raw() && dir.tile_hdr.lossy_spec.is_some();
                if need_abs_dith && !lossy_wire_active && cand_stats.dither_chunk_key.is_none() {
                    cand_stats.dither_chunk_key = resolve_abs_dither_key_exec(config.dither, num_elems);
                }
                let wire_key_ok: bool = if !need_abs_dith
                    || (!lossy_wire_active && dir.chunk_dither_key().is_none())
                {
                    true
                } else {
                    dir.chunk_dither_key() == cand_stats.dither_chunk_key
                };
                let dither_key_ok: bool = if !wire_key_ok {
                    false
                } else if !need_abs_dith {
                    true
                } else {
                    match config.dither {
                        DitherMode::Seeded(k) | DitherMode::SeededWithRelative(k) => {
                            cand_stats.dither_chunk_key == Some(k)
                        }
                        _ => cand_stats.dither_chunk_key.is_some(),
                    }
                };
                if dither_key_ok {
                    let n_blocks = witness_block_count(num_elems);
                    let eff_threads = crate::par::effective_threads(config.num_threads, num_elems);
                    let dec_slice = dec_bytes.as_slice();
                    let dir_ref = &dir;
                    let ck_opt = cand_stats.dither_chunk_key;
                    let vr_val = config.valid_range;
                    let cats_slice = config.categorical_values.as_slice();
                    let check_ar_range = |start: usize, end: usize| -> (ok: bool)
                        requires
                            start <= end <= num_elems,
                            dtype.is_float_spec(),
                            float_is_finite_spec(Dtype::F64, clean_bits),
                            !float_sign_bit_spec(Dtype::F64, clean_bits),
                            bw == dtype.byte_width_spec(),
                            data@.len() == (num_elems as nat) * (bw as nat),
                            dec_slice@.len() == data@.len(),
                            need_abs_dith ==> ck_opt.is_some(),
                        ensures
                            ok ==> (forall|k: int| #![trigger le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int))]
                                start as int <= k < end as int ==> ({
                                    let r0 = le_bytes_to_u64_spec(data@, dtype, k * (bw as int));
                                    let r1 = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                                    (float_abs_elem_ok(dtype, nd, r0, r1, clean_bits)
                                        || float_rel_elem_ok(
                                            dtype,
                                            nd,
                                            crate::quant::canonicalize_float_zero_safe_spec(
                                                dtype, nd, cats_slice@, keep_eff_sz, r0,
                                            ),
                                            r1,
                                            keepbits,
                                        ))
                                    && cat_and_valid_range_elem_ok(
                                        dtype, nd, vr_val, cats_slice@, r0, r1,
                                    )
                                    && zero_and_sign_elem_ok(
                                        dtype, nd, vr_val, cats_slice@, pres_zero, exp_uns_sz, exp_keep_sz, r0, r1,
                                    )
                                    && (need_abs_dith ==> float_abs_elem_dither_or_exact_spec(
                                        dtype, r0, r1, keep_sz, ck_opt.unwrap(), k as nat,
                                    ))
                                })),
                    {
                        let wits: Vec<DitherElemWitness> = if need_abs_dith && lossy_wire_active {
                            dither_witness_block_hint(dir_ref, dtype, data, dec_slice, ck_opt.unwrap(), start, end)
                        } else {
                            Vec::new()
                        };
                        let mut dstream = if need_abs_dith {
                            DitherStream16::new(ck_opt.unwrap())
                        } else {
                            DitherStream16::new([0u32; 4])
                        };
                        let mut rok = true;
                        let mut i: usize = start;
                        while i < end && rok
                            invariant
                                start <= i <= end <= num_elems,
                                dtype.is_float_spec(),
                                float_is_finite_spec(Dtype::F64, clean_bits),
                                !float_sign_bit_spec(Dtype::F64, clean_bits),
                                bw == dtype.byte_width_spec(),
                                data@.len() == (num_elems as nat) * (bw as nat),
                                dec_slice@.len() == data@.len(),
                                need_abs_dith ==> (ck_opt.is_some() && dstream.key_spec() == ck_opt.unwrap() && dstream.wf(ck_opt.unwrap())),
                                rok ==> (forall|k: int| #![trigger le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int))]
                                    start as int <= k < i as int ==> ({
                                        let r0 = le_bytes_to_u64_spec(data@, dtype, k * (bw as int));
                                        let r1 = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                                        (float_abs_elem_ok(dtype, nd, r0, r1, clean_bits)
                                            || float_rel_elem_ok(
                                                dtype,
                                                nd,
                                                crate::quant::canonicalize_float_zero_safe_spec(
                                                    dtype, nd, cats_slice@, keep_eff_sz, r0,
                                                ),
                                                r1,
                                                keepbits,
                                            ))
                                        && cat_and_valid_range_elem_ok(
                                            dtype, nd, vr_val, cats_slice@, r0, r1,
                                        )
                                        && zero_and_sign_elem_ok(
                                            dtype, nd, vr_val, cats_slice@, pres_zero, exp_uns_sz, exp_keep_sz, r0, r1,
                                        )
                                        && (need_abs_dith ==> float_abs_elem_dither_or_exact_spec(
                                            dtype, r0, r1, keep_sz, ck_opt.unwrap(), k as nat,
                                        ))
                                    })),
                            decreases if rok { 1int } else { 0int }, end - i,
                        {
                            proof {
                                lemma_elem_byte_end(i as int, num_elems as int, bw as int);
                            }
                            let r0 = read_raw_element(data, dtype, i);
                            let r1 = read_raw_element(dec_slice, dtype, i);
                            let r_eff = if nd.is_nodata_raw(dtype, r0)
                                || crate::quant::slice_contains_u64_exec(cats_slice, r0)
                                || keep_eff_sz
                                || nd.is_nodata_raw(dtype, 0)
                                || crate::quant::slice_contains_u64_exec(cats_slice, 0)
                            {
                                r0
                            } else {
                                canonicalize_float_zero_raw(dtype, r0)
                            };
                            let bound_ok = float_abs_elem_check_exec(dtype, nd, r0, r1, clean_bits)
                                || float_rel_elem_check_exec(dtype, nd, r_eff, r1, keepbits);
                            if !bound_ok
                                || !cat_and_valid_range_elem_check_exec(
                                    dtype, nd, vr_val, cats_slice, r0, r1,
                                )
                                || !zero_and_sign_elem_check_exec(
                                    dtype, nd, vr_val, cats_slice, pres_zero, exp_uns_sz, exp_keep_sz, r0, r1,
                                )
                            {
                                rok = false;
                            } else if need_abs_dith {
                                let ck = ck_opt.unwrap();
                                if !lossy_wire_active {
                                    let cz = canonicalize_float_zero_raw(dtype, r0);
                                    let exact_ok = r1 == r0 || (!keep_sz && cz == 0 && r1 == 0);
                                    proof {
                                        if !keep_sz && cz == 0u64 && !float_is_zero_spec(dtype, r0) {
                                            assert(r0 == 0u64);
                                            match dtype {
                                                Dtype::F16 => { assert(((0u64 >> 10u32) & 0x1Fu64) == 0u64 && (0u64 & 0x3FFu64) == 0u64) by (bit_vector); }
                                                Dtype::BF16 => { assert(((0u64 >> 7u32) & 0xFFu64) == 0u64 && (0u64 & 0x7Fu64) == 0u64) by (bit_vector); }
                                                Dtype::F32 => { assert(((0u64 >> 23u32) & 0xFFu64) == 0u64 && (0u64 & 0x7F_FFFFu64) == 0u64) by (bit_vector); }
                                                _ => { assert(((0u64 >> 52u32) & 0x7FFu64) == 0u64 && (0u64 & 0x000F_FFFF_FFFF_FFFFu64) == 0u64) by (bit_vector); }
                                            }
                                            assert(float_is_zero_spec(dtype, r0));
                                        }
                                    }
                                    if !exact_ok {
                                        rok = false;
                                    }
                                } else {
                                    let wi = i - start;
                                    if wi >= wits.len() {
                                        rok = false;
                                    } else {
                                        let w = wits[wi];
                                        let r64 = dstream.get(i);
                                        let dith_ok = if w.is_compand {
                                            check_compand_dither_or_exact_r64_exec(
                                                dtype, r0, r1, keep_sz, w.compand, w.q, r64, ck, i,
                                            )
                                        } else {
                                            check_float_abs_dither_or_exact_r64_exec(
                                                dtype, r0, r1, keep_sz, w.sbits, w.b_bits, w.q, r64, ck, i,
                                            )
                                        };
                                        if !dith_ok {
                                            rok = false;
                                        }
                                    }
                                }
                            }
                            if rok {
                                i += 1;
                            }
                        }
                        rok
                    };
                    let ghost ar_pred = |k: int| -> bool {
                        let r0 = le_bytes_to_u64_spec(data@, dtype, k * (bw as int));
                        let r1 = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                        (float_abs_elem_ok(dtype, nd, r0, r1, clean_bits)
                            || float_rel_elem_ok(
                                dtype,
                                nd,
                                crate::quant::canonicalize_float_zero_safe_spec(
                                    dtype, nd, cats_slice@, keep_eff_sz, r0,
                                ),
                                r1,
                                keepbits,
                            ))
                        && cat_and_valid_range_elem_ok(
                            dtype, nd, vr_val, cats_slice@, r0, r1,
                        )
                        && zero_and_sign_elem_ok(
                            dtype, nd, vr_val, cats_slice@, pres_zero, exp_uns_sz, exp_keep_sz, r0, r1,
                        )
                        && (need_abs_dith ==> float_abs_elem_dither_or_exact_spec(
                            dtype, r0, r1, keep_sz, ck_opt.unwrap(), k as nat,
                        ))
                    };
                    let block_fn = |bi: usize| -> (ok: bool)
                        requires
                            bi < n_blocks,
                        ensures
                            ok ==> ({
                                let s_nat: nat = (bi as nat) * (WITNESS_BLOCK_ELEMS as nat);
                                let e_nat: nat = if ((bi as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat) <= (num_elems as nat) {
                                    ((bi as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat)
                                } else {
                                    num_elems as nat
                                };
                                forall|k: int| (s_nat as int) <= k < (e_nat as int) ==> #[trigger] ar_pred(k)
                            }),
                    {
                        let (start, end) = witness_block_bounds(bi, n_blocks, num_elems);
                        let rok = check_ar_range(start, end);
                        proof {
                            if rok {
                                assert forall|k: int| start as int <= k < end as int implies #[trigger] ar_pred(k) by {
                                    let _ = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                                };
                            }
                        }
                        rok
                    };
                    let all_ok = verify_blocks_parallel(num_elems, n_blocks, eff_threads, Ghost(ar_pred), &block_fn);
                    proof {
                        if all_ok {
                            assert(dec_slice@ == dec_bytes@);
                            assert forall|k: int| #![trigger le_bytes_to_u64_spec(dec_bytes@, dtype, k * (bw as int))]
                                0 <= k < num_elems as int
                            implies ar_pred(k) by {
                                assert(ar_pred(k));
                            };
                        }
                    }
                    if all_ok {
                        if let Some(sd) = subchunk_dither {
                            if sd.len() != cand_stats.num_subchunks {
                                return Err(LpcodecError::InvalidConfig(
                                    "subchunk_dither slice length does not match subchunk count",
                                ));
                            }
                        }
                        return Ok((cand_enc, cand_stats));
                    }
                }
            }
        }
        Err(e) => {
            if !unclamped {
                return Err(e);
            }
        }
    }

    if !unclamped {
        return Err(LpcodecError::InvalidConfig(
            "float_abs_and_rel valid_range or categorical_values candidate failed verification",
        ));
    }

    let ck_opt = if subchunk_dither.is_some() {
        None
    } else {
        resolve_abs_dither_key_exec(config.dither, num_elems)
    };
    let fb_owned: Option<Vec<u8>> = if !keep_sz {
        Some(build_canonicalized_float_zero_buf(
            data,
            dtype,
            nd,
            config.categorical_values.as_slice(),
            true,
            num_elems,
        ))
    } else {
        None
    };
    let fb_slice: &[u8] = match &fb_owned {
        Some(v) => v.as_slice(),
        None => data,
    };
    let (raw_enc, raw_stats) = encode_chunk_raw_std_verified(
        fb_slice, dtype, shape, num_elems, def_sc, def_num_sc, ck_opt,
    );
    proof {
        assert(!valid_range_forbids_neg_zero_spec(dtype, config.valid_range));
        assert forall|i: int| #![trigger le_bytes_to_u64_spec(fb_slice@, dtype, i * (bw as int))]
            0 <= i < num_elems as int
        implies ({
            let r0 = le_bytes_to_u64_spec(data@, dtype, i * (bw as int));
            let r1 = le_bytes_to_u64_spec(fb_slice@, dtype, i * (bw as int));
            float_abs_elem_ok(dtype, nd, r0, r1, clean_bits)
            && cat_and_valid_range_elem_ok(
                dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
            )
            && zero_and_sign_elem_ok(
                dtype, nd, config.valid_range, config.categorical_values@, pres_zero, exp_uns_sz, exp_keep_sz, r0, r1,
            )
            && (ck_opt.is_some() ==> float_abs_elem_dither_or_exact_spec(
                dtype, r0, r1, keep_sz, ck_opt.unwrap(), i as nat,
            ))
        }) by {
            lemma_elem_byte_end(i, num_elems as int, bw as int);
            let r0 = le_bytes_to_u64_spec(data@, dtype, i * (bw as int));
            let r1 = le_bytes_to_u64_spec(fb_slice@, dtype, i * (bw as int));
            lemma_le_bytes_to_u64_masked(data@, dtype, i * (bw as int));
            lemma_le_bytes_to_u64_masked(fb_slice@, dtype, i * (bw as int));
            assert(crate::quant::float_scaled_int_spec(Dtype::F64, clean_bits) >= 0);
            assert(!crate::quant::seq_contains_u64_spec(config.categorical_values@, r0));
            assert(!crate::quant::seq_contains_u64_spec(config.categorical_values@, r1));
            if r1 != r0 {
                assert(!keep_sz && !nd.is_nodata_raw_spec(dtype, r0) && !nd.is_nodata_raw_spec(dtype, 0u64));
                assert(r1 == canonicalize_float_zero_raw_spec(dtype, r0));
                assert(float_is_zero_spec(dtype, r0));
                assert(r1 == 0u64);
                match dtype {
                    Dtype::F16 => { assert(((0u64 >> 10u32) & 0x1Fu64) == 0u64 && (0u64 & 0x3FFu64) == 0u64) by (bit_vector); }
                    Dtype::BF16 => { assert(((0u64 >> 7u32) & 0xFFu64) == 0u64 && (0u64 & 0x7Fu64) == 0u64) by (bit_vector); }
                    Dtype::F32 => { assert(((0u64 >> 23u32) & 0xFFu64) == 0u64 && (0u64 & 0x7F_FFFFu64) == 0u64) by (bit_vector); }
                    _ => { assert(((0u64 >> 52u32) & 0x7FFu64) == 0u64 && (0u64 & 0x000F_FFFF_FFFF_FFFFu64) == 0u64) by (bit_vector); }
                }
                assert(float_is_finite_spec(dtype, r0) && float_is_finite_spec(dtype, 0u64));
                let (_, sig0, sh0) = crate::quant::float_dyadic_shifted_spec(dtype, r0);
                let (_, sig1, sh1) = crate::quant::float_dyadic_shifted_spec(dtype, 0u64);
                assert(sig0 == 0nat && sig1 == 0nat);
                assert(0nat * vstd::arithmetic::power2::pow2(sh0) == 0nat) by (nonlinear_arith);
                assert(0nat * vstd::arithmetic::power2::pow2(sh1) == 0nat) by (nonlinear_arith);
                assert(crate::quant::float_scaled_int_spec(dtype, r0) == 0);
                assert(crate::quant::float_scaled_int_spec(dtype, 0u64) == 0);
            } else if !keep_sz && !nd.is_nodata_raw_spec(dtype, r0) && !nd.is_nodata_raw_spec(dtype, 0u64) {
                let neg_z: u64 = 1u64 << sub(dtype.bit_width_spec(), 1u32);
                if r0 == neg_z {
                    match dtype {
                        Dtype::F16 => { assert((((1u64 << 15u32) >> 10u32) & 0x1Fu64) == 0u64 && ((1u64 << 15u32) & 0x3FFu64) == 0u64 && (1u64 << 15u32) != 0u64) by (bit_vector); }
                        Dtype::BF16 => { assert((((1u64 << 15u32) >> 7u32) & 0xFFu64) == 0u64 && ((1u64 << 15u32) & 0x7Fu64) == 0u64 && (1u64 << 15u32) != 0u64) by (bit_vector); }
                        Dtype::F32 => { assert((((1u64 << 31u32) >> 23u32) & 0xFFu64) == 0u64 && ((1u64 << 31u32) & 0x7F_FFFFu64) == 0u64 && (1u64 << 31u32) != 0u64) by (bit_vector); }
                        _ => { assert((((1u64 << 63u32) >> 52u32) & 0x7FFu64) == 0u64 && ((1u64 << 63u32) & 0x000F_FFFF_FFFF_FFFFu64) == 0u64 && (1u64 << 63u32) != 0u64) by (bit_vector); }
                    }
                    assert(neg_z != 0u64);
                    assert(float_is_zero_spec(dtype, r0));
                    assert(canonicalize_float_zero_raw_spec(dtype, r0) == 0u64);
                    assert(r1 == 0u64);
                    assert(false);
                }
            }
        };
    }
    if let Some(sd) = subchunk_dither {
        if sd.len() != raw_stats.num_subchunks {
            return Err(LpcodecError::InvalidConfig(
                "subchunk_dither slice length does not match subchunk count",
            ));
        }
    }
    Ok((raw_enc, raw_stats))
}

// =========================================================================
// 5. Verified Heteroscedastic Broadcast Map Encoder
// =========================================================================

fn check_broadcast_shape_compatible_exec(
    map_shape: &[usize],
    shape: &[usize],
) -> (ok: bool)
    ensures
        ok == crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@),
{
    if map_shape.len() > shape.len() {
        return false;
    }
    let off = shape.len() - map_shape.len();
    let mut d: usize = 0;
    while d < shape.len()
        invariant
            0 <= d <= shape@.len(),
            map_shape@.len() <= shape@.len(),
            off == shape@.len() - map_shape@.len(),
            forall|k: int|
                #![trigger crate::tile_proof::padded_map_shape_spec(map_shape@, shape@.len())[k]]
                0 <= k < d ==> ({
                    let md = crate::tile_proof::padded_map_shape_spec(map_shape@, shape@.len())[k];
                    md == 1usize || md == shape@[k]
                }),
        decreases shape@.len() - d,
    {
        let md: usize = if d < off { 1 } else { map_shape[d - off] };
        if md != 1 && md != shape[d] {
            proof {
                assert(crate::tile_proof::padded_map_shape_spec(map_shape@, shape@.len())[d as int] == md);
            }
            return false;
        }
        d += 1;
    }
    true
}

fn compute_broadcast_flat_idx_exec(
    map_shape: &[usize],
    shape: &[usize],
    full_strides: &[usize],
    padded_strides: &[usize],
    g: usize,
) -> (bi: usize)
    requires
        shape@.len() <= 15,
        crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@),
        forall|d: int| 0 <= d < shape@.len() ==> #[trigger] shape@[d] >= 1,
        full_strides@.len() == shape@.len(),
        forall|d: int| 0 <= d < shape@.len() ==>
            #[trigger] full_strides@[d] as nat == crate::order::shape_suffix_prod(shape@, d + 1),
        padded_strides@.len() == shape@.len(),
        forall|d: int| 0 <= d < shape@.len() ==>
            #[trigger] padded_strides@[d] as nat == crate::order::shape_suffix_prod(
                crate::tile_proof::padded_map_shape_spec(map_shape@, shape@.len()), d + 1,
            ),
        (g as nat) < crate::order::shape_suffix_prod(shape@, 0),
        crate::order::shape_suffix_prod(
            crate::tile_proof::padded_map_shape_spec(map_shape@, shape@.len()), 0,
        ) <= usize::MAX as nat,
    ensures
        bi as nat == crate::tile_proof::broadcast_flat_idx_spec(map_shape@, shape@, g as nat),
        (bi as nat) < crate::order::shape_suffix_prod(
            crate::tile_proof::padded_map_shape_spec(map_shape@, shape@.len()), 0,
        ),
{
    proof { reveal(crate::tile_proof::broadcast_flat_idx_spec); }
    let ndim = shape.len();
    let off = ndim - map_shape.len();
    let ghost padded = crate::tile_proof::padded_map_shape_spec(map_shape@, ndim as nat);
    let ghost bc = Seq::new(ndim as nat, |d: int|
        if padded[d] <= 1usize { 0nat } else { crate::order::coord_at(g as nat, shape@, d) }
    );
    let ghost mstrides = Seq::new(ndim as nat, |d: int| crate::order::shape_suffix_prod(padded, d + 1));
    proof {
        assert forall|d: int| 0 <= d < ndim implies
            #[trigger] padded[d] >= 1usize && bc[d] < padded[d] as nat
        by {
            let _ = shape@[d];
            crate::order::lemma_suffix_prod_pos(shape@, d + 1);
            vstd::arithmetic::div_mod::lemma_mod_bound(
                (g as int) / (crate::order::shape_suffix_prod(shape@, d + 1) as int),
                shape@[d] as int,
            );
        };
        crate::order::lemma_mixed_radix_decode(bc, padded, 0);
    }

    let mut acc: usize = 0;
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            ndim == shape@.len(),
            map_shape@.len() <= ndim,
            off == ndim - map_shape@.len(),
            padded == crate::tile_proof::padded_map_shape_spec(map_shape@, ndim as nat),
            full_strides@.len() == ndim,
            padded_strides@.len() == ndim,
            forall|k: int| 0 <= k < ndim ==> #[trigger] shape@[k] >= 1 && padded[k] >= 1usize
                && (padded[k] == 1usize || padded[k] == shape@[k])
                && bc[k] < padded[k] as nat,
            forall|k: int| 0 <= k < ndim ==>
                #[trigger] full_strides@[k] as nat == crate::order::shape_suffix_prod(shape@, k + 1),
            forall|k: int| 0 <= k < ndim ==>
                #[trigger] padded_strides@[k] as nat == mstrides[k],
            mstrides =~= Seq::new(ndim as nat, |k: int| crate::order::shape_suffix_prod(padded, k + 1)),
            bc =~= Seq::new(ndim as nat, |k: int|
                if padded[k] <= 1usize { 0nat } else { crate::order::coord_at(g as nat, shape@, k) }
            ),
            crate::order::dot_from(bc, mstrides, 0) < crate::order::shape_suffix_prod(padded, 0),
            crate::order::shape_suffix_prod(padded, 0) <= usize::MAX as nat,
            (acc as nat) + crate::order::dot_from(bc, mstrides, d as int)
                == crate::order::dot_from(bc, mstrides, 0),
        decreases ndim - d,
    {
        let md: usize = if d < off { 1 } else { map_shape[d - off] };
        let fs = full_strides[d];
        let sd = shape[d];
        let ps = padded_strides[d];
        proof {
            crate::order::lemma_suffix_prod_pos(shape@, (d + 1) as int);
            assert(fs >= 1 && sd >= 1);
            assert(padded[d as int] == md);
        }
        let cd: usize = if md <= 1 { 0 } else { (g / fs) % sd };
        proof {
            assert(cd as nat == bc[d as int]);
            assert(crate::order::dot_from(bc, mstrides, d as int)
                == (cd as nat) * (ps as nat) + crate::order::dot_from(bc, mstrides, (d + 1) as int));
            assert((acc as nat) + (cd as nat) * (ps as nat) <= usize::MAX as nat)
                by (nonlinear_arith)
                requires
                    (acc as nat) + crate::order::dot_from(bc, mstrides, d as int)
                        == crate::order::dot_from(bc, mstrides, 0),
                    crate::order::dot_from(bc, mstrides, d as int)
                        == (cd as nat) * (ps as nat) + crate::order::dot_from(bc, mstrides, (d + 1) as int),
                    crate::order::dot_from(bc, mstrides, 0) < crate::order::shape_suffix_prod(padded, 0),
                    crate::order::shape_suffix_prod(padded, 0) <= usize::MAX as nat;
        }
        acc = acc + cd * ps;
        d += 1;
    }
    proof {
        assert(crate::order::dot_from(bc, mstrides, ndim as int) == 0nat);
        assert(bc =~= crate::tile_proof::broadcast_coord_spec(map_shape@, shape@, g as nat));
        assert(mstrides =~= Seq::new(padded.len(), |d: int| crate::order::shape_suffix_prod(padded, d + 1)));
    }
    acc
}

proof fn lemma_padded_prod_eq_map_prod(map_shape: Seq<usize>, ndim: nat, d: int)
    requires
        map_shape.len() <= ndim,
        0 <= d <= (ndim - map_shape.len()) as int,
    ensures
        crate::order::shape_suffix_prod(
            crate::tile_proof::padded_map_shape_spec(map_shape, ndim),
            d,
        ) == crate::order::shape_suffix_prod(map_shape, 0),
    decreases ((ndim - map_shape.len()) as int) - d,
{
    let off = (ndim - map_shape.len()) as int;
    let padded = crate::tile_proof::padded_map_shape_spec(map_shape, ndim);
    if d == off {
        assert(padded.subrange(off, ndim as int) =~= map_shape);
        lemma_suffix_prod_subrange_eq(padded, map_shape, off, 0);
    } else {
        assert(padded[d] == 1usize);
        lemma_padded_prod_eq_map_prod(map_shape, ndim, d + 1);
    }
}

proof fn lemma_suffix_prod_subrange_eq(a: Seq<usize>, b: Seq<usize>, sa: int, sb: int)
    requires
        0 <= sa <= a.len(),
        0 <= sb <= b.len(),
        a.len() - sa == b.len() - sb,
        forall|k: int| 0 <= k < b.len() - sb ==> #[trigger] b[sb + k] == a[sa + k],
    ensures
        crate::order::shape_suffix_prod(a, sa) == crate::order::shape_suffix_prod(b, sb),
    decreases b.len() - sb,
{
    if sb < b.len() {
        assert(b[sb + 0] == a[sa + 0]);
        assert forall|k: int| 0 <= k < b.len() - (sb + 1) implies #[trigger] b[(sb + 1) + k] == a[(sa + 1) + k] by {
            assert(b[sb + (k + 1)] == a[sa + (k + 1)]);
        };
        lemma_suffix_prod_subrange_eq(a, b, sa + 1, sb + 1);
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn encode_array_hetero_rev0(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    map_f64_le: &[u8],
    map_shape: &[usize],
    policy: InvalidMapEntryPolicy,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        crate::nd::valid_heteroscedastic_encode_input(
            data@, dtype, shape@, *config, map_f64_le@, map_shape@,
        ) ==> res.is_ok(),
        (matches!(policy, InvalidMapEntryPolicy::Lossless)
            && hetero_tolerance_wf_spec(dtype, config.tolerance, config.preserve_signed_zero)
            && crate::nd::valid_encode_input_shape_spec(data@, dtype, shape@, *config)
            && crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@)
            && shape_prod_spec(map_shape@, map_shape@.len() as int) <= (usize::MAX / 8) as nat
            && map_f64_le@.len() == shape_prod_spec(map_shape@, map_shape@.len() as int) * 8)
            ==> res.is_ok(),
        !crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@) ==> res.is_err(),
        !hetero_tolerance_wf_spec(dtype, config.tolerance, config.preserve_signed_zero) ==> res.is_err(),
        config.subchunk_target_elems == 0 ==> res.is_err(),
        !nodata_wf_rev0_spec(config.nodata, Rev0Dtype::from_base_dtype_spec(dtype)) ==> res.is_err(),
        !valid_range_wf_rev0_spec(Rev0Dtype::from_base_dtype_spec(dtype), config.valid_range)
            ==> res.is_err(),
        !categorical_values_wf_spec(
            Rev0Dtype::from_base_dtype_spec(dtype),
            config.categorical_values@,
        ) ==> res.is_err(),
        match res {
            Ok((encoded, stats)) => {
                let num_elems_nat = shape_prod_spec(shape@, shape@.len() as int);
                let map_elems_nat = shape_prod_spec(map_shape@, map_shape@.len() as int);
                crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@)
                && num_elems_nat <= usize::MAX as nat
                && map_elems_nat <= (usize::MAX / 8) as nat
                && map_f64_le@.len() == map_elems_nat * 8
                && ({
                    let num_elems = num_elems_nat as usize;
                    let bw = dtype.byte_width_spec() as int;
                    let nd = config.nodata.normalize_for_dtype_spec(dtype);
                    encoded@.len() <= 153 + 5 * (stats.num_subchunks as nat) + data@.len()
                    && (stats.num_subchunks == 1 ==> encoded@.len() <= 154 + data@.len())
                    && (stats.num_subchunks == 0 ==> encoded@.len() <= 153)
                    && (num_elems == 0 ==> stats.num_subchunks == 0)
                    && (num_elems > 0 ==> 1 <= stats.num_subchunks && stats.num_subchunks <= num_elems)
                    && match spec_decode_array(encoded@, num_elems) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dtype
                            && d_sh == shape@
                            && dec_bytes.len() == data@.len()
                            && (forall|max_elems: usize|
                                #![trigger spec_decode_array(encoded@, max_elems)]
                                max_elems >= num_elems ==>
                                    spec_decode_array(encoded@, max_elems) == Some((dtype, shape@, dec_bytes)))
                            && (forall|i: int| #![trigger le_bytes_to_u64_spec(dec_bytes, dtype, i * bw)]
                                0 <= i < num_elems as int ==> ({
                                    let r0 = le_bytes_to_u64_spec(data@, dtype, i * bw);
                                    let r1 = le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
                                    let bi = crate::tile_proof::broadcast_flat_idx_spec(
                                        map_shape@, shape@, i as nat,
                                    ) as int;
                                    let eb = le_bytes_to_u64_spec(map_f64_le@, Dtype::F64, bi * 8);
                                    hetero_abs_elem_with_policy_ok(dtype, nd, r0, r1, eb, policy)
                                    && cat_and_valid_range_elem_ok(
                                        dtype,
                                        nd,
                                        config.valid_range,
                                        config.categorical_values@,
                                        r0,
                                        r1,
                                    )
                                    && zero_and_sign_elem_ok(
                                        dtype,
                                        nd,
                                        config.valid_range,
                                        config.categorical_values@,
                                        config.preserve_zero_in_lossy,
                                        hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero) == Some(false),
                                        hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero) == Some(true),
                                        r0,
                                        r1,
                                    )
                                    && ((!dtype.is_float_spec()
                                        && config.preserve_zero_in_lossy
                                        && !nd.is_nodata_raw_spec(dtype, r0)
                                        && r0 == 0u64) ==> r1 == 0u64)
                                }))
                            && (matches!(config.valid_range, ValidRange::None) ==> chunk_abs_dither_integrity_spec(
                                data@, dec_bytes, dtype, shape@, stats.subchunk_shape@,
                                config.dither,
                                hetero_effective_psz_spec(config.tolerance, config.preserve_signed_zero),
                                stats.dither_chunk_key,
                            ))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    if !hetero_tolerance_wf_exec(dtype, config.tolerance, config.preserve_signed_zero) {
        return Err(LpcodecError::InvalidConfig(
            "heteroscedastic/sigma-map encoder requires default Tolerance::Lossless (or LosslessUnsignedZero on float); pass per-element bounds via the map",
        ));
    }
    if !check_broadcast_shape_compatible_exec(map_shape, shape) {
        return Err(LpcodecError::InvalidConfig(
            "map_shape is not NumPy-broadcast-compatible with shape",
        ));
    }
    proof {
        lemma_rev0_shape_prod_eq_shape_prod(map_shape@, map_shape@.len() as int);
    }
    let map_elems = checked_rev0_shape_product(map_shape)?;
    if map_elems > usize::MAX / 8 {
        return Err(LpcodecError::InvalidConfig("map byte count overflow"));
    }
    let expected_map_bytes = map_elems * 8;
    if map_f64_le.len() != expected_map_bytes {
        return Err(LpcodecError::ShapeMismatch {
            expected: expected_map_bytes,
            actual: map_f64_le.len(),
        });
    }
    let (num_elems, def_sc, def_num_sc) = validate_shape_and_config_std(data, dtype, shape, config)?;
    let nd = config.nodata.normalize_for_dtype(dtype);
    let unclamped = config.valid_range.is_none() && config.categorical_values.is_empty();
    let bw = dtype.byte_width();
    let ndim = shape.len();
    let eff_psz: Option<bool> = if matches!(config.tolerance, Tolerance::LosslessUnsignedZero) {
        Some(false)
    } else {
        config.preserve_signed_zero
    };
    let keep_sz: bool = match eff_psz {
        Some(b) => b,
        None => true,
    };

    if num_elems == 0 {
        if !unclamped {
            match encode_hetero_rev0_hint(data, dtype, shape, config, map_f64_le, map_shape, policy) {
                Ok(_) => {}
                Err(e) => return Err(e),
            }
        }
        let (raw_enc, raw_stats) = encode_chunk_raw_std_verified(
            data, dtype, shape, 0, def_sc, 0, None,
        );
        return Ok((raw_enc, raw_stats));
    }

    proof {
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape@, ndim as int);
        crate::order::lemma_shape_prod_eq_suffix_prod(shape@);
        crate::order::lemma_shape_prod_eq_suffix_prod(map_shape@);
        lemma_padded_prod_eq_map_prod(map_shape@, ndim as nat, 0);
    }
    let off = ndim - map_shape.len();
    let mut padded_vec: Vec<usize> = Vec::with_capacity(ndim);
    let mut pd: usize = 0;
    while pd < ndim
        invariant
            0 <= pd <= ndim,
            ndim == shape@.len(),
            map_shape@.len() <= ndim,
            off == ndim - map_shape@.len(),
            padded_vec@.len() == pd,
            forall|k: int| 0 <= k < pd ==>
                padded_vec@[k] == crate::tile_proof::padded_map_shape_spec(map_shape@, ndim as nat)[k],
        decreases ndim - pd,
    {
        let md = if pd < off { 1 } else { map_shape[pd - off] };
        padded_vec.push(md);
        pd += 1;
    }
    proof {
        assert(padded_vec@ =~= crate::tile_proof::padded_map_shape_spec(map_shape@, ndim as nat));
    }
    let full_strides = crate::order::compute_strides_checked(shape).unwrap();
    let padded_strides = crate::order::compute_strides_checked(padded_vec.as_slice()).unwrap();

    // Under `InvalidMapEntryPolicy::Error`, validate every active map entry upfront so fallback is total!
    if matches!(policy, InvalidMapEntryPolicy::Error) {
        let mut g: usize = 0;
        while g < num_elems
            invariant
                0 <= g <= num_elems,
                matches!(policy, InvalidMapEntryPolicy::Error),
                nd == config.nodata.normalize_for_dtype_spec(dtype),
                num_elems as nat == shape_prod_spec(shape@, shape@.len() as int),
                ndim == shape@.len(),
                ndim <= 15,
                bw == dtype.byte_width_spec(),
                data@.len() == (num_elems as nat) * (bw as nat),
                map_f64_le@.len() == (map_elems as nat) * 8,
                (map_elems as nat) == crate::order::shape_suffix_prod(padded_vec@, 0),
                padded_vec@ == crate::tile_proof::padded_map_shape_spec(map_shape@, ndim as nat),
                crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@),
                forall|d: int| 0 <= d < ndim ==> #[trigger] shape@[d] >= 1,
                num_elems as nat == crate::order::shape_suffix_prod(shape@, 0),
                full_strides@.len() == ndim,
                padded_strides@.len() == ndim,
                forall|d: int| 0 <= d < ndim ==>
                    #[trigger] full_strides@[d] as nat == crate::order::shape_suffix_prod(shape@, d + 1),
                forall|d: int| 0 <= d < ndim ==>
                    #[trigger] padded_strides@[d] as nat == crate::order::shape_suffix_prod(padded_vec@, d + 1),
                forall|k: int| #![trigger le_bytes_to_u64_spec(data@, dtype, k * (bw as int))]
                    0 <= k < g as int ==> (
                        raw_elem_needs_abs_tol_spec(
                            dtype,
                            nd,
                            le_bytes_to_u64_spec(data@, dtype, k * (bw as int)),
                        ) ==> f64_bits_nonneg_finite_spec(
                            le_bytes_to_u64_spec(
                                map_f64_le@,
                                Dtype::F64,
                                (crate::tile_proof::broadcast_flat_idx_spec(map_shape@, shape@, k as nat) as int) * 8,
                            ),
                        )
                    ),
            decreases num_elems - g,
        {
            proof {
                lemma_elem_byte_end(g as int, num_elems as int, bw as int);
            }
            let r0 = read_raw_element(data, dtype, g);
            let needs_tol: bool = if nd.is_nodata_raw(dtype, r0) {
                false
            } else if dtype.is_float() {
                let m: u32 = match dtype {
                    Dtype::F16 => 10u32,
                    Dtype::BF16 => 7u32,
                    Dtype::F32 => 23u32,
                    _ => 52u32,
                };
                let em: u64 = match dtype {
                    Dtype::F16 => 0x1Fu64,
                    Dtype::BF16 | Dtype::F32 => 0xFFu64,
                    _ => 0x7FFu64,
                };
                ((r0 >> m) & em) < em
            } else {
                true
            };
            if needs_tol {
                let bi = compute_broadcast_flat_idx_exec(
                    map_shape,
                    shape,
                    full_strides.as_slice(),
                    padded_strides.as_slice(),
                    g,
                );
                proof {
                    lemma_elem_byte_end(bi as int, map_elems as int, 8);
                }
                let eb = read_raw_element(map_f64_le, Dtype::F64, bi);
                if !crate::quant::f64_bits_nonneg_finite_exec(eb) {
                    proof {
                        assert(raw_elem_needs_abs_tol_spec(dtype, nd, r0));
                        let _ = le_bytes_to_u64_spec(data@, dtype, (g as int) * (bw as int));
                    }
                    return Err(LpcodecError::InvalidConfig(
                        "non-finite or negative map entry on valid finite element under Policy::Error",
                    ));
                }
            }
            g += 1;
        }
    }

    match encode_hetero_rev0_hint(data, dtype, shape, config, map_f64_le, map_shape, policy) {
        Ok((cand_enc, mut cand_stats)) => {
            if let Some((dir, dec_bytes)) = check_cand_common(
                cand_enc.as_slice(),
                &mut cand_stats,
                dtype,
                shape,
                num_elems,
                config.num_threads,
                false,
            ) {
                let need_abs_dith = config.valid_range.is_none()
                    && !matches!(config.dither, DitherMode::None);
                let lossy_wire_active = !dir.is_chunk_raw() && dir.tile_hdr.lossy_spec.is_some();
                if need_abs_dith && !lossy_wire_active && cand_stats.dither_chunk_key.is_none() {
                    cand_stats.dither_chunk_key = resolve_abs_dither_key_exec(config.dither, num_elems);
                }
                let wire_key_ok: bool = if !need_abs_dith
                    || (!lossy_wire_active && dir.chunk_dither_key().is_none())
                {
                    true
                } else {
                    dir.chunk_dither_key() == cand_stats.dither_chunk_key
                };
                let dither_key_ok: bool = if !wire_key_ok {
                    false
                } else if !need_abs_dith {
                    true
                } else {
                    match config.dither {
                        DitherMode::Seeded(k) | DitherMode::SeededWithRelative(k) => {
                            cand_stats.dither_chunk_key == Some(k)
                        }
                        _ => cand_stats.dither_chunk_key.is_some(),
                    }
                };
                if dither_key_ok {
                    let n_blocks = witness_block_count(num_elems);
                    let eff_threads = crate::par::effective_threads(config.num_threads, num_elems);
                    let dec_slice = dec_bytes.as_slice();
                    let full_strides_slice = full_strides.as_slice();
                    let padded_strides_slice = padded_strides.as_slice();
                    let dir_ref = &dir;
                    let ck_opt = cand_stats.dither_chunk_key;
                    let pres_zero = config.preserve_zero_in_lossy;
                    let exp_uns_sz = matches!(eff_psz, Some(false));
                    let exp_keep_sz = matches!(eff_psz, Some(true));
                    let vr_val = config.valid_range;
                    let cats_slice = config.categorical_values.as_slice();
                    let check_het_range = |start: usize, end: usize| -> (ok: bool)
                        requires
                            start <= end <= num_elems,
                            ndim == shape@.len(),
                            ndim <= 15,
                            bw == dtype.byte_width_spec(),
                            data@.len() == (num_elems as nat) * (bw as nat),
                            dec_slice@.len() == data@.len(),
                            map_f64_le@.len() == (map_elems as nat) * 8,
                            (map_elems as nat) == crate::order::shape_suffix_prod(padded_vec@, 0),
                            padded_vec@ == crate::tile_proof::padded_map_shape_spec(map_shape@, ndim as nat),
                            crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@),
                            forall|d: int| 0 <= d < ndim ==> #[trigger] shape@[d] >= 1,
                            num_elems as nat == crate::order::shape_suffix_prod(shape@, 0),
                            full_strides_slice@.len() == ndim,
                            padded_strides_slice@.len() == ndim,
                            forall|d: int| 0 <= d < ndim ==>
                                #[trigger] full_strides_slice@[d] as nat == crate::order::shape_suffix_prod(shape@, d + 1),
                            forall|d: int| 0 <= d < ndim ==>
                                #[trigger] padded_strides_slice@[d] as nat == crate::order::shape_suffix_prod(padded_vec@, d + 1),
                            need_abs_dith ==> ck_opt.is_some(),
                        ensures
                            ok ==> (forall|k: int| #![trigger le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int))]
                                start as int <= k < end as int ==> ({
                                    let r0 = le_bytes_to_u64_spec(data@, dtype, k * (bw as int));
                                    let r1 = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                                    let bi = crate::tile_proof::broadcast_flat_idx_spec(
                                        map_shape@, shape@, k as nat,
                                    ) as int;
                                    let eb = le_bytes_to_u64_spec(map_f64_le@, Dtype::F64, bi * 8);
                                    hetero_abs_elem_with_policy_ok(dtype, nd, r0, r1, eb, policy)
                                    && cat_and_valid_range_elem_ok(
                                        dtype, nd, vr_val, cats_slice@, r0, r1,
                                    )
                                    && zero_and_sign_elem_ok(
                                        dtype, nd, vr_val, cats_slice@, pres_zero, exp_uns_sz, exp_keep_sz, r0, r1,
                                    )
                                    && ((!dtype.is_float_spec()
                                        && pres_zero
                                        && !nd.is_nodata_raw_spec(dtype, r0)
                                        && r0 == 0u64) ==> r1 == 0u64)
                                    && (need_abs_dith ==> (
                                        if dtype.is_float_spec() {
                                            float_abs_elem_dither_or_exact_spec(
                                                dtype, r0, r1, keep_sz, ck_opt.unwrap(), k as nat,
                                            )
                                        } else {
                                            int_elem_dither_or_exact_spec(
                                                dtype, r0, r1, ck_opt.unwrap(), k as nat,
                                            )
                                        }
                                    ))
                                })),
                    {
                        let wits: Vec<DitherElemWitness> = if need_abs_dith && lossy_wire_active {
                            dither_witness_block_hint(dir_ref, dtype, data, dec_slice, ck_opt.unwrap(), start, end)
                        } else {
                            Vec::new()
                        };
                        let mut dstream = if need_abs_dith {
                            DitherStream16::new(ck_opt.unwrap())
                        } else {
                            DitherStream16::new([0u32; 4])
                        };
                        let mut rok = true;
                        let mut i: usize = start;
                        while i < end && rok
                            invariant
                                start <= i <= end <= num_elems,
                                ndim == shape@.len(),
                                ndim <= 15,
                                bw == dtype.byte_width_spec(),
                                data@.len() == (num_elems as nat) * (bw as nat),
                                dec_slice@.len() == data@.len(),
                                map_f64_le@.len() == (map_elems as nat) * 8,
                                (map_elems as nat) == crate::order::shape_suffix_prod(padded_vec@, 0),
                                padded_vec@ == crate::tile_proof::padded_map_shape_spec(map_shape@, ndim as nat),
                                crate::tile_proof::broadcast_shape_compatible_spec(map_shape@, shape@),
                                forall|d: int| 0 <= d < ndim ==> #[trigger] shape@[d] >= 1,
                                num_elems as nat == crate::order::shape_suffix_prod(shape@, 0),
                                full_strides_slice@.len() == ndim,
                                padded_strides_slice@.len() == ndim,
                                forall|d: int| 0 <= d < ndim ==>
                                    #[trigger] full_strides_slice@[d] as nat == crate::order::shape_suffix_prod(shape@, d + 1),
                                forall|d: int| 0 <= d < ndim ==>
                                    #[trigger] padded_strides_slice@[d] as nat == crate::order::shape_suffix_prod(padded_vec@, d + 1),
                                need_abs_dith ==> (ck_opt.is_some() && dstream.key_spec() == ck_opt.unwrap() && dstream.wf(ck_opt.unwrap())),
                                rok ==> (forall|k: int| #![trigger le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int))]
                                    start as int <= k < i as int ==> ({
                                        let r0 = le_bytes_to_u64_spec(data@, dtype, k * (bw as int));
                                        let r1 = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                                        let bi = crate::tile_proof::broadcast_flat_idx_spec(
                                            map_shape@, shape@, k as nat,
                                        ) as int;
                                        let eb = le_bytes_to_u64_spec(map_f64_le@, Dtype::F64, bi * 8);
                                        hetero_abs_elem_with_policy_ok(dtype, nd, r0, r1, eb, policy)
                                        && cat_and_valid_range_elem_ok(
                                            dtype, nd, vr_val, cats_slice@, r0, r1,
                                        )
                                        && zero_and_sign_elem_ok(
                                            dtype, nd, vr_val, cats_slice@, pres_zero, exp_uns_sz, exp_keep_sz, r0, r1,
                                        )
                                        && ((!dtype.is_float_spec()
                                            && pres_zero
                                            && !nd.is_nodata_raw_spec(dtype, r0)
                                            && r0 == 0u64) ==> r1 == 0u64)
                                        && (need_abs_dith ==> (
                                            if dtype.is_float_spec() {
                                                float_abs_elem_dither_or_exact_spec(
                                                    dtype, r0, r1, keep_sz, ck_opt.unwrap(), k as nat,
                                                )
                                            } else {
                                                int_elem_dither_or_exact_spec(
                                                    dtype, r0, r1, ck_opt.unwrap(), k as nat,
                                                )
                                            }
                                        ))
                                    })),
                            decreases if rok { 1int } else { 0int }, end - i,
                        {
                            proof {
                                lemma_elem_byte_end(i as int, num_elems as int, bw as int);
                            }
                            let r0 = read_raw_element(data, dtype, i);
                            let r1 = read_raw_element(dec_slice, dtype, i);
                            let bi = compute_broadcast_flat_idx_exec(
                                map_shape,
                                shape,
                                full_strides_slice,
                                padded_strides_slice,
                                i,
                            );
                            proof {
                                lemma_elem_byte_end(bi as int, map_elems as int, 8);
                            }
                            let eb = read_raw_element(map_f64_le, Dtype::F64, bi);
                            let zero_ok = dtype.is_float()
                                || !pres_zero
                                || nd.is_nodata_raw(dtype, r0)
                                || r0 != 0
                                || r1 == 0;
                            if !zero_ok
                                || !hetero_abs_elem_check_exec(dtype, nd, r0, r1, eb, policy)
                                || !cat_and_valid_range_elem_check_exec(
                                    dtype, nd, vr_val, cats_slice, r0, r1,
                                )
                                || !zero_and_sign_elem_check_exec(
                                    dtype, nd, vr_val, cats_slice, pres_zero, exp_uns_sz, exp_keep_sz, r0, r1,
                                )
                            {
                                rok = false;
                            } else if need_abs_dith {
                                let ck = ck_opt.unwrap();
                                if !lossy_wire_active {
                                    if dtype.is_float() {
                                        let cz = canonicalize_float_zero_raw(dtype, r0);
                                        let exact_ok = r1 == r0
                                            || (!keep_sz && cz == 0 && r1 == 0);
                                        proof {
                                            if !keep_sz && cz == 0u64 && !float_is_zero_spec(dtype, r0) {
                                                assert(r0 == 0u64);
                                                match dtype {
                                                    Dtype::F16 => { assert(((0u64 >> 10u32) & 0x1Fu64) == 0u64 && (0u64 & 0x3FFu64) == 0u64) by (bit_vector); }
                                                    Dtype::BF16 => { assert(((0u64 >> 7u32) & 0xFFu64) == 0u64 && (0u64 & 0x7Fu64) == 0u64) by (bit_vector); }
                                                    Dtype::F32 => { assert(((0u64 >> 23u32) & 0xFFu64) == 0u64 && (0u64 & 0x7F_FFFFu64) == 0u64) by (bit_vector); }
                                                    _ => { assert(((0u64 >> 52u32) & 0x7FFu64) == 0u64 && (0u64 & 0x000F_FFFF_FFFF_FFFFu64) == 0u64) by (bit_vector); }
                                                }
                                                assert(float_is_zero_spec(dtype, r0));
                                            }
                                        }
                                        if !exact_ok {
                                            rok = false;
                                        }
                                    } else if r1 != r0 {
                                        rok = false;
                                    }
                                } else {
                                    let wi = i - start;
                                    if wi >= wits.len() {
                                        rok = false;
                                    } else {
                                        let w = wits[wi];
                                        let r64 = dstream.get(i);
                                        let dith_ok = if dtype.is_float() {
                                            if w.is_compand {
                                                check_compand_dither_or_exact_r64_exec(
                                                    dtype, r0, r1, keep_sz, w.compand, w.q, r64, ck, i,
                                                )
                                            } else {
                                                check_float_abs_dither_or_exact_r64_exec(
                                                    dtype, r0, r1, keep_sz, w.sbits, w.b_bits, w.q, r64, ck, i,
                                                )
                                            }
                                        } else {
                                            check_int_dither_or_exact_r64_exec(dtype, r0, r1, w.int_step, w.q, r64, ck, i)
                                        };
                                        if !dith_ok {
                                            rok = false;
                                        }
                                    }
                                }
                            }
                            if rok {
                                i += 1;
                            }
                        }
                        rok
                    };
                    let ghost het_pred = |k: int| -> bool {
                        let r0 = le_bytes_to_u64_spec(data@, dtype, k * (bw as int));
                        let r1 = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                        let bi_idx = crate::tile_proof::broadcast_flat_idx_spec(
                            map_shape@, shape@, k as nat,
                        ) as int;
                        let eb = le_bytes_to_u64_spec(map_f64_le@, Dtype::F64, bi_idx * 8);
                        hetero_abs_elem_with_policy_ok(dtype, nd, r0, r1, eb, policy)
                        && cat_and_valid_range_elem_ok(
                            dtype, nd, vr_val, cats_slice@, r0, r1,
                        )
                        && zero_and_sign_elem_ok(
                            dtype, nd, vr_val, cats_slice@, pres_zero, exp_uns_sz, exp_keep_sz, r0, r1,
                        )
                        && ((!dtype.is_float_spec()
                            && pres_zero
                            && !nd.is_nodata_raw_spec(dtype, r0)
                            && r0 == 0u64) ==> r1 == 0u64)
                        && (need_abs_dith ==> (
                            if dtype.is_float_spec() {
                                float_abs_elem_dither_or_exact_spec(
                                    dtype, r0, r1, keep_sz, ck_opt.unwrap(), k as nat,
                                )
                            } else {
                                int_elem_dither_or_exact_spec(
                                    dtype, r0, r1, ck_opt.unwrap(), k as nat,
                                )
                            }
                        ))
                    };
                    let block_fn = |bi: usize| -> (ok: bool)
                        requires
                            bi < n_blocks,
                        ensures
                            ok ==> ({
                                let s_nat: nat = (bi as nat) * (WITNESS_BLOCK_ELEMS as nat);
                                let e_nat: nat = if ((bi as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat) <= (num_elems as nat) {
                                    ((bi as nat) + 1) * (WITNESS_BLOCK_ELEMS as nat)
                                } else {
                                    num_elems as nat
                                };
                                forall|k: int| (s_nat as int) <= k < (e_nat as int) ==> #[trigger] het_pred(k)
                            }),
                    {
                        let (start, end) = witness_block_bounds(bi, n_blocks, num_elems);
                        let rok = check_het_range(start, end);
                        proof {
                            if rok {
                                assert forall|k: int| start as int <= k < end as int implies #[trigger] het_pred(k) by {
                                    let _ = le_bytes_to_u64_spec(dec_slice@, dtype, k * (bw as int));
                                };
                            }
                        }
                        rok
                    };
                    let all_ok = verify_blocks_parallel(num_elems, n_blocks, eff_threads, Ghost(het_pred), &block_fn);
                    proof {
                        if all_ok {
                            assert(dec_slice@ == dec_bytes@);
                            assert forall|k: int| #![trigger le_bytes_to_u64_spec(dec_bytes@, dtype, k * (bw as int))]
                                0 <= k < num_elems as int
                            implies het_pred(k) by {
                                assert(het_pred(k));
                            };
                        }
                    }
                    if all_ok {
                        return Ok((cand_enc, cand_stats));
                    }
                }
            }
        }
        Err(e) => {
            if !unclamped {
                return Err(e);
            }
        }
    }

    if !unclamped {
        return Err(LpcodecError::InvalidConfig(
            "hetero valid_range or categorical_values candidate failed verification",
        ));
    }

    // Constructive total fallback (`r1 == r0` or `-0.0 -> +0.0` when `eff_psz == Some(false)`):
    let ck_opt = resolve_abs_dither_key_exec(config.dither, num_elems);
    let pres_zero = config.preserve_zero_in_lossy;
    let exp_uns_sz = matches!(eff_psz, Some(false));
    let exp_keep_sz = matches!(eff_psz, Some(true));
    let fb_owned: Option<Vec<u8>> = if dtype.is_float() && !keep_sz {
        Some(build_canonicalized_float_zero_buf(
            data,
            dtype,
            nd,
            config.categorical_values.as_slice(),
            true,
            num_elems,
        ))
    } else {
        None
    };
    let fb_slice: &[u8] = match &fb_owned {
        Some(v) => v.as_slice(),
        None => data,
    };
    let (raw_enc, raw_stats) = encode_chunk_raw_std_verified(
        fb_slice, dtype, shape, num_elems, def_sc, def_num_sc, ck_opt,
    );
    proof {
        assert(!valid_range_forbids_neg_zero_spec(dtype, config.valid_range));
        assert forall|i: int| #![trigger le_bytes_to_u64_spec(fb_slice@, dtype, i * (bw as int))]
            0 <= i < num_elems as int
        implies ({
            let r0 = le_bytes_to_u64_spec(data@, dtype, i * (bw as int));
            let r1 = le_bytes_to_u64_spec(fb_slice@, dtype, i * (bw as int));
            let bi = crate::tile_proof::broadcast_flat_idx_spec(
                map_shape@, shape@, i as nat,
            ) as int;
            let eb = le_bytes_to_u64_spec(map_f64_le@, Dtype::F64, bi * 8);
            hetero_abs_elem_with_policy_ok(dtype, nd, r0, r1, eb, policy)
            && cat_and_valid_range_elem_ok(
                dtype, nd, config.valid_range, config.categorical_values@, r0, r1,
            )
            && zero_and_sign_elem_ok(
                dtype, nd, config.valid_range, config.categorical_values@, pres_zero, exp_uns_sz, exp_keep_sz, r0, r1,
            )
            && ((!dtype.is_float_spec()
                && pres_zero
                && !nd.is_nodata_raw_spec(dtype, r0)
                && r0 == 0u64) ==> r1 == 0u64)
            && (ck_opt.is_some() ==> (
                if dtype.is_float_spec() {
                    float_abs_elem_dither_or_exact_spec(
                        dtype, r0, r1, keep_sz, ck_opt.unwrap(), i as nat,
                    )
                } else {
                    int_elem_dither_or_exact_spec(
                        dtype, r0, r1, ck_opt.unwrap(), i as nat,
                    )
                }
            ))
        }) by {
            lemma_elem_byte_end(i, num_elems as int, bw as int);
            let r0 = le_bytes_to_u64_spec(data@, dtype, i * (bw as int));
            let r1 = le_bytes_to_u64_spec(fb_slice@, dtype, i * (bw as int));
            lemma_le_bytes_to_u64_masked(data@, dtype, i * (bw as int));
            lemma_le_bytes_to_u64_masked(fb_slice@, dtype, i * (bw as int));
            assert(!crate::quant::seq_contains_u64_spec(config.categorical_values@, r0));
            assert(!crate::quant::seq_contains_u64_spec(config.categorical_values@, r1));
            if dtype.is_float_spec() {
                if r1 != r0 {
                    assert(!keep_sz && !nd.is_nodata_raw_spec(dtype, r0) && !nd.is_nodata_raw_spec(dtype, 0u64));
                    assert(r1 == canonicalize_float_zero_raw_spec(dtype, r0));
                    assert(float_is_zero_spec(dtype, r0));
                    assert(r1 == 0u64);
                    match dtype {
                        Dtype::F16 => { assert(((0u64 >> 10u32) & 0x1Fu64) == 0u64 && (0u64 & 0x3FFu64) == 0u64) by (bit_vector); }
                        Dtype::BF16 => { assert(((0u64 >> 7u32) & 0xFFu64) == 0u64 && (0u64 & 0x7Fu64) == 0u64) by (bit_vector); }
                        Dtype::F32 => { assert(((0u64 >> 23u32) & 0xFFu64) == 0u64 && (0u64 & 0x7F_FFFFu64) == 0u64) by (bit_vector); }
                        _ => { assert(((0u64 >> 52u32) & 0x7FFu64) == 0u64 && (0u64 & 0x000F_FFFF_FFFF_FFFFu64) == 0u64) by (bit_vector); }
                    }
                    assert(float_is_finite_spec(dtype, r0) && float_is_finite_spec(dtype, 0u64));
                    let (_, sig0, sh0) = crate::quant::float_dyadic_shifted_spec(dtype, r0);
                    let (_, sig1, sh1) = crate::quant::float_dyadic_shifted_spec(dtype, 0u64);
                    assert(sig0 == 0nat && sig1 == 0nat);
                    assert(0nat * vstd::arithmetic::power2::pow2(sh0) == 0nat) by (nonlinear_arith);
                    assert(0nat * vstd::arithmetic::power2::pow2(sh1) == 0nat) by (nonlinear_arith);
                    assert(crate::quant::float_scaled_int_spec(dtype, r0) == 0);
                    assert(crate::quant::float_scaled_int_spec(dtype, 0u64) == 0);
                } else if !keep_sz && !nd.is_nodata_raw_spec(dtype, r0) && !nd.is_nodata_raw_spec(dtype, 0u64) {
                    let neg_z: u64 = 1u64 << sub(dtype.bit_width_spec(), 1u32);
                    if r0 == neg_z {
                        match dtype {
                            Dtype::F16 => { assert((((1u64 << 15u32) >> 10u32) & 0x1Fu64) == 0u64 && ((1u64 << 15u32) & 0x3FFu64) == 0u64 && (1u64 << 15u32) != 0u64) by (bit_vector); }
                            Dtype::BF16 => { assert((((1u64 << 15u32) >> 7u32) & 0xFFu64) == 0u64 && ((1u64 << 15u32) & 0x7Fu64) == 0u64 && (1u64 << 15u32) != 0u64) by (bit_vector); }
                            Dtype::F32 => { assert((((1u64 << 31u32) >> 23u32) & 0xFFu64) == 0u64 && ((1u64 << 31u32) & 0x7F_FFFFu64) == 0u64 && (1u64 << 31u32) != 0u64) by (bit_vector); }
                            _ => { assert((((1u64 << 63u32) >> 52u32) & 0x7FFu64) == 0u64 && ((1u64 << 63u32) & 0x000F_FFFF_FFFF_FFFFu64) == 0u64 && (1u64 << 63u32) != 0u64) by (bit_vector); }
                        }
                        assert(neg_z != 0u64);
                        assert(float_is_zero_spec(dtype, r0));
                        assert(canonicalize_float_zero_raw_spec(dtype, r0) == 0u64);
                        assert(r1 == 0u64);
                        assert(false);
                    }
                }
            }
            let bi = crate::tile_proof::broadcast_flat_idx_spec(
                map_shape@, shape@, i as nat,
            ) as int;
            let eb = le_bytes_to_u64_spec(map_f64_le@, Dtype::F64, bi * 8);
            let eff = crate::quant::effective_hetero_err_bits_spec(eb, policy);
            if !nd.is_nodata_raw_spec(dtype, r0) {
                if dtype.is_float_spec() {
                    if float_is_finite_spec(dtype, r0) {
                        assert(raw_elem_needs_abs_tol_spec(dtype, nd, r0));
                        if matches!(policy, InvalidMapEntryPolicy::Lossless) && !f64_bits_nonneg_finite_spec(eb) {
                            assert(eff == 0u64);
                            assert(f64_bits_nonneg_finite_spec(0u64)) by (bit_vector);
                        }
                        let clean = eff & 0x7FFF_FFFF_FFFF_FFFFu64;
                        assert(f64_bits_nonneg_finite_spec(eff));
                        assert(clean < 0x7FF0_0000_0000_0000u64
                            ==> ((clean >> 52u32) & 0x7FFu64) < 0x7FFu64
                                && (clean & (1u64 << 63u32)) == 0u64)
                            by (bit_vector);
                        assert(crate::quant::float_scaled_int_spec(Dtype::F64, clean) >= 0);
                    }
                } else {
                    assert(raw_elem_needs_abs_tol_spec(dtype, nd, r0));
                    if matches!(policy, InvalidMapEntryPolicy::Lossless) && !f64_bits_nonneg_finite_spec(eb) {
                        assert(eff == 0u64);
                        assert(f64_bits_nonneg_finite_spec(0u64)) by (bit_vector);
                    }
                    let clean = eff & 0x7FFF_FFFF_FFFF_FFFFu64;
                    assert(f64_bits_nonneg_finite_spec(eff));
                    crate::quant::lemma_int_step_from_f64_bits_sound(clean, dtype);
                }
            }
        };
    }
    Ok((raw_enc, raw_stats))
}

// =========================================================================
// 6. Verified Zero-Drift Re-Encoding, Packed Arbitrary-Bit Encoding & Muxing
// =========================================================================

#[inline]
fn rev0_dtypes_eq_exec(a: Rev0Dtype, b: Rev0Dtype) -> (eq: bool)
    ensures
        eq == (a == b),
{
    match (a, b) {
        (Rev0Dtype::I8, Rev0Dtype::I8)
        | (Rev0Dtype::U8, Rev0Dtype::U8)
        | (Rev0Dtype::I16, Rev0Dtype::I16)
        | (Rev0Dtype::U16, Rev0Dtype::U16)
        | (Rev0Dtype::I32, Rev0Dtype::I32)
        | (Rev0Dtype::U32, Rev0Dtype::U32)
        | (Rev0Dtype::I64, Rev0Dtype::I64)
        | (Rev0Dtype::U64, Rev0Dtype::U64)
        | (Rev0Dtype::F16, Rev0Dtype::F16)
        | (Rev0Dtype::BF16, Rev0Dtype::BF16)
        | (Rev0Dtype::F32, Rev0Dtype::F32)
        | (Rev0Dtype::F64, Rev0Dtype::F64) => true,
        (Rev0Dtype::IntBits(x), Rev0Dtype::IntBits(y)) => x == y,
        (Rev0Dtype::UintBits(x), Rev0Dtype::UintBits(y)) => x == y,
        _ => false,
    }
}

fn check_rev0_packed_contract_exec(
    orig: &[u8],
    dec: &[u8],
    dt: Rev0Dtype,
    num_elems: usize,
    config: &EncodeConfig,
) -> (ok: bool)
    requires
        dt.is_canonical_spec(),
        orig@.len() == packed_byte_len_spec(dt, num_elems as nat),
        dec@.len() == orig@.len(),
        orig@.len() <= isize::MAX as nat,
    ensures
        ok ==> (forall|i: nat|
            #![trigger read_packed_elem_spec(dec@, dt, i)]
            i < num_elems as nat ==> rev0_elem_contract_ok(
                dt,
                normalize_nodata_rev0_spec(config.nodata, dt),
                config.tolerance,
                config.valid_range,
                config.categorical_values@,
                config.preserve_zero_in_lossy,
                config.preserve_signed_zero,
                read_packed_elem_spec(orig@, dt, i),
                read_packed_elem_spec(dec@, dt, i),
            )),
{
    let nd = normalize_nodata_rev0_exec(config.nodata, dt);
    let cats = config.categorical_values.as_slice();
    proof {
        assert((isize::MAX as usize) == (usize::MAX / 2));
        assert(orig@.len() <= (usize::MAX / 8) as nat || orig@.len() <= isize::MAX as nat);
    }
    if orig.len() > usize::MAX / 8 {
        return false;
    }
    let mut idx: usize = 0;
    while idx < num_elems
        invariant
            0 <= idx <= num_elems,
            dt.is_canonical_spec(),
            orig@.len() == packed_byte_len_spec(dt, num_elems as nat),
            dec@.len() == orig@.len(),
            orig@.len() * 8 <= usize::MAX as nat,
            nd == normalize_nodata_rev0_spec(config.nodata, dt),
            forall|k: nat|
                #![trigger read_packed_elem_spec(dec@, dt, k)]
                k < idx as nat ==> rev0_elem_contract_ok(
                    dt,
                    nd,
                    config.tolerance,
                    config.valid_range,
                    cats@,
                    config.preserve_zero_in_lossy,
                    config.preserve_signed_zero,
                    read_packed_elem_spec(orig@, dt, k),
                    read_packed_elem_spec(dec@, dt, k),
                ),
        decreases num_elems - idx,
    {
        proof {
            let w_nat = dt.bit_width_spec() as nat;
            assert((idx as nat + 1) <= num_elems as nat);
            assert((idx as nat + 1) * w_nat <= (num_elems as nat) * w_nat)
                by (nonlinear_arith)
                requires (idx as nat + 1) <= num_elems as nat, w_nat >= 1;
            let tot_bits = (num_elems as nat) * w_nat;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod((tot_bits + 7) as int, 8);
            let rem_bits: nat = (tot_bits + 7) % 8;
            let quot_bytes: nat = (tot_bits + 7) / 8;
            assert(8 * quot_bytes >= tot_bits) by (nonlinear_arith)
                requires tot_bits + 7 == 8 * quot_bytes + rem_bits, rem_bits < 8;
            assert((idx as nat + 1) * w_nat <= 8 * orig@.len());
        }
        let r0 = read_packed_elem(orig, dt, idx);
        let r1 = read_packed_elem(dec, dt, idx);
        if !rev0_elem_contract_check_exec(
            dt,
            nd,
            config.tolerance,
            config.valid_range,
            cats,
            config.preserve_zero_in_lossy,
            config.preserve_signed_zero,
            r0,
            r1,
        ) {
            return false;
        }
        idx += 1;
    }
    true
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn reencode_preserving_dither_rev0(
    encoded: &[u8],
    max_elements: usize,
    config: &EncodeConfig,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        crate::nd::valid_reencode_input(encoded@, max_elements, *config) ==> res.is_ok(),
        match res {
            Ok((reencoded, _stats)) => {
                if spec_decode_array(encoded@, max_elements).is_some() {
                    let (dtype, shape_seq, orig_bytes) =
                        spec_decode_array(encoded@, max_elements).unwrap();
                    let num_elems_nat = shape_prod_spec(shape_seq, shape_seq.len() as int);
                    num_elems_nat <= usize::MAX as nat
                    && spec_decode_array(reencoded@, num_elems_nat as usize)
                        == Some((dtype, shape_seq, orig_bytes))
                    && (forall|lim: usize|
                        #![trigger spec_decode_array(reencoded@, lim)]
                        lim >= (num_elems_nat as usize) ==>
                            spec_decode_array(reencoded@, lim)
                                == Some((dtype, shape_seq, orig_bytes)))
                } else {
                    match crate::rev0_decoder::spec_decode_array_rev0(encoded@, max_elements) {
                        Some((rdt, shape_seq, orig_bytes)) => {
                            let num_elems_nat = rev0_shape_prod_spec(shape_seq, shape_seq.len() as int);
                            num_elems_nat <= usize::MAX as nat
                            && crate::rev0_decoder::spec_decode_array_rev0(
                                reencoded@,
                                num_elems_nat as usize,
                            ) == Some((rdt, shape_seq, orig_bytes))
                        }
                        None => false,
                    }
                }
            }
            Err(_) => true,
        },
{
    if config.subchunk_target_elems == 0 {
        return Err(LpcodecError::InvalidConfig(
            "subchunk_target_elems must be >= 1",
        ));
    }
    proof {
        if spec_decode_array(encoded@, max_elements).is_some() {
            crate::decoder::lemma_spec_decode_array_props(encoded@, max_elements);
        }
    }
    match parse_chunk_directory(encoded, max_elements) {
        Ok(dir) => {
            let orig = decode_array_with_threads(encoded, max_elements, config.num_threads)?;
            let (num_elems, def_sc, def_num_sc) = validate_shape_and_config_std(
                orig.data.as_slice(),
                orig.dtype,
                orig.shape.as_slice(),
                config,
            )?;
            let orig_rdt = Rev0Dtype::from_base_dtype(orig.dtype);
            if !tolerance_scalar_wf_rev0_exec(orig_rdt, config.tolerance)
                || !signed_zero_config_wf_rev0_exec(
                    orig_rdt,
                    config.tolerance,
                    config.preserve_signed_zero,
                )
            {
                return Err(LpcodecError::InvalidConfig(
                    "invalid config.tolerance or preserve_signed_zero in reencode_preserving_dither",
                ));
            }

            if let Ok((cand_enc, mut cand_stats)) = reencode_rev0_hint(encoded, max_elements, config) {
                if let Some((_cdir, dec_bytes)) = check_cand_common(
                    cand_enc.as_slice(),
                    &mut cand_stats,
                    orig.dtype,
                    orig.shape.as_slice(),
                    num_elems,
                    config.num_threads,
                    false,
                ) {
                    if u8_slices_eq_enc(dec_bytes.as_slice(), orig.data.as_slice()) {
                        return Ok((cand_enc, cand_stats));
                    }
                    if !matches!(config.tolerance, Tolerance::Lossless) {
                        return Err(LpcodecError::InvalidConfig(
                            "reencode tolerance would alter decoded values; pass matching tolerance or Tolerance::Lossless",
                        ));
                    }
                }
            }

            if !matches!(config.tolerance, Tolerance::Lossless) {
                return Err(LpcodecError::InvalidConfig(
                    "reencode tolerance failed to preserve exact decoded values",
                ));
            }

            let (fb_enc, fb_stats) = encode_chunk_raw_std_verified(
                orig.data.as_slice(),
                orig.dtype,
                orig.shape.as_slice(),
                num_elems,
                def_sc,
                def_num_sc,
                dir.chunk_dither_key(),
            );
            Ok((fb_enc, fb_stats))
        }
        Err(LpcodecError::UnsupportedDtype) => {
            proof {
                reveal(crate::decoder::spec_decode_array);
            }
            let orig_rev0 = crate::rev0_decoder::decode_array_rev0(encoded, max_elements)?;
            let ndim = orig_rev0.shape.len();
            let num_elems = checked_rev0_shape_product(orig_rev0.shape.as_slice())?;
            if let Some(ref sc) = config.subchunk_shape {
                if sc.len() != ndim {
                    return Err(LpcodecError::InvalidConfig("subchunk_shape rank mismatch"));
                }
                let mut si: usize = 0;
                while si < ndim
                    invariant
                        0 <= si <= ndim,
                        ndim == sc@.len(),
                        spec_decode_array(encoded@, max_elements).is_none(),
                    decreases ndim - si,
                {
                    if sc[si] > (u32::MAX as usize) || (num_elems > 0 && sc[si] == 0) {
                        return Err(LpcodecError::InvalidConfig("invalid subchunk_shape extent"));
                    }
                    si += 1;
                }
            }
            if let Some(ref msc) = config.max_subchunk_shape {
                if msc.len() != ndim {
                    return Err(LpcodecError::InvalidConfig("max_subchunk_shape rank mismatch"));
                }
            }
            if let OrderStrategy::Fixed(ref p) = config.order_strategy {
                p.validate(ndim)?;
            }
            if !orig_rev0.dtype.is_canonical()
                || !nodata_wf_rev0_exec(config.nodata, orig_rev0.dtype)
                || !valid_range_wf_rev0_exec(orig_rev0.dtype, config.valid_range)
                || !tolerance_scalar_wf_rev0_exec(orig_rev0.dtype, config.tolerance)
                || !signed_zero_config_wf_rev0_exec(
                    orig_rev0.dtype,
                    config.tolerance,
                    config.preserve_signed_zero,
                )
                || !categorical_values_wf_exec(
                    orig_rev0.dtype,
                    config.categorical_values.as_slice(),
                )
            {
                return Err(LpcodecError::InvalidConfig(
                    "invalid nodata, valid_range, tolerance, preserve_signed_zero, or categorical_values for packed dtype",
                ));
            }
            let (cand_enc, cand_stats) = reencode_rev0_hint(encoded, max_elements, config)?;
            let cand_dec = crate::rev0_decoder::decode_array_rev0(cand_enc.as_slice(), num_elems)?;
            if !rev0_dtypes_eq_exec(cand_dec.dtype, orig_rev0.dtype)
                || !usize_slices_eq_enc(cand_dec.shape.as_slice(), orig_rev0.shape.as_slice())
                || !u8_slices_eq_enc(cand_dec.data.as_slice(), orig_rev0.data.as_slice())
            {
                return Err(LpcodecError::InvalidConfig(
                    "reencode tolerance would alter decoded values; pass matching tolerance or Tolerance::Lossless",
                ));
            }
            Ok((cand_enc, cand_stats))
        }
        Err(e) => Err(e),
    }
}

/// Encode a packed arbitrary-width (`1..=64`-bit integer or standard float) array into `"LPCodec2"` Revision-0,
/// deductively verified against `rev0_decoder::spec_decode_array_rev0` across both lossless and bounded-error modes.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn encode_packed_array_rev0_verified(
    data: &[u8],
    dt: Rev0Dtype,
    shape: &[usize],
    config: &EncodeConfig,
) -> (res: Result<(Vec<u8>, EncodeStats), LpcodecError>)
    ensures
        (matches!(config.tolerance, Tolerance::Lossless)
            && matches!(config.valid_range, ValidRange::None)
            && config.categorical_values@.len() == 0
            && config.subchunk_target_elems >= 1
            && nodata_wf_rev0_spec(config.nodata, dt)
            && signed_zero_config_wf_rev0_spec(dt, config.tolerance, config.preserve_signed_zero)
            && config.subchunk_shape.is_none()
            && config.max_subchunk_shape.is_none()
            && !matches!(config.order_strategy, OrderStrategy::Fixed(_))
            && valid_raw_chunk_input_rev0(data@, dt, shape@)) ==> res.is_ok(),
        (!dt.is_float_spec()
            && matches!(
                config.tolerance,
                Tolerance::LosslessUnsignedZero
                    | Tolerance::Relative { .. }
                    | Tolerance::RelativeUnsignedZero { .. }
                    | Tolerance::AbsAndRel { .. }
            )) ==> res.is_err(),
        !tolerance_scalar_wf_rev0_spec(dt, config.tolerance) ==> res.is_err(),
        config.subchunk_target_elems == 0 ==> res.is_err(),
        !nodata_wf_rev0_spec(config.nodata, dt) ==> res.is_err(),
        !valid_range_wf_rev0_spec(dt, config.valid_range) ==> res.is_err(),
        !signed_zero_config_wf_rev0_spec(dt, config.tolerance, config.preserve_signed_zero)
            ==> res.is_err(),
        !categorical_values_wf_spec(dt, config.categorical_values@) ==> res.is_err(),
        match res {
            Ok((encoded, _stats)) => {
                let n_nat = rev0_shape_prod_spec(shape@, shape@.len() as int);
                let nd = normalize_nodata_rev0_spec(config.nodata, dt);
                n_nat <= usize::MAX as nat
                && config.subchunk_target_elems >= 1
                && nodata_wf_rev0_spec(config.nodata, dt)
                && valid_range_wf_rev0_spec(dt, config.valid_range)
                && tolerance_scalar_wf_rev0_spec(dt, config.tolerance)
                && signed_zero_config_wf_rev0_spec(dt, config.tolerance, config.preserve_signed_zero)
                && categorical_values_wf_spec(dt, config.categorical_values@)
                && match crate::rev0_decoder::spec_decode_array_rev0(encoded@, n_nat as usize) {
                    Some((d_dt, d_sh, dec_bytes)) => {
                        d_dt == dt
                        && d_sh == shape@
                        && dec_bytes.len() == data@.len()
                        && (matches!(config.tolerance, Tolerance::Lossless) ==> (
                            encoded@.len() <= 11 + 7 * shape@.len() + data@.len()
                            && dec_bytes == data@
                        ))
                        && (forall|i: nat|
                            #![trigger read_packed_elem_spec(dec_bytes, dt, i)]
                            i < n_nat ==> rev0_elem_contract_ok(
                                dt,
                                nd,
                                config.tolerance,
                                config.valid_range,
                                config.categorical_values@,
                                config.preserve_zero_in_lossy,
                                config.preserve_signed_zero,
                                read_packed_elem_spec(data@, dt, i),
                                read_packed_elem_spec(dec_bytes, dt, i),
                            ))
                    }
                    None => false,
                }
            }
            Err(_) => true,
        },
{
    if !dt.is_canonical() {
        return Err(LpcodecError::UnsupportedDtype);
    }
    if config.subchunk_target_elems == 0 {
        return Err(LpcodecError::InvalidConfig(
            "subchunk_target_elems must be >= 1",
        ));
    }
    if !nodata_wf_rev0_exec(config.nodata, dt) {
        return Err(LpcodecError::InvalidConfig(
            "nodata sentinel is out of width or FloatNaN on non-float dtype",
        ));
    }
    if !valid_range_wf_rev0_exec(dt, config.valid_range) {
        return Err(LpcodecError::InvalidConfig(
            "valid_range bounds are empty, non-finite, out of width, or inverted",
        ));
    }
    if !signed_zero_config_wf_rev0_exec(dt, config.tolerance, config.preserve_signed_zero) {
        return Err(LpcodecError::InvalidConfig(
            "preserve_signed_zero contradicts config.tolerance",
        ));
    }
    if !categorical_values_wf_exec(dt, config.categorical_values.as_slice()) {
        return Err(LpcodecError::InvalidConfig(
            "categorical_values bit pattern exceeds dtype width, contains NaN, or exceeds 4096",
        ));
    }
    if !tolerance_scalar_wf_rev0_exec(dt, config.tolerance) {
        return Err(LpcodecError::InvalidConfig(
            "tolerance requires floating-point dtype or finite max_error >= 0",
        ));
    }
    let ndim = shape.len();
    if ndim > 15 {
        return Err(LpcodecError::InvalidConfig("ndim exceeds 15"));
    }
    let mut d0: usize = 0;
    while d0 < ndim
        invariant
            0 <= d0 <= ndim,
            ndim == shape@.len(),
            forall|k: int| 0 <= k < d0 ==> #[trigger] shape@[k] <= u32::MAX as usize,
        decreases ndim - d0,
    {
        if shape[d0] > (u32::MAX as usize) {
            return Err(LpcodecError::InvalidConfig("dimension exceeds u32::MAX"));
        }
        d0 += 1;
    }
    let num_elems = checked_rev0_shape_product(shape)?;
    if let Some(ref sc) = config.subchunk_shape {
        if sc.len() != ndim {
            return Err(LpcodecError::InvalidConfig("subchunk_shape rank mismatch"));
        }
        let mut si: usize = 0;
        while si < ndim
            invariant
                0 <= si <= ndim,
                ndim == sc@.len(),
                config.subchunk_shape == Some(*sc),
            decreases ndim - si,
        {
            if sc[si] > (u32::MAX as usize) || (num_elems > 0 && sc[si] == 0) {
                return Err(LpcodecError::InvalidConfig("invalid subchunk_shape extent"));
            }
            si += 1;
        }
    }
    if let Some(ref msc) = config.max_subchunk_shape {
        if msc.len() != ndim {
            return Err(LpcodecError::InvalidConfig("max_subchunk_shape rank mismatch"));
        }
    }
    if let OrderStrategy::Fixed(ref p) = config.order_strategy {
        p.validate(ndim)?;
    }
    let req_bytes = match packed_byte_len_checked(dt, num_elems) {
        Some(v) => v,
        None => return Err(LpcodecError::InvalidConfig("packed byte length overflow")),
    };
    if data.len() != req_bytes || data.len() > (isize::MAX as usize) {
        return Err(LpcodecError::ShapeMismatch {
            expected: req_bytes,
            actual: data.len(),
        });
    }
    verify_packed_padding_zero(data, dt, num_elems)?;

    if !matches!(config.tolerance, Tolerance::Lossless) {
        let (cand_enc, cand_stats) = encode_chunk_rev0_hint(data, dt, shape, config, None)?;
        let dec = crate::rev0_decoder::decode_array_rev0(cand_enc.as_slice(), num_elems)?;
        if !rev0_dtypes_eq_exec(dec.dtype, dt)
            || !usize_slices_eq_enc(dec.shape.as_slice(), shape)
            || dec.data.len() != data.len()
            || !check_rev0_packed_contract_exec(data, dec.data.as_slice(), dt, num_elems, config)
        {
            return Err(LpcodecError::InvalidConfig("packed lossy candidate failed verification"));
        }
        return Ok((cand_enc, cand_stats));
    }

    let unclamped = config.valid_range.is_none() && config.categorical_values.is_empty();
    match encode_chunk_rev0_hint(data, dt, shape, config, None) {
        Ok((cand_enc, cand_stats)) => {
            if cand_enc.len() <= (11 + 7 * ndim).saturating_add(data.len()) {
                if let Ok(dec) = crate::rev0_decoder::decode_array_rev0(cand_enc.as_slice(), num_elems) {
                    if rev0_dtypes_eq_exec(dec.dtype, dt)
                        && usize_slices_eq_enc(dec.shape.as_slice(), shape)
                        && u8_slices_eq_enc(dec.data.as_slice(), data)
                        && check_rev0_packed_contract_exec(data, dec.data.as_slice(), dt, num_elems, config)
                    {
                        return Ok((cand_enc, cand_stats));
                    }
                }
            }
        }
        Err(e) => {
            if !unclamped {
                return Err(e);
            }
        }
    }
    if !unclamped {
        return Err(LpcodecError::InvalidConfig(
            "packed lossless valid_range or categorical_values candidate failed verification",
        ));
    }

    let raw_enc = encode_chunk_raw_rev0(data, dt, shape)?;
    let dec = crate::rev0_decoder::decode_array_rev0(raw_enc.as_slice(), num_elems);
    match dec {
        Ok(arr) => {
            if !rev0_dtypes_eq_exec(arr.dtype, dt)
                || !usize_slices_eq_enc(arr.shape.as_slice(), shape)
                || !u8_slices_eq_enc(arr.data.as_slice(), data)
            {
                proof {
                    lemma_raw_rev0_decodes_via_parse_and_decode(raw_enc@, data@, dt, shape@, num_elems);
                    assert(false);
                }
                return Err(LpcodecError::InvalidHeader("unreachable raw rev0 mismatch"));
            }
            proof {
                let nd = normalize_nodata_rev0_spec(config.nodata, dt);
                assert forall|i: nat|
                    #![trigger read_packed_elem_spec(arr.data@, dt, i)]
                    i < num_elems as nat
                implies rev0_elem_contract_ok(
                    dt,
                    nd,
                    config.tolerance,
                    config.valid_range,
                    config.categorical_values@,
                    config.preserve_zero_in_lossy,
                    config.preserve_signed_zero,
                    read_packed_elem_spec(data@, dt, i),
                    read_packed_elem_spec(arr.data@, dt, i),
                ) by {
                    let r0 = read_packed_elem_spec(data@, dt, i);
                    assert(!crate::quant::seq_contains_u64_spec(config.categorical_values@, r0));
                    if let Some(bdt) = dt.to_base_dtype_spec() {
                        assert(crate::quant::elem_in_valid_range_output_spec(bdt, config.valid_range, r0));
                    }
                };
            }
            let stats = EncodeStats {
                chosen_plan: DimPlan::identity(ndim),
                subchunk_shape: clone_usize_slice_enc(shape),
                num_subchunks: if num_elems == 0 { 0 } else { 1 },
                chunk_raw_bypass: num_elems > 0,
                mode_all_nodata: 0,
                mode_constant: 0,
                mode_palette: 0,
                mode_raw: if num_elems == 0 { 0 } else { 1 },
                mode_lp: 0,
                mode_dithered: 0,
                dither_chunk_key: None,
            };
            Ok((raw_enc, stats))
        }
        Err(e) => {
            proof {
                lemma_raw_rev0_decodes_via_parse_and_decode(raw_enc@, data@, dt, shape@, num_elems);
                assert(false);
            }
            Err(e)
        }
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
proof fn lemma_raw_rev0_decodes_via_parse_and_decode(
    encoded: Seq<u8>,
    data: Seq<u8>,
    dt: Rev0Dtype,
    shape: Seq<usize>,
    num_elems: usize,
)
    requires
        dt.is_canonical_spec(),
        shape.len() <= 15,
        forall|d: int| 0 <= d < shape.len() ==> #[trigger] shape[d] <= u32::MAX as usize,
        num_elems as nat == rev0_shape_prod_spec(shape, shape.len() as int),
        data.len() == packed_byte_len_spec(dt, num_elems as nat),
        data.len() <= isize::MAX as nat,
        packed_padding_zero_spec(data, dt, num_elems as nat),
        encoded.len() <= 11 + 7 * shape.len() + data.len(),
        parse_raw_chunk_rev0_spec(encoded, num_elems) == Some((dt, shape, data)),
    ensures
        crate::rev0_decoder::spec_decode_array_rev0(encoded, num_elems)
            == Some((dt, shape, data)),
{
    reveal(parse_raw_chunk_rev0_spec);
    reveal(crate::rev0_decoder::spec_decode_array_rev0);
    reveal(crate::rev0_decoder::parse_ready_header_rev0_spec);
    reveal(crate::rev0_decoder::parse_chunk_header_base_rev0_spec);
    reveal(crate::rev0_decoder::decode_from_ready_header_rev0_spec);

    let bb = crate::bitstream::bytes_bits(encoded);
    crate::bitstream::lemma_bytes_bits(encoded);
    assert(encoded.len() <= (usize::MAX / 8) as nat);
    lemma_rev0_shape_prod_eq_shape_prod(shape, shape.len() as int);
    let dtp = crate::rev0_prim::decode_dtype_header_spec(bb, 64).unwrap();
    let p_dt = dtp.1;
    let ndim = crate::bitstream::wbits(bb, p_dt, 4nat) as usize;
    let shp = crate::rev0_framing::decode_rev0_dims_spec(bb, p_dt + 6, ndim as nat).unwrap();
    let payload_off = (((shp.1 as nat) + 7) / 8) as usize;
    assert((payload_off as nat) + data.len() == encoded.len());
    assert(encoded.subrange(payload_off as int, encoded.len() as int) =~= data);
    if num_elems == 0 {
        assert(packed_byte_len_spec(dt, 0nat) == 0nat) by (nonlinear_arith)
            requires packed_byte_len_spec(dt, 0nat) == (0nat * (dt.bit_width_spec() as nat) + 7) / 8;
        assert(data.len() == 0);
        assert(data =~= Seq::<u8>::empty());
    }
}

/// Spec predicate recognizing the 24-byte streaming frame envelope (`b"LPCodec2\xFFFRM\0\0\0\0" + u64_le(frame_idx)`)
/// emitted by `encode_subchunk_frame_at_index` whenever `chunk_key.is_some() && frame_idx > 0`.
pub open spec fn has_streaming_frame_envelope_spec(bytes: Seq<u8>) -> bool {
    bytes.len() >= 24
    && bytes[0] == 0x4Cu8
    && bytes[1] == 0x50u8
    && bytes[2] == 0x43u8
    && bytes[3] == 0x6Fu8
    && bytes[4] == 0x64u8
    && bytes[5] == 0x65u8
    && bytes[6] == 0x63u8
    && bytes[7] == 0x32u8
    && bytes[8] == 0xFFu8
    && bytes[9] == 0x46u8
    && bytes[10] == 0x52u8
    && bytes[11] == 0x4Du8
    && bytes[12] == 0u8
    && bytes[13] == 0u8
    && bytes[14] == 0u8
    && bytes[15] == 0u8
}

pub open spec fn streaming_frame_envelope_idx_spec(bytes: Seq<u8>) -> u64 {
    le_bytes_to_u64_spec(bytes, Dtype::U64, 16)
}

#[inline]
fn has_streaming_frame_envelope_exec(bytes: &[u8]) -> (has: bool)
    ensures
        has == has_streaming_frame_envelope_spec(bytes@),
{
    bytes.len() >= 24
        && bytes[0] == 0x4C
        && bytes[1] == 0x50
        && bytes[2] == 0x43
        && bytes[3] == 0x6F
        && bytes[4] == 0x64
        && bytes[5] == 0x65
        && bytes[6] == 0x63
        && bytes[7] == 0x32
        && bytes[8] == 0xFF
        && bytes[9] == 0x46
        && bytes[10] == 0x52
        && bytes[11] == 0x4D
        && bytes[12] == 0
        && bytes[13] == 0
        && bytes[14] == 0
        && bytes[15] == 0
}

#[inline]
fn streaming_frame_envelope_idx_exec(bytes: &[u8]) -> (idx: u64)
    requires
        bytes@.len() >= 24,
    ensures
        idx == streaming_frame_envelope_idx_spec(bytes@),
{
    read_raw_element(bytes, Dtype::U64, 2)
}

#[inline]
fn nodata_eq_exec(a: NodataValue, b: NodataValue) -> (eq: bool)
    ensures
        eq == (a == b),
{
    match (a, b) {
        (NodataValue::None, NodataValue::None) | (NodataValue::FloatNaN, NodataValue::FloatNaN) => true,
        (NodataValue::Bits(x), NodataValue::Bits(y)) => x == y,
        _ => false,
    }
}

#[inline]
fn opt_u64_eq_exec(a: Option<u64>, b: Option<u64>) -> (eq: bool)
    ensures
        eq == (a == b),
{
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => x == y,
        _ => false,
    }
}

#[inline]
fn opt_key4_eq_exec(a: Option<[u32; 4]>, b: Option<[u32; 4]>) -> (eq: bool)
    ensures
        eq == (a == b),
{
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            let eq = x[0] == y[0] && x[1] == y[1] && x[2] == y[2] && x[3] == y[3];
            proof {
                if eq {
                    assert(x =~= y);
                }
            }
            eq
        }
        _ => false,
    }
}

#[inline]
fn resolved_vr_eq_exec(a: ResolvedValidRange, b: ResolvedValidRange) -> (eq: bool)
    ensures
        eq == (a == b),
{
    opt_u64_eq_exec(a.min_raw, b.min_raw) && opt_u64_eq_exec(a.max_raw, b.max_raw)
}

/// Pure, total, FPU-free mathematical specification of decoding a streaming `[1, tail_shape...]`
/// frame packet at leading coordinate `origin = [frame_idx, 0, ..., 0]`.
#[verifier::opaque]
pub open spec fn spec_decode_subchunk_frame_at_index_rev0(
    encoded: Seq<u8>,
    frame_idx: usize,
    max_elements: usize,
) -> Option<(Rev0Dtype, Seq<usize>, Seq<u8>)> {
    let has_env = has_streaming_frame_envelope_spec(encoded);
    let inner = if has_env {
        encoded.subrange(24, encoded.len() as int)
    } else {
        encoded
    };
    match crate::rev0_decoder::parse_ready_header_rev0_spec(inner, max_elements) {
        None => None,
        Some(fhdr) => {
            let env_ok = if fhdr.tile.chunk_key.is_some() && frame_idx > 0 {
                has_env && streaming_frame_envelope_idx_spec(encoded) == (frame_idx as u64)
            } else {
                !has_env
            };
            if !env_ok
                || fhdr.tile.chunk_is_raw
                || fhdr.shape.len() < 1
                || fhdr.shape[0] != 1usize
                || fhdr.sc_shape != fhdr.shape
                || fhdr.num_elems == 0
                || frame_idx >= usize::MAX
                || fhdr.payload_offset > inner.len()
            {
                None
            } else {
                let vshape = seq![(frame_idx + 1) as usize]
                    + fhdr.shape.subrange(1, fhdr.shape.len() as int);
                let vprod = rev0_shape_prod_spec(vshape, vshape.len() as int);
                if vprod > usize::MAX as nat {
                    None
                } else {
                    let full_strides = Seq::new(
                        vshape.len(),
                        |d: int| crate::order::shape_suffix_prod(vshape, d + 1) as usize,
                    );
                    let origin = Seq::new(
                        fhdr.shape.len(),
                        |d: int| if d == 0 { frame_idx } else { 0usize },
                    );
                    let sc_bytes = inner.subrange(fhdr.payload_offset as int, inner.len() as int);
                    match crate::rev0_subchunk::spec_decode_one_subchunk_rev0(
                        sc_bytes,
                        origin,
                        fhdr.shape,
                        full_strides,
                        fhdr.tile,
                    ) {
                        None => None,
                        Some(raw_elems) => match crate::rev0_decoder::pack_raw_u64_array_rev0_spec(
                            raw_elems,
                            fhdr.tile.dtype,
                        ) {
                            None => None,
                            Some(packed) => Some((fhdr.tile.dtype, fhdr.shape, packed)),
                        },
                    }
                }
            }
        }
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
fn decode_subchunk_frame_at_index_exec(
    encoded: &[u8],
    frame_idx: usize,
    max_elements: usize,
) -> (res: Result<(Rev0Dtype, Vec<usize>, Vec<u8>), LpcodecError>)
    ensures
        match res {
            Ok((dt, sh, bytes)) => {
                spec_decode_subchunk_frame_at_index_rev0(encoded@, frame_idx, max_elements)
                    == Some((dt, sh@, bytes@))
            }
            Err(_) => true,
        },
{
    proof {
        reveal(spec_decode_subchunk_frame_at_index_rev0);
    }
    let has_env = has_streaming_frame_envelope_exec(encoded);
    let inner: &[u8] = if has_env { &encoded[24..] } else { encoded };
    proof {
        if has_env {
            assert(inner@ =~= encoded@.subrange(24, encoded@.len() as int));
        } else {
            assert(inner@ =~= encoded@);
        }
    }
    let fhdr = crate::rev0_decoder::parse_ready_header_rev0(inner, max_elements)?;
    if fhdr.tile.chunk_key.is_some() && frame_idx > 0 {
        if !has_env || streaming_frame_envelope_idx_exec(encoded) != (frame_idx as u64) {
            return Err(LpcodecError::InvalidHeader(
                "missing or mismatched streaming frame_idx envelope",
            ));
        }
    } else if has_env {
        return Err(LpcodecError::InvalidHeader(
            "unexpected streaming frame envelope",
        ));
    }
    if fhdr.tile.chunk_is_raw
        || fhdr.shape.len() == 0
        || fhdr.shape[0] != 1
        || !usize_slices_eq_enc(fhdr.sc_shape.as_slice(), fhdr.shape.as_slice())
        || fhdr.num_elems == 0
        || frame_idx >= usize::MAX
        || fhdr.payload_offset > inner.len()
    {
        return Err(LpcodecError::InvalidHeader("invalid streaming frame header"));
    }
    let ndim = fhdr.shape.len();
    let v0: usize = frame_idx + 1;
    let mut vshape: Vec<usize> = Vec::with_capacity(ndim);
    vshape.push(v0);
    let mut d: usize = 1;
    while d < ndim
        invariant
            1 <= d <= ndim,
            ndim == fhdr.shape@.len(),
            vshape@.len() == d,
            vshape@[0] == v0,
            forall|k: int| 1 <= k < d ==> vshape@[k] == fhdr.shape@[k],
        decreases ndim - d,
    {
        vshape.push(fhdr.shape[d]);
        d += 1;
    }
    proof {
        assert(v0 == ((frame_idx + 1) as usize));
        assert(fhdr.spec_view().shape == fhdr.shape@);
        assert(fhdr.spec_view().sc_shape == fhdr.sc_shape@);
        assert(vshape@ =~= seq![(frame_idx + 1) as usize]
            + fhdr.spec_view().shape.subrange(1, fhdr.spec_view().shape.len() as int));
    }
    let _vprod = checked_rev0_shape_product(vshape.as_slice())?;
    proof {
        lemma_rev0_shape_prod_eq_shape_prod(vshape@, vshape@.len() as int);
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(fhdr.shape@, fhdr.shape@.len() as int);
        assert forall|k: int| 0 <= k < vshape@.len() implies #[trigger] vshape@[k] >= 1 by {
            if k == 0 {
                assert(vshape@[0] == v0 && v0 >= 1);
            } else {
                assert(vshape@[k] == fhdr.shape@[k] && fhdr.shape@[k] >= 1);
            }
        };
        crate::order::lemma_shape_prod_eq_suffix_prod(vshape@);
    }
    let full_strides = match crate::order::compute_strides_checked(vshape.as_slice()) {
        Some(s) => s,
        None => return Err(LpcodecError::InvalidHeader("virtual frame stride overflow")),
    };
    let mut origin: Vec<usize> = Vec::with_capacity(ndim);
    origin.push(frame_idx);
    let mut od: usize = 1;
    while od < ndim
        invariant
            1 <= od <= ndim,
            origin@.len() == od,
            origin@[0] == frame_idx,
            forall|k: int| 1 <= k < od ==> origin@[k] == 0usize,
        decreases ndim - od,
    {
        origin.push(0);
        od += 1;
    }
    proof {
        assert(origin@ =~= Seq::new(fhdr.shape@.len(), |k: int| if k == 0 { frame_idx } else { 0usize }));
        assert(full_strides@ =~= Seq::new(
            vshape@.len(),
            |k: int| crate::order::shape_suffix_prod(vshape@, k + 1) as usize,
        ));
    }
    let sc_bytes = &inner[fhdr.payload_offset..];
    proof {
        assert(sc_bytes@ =~= inner@.subrange(fhdr.payload_offset as int, inner@.len() as int));
    }
    let raw_elems = crate::rev0_subchunk::decode_one_subchunk_rev0(
        sc_bytes,
        origin.as_slice(),
        fhdr.shape.as_slice(),
        full_strides.as_slice(),
        &fhdr.tile,
    )?;
    let packed = crate::rev0_decoder::pack_raw_u64_array_rev0(
        raw_elems.as_slice(),
        fhdr.tile.dtype,
    )?;
    Ok((fhdr.tile.dtype, fhdr.shape, packed))
}

/// Verified zero-transcode gateway muxer for `K >= 1` `[1, D_1, ..., D_{m-1}]` Revision-0 frames.
///
/// Validates headers, positional `Threefry` `frame_idx` envelopes on dithered multi-frame streams,
/// sub-chunk directory entries, and bit-for-bit sub-chunk payload slice equality in
/// `O(K * header + total_compressed_bytes)` **without decompressing payload bits**.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn mux_subchunk_frames_verified(frames: &[&[u8]]) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        frames@.len() == 0 ==> res.is_err(),
        match res {
            Ok(encoded) => {
                let k_len = frames@.len();
                k_len >= 1
                && (k_len == 1 ==> (
                    !has_streaming_frame_envelope_spec(frames@[0]@)
                    && encoded@ == frames@[0]@
                ))
                && (k_len >= 2 ==> match crate::rev0_decoder::parse_ready_header_rev0_spec(
                    encoded@,
                    usize::MAX,
                ) {
                    Some(mhdr) => {
                        !mhdr.tile.chunk_is_raw
                        && mhdr.shape.len() >= 1
                        && mhdr.shape[0] == k_len
                        && mhdr.sc_shape.len() == mhdr.shape.len()
                        && mhdr.sc_shape[0] == 1usize
                        && mhdr.sc_shape.subrange(1, mhdr.sc_shape.len() as int)
                            == mhdr.shape.subrange(1, mhdr.shape.len() as int)
                        && match crate::rev0_decoder::parse_subchunk_directory_rev0_spec(
                            encoded@,
                            mhdr.payload_offset,
                            mhdr.dir_width,
                            mhdr.shape[0],
                        ) {
                            Some(mslices) => {
                                mslices.len() == k_len
                                && forall|fi: int| #![trigger frames@[fi]] 0 <= fi < k_len as int ==> ({
                                    let raw_f = frames@[fi]@;
                                    let has_env = has_streaming_frame_envelope_spec(raw_f);
                                    let env_ok = if mhdr.tile.chunk_key.is_some() && fi >= 1 {
                                        has_env
                                            && streaming_frame_envelope_idx_spec(raw_f)
                                                == (fi as u64)
                                    } else {
                                        !has_env
                                    };
                                    let inner_f = if has_env {
                                        raw_f.subrange(24, raw_f.len() as int)
                                    } else {
                                        raw_f
                                    };
                                    env_ok
                                    && match crate::rev0_decoder::parse_ready_header_rev0_spec(
                                        inner_f,
                                        usize::MAX,
                                    ) {
                                        Some(fhdr) => {
                                            !fhdr.tile.chunk_is_raw
                                            && fhdr.tile.dtype == mhdr.tile.dtype
                                            && fhdr.tile.nodata == mhdr.tile.nodata
                                            && fhdr.tile.allow_lossy_bg == mhdr.tile.allow_lossy_bg
                                            && fhdr.tile.chunk_int_mult == mhdr.tile.chunk_int_mult
                                            && fhdr.tile.chunk_key == mhdr.tile.chunk_key
                                            && fhdr.tile.valid_range == mhdr.tile.valid_range
                                            && fhdr.tile.perm == mhdr.tile.perm
                                            && fhdr.tile.groups == mhdr.tile.groups
                                            && fhdr.shape.len() == mhdr.shape.len()
                                            && fhdr.shape[0] == 1usize
                                            && fhdr.sc_shape == fhdr.shape
                                            && fhdr.shape.subrange(1, fhdr.shape.len() as int)
                                                == mhdr.shape.subrange(1, mhdr.shape.len() as int)
                                            && fhdr.payload_offset < inner_f.len()
                                            && mslices[fi].0 + mslices[fi].1 <= encoded@.len()
                                            && encoded@.subrange(
                                                mslices[fi].0 as int,
                                                (mslices[fi].0 + mslices[fi].1) as int,
                                            ) == inner_f.subrange(
                                                fhdr.payload_offset as int,
                                                inner_f.len() as int,
                                            )
                                        }
                                        None => false,
                                    }
                                })
                            }
                            None => false,
                        }
                    }
                    None => false,
                })
            }
            Err(_) => true,
        },
{
    let k_len = frames.len();
    if k_len == 0 || k_len > (u32::MAX as usize) {
        return Err(LpcodecError::InvalidConfig(
            "mux_subchunk_frames requires 1..=u32::MAX frames",
        ));
    }
    if has_streaming_frame_envelope_exec(frames[0]) {
        return Err(LpcodecError::InvalidHeader(
            "first frame in mux_subchunk_frames must have frame_index == 0",
        ));
    }
    if k_len == 1 {
        let h0 = crate::rev0_decoder::parse_ready_header_rev0(frames[0], usize::MAX)?;
        if h0.tile.chunk_is_raw
            || h0.shape.len() == 0
            || h0.shape[0] != 1
            || !usize_slices_eq_enc(h0.sc_shape.as_slice(), h0.shape.as_slice())
            || h0.payload_offset >= frames[0].len()
        {
            return Err(LpcodecError::InvalidHeader(
                "mux_subchunk_frames requires non-raw [1, ...] single-subchunk frames",
            ));
        }
        let f0 = frames[0];
        let mut out: Vec<u8> = Vec::with_capacity(f0.len());
        let mut bi: usize = 0;
        while bi < f0.len()
            invariant
                0 <= bi <= f0@.len(),
                f0@ == frames@[0]@,
                out@.len() == bi,
                forall|k: int| 0 <= k < bi ==> out@[k] == f0@[k],
            decreases f0@.len() - bi,
        {
            out.push(f0[bi]);
            bi += 1;
        }
        proof { assert(out@ =~= frames@[0]@); }
        return Ok(out);
    }

    let muxed = mux_subchunk_frames_hint(frames)?;
    let mhdr = crate::rev0_decoder::parse_ready_header_rev0(muxed.as_slice(), usize::MAX)?;
    if mhdr.tile.chunk_is_raw
        || mhdr.shape.len() == 0
        || mhdr.shape[0] != k_len
        || mhdr.sc_shape.len() != mhdr.shape.len()
        || mhdr.sc_shape[0] != 1
    {
        return Err(LpcodecError::InvalidHeader("muxed header shape/mode mismatch"));
    }
    let m_tail = &mhdr.shape[1..];
    let m_sc_tail = &mhdr.sc_shape[1..];
    if !usize_slices_eq_enc(m_sc_tail, m_tail) {
        return Err(LpcodecError::InvalidHeader("muxed header sc_shape mismatch"));
    }
    let mslices = crate::rev0_decoder::parse_subchunk_directory_rev0(
        muxed.as_slice(),
        mhdr.payload_offset,
        mhdr.dir_width,
        k_len,
    )?;
    let muxed_len = muxed.len();
    proof {
        assert(m_tail@ =~= mhdr.shape@.subrange(1, mhdr.shape@.len() as int));
        assert(m_sc_tail@ =~= mhdr.sc_shape@.subrange(1, mhdr.sc_shape@.len() as int));
    }
    let mut fi: usize = 0;
    while fi < k_len
        invariant
            0 <= fi <= k_len,
            k_len == frames@.len(),
            muxed_len == muxed@.len(),
            mslices@.len() == k_len,
            mhdr.shape@.len() >= 1,
            mhdr.sc_shape@.len() == mhdr.shape@.len(),
            m_tail@ == mhdr.shape@.subrange(1, mhdr.shape@.len() as int),
            mhdr.sc_shape@.subrange(1, mhdr.sc_shape@.len() as int) == m_tail@,
            forall|ti: int| #![trigger mslices@[ti]] 0 <= ti < k_len as int ==>
                mslices@[ti].0 + mslices@[ti].1 <= muxed@.len(),
            forall|j: int| #![trigger frames@[j]] 0 <= j < fi as int ==> ({
                let raw_f = frames@[j]@;
                let has_env = has_streaming_frame_envelope_spec(raw_f);
                let env_ok = if mhdr.spec_view().tile.chunk_key.is_some() && j >= 1 {
                    has_env && streaming_frame_envelope_idx_spec(raw_f) == (j as u64)
                } else {
                    !has_env
                };
                let inner_f = if has_env {
                    raw_f.subrange(24, raw_f.len() as int)
                } else {
                    raw_f
                };
                env_ok
                && match crate::rev0_decoder::parse_ready_header_rev0_spec(inner_f, usize::MAX) {
                    Some(fhdr) => {
                        !fhdr.tile.chunk_is_raw
                        && fhdr.tile.dtype == mhdr.spec_view().tile.dtype
                        && fhdr.tile.nodata == mhdr.spec_view().tile.nodata
                        && fhdr.tile.allow_lossy_bg == mhdr.spec_view().tile.allow_lossy_bg
                        && fhdr.tile.chunk_int_mult == mhdr.spec_view().tile.chunk_int_mult
                        && fhdr.tile.chunk_key == mhdr.spec_view().tile.chunk_key
                        && fhdr.tile.valid_range == mhdr.spec_view().tile.valid_range
                        && fhdr.tile.perm == mhdr.spec_view().tile.perm
                        && fhdr.tile.groups == mhdr.spec_view().tile.groups
                        && fhdr.shape.len() == mhdr.shape@.len()
                        && fhdr.shape[0] == 1usize
                        && fhdr.sc_shape == fhdr.shape
                        && fhdr.shape.subrange(1, fhdr.shape.len() as int) == m_tail@
                        && fhdr.payload_offset < inner_f.len()
                        && muxed@.subrange(
                            mslices@[j].0 as int,
                            (mslices@[j].0 + mslices@[j].1) as int,
                        ) == inner_f.subrange(
                            fhdr.payload_offset as int,
                            inner_f.len() as int,
                        )
                    }
                    None => false,
                }
            }),
        decreases k_len - fi,
    {
        let raw_fbytes = frames[fi];
        let has_env = has_streaming_frame_envelope_exec(raw_fbytes);
        if mhdr.tile.chunk_key.is_some() && fi >= 1 {
            if !has_env || streaming_frame_envelope_idx_exec(raw_fbytes) != (fi as u64) {
                return Err(LpcodecError::InvalidHeader(
                    "dithered frame_index envelope missing or mismatched in mux_subchunk_frames",
                ));
            }
        } else if has_env {
            return Err(LpcodecError::InvalidHeader(
                "unexpected dithered frame envelope in mux_subchunk_frames",
            ));
        }
        let fbytes: &[u8] = if has_env { &raw_fbytes[24..] } else { raw_fbytes };
        proof {
            if has_env {
                assert(fbytes@ =~= raw_fbytes@.subrange(24, raw_fbytes@.len() as int));
            } else {
                assert(fbytes@ =~= raw_fbytes@);
            }
        }
        let fhdr = crate::rev0_decoder::parse_ready_header_rev0(fbytes, usize::MAX)?;
        if fhdr.tile.chunk_is_raw
            || !rev0_dtypes_eq_exec(fhdr.tile.dtype, mhdr.tile.dtype)
            || !nodata_eq_exec(fhdr.tile.nodata, mhdr.tile.nodata)
            || fhdr.tile.allow_lossy_bg != mhdr.tile.allow_lossy_bg
            || !opt_u64_eq_exec(fhdr.tile.chunk_int_mult, mhdr.tile.chunk_int_mult)
            || !opt_key4_eq_exec(fhdr.tile.chunk_key, mhdr.tile.chunk_key)
            || !resolved_vr_eq_exec(fhdr.tile.valid_range, mhdr.tile.valid_range)
            || !usize_slices_eq_enc(fhdr.tile.plan.perm(), mhdr.tile.plan.perm())
            || !usize_slices_eq_enc(fhdr.tile.plan.groups(), mhdr.tile.plan.groups())
            || fhdr.shape.len() != mhdr.shape.len()
            || fhdr.shape[0] != 1
            || !usize_slices_eq_enc(fhdr.sc_shape.as_slice(), fhdr.shape.as_slice())
        {
            return Err(LpcodecError::InvalidHeader("muxed frame header mismatch"));
        }
        let f_tail = &fhdr.shape[1..];
        if !usize_slices_eq_enc(f_tail, m_tail)
            || fhdr.payload_offset >= fbytes.len()
        {
            return Err(LpcodecError::InvalidHeader("muxed frame header mismatch"));
        }
        let (moff, mlen) = mslices[fi];
        proof {
            let _ = mslices@[fi as int];
            assert((moff as nat) + (mlen as nat) <= (muxed_len as nat));
        }
        let m_payload = &muxed.as_slice()[moff..moff + mlen];
        let f_payload = &fbytes[fhdr.payload_offset..];
        if !u8_slices_eq_enc(m_payload, f_payload) {
            return Err(LpcodecError::InvalidHeader("muxed frame payload mismatch"));
        }
        proof {
            assert(f_tail@ =~= fhdr.shape@.subrange(1, fhdr.shape@.len() as int));
            assert(m_payload@ =~= muxed@.subrange(moff as int, (moff + mlen) as int));
            assert(f_payload@ =~= fbytes@.subrange(fhdr.payload_offset as int, fbytes@.len() as int));
        }
        fi += 1;
    }
    Ok(muxed)
}

/// Verified streaming frame encoder at leading index `frame_idx` (bounded by `tail_elems`, never `usize::MAX`).
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn encode_subchunk_frame_at_index_verified(
    frame_data: &[u8],
    dt: Rev0Dtype,
    frame_tail_shape: &[usize],
    frame_idx: usize,
    config: &EncodeConfig,
) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        (!dt.is_float_spec()
            && matches!(
                config.tolerance,
                Tolerance::LosslessUnsignedZero
                    | Tolerance::Relative { .. }
                    | Tolerance::RelativeUnsignedZero { .. }
                    | Tolerance::AbsAndRel { .. }
            )) ==> res.is_err(),
        !tolerance_scalar_wf_rev0_spec(dt, config.tolerance) ==> res.is_err(),
        config.subchunk_target_elems == 0 ==> res.is_err(),
        !nodata_wf_rev0_spec(config.nodata, dt) ==> res.is_err(),
        !valid_range_wf_rev0_spec(dt, config.valid_range) ==> res.is_err(),
        !signed_zero_config_wf_rev0_spec(dt, config.tolerance, config.preserve_signed_zero)
            ==> res.is_err(),
        !categorical_values_wf_spec(dt, config.categorical_values@) ==> res.is_err(),
        match res {
            Ok(encoded) => {
                frame_tail_shape@.len() <= 14
                && ({
                    let tail_elems_nat = rev0_shape_prod_spec(
                        frame_tail_shape@, frame_tail_shape@.len() as int,
                    );
                    let full_shape = seq![1usize] + frame_tail_shape@;
                    let nd = normalize_nodata_rev0_spec(config.nodata, dt);
                    1 <= tail_elems_nat && tail_elems_nat <= usize::MAX as nat
                    && config.subchunk_target_elems >= 1
                    && nodata_wf_rev0_spec(config.nodata, dt)
                    && valid_range_wf_rev0_spec(dt, config.valid_range)
                    && tolerance_scalar_wf_rev0_spec(dt, config.tolerance)
                    && signed_zero_config_wf_rev0_spec(dt, config.tolerance, config.preserve_signed_zero)
                    && categorical_values_wf_spec(dt, config.categorical_values@)
                    && match spec_decode_subchunk_frame_at_index_rev0(
                        encoded@,
                        frame_idx,
                        tail_elems_nat as usize,
                    ) {
                        Some((d_dt, d_sh, dec_bytes)) => {
                            d_dt == dt
                            && d_sh == full_shape
                            && dec_bytes.len() == frame_data@.len()
                            && (matches!(config.tolerance, Tolerance::Lossless) ==> dec_bytes == frame_data@)
                            && (forall|i: nat|
                                #![trigger read_packed_elem_spec(dec_bytes, dt, i)]
                                i < tail_elems_nat ==> rev0_elem_contract_ok(
                                    dt,
                                    nd,
                                    config.tolerance,
                                    config.valid_range,
                                    config.categorical_values@,
                                    config.preserve_zero_in_lossy,
                                    config.preserve_signed_zero,
                                    read_packed_elem_spec(frame_data@, dt, i),
                                    read_packed_elem_spec(dec_bytes, dt, i),
                                ))
                        }
                        None => false,
                    }
                })
            }
            Err(_) => true,
        },
{
    if !dt.is_canonical() {
        return Err(LpcodecError::UnsupportedDtype);
    }
    if config.subchunk_target_elems == 0 {
        return Err(LpcodecError::InvalidConfig(
            "subchunk_target_elems must be >= 1",
        ));
    }
    if !nodata_wf_rev0_exec(config.nodata, dt) {
        return Err(LpcodecError::InvalidConfig(
            "nodata sentinel is out of width or FloatNaN on non-float dtype",
        ));
    }
    if !valid_range_wf_rev0_exec(dt, config.valid_range) {
        return Err(LpcodecError::InvalidConfig(
            "valid_range bounds are empty, non-finite, out of width, or inverted",
        ));
    }
    if !signed_zero_config_wf_rev0_exec(dt, config.tolerance, config.preserve_signed_zero) {
        return Err(LpcodecError::InvalidConfig(
            "preserve_signed_zero contradicts config.tolerance",
        ));
    }
    if !categorical_values_wf_exec(dt, config.categorical_values.as_slice()) {
        return Err(LpcodecError::InvalidConfig(
            "categorical_values bit pattern exceeds dtype width, contains NaN, or exceeds 4096",
        ));
    }
    if !tolerance_scalar_wf_rev0_exec(dt, config.tolerance) {
        return Err(LpcodecError::InvalidConfig(
            "tolerance requires floating-point dtype or finite max_error >= 0",
        ));
    }
    if frame_tail_shape.len() > 14 {
        return Err(LpcodecError::InvalidConfig("frame_tail_shape ndim exceeds 14"));
    }
    let full_ndim: usize = 1 + frame_tail_shape.len();
    let mut td: usize = 0;
    while td < frame_tail_shape.len()
        invariant
            0 <= td <= frame_tail_shape@.len(),
        decreases frame_tail_shape@.len() - td,
    {
        if frame_tail_shape[td] > (u32::MAX as usize) {
            return Err(LpcodecError::InvalidConfig("frame_tail_shape dimension exceeds u32::MAX"));
        }
        td += 1;
    }
    let tail_elems = checked_rev0_shape_product(frame_tail_shape)?;
    let req_bytes = match packed_byte_len_checked(dt, tail_elems) {
        Some(v) => v,
        None => return Err(LpcodecError::InvalidConfig("frame packed byte length overflow")),
    };
    if frame_data.len() != req_bytes || frame_data.len() > (isize::MAX as usize) {
        return Err(LpcodecError::ShapeMismatch {
            expected: req_bytes,
            actual: frame_data.len(),
        });
    }
    if tail_elems == 0 {
        return Err(LpcodecError::InvalidConfig(
            "encode_subchunk_frame_at_index requires non-empty frame (frame_elems >= 1)",
        ));
    }
    verify_packed_padding_zero(frame_data, dt, tail_elems)?;

    let mut expected_shape: Vec<usize> = Vec::with_capacity(full_ndim);
    expected_shape.push(1);
    let mut di: usize = 0;
    while di < frame_tail_shape.len()
        invariant
            0 <= di <= frame_tail_shape@.len(),
            expected_shape@.len() == 1 + di,
            expected_shape@[0] == 1usize,
            forall|k: int| 0 <= k < di ==> expected_shape@[1 + k] == frame_tail_shape@[k],
        decreases frame_tail_shape@.len() - di,
    {
        expected_shape.push(frame_tail_shape[di]);
        di += 1;
    }
    proof {
        assert(expected_shape@ =~= seq![1usize] + frame_tail_shape@);
    }
    if let Some(ref sc) = config.subchunk_shape {
        if !usize_slices_eq_enc(sc.as_slice(), expected_shape.as_slice()) {
            return Err(LpcodecError::InvalidConfig(
                "subchunk_shape on single streaming frame must equal [1, frame_tail_shape...]",
            ));
        }
    }
    if let Some(ref msc) = config.max_subchunk_shape {
        if msc.len() != full_ndim {
            return Err(LpcodecError::InvalidConfig("max_subchunk_shape rank mismatch"));
        }
    }
    if let OrderStrategy::Fixed(ref p) = config.order_strategy {
        p.validate(full_ndim)?;
    }

    let pkt = encode_subchunk_frame_rev0_hint(frame_data, dt, frame_tail_shape, frame_idx, config)?;
    let (dec_dt, dec_sh, dec_bytes) =
        decode_subchunk_frame_at_index_exec(pkt.as_slice(), frame_idx, tail_elems)?;
    if !rev0_dtypes_eq_exec(dec_dt, dt)
        || !usize_slices_eq_enc(dec_sh.as_slice(), expected_shape.as_slice())
        || dec_bytes.len() != frame_data.len()
    {
        return Err(LpcodecError::InvalidHeader("encoded subchunk frame shape/dtype mismatch"));
    }
    if matches!(config.tolerance, Tolerance::Lossless)
        && !u8_slices_eq_enc(dec_bytes.as_slice(), frame_data)
    {
        return Err(LpcodecError::InvalidHeader("lossless subchunk frame data mismatch"));
    }
    if !check_rev0_packed_contract_exec(frame_data, dec_bytes.as_slice(), dt, tail_elems, config) {
        return Err(LpcodecError::InvalidConfig(
            "encoded subchunk frame failed contract verification",
        ));
    }
    Ok(pkt)
}

} // verus!
