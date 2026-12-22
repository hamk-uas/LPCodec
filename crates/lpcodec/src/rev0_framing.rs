//! Formally verified `"LPCodecD"` Revision-0 chunk & sub-chunk raw framing (`CHUNK_MODE_RAW` &
//! `SC_MODE_RAW`), pure `#[verifier::opaque]` header/raw-chunk specifications, sub-chunk-count-
//! independent worst-case size bound (`encoded.len() <= 11 + 7 * ndim + data.len()`), and exact
//! bit-for-bit lossless round-trip proofs (`0` `unsafe`, `0` `assume`, `0` `admit`).

use vstd::prelude::*;

use crate::bitstream::{BitReader, BitWriter};
#[cfg(verus_only)]
use crate::bitstream::{
    align_zero_padded_spec, bits_of, bytes_bits, finish_exact_spec, lemma_align_zero_padded_prefix,
    lemma_bits_of, lemma_bytes_bits, lemma_bytes_bits_concat, lemma_finish_bits_exact,
    lemma_pow2_eq_u64_shift, lemma_wbits_bits_of, lemma_wbits_subrange, wbits,
};
use crate::error::LpcodecError;
use crate::rev0_decoder::REV0_MAGIC;
use crate::rev0_prim::{
    packed_byte_len_checked, verify_packed_padding_zero, write_dtype_header, Rev0Dtype,
};
#[cfg(verus_only)]
use crate::rev0_prim::{
    decode_dtype_header_spec, dtype_header_bits, lemma_dtype_header_prefix_roundtrip,
    packed_byte_len_spec, packed_padding_zero_spec,
};
use crate::subexp::{read_unsigned_subexp, write_unsigned_subexp};
#[cfg(verus_only)]
use crate::subexp::{
    decode_unsigned_subexp_spec, lemma_unsigned_bit_depth_bounds,
    lemma_unsigned_subexp_prefix_roundtrip, unsigned_subexp_bits,
};

verus! {

/// Product of `shape[0..k]` as an unbounded `nat`.
pub open spec fn rev0_shape_prod_spec(shape: Seq<usize>, k: int) -> nat
    decreases k,
{
    if k <= 0 {
        1nat
    } else {
        rev0_shape_prod_spec(shape, k - 1) * (shape[k - 1] as nat)
    }
}

pub(crate) fn checked_rev0_shape_product(shape: &[usize]) -> (res: Result<usize, LpcodecError>)
    ensures
        match res {
            Ok(p) => {
                p as nat == rev0_shape_prod_spec(shape@, shape@.len() as int)
                && rev0_shape_prod_spec(shape@, shape@.len() as int) <= usize::MAX as nat
            }
            Err(_) => rev0_shape_prod_spec(shape@, shape@.len() as int) > usize::MAX as nat,
        },
{
    let n = shape.len();
    let mut acc: usize = 1;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == shape@.len(),
            acc as nat == rev0_shape_prod_spec(shape@, i as int),
        decreases n - i,
    {
        let d = shape[i];
        match acc.checked_mul(d) {
            Some(v) => {
                acc = v;
            }
            None => {
                proof {
                    // If `acc * d > usize::MAX`, then either all remaining dims `j > i` are `>= 1`
                    // (Wait: if some later dim is `0`, `rev0_shape_prod_spec == 0`! Handle `0` upfront!).
                }
                // Check if any remaining dimension is `0` so `checked_rev0_shape_product` is complete on `[usize::MAX, 2, 0]`!
                let mut j: usize = i + 1;
                while j < n
                    invariant
                        i < j <= n,
                        n == shape@.len(),
                        forall|m: int| i < m < j ==> #[trigger] shape@[m] >= 1,
                    decreases n - j,
                {
                    if shape[j] == 0 {
                        proof {
                            lemma_rev0_shape_prod_zero_at(shape@, j as int, n as int);
                        }
                        return Ok(0usize);
                    }
                    j = j + 1;
                }
                proof {
                    lemma_rev0_shape_prod_mono_tail(shape@, (i + 1) as int, n as int);
                    assert((acc as nat) * (d as nat) > usize::MAX as nat);
                    assert(rev0_shape_prod_spec(shape@, (i + 1) as int) == (acc as nat) * (d as nat));
                }
                return Err(LpcodecError::InvalidHeader("shape product overflow"));
            }
        }
        i = i + 1;
    }
    Ok(acc)
}

proof fn lemma_rev0_shape_prod_zero_at(shape: Seq<usize>, z: int, k: int)
    requires
        0 <= z < k <= shape.len(),
        shape[z] == 0,
    ensures
        rev0_shape_prod_spec(shape, k) == 0nat,
    decreases k - z,
{
    if k - 1 == z {
        assert(shape[k - 1] == 0);
    } else {
        lemma_rev0_shape_prod_zero_at(shape, z, k - 1);
        assert(0nat * (shape[k - 1] as nat) == 0nat);
    }
}

proof fn lemma_rev0_shape_prod_mono_tail(shape: Seq<usize>, a: int, b: int)
    requires
        0 <= a <= b <= shape.len(),
        forall|m: int| a <= m < b ==> #[trigger] shape[m] >= 1,
    ensures
        rev0_shape_prod_spec(shape, a) <= rev0_shape_prod_spec(shape, b),
    decreases b - a,
{
    if a < b {
        lemma_rev0_shape_prod_mono_tail(shape, a, b - 1);
        let prev = rev0_shape_prod_spec(shape, b - 1);
        let d = shape[b - 1] as nat;
        assert(d >= 1);
        assert(prev <= prev * d) by (nonlinear_arith)
            requires d >= 1;
    }
}

/// Pure specification of reading `count` unsigned `subexp(k = 10, width = 32)` dimensions (`<= u32::MAX`).
pub open spec fn decode_rev0_dims_spec(
    bb: Seq<nat>,
    pos: int,
    rem: nat,
) -> Option<(Seq<usize>, int)>
    decreases rem,
{
    if rem == 0 {
        Some((Seq::empty(), pos))
    } else {
        match decode_unsigned_subexp_spec(bb, pos, 10, 32) {
            None => None,
            Some((v, p1)) => {
                if v > (u32::MAX as u64) {
                    None
                } else {
                    match decode_rev0_dims_spec(bb, p1, (rem - 1) as nat) {
                        None => None,
                        Some((tail, p_end)) => Some((seq![v as usize] + tail, p_end)),
                    }
                }
            }
        }
    }
}

/// Bit sequence emitted when writing `shape[k..shape.len()]` with `write_unsigned_subexp(dim, 10, 32)`.
pub open spec fn encode_rev0_dims_bits(shape: Seq<usize>, k: int) -> Seq<nat>
    decreases shape.len() - k,
{
    if k >= shape.len() || k < 0 {
        Seq::empty()
    } else {
        unsigned_subexp_bits(shape[k] as u64, 10, 32) + encode_rev0_dims_bits(shape, k + 1)
    }
}

proof fn lemma_encode_rev0_dims_roundtrip(
    bb: Seq<nat>,
    pos: int,
    shape: Seq<usize>,
    k: int,
)
    requires
        0 <= k <= shape.len(),
        forall|i: int| k <= i < shape.len() ==> #[trigger] shape[i] <= u32::MAX as usize,
        0 <= pos,
        pos + encode_rev0_dims_bits(shape, k).len() <= bb.len(),
        bb.subrange(pos, pos + encode_rev0_dims_bits(shape, k).len())
            =~= encode_rev0_dims_bits(shape, k),
    ensures
        decode_rev0_dims_spec(bb, pos, (shape.len() - k) as nat)
            == Some((
                shape.subrange(k, shape.len() as int),
                pos + encode_rev0_dims_bits(shape, k).len(),
            )),
        encode_rev0_dims_bits(shape, k).len() <= 53 * ((shape.len() - k) as nat),
    decreases shape.len() - k,
{
    if k == shape.len() {
        assert(shape.subrange(k, shape.len() as int) =~= Seq::<usize>::empty());
    } else {
        let dim = shape[k] as u64;
        let cw0 = unsigned_subexp_bits(dim, 10, 32);
        let cw_tail = encode_rev0_dims_bits(shape, k + 1);
        let cw = encode_rev0_dims_bits(shape, k);
        assert(cw =~= cw0 + cw_tail);

        vstd::arithmetic::power2::lemma2_to64();
        lemma_pow2_eq_u64_shift(32);
        assert((1u64 << 32u32) == 0x1_0000_0000u64) by (bit_vector);
        assert((dim as nat) < vstd::arithmetic::power2::pow2(32));

        lemma_unsigned_bit_depth_bounds(dim);
        let d_raw = crate::subexp::unsigned_bit_depth_spec(dim);
        let d_eff: u32 = if d_raw <= 32 { d_raw } else { 32 };
        if d_eff <= 10 {
            lemma_bits_of(dim as nat, 10);
        } else if d_eff == 32 {
            lemma_bits_of(dim as nat, 31);
            assert(crate::bitstream::ones_seq(22).len() == 22);
        } else {
            lemma_bits_of(dim as nat, (d_eff - 1) as nat);
            assert(crate::bitstream::ones_seq((d_eff - 10) as nat).len() == (d_eff - 10) as nat);
        }
        assert(cw0.len() <= 53);

        assert(bb.subrange(pos, pos + cw0.len()) =~= cw0) by {
            assert(cw.subrange(0, cw0.len() as int) =~= cw0);
        };
        lemma_unsigned_subexp_prefix_roundtrip(bb, pos, dim, 10, 32);

        let p1 = pos + (cw0.len() as int);
        assert(bb.subrange(p1, p1 + cw_tail.len()) =~= cw_tail) by {
            assert(cw.subrange(cw0.len() as int, (cw0.len() + cw_tail.len()) as int) =~= cw_tail);
        };
        lemma_encode_rev0_dims_roundtrip(bb, p1, shape, k + 1);
        assert(seq![shape[k]] + shape.subrange(k + 1, shape.len() as int)
            =~= shape.subrange(k, shape.len() as int));
    }
}

pub(crate) fn read_rev0_dims_verified(
    reader: &mut BitReader<'_>,
    ndim: usize,
) -> (res: Result<Vec<usize>, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match decode_rev0_dims_spec(bytes_bits(old(reader).data_spec()), old(reader).pos() as int, ndim as nat) {
            Some((dims, end_p)) => {
                (match res {
                    Ok(v) => v@ == dims,
                    Err(_) => false,
                })
                && final(reader).pos() as int == end_p
                && dims.len() == ndim
                && forall|i: int| 0 <= i < ndim ==> #[trigger] dims[i] <= u32::MAX as usize
            }
            None => res.is_err(),
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    let ghost p0 = reader.pos() as int;
    proof { lemma_bytes_bits(reader.data_spec()); }

    let mut out: Vec<usize> = Vec::with_capacity(ndim);
    let mut i: usize = 0;
    while i < ndim
        invariant
            0 <= i <= ndim,
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            p0 == old(reader).pos() as int,
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> #[trigger] out@[k] <= u32::MAX as usize,
            decode_rev0_dims_spec(bb, p0, ndim as nat)
                == match decode_rev0_dims_spec(bb, reader.pos() as int, (ndim - i) as nat) {
                    None => None,
                    Some((tail, pend)) => Some((out@ + tail, pend)),
                },
        decreases ndim - i,
    {
        let ghost pi = reader.pos() as int;
        let dim64 = match read_unsigned_subexp(reader, 10, 32) {
            Ok(v) => v,
            Err(e) => {
                proof {
                    let rem_opt = decode_rev0_dims_spec(bb, pi, (ndim - i) as nat);
                    assert(rem_opt.is_none());
                }
                return Err(e);
            }
        };
        if dim64 > (u32::MAX as u64) {
            proof {
                let rem_opt = decode_rev0_dims_spec(bb, pi, (ndim - i) as nat);
                assert(rem_opt.is_none());
            }
            return Err(LpcodecError::InvalidHeader("dimension exceeds u32::MAX"));
        }
        let dim = dim64 as usize;
        let ghost old_out = out@;
        out.push(dim);
        i = i + 1;
        proof {
            let p_next = reader.pos() as int;
            let cur_opt = decode_rev0_dims_spec(bb, pi, (ndim - i + 1) as nat);
            let next_opt = decode_rev0_dims_spec(bb, p_next, (ndim - i) as nat);
            match next_opt {
                None => {
                    assert(cur_opt.is_none());
                }
                Some((tail, pend)) => {
                    assert(cur_opt == Some((seq![dim] + tail, pend)));
                    assert(old_out + (seq![dim] + tail) =~= out@ + tail);
                }
            }
        }
    }
    proof {
        let end_opt = decode_rev0_dims_spec(bb, reader.pos() as int, 0nat);
        assert(end_opt == Some((Seq::<usize>::empty(), reader.pos() as int)));
        assert(out@ + Seq::<usize>::empty() =~= out@);
    }
    Ok(out)
}

/// Pure mathematical specification of a `"LPCodecD"` Revision-0 `CHUNK_MODE_RAW` chunk.
#[verifier::opaque]
pub open spec fn parse_raw_chunk_rev0_spec(
    encoded: Seq<u8>,
    max_elements: usize,
) -> Option<(Rev0Dtype, Seq<usize>, Seq<u8>)> {
    if encoded.len() * 8 > usize::MAX as nat || encoded.len() < 8 {
        None
    } else if encoded.subrange(0, 8) != REV0_MAGIC@ {
        None
    } else {
        let bb = bytes_bits(encoded);
        match decode_dtype_header_spec(bb, 64) {
            None => None,
            Some((dt, p_dt)) => {
                if p_dt + 6 > bb.len() {
                    None
                } else {
                    let ndim = wbits(bb, p_dt, 4) as usize;
                    let chunk_is_raw = bb[p_dt + 4] != 0;
                    let has_ext = bb[p_dt + 5] != 0;
                    if ndim > 15 || !chunk_is_raw || has_ext {
                        None
                    } else {
                        match decode_rev0_dims_spec(bb, p_dt + 6, ndim as nat) {
                            None => None,
                            Some((shape, p_dims)) => {
                                let num_elems_nat = rev0_shape_prod_spec(shape, shape.len() as int);
                                if num_elems_nat > usize::MAX as nat || num_elems_nat > max_elements as nat {
                                    None
                                } else if !align_zero_padded_spec(bb, p_dims) {
                                    None
                                } else {
                                    let payload_off: nat = ((p_dims as nat) + 7) / 8;
                                    let req_bytes: nat = packed_byte_len_spec(dt, num_elems_nat);
                                    if req_bytes > isize::MAX as nat
                                        || payload_off + req_bytes != encoded.len()
                                    {
                                        None
                                    } else {
                                        let raw_payload = encoded.subrange(payload_off as int, encoded.len() as int);
                                        if !packed_padding_zero_spec(raw_payload, dt, num_elems_nat) {
                                            None
                                        } else {
                                            Some((dt, shape, raw_payload))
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

/// Valid input predicate for `encode_chunk_raw_rev0`.
pub open spec fn valid_raw_chunk_input_rev0(
    data: Seq<u8>,
    dt: Rev0Dtype,
    shape: Seq<usize>,
) -> bool {
    let n_nat = rev0_shape_prod_spec(shape, shape.len() as int);
    dt.is_canonical_spec()
        && shape.len() <= 15
        && (forall|d: int| 0 <= d < shape.len() ==> #[trigger] shape[d] <= u32::MAX as usize)
        && n_nat <= usize::MAX as nat
        && data.len() == packed_byte_len_spec(dt, n_nat)
        && data.len() <= isize::MAX as nat
        && (data.len() + 128) * 8 <= usize::MAX as nat
        && packed_padding_zero_spec(data, dt, n_nat)
}

/// Verified `"LPCodecD"` Revision-0 `CHUNK_MODE_RAW` encoder.
///
/// Deductively proves:
/// 1. Totality on all `valid_raw_chunk_input_rev0`.
/// 2. Sub-chunk-count-independent worst-case size ceiling: `encoded.len() <= 11 + 7 * ndim + data.len()`.
/// 3. Exact bit-for-bit lossless round-trip under `parse_raw_chunk_rev0_spec`.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(120))]
pub(crate) fn encode_chunk_raw_rev0(
    data: &[u8],
    dt: Rev0Dtype,
    shape: &[usize],
) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        valid_raw_chunk_input_rev0(data@, dt, shape@) ==> res.is_ok(),
        match res {
            Ok(encoded) => {
                let n_nat = rev0_shape_prod_spec(shape@, shape@.len() as int);
                encoded@.len() <= 11 + 7 * shape@.len() + data@.len()
                && n_nat <= usize::MAX as nat
                && forall|max_elements: usize|
                    #![trigger parse_raw_chunk_rev0_spec(encoded@, max_elements)]
                    (max_elements as nat) >= n_nat ==>
                        parse_raw_chunk_rev0_spec(encoded@, max_elements) == Some((dt, shape@, data@))
            }
            Err(_) => true,
        },
{
    if !dt.is_canonical() {
        return Err(LpcodecError::UnsupportedDtype);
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
        d0 = d0 + 1;
    }

    let num_elems = checked_rev0_shape_product(shape)?;
    let req_bytes = match packed_byte_len_checked(dt, num_elems) {
        Some(v) => v,
        None => return Err(LpcodecError::InvalidConfig("packed byte length overflow")),
    };
    if data.len() != req_bytes || data.len() > (isize::MAX as usize) {
        return Err(LpcodecError::InvalidConfig("input byte length mismatch"));
    }
    if data.len() > (usize::MAX / 8) - 128 {
        return Err(LpcodecError::InvalidConfig("input exceeds bit-index limit"));
    }
    verify_packed_padding_zero(data, dt, num_elems)?;

    let mut w = BitWriter::new();
    w.write_aligned_bytes(&REV0_MAGIC);
    let ghost w_magic = w.bits();
    write_dtype_header(&mut w, dt);
    let ghost w_dt = w.bits();
    w.write_bits(ndim as u64, 4);
    let ghost w_nd = w.bits();
    w.write_bit(true); // `chunk_is_raw = 1`
    w.write_bit(false); // `has_ext = 0`
    let ghost w_flags = w.bits();

    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            ndim == shape@.len(),
            w.wf(),
            forall|k: int| 0 <= k < ndim ==> #[trigger] shape@[k] <= u32::MAX as usize,
            w.bits() + encode_rev0_dims_bits(shape@, d as int)
                =~= w_flags + encode_rev0_dims_bits(shape@, 0),
        decreases ndim - d,
    {
        let dim64 = shape[d] as u64;
        let ghost before = w.bits();
        write_unsigned_subexp(&mut w, dim64, 10, 32);
        proof {
            assert(encode_rev0_dims_bits(shape@, d as int)
                =~= unsigned_subexp_bits(dim64, 10, 32) + encode_rev0_dims_bits(shape@, (d + 1) as int));
            assert((before + unsigned_subexp_bits(dim64, 10, 32)) + encode_rev0_dims_bits(shape@, (d + 1) as int)
                =~= before + encode_rev0_dims_bits(shape@, d as int));
        }
        d = d + 1;
    }

    let ghost w_all = w.bits();
    let mut out = w.finish();
    let ghost hdr_bytes = out@;
    out.extend_from_slice(data);

    proof {
        lemma_bytes_bits(REV0_MAGIC@);
        lemma_bytes_bits(hdr_bytes);
        assert(w_magic =~= bytes_bits(REV0_MAGIC@));
        assert(w_magic.len() == 64);
        lemma_bits_of(dt.to_id_spec() as nat, 4);
        if dt.to_id_spec() >= 12 {
            lemma_bits_of((dt.bit_width_spec() - 1) as nat, 6);
        }
        assert(dtype_header_bits(dt).len() <= 10);
        assert(w_flags =~= w_dt + bits_of(ndim as nat, 4) + seq![1nat] + seq![0nat]);
        lemma_bits_of(ndim as nat, 4);
        assert(w_flags.len() == 64 + dtype_header_bits(dt).len() + 6);
        assert(w_all =~= w_flags + encode_rev0_dims_bits(shape@, 0));
        assert(w_all.len() >= 70);

        lemma_finish_bits_exact(hdr_bytes, w_all);
        assert(hdr_bytes.len() == (w_all.len() + 7) / 8);
        assert(hdr_bytes.len() >= 8) by (nonlinear_arith)
            requires hdr_bytes.len() == (w_all.len() + 7) / 8, w_all.len() >= 70;
        assert(out@ =~= hdr_bytes + data@);
        assert(out@.subrange(0, hdr_bytes.len() as int) =~= hdr_bytes);
        lemma_align_zero_padded_prefix(hdr_bytes, out@, w_all.len() as int);
        lemma_bytes_bits_concat(hdr_bytes, data@);

        let bb = bytes_bits(out@);
        lemma_bytes_bits(out@);
        let pad: nat = if w_all.len() % 8 == 0 { 0 } else { (8 - w_all.len() % 8) as nat };
        assert(bytes_bits(hdr_bytes) =~= w_all + crate::bitstream::zeros_seq(pad));
        assert(bytes_bits(hdr_bytes).subrange(0, 64) =~= bytes_bits(REV0_MAGIC@)) by {
            assert(w_all.subrange(0, 64) =~= w_magic);
            assert(bytes_bits(hdr_bytes).subrange(0, w_all.len() as int) =~= w_all);
        };
        assert(bb.subrange(0, w_all.len() as int) =~= w_all);

        // Bound `hdr_bytes.len() <= 11 + 7 * ndim`:
        lemma_encode_rev0_dims_roundtrip(bb, w_flags.len() as int, shape@, 0);
        assert(encode_rev0_dims_bits(shape@, 0).len() <= 53 * (ndim as nat));
        assert(w_all.len() <= 80 + 53 * (ndim as nat));
        assert(((w_all.len() + 7) / 8) <= 11 + 7 * (ndim as nat)) by (nonlinear_arith)
            requires w_all.len() <= 80 + 53 * (ndim as nat);
        assert(hdr_bytes.len() <= 11 + 7 * (ndim as nat));
        assert(out@.len() <= 11 + 7 * (ndim as nat) + data@.len());
        assert(out@.len() * 8 <= usize::MAX as nat) by (nonlinear_arith)
            requires
                hdr_bytes.len() <= 11 + 7 * 15,
                ndim <= 15,
                out@.len() == hdr_bytes.len() + data@.len(),
                (data@.len() + 128) * 8 <= usize::MAX as nat;

        // Prove `out@.subrange(0, 8) == REV0_MAGIC@`:
        assert forall|bi: int| 0 <= bi < 8 implies #[trigger] out@.subrange(0, 8)[bi] == REV0_MAGIC@[bi] by {
            assert(out@.subrange(0, 8)[bi] == hdr_bytes[bi]);
            let sub_h = bytes_bits(hdr_bytes).subrange(0, 64);
            assert(sub_h =~= bytes_bits(REV0_MAGIC@));
            assert(bytes_bits(hdr_bytes).subrange(8 * bi, 8 * bi + 8)
                =~= sub_h.subrange(8 * bi, 8 * bi + 8));
            assert(sub_h.subrange(8 * bi, 8 * bi + 8)
                =~= bytes_bits(REV0_MAGIC@).subrange(8 * bi, 8 * bi + 8));
            lemma_wbits_subrange(bytes_bits(hdr_bytes), 8 * bi, 8 * bi + 8, 0, 8);
            lemma_wbits_subrange(bytes_bits(REV0_MAGIC@), 8 * bi, 8 * bi + 8, 0, 8);
        };
        assert(out@.subrange(0, 8) =~= REV0_MAGIC@);

        // Prove `decode_dtype_header_spec(bb, 64) == Some((dt, p_dt))`:
        let p_dt: int = 64 + (dtype_header_bits(dt).len() as int);
        assert(bb.subrange(64, p_dt) =~= dtype_header_bits(dt)) by {
            assert(w_all.subrange(64, p_dt) =~= dtype_header_bits(dt));
        };
        lemma_dtype_header_prefix_roundtrip(bb, 64, dt);

        // Prove `ndim`, `chunk_is_raw == true`, `has_ext == false`:
        assert(bb.subrange(p_dt, p_dt + 4) =~= bits_of(ndim as nat, 4)) by {
            assert(w_all.subrange(p_dt, p_dt + 4) =~= bits_of(ndim as nat, 4));
        };
        lemma_wbits_bits_of(bb, p_dt, ndim as u64, 4);
        vstd::arithmetic::power2::lemma2_to64();
        vstd::arithmetic::div_mod::lemma_small_mod(ndim as nat, 16);
        assert(wbits(bb, p_dt, 4) == ndim as nat);
        assert(bb[p_dt + 4] == w_all[p_dt + 4] && w_all[p_dt + 4] == 1nat);
        assert(bb[p_dt + 5] == w_all[p_dt + 5] && w_all[p_dt + 5] == 0nat);

        // Prove `decode_rev0_dims_spec(bb, p_dt + 6, ndim)`:
        assert(shape@.subrange(0, shape@.len() as int) =~= shape@);
        assert(decode_rev0_dims_spec(bb, p_dt + 6, ndim as nat) == Some((shape@, w_all.len() as int)));

        // Prove payload slice & padding:
        let payload_off: nat = (w_all.len() + 7) / 8;
        assert(payload_off == hdr_bytes.len());
        assert(out@.subrange(payload_off as int, out@.len() as int) =~= data@);

        assert forall|max_elements: usize|
            #![trigger parse_raw_chunk_rev0_spec(out@, max_elements)]
            (max_elements as nat) >= (num_elems as nat)
        implies parse_raw_chunk_rev0_spec(out@, max_elements) == Some((dt, shape@, data@)) by {
            reveal(parse_raw_chunk_rev0_spec);
        };
    }

    Ok(out)
}

/// Verified `"LPCodecD"` Revision-0 `CHUNK_MODE_RAW` decoder proved **sound AND complete**
/// against `parse_raw_chunk_rev0_spec` (`Ok <=> Some`, `Err <=> None`).
#[cfg_attr(verus_only, verifier::rlimit(60))]
pub(crate) fn decode_raw_chunk_rev0(
    encoded: &[u8],
    max_elements: usize,
) -> (res: Result<(Rev0Dtype, Vec<usize>, Vec<u8>), LpcodecError>)
    ensures
        match res {
            Ok((dt, shape, data)) => {
                parse_raw_chunk_rev0_spec(encoded@, max_elements) == Some((dt, shape@, data@))
            }
            Err(_) => parse_raw_chunk_rev0_spec(encoded@, max_elements).is_none(),
        },
{
    proof { reveal(parse_raw_chunk_rev0_spec); }
    if encoded.len() > (usize::MAX / 8) {
        return Err(LpcodecError::InvalidHeader("chunk exceeds bit-index limit"));
    }
    if encoded.len() < 8 {
        return Err(LpcodecError::TruncatedInput);
    }
    if encoded[0] != REV0_MAGIC[0]
        || encoded[1] != REV0_MAGIC[1]
        || encoded[2] != REV0_MAGIC[2]
        || encoded[3] != REV0_MAGIC[3]
        || encoded[4] != REV0_MAGIC[4]
        || encoded[5] != REV0_MAGIC[5]
        || encoded[6] != REV0_MAGIC[6]
        || encoded[7] != REV0_MAGIC[7]
    {
        proof {
            let sub8 = encoded@.subrange(0, 8);
            assert(sub8 != REV0_MAGIC@) by {
                if sub8 == REV0_MAGIC@ {
                    assert(encoded@[0] == sub8[0] && encoded@[1] == sub8[1]
                        && encoded@[2] == sub8[2] && encoded@[3] == sub8[3]
                        && encoded@[4] == sub8[4] && encoded@[5] == sub8[5]
                        && encoded@[6] == sub8[6] && encoded@[7] == sub8[7]);
                    assert(false);
                }
            };
        }
        return Err(crate::rev0_decoder::bad_magic_header_error(encoded));
    }
    proof {
        assert(encoded@.subrange(0, 8) =~= REV0_MAGIC@);
    }

    let mut reader = BitReader::new(encoded);
    let _magic = reader.read_aligned_bytes(8)?;
    let ghost bb = bytes_bits(encoded@);
    proof { lemma_bytes_bits(encoded@); }

    let dt = crate::rev0_prim::read_dtype_header(&mut reader)?;
    let ghost p_dt = reader.pos() as int;
    let ndim_u64 = match reader.read_bits(4) {
        Ok(v) => v,
        Err(e) => {
            proof { assert(p_dt + 6 > bb.len()); }
            return Err(e);
        }
    };
    let chunk_is_raw = match reader.read_bit() {
        Ok(b) => b,
        Err(e) => {
            proof { assert(p_dt + 6 > bb.len()); }
            return Err(e);
        }
    };
    let has_ext = match reader.read_bit() {
        Ok(b) => b,
        Err(e) => {
            proof { assert(p_dt + 6 > bb.len()); }
            return Err(e);
        }
    };
    proof {
        crate::bitstream::lemma_wbits_bound(bb, p_dt, 4);
        lemma_pow2_eq_u64_shift(4);
        assert((1u64 << 4u32) == 16u64) by (bit_vector);
    }
    let ndim = ndim_u64 as usize;
    if has_ext {
        return Err(LpcodecError::UnsupportedExtension);
    }
    if ndim > 15 || !chunk_is_raw {
        return Err(LpcodecError::InvalidHeader("not a canonical raw chunk"));
    }

    let shape = read_rev0_dims_verified(&mut reader, ndim)?;
    let num_elems = checked_rev0_shape_product(shape.as_slice())?;
    if num_elems > max_elements {
        return Err(LpcodecError::ElementLimitExceeded {
            requested: num_elems,
            limit: max_elements,
        });
    }
    let payload_off = reader.align_to_byte_offset()?;
    let req_bytes = match packed_byte_len_checked(dt, num_elems) {
        Some(v) => v,
        None => {
            proof {
                assert(packed_byte_len_spec(dt, num_elems as nat) > usize::MAX as nat);
                assert(usize::MAX as nat >= isize::MAX as nat);
            }
            return Err(LpcodecError::InvalidHeader("raw chunk byte count overflow"));
        }
    };
    if req_bytes > (isize::MAX as usize) {
        return Err(LpcodecError::InvalidHeader("raw chunk exceeds isize::MAX"));
    }
    let end = match payload_off.checked_add(req_bytes) {
        Some(v) => v,
        None => return Err(LpcodecError::TruncatedInput),
    };
    if end > encoded.len() {
        return Err(LpcodecError::TruncatedInput);
    }
    if end != encoded.len() {
        return Err(LpcodecError::InvalidHeader("trailing bytes in raw chunk"));
    }

    let raw_slice = &encoded[payload_off..end];
    proof {
        assert(raw_slice@ =~= encoded@.subrange(payload_off as int, encoded@.len() as int));
    }
    verify_packed_padding_zero(raw_slice, dt, num_elems)?;

    let mut out: Vec<u8> = Vec::with_capacity(req_bytes);
    let mut i: usize = 0;
    while i < req_bytes
        invariant
            0 <= i <= req_bytes,
            raw_slice@.len() == req_bytes,
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> out@[k] == raw_slice@[k],
        decreases req_bytes - i,
    {
        out.push(raw_slice[i]);
        i = i + 1;
    }
    proof {
        assert(out@ =~= raw_slice@);
    }
    Ok((dt, shape, out))
}

} // verus!
