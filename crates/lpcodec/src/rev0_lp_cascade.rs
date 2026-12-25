//! Formally verified `"LPCodec2"` Revision-0 N-D LP residual cascade & lossless pre-transform
//! decoder (`0` `unsafe`, `0` `assume`, `0` `admit`, `0` `external_body`), proved both sound and
//! complete (`Ok <=> Some`, `Err <=> None`) against its pure mathematical specifications.

use vstd::prelude::*;

use crate::bitstream::BitReader;
#[cfg(verus_only)]
use crate::bitstream::{bytes_bits, lemma_bytes_bits, lemma_pow2_eq_u64_shift, lemma_wbits_bound, wbits};
use crate::cascade_exec::{
    apply_ar2_rev0_inverse_layer, apply_channel_refs_inverse_layer, derive_peel_masks,
    peel_rev0_undiff_inverse,
};
#[cfg(verus_only)]
use crate::cascade_proofs::{
    ar2_rev0_layer_exec_inverse_spec, channel_refs_layer_inverse_spec,
    lemma_ar2_rev0_exec_inverse_len, lemma_channel_refs_inverse_len, lemma_peel_rev0_inverse_len,
    lemma_peel_validity_masks_len, peel_rev0_layer_inverse_spec, peel_validity_masks_spec,
};
use crate::decoder::{Layer, make_i64_zeros, reverse_layers, shape_product_checked};
use crate::dtype::Dtype;
#[cfg(verus_only)]
use crate::dtype::shape_prod_spec;
use crate::error::LpcodecError;
use crate::float_map::{exp_bits, mantissa_bits, FloatTransformMeta};
#[cfg(verus_only)]
use crate::float_map::{exp_bits_spec, mantissa_bits_spec};
use crate::layer_entropy::read_layer_residuals;
#[cfg(verus_only)]
use crate::layer_entropy::decode_layer_residuals_spec;
use crate::predictor::Ar2Coefs;
use crate::rev0_prim::read_lossless_ar2_q4;
#[cfg(verus_only)]
use crate::rev0_prim::decode_lossless_ar2_q4_spec;
use crate::subexp::{k_header_bits, read_signed_subexp, sign_extend};
#[cfg(verus_only)]
use crate::subexp::{decode_signed_subexp_spec, in_signed_width, k_header_bits_spec, sign_extend_spec};

verus! {

pub const MAX_CHANNEL_SLICES_REV0: usize = 32;

#[cfg(verus_only)]
pub struct LayerSpec {
    pub start_axis: usize,
    pub vals: Seq<i64>,
    pub valid: Seq<bool>,
}

impl Layer {
    pub(crate) open spec fn spec_view(&self) -> LayerSpec {
        LayerSpec {
            start_axis: self.start_axis,
            vals: self.vals@,
            valid: self.valid@,
        }
    }
}

pub(crate) open spec fn layers_to_spec(layers: Seq<Layer>) -> Seq<LayerSpec> {
    Seq::new(layers.len(), |i: int| layers[i].spec_view())
}

pub(crate) open spec fn saved_valids_to_spec(sv: Seq<Option<Vec<bool>>>) -> Seq<Option<Seq<bool>>> {
    Seq::new(sv.len(), |i: int| match sv[i] {
        Some(v) => Some(v@),
        None => None,
    })
}

pub(crate) open spec fn opt_vec_bool_to_spec(ov: Option<Vec<bool>>) -> Option<Seq<bool>> {
    match ov {
        Some(v) => Some(v@),
        None => None,
    }
}

pub(crate) open spec fn opt_layer_to_spec(ol: Option<Layer>) -> Option<LayerSpec> {
    match ol {
        Some(l) => Some(l.spec_view()),
        None => None,
    }
}

#[verifier::opaque]
pub open spec fn decode_layers_loop_spec(
    bb: Seq<nat>,
    pos: int,
    pending_rev: Seq<LayerSpec>,
    decoded_acc: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    eff_width: u32,
    k_hdr_bits: u32,
) -> Option<(Seq<LayerSpec>, int)>
    decreases pending_rev.len(),
{
    if pending_rev.len() == 0 {
        Some((decoded_acc, pos))
    } else {
        let top = pending_rev[pending_rev.len() - 1];
        let rest = pending_rev.subrange(0, (pending_rev.len() - 1) as int);
        let lshape = eff_shape.subrange(top.start_axis as int, eff_shape.len() as int);
        match decode_layer_residuals_spec(bb, pos, top.valid, lshape, eff_width, k_hdr_bits) {
            Some((vals, p_next)) => decode_layers_loop_spec(
                bb,
                p_next,
                rest,
                decoded_acc.push(LayerSpec {
                    start_axis: top.start_axis,
                    vals,
                    valid: top.valid,
                }),
                eff_shape,
                eff_width,
                k_hdr_bits,
            ),
            None => None,
        }
    }
}

pub open spec fn reverse_layer_specs(s: Seq<LayerSpec>) -> Seq<LayerSpec> {
    Seq::new(s.len(), |k: int| s[s.len() - 1 - k])
}

pub open spec fn tz_hdr_bits_rev0_spec(dtype: Dtype) -> u32 {
    match dtype {
        Dtype::F16 => 4,
        Dtype::BF16 => 3,
        Dtype::F32 => 5,
        Dtype::F64 => 6,
        _ => 0,
    }
}

#[inline]
pub(crate) const fn tz_hdr_bits_rev0(dtype: Dtype) -> (tb: u32)
    ensures
        tb == tz_hdr_bits_rev0_spec(dtype),
        tb <= 6,
{
    match dtype {
        Dtype::F16 => 4,
        Dtype::BF16 => 3,
        Dtype::F32 => 5,
        Dtype::F64 => 6,
        _ => 0,
    }
}

#[inline]
pub(crate) fn checked_shape_product_rev0(shape: &[usize]) -> (res: Result<usize, LpcodecError>)
    ensures
        shape@.len() == 0 ==> res == Ok::<usize, LpcodecError>(1usize),
        match res {
            Ok(p) => p as nat == shape_prod_spec(shape@, shape@.len() as int),
            Err(_) => shape_prod_spec(shape@, shape@.len() as int) > usize::MAX as nat,
        },
{
    shape_product_checked(shape)
}

#[verifier::opaque]
pub open spec fn decode_float_transform_meta_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    dtype: Dtype,
    has_nodata_nan: bool,
) -> Option<(FloatTransformMeta, int)> {
    let w = dtype.bit_width_spec();
    let mb = mantissa_bits_spec(dtype);
    let eb = exp_bits_spec(dtype);
    let tb = tz_hdr_bits_rev0_spec(dtype);
    if pos < 0 || pos + 1 > bb.len() {
        None
    } else if bb[pos] == 0 {
        if pos + 2 > bb.len() {
            None
        } else {
            let has_tz = bb[pos + 1] != 0;
            let tz_opt: Option<(u32, int)> = if has_tz {
                if pos + 2 + (tb as int) > bb.len() {
                    None
                } else {
                    let tz_m1 = wbits(bb, pos + 2, tb as nat) as u32;
                    if tz_m1 >= mb {
                        None
                    } else {
                        Some(((tz_m1 + 1) as u32, pos + 2 + (tb as int)))
                    }
                }
            } else {
                Some((0u32, pos + 2))
            };
            match tz_opt {
                None => None,
                Some((tz, p1)) => {
                    if p1 < 0 || p1 + 1 > bb.len() {
                        None
                    } else {
                        let has_emin = bb[p1] != 0;
                        let em_opt: Option<(u32, int)> = if has_emin {
                            if p1 + 1 + (eb as int) > bb.len() {
                                None
                            } else {
                                let em = wbits(bb, p1 + 1, eb as nat) as u32;
                                if em == 0 {
                                    None
                                } else {
                                    Some((em, p1 + 1 + (eb as int)))
                                }
                            }
                        } else {
                            Some((0u32, p1 + 1))
                        };
                        match em_opt {
                            None => None,
                            Some((e_min, p2)) => {
                                let anc_opt: Option<(bool, int)> = if has_nodata_nan {
                                    if p2 < 0 || p2 + 1 > bb.len() {
                                        None
                                    } else {
                                        Some((bb[p2] != 0, p2 + 1))
                                    }
                                } else {
                                    Some((true, p2))
                                };
                                match anc_opt {
                                    None => None,
                                    Some((all_nans_canonical, p3)) => Some((
                                        FloatTransformMeta {
                                            is_decimal_scale: false,
                                            is_sign_mag: false,
                                            tz,
                                            e_min,
                                            eff_width: (w - tz) as u32,
                                            all_nans_canonical,
                                            scale_bits: 0u64,
                                            all_ulp_zero: true,
                                        },
                                        p3,
                                    )),
                                }
                            }
                        }
                    }
                }
            }
        }
    } else if pos + 2 > bb.len() {
        None
    } else if bb[pos + 1] == 0 {
        if pos + 3 > bb.len() {
            None
        } else {
            let has_tz = bb[pos + 2] != 0;
            let tz_opt: Option<(u32, int)> = if has_tz {
                if pos + 3 + (tb as int) > bb.len() {
                    None
                } else {
                    let tz_m1 = wbits(bb, pos + 3, tb as nat) as u32;
                    if tz_m1 >= mb {
                        None
                    } else {
                        Some(((tz_m1 + 1) as u32, pos + 3 + (tb as int)))
                    }
                }
            } else {
                Some((0u32, pos + 3))
            };
            match tz_opt {
                None => None,
                Some((tz, p1)) => {
                    let eff_width: u32 = (w - 1 - tz) as u32;
                    if p1 < 0 || p1 + (eff_width as int) > bb.len() {
                        None
                    } else {
                        let mag_ref = wbits(bb, p1, eff_width as nat) as u64;
                        let p2 = p1 + (eff_width as int);
                        let anc_opt: Option<(bool, int)> = if has_nodata_nan {
                            if p2 < 0 || p2 + 1 > bb.len() {
                                None
                            } else {
                                Some((bb[p2] != 0, p2 + 1))
                            }
                        } else {
                            Some((true, p2))
                        };
                        match anc_opt {
                            None => None,
                            Some((all_nans_canonical, p3)) => Some((
                                FloatTransformMeta {
                                    is_decimal_scale: false,
                                    is_sign_mag: true,
                                    tz,
                                    e_min: 0u32,
                                    eff_width,
                                    all_nans_canonical,
                                    scale_bits: mag_ref,
                                    all_ulp_zero: true,
                                },
                                p3,
                            )),
                        }
                    }
                }
            }
        }
    } else if pos + 3 > bb.len() || bb[pos + 2] != 0 {
        None
    } else {
        let p_sb = pos + 3;
        if p_sb + (w as int) + 7 > bb.len() {
            None
        } else {
            let sb = wbits(bb, p_sb, w as nat) as u64;
            let wm = dtype.width_mask_spec();
            let sb_masked = sb & wm;
            let p_ew = p_sb + (w as int);
            let ew_m1 = wbits(bb, p_ew, 6nat) as u32;
            if ew_m1 >= 64 {
                None
            } else {
                let eff_width = (ew_m1 + 1) as u32;
                let all_ulp_zero = bb[p_ew + 6] != 0;
                let p2 = p_ew + 7;
                let anc_opt: Option<(bool, int)> = if has_nodata_nan {
                    if p2 + 1 > bb.len() {
                        None
                    } else {
                        Some((bb[p2] != 0, p2 + 1))
                    }
                } else {
                    Some((true, p2))
                };
                match anc_opt {
                    None => None,
                    Some((all_nans_canonical, p3)) => Some((
                        FloatTransformMeta {
                            is_decimal_scale: true,
                            is_sign_mag: false,
                            tz: 0u32,
                            e_min: 0u32,
                            eff_width,
                            all_nans_canonical,
                            scale_bits: sb_masked,
                            all_ulp_zero,
                        },
                        p3,
                    )),
                }
            }
        }
    }
}

/// Read a `"LPCodec2"` Revision-0 `FloatTransformMeta` header (`TotalOrderTzSqueeze`,
/// `SignSplitCenteredMag`, or `DecimalScale`) and establish `res.wf(dtype)` + `Ok <=> Some`.
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn read_float_transform_meta_rev0(
    reader: &mut BitReader<'_>,
    dtype: Dtype,
    has_nodata_nan: bool,
) -> (res: Result<FloatTransformMeta, LpcodecError>)
    requires
        old(reader).wf(),
        dtype.is_float_spec(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(m) => {
                m.wf(dtype)
                && (!has_nodata_nan ==> m.all_nans_canonical)
                && decode_float_transform_meta_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    dtype,
                    has_nodata_nan,
                ) == Some((m, final(reader).pos() as int))
            }
            Err(_) => {
                decode_float_transform_meta_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    dtype,
                    has_nodata_nan,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_float_transform_meta_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let ghost bb = bytes_bits(reader.data_spec());
    let w = dtype.bit_width();
    let mb = mantissa_bits(dtype);
    let eb = exp_bits(dtype);
    let tb = tz_hdr_bits_rev0(dtype);
    let b0 = reader.read_bit()?;
    let mut is_decimal_scale = false;
    let mut is_sign_mag = false;
    let mut tz: u32 = 0;
    let mut e_min: u32 = 0;
    let mut eff_width: u32 = w;
    let mut scale_bits: u64 = 0;
    let mut all_ulp_zero = true;

    if !b0 {
        let has_tz = reader.read_bit()?;
        if has_tz {
            let ghost p_tz = reader.pos();
            let tz_m1_u64 = reader.read_bits(tb)?;
            proof {
                lemma_wbits_bound(bb, p_tz as int, tb as nat);
                lemma_pow2_eq_u64_shift(tb);
                assert((1u64 << tb) <= 64u64) by (bit_vector)
                    requires tb <= 6;
            }
            let tz_m1 = tz_m1_u64 as u32;
            if tz_m1 >= mb {
                return Err(LpcodecError::InvalidHeader("tz exceeds mantissa width"));
            }
            tz = tz_m1 + 1;
        }
        let has_emin = reader.read_bit()?;
        if has_emin {
            let ghost p_em = reader.pos();
            let em_raw = reader.read_bits(eb)?;
            proof {
                lemma_wbits_bound(bb, p_em as int, eb as nat);
                lemma_pow2_eq_u64_shift(eb);
                assert((1u64 << eb) <= 2048u64) by (bit_vector)
                    requires eb <= 11;
            }
            let em = em_raw as u32;
            if em == 0 {
                return Err(LpcodecError::InvalidHeader("zero e_min with has_emin=1"));
            }
            e_min = em;
        }
        eff_width = w - tz;
        proof {
            if e_min == 0 {
                assert((1u64 << eb) >= 1u64) by (bit_vector)
                    requires eb <= 11;
            }
        }
    } else {
        let b1 = reader.read_bit()?;
        if !b1 {
            is_sign_mag = true;
            let has_tz = reader.read_bit()?;
            if has_tz {
                let ghost p_tz = reader.pos();
                let tz_m1_u64 = reader.read_bits(tb)?;
                proof {
                    lemma_wbits_bound(bb, p_tz as int, tb as nat);
                    lemma_pow2_eq_u64_shift(tb);
                    assert((1u64 << tb) <= 64u64) by (bit_vector)
                        requires tb <= 6;
                }
                let tz_m1 = tz_m1_u64 as u32;
                if tz_m1 >= mb {
                    return Err(LpcodecError::InvalidHeader("tz exceeds mantissa width"));
                }
                tz = tz_m1 + 1;
            }
            eff_width = w - 1 - tz;
            let ghost p_mr = reader.pos();
            let mag_ref = reader.read_bits(eff_width)?;
            proof {
                lemma_wbits_bound(bb, p_mr as int, eff_width as nat);
                lemma_pow2_eq_u64_shift(eff_width);
            }
            scale_bits = mag_ref;
        } else {
            let b2 = reader.read_bit()?;
            if b2 {
                return Err(LpcodecError::InvalidHeader("unsupported float transform tag"));
            }
            is_decimal_scale = true;
            let sb = reader.read_bits(w)?;
            let wm = dtype.width_mask();
            let sb_masked = sb & wm;
            proof {
                assert((sb_masked & wm) == sb_masked) by (bit_vector)
                    requires sb_masked == (sb & wm);
            }
            scale_bits = sb_masked;
            let ghost p_ew = reader.pos();
            let ew_m1_u64 = reader.read_bits(6)?;
            proof {
                lemma_wbits_bound(bb, p_ew as int, 6nat);
                lemma_pow2_eq_u64_shift(6);
                assert((1u64 << 6u32) == 64u64) by (bit_vector);
            }
            let ew_m1 = ew_m1_u64 as u32;
            if ew_m1 >= 64 {
                return Err(LpcodecError::InvalidHeader("invalid decimal q width"));
            }
            eff_width = ew_m1 + 1;
            all_ulp_zero = reader.read_bit()?;
        }
    }

    let all_nans_canonical = if has_nodata_nan {
        reader.read_bit()?
    } else {
        true
    };

    let meta = FloatTransformMeta {
        is_decimal_scale,
        is_sign_mag,
        tz,
        e_min,
        eff_width,
        all_nans_canonical,
        scale_bits,
        all_ulp_zero,
    };
    proof {
        vstd::arithmetic::power2::lemma2_to64();
        if !meta.is_decimal_scale && !meta.is_sign_mag {
            lemma_pow2_eq_u64_shift(eb);
        }
        assert(meta.wf(dtype));
    }
    Ok(meta)
}

#[verifier::opaque]
pub open spec fn read_n_words_rev0_loop_spec(
    bb: Seq<nat>,
    pos: int,
    w: u32,
    idx: nat,
    n_nan: usize,
    acc: Seq<u64>,
) -> Option<(Seq<u64>, int)>
    decreases (n_nan as nat) - idx,
{
    if idx >= n_nan as nat {
        Some((acc, pos))
    } else if pos < 0 || pos + (w as int) > bb.len() {
        None
    } else {
        let p = wbits(bb, pos, w as nat) as u64;
        read_n_words_rev0_loop_spec(bb, pos + (w as int), w, idx + 1, n_nan, acc.push(p))
    }
}

#[verifier::opaque]
pub open spec fn decode_nan_payloads_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    dtype: Dtype,
    n_nan: usize,
) -> Option<(Seq<u64>, int)> {
    if n_nan == 0 {
        Some((Seq::empty(), pos))
    } else if pos < 0 || pos + 1 > bb.len() {
        None
    } else {
        let w = dtype.bit_width_spec();
        if bb[pos] != 0 {
            if pos + 1 + (w as int) > bb.len() {
                None
            } else {
                let p0 = wbits(bb, pos + 1, w as nat) as u64;
                Some((Seq::new(n_nan as nat, |_i: int| p0), pos + 1 + (w as int)))
            }
        } else {
            read_n_words_rev0_loop_spec(bb, pos + 1, w, 0, n_nan, Seq::empty())
        }
    }
}

/// Read non-canonical `NaN` bit patterns when `nodata == FloatNaN` and `!all_nans_canonical`.
pub(crate) fn read_nan_payloads_rev0(
    reader: &mut BitReader<'_>,
    dtype: Dtype,
    n_nan: usize,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        old(reader).wf(),
        dtype.is_float_spec(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(v) => {
                v@.len() == n_nan
                && decode_nan_payloads_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    dtype,
                    n_nan,
                ) == Some((v@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_nan_payloads_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    dtype,
                    n_nan,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_nan_payloads_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let ghost bb = bytes_bits(reader.data_spec());
    if n_nan == 0 {
        let out: Vec<u64> = Vec::new();
        proof { assert(out@ =~= Seq::empty()); }
        return Ok(out);
    }
    let w = dtype.bit_width();
    let all_eq = reader.read_bit()?;
    if all_eq {
        let p0 = reader.read_bits(w)?;
        let mut out: Vec<u64> = Vec::with_capacity(n_nan);
        let mut i: usize = 0;
        while i < n_nan
            invariant
                0 <= i <= n_nan,
                out@.len() == i,
                forall|k: int| 0 <= k < i ==> #[trigger] out@[k] == p0,
            decreases n_nan - i,
        {
            out.push(p0);
            i = i + 1;
        }
        proof { assert(out@ =~= Seq::new(n_nan as nat, |_i: int| p0)); }
        Ok(out)
    } else {
        let ghost p0 = old(reader).pos() as int;
        let mut out: Vec<u64> = Vec::with_capacity(n_nan);
        proof { assert(out@ =~= Seq::empty()); }
        let mut i: usize = 0;
        while i < n_nan
            invariant
                0 <= i <= n_nan,
                out@.len() == i,
                reader.wf(),
                reader.data_spec() == old(reader).data_spec(),
                bb == bytes_bits(old(reader).data_spec()),
                bb.len() == 8 * old(reader).data_spec().len(),
                p0 == old(reader).pos() as int,
                w == dtype.bit_width_spec(),
                16 <= w <= 64,
                decode_nan_payloads_rev0_spec(bb, p0, dtype, n_nan)
                    == read_n_words_rev0_loop_spec(bb, reader.pos() as int, w, i as nat, n_nan, out@),
            decreases n_nan - i,
        {
            proof { reveal(read_n_words_rev0_loop_spec); }
            let ghost pre_out = out@;
            let p = reader.read_bits(w)?;
            out.push(p);
            proof { assert(out@ =~= pre_out.push(p)); }
            i = i + 1;
        }
        proof { reveal(read_n_words_rev0_loop_spec); }
        Ok(out)
    }
}

pub open spec fn invert_int_gcd_scale_rev0_spec(
    q_vals: Seq<i64>,
    valid: Seq<bool>,
    base: i64,
    mult: u64,
    eff_width: u32,
) -> Seq<i64> {
    let base_u: u64 = base as u64;
    Seq::new(q_vals.len(), |i: int| {
        if valid[i] {
            let qu: u64 = q_vals[i] as u64;
            let prod: u64 = (((qu as int) * (mult as int)) % 0x1_0000_0000_0000_0000int) as u64;
            let sum: u64 = (((base_u as int) + (prod as int)) % 0x1_0000_0000_0000_0000int) as u64;
            sign_extend_spec(sum, eff_width)
        } else {
            0i64
        }
    })
}

/// Division-free & `i128`-free `IntMult` inverse `sign_extend(base + q * mult, eff_width)` in place.
pub(crate) fn invert_int_gcd_scale_rev0(
    q_vals: &mut Vec<i64>,
    valid: &[bool],
    base: i64,
    mult: u64,
    eff_width: u32,
)
    requires
        valid@.len() == old(q_vals)@.len(),
        1 <= eff_width <= 64,
    ensures
        final(q_vals)@.len() == old(q_vals)@.len(),
        final(q_vals)@ =~= invert_int_gcd_scale_rev0_spec(old(q_vals)@, valid@, base, mult, eff_width),
{
    let n = q_vals.len();
    let ghost orig = q_vals@;
    #[cfg_attr(verus_only, verifier::truncate)]
    let base_u = base as u64;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == orig.len(),
            q_vals@.len() == n,
            valid@.len() == n,
            base_u == base as u64,
            1 <= eff_width <= 64,
            forall|k: int| i <= k < n ==> q_vals@[k] == orig[k],
            forall|k: int| 0 <= k < i ==> #[trigger] q_vals@[k] == (if valid@[k] {
                let qu: u64 = orig[k] as u64;
                let prod: u64 = (((qu as int) * (mult as int)) % 0x1_0000_0000_0000_0000int) as u64;
                let sum: u64 = (((base_u as int) + (prod as int)) % 0x1_0000_0000_0000_0000int) as u64;
                sign_extend_spec(sum, eff_width)
            } else {
                0i64
            }),
        decreases n - i,
    {
        if valid[i] {
            #[cfg_attr(verus_only, verifier::truncate)]
            let qu = q_vals[i] as u64;
            let v_u = base_u.wrapping_add(qu.wrapping_mul(mult));
            q_vals.set(i, sign_extend(v_u, eff_width));
        } else {
            q_vals.set(i, 0i64);
        }
        i = i + 1;
    }
}

pub open spec fn channel_ref_idx_bits_rev0_spec(c: usize) -> u32 {
    if c <= 2 {
        0
    } else if c <= 3 {
        1
    } else if c <= 5 {
        2
    } else if c <= 9 {
        3
    } else if c <= 17 {
        4
    } else {
        5
    }
}

#[inline]
pub(crate) const fn channel_ref_idx_bits_rev0(c: usize) -> (nb: u32)
    requires
        c <= MAX_CHANNEL_SLICES_REV0,
    ensures
        nb == channel_ref_idx_bits_rev0_spec(c),
        nb <= 5,
{
    if c <= 2 {
        0
    } else if c <= 3 {
        1
    } else if c <= 5 {
        2
    } else if c <= 9 {
        3
    } else if c <= 17 {
        4
    } else {
        5
    }
}

pub open spec fn channel_refs_wf_rev0_spec(refs: Seq<(usize, i32)>, c_len: usize) -> bool {
    refs.len() == (if c_len > 0 { c_len - 1 } else { 0 })
        && forall|k: int|
            #![trigger refs[k]]
            0 <= k < refs.len() ==> (refs[k].0 < (k + 1) as usize && -1024 <= refs[k].1 <= 1024)
}

#[verifier::opaque]
pub open spec fn decode_channel_refs_loop_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    has_non_adj: bool,
    c: nat,
    c_len: usize,
    acc: Seq<(usize, i32)>,
) -> Option<(Seq<(usize, i32)>, int)>
    decreases (c_len as nat) - c,
{
    if c >= c_len as nat {
        Some((acc, pos))
    } else if pos < 0 || pos + 1 > bb.len() {
        None
    } else if bb[pos] == 0 {
        decode_channel_refs_loop_rev0_spec(
            bb,
            pos + 1,
            has_non_adj,
            c + 1,
            c_len,
            acc.push((((c - 1) as nat) as usize, 0i32)),
        )
    } else {
        match decode_signed_subexp_spec(bb, pos + 1, 4, 7) {
            None => None,
            Some((g64, p1)) => {
                if g64 < -1024 || g64 > 1024 {
                    None
                } else {
                    let g = g64 as i32;
                    let c_u = c as usize;
                    let rc_opt: Option<(usize, int)> = if has_non_adj && c_u >= 2 {
                        if p1 < 0 || p1 + 1 > bb.len() {
                            None
                        } else if bb[p1] != 0 {
                            Some(((c_u - 1) as usize, p1 + 1))
                        } else {
                            let nbits = channel_ref_idx_bits_rev0_spec(c_u);
                            if p1 + 1 + (nbits as int) > bb.len() {
                                None
                            } else {
                                let r: usize = if nbits > 0 {
                                    wbits(bb, p1 + 1, nbits as nat) as usize
                                } else {
                                    0usize
                                };
                                if r >= c_u - 1 {
                                    None
                                } else {
                                    Some((r, p1 + 1 + (nbits as int)))
                                }
                            }
                        }
                    } else {
                        Some(((c_u - 1) as usize, p1))
                    };
                    match rc_opt {
                        None => None,
                        Some((rc, p2)) => decode_channel_refs_loop_rev0_spec(
                            bb,
                            p2,
                            has_non_adj,
                            c + 1,
                            c_len,
                            acc.push((rc, g)),
                        ),
                    }
                }
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn decode_channel_refs_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    c_len: usize,
) -> Option<(Seq<(usize, i32)>, int)> {
    if c_len >= 3 {
        if pos < 0 || pos + 1 > bb.len() {
            None
        } else {
            decode_channel_refs_loop_rev0_spec(bb, pos + 1, bb[pos] != 0, 1, c_len, Seq::empty())
        }
    } else {
        decode_channel_refs_loop_rev0_spec(bb, pos, false, 1, c_len, Seq::empty())
    }
}

/// Read cross-band reference pairs `(ref_c, gain_q4)` for trailing channel axis `0..c_len`.
fn read_channel_refs_rev0(
    reader: &mut BitReader<'_>,
    c_len: usize,
) -> (res: Result<Vec<(usize, i32)>, LpcodecError>)
    requires
        old(reader).wf(),
        2 <= c_len <= MAX_CHANNEL_SLICES_REV0,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(refs) => {
                channel_refs_wf_rev0_spec(refs@, c_len)
                && decode_channel_refs_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    c_len,
                ) == Some((refs@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_channel_refs_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    c_len,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_channel_refs_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let ghost bb = bytes_bits(reader.data_spec());
    let ghost p0 = old(reader).pos() as int;
    let has_non_adj = if c_len >= 3 {
        reader.read_bit()?
    } else {
        false
    };
    let mut refs: Vec<(usize, i32)> = Vec::with_capacity(c_len - 1);
    proof { assert(refs@ =~= Seq::empty()); }
    let mut c: usize = 1;
    while c < c_len
        invariant
            1 <= c <= c_len,
            2 <= c_len <= MAX_CHANNEL_SLICES_REV0,
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            bb.len() == 8 * old(reader).data_spec().len(),
            p0 == old(reader).pos() as int,
            refs@.len() == c - 1,
            forall|k: int|
                #![trigger refs@[k]]
                0 <= k < refs@.len() ==> (refs@[k].0 < (k + 1) as usize && -1024 <= refs@[k].1 <= 1024),
            decode_channel_refs_rev0_spec(bb, p0, c_len)
                == decode_channel_refs_loop_rev0_spec(bb, reader.pos() as int, has_non_adj, c as nat, c_len, refs@),
        decreases c_len - c,
    {
        proof { reveal(decode_channel_refs_loop_rev0_spec); }
        let ghost pre_refs = refs@;
        let active = reader.read_bit()?;
        if !active {
            refs.push((c - 1, 0i32));
            proof { assert(refs@ =~= pre_refs.push(((c - 1) as usize, 0i32))); }
        } else {
            let g64 = read_signed_subexp(reader, 4, 7)?;
            if g64 < -1024 || g64 > 1024 {
                return Err(LpcodecError::InvalidHeader("channel gain out of range"));
            }
            let g = g64 as i32;
            let rc: usize = if has_non_adj && c >= 2 {
                if reader.read_bit()? {
                    c - 1
                } else {
                    let nbits = channel_ref_idx_bits_rev0(c);
                    let r = if nbits > 0 {
                        let ghost p_nb = reader.pos();
                        let rv = reader.read_bits(nbits)?;
                        proof {
                            lemma_bytes_bits(reader.data_spec());
                            lemma_wbits_bound(bb, p_nb as int, nbits as nat);
                            lemma_pow2_eq_u64_shift(nbits);
                            assert((1u64 << nbits) <= 32u64) by (bit_vector)
                                requires nbits <= 5;
                        }
                        rv as usize
                    } else {
                        0usize
                    };
                    if r >= c - 1 {
                        return Err(LpcodecError::InvalidHeader(
                            "non-canonical or out-of-range channel ref_c",
                        ));
                    }
                    r
                }
            } else {
                c - 1
            };
            refs.push((rc, g));
            proof { assert(refs@ =~= pre_refs.push((rc, g))); }
        }
        c = c + 1;
    }
    proof { reveal(decode_channel_refs_loop_rev0_spec); }
    Ok(refs)
}

pub enum Rev0BodyPassSpec {
    Identity,
    Homogeneous(Ar2Coefs),
    Channel(Seq<(usize, i32)>),
}

pub struct Rev0PassHeaderSpec {
    pub axis_len: usize,
    pub has_undiff: bool,
    pub use_delta: bool,
    pub body: Rev0BodyPassSpec,
    pub undiff_coefs: Ar2Coefs,
}

pub(crate) enum Rev0BodyPass {
    Identity,
    Homogeneous(Ar2Coefs),
    Channel(Vec<(usize, i32)>),
}

pub(crate) struct Rev0PassHeader {
    pub axis_len: usize,
    pub has_undiff: bool,
    pub use_delta: bool,
    pub body: Rev0BodyPass,
    pub undiff_coefs: Ar2Coefs,
}

impl Rev0BodyPass {
    pub(crate) open spec fn spec_view(&self) -> Rev0BodyPassSpec {
        match self {
            Rev0BodyPass::Identity => Rev0BodyPassSpec::Identity,
            Rev0BodyPass::Homogeneous(c) => Rev0BodyPassSpec::Homogeneous(*c),
            Rev0BodyPass::Channel(r) => Rev0BodyPassSpec::Channel(r@),
        }
    }
}

impl Rev0PassHeader {
    pub(crate) open spec fn spec_view(&self) -> Rev0PassHeaderSpec {
        Rev0PassHeaderSpec {
            axis_len: self.axis_len,
            has_undiff: self.has_undiff,
            use_delta: self.use_delta,
            body: self.body.spec_view(),
            undiff_coefs: self.undiff_coefs,
        }
    }

    pub(crate) open spec fn wf_spec(s: Rev0PassHeaderSpec) -> bool {
        s.undiff_coefs.is_valid_q4()
            && match s.body {
                Rev0BodyPassSpec::Identity => true,
                Rev0BodyPassSpec::Homogeneous(c) => c.is_valid_q4(),
                Rev0BodyPassSpec::Channel(r) => {
                    2 <= s.axis_len <= MAX_CHANNEL_SLICES_REV0
                        && channel_refs_wf_rev0_spec(r, s.axis_len)
                }
            }
    }
}

pub(crate) open spec fn rev0_headers_to_spec(
    headers: Seq<Rev0PassHeader>,
) -> Seq<Rev0PassHeaderSpec> {
    Seq::new(headers.len(), |i: int| headers[i].spec_view())
}

pub open spec fn decode_one_pass_header_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    eff_shape: Seq<usize>,
    p: usize,
    cur_u_valid: Option<Seq<bool>>,
    had_diff_before: bool,
) -> Option<(
    Rev0PassHeaderSpec,
    Option<Seq<bool>>,
    Option<LayerSpec>,
    Option<Seq<bool>>,
    int,
)> {
    let m = eff_shape.len();
    let axis_len = eff_shape[p as int];
    let tail_slice = eff_shape.subrange((p + 1) as int, m as int);
    let tail_prod = shape_prod_spec(tail_slice, tail_slice.len() as int);
    if tail_prod > usize::MAX as nat {
        None
    } else {
        let tail_len: usize = tail_prod as usize;
        if axis_len <= 1 {
            Some((
                Rev0PassHeaderSpec {
                    axis_len,
                    has_undiff: false,
                    use_delta: false,
                    body: Rev0BodyPassSpec::Identity,
                    undiff_coefs: Ar2Coefs { c1: 0, c2: 0 },
                },
                None,
                None,
                cur_u_valid,
                pos,
            ))
        } else {
            let can_channel =
                (p + 1 == m) && axis_len <= MAX_CHANNEL_SLICES_REV0 && had_diff_before;
            let ch_opt: Option<(bool, int)> = if can_channel {
                if pos < 0 || pos + 1 > bb.len() {
                    None
                } else {
                    Some((bb[pos] != 0, pos + 1))
                }
            } else {
                Some((false, pos))
            };
            match ch_opt {
                None => None,
                Some((is_ch, p1)) => {
                    let has_undiff = cur_u_valid.is_some();
                    let delta_opt: Option<(bool, int)> = if has_undiff {
                        if p1 < 0 || p1 + 1 > bb.len() {
                            None
                        } else {
                            Some((bb[p1] != 0, p1 + 1))
                        }
                    } else {
                        Some((false, p1))
                    };
                    match delta_opt {
                        None => None,
                        Some((use_delta, p2)) => {
                            let body_opt: Option<(Rev0BodyPassSpec, int)> = if had_diff_before {
                                if is_ch {
                                    match decode_channel_refs_rev0_spec(bb, p2, axis_len) {
                                        Some((refs, p3)) => {
                                            Some((Rev0BodyPassSpec::Channel(refs), p3))
                                        }
                                        None => None,
                                    }
                                } else {
                                    match decode_lossless_ar2_q4_spec(bb, p2) {
                                        Some((c, p3)) => {
                                            if c.c1 == 0 && c.c2 == 0 {
                                                Some((Rev0BodyPassSpec::Identity, p3))
                                            } else {
                                                Some((Rev0BodyPassSpec::Homogeneous(c), p3))
                                            }
                                        }
                                        None => None,
                                    }
                                }
                            } else {
                                Some((Rev0BodyPassSpec::Identity, p2))
                            };
                            match body_opt {
                                None => None,
                                Some((body, p3)) => {
                                    let uc_opt: Option<(Ar2Coefs, int)> = if has_undiff {
                                        decode_lossless_ar2_q4_spec(bb, p3)
                                    } else {
                                        Some((Ar2Coefs { c1: 0, c2: 0 }, p3))
                                    };
                                    match uc_opt {
                                        None => None,
                                        Some((undiff_coefs, p4)) => {
                                            let hdr = Rev0PassHeaderSpec {
                                                axis_len,
                                                has_undiff,
                                                use_delta,
                                                body,
                                                undiff_coefs,
                                            };
                                            match cur_u_valid {
                                                None => Some((hdr, None, None, None, p4)),
                                                Some(u_valid) => {
                                                    if (axis_len as nat) * (tail_len as nat)
                                                        > usize::MAX as nat
                                                    {
                                                        None
                                                    } else {
                                                        let cur_total: nat =
                                                            (axis_len as nat) * (tail_len as nat);
                                                        if u_valid.len() != cur_total {
                                                            None
                                                        } else if use_delta {
                                                            if tail_len == 0 {
                                                                None
                                                            } else {
                                                                let (next_valid, body_valid) =
                                                                    peel_validity_masks_spec(
                                                                        u_valid,
                                                                        axis_len as nat,
                                                                        tail_len as nat,
                                                                    );
                                                                let pushed = LayerSpec {
                                                                    start_axis: p,
                                                                    vals: Seq::new(
                                                                        cur_total,
                                                                        |_i: int| 0i64,
                                                                    ),
                                                                    valid: body_valid,
                                                                };
                                                                Some((
                                                                    hdr,
                                                                    Some(u_valid),
                                                                    Some(pushed),
                                                                    Some(next_valid),
                                                                    p4,
                                                                ))
                                                            }
                                                        } else {
                                                            let pushed = LayerSpec {
                                                                start_axis: p,
                                                                vals: Seq::new(
                                                                    cur_total,
                                                                    |_i: int| 0i64,
                                                                ),
                                                                valid: u_valid,
                                                            };
                                                            Some((
                                                                hdr,
                                                                None,
                                                                Some(pushed),
                                                                None,
                                                                p4,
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

#[verifier::opaque]
pub open spec fn decode_pass_headers_loop_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    eff_shape: Seq<usize>,
    cur_u_valid: Option<Seq<bool>>,
    headers_acc: Seq<Rev0PassHeaderSpec>,
    saved_acc: Seq<Option<Seq<bool>>>,
    layers_acc: Seq<LayerSpec>,
    p: int,
) -> Option<(
    Seq<Rev0PassHeaderSpec>,
    Seq<Option<Seq<bool>>>,
    Seq<LayerSpec>,
    Option<Seq<bool>>,
    int,
)>
    decreases eff_shape.len() - p,
{
    if p < 0 || p >= eff_shape.len() {
        Some((headers_acc, saved_acc, layers_acc, cur_u_valid, pos))
    } else {
        match decode_one_pass_header_rev0_spec(
            bb,
            pos,
            eff_shape,
            p as usize,
            cur_u_valid,
            layers_acc.len() > 0,
        ) {
            None => None,
            Some((hdr, saved_slot, pushed_opt, next_u_valid, p_next)) => {
                let next_layers = match pushed_opt {
                    Some(l) => layers_acc.push(l),
                    None => layers_acc,
                };
                decode_pass_headers_loop_rev0_spec(
                    bb,
                    p_next,
                    eff_shape,
                    next_u_valid,
                    headers_acc.push(hdr),
                    saved_acc.push(saved_slot),
                    next_layers,
                    p + 1,
                )
            }
        }
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(60))]
fn read_one_pass_header_rev0_exec(
    reader: &mut BitReader<'_>,
    eff_shape: &[usize],
    p: usize,
    cur_undiff_valid: &mut Option<Vec<bool>>,
    headers: &mut Vec<Rev0PassHeader>,
    saved_undiff_valids: &mut Vec<Option<Vec<bool>>>,
    diff_layers: &mut Vec<Layer>,
) -> (res: Result<(), LpcodecError>)
    requires
        old(reader).wf(),
        p < eff_shape@.len(),
        old(headers)@.len() == p,
        old(saved_undiff_valids)@.len() == p,
        forall|k: int| #![trigger old(diff_layers)@[k]] 0 <= k < old(diff_layers)@.len() ==> (
            old(diff_layers)@[k].vals@.len() == old(diff_layers)@[k].valid@.len()
            && old(diff_layers)@[k].vals@ =~= Seq::new(old(diff_layers)@[k].valid@.len(), |_i: int| 0i64)
            && old(diff_layers)@[k].start_axis < eff_shape@.len()
        ),
        forall|k: int| #![trigger old(headers)@[k]] 0 <= k < old(headers)@.len() ==>
            Rev0PassHeader::wf_spec(old(headers)@[k].spec_view()),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(()) => {
                final(headers)@.len() == p + 1
                && final(saved_undiff_valids)@.len() == p + 1
                && (forall|k: int| #![trigger final(diff_layers)@[k]] 0 <= k < final(diff_layers)@.len() ==> (
                    final(diff_layers)@[k].vals@.len() == final(diff_layers)@[k].valid@.len()
                    && final(diff_layers)@[k].vals@ =~= Seq::new(final(diff_layers)@[k].valid@.len(), |_i: int| 0i64)
                    && final(diff_layers)@[k].start_axis < eff_shape@.len()
                ))
                && (forall|k: int| #![trigger final(headers)@[k]] 0 <= k < final(headers)@.len() ==>
                    Rev0PassHeader::wf_spec(final(headers)@[k].spec_view()))
                && match decode_one_pass_header_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    eff_shape@,
                    p,
                    opt_vec_bool_to_spec(*old(cur_undiff_valid)),
                    old(diff_layers)@.len() > 0,
                ) {
                    Some((hdr, sv_slot, pushed_opt, next_uv, p_end)) => {
                        final(reader).pos() as int == p_end
                        && opt_vec_bool_to_spec(*final(cur_undiff_valid)) == next_uv
                        && rev0_headers_to_spec(final(headers)@) =~= rev0_headers_to_spec(old(headers)@).push(hdr)
                        && saved_valids_to_spec(final(saved_undiff_valids)@)
                            =~= saved_valids_to_spec(old(saved_undiff_valids)@).push(sv_slot)
                        && layers_to_spec(final(diff_layers)@) =~= match pushed_opt {
                            Some(l) => layers_to_spec(old(diff_layers)@).push(l),
                            None => layers_to_spec(old(diff_layers)@),
                        }
                    }
                    None => false,
                }
            }
            Err(_) => {
                decode_one_pass_header_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    eff_shape@,
                    p,
                    opt_vec_bool_to_spec(*old(cur_undiff_valid)),
                    old(diff_layers)@.len() > 0,
                ).is_none()
            }
        },
{
    proof { lemma_bytes_bits(reader.data_spec()); }
    let m = eff_shape.len();
    let axis_len = eff_shape[p];
    let tail_len = checked_shape_product_rev0(&eff_shape[p + 1..])?;
    if axis_len <= 1 {
        saved_undiff_valids.push(None);
        headers.push(Rev0PassHeader {
            axis_len,
            has_undiff: false,
            use_delta: false,
            body: Rev0BodyPass::Identity,
            undiff_coefs: Ar2Coefs { c1: 0, c2: 0 },
        });
        return Ok(());
    }

    let had_diff_before = diff_layers.len() > 0;
    let can_channel = p + 1 == m && axis_len <= MAX_CHANNEL_SLICES_REV0 && had_diff_before;
    let is_ch = if can_channel { reader.read_bit()? } else { false };
    let has_undiff = cur_undiff_valid.is_some();
    let use_delta = if has_undiff { reader.read_bit()? } else { false };

    let body = if had_diff_before {
        if is_ch {
            let refs = read_channel_refs_rev0(reader, axis_len)?;
            Rev0BodyPass::Channel(refs)
        } else {
            let c = read_lossless_ar2_q4(reader)?;
            if c.c1 == 0 && c.c2 == 0 {
                Rev0BodyPass::Identity
            } else {
                Rev0BodyPass::Homogeneous(c)
            }
        }
    } else {
        Rev0BodyPass::Identity
    };

    let undiff_coefs = if has_undiff {
        read_lossless_ar2_q4(reader)?
    } else {
        Ar2Coefs { c1: 0, c2: 0 }
    };

    if let Some(u_valid) = cur_undiff_valid.take() {
        let cur_total = match axis_len.checked_mul(tail_len) {
            Some(v) => v,
            None => {
                proof {
                    assert((axis_len as nat) * (tail_len as nat) > usize::MAX as nat) by (nonlinear_arith)
                        requires axis_len.checked_mul(tail_len).is_none();
                }
                return Err(LpcodecError::InvalidHeader("cascade axis*tail overflow"));
            }
        };
        if u_valid.len() != cur_total {
            return Err(LpcodecError::InvalidHeader("cascade undiff valid length mismatch"));
        }
        if use_delta {
            if tail_len == 0 {
                return Err(LpcodecError::InvalidHeader("cascade zero tail_len"));
            }
            proof {
                assert(axis_len <= usize::MAX / tail_len) by (nonlinear_arith)
                    requires tail_len >= 1, (axis_len as nat) * (tail_len as nat) <= usize::MAX as nat;
                lemma_peel_validity_masks_len(u_valid@, axis_len as nat, tail_len as nat);
            }
            let (next_valid, body_valid) = derive_peel_masks(u_valid.as_slice(), axis_len, tail_len);
            saved_undiff_valids.push(Some(u_valid));
            diff_layers.push(Layer {
                start_axis: p,
                vals: make_i64_zeros(cur_total),
                valid: body_valid,
            });
            *cur_undiff_valid = Some(next_valid);
        } else {
            saved_undiff_valids.push(None);
            diff_layers.push(Layer {
                start_axis: p,
                vals: make_i64_zeros(cur_total),
                valid: u_valid,
            });
            *cur_undiff_valid = None;
        }
    } else {
        saved_undiff_valids.push(None);
    }

    headers.push(Rev0PassHeader {
        axis_len,
        has_undiff,
        use_delta,
        body,
        undiff_coefs,
    });
    Ok(())
}

pub open spec fn decode_corner_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    cur_u_valid: Option<Seq<bool>>,
    m: usize,
    eff_width: u32,
    skip_zero_corner_anchor: bool,
) -> Option<(Option<LayerSpec>, int)> {
    match cur_u_valid {
        None => Some((None, pos)),
        Some(u_valid) => {
            let zeros = Seq::new(u_valid.len(), |_i: int| 0i64);
            if u_valid.len() > 0 && u_valid[0] && !skip_zero_corner_anchor {
                if pos < 0 || pos + (eff_width as int) > bb.len() {
                    None
                } else {
                    let raw = wbits(bb, pos, eff_width as nat) as u64;
                    let v0 = sign_extend_spec(raw, eff_width);
                    Some((
                        Some(LayerSpec {
                            start_axis: m,
                            vals: zeros.update(0, v0),
                            valid: u_valid,
                        }),
                        pos + (eff_width as int),
                    ))
                }
            } else {
                Some((
                    Some(LayerSpec {
                        start_axis: m,
                        vals: zeros,
                        valid: u_valid,
                    }),
                    pos,
                ))
            }
        }
    }
}

pub open spec fn map_ar2_rev0_inv_layers_spec(
    layers: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    p: int,
    coefs: Ar2Coefs,
    eff_width: u32,
    short_gap_kalman: bool,
) -> Seq<LayerSpec> {
    Seq::new(layers.len(), |j: int| LayerSpec {
        start_axis: layers[j].start_axis,
        vals: ar2_rev0_layer_exec_inverse_spec(
            layers[j].vals,
            layers[j].valid,
            eff_shape,
            p,
            coefs,
            eff_width,
            short_gap_kalman,
        ),
        valid: layers[j].valid,
    })
}

pub open spec fn map_channel_refs_inv_layers_spec(
    layers: Seq<LayerSpec>,
    axis_len: nat,
    refs: Seq<(usize, i32)>,
    eff_width: u32,
) -> Seq<LayerSpec> {
    Seq::new(layers.len(), |j: int| LayerSpec {
        start_axis: layers[j].start_axis,
        vals: channel_refs_layer_inverse_spec(
            layers[j].vals,
            layers[j].valid,
            axis_len,
            refs,
            eff_width,
        ),
        valid: layers[j].valid,
    })
}

pub open spec fn invert_one_pass_rev0_spec(
    hdr: Rev0PassHeaderSpec,
    saved_valid_slot: Option<Seq<bool>>,
    undiff: Option<LayerSpec>,
    diff_layers: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    p_inv: usize,
    eff_width: u32,
    short_gap_kalman: bool,
) -> Option<(Option<LayerSpec>, Seq<LayerSpec>)> {
    let tail_slice = eff_shape.subrange((p_inv + 1) as int, eff_shape.len() as int);
    let tail_prod = shape_prod_spec(tail_slice, tail_slice.len() as int);
    if tail_prod > usize::MAX as nat {
        None
    } else {
        let tail_len: usize = tail_prod as usize;
        if hdr.axis_len <= 1 {
            let next_u = match undiff {
                Some(u) => Some(LayerSpec {
                    start_axis: p_inv,
                    vals: u.vals,
                    valid: u.valid,
                }),
                None => None,
            };
            Some((next_u, diff_layers))
        } else {
            let step_u_opt: Option<(Option<LayerSpec>, Seq<LayerSpec>)> = if hdr.has_undiff {
                if diff_layers.len() == 0 {
                    None
                } else {
                    let body_p = diff_layers[diff_layers.len() - 1];
                    let rem_layers = diff_layers.subrange(0, (diff_layers.len() - 1) as int);
                    if hdr.use_delta {
                        match (undiff, saved_valid_slot) {
                            (Some(next_u), Some(prev_valid)) => {
                                if tail_len == 0
                                    || (hdr.axis_len as nat) * (tail_len as nat) > usize::MAX as nat
                                {
                                    None
                                } else {
                                    let body_len: nat = (hdr.axis_len as nat) * (tail_len as nat);
                                    if next_u.vals.len() != tail_len
                                        || next_u.valid.len() != tail_len
                                        || body_p.vals.len() != body_len
                                        || prev_valid.len() != body_len
                                    {
                                        None
                                    } else {
                                        let rec_vals = peel_rev0_layer_inverse_spec(
                                            next_u.vals,
                                            next_u.valid,
                                            body_p.vals,
                                            prev_valid,
                                            hdr.axis_len as nat,
                                            tail_len as nat,
                                            hdr.undiff_coefs,
                                            eff_width,
                                            short_gap_kalman,
                                        );
                                        Some((
                                            Some(LayerSpec {
                                                start_axis: p_inv,
                                                vals: rec_vals,
                                                valid: prev_valid,
                                            }),
                                            rem_layers,
                                        ))
                                    }
                                }
                            }
                            _ => None,
                        }
                    } else {
                        let rec_vals = ar2_rev0_layer_exec_inverse_spec(
                            body_p.vals,
                            body_p.valid,
                            eff_shape,
                            p_inv as int,
                            hdr.undiff_coefs,
                            eff_width,
                            short_gap_kalman,
                        );
                        Some((
                            Some(LayerSpec {
                                start_axis: body_p.start_axis,
                                vals: rec_vals,
                                valid: body_p.valid,
                            }),
                            rem_layers,
                        ))
                    }
                }
            } else {
                Some((undiff, diff_layers))
            };
            match step_u_opt {
                None => None,
                Some((u_out, rem_layers)) => {
                    let d_out = match hdr.body {
                        Rev0BodyPassSpec::Identity => rem_layers,
                        Rev0BodyPassSpec::Homogeneous(c) => map_ar2_rev0_inv_layers_spec(
                            rem_layers,
                            eff_shape,
                            p_inv as int,
                            c,
                            eff_width,
                            short_gap_kalman,
                        ),
                        Rev0BodyPassSpec::Channel(refs) => map_channel_refs_inv_layers_spec(
                            rem_layers,
                            hdr.axis_len as nat,
                            refs,
                            eff_width,
                        ),
                    };
                    Some((u_out, d_out))
                }
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn invert_cascade_from_rev0_spec(
    headers: Seq<Rev0PassHeaderSpec>,
    saved_valids: Seq<Option<Seq<bool>>>,
    undiff: Option<LayerSpec>,
    diff_layers: Seq<LayerSpec>,
    eff_shape: Seq<usize>,
    eff_width: u32,
    short_gap_kalman: bool,
    p_top: int,
) -> Option<(Option<LayerSpec>, Seq<LayerSpec>)>
    decreases p_top,
{
    if p_top <= 0 {
        Some((undiff, diff_layers))
    } else {
        let p = (p_top - 1) as usize;
        match invert_one_pass_rev0_spec(
            headers[p_top - 1],
            saved_valids[p_top - 1],
            undiff,
            diff_layers,
            eff_shape,
            p,
            eff_width,
            short_gap_kalman,
        ) {
            Some((u_prev, d_prev)) => invert_cascade_from_rev0_spec(
                headers,
                saved_valids,
                u_prev,
                d_prev,
                eff_shape,
                eff_width,
                short_gap_kalman,
                p_top - 1,
            ),
            None => None,
        }
    }
}

fn map_ar2_rev0_inv_layers_exec(
    diff_layers: Vec<Layer>,
    eff_shape: &[usize],
    p_inv: usize,
    coef: Ar2Coefs,
    eff_width: u32,
    short_gap_kalman: bool,
) -> (updated: Vec<Layer>)
    requires
        p_inv < eff_shape@.len(),
        1 <= eff_width <= 64,
        coef.is_valid_q4(),
        forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==>
            diff_layers@[k].vals@.len() == diff_layers@[k].valid@.len(),
    ensures
        forall|k: int| #![trigger updated@[k]] 0 <= k < updated@.len() ==>
            updated@[k].vals@.len() == updated@[k].valid@.len(),
        layers_to_spec(updated@)
            =~= map_ar2_rev0_inv_layers_spec(
                layers_to_spec(diff_layers@),
                eff_shape@,
                p_inv as int,
                coef,
                eff_width,
                short_gap_kalman,
            ),
{
    let ghost orig_specs = layers_to_spec(diff_layers@);
    let n_l = diff_layers.len();
    let mut rev = reverse_layers(diff_layers);
    let mut updated: Vec<Layer> = Vec::with_capacity(n_l);
    while rev.len() > 0
        invariant
            p_inv < eff_shape@.len(),
            1 <= eff_width <= 64,
            coef.is_valid_q4(),
            n_l == orig_specs.len(),
            updated@.len() + rev@.len() == n_l,
            forall|k: int| #![trigger rev@[k]] 0 <= k < rev@.len() ==> (
                rev@[k].vals@.len() == rev@[k].valid@.len()
                && rev@[k].spec_view() == orig_specs[n_l - 1 - k]
            ),
            forall|k: int| #![trigger updated@[k]] 0 <= k < updated@.len() ==> (
                updated@[k].vals@.len() == updated@[k].valid@.len()
                && updated@[k].spec_view()
                    == map_ar2_rev0_inv_layers_spec(
                        orig_specs,
                        eff_shape@,
                        p_inv as int,
                        coef,
                        eff_width,
                        short_gap_kalman,
                    )[k]
            ),
        decreases rev@.len(),
    {
        if let Some(mut layer_tmp) = rev.pop() {
            let ghost idx = updated@.len() as int;
            proof {
                assert(layer_tmp.spec_view() == orig_specs[idx]);
                lemma_ar2_rev0_exec_inverse_len(
                    layer_tmp.vals@,
                    layer_tmp.valid@,
                    eff_shape@,
                    p_inv as int,
                    coef,
                    eff_width,
                    short_gap_kalman,
                );
            }
            apply_ar2_rev0_inverse_layer(
                &mut layer_tmp,
                eff_shape,
                p_inv,
                coef,
                eff_width,
                short_gap_kalman,
            );
            updated.push(layer_tmp);
        }
    }
    updated
}

fn map_channel_refs_inv_layers_exec(
    diff_layers: Vec<Layer>,
    axis_len: usize,
    refs: &[(usize, i32)],
    eff_width: u32,
) -> (updated: Vec<Layer>)
    requires
        axis_len >= 2,
        refs@.len() == axis_len - 1,
        forall|gi: int| #![trigger refs@[gi]] 0 <= gi < refs@.len() ==> -1024 <= refs@[gi].1 <= 1024,
        1 <= eff_width <= 64,
        forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==>
            diff_layers@[k].vals@.len() == diff_layers@[k].valid@.len(),
    ensures
        forall|k: int| #![trigger updated@[k]] 0 <= k < updated@.len() ==>
            updated@[k].vals@.len() == updated@[k].valid@.len(),
        layers_to_spec(updated@)
            =~= map_channel_refs_inv_layers_spec(
                layers_to_spec(diff_layers@),
                axis_len as nat,
                refs@,
                eff_width,
            ),
{
    let ghost orig_specs = layers_to_spec(diff_layers@);
    let n_l = diff_layers.len();
    let mut rev = reverse_layers(diff_layers);
    let mut updated: Vec<Layer> = Vec::with_capacity(n_l);
    while rev.len() > 0
        invariant
            axis_len >= 2,
            refs@.len() == axis_len - 1,
            forall|gi: int| #![trigger refs@[gi]] 0 <= gi < refs@.len() ==> -1024 <= refs@[gi].1 <= 1024,
            1 <= eff_width <= 64,
            n_l == orig_specs.len(),
            updated@.len() + rev@.len() == n_l,
            forall|k: int| #![trigger rev@[k]] 0 <= k < rev@.len() ==> (
                rev@[k].vals@.len() == rev@[k].valid@.len()
                && rev@[k].spec_view() == orig_specs[n_l - 1 - k]
            ),
            forall|k: int| #![trigger updated@[k]] 0 <= k < updated@.len() ==> (
                updated@[k].vals@.len() == updated@[k].valid@.len()
                && updated@[k].spec_view()
                    == map_channel_refs_inv_layers_spec(orig_specs, axis_len as nat, refs@, eff_width)[k]
            ),
        decreases rev@.len(),
    {
        if let Some(mut layer_tmp) = rev.pop() {
            let ghost idx = updated@.len() as int;
            proof {
                assert(layer_tmp.spec_view() == orig_specs[idx]);
                lemma_channel_refs_inverse_len(
                    layer_tmp.vals@,
                    layer_tmp.valid@,
                    axis_len as nat,
                    refs@,
                    eff_width,
                );
            }
            apply_channel_refs_inverse_layer(&mut layer_tmp, axis_len, refs, eff_width);
            updated.push(layer_tmp);
        }
    }
    updated
}

fn invert_one_pass_rev0_exec(
    hdr: &Rev0PassHeader,
    saved_valid_slot: Option<Vec<bool>>,
    undiff: Option<Layer>,
    mut diff_layers: Vec<Layer>,
    eff_shape: &[usize],
    p_inv: usize,
    eff_width: u32,
    short_gap_kalman: bool,
) -> (res: Result<(Option<Layer>, Vec<Layer>), LpcodecError>)
    requires
        p_inv < eff_shape@.len(),
        1 <= eff_width <= 64,
        Rev0PassHeader::wf_spec(hdr.spec_view()),
        match undiff {
            Some(ref u) => u.vals@.len() == u.valid@.len(),
            None => true,
        },
        forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==>
            diff_layers@[k].vals@.len() == diff_layers@[k].valid@.len(),
    ensures
        match res {
            Ok((u_out, d_out)) => {
                (match u_out {
                    Some(ref u) => u.vals@.len() == u.valid@.len(),
                    None => true,
                })
                && (forall|k: int| #![trigger d_out@[k]] 0 <= k < d_out@.len() ==>
                    d_out@[k].vals@.len() == d_out@[k].valid@.len())
                && invert_one_pass_rev0_spec(
                    hdr.spec_view(),
                    opt_vec_bool_to_spec(saved_valid_slot),
                    opt_layer_to_spec(undiff),
                    layers_to_spec(diff_layers@),
                    eff_shape@,
                    p_inv,
                    eff_width,
                    short_gap_kalman,
                ) == Some((opt_layer_to_spec(u_out), layers_to_spec(d_out@)))
            }
            Err(_) => {
                invert_one_pass_rev0_spec(
                    hdr.spec_view(),
                    opt_vec_bool_to_spec(saved_valid_slot),
                    opt_layer_to_spec(undiff),
                    layers_to_spec(diff_layers@),
                    eff_shape@,
                    p_inv,
                    eff_width,
                    short_gap_kalman,
                ).is_none()
            }
        },
{
    let m = eff_shape.len();
    assert(p_inv < m);
    let tail_len = checked_shape_product_rev0(&eff_shape[p_inv + 1..])?;
    if hdr.axis_len <= 1 {
        let next_u = match undiff {
            Some(mut u) => {
                u.start_axis = p_inv;
                Some(u)
            }
            None => None,
        };
        return Ok((next_u, diff_layers));
    }

    let ghost init_layers_spec = layers_to_spec(diff_layers@);
    let u_out: Option<Layer> = if hdr.has_undiff {
        let body_p = match diff_layers.pop() {
            Some(b) => b,
            None => return Err(LpcodecError::InvalidHeader("missing layer during decode")),
        };
        proof {
            assert(body_p.spec_view() == init_layers_spec[init_layers_spec.len() - 1]);
            assert(layers_to_spec(diff_layers@) =~= init_layers_spec.subrange(0, (init_layers_spec.len() - 1) as int));
        }
        if hdr.use_delta {
            match (undiff, saved_valid_slot) {
                (Some(next_u), Some(prev_valid)) => {
                    if tail_len == 0 || hdr.axis_len > usize::MAX / tail_len {
                        proof {
                            if tail_len > 0 && hdr.axis_len > usize::MAX / tail_len {
                                assert((hdr.axis_len as nat) * (tail_len as nat) > usize::MAX as nat)
                                    by (nonlinear_arith)
                                    requires tail_len >= 1, hdr.axis_len > usize::MAX / tail_len;
                            }
                        }
                        return Err(LpcodecError::InvalidHeader("peel size overflow"));
                    }
                    proof {
                        assert((hdr.axis_len as nat) * (tail_len as nat) <= usize::MAX as nat)
                            by (nonlinear_arith)
                            requires tail_len >= 1, hdr.axis_len <= usize::MAX / tail_len;
                    }
                    let body_len = hdr.axis_len * tail_len;
                    if next_u.vals.len() != tail_len
                        || next_u.valid.len() != tail_len
                        || body_p.vals.len() != body_len
                        || prev_valid.len() != body_len
                    {
                        return Err(LpcodecError::InvalidHeader("peel dimension mismatch"));
                    }
                    proof {
                        lemma_peel_rev0_inverse_len(
                            next_u.vals@,
                            next_u.valid@,
                            body_p.vals@,
                            prev_valid@,
                            hdr.axis_len as nat,
                            tail_len as nat,
                            hdr.undiff_coefs,
                            eff_width,
                            short_gap_kalman,
                        );
                    }
                    Some(peel_rev0_undiff_inverse(
                        &next_u,
                        body_p,
                        prev_valid,
                        p_inv,
                        hdr.axis_len,
                        tail_len,
                        hdr.undiff_coefs,
                        eff_width,
                        short_gap_kalman,
                    ))
                }
                _ => return Err(LpcodecError::InvalidHeader("missing undiff or saved valid mask")),
            }
        } else {
            let mut u = body_p;
            proof {
                lemma_ar2_rev0_exec_inverse_len(
                    u.vals@,
                    u.valid@,
                    eff_shape@,
                    p_inv as int,
                    hdr.undiff_coefs,
                    eff_width,
                    short_gap_kalman,
                );
            }
            apply_ar2_rev0_inverse_layer(
                &mut u,
                eff_shape,
                p_inv,
                hdr.undiff_coefs,
                eff_width,
                short_gap_kalman,
            );
            Some(u)
        }
    } else {
        undiff
    };

    let d_out = match &hdr.body {
        Rev0BodyPass::Identity => diff_layers,
        Rev0BodyPass::Homogeneous(c) => map_ar2_rev0_inv_layers_exec(
            diff_layers,
            eff_shape,
            p_inv,
            *c,
            eff_width,
            short_gap_kalman,
        ),
        Rev0BodyPass::Channel(refs) => map_channel_refs_inv_layers_exec(
            diff_layers,
            hdr.axis_len,
            refs.as_slice(),
            eff_width,
        ),
    };
    Ok((u_out, d_out))
}

#[verifier::opaque]
pub open spec fn decode_lp_cascade_rev0_spec(
    bb: Seq<nat>,
    pos: int,
    eff_shape: Seq<usize>,
    init_valid: Seq<bool>,
    eff_width: u32,
    short_gap_kalman: bool,
    skip_zero_corner_anchor: bool,
) -> Option<(Seq<i64>, int)> {
    let n_prod = shape_prod_spec(eff_shape, eff_shape.len() as int);
    if n_prod > usize::MAX as nat || (n_prod as usize) != init_valid.len() {
        None
    } else if init_valid.len() == 0 {
        Some((Seq::empty(), pos))
    } else {
        let m = eff_shape.len();
        let k_hdr_bits = k_header_bits_spec(eff_width, 0);
        match decode_pass_headers_loop_rev0_spec(
            bb,
            pos,
            eff_shape,
            Some(init_valid),
            Seq::empty(),
            Seq::empty(),
            Seq::empty(),
            0,
        ) {
            None => None,
            Some((headers, saved_valids, empty_layers, cur_uv, p1)) => {
                match decode_corner_rev0_spec(
                    bb,
                    p1,
                    cur_uv,
                    m as usize,
                    eff_width,
                    skip_zero_corner_anchor,
                ) {
                    None => None,
                    Some((undiff0, p2)) => {
                        match decode_layers_loop_spec(
                            bb,
                            p2,
                            reverse_layer_specs(empty_layers),
                            Seq::empty(),
                            eff_shape,
                            eff_width,
                            k_hdr_bits,
                        ) {
                            None => None,
                            Some((decoded_layers, p3)) => {
                                match invert_cascade_from_rev0_spec(
                                    headers,
                                    saved_valids,
                                    undiff0,
                                    decoded_layers,
                                    eff_shape,
                                    eff_width,
                                    short_gap_kalman,
                                    m as int,
                                ) {
                                    Some((Some(u_final), rem_d)) => {
                                        if rem_d.len() == 0 && u_final.vals.len() == init_valid.len() {
                                            Some((u_final.vals, p3))
                                        } else {
                                            None
                                        }
                                    }
                                    _ => None,
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::type_complexity)]
fn read_pass_headers_rev0_exec(
    reader: &mut BitReader<'_>,
    eff_shape: &[usize],
    init_valid: Vec<bool>,
) -> (res: Result<
    (
        Vec<Rev0PassHeader>,
        Vec<Option<Vec<bool>>>,
        Vec<Layer>,
        Option<Vec<bool>>,
    ),
    LpcodecError,
>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok((headers, saved_valids, diff_layers, cur_uv)) => {
                headers@.len() == eff_shape@.len()
                && saved_valids@.len() == eff_shape@.len()
                && (forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==> (
                    diff_layers@[k].vals@.len() == diff_layers@[k].valid@.len()
                    && diff_layers@[k].vals@ =~= Seq::new(diff_layers@[k].valid@.len(), |_i: int| 0i64)
                    && diff_layers@[k].start_axis < eff_shape@.len()
                ))
                && (forall|k: int| #![trigger headers@[k]] 0 <= k < headers@.len() ==>
                    Rev0PassHeader::wf_spec(headers@[k].spec_view()))
                && decode_pass_headers_loop_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    eff_shape@,
                    Some(init_valid@),
                    Seq::empty(),
                    Seq::empty(),
                    Seq::empty(),
                    0,
                ) == Some((
                    rev0_headers_to_spec(headers@),
                    saved_valids_to_spec(saved_valids@),
                    layers_to_spec(diff_layers@),
                    opt_vec_bool_to_spec(cur_uv),
                    final(reader).pos() as int,
                ))
            }
            Err(_) => {
                decode_pass_headers_loop_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    eff_shape@,
                    Some(init_valid@),
                    Seq::empty(),
                    Seq::empty(),
                    Seq::empty(),
                    0,
                ).is_none()
            }
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    let ghost p0 = reader.pos() as int;
    let ghost init_valid_spec = init_valid@;
    let m = eff_shape.len();
    let mut headers: Vec<Rev0PassHeader> = Vec::with_capacity(m);
    let mut saved_undiff_valids: Vec<Option<Vec<bool>>> = Vec::with_capacity(m);
    let mut diff_layers: Vec<Layer> = Vec::new();
    let mut cur_undiff_valid: Option<Vec<bool>> = Some(init_valid);
    proof {
        assert(rev0_headers_to_spec(headers@) =~= Seq::empty());
        assert(saved_valids_to_spec(saved_undiff_valids@) =~= Seq::empty());
        assert(layers_to_spec(diff_layers@) =~= Seq::empty());
    }

    let mut p: usize = 0;
    while p < m
        invariant
            0 <= p <= m,
            m == eff_shape@.len(),
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            p0 == old(reader).pos() as int,
            init_valid_spec == init_valid@,
            headers@.len() == p,
            saved_undiff_valids@.len() == p,
            forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==> (
                diff_layers@[k].vals@.len() == diff_layers@[k].valid@.len()
                && diff_layers@[k].vals@ =~= Seq::new(diff_layers@[k].valid@.len(), |_i: int| 0i64)
                && diff_layers@[k].start_axis < m
            ),
            forall|k: int| #![trigger headers@[k]] 0 <= k < headers@.len() ==>
                Rev0PassHeader::wf_spec(headers@[k].spec_view()),
            decode_pass_headers_loop_rev0_spec(
                bb, p0, eff_shape@, Some(init_valid_spec), Seq::empty(), Seq::empty(), Seq::empty(), 0,
            ) == decode_pass_headers_loop_rev0_spec(
                bb,
                reader.pos() as int,
                eff_shape@,
                opt_vec_bool_to_spec(cur_undiff_valid),
                rev0_headers_to_spec(headers@),
                saved_valids_to_spec(saved_undiff_valids@),
                layers_to_spec(diff_layers@),
                p as int,
            ),
        decreases m - p,
    {
        proof { reveal(decode_pass_headers_loop_rev0_spec); }
        read_one_pass_header_rev0_exec(
            reader,
            eff_shape,
            p,
            &mut cur_undiff_valid,
            &mut headers,
            &mut saved_undiff_valids,
            &mut diff_layers,
        )?;
        p = p + 1;
    }
    proof { reveal(decode_pass_headers_loop_rev0_spec); }
    Ok((headers, saved_undiff_valids, diff_layers, cur_undiff_valid))
}

fn read_cascade_layers_rev0_exec(
    reader: &mut BitReader<'_>,
    diff_layers: Vec<Layer>,
    eff_shape: &[usize],
    eff_width: u32,
    k_hdr_bits: u32,
) -> (res: Result<Vec<Layer>, LpcodecError>)
    requires
        old(reader).wf(),
        1 <= eff_width <= 64,
        k_hdr_bits <= 6,
        forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==> (
            diff_layers@[k].vals@.len() == diff_layers@[k].valid@.len()
            && diff_layers@[k].vals@ =~= Seq::new(diff_layers@[k].valid@.len(), |_i: int| 0i64)
            && diff_layers@[k].start_axis < eff_shape@.len()
        ),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(decoded_layers) => {
                (forall|k: int| #![trigger decoded_layers@[k]] 0 <= k < decoded_layers@.len() ==>
                    decoded_layers@[k].vals@.len() == decoded_layers@[k].valid@.len())
                && decode_layers_loop_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    reverse_layer_specs(layers_to_spec(diff_layers@)),
                    Seq::empty(),
                    eff_shape@,
                    eff_width,
                    k_hdr_bits,
                ) == Some((layers_to_spec(decoded_layers@), final(reader).pos() as int))
            }
            Err(_) => {
                decode_layers_loop_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    reverse_layer_specs(layers_to_spec(diff_layers@)),
                    Seq::empty(),
                    eff_shape@,
                    eff_width,
                    k_hdr_bits,
                ).is_none()
            }
        },
{
    let ghost bb = bytes_bits(reader.data_spec());
    let ghost p0 = reader.pos() as int;
    let ghost init_layers_spec = layers_to_spec(diff_layers@);
    let m = eff_shape.len();
    let mut pending_layers = reverse_layers(diff_layers);
    let mut decoded_layers: Vec<Layer> = Vec::with_capacity(pending_layers.len());
    proof {
        assert(layers_to_spec(pending_layers@) =~= reverse_layer_specs(init_layers_spec));
        assert(layers_to_spec(decoded_layers@) =~= Seq::empty());
    }
    while pending_layers.len() > 0
        invariant
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            p0 == old(reader).pos() as int,
            init_layers_spec == layers_to_spec(diff_layers@),
            1 <= eff_width <= 64,
            k_hdr_bits <= 6,
            eff_shape@.len() == m,
            forall|k: int| #![trigger pending_layers@[k]] 0 <= k < pending_layers@.len() ==> (
                pending_layers@[k].vals@.len() == pending_layers@[k].valid@.len()
                && pending_layers@[k].vals@ =~= Seq::new(pending_layers@[k].valid@.len(), |_i: int| 0i64)
                && pending_layers@[k].start_axis < m
            ),
            forall|k: int| #![trigger decoded_layers@[k]] 0 <= k < decoded_layers@.len() ==>
                decoded_layers@[k].vals@.len() == decoded_layers@[k].valid@.len(),
            decode_layers_loop_spec(
                bb, p0, reverse_layer_specs(init_layers_spec), Seq::empty(), eff_shape@, eff_width, k_hdr_bits,
            ) == decode_layers_loop_spec(
                bb,
                reader.pos() as int,
                layers_to_spec(pending_layers@),
                layers_to_spec(decoded_layers@),
                eff_shape@,
                eff_width,
                k_hdr_bits,
            ),
        decreases pending_layers@.len(),
    {
        proof { reveal(decode_layers_loop_spec); }
        let ghost pre_pend = layers_to_spec(pending_layers@);
        let ghost pre_dec = layers_to_spec(decoded_layers@);
        let mut layer_tmp = pending_layers.pop().unwrap();
        proof {
            assert(layer_tmp.spec_view() == pre_pend[pre_pend.len() - 1]);
            assert(layers_to_spec(pending_layers@) =~= pre_pend.subrange(0, (pre_pend.len() - 1) as int));
        }
        read_layer_residuals(reader, &mut layer_tmp, eff_shape, eff_width, k_hdr_bits)?;
        let ghost done_spec = layer_tmp.spec_view();
        decoded_layers.push(layer_tmp);
        proof { assert(layers_to_spec(decoded_layers@) =~= pre_dec.push(done_spec)); }
    }
    proof {
        reveal(decode_layers_loop_spec);
        assert(layers_to_spec(pending_layers@).len() == 0);
    }
    Ok(decoded_layers)
}

fn invert_cascade_rev0_exec(
    headers: &[Rev0PassHeader],
    saved_undiff_valids: Vec<Option<Vec<bool>>>,
    undiff: Option<Layer>,
    diff_layers: Vec<Layer>,
    eff_shape: &[usize],
    eff_width: u32,
    short_gap_kalman: bool,
) -> (res: Result<(Option<Layer>, Vec<Layer>), LpcodecError>)
    requires
        headers@.len() == eff_shape@.len(),
        saved_undiff_valids@.len() == eff_shape@.len(),
        1 <= eff_width <= 64,
        match undiff {
            Some(ref u) => u.vals@.len() == u.valid@.len(),
            None => true,
        },
        forall|k: int| #![trigger headers@[k]] 0 <= k < headers@.len() ==>
            Rev0PassHeader::wf_spec(headers@[k].spec_view()),
        forall|k: int| #![trigger diff_layers@[k]] 0 <= k < diff_layers@.len() ==>
            diff_layers@[k].vals@.len() == diff_layers@[k].valid@.len(),
    ensures
        match res {
            Ok((u_out, d_out)) => {
                invert_cascade_from_rev0_spec(
                    rev0_headers_to_spec(headers@),
                    saved_valids_to_spec(saved_undiff_valids@),
                    opt_layer_to_spec(undiff),
                    layers_to_spec(diff_layers@),
                    eff_shape@,
                    eff_width,
                    short_gap_kalman,
                    eff_shape@.len() as int,
                ) == Some((opt_layer_to_spec(u_out), layers_to_spec(d_out@)))
            }
            Err(_) => {
                invert_cascade_from_rev0_spec(
                    rev0_headers_to_spec(headers@),
                    saved_valids_to_spec(saved_undiff_valids@),
                    opt_layer_to_spec(undiff),
                    layers_to_spec(diff_layers@),
                    eff_shape@,
                    eff_width,
                    short_gap_kalman,
                    eff_shape@.len() as int,
                ).is_none()
            }
        },
{
    let m = eff_shape.len();
    let ghost headers_spec = rev0_headers_to_spec(headers@);
    let ghost saved_spec = saved_valids_to_spec(saved_undiff_valids@);
    let ghost init_u_spec = opt_layer_to_spec(undiff);
    let ghost init_d_spec = layers_to_spec(diff_layers@);
    let mut sv_cur = saved_undiff_valids;
    let mut u_cur = undiff;
    let mut d_cur = diff_layers;
    let mut pr: usize = m;
    while pr > 0
        invariant
            0 <= pr <= m,
            m == eff_shape@.len(),
            headers@.len() == m,
            headers_spec == rev0_headers_to_spec(headers@),
            saved_spec == saved_valids_to_spec(saved_undiff_valids@),
            init_u_spec == opt_layer_to_spec(undiff),
            init_d_spec == layers_to_spec(diff_layers@),
            saved_spec.len() == m,
            sv_cur@.len() == pr,
            forall|k: int| #![trigger sv_cur@[k]] 0 <= k < pr ==>
                opt_vec_bool_to_spec(sv_cur@[k]) == saved_spec[k],
            forall|k: int| #![trigger headers@[k]] 0 <= k < m ==>
                Rev0PassHeader::wf_spec(headers@[k].spec_view()),
            forall|k: int| #![trigger d_cur@[k]] 0 <= k < d_cur@.len() ==>
                d_cur@[k].vals@.len() == d_cur@[k].valid@.len(),
            match u_cur {
                Some(ref u) => u.vals@.len() == u.valid@.len(),
                None => true,
            },
            1 <= eff_width <= 64,
            invert_cascade_from_rev0_spec(
                headers_spec,
                saved_spec,
                init_u_spec,
                init_d_spec,
                eff_shape@,
                eff_width,
                short_gap_kalman,
                m as int,
            ) == invert_cascade_from_rev0_spec(
                headers_spec,
                saved_spec,
                opt_layer_to_spec(u_cur),
                layers_to_spec(d_cur@),
                eff_shape@,
                eff_width,
                short_gap_kalman,
                pr as int,
            ),
        decreases pr,
    {
        proof { reveal(invert_cascade_from_rev0_spec); }
        pr = pr - 1;
        let saved_slot = sv_cur.pop().unwrap();
        proof { assert(opt_vec_bool_to_spec(saved_slot) == saved_spec[pr as int]); }
        let hdr = &headers[pr];
        let (u_next, d_next) = invert_one_pass_rev0_exec(
            hdr,
            saved_slot,
            u_cur,
            d_cur,
            eff_shape,
            pr,
            eff_width,
            short_gap_kalman,
        )?;
        u_cur = u_next;
        d_cur = d_next;
    }
    proof { reveal(invert_cascade_from_rev0_spec); }
    Ok((u_cur, d_cur))
}

/// Decode a `"LPCodec2"` Revision-0 N-D LP residual cascade into `n` `eff_width`-bit signed values.
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn decode_lp_cascade_rev0(
    reader: &mut BitReader<'_>,
    eff_shape: &[usize],
    init_valid: Vec<bool>,
    eff_width: u32,
    short_gap_kalman: bool,
    skip_zero_corner_anchor: bool,
) -> (res: Result<Vec<i64>, LpcodecError>)
    requires
        old(reader).wf(),
        1 <= eff_width <= 64,
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(vals) => {
                vals@.len() == init_valid@.len()
                && decode_lp_cascade_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    eff_shape@,
                    init_valid@,
                    eff_width,
                    short_gap_kalman,
                    skip_zero_corner_anchor,
                ) == Some((vals@, final(reader).pos() as int))
            }
            Err(_) => {
                decode_lp_cascade_rev0_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    eff_shape@,
                    init_valid@,
                    eff_width,
                    short_gap_kalman,
                    skip_zero_corner_anchor,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_lp_cascade_rev0_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let ghost bb = bytes_bits(reader.data_spec());

    let n_expected = init_valid.len();
    let n_prod = checked_shape_product_rev0(eff_shape)?;
    if n_prod != n_expected {
        return Err(LpcodecError::InvalidHeader("lp cascade shape product mismatch"));
    }
    if n_expected == 0 {
        let empty: Vec<i64> = Vec::new();
        proof { assert(empty@ =~= Seq::empty()); }
        return Ok(empty);
    }

    let m = eff_shape.len();
    let k_hdr_bits = k_header_bits(eff_width, 0);
    proof {
        if k_hdr_bits > 6 {
            vstd::arithmetic::power2::lemma2_to64();
            assert(false);
        }
    }

    let (headers, saved_undiff_valids, diff_layers, cur_undiff_valid) =
        read_pass_headers_rev0_exec(reader, eff_shape, init_valid)?;

    let ghost p1 = reader.pos() as int;
    let ghost cur_uv_after_hdrs = opt_vec_bool_to_spec(cur_undiff_valid);
    let undiff0: Option<Layer> = match cur_undiff_valid {
        Some(u_valid) => {
            let mut vals = make_i64_zeros(u_valid.len());
            let ghost zeros = vals@;
            if u_valid.len() > 0 && u_valid[0] && !skip_zero_corner_anchor {
                let ghost pre_cpos = reader.pos() as int;
                let raw = reader.read_bits(eff_width)?;
                proof { assert(raw == wbits(bb, pre_cpos, eff_width as nat) as u64); }
                vals.set(0, sign_extend(raw, eff_width));
                proof { assert(vals@ =~= zeros.update(0, sign_extend_spec(raw, eff_width))); }
            }
            Some(Layer {
                start_axis: m,
                vals,
                valid: u_valid,
            })
        }
        None => None,
    };
    let ghost p2 = reader.pos() as int;
    proof {
        assert(decode_corner_rev0_spec(bb, p1, cur_uv_after_hdrs, m, eff_width, skip_zero_corner_anchor)
            == Some((opt_layer_to_spec(undiff0), p2)));
    }

    let decoded_layers =
        read_cascade_layers_rev0_exec(reader, diff_layers, eff_shape, eff_width, k_hdr_bits)?;

    let (undiff, rem_layers) = invert_cascade_rev0_exec(
        headers.as_slice(),
        saved_undiff_valids,
        undiff0,
        decoded_layers,
        eff_shape,
        eff_width,
        short_gap_kalman,
    )?;

    if rem_layers.len() != 0 {
        return Err(LpcodecError::InvalidHeader("unconsumed cascade layers"));
    }
    match undiff {
        Some(u) => {
            if u.vals.len() != n_expected {
                return Err(LpcodecError::InvalidHeader("reconstructed length mismatch"));
            }
            Ok(u.vals)
        }
        None => Err(LpcodecError::InvalidHeader("no output layer reconstructed")),
    }
}

} // verus!
