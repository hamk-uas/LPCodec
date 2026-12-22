//! Lossy sub-chunk quantization, unified chunk-global `ChunkLossySpec` execution (`IntUniform`,
//! `FloatAbsUniform`, `FloatRel`, `$C^0$ FloatShotCompand`, `ExactSlices`, and `$C^0$ SmoothKnot`),
//! decoupled `nodata` vs. `bg` vs. finite outlier passthrough (`pt_words`), unclipped wide-type
//! integer rail reconstruction, and self-detecting bit-exact `reencode_preserving_dither` projection.

use crate::bitstream::{BitReader, BitWriter};
use crate::categorical::{
    ChunkCategoricalDict, decode_semantic_cat_overlay, encode_semantic_cat_overlay,
};
use crate::dither::{
    DitherElemScale, decode_dither_cond_payload, decode_dither_cond_payload_elem_scale,
    dither_dyadic_odd, dither_int_mulhi64, encode_dither_cond_payload_elem_scale,
    encode_dither_cond_payload_with_effort, float_abs_dither_recon, float_rel_dither_recon,
    int_dither_recon, int_dither_recon_wide, quantize_float_rel_dither, quantize_int_odd_step,
};
use crate::dtype::{
    Dtype, NodataValue, int_raw_to_signed, int_signed_to_raw, raw_float_is_finite,
    raw_float_to_f64,
};
use crate::error::LpcodecError;
use crate::float_map::{
    bitround_raw, canonical_nan_bits, read_nan_payloads, soft_ieee_mul_i64, write_nan_payloads,
};
use crate::mask::{MaskCoding, decode_mask, encode_mask};
use crate::nd::Effort;
use crate::order::permute_slice;
use crate::quant::{
    ResolvedValidRange, canonicalize_float_zero_raw, clamp_raw_to_valid_range,
    float_abs_elem_within_bound, raw_step_next_down, raw_step_next_up, raw_within_valid_range,
};
use crate::step_map::{
    ChunkLossySpec, compand_dither_recon_raw, eval_subchunk_knot_levels_perm, float_q4_sbits,
    float_q4_step_f64, int_q4_step,
};
use crate::subexp::signed_bit_depth;

const MAX_FLOAT_ABS_Q: i64 = 1i64 << 44;

#[inline(always)]
fn d_to_u_q8(d: i64, step: u64) -> i64 {
    if step <= (1u64 << 54) {
        (d * 256) / (step as i64)
    } else {
        (((d as i128) * 256) / (step as i128)) as i64
    }
}

/// Write common sub-chunk nodata + optional semantic-categorical overlay + background + outlier header.
#[allow(clippy::too_many_arguments)]
fn write_lossy_masks_and_pt(
    writer: &mut BitWriter,
    nodata_valid: &[bool],
    has_nodata: bool,
    nan_payloads: &[u64],
    sem_cat_bits: Option<&BitWriter>,
    allow_lossy_bg: bool,
    bg_raw: Option<u64>,
    fg_non_bg: &[bool],
    outlier_mask: &[bool],
    pt_words: &[u64],
    eff_shape: &[usize],
    dtype: Dtype,
    nodata: NodataValue,
    mask_coding: MaskCoding,
) {
    if !matches!(nodata, NodataValue::None) {
        writer.write_bit(has_nodata);
        if has_nodata {
            encode_mask(writer, nodata_valid, eff_shape, mask_coding);
            if dtype.is_float() && matches!(nodata, NodataValue::FloatNaN) {
                let all_canon = nan_payloads.is_empty();
                writer.write_bit(all_canon);
                if !all_canon {
                    write_nan_payloads(writer, nan_payloads, dtype.bit_width());
                }
            }
        }
    }

    if let Some(sw) = sem_cat_bits {
        writer.append_bitwriter(sw);
    }

    if allow_lossy_bg {
        if let Some(bg) = bg_raw {
            writer.write_bit(true);
            writer.write_bits(bg & dtype.width_mask(), dtype.bit_width());
            encode_mask(writer, fg_non_bg, eff_shape, mask_coding);
        } else {
            writer.write_bit(false);
        }
    } else {
        debug_assert!(bg_raw.is_none());
    }

    let has_outliers = !pt_words.is_empty();
    writer.write_bit(has_outliers);
    if has_outliers {
        encode_mask(writer, outlier_mask, eff_shape, mask_coding);
        let w = dtype.bit_width();
        for &pt in pt_words {
            writer.write_bits(pt & dtype.width_mask(), w);
        }
    }
}

/// Read common lossy masks + passthrough words written by `write_lossy_masks_and_pt`.
#[allow(clippy::type_complexity)]
fn read_lossy_masks_and_pt(
    reader: &mut BitReader<'_>,
    n: usize,
    eff_shape: &[usize],
    dtype: Dtype,
    nodata: NodataValue,
    allow_lossy_bg: bool,
    sem_cat_dict: Option<&ChunkCategoricalDict>,
) -> Result<
    (
        Vec<bool>,
        bool,
        Vec<u64>,
        Vec<Option<u64>>,
        Option<u64>,
        Vec<bool>,
        Vec<bool>,
        Vec<u64>,
    ),
    LpcodecError,
> {
    let has_nodata = if matches!(nodata, NodataValue::None) {
        false
    } else {
        let b = reader.read_bit()?;
        crate::header_audit::with_audit_mut(|a| {
            a.sc_mode_and_flags_bits += 1;
            a.nodata_chunk_tile_has_nodata[b as usize] += 1;
        });
        b
    };
    let mut all_canon = true;
    let mut nan_payloads = Vec::new();
    let bm0 = reader.bits_read();
    let nodata_valid = if has_nodata {
        let m = decode_mask(reader, n, eff_shape)?;
        if dtype.is_float() && matches!(nodata, NodataValue::FloatNaN) {
            all_canon = reader.read_bit()?;
            if !all_canon {
                let n_nan = m.iter().filter(|&&v| !v).count();
                nan_payloads = read_nan_payloads(reader, n_nan, dtype.bit_width())?;
            }
        }
        m
    } else {
        vec![true; n]
    };

    let cat_overlay = if let Some(sd) = sem_cat_dict.filter(|d| d.is_semantic_protected) {
        decode_semantic_cat_overlay(reader, n, &nodata_valid, eff_shape, sd)?
    } else {
        vec![None; n]
    };
    crate::header_audit::with_audit_mut(|a| {
        a.sc_mask_and_dict_bits += (reader.bits_read() - bm0) as u64;
    });
    let cont_valid: Vec<bool> = (0..n)
        .map(|i| nodata_valid[i] && cat_overlay[i].is_none())
        .collect();

    let has_bg = if allow_lossy_bg {
        let b = reader.read_bit()?;
        crate::header_audit::with_audit_mut(|a| {
            a.sc_mode_and_flags_bits += 1;
            a.lossy_bg_active_hist[b as usize] += 1;
        });
        b
    } else {
        false
    };
    let bbg0 = reader.bits_read();
    let (bg_raw, fg_non_bg) = if has_bg {
        let bg = reader.read_bits(dtype.bit_width())? & dtype.width_mask();
        let fg = decode_mask(reader, n, eff_shape)?;
        for i in 0..n {
            if fg[i] && !cont_valid[i] {
                return Err(LpcodecError::InvalidHeader(
                    "lossy foreground mask set on nodata or categorical element",
                ));
            }
        }
        (Some(bg), fg)
    } else {
        (None, cont_valid)
    };
    crate::header_audit::with_audit_mut(|a| {
        a.sc_mask_and_dict_bits += (reader.bits_read() - bbg0) as u64;
    });

    let has_outliers = reader.read_bit()?;
    crate::header_audit::with_audit_mut(|a| {
        a.sc_mode_and_flags_bits += 1;
        a.lossy_outliers_hist[has_outliers as usize] += 1;
    });
    let bout0 = reader.bits_read();
    let (outlier_mask, pt_words) = if has_outliers {
        let om = decode_mask(reader, n, eff_shape)?;
        let n_pt = om.iter().filter(|&&v| v).count();
        let w = dtype.bit_width();
        let mut pts = Vec::with_capacity(n_pt);
        for _ in 0..n_pt {
            pts.push(reader.read_bits(w)? & dtype.width_mask());
        }
        (om, pts)
    } else {
        (vec![false; n], Vec::new())
    };
    crate::header_audit::with_audit_mut(|a| {
        a.sc_mask_and_dict_bits += (reader.bits_read() - bout0) as u64;
    });

    Ok((
        nodata_valid,
        all_canon,
        nan_payloads,
        cat_overlay,
        bg_raw,
        fg_non_bg,
        outlier_mask,
        pt_words,
    ))
}

/// Finalize a reconstructed foreground element: clamp to `valid_range`, and when `!has_active_dither`,
/// nudge 1 representable unit (`+1` / `+1 ULP`, then `-1` / `-1 ULP`, repeating past adjacent
/// semantic-protected `categorical_values`) if the unshifted lattice point landed on `nodata` or a
/// protected `categorical_values` entry. Matches `finalize_lossy_fg_elem_rev0` bit-for-bit.
#[inline]
fn finalize_lossy_fg_raw(
    dtype: Dtype,
    nodata: NodataValue,
    sem_cat_dict: Option<&ChunkCategoricalDict>,
    valid_range: ResolvedValidRange,
    has_active_dither: bool,
    raw: u64,
) -> u64 {
    let rc0 = clamp_raw_to_valid_range(dtype, raw & dtype.width_mask(), valid_range);
    if has_active_dither {
        return rc0;
    }
    let sem_active = sem_cat_dict.filter(|sd| sd.is_semantic_protected);
    let is_forbidden = |v: u64| -> bool {
        nodata.is_nodata_raw(dtype, v) || sem_active.is_some_and(|sd| sd.contains(dtype, v))
    };
    if !is_forbidden(rc0) {
        return rc0;
    }
    let max_steps = sem_active.map_or(2, |sd| sd.symbols.len() + 2);
    let mut up_cur = Some(rc0);
    let mut dn_cur = Some(rc0);
    for _ in 0..max_steps {
        up_cur = up_cur
            .and_then(|u| raw_step_next_up(dtype, u))
            .filter(|&u1| raw_within_valid_range(dtype, u1, valid_range));
        if let Some(u1) = up_cur
            && !is_forbidden(u1)
        {
            return u1;
        }
        dn_cur = dn_cur
            .and_then(|d| raw_step_next_down(dtype, d))
            .filter(|&d1| raw_within_valid_range(dtype, d1, valid_range));
        if let Some(d1) = dn_cur
            && !is_forbidden(d1)
        {
            return d1;
        }
        if up_cur.is_none() && dn_cur.is_none() {
            break;
        }
    }
    rc0
}

/// Assemble reconstructed permuted raw words respecting `nodata_valid`, `cat_overlay`, `bg_raw`,
/// `outlier_mask`, chunk-level `valid_range`, and undithered `nodata` / `categorical_values` nudging.
#[allow(clippy::too_many_arguments)]
fn assemble_lossy_output(
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
    sem_cat_dict: Option<&ChunkCategoricalDict>,
    valid_range: ResolvedValidRange,
    use_dither: bool,
    nodata_valid: &[bool],
    all_canon: bool,
    nan_payloads: &[u64],
    cat_overlay: &[Option<u64>],
    bg_raw: Option<u64>,
    fg_non_bg: &[bool],
    outlier_mask: &[bool],
    pt_words: &[u64],
    mut recon_fg: impl FnMut(usize) -> u64,
) -> Result<Vec<u64>, LpcodecError> {
    let default_nd = match nodata {
        NodataValue::Bits(b) => b & dtype.width_mask(),
        NodataValue::FloatNaN => canonical_nan_bits(dtype),
        NodataValue::None => 0,
    };
    let bg_clamped = bg_raw.map(|b| clamp_raw_to_valid_range(dtype, b, valid_range));
    let mut out = Vec::with_capacity(n);
    let mut nan_i = 0usize;
    let mut pt_i = 0usize;
    for i in 0..n {
        if !nodata_valid[i] {
            if dtype.is_float() && matches!(nodata, NodataValue::FloatNaN) && !all_canon {
                out.push(*nan_payloads.get(nan_i).ok_or(LpcodecError::TruncatedInput)?);
                nan_i += 1;
            } else {
                out.push(default_nd);
            }
        } else if let Some(cr) = cat_overlay[i] {
            out.push(cr & dtype.width_mask());
        } else if !fg_non_bg[i] {
            out.push(bg_clamped.unwrap_or(default_nd));
        } else if outlier_mask[i] {
            let pt = *pt_words.get(pt_i).ok_or(LpcodecError::TruncatedInput)?;
            pt_i += 1;
            out.push(clamp_raw_to_valid_range(dtype, pt, valid_range));
        } else {
            let rh = recon_fg(i) & dtype.width_mask();
            out.push(finalize_lossy_fg_raw(
                dtype,
                nodata,
                sem_cat_dict,
                valid_range,
                use_dither,
                rh,
            ));
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn choose_float_lattice_q(
    dtype: Dtype,
    nodata: NodataValue,
    exact_policy: LossyExactPolicy<'_>,
    r0: u64,
    x: f64,
    q0: i64,
    bound_i: f64,
    valid_range: ResolvedValidRange,
    use_dither: bool,
    mut recon_unclamped: impl FnMut(i64) -> u64,
) -> Option<i64> {
    let wm = dtype.width_mask();
    let (q_near, q_far) = if q0.abs() <= MAX_FLOAT_ABS_Q - 2 {
        let rh0_raw = recon_unclamped(q0) & wm;
        let rh0 = finalize_lossy_fg_raw(
            dtype,
            nodata,
            exact_policy.sem_cat_dict,
            valid_range,
            use_dither,
            rh0_raw,
        );
        if rh0 == rh0_raw
            && !exact_policy.is_forbidden_recon(dtype, nodata, rh0)
            && float_abs_elem_within_bound(dtype, r0, rh0, bound_i)
        {
            return Some(q0);
        }
        let x0 = raw_float_to_f64(dtype, rh0_raw);
        if x >= x0 {
            (q0 + 1, q0 - 1)
        } else {
            (q0 - 1, q0 + 1)
        }
    } else {
        (q0 - 1, q0 + 1)
    };

    let mut best_q: Option<i64> = None;
    let mut best_err = f64::INFINITY;
    for cq in [q0, q_near, q_far] {
        if cq.abs() <= MAX_FLOAT_ABS_Q - 2 {
            let rh = finalize_lossy_fg_raw(
                dtype,
                nodata,
                exact_policy.sem_cat_dict,
                valid_range,
                use_dither,
                recon_unclamped(cq),
            );
            if !exact_policy.is_forbidden_recon(dtype, nodata, rh)
                && float_abs_elem_within_bound(dtype, r0, rh, bound_i)
            {
                let err = (raw_float_to_f64(dtype, rh) - x).abs();
                if err < best_err {
                    best_err = err;
                    best_q = Some(cq);
                }
            }
        }
    }
    best_q
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn choose_float_lattice_q_reencode_or_bound(
    dtype: Dtype,
    nodata: NodataValue,
    exact_policy: LossyExactPolicy<'_>,
    r0: u64,
    x: f64,
    q0: i64,
    bound_i: Option<f64>,
    reencode_exact: bool,
    valid_range: ResolvedValidRange,
    use_dither: bool,
    mut recon_unclamped: impl FnMut(i64) -> u64,
) -> Option<i64> {
    if reencode_exact {
        let target = r0 & dtype.width_mask();
        for cq in [q0, q0 - 1, q0 + 1, q0 - 2, q0 + 2] {
            if cq.abs() <= MAX_FLOAT_ABS_Q - 2 {
                let rh = finalize_lossy_fg_raw(
                    dtype,
                    nodata,
                    exact_policy.sem_cat_dict,
                    valid_range,
                    use_dither,
                    recon_unclamped(cq),
                );
                if !exact_policy.is_forbidden_recon(dtype, nodata, rh) && rh == target {
                    return Some(cq);
                }
            }
        }
        return None;
    }

    let b = bound_i.unwrap_or(f64::INFINITY);
    if !(b > 0.0) || !b.is_finite() {
        return None;
    }
    choose_float_lattice_q(
        dtype,
        nodata,
        exact_policy,
        r0,
        x,
        q0,
        b,
        valid_range,
        use_dither,
        recon_unclamped,
    )
}

#[allow(clippy::too_many_arguments)]
fn choose_int_lattice_q(
    dtype: Dtype,
    nodata: NodataValue,
    exact_policy: LossyExactPolicy<'_>,
    r0: u64,
    qi: i64,
    st: u64,
    d: i64,
    elem_e: f64,
    reencode_exact: bool,
    valid_range: ResolvedValidRange,
    use_dither: bool,
) -> Option<i64> {
    let mask = dtype.width_mask();
    if reencode_exact {
        for cq in [qi, qi.saturating_add(1), qi.saturating_sub(1)] {
            let r_hat = finalize_lossy_fg_raw(
                dtype,
                nodata,
                exact_policy.sem_cat_dict,
                valid_range,
                use_dither,
                int_dither_recon(dtype, cq, st, d),
            ) & mask;
            if !exact_policy.is_forbidden_recon(dtype, nodata, r_hat) && r_hat == r0 {
                return Some(cq);
            }
        }
        return None;
    }
    if !elem_e.is_finite() || elem_e < 1.0 {
        return None;
    }
    let r_hat0_raw = int_dither_recon(dtype, qi, st, d) & mask;
    let r_hat0 = finalize_lossy_fg_raw(
        dtype,
        nodata,
        exact_policy.sem_cat_dict,
        valid_range,
        use_dither,
        r_hat0_raw,
    ) & mask;
    let int_err = |rh: u64| -> f64 {
        if dtype.is_unsigned_int() {
            rh.abs_diff(r0) as f64
        } else {
            (int_raw_to_signed(dtype, rh) as i128 - int_raw_to_signed(dtype, r0) as i128).abs()
                as f64
        }
    };
    if r_hat0 == r_hat0_raw
        && !exact_policy.is_forbidden_recon(dtype, nodata, r_hat0)
        && int_err(r_hat0) <= elem_e
    {
        return Some(qi);
    }
    let x_ge_hat0 = if dtype.is_unsigned_int() {
        r0 >= r_hat0_raw
    } else {
        int_raw_to_signed(dtype, r0) >= int_raw_to_signed(dtype, r_hat0_raw)
    };
    let (q_near, q_far) = if x_ge_hat0 {
        (qi.saturating_add(1), qi.saturating_sub(1))
    } else {
        (qi.saturating_sub(1), qi.saturating_add(1))
    };
    let mut best_q: Option<i64> = None;
    let mut best_err = f64::INFINITY;
    for cq in [qi, q_near, q_far] {
        let r_hat = finalize_lossy_fg_raw(
            dtype,
            nodata,
            exact_policy.sem_cat_dict,
            valid_range,
            use_dither,
            int_dither_recon(dtype, cq, st, d),
        ) & mask;
        if exact_policy.is_forbidden_recon(dtype, nodata, r_hat) {
            continue;
        }
        let err_abs = int_err(r_hat);
        if err_abs <= elem_e && err_abs < best_err {
            best_err = err_abs;
            best_q = Some(cq);
        }
    }
    best_q
}

#[allow(clippy::too_many_arguments)]
fn encode_q_adaptive_elem(
    writer: &mut BitWriter,
    q_perm: &[i64],
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    mask_coding: MaskCoding,
    enable_dither_cond: bool,
    has_active_dither: bool,
    force_try_cascade: bool,
    effort: Effort,
    elem_scale: Option<DitherElemScale<'_>>,
    encode_cascade_q_fn: &dyn Fn(&mut BitWriter, &[i64], &[bool], u32),
) {
    let mut max_d = 0u32;
    let mut n_val = 0usize;
    let mut n_eq_prev = 0usize;
    let mut prev_q: Option<i64> = None;
    for (&v, &ok) in q_perm.iter().zip(fg_valid.iter()) {
        if ok {
            n_val += 1;
            if prev_q == Some(v) {
                n_eq_prev += 1;
            }
            prev_q = Some(v);
            let d = signed_bit_depth(v);
            if d > max_d {
                max_d = d;
            }
        } else {
            prev_q = None;
        }
    }
    let q_width = (max_d + 1).clamp(2, 64);

    if enable_dither_cond && (has_active_dither || elem_scale.is_some() || effort != Effort::Fast) {
        let mut w_dc = BitWriter::new();
        w_dc.write_bit(true); // predictor_kind = 1 (closed-loop Q8 N-D dither-conditioned)
        if let Some(es) = elem_scale {
            encode_dither_cond_payload_elem_scale(
                &mut w_dc,
                q_perm,
                u_q8_perm,
                fg_valid,
                eff_shape,
                mask_coding,
                effort,
                es,
            );
        } else {
            encode_dither_cond_payload_with_effort(
                &mut w_dc,
                q_perm,
                u_q8_perm,
                fg_valid,
                eff_shape,
                mask_coding,
                effort,
            );
        }
        let skip_casc = match effort {
            Effort::Fast => true,
            Effort::Default => {
                has_active_dither
                    && !force_try_cascade
                    && n_val > 0
                    && n_eq_prev * 4 < n_val
                    && w_dc.bit_len() <= n_val * 2
            }
            Effort::Best => false,
        };
        if skip_casc {
            writer.append_bitwriter(&w_dc);
            return;
        }
        let mut w_casc = BitWriter::new();
        w_casc.write_bit(false); // predictor_kind = 0 (integer LP cascade)
        w_casc.write_bits((q_width - 2) as u64, 6);
        encode_cascade_q_fn(&mut w_casc, q_perm, fg_valid, q_width);
        if w_dc.bit_len() <= w_casc.bit_len() {
            writer.append_bitwriter(&w_dc);
        } else {
            writer.append_bitwriter(&w_casc);
        }
        return;
    }

    let mut w_casc = BitWriter::new();
    w_casc.write_bit(false); // predictor_kind = 0 (integer LP cascade)
    w_casc.write_bits((q_width - 2) as u64, 6);
    encode_cascade_q_fn(&mut w_casc, q_perm, fg_valid, q_width);
    writer.append_bitwriter(&w_casc);
}

fn decode_q_adaptive_elem(
    reader: &mut BitReader<'_>,
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    elem_scale: Option<DitherElemScale<'_>>,
    decode_cascade_q_fn: &dyn Fn(&mut BitReader<'_>, &[bool], u32) -> Result<Vec<i64>, LpcodecError>,
) -> Result<Vec<i64>, LpcodecError> {
    let is_dither_cond = reader.read_bit()?;
    crate::header_audit::with_audit_mut(|a| {
        a.sc_mode_and_flags_bits += 1;
        a.lossy_pred_kind_hist[is_dither_cond as usize] += 1;
    });
    if is_dither_cond {
        if let Some(es) = elem_scale {
            decode_dither_cond_payload_elem_scale(reader, u_q8_perm, fg_valid, eff_shape, es)
        } else {
            decode_dither_cond_payload(reader, u_q8_perm, fg_valid, eff_shape)
        }
    } else {
        let q_width = (reader.read_bits(6)? as u32) + 2;
        crate::header_audit::with_audit_mut(|a| a.sc_entropy_hdr_bits += 6);
        if q_width > 64 {
            return Err(LpcodecError::InvalidHeader("invalid lossy cascade q_width"));
        }
        decode_cascade_q_fn(reader, fg_valid, q_width)
    }
}

/// Choose optional background raw value for lossy sub-chunks:
/// - dominant (`> 50%`) constant value (such as `28.1%`–`80%` exact `0` background in `silesia_mr_3d`,
///   `goes18_abi_rrqpe_3d`, or masked borders), OR
/// - exact `+0.0` / `0` when `preserve_zero_in_lossy` is enabled (or exact `0` accounts for `>= 10%`
///   of valid pixels on rail-clipped non-negative sub-chunks, eliminating dither chatter on zero backgrounds!).
fn select_lossy_background(
    raw_perm: &[u64],
    nodata_valid: &[bool],
    dtype: Dtype,
    dominant_bg_enabled: bool,
    preserve_zero_in_lossy: bool,
    has_active_dither: bool,
) -> Option<u64> {
    let mut n_valid = 0usize;
    let mut n_pos_zero = 0usize;
    let mut n_zero = 0usize;
    let mut has_neg = false;
    let w = dtype.bit_width();
    let sign_bit = 1u64 << (w - 1);

    for (&r, &ok) in raw_perm.iter().zip(nodata_valid.iter()) {
        if !ok {
            continue;
        }
        n_valid += 1;
        let rc = r & dtype.width_mask();
        if rc == 0 {
            n_pos_zero += 1;
        }
        if dtype.is_float() {
            if (rc & (sign_bit - 1)) == 0 {
                n_zero += 1;
            } else if (rc & sign_bit) != 0 {
                has_neg = true;
            }
        } else {
            if rc == 0 {
                n_zero += 1;
            } else if !dtype.is_unsigned_int() && int_raw_to_signed(dtype, rc) < 0 {
                has_neg = true;
            }
        }
    }
    if n_valid == 0 {
        return None;
    }
    if preserve_zero_in_lossy && n_pos_zero > 0 {
        return Some(0);
    }
    // On dithered chunks without `preserve_zero_in_lossy`, avoid sub-chunk-dependent background
    // bypassing on BOTH floats and integers so input-independent white error and exact
    // `reencode_preserving_dither` hold across arbitrary sub-chunk shapes and axis permutations.
    if dominant_bg_enabled
        && !has_active_dither
        && !has_neg
        && n_pos_zero >= 16
        && n_pos_zero * 12 >= n_valid
        && n_zero < n_valid
    {
        return Some(0);
    }
    if dominant_bg_enabled && !has_active_dither {
        // Boyer-Moore >50% majority check for arbitrary non-zero plateau constant.
        let mut cand = 0u64;
        let mut vote = 0usize;
        for (&r, &ok) in raw_perm.iter().zip(nodata_valid.iter()) {
            if !ok {
                continue;
            }
            let rc = r & dtype.width_mask();
            if vote == 0 {
                cand = rc;
                vote = 1;
            } else if rc == cand {
                vote += 1;
            } else {
                vote -= 1;
            }
        }
        if vote > 0 && n_valid >= 32 {
            let cnt = raw_perm
                .iter()
                .zip(nodata_valid.iter())
                .filter(|&(&r, &ok)| ok && (r & dtype.width_mask()) == cand)
                .count();
            if cnt * 2 > n_valid && cnt < n_valid {
                return Some(cand);
            }
        }
    }
    None
}

/// Encoder-side exact bit-preservation policy for non-`nodata` categorical/sentinel values and
/// signed `-0.0` in lossy modes.
#[derive(Debug, Clone, Copy, Default)]
pub struct LossyExactPolicy<'a> {
    pub preserve_signed_zero: Option<bool>,
    pub preserve_zero_in_lossy: bool,
    pub valid_range_forbids_neg_zero: bool,
    pub sem_cat_dict: Option<&'a ChunkCategoricalDict>,
}

impl<'a> LossyExactPolicy<'a> {
    #[inline]
    pub fn must_passthrough(self, dtype: Dtype, raw: u64) -> bool {
        let r0 = raw & dtype.width_mask();
        if let Some(sd) = self.sem_cat_dict
            && sd.is_semantic_protected
            && sd.contains(dtype, r0)
        {
            return true;
        }
        if !self.valid_range_forbids_neg_zero
            && dtype.is_float()
            && r0 == (1u64 << (dtype.bit_width() - 1))
            && (self.preserve_signed_zero == Some(true)
                || (self.preserve_zero_in_lossy && self.preserve_signed_zero != Some(false)))
        {
            return true;
        }
        false
    }

    /// Returns `true` when `rh` collides with `nodata` or any protected semantic categorical value.
    #[inline]
    pub fn is_forbidden_recon(self, dtype: Dtype, nodata: NodataValue, rh: u64) -> bool {
        nodata.is_nodata_raw(dtype, rh)
            || self
                .sem_cat_dict
                .is_some_and(|sd| sd.is_semantic_protected && sd.contains(dtype, rh))
    }
}

fn per_slice_subchunk_perm<T: Copy + Default>(
    axis: usize,
    slice_table: &[T],
    origin: &[usize],
    sc_shape: &[usize],
    plan_perm: &[usize],
) -> Vec<T> {
    let ndim = sc_shape.len();
    let n: usize = sc_shape.iter().product();
    if n == 0 {
        return Vec::new();
    }
    if ndim == 0 {
        return vec![slice_table[0]];
    }
    if sc_shape[axis] <= 1 {
        let c = origin[axis].min(slice_table.len() - 1);
        return vec![slice_table[c]; n];
    }
    let Some(perm_pos) = plan_perm.iter().position(|&p| p == axis) else {
        return vec![slice_table[0]; n];
    };
    let c_len = sc_shape[axis];
    let inner: usize = plan_perm[perm_pos + 1..].iter().map(|&p| sc_shape[p]).product();
    let outer = n / (c_len * inner);
    let mut out = Vec::with_capacity(n);
    for _ in 0..outer {
        for lc in 0..c_len {
            let c = (origin[axis] + lc).min(slice_table.len() - 1);
            out.resize(out.len() + inner, slice_table[c]);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn reconstruct_subchunk_perm_from_fg(
    n: usize,
    dtype: Dtype,
    nodata: NodataValue,
    sem_cat_dict: Option<&ChunkCategoricalDict>,
    valid_range: ResolvedValidRange,
    use_dither: bool,
    nodata_valid: &[bool],
    nan_payloads: &[u64],
    cat_overlay: &[Option<u64>],
    bg_raw: Option<u64>,
    fg_non_bg: &[bool],
    outlier_mask: &[bool],
    pt_words: &[u64],
    mut recon_fg: impl FnMut(usize) -> u64,
) -> Vec<u64> {
    let all_canon = nan_payloads.is_empty();
    assemble_lossy_output(
        n,
        dtype,
        nodata,
        sem_cat_dict,
        valid_range,
        use_dither,
        nodata_valid,
        all_canon,
        nan_payloads,
        cat_overlay,
        bg_raw,
        fg_non_bg,
        outlier_mask,
        pt_words,
        &mut recon_fg,
    )
    .expect("encoder-built masks/pt_words are exact")
}

/// Encode a sub-chunk under the chunk header's `ChunkLossySpec` (`SC_MODE_LP` + `is_lossy_subchunk = 1`).
///
/// Returns `Some((lossy_writer, reconstructed_raw_perm))` when lossy coding actively applies, or `None`
/// to fall back to lossless LP (e.g. undithered `FloatRel` pre-bitrounded in `encode_one_subchunk`).
#[allow(clippy::too_many_arguments)]
pub fn try_encode_lossy_subchunk(
    raw_perm: &[u64],
    nodata_valid: &[bool],
    nan_payloads: &[u64],
    r64_perm: Option<&[u64]>,
    origin: &[usize],
    sc_shape: &[usize],
    plan_perm: &[usize],
    eff_shape: &[usize],
    dtype: Dtype,
    nodata: NodataValue,
    spec: &ChunkLossySpec,
    valid_range: ResolvedValidRange,
    exact_policy: LossyExactPolicy<'_>,
    elem_max_err_perm: Option<&[f64]>,
    scalar_max_abs_err: Option<f64>,
    reencode_exact: bool,
    mask_coding: MaskCoding,
    dominant_bg: bool,
    preserve_zero_in_lossy: bool,
    enable_dither_cond: bool,
    effort: Effort,
    encode_cascade_q_fn: &dyn Fn(&mut BitWriter, &[i64], &[bool], u32),
) -> Option<(BitWriter, Vec<u64>)> {
    let n = raw_perm.len();
    let num_valid = nodata_valid.iter().filter(|&&v| v).count();
    if num_valid == 0 {
        return None;
    }
    let has_nodata = num_valid < n;
    let use_dither = r64_perm.is_some();
    let allow_lossy_bg = !use_dither || preserve_zero_in_lossy;

    let mut sem_cat_w: Option<BitWriter> = None;
    let cat_overlay: Vec<Option<u64>> =
        if let Some(sd) = exact_policy.sem_cat_dict.filter(|d| d.is_semantic_protected) {
            let mut sw = BitWriter::new();
            let ov = encode_semantic_cat_overlay(
                &mut sw,
                raw_perm,
                nodata_valid,
                eff_shape,
                dtype,
                sd,
                mask_coding,
            );
            sem_cat_w = Some(sw);
            ov
        } else {
            vec![None; n]
        };
    let cont_valid: Vec<bool> = (0..n)
        .map(|i| nodata_valid[i] && cat_overlay[i].is_none())
        .collect();
    let base_nodata_valid = nodata_valid;
    let nodata_valid = &cont_valid[..];

    match spec {
        ChunkLossySpec::FloatRel {
            keepbits,
            unsigned_zero,
        } => {
            let m = dtype.mantissa_bits();
            if *keepbits >= m || !use_dither {
                // When undithered (`r64_perm.is_none()`), let `encode_one_subchunk` run lossless
                // `TotalOrderTzSqueeze + E_min squeeze + AdaptiveSignMag` on pre-bitrounded `raw_perm`!
                return None;
            }
            let r64s = r64_perm.unwrap();
            let drop = m - *keepbits;
            let q_width = dtype.bit_width() - drop;
            let mag_mask = (1u64 << (dtype.bit_width() - 1)) - 1;
            let sign_shift = dtype.bit_width() - 1;

            let mut wire_raw = vec![0u64; n];
            let mut must_pt = vec![false; n];
            for i in 0..n {
                if !nodata_valid[i] {
                    wire_raw[i] = raw_perm[i];
                    continue;
                }
                let r0 = raw_perm[i] & dtype.width_mask();
                if exact_policy.must_passthrough(dtype, r0) || !raw_float_is_finite(dtype, r0) {
                    must_pt[i] = true;
                    wire_raw[i] = r0;
                    continue;
                }
                if reencode_exact {
                    let base_w = bitround_raw(
                        dtype,
                        if *unsigned_zero {
                            canonicalize_float_zero_raw(dtype, r0)
                        } else {
                            r0
                        },
                        *keepbits,
                    );
                    let step_u = 1u64 << drop;
                    let mut found_w = None;
                    let q0_w = quantize_float_rel_dither(
                        dtype,
                        nodata,
                        r0,
                        *keepbits,
                        *unsigned_zero,
                        r64s[i],
                    );
                    for cand_w in [
                        q0_w,
                        base_w,
                        q0_w.wrapping_sub(step_u) & dtype.width_mask(),
                        q0_w.wrapping_add(step_u) & dtype.width_mask(),
                    ] {
                        let rh = clamp_raw_to_valid_range(
                            dtype,
                            float_rel_dither_recon(dtype, nodata, cand_w, drop, r64s[i]),
                            valid_range,
                        ) & dtype.width_mask();
                        if !exact_policy.is_forbidden_recon(dtype, nodata, rh) && rh == r0 {
                            found_w = Some(cand_w);
                            break;
                        }
                    }
                    if let Some(cw) = found_w {
                        wire_raw[i] = cw;
                    } else {
                        must_pt[i] = true;
                        wire_raw[i] = r0;
                    }
                } else {
                    let eff_uz = *unsigned_zero && !exact_policy.is_forbidden_recon(dtype, nodata, 0);
                    let r_in = if eff_uz {
                        canonicalize_float_zero_raw(dtype, r0)
                    } else {
                        r0
                    };
                    let exp_mask = (1u64 << dtype.exp_bits()) - 1;
                    let exp0 = (r_in >> m) & exp_mask;
                    if exp0 < 2 || exp0 + 1 >= exp_mask {
                        must_pt[i] = true;
                        let clamped = clamp_raw_to_valid_range(dtype, r_in, valid_range);
                        wire_raw[i] = if !exact_policy.is_forbidden_recon(dtype, nodata, clamped) {
                            clamped
                        } else {
                            clamp_raw_to_valid_range(dtype, r0, valid_range)
                        };
                    } else {
                        let cw = quantize_float_rel_dither(
                            dtype,
                            nodata,
                            r0,
                            *keepbits,
                            eff_uz,
                            r64s[i],
                        );
                        let rh = clamp_raw_to_valid_range(
                            dtype,
                            float_rel_dither_recon(dtype, nodata, cw, drop, r64s[i]),
                            valid_range,
                        );
                        if cw == r_in || exact_policy.is_forbidden_recon(dtype, nodata, rh) {
                            if cw == r_in && (cw & ((1u64 << drop) - 1)) != 0 {
                                must_pt[i] = true;
                                wire_raw[i] = clamp_raw_to_valid_range(dtype, r_in, valid_range);
                            } else if exact_policy.is_forbidden_recon(dtype, nodata, rh) {
                                must_pt[i] = true;
                                wire_raw[i] = clamp_raw_to_valid_range(dtype, r_in, valid_range);
                            } else {
                                wire_raw[i] = cw;
                            }
                        } else {
                            wire_raw[i] = cw;
                        }
                    }
                }
            }

            let bg_cand = select_lossy_background(
                raw_perm,
                nodata_valid,
                dtype,
                dominant_bg,
                preserve_zero_in_lossy,
                true,
            );
            let build_rel = |bg_opt: Option<u64>| -> (BitWriter, Vec<u64>) {
                let fg_non_bg: Vec<bool> = (0..n)
                    .map(|i| {
                        nodata_valid[i]
                            && (must_pt[i] || bg_opt != Some(raw_perm[i] & dtype.width_mask()))
                    })
                    .collect();
                let mut q_perm = vec![0i64; n];
                let mut outlier_mask = vec![false; n];
                let mut pt_words = Vec::new();
                for i in 0..n {
                    if fg_non_bg[i] {
                        if must_pt[i] {
                            outlier_mask[i] = true;
                            pt_words.push(wire_raw[i] & dtype.width_mask());
                        } else {
                            let rw = wire_raw[i];
                            let sign = (rw >> sign_shift) & 1;
                            let mag_s = (rw & mag_mask) >> drop;
                            q_perm[i] = if sign == 0 {
                                mag_s as i64
                            } else {
                                !(mag_s as i64)
                            };
                        }
                    }
                }
                let fg_valid: Vec<bool> = (0..n)
                    .map(|i| fg_non_bg[i] && !outlier_mask[i])
                    .collect();
                let mut w = BitWriter::new();
                write_lossy_masks_and_pt(
                    &mut w,
                    base_nodata_valid,
                    has_nodata,
                    nan_payloads,
                    sem_cat_w.as_ref(),
                    allow_lossy_bg,
                    bg_opt,
                    &fg_non_bg,
                    &outlier_mask,
                    &pt_words,
                    eff_shape,
                    dtype,
                    nodata,
                    mask_coding,
                );
                encode_cascade_q_fn(&mut w, &q_perm, &fg_valid, q_width);
                let recon = reconstruct_subchunk_perm_from_fg(
                    n,
                    dtype,
                    nodata,
                    exact_policy.sem_cat_dict,
                    valid_range,
                    true,
                    base_nodata_valid,
                    nan_payloads,
                    &cat_overlay,
                    bg_opt,
                    &fg_non_bg,
                    &outlier_mask,
                    &pt_words,
                    |i| {
                        let v = q_perm[i];
                        let w_bits = if v >= 0 {
                            ((v as u64) & ((1u64 << (q_width - 1)) - 1)) << drop
                        } else {
                            (1u64 << sign_shift)
                                | (((!v) as u64 & ((1u64 << (q_width - 1)) - 1)) << drop)
                        };
                        float_rel_dither_recon(dtype, nodata, w_bits, drop, r64s[i])
                    },
                );
                (w, recon)
            };

            let mut best = build_rel(None);
            if let Some(bg) = bg_cand {
                let wb = build_rel(Some(bg));
                if wb.0.bit_len() < best.0.bit_len() || preserve_zero_in_lossy {
                    best = wb;
                }
            }
            Some(best)
        }

        ChunkLossySpec::FloatShotCompand {
            scale_sub_bits,
            b_bits,
            keepbits,
            q_knee,
        } => {
            let m = dtype.mantissa_bits();
            let drop = m - *keepbits;
            let mag_mask = (1u64 << (dtype.bit_width() - 1)) - 1;
            let sign_shift = dtype.bit_width() - 1;
            let two_b_i = 1i64 << *b_bits;
            let two_b_f = two_b_i as f64;
            let step0 = raw_float_to_f64(dtype, *scale_sub_bits) * (2.0 * two_b_f);
            let max_abs_bound = 0.5 * step0;
            let rel_factor = 1.0 / (2.0_f64.powi((*keepbits as i32) + 1) + 1.0);
            let x_knee_raw =
                soft_ieee_mul_i64(*q_knee << (*b_bits + 1), *scale_sub_bits, dtype) & mag_mask;

            let bg_cand = select_lossy_background(
                raw_perm,
                nodata_valid,
                dtype,
                dominant_bg,
                preserve_zero_in_lossy,
                use_dither,
            );
            let build_shot = |bg_opt: Option<u64>| -> (BitWriter, Vec<u64>) {
                let fg_non_bg: Vec<bool> = (0..n)
                    .map(|i| {
                        nodata_valid[i]
                            && (exact_policy.must_passthrough(dtype, raw_perm[i])
                                || bg_opt != Some(raw_perm[i] & dtype.width_mask()))
                    })
                    .collect();
                let mut q_perm = vec![0i64; n];
                let mut u_q8_perm = vec![0i64; n];
                let mut outlier_mask = vec![false; n];
                let mut pt_words = Vec::new();

                for i in 0..n {
                    if !fg_non_bg[i] {
                        continue;
                    }
                    let r0 = raw_perm[i] & dtype.width_mask();
                    if exact_policy.must_passthrough(dtype, r0) || !raw_float_is_finite(dtype, r0) {
                        outlier_mask[i] = true;
                        pt_words.push(r0);
                        continue;
                    }
                    let x = raw_float_to_f64(dtype, r0);
                    let r64 = r64_perm.map_or(0, |a| a[i]);
                    let u_odd = if use_dither {
                        2 * ((r64 >> (64 - *b_bits)) as i64) + 1 - two_b_i
                    } else {
                        0
                    };
                    let raw_mag = r0 & mag_mask;
                    let q0 = if raw_mag <= x_knee_raw {
                        let qf = x / step0 + (u_odd as f64) / (2.0 * two_b_f);
                        if qf.is_finite() && qf.abs() <= (MAX_FLOAT_ABS_Q - 4) as f64 {
                            qf.round() as i64
                        } else {
                            0
                        }
                    } else {
                        let sign_neg = ((r0 >> sign_shift) & 1) != 0;
                        let mag_diff = raw_mag - x_knee_raw;
                        let num_abs = ((*q_knee as u128) << (*b_bits + 1))
                            + (((mag_diff as u128) << (*b_bits + 1)) >> drop);
                        let num_signed = if sign_neg {
                            -(num_abs as i128)
                        } else {
                            num_abs as i128
                        };
                        let sum = num_signed + (u_odd as i128);
                        let denom = 1i128 << (*b_bits + 1);
                        let q_est = if sum >= 0 {
                            (sum + denom / 2) / denom
                        } else {
                            -((-sum + denom / 2) / denom)
                        };
                        q_est.clamp(-(MAX_FLOAT_ABS_Q - 4) as i128, (MAX_FLOAT_ABS_Q - 4) as i128)
                            as i64
                    };

                    let bound_i = elem_max_err_perm
                        .map(|em| em[i])
                        .unwrap_or_else(|| max_abs_bound.max(rel_factor * x.abs()));
                    let chosen = choose_float_lattice_q_reencode_or_bound(
                        dtype,
                        nodata,
                        exact_policy,
                        r0,
                        x,
                        q0,
                        Some(bound_i),
                        reencode_exact,
                        valid_range,
                        use_dither,
                        |cq| {
                            compand_dither_recon_raw(
                                dtype,
                                cq,
                                *scale_sub_bits,
                                *b_bits,
                                drop,
                                *q_knee,
                                x_knee_raw,
                                use_dither,
                                r64,
                            )
                        },
                    );
                    if let Some(cq) = chosen {
                        q_perm[i] = cq;
                        u_q8_perm[i] = (u_odd * 128) >> *b_bits;
                    } else {
                        outlier_mask[i] = true;
                        pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                    }
                }

                let fg_valid: Vec<bool> = (0..n)
                    .map(|i| fg_non_bg[i] && !outlier_mask[i])
                    .collect();
                let mut w = BitWriter::new();
                write_lossy_masks_and_pt(
                    &mut w,
                    base_nodata_valid,
                    has_nodata,
                    nan_payloads,
                    sem_cat_w.as_ref(),
                    allow_lossy_bg,
                    bg_opt,
                    &fg_non_bg,
                    &outlier_mask,
                    &pt_words,
                    eff_shape,
                    dtype,
                    nodata,
                    mask_coding,
                );
                encode_q_adaptive_elem(
                    &mut w,
                    &q_perm,
                    &u_q8_perm,
                    &fg_valid,
                    eff_shape,
                    mask_coding,
                    enable_dither_cond,
                    use_dither,
                    false,
                    effort,
                    None,
                    encode_cascade_q_fn,
                );
                let recon = reconstruct_subchunk_perm_from_fg(
                    n,
                    dtype,
                    nodata,
                    exact_policy.sem_cat_dict,
                    valid_range,
                    use_dither,
                    base_nodata_valid,
                    nan_payloads,
                    &cat_overlay,
                    bg_opt,
                    &fg_non_bg,
                    &outlier_mask,
                    &pt_words,
                    |i| {
                        let r64 = r64_perm.map_or(0, |a| a[i]);
                        compand_dither_recon_raw(
                            dtype,
                            q_perm[i],
                            *scale_sub_bits,
                            *b_bits,
                            drop,
                            *q_knee,
                            x_knee_raw,
                            use_dither,
                            r64,
                        )
                    },
                );
                (w, recon)
            };

            let mut best = build_shot(None);
            if let Some(bg) = bg_cand {
                let wb = build_shot(Some(bg));
                if wb.0.bit_len() < best.0.bit_len() || preserve_zero_in_lossy {
                    best = wb;
                }
            }
            Some(best)
        }

        ChunkLossySpec::IntUniform { step } => {
            let st = *step;
            let bg_cand = select_lossy_background(
                raw_perm,
                nodata_valid,
                dtype,
                dominant_bg,
                preserve_zero_in_lossy,
                use_dither,
            );
            let build_int_uni = |bg_opt: Option<u64>| -> (BitWriter, Vec<u64>) {
                let fg_non_bg: Vec<bool> = (0..n)
                    .map(|i| {
                        nodata_valid[i]
                            && (exact_policy.must_passthrough(dtype, raw_perm[i])
                                || bg_opt != Some(raw_perm[i] & dtype.width_mask()))
                    })
                    .collect();
                let mut q_perm = vec![0i64; n];
                let mut d_vec = vec![0i64; n];
                let mut u_q8_perm = vec![0i64; n];
                let mut outlier_mask = vec![false; n];
                let mut pt_words = Vec::new();
                let default_e = scalar_max_abs_err.unwrap_or(((st - 1) / 2) as f64);

                for i in 0..n {
                    if !fg_non_bg[i] {
                        continue;
                    }
                    let r0 = raw_perm[i] & dtype.width_mask();
                    if exact_policy.must_passthrough(dtype, r0) {
                        outlier_mask[i] = true;
                        pt_words.push(r0);
                        continue;
                    }
                    let d = r64_perm.map_or(0, |a| dither_int_mulhi64(a[i], st));
                    let qi = quantize_int_odd_step(dtype, r0, st, d);
                    let elem_e = elem_max_err_perm.map_or(default_e, |em| em[i]);
                    if let Some(cq) = choose_int_lattice_q(
                        dtype,
                        nodata,
                        exact_policy,
                        r0,
                        qi,
                        st,
                        d,
                        elem_e,
                        reencode_exact,
                        valid_range,
                        use_dither,
                    ) {
                        q_perm[i] = cq;
                        d_vec[i] = d;
                        u_q8_perm[i] = d_to_u_q8(d, st);
                    } else {
                        outlier_mask[i] = true;
                        pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                    }
                }

                let fg_valid: Vec<bool> = (0..n)
                    .map(|i| fg_non_bg[i] && !outlier_mask[i])
                    .collect();
                let mut w = BitWriter::new();
                write_lossy_masks_and_pt(
                    &mut w,
                    base_nodata_valid,
                    has_nodata,
                    nan_payloads,
                    sem_cat_w.as_ref(),
                    allow_lossy_bg,
                    bg_opt,
                    &fg_non_bg,
                    &outlier_mask,
                    &pt_words,
                    eff_shape,
                    dtype,
                    nodata,
                    mask_coding,
                );
                encode_q_adaptive_elem(
                    &mut w,
                    &q_perm,
                    &u_q8_perm,
                    &fg_valid,
                    eff_shape,
                    mask_coding,
                    enable_dither_cond,
                    use_dither,
                    false,
                    effort,
                    None,
                    encode_cascade_q_fn,
                );
                let recon = reconstruct_subchunk_perm_from_fg(
                    n,
                    dtype,
                    nodata,
                    exact_policy.sem_cat_dict,
                    valid_range,
                    use_dither,
                    base_nodata_valid,
                    nan_payloads,
                    &cat_overlay,
                    bg_opt,
                    &fg_non_bg,
                    &outlier_mask,
                    &pt_words,
                    |i| int_dither_recon(dtype, q_perm[i], st, d_vec[i]),
                );
                (w, recon)
            };

            let mut best = build_int_uni(None);
            if let Some(bg) = bg_cand {
                let wb = build_int_uni(Some(bg));
                if wb.0.bit_len() < best.0.bit_len() || preserve_zero_in_lossy {
                    best = wb;
                }
            }
            Some(best)
        }

        ChunkLossySpec::FloatAbsUniform {
            scale_sub_bits,
            b_bits,
        } => {
            let sbits = *scale_sub_bits;
            let bb = *b_bits;
            let two_b_f = (1u64 << bb) as f64;
            let step = raw_float_to_f64(dtype, sbits) * (2.0 * two_b_f);
            let default_e = scalar_max_abs_err.unwrap_or(0.5 * step);
            let bg_cand = select_lossy_background(
                raw_perm,
                nodata_valid,
                dtype,
                dominant_bg,
                preserve_zero_in_lossy,
                use_dither,
            );
            let build_flt_uni = |bg_opt: Option<u64>| -> (BitWriter, Vec<u64>) {
                let fg_non_bg: Vec<bool> = (0..n)
                    .map(|i| {
                        nodata_valid[i]
                            && (exact_policy.must_passthrough(dtype, raw_perm[i])
                                || bg_opt != Some(raw_perm[i] & dtype.width_mask()))
                    })
                    .collect();
                let mut q_perm = vec![0i64; n];
                let mut u_q8_perm = vec![0i64; n];
                let mut outlier_mask = vec![false; n];
                let mut pt_words = Vec::new();

                for i in 0..n {
                    if !fg_non_bg[i] {
                        continue;
                    }
                    let r0 = raw_perm[i] & dtype.width_mask();
                    if exact_policy.must_passthrough(dtype, r0) || !raw_float_is_finite(dtype, r0) {
                        outlier_mask[i] = true;
                        pt_words.push(r0);
                        continue;
                    }
                    let x = raw_float_to_f64(dtype, r0);
                    let r64 = r64_perm.map_or(1u64 << (bb - 1), |a| a[i]);
                    let u_odd = if use_dither {
                        dither_dyadic_odd(r64, bb)
                    } else {
                        0
                    };
                    let qf = (x / step + (u_odd as f64) / (2.0 * two_b_f)).round();
                    if !qf.is_finite() || qf.abs() > (MAX_FLOAT_ABS_Q - 2) as f64 {
                        outlier_mask[i] = true;
                        pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                        continue;
                    }
                    let q0 = qf as i64;
                    let elem_e = elem_max_err_perm.map(|em| em[i]).or(Some(default_e));
                    let chosen = choose_float_lattice_q_reencode_or_bound(
                        dtype,
                        nodata,
                        exact_policy,
                        r0,
                        x,
                        q0,
                        elem_e,
                        reencode_exact,
                        valid_range,
                        use_dither,
                        |cq| {
                            if use_dither {
                                float_abs_dither_recon(dtype, cq, sbits, bb, r64)
                            } else {
                                soft_ieee_mul_i64(cq << (bb + 1), sbits, dtype)
                            }
                        },
                    );
                    if let Some(cq) = chosen {
                        q_perm[i] = cq;
                        u_q8_perm[i] = (u_odd * 128) >> bb;
                    } else {
                        outlier_mask[i] = true;
                        pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                    }
                }

                let fg_valid: Vec<bool> = (0..n)
                    .map(|i| fg_non_bg[i] && !outlier_mask[i])
                    .collect();
                let mut w = BitWriter::new();
                write_lossy_masks_and_pt(
                    &mut w,
                    base_nodata_valid,
                    has_nodata,
                    nan_payloads,
                    sem_cat_w.as_ref(),
                    allow_lossy_bg,
                    bg_opt,
                    &fg_non_bg,
                    &outlier_mask,
                    &pt_words,
                    eff_shape,
                    dtype,
                    nodata,
                    mask_coding,
                );
                encode_q_adaptive_elem(
                    &mut w,
                    &q_perm,
                    &u_q8_perm,
                    &fg_valid,
                    eff_shape,
                    mask_coding,
                    enable_dither_cond,
                    use_dither,
                    false,
                    effort,
                    None,
                    encode_cascade_q_fn,
                );
                let recon = reconstruct_subchunk_perm_from_fg(
                    n,
                    dtype,
                    nodata,
                    exact_policy.sem_cat_dict,
                    valid_range,
                    use_dither,
                    base_nodata_valid,
                    nan_payloads,
                    &cat_overlay,
                    bg_opt,
                    &fg_non_bg,
                    &outlier_mask,
                    &pt_words,
                    |i| {
                        if use_dither {
                            let r64 = r64_perm.map_or(0, |a| a[i]);
                            float_abs_dither_recon(dtype, q_perm[i], sbits, bb, r64)
                        } else {
                            soft_ieee_mul_i64(q_perm[i] << (bb + 1), sbits, dtype)
                        }
                    },
                );
                (w, recon)
            };

            let mut best = build_flt_uni(None);
            if let Some(bg) = bg_cand {
                let wb = build_flt_uni(Some(bg));
                if wb.0.bit_len() < best.0.bit_len() || preserve_zero_in_lossy {
                    best = wb;
                }
            }
            Some(best)
        }

        ChunkLossySpec::ExactSlicesInt { axis, steps } => {
            let elem_steps = per_slice_subchunk_perm(*axis, steps, origin, sc_shape, plan_perm);
            let force_casc = sc_shape.get(*axis).copied().unwrap_or(1) >= 2
                && sc_shape.get(*axis).copied().unwrap_or(1) <= 32;
            let bg_cand = select_lossy_background(
                raw_perm,
                nodata_valid,
                dtype,
                dominant_bg,
                preserve_zero_in_lossy,
                use_dither,
            );
            let build_int_ps = |bg_opt: Option<u64>| -> (BitWriter, Vec<u64>) {
                let fg_non_bg: Vec<bool> = (0..n)
                    .map(|i| {
                        nodata_valid[i]
                            && (exact_policy.must_passthrough(dtype, raw_perm[i])
                                || bg_opt != Some(raw_perm[i] & dtype.width_mask()))
                    })
                    .collect();
                let mut q_perm = vec![0i64; n];
                let mut d_vec = vec![0i64; n];
                let mut u_q8_perm = vec![0i64; n];
                let mut outlier_mask = vec![false; n];
                let mut pt_words = Vec::new();

                for i in 0..n {
                    if !fg_non_bg[i] {
                        continue;
                    }
                    let r0 = raw_perm[i] & dtype.width_mask();
                    if exact_policy.must_passthrough(dtype, r0) {
                        outlier_mask[i] = true;
                        pt_words.push(r0);
                        continue;
                    }
                    let st = elem_steps[i];
                    if st <= 1 {
                        let r_clamped = finalize_lossy_fg_raw(
                            dtype,
                            nodata,
                            exact_policy.sem_cat_dict,
                            valid_range,
                            use_dither,
                            r0,
                        );
                        if exact_policy.is_forbidden_recon(dtype, nodata, r_clamped)
                            || (reencode_exact && r_clamped != r0)
                        {
                            outlier_mask[i] = true;
                            pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                        } else {
                            q_perm[i] = int_raw_to_signed(dtype, r0);
                        }
                    } else {
                        let d = r64_perm.map_or(0, |a| dither_int_mulhi64(a[i], st));
                        let qi = quantize_int_odd_step(dtype, r0, st, d);
                        let default_e = ((st - 1) / 2) as f64;
                        let elem_e = elem_max_err_perm.map_or(default_e, |em| em[i]);
                        if let Some(cq) = choose_int_lattice_q(
                            dtype,
                            nodata,
                            exact_policy,
                            r0,
                            qi,
                            st,
                            d,
                            elem_e,
                            reencode_exact,
                            valid_range,
                            use_dither,
                        ) {
                            q_perm[i] = cq;
                            d_vec[i] = d;
                            u_q8_perm[i] = d_to_u_q8(d, st);
                        } else {
                            outlier_mask[i] = true;
                            pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                        }
                    }
                }

                let fg_valid: Vec<bool> = (0..n)
                    .map(|i| fg_non_bg[i] && !outlier_mask[i])
                    .collect();
                let mut w = BitWriter::new();
                write_lossy_masks_and_pt(
                    &mut w,
                    base_nodata_valid,
                    has_nodata,
                    nan_payloads,
                    sem_cat_w.as_ref(),
                    allow_lossy_bg,
                    bg_opt,
                    &fg_non_bg,
                    &outlier_mask,
                    &pt_words,
                    eff_shape,
                    dtype,
                    nodata,
                    mask_coding,
                );
                encode_q_adaptive_elem(
                    &mut w,
                    &q_perm,
                    &u_q8_perm,
                    &fg_valid,
                    eff_shape,
                    mask_coding,
                    enable_dither_cond,
                    use_dither,
                    force_casc,
                    effort,
                    None,
                    encode_cascade_q_fn,
                );
                let recon = reconstruct_subchunk_perm_from_fg(
                    n,
                    dtype,
                    nodata,
                    exact_policy.sem_cat_dict,
                    valid_range,
                    use_dither,
                    base_nodata_valid,
                    nan_payloads,
                    &cat_overlay,
                    bg_opt,
                    &fg_non_bg,
                    &outlier_mask,
                    &pt_words,
                    |i| {
                        let st = elem_steps[i];
                        if st <= 1 {
                            int_signed_to_raw(dtype, q_perm[i])
                        } else {
                            int_dither_recon(dtype, q_perm[i], st, d_vec[i])
                        }
                    },
                );
                (w, recon)
            };

            let mut best = build_int_ps(None);
            if let Some(bg) = bg_cand {
                let wb = build_int_ps(Some(bg));
                if wb.0.bit_len() < best.0.bit_len() || preserve_zero_in_lossy {
                    best = wb;
                }
            }
            Some(best)
        }

        ChunkLossySpec::ExactSlicesFloat { axis, scales } => {
            let elem_scales = per_slice_subchunk_perm(*axis, scales, origin, sc_shape, plan_perm);
            let force_casc = sc_shape.get(*axis).copied().unwrap_or(1) >= 2
                && sc_shape.get(*axis).copied().unwrap_or(1) <= 32;
            let bg_cand = select_lossy_background(
                raw_perm,
                nodata_valid,
                dtype,
                dominant_bg,
                preserve_zero_in_lossy,
                use_dither,
            );
            let build_flt_ps = |bg_opt: Option<u64>| -> (BitWriter, Vec<u64>) {
                let fg_non_bg: Vec<bool> = (0..n)
                    .map(|i| {
                        nodata_valid[i]
                            && (exact_policy.must_passthrough(dtype, raw_perm[i])
                                || bg_opt != Some(raw_perm[i] & dtype.width_mask()))
                    })
                    .collect();
                let mut q_perm = vec![0i64; n];
                let mut u_q8_perm = vec![0i64; n];
                let mut outlier_mask = vec![false; n];
                let mut pt_words = Vec::new();

                for i in 0..n {
                    if !fg_non_bg[i] {
                        continue;
                    }
                    let r0 = raw_perm[i] & dtype.width_mask();
                    let Some((sbits, bb)) = elem_scales[i] else {
                        outlier_mask[i] = true;
                        pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                        continue;
                    };
                    if exact_policy.must_passthrough(dtype, r0) || !raw_float_is_finite(dtype, r0) {
                        outlier_mask[i] = true;
                        pt_words.push(r0);
                        continue;
                    }
                    let two_b_f = (1u64 << bb) as f64;
                    let step = raw_float_to_f64(dtype, sbits) * (2.0 * two_b_f);
                    let default_e = 0.5 * step;
                    let x = raw_float_to_f64(dtype, r0);
                    let r64 = r64_perm.map_or(1u64 << (bb - 1), |a| a[i]);
                    let u_odd = if use_dither {
                        dither_dyadic_odd(r64, bb)
                    } else {
                        0
                    };
                    let qf = (x / step + (u_odd as f64) / (2.0 * two_b_f)).round();
                    if !qf.is_finite() || qf.abs() > (MAX_FLOAT_ABS_Q - 2) as f64 {
                        outlier_mask[i] = true;
                        pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                        continue;
                    }
                    let q0 = qf as i64;
                    let elem_e = elem_max_err_perm.map(|em| em[i]).or(Some(default_e));
                    let chosen = choose_float_lattice_q_reencode_or_bound(
                        dtype,
                        nodata,
                        exact_policy,
                        r0,
                        x,
                        q0,
                        elem_e,
                        reencode_exact,
                        valid_range,
                        use_dither,
                        |cq| {
                            if use_dither {
                                float_abs_dither_recon(dtype, cq, sbits, bb, r64)
                            } else {
                                soft_ieee_mul_i64(cq << (bb + 1), sbits, dtype)
                            }
                        },
                    );
                    if let Some(cq) = chosen {
                        q_perm[i] = cq;
                        u_q8_perm[i] = (u_odd * 128) >> bb;
                    } else {
                        outlier_mask[i] = true;
                        pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                    }
                }

                let fg_valid: Vec<bool> = (0..n)
                    .map(|i| fg_non_bg[i] && !outlier_mask[i])
                    .collect();
                let mut w = BitWriter::new();
                write_lossy_masks_and_pt(
                    &mut w,
                    base_nodata_valid,
                    has_nodata,
                    nan_payloads,
                    sem_cat_w.as_ref(),
                    allow_lossy_bg,
                    bg_opt,
                    &fg_non_bg,
                    &outlier_mask,
                    &pt_words,
                    eff_shape,
                    dtype,
                    nodata,
                    mask_coding,
                );
                encode_q_adaptive_elem(
                    &mut w,
                    &q_perm,
                    &u_q8_perm,
                    &fg_valid,
                    eff_shape,
                    mask_coding,
                    enable_dither_cond,
                    use_dither,
                    force_casc,
                    effort,
                    None,
                    encode_cascade_q_fn,
                );
                let recon = reconstruct_subchunk_perm_from_fg(
                    n,
                    dtype,
                    nodata,
                    exact_policy.sem_cat_dict,
                    valid_range,
                    use_dither,
                    base_nodata_valid,
                    nan_payloads,
                    &cat_overlay,
                    bg_opt,
                    &fg_non_bg,
                    &outlier_mask,
                    &pt_words,
                    |i| {
                        let Some((sb, bb)) = elem_scales[i] else {
                            return 0;
                        };
                        if use_dither {
                            let r64 = r64_perm.map_or(0, |a| a[i]);
                            float_abs_dither_recon(dtype, q_perm[i], sb, bb, r64)
                        } else {
                            soft_ieee_mul_i64(q_perm[i] << (bb + 1), sb, dtype)
                        }
                    },
                );
                (w, recon)
            };

            let mut best = build_flt_ps(None);
            if let Some(bg) = bg_cand {
                let wb = build_flt_ps(Some(bg));
                if wb.0.bit_len() < best.0.bit_len() || preserve_zero_in_lossy {
                    best = wb;
                }
            }
            Some(best)
        }

        ChunkLossySpec::SmoothKnotInt {
            axis_modes,
            knot_shape,
            knot_strides,
            knots,
            base_half,
        } => {
            let q4_levels = eval_subchunk_knot_levels_perm(
                axis_modes,
                knot_shape,
                knot_strides,
                knots,
                origin,
                sc_shape,
                plan_perm,
            );
            let elem_steps: Vec<u64> = q4_levels
                .iter()
                .map(|&lv| int_q4_step(dtype, *base_half, lv))
                .collect();
            let bg_cand = select_lossy_background(
                raw_perm,
                nodata_valid,
                dtype,
                dominant_bg,
                preserve_zero_in_lossy,
                use_dither,
            );
            let build_knot_int = |bg_opt: Option<u64>| -> (BitWriter, Vec<u64>) {
                let fg_non_bg: Vec<bool> = (0..n)
                    .map(|i| {
                        nodata_valid[i]
                            && (exact_policy.must_passthrough(dtype, raw_perm[i])
                                || bg_opt != Some(raw_perm[i] & dtype.width_mask()))
                    })
                    .collect();
                let mut q_perm = vec![0i64; n];
                let mut d_vec = vec![0i64; n];
                let mut u_q8_perm = vec![0i64; n];
                let mut outlier_mask = vec![false; n];
                let mut pt_words = Vec::new();

                for i in 0..n {
                    if !fg_non_bg[i] {
                        continue;
                    }
                    let r0 = raw_perm[i] & dtype.width_mask();
                    if exact_policy.must_passthrough(dtype, r0) {
                        outlier_mask[i] = true;
                        pt_words.push(r0);
                        continue;
                    }
                    let st = elem_steps[i];
                    if st <= 1 {
                        let r_clamped = finalize_lossy_fg_raw(
                            dtype,
                            nodata,
                            exact_policy.sem_cat_dict,
                            valid_range,
                            use_dither,
                            r0,
                        );
                        if exact_policy.is_forbidden_recon(dtype, nodata, r_clamped)
                            || (reencode_exact && r_clamped != r0)
                        {
                            outlier_mask[i] = true;
                            pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                        } else {
                            q_perm[i] = int_raw_to_signed(dtype, r0);
                        }
                    } else {
                        let d = r64_perm.map_or(0, |a| dither_int_mulhi64(a[i], st));
                        let qi = quantize_int_odd_step(dtype, r0, st, d);
                        let default_e = ((st - 1) / 2) as f64;
                        let elem_e = elem_max_err_perm.map_or(default_e, |em| em[i]);
                        if let Some(cq) = choose_int_lattice_q(
                            dtype,
                            nodata,
                            exact_policy,
                            r0,
                            qi,
                            st,
                            d,
                            elem_e,
                            reencode_exact,
                            valid_range,
                            use_dither,
                        ) {
                            q_perm[i] = cq;
                            d_vec[i] = d;
                            u_q8_perm[i] = d_to_u_q8(d, st);
                        } else {
                            outlier_mask[i] = true;
                            pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                        }
                    }
                }

                let fg_valid: Vec<bool> = (0..n)
                    .map(|i| fg_non_bg[i] && !outlier_mask[i])
                    .collect();
                let first_st = elem_steps
                    .iter()
                    .zip(fg_valid.iter())
                    .find_map(|(&st, &ok)| ok.then_some(st));
                let is_uniform_tile = elem_steps
                    .iter()
                    .zip(fg_valid.iter())
                    .all(|(&st, &ok)| !ok || Some(st) == first_st);
                let elem_scale = if is_uniform_tile {
                    None
                } else {
                    Some(DitherElemScale::IntStep {
                        dtype,
                        steps: &elem_steps,
                        d_vec: &d_vec,
                    })
                };

                let mut w = BitWriter::new();
                write_lossy_masks_and_pt(
                    &mut w,
                    base_nodata_valid,
                    has_nodata,
                    nan_payloads,
                    sem_cat_w.as_ref(),
                    allow_lossy_bg,
                    bg_opt,
                    &fg_non_bg,
                    &outlier_mask,
                    &pt_words,
                    eff_shape,
                    dtype,
                    nodata,
                    mask_coding,
                );
                encode_q_adaptive_elem(
                    &mut w,
                    &q_perm,
                    &u_q8_perm,
                    &fg_valid,
                    eff_shape,
                    mask_coding,
                    enable_dither_cond,
                    use_dither,
                    false,
                    effort,
                    elem_scale,
                    encode_cascade_q_fn,
                );
                let recon = reconstruct_subchunk_perm_from_fg(
                    n,
                    dtype,
                    nodata,
                    exact_policy.sem_cat_dict,
                    valid_range,
                    use_dither,
                    base_nodata_valid,
                    nan_payloads,
                    &cat_overlay,
                    bg_opt,
                    &fg_non_bg,
                    &outlier_mask,
                    &pt_words,
                    |i| {
                        let st = elem_steps[i];
                        if st <= 1 {
                            int_signed_to_raw(dtype, q_perm[i])
                        } else {
                            int_dither_recon(dtype, q_perm[i], st, d_vec[i])
                        }
                    },
                );
                (w, recon)
            };

            let mut best = build_knot_int(None);
            if let Some(bg) = bg_cand {
                let wb = build_knot_int(Some(bg));
                if wb.0.bit_len() < best.0.bit_len() || preserve_zero_in_lossy {
                    best = wb;
                }
            }
            Some(best)
        }

        ChunkLossySpec::SmoothKnotFloat {
            axis_modes,
            knot_shape,
            knot_strides,
            knots,
            base_sbits,
            b_bits,
        } => {
            let q4_levels = eval_subchunk_knot_levels_perm(
                axis_modes,
                knot_shape,
                knot_strides,
                knots,
                origin,
                sc_shape,
                plan_perm,
            );
            let m = dtype.mantissa_bits();
            let r0_q4 = ((*base_sbits >> (m - 4)) & 15) as u8;
            let bb = *b_bits;
            let two_b_f = (1u64 << bb) as f64;
            let bg_cand = select_lossy_background(
                raw_perm,
                nodata_valid,
                dtype,
                dominant_bg,
                preserve_zero_in_lossy,
                use_dither,
            );
            let build_knot_flt = |bg_opt: Option<u64>| -> (BitWriter, Vec<u64>) {
                let fg_non_bg: Vec<bool> = (0..n)
                    .map(|i| {
                        nodata_valid[i]
                            && (exact_policy.must_passthrough(dtype, raw_perm[i])
                                || bg_opt != Some(raw_perm[i] & dtype.width_mask()))
                    })
                    .collect();
                let mut q_perm = vec![0i64; n];
                let mut u_q8_perm = vec![0i64; n];
                let mut outlier_mask = vec![false; n];
                let mut pt_words = Vec::new();

                for i in 0..n {
                    if !fg_non_bg[i] {
                        continue;
                    }
                    let r0 = raw_perm[i] & dtype.width_mask();
                    if exact_policy.must_passthrough(dtype, r0) || !raw_float_is_finite(dtype, r0) {
                        outlier_mask[i] = true;
                        pt_words.push(r0);
                        continue;
                    }
                    let lv = q4_levels[i];
                    let sbits = float_q4_sbits(dtype, *base_sbits, lv);
                    let step = float_q4_step_f64(dtype, *base_sbits, bb, lv);
                    let default_e = 0.5 * step;
                    let x = raw_float_to_f64(dtype, r0);
                    let r64 = r64_perm.map_or(1u64 << (bb - 1), |a| a[i]);
                    let u_odd = if use_dither {
                        dither_dyadic_odd(r64, bb)
                    } else {
                        0
                    };
                    let qf = (x / step + (u_odd as f64) / (2.0 * two_b_f)).round();
                    if !qf.is_finite() || qf.abs() > (MAX_FLOAT_ABS_Q - 2) as f64 {
                        outlier_mask[i] = true;
                        pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                        continue;
                    }
                    let q0 = qf as i64;
                    let elem_e = elem_max_err_perm.map(|em| em[i]).or(Some(default_e));
                    let chosen = choose_float_lattice_q_reencode_or_bound(
                        dtype,
                        nodata,
                        exact_policy,
                        r0,
                        x,
                        q0,
                        elem_e,
                        reencode_exact,
                        valid_range,
                        use_dither,
                        |cq| {
                            if use_dither {
                                float_abs_dither_recon(dtype, cq, sbits, bb, r64)
                            } else {
                                soft_ieee_mul_i64(cq << (bb + 1), sbits, dtype)
                            }
                        },
                    );
                    if let Some(cq) = chosen {
                        q_perm[i] = cq;
                        u_q8_perm[i] = (u_odd * 128) >> bb;
                    } else {
                        outlier_mask[i] = true;
                        pt_words.push(clamp_raw_to_valid_range(dtype, r0, valid_range));
                    }
                }

                let fg_valid: Vec<bool> = (0..n)
                    .map(|i| fg_non_bg[i] && !outlier_mask[i])
                    .collect();
                let first_lv = q4_levels
                    .iter()
                    .zip(fg_valid.iter())
                    .find_map(|(&lv, &ok)| ok.then_some(lv));
                let is_uniform_tile = q4_levels
                    .iter()
                    .zip(fg_valid.iter())
                    .all(|(&lv, &ok)| !ok || Some(lv) == first_lv);
                let elem_scale = if is_uniform_tile {
                    None
                } else {
                    Some(DitherElemScale::FloatQ4 {
                        q4_levels: &q4_levels,
                        r0: r0_q4,
                    })
                };

                let mut w = BitWriter::new();
                write_lossy_masks_and_pt(
                    &mut w,
                    base_nodata_valid,
                    has_nodata,
                    nan_payloads,
                    sem_cat_w.as_ref(),
                    allow_lossy_bg,
                    bg_opt,
                    &fg_non_bg,
                    &outlier_mask,
                    &pt_words,
                    eff_shape,
                    dtype,
                    nodata,
                    mask_coding,
                );
                encode_q_adaptive_elem(
                    &mut w,
                    &q_perm,
                    &u_q8_perm,
                    &fg_valid,
                    eff_shape,
                    mask_coding,
                    enable_dither_cond,
                    use_dither,
                    false,
                    effort,
                    elem_scale,
                    encode_cascade_q_fn,
                );
                let recon = reconstruct_subchunk_perm_from_fg(
                    n,
                    dtype,
                    nodata,
                    exact_policy.sem_cat_dict,
                    valid_range,
                    use_dither,
                    base_nodata_valid,
                    nan_payloads,
                    &cat_overlay,
                    bg_opt,
                    &fg_non_bg,
                    &outlier_mask,
                    &pt_words,
                    |i| {
                        let sbits = float_q4_sbits(dtype, *base_sbits, q4_levels[i]);
                        if use_dither {
                            let r64 = r64_perm.map_or(0, |a| a[i]);
                            float_abs_dither_recon(dtype, q_perm[i], sbits, bb, r64)
                        } else {
                            soft_ieee_mul_i64(q_perm[i] << (bb + 1), sbits, dtype)
                        }
                    },
                );
                (w, recon)
            };

            let mut best = build_knot_flt(None);
            if let Some(bg) = bg_cand {
                let wb = build_knot_flt(Some(bg));
                if wb.0.bit_len() < best.0.bit_len() || preserve_zero_in_lossy {
                    best = wb;
                }
            }
            Some(best)
        }
    }
}

/// Pure-integer FPU-free decoder for all lossy sub-chunks under `ChunkLossySpec`,
/// optionally returning unclipped `i128` signed reconstructions on foreground dithered integer
/// elements (`want_wide_int == true && valid_range.is_none()`) for unbiased wide `decode_array_as`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn decode_lossy_subchunk_ext(
    reader: &mut BitReader<'_>,
    n: usize,
    origin: &[usize],
    sc_shape: &[usize],
    plan_perm: &[usize],
    eff_shape: &[usize],
    dtype: Dtype,
    nodata: NodataValue,
    spec: &ChunkLossySpec,
    valid_range: ResolvedValidRange,
    allow_lossy_bg: bool,
    sem_cat_dict: Option<&ChunkCategoricalDict>,
    r64_perm: Option<&[u64]>,
    want_wide_int: bool,
    decode_cascade_q_fn: &dyn Fn(&mut BitReader<'_>, &[bool], u32) -> Result<Vec<i64>, LpcodecError>,
) -> Result<(Vec<u64>, Option<Vec<Option<i128>>>), LpcodecError> {
    let use_dither = r64_perm.is_some();
    let (nodata_valid, all_canon, nan_payloads, cat_overlay, bg_raw, fg_non_bg, outlier_mask, pt_words) =
        read_lossy_masks_and_pt(
            reader,
            n,
            eff_shape,
            dtype,
            nodata,
            allow_lossy_bg,
            sem_cat_dict,
        )?;
    let fg_valid: Vec<bool> = (0..n).map(|i| fg_non_bg[i] && !outlier_mask[i]).collect();

    match spec {
        ChunkLossySpec::FloatRel { keepbits, .. } => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidHeader("float_rel on integer dtype"));
            }
            let r64s = r64_perm.ok_or(LpcodecError::InvalidHeader(
                "missing chunk_key for dithered float_rel subchunk",
            ))?;
            let m = dtype.mantissa_bits();
            let drop = m - *keepbits;
            let q_width = dtype.bit_width() - drop;
            let q_perm = decode_cascade_q_fn(reader, &fg_valid, q_width)?;
            let mag_mask_s = (1u64 << (q_width - 1)) - 1;
            let sign_shift = dtype.bit_width() - 1;
            let raw_out = assemble_lossy_output(
                n,
                dtype,
                nodata,
                sem_cat_dict,
                valid_range,
                true,
                &nodata_valid,
                all_canon,
                &nan_payloads,
                &cat_overlay,
                bg_raw,
                &fg_non_bg,
                &outlier_mask,
                &pt_words,
                |i| {
                    let v = q_perm[i];
                    let wire = if v >= 0 {
                        ((v as u64) & mag_mask_s) << drop
                    } else {
                        (1u64 << sign_shift) | (((!v) as u64 & mag_mask_s) << drop)
                    };
                    float_rel_dither_recon(dtype, nodata, wire, drop, r64s[i])
                },
            )?;
            Ok((raw_out, None))
        }

        ChunkLossySpec::FloatShotCompand {
            scale_sub_bits,
            b_bits,
            keepbits,
            q_knee,
        } => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidHeader("shot_compand on integer dtype"));
            }
            let m = dtype.mantissa_bits();
            let drop = m - *keepbits;
            let mag_mask = (1u64 << (dtype.bit_width() - 1)) - 1;
            let x_knee_raw =
                soft_ieee_mul_i64(*q_knee << (*b_bits + 1), *scale_sub_bits, dtype) & mag_mask;
            let two_b_i = 1i64 << *b_bits;
            let mut u_q8_perm = vec![0i64; n];
            if let Some(r64s) = r64_perm {
                for i in 0..n {
                    if fg_valid[i] {
                        let u_odd = 2 * ((r64s[i] >> (64 - *b_bits)) as i64) + 1 - two_b_i;
                        u_q8_perm[i] = (u_odd * 128) >> *b_bits;
                    }
                }
            }
            let q_perm = decode_q_adaptive_elem(
                reader,
                &u_q8_perm,
                &fg_valid,
                eff_shape,
                None,
                decode_cascade_q_fn,
            )?;
            let raw_out = assemble_lossy_output(
                n,
                dtype,
                nodata,
                sem_cat_dict,
                valid_range,
                use_dither,
                &nodata_valid,
                all_canon,
                &nan_payloads,
                &cat_overlay,
                bg_raw,
                &fg_non_bg,
                &outlier_mask,
                &pt_words,
                |i| {
                    let r64 = r64_perm.map_or(0, |a| a[i]);
                    compand_dither_recon_raw(
                        dtype,
                        q_perm[i],
                        *scale_sub_bits,
                        *b_bits,
                        drop,
                        *q_knee,
                        x_knee_raw,
                        use_dither,
                        r64,
                    )
                },
            )?;
            Ok((raw_out, None))
        }

        ChunkLossySpec::IntUniform { step } => {
            if dtype.is_float() {
                return Err(LpcodecError::InvalidHeader("int_uniform on float dtype"));
            }
            let st = *step;
            let mut d_vec = vec![0i64; n];
            let mut u_q8_perm = vec![0i64; n];
            if let Some(r64s) = r64_perm {
                for i in 0..n {
                    if fg_valid[i] {
                        let d = dither_int_mulhi64(r64s[i], st);
                        d_vec[i] = d;
                        u_q8_perm[i] = d_to_u_q8(d, st);
                    }
                }
            }
            let q_perm = decode_q_adaptive_elem(
                reader,
                &u_q8_perm,
                &fg_valid,
                eff_shape,
                None,
                decode_cascade_q_fn,
            )?;
            let wide_opt = if want_wide_int && valid_range.is_none() && use_dither && st >= 3 {
                Some(
                    (0..n)
                        .map(|i| {
                            fg_valid[i]
                                .then(|| int_dither_recon_wide(dtype, q_perm[i], st, d_vec[i]))
                        })
                        .collect(),
                )
            } else {
                None
            };
            let raw_out = assemble_lossy_output(
                n,
                dtype,
                nodata,
                sem_cat_dict,
                valid_range,
                use_dither,
                &nodata_valid,
                all_canon,
                &nan_payloads,
                &cat_overlay,
                bg_raw,
                &fg_non_bg,
                &outlier_mask,
                &pt_words,
                |i| int_dither_recon(dtype, q_perm[i], st, d_vec[i]),
            )?;
            Ok((raw_out, wide_opt))
        }

        ChunkLossySpec::FloatAbsUniform {
            scale_sub_bits,
            b_bits,
        } => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidHeader("float_abs on integer dtype"));
            }
            let sbits = *scale_sub_bits;
            let bb = *b_bits;
            let mut u_q8_perm = vec![0i64; n];
            if let Some(r64s) = r64_perm {
                for i in 0..n {
                    if fg_valid[i] {
                        let u_odd = dither_dyadic_odd(r64s[i], bb);
                        u_q8_perm[i] = (u_odd * 128) >> bb;
                    }
                }
            }
            let q_perm = decode_q_adaptive_elem(
                reader,
                &u_q8_perm,
                &fg_valid,
                eff_shape,
                None,
                decode_cascade_q_fn,
            )?;
            let raw_out = assemble_lossy_output(
                n,
                dtype,
                nodata,
                sem_cat_dict,
                valid_range,
                use_dither,
                &nodata_valid,
                all_canon,
                &nan_payloads,
                &cat_overlay,
                bg_raw,
                &fg_non_bg,
                &outlier_mask,
                &pt_words,
                |i| {
                    if use_dither {
                        let r64 = r64_perm.map_or(0, |a| a[i]);
                        float_abs_dither_recon(dtype, q_perm[i], sbits, bb, r64)
                    } else {
                        soft_ieee_mul_i64(q_perm[i] << (bb + 1), sbits, dtype)
                    }
                },
            )?;
            Ok((raw_out, None))
        }

        ChunkLossySpec::ExactSlicesInt { axis, steps } => {
            if dtype.is_float() {
                return Err(LpcodecError::InvalidHeader(
                    "exact_slices_int on float dtype",
                ));
            }
            let elem_steps = per_slice_subchunk_perm(*axis, steps, origin, sc_shape, plan_perm);
            let mut d_vec = vec![0i64; n];
            let mut u_q8_perm = vec![0i64; n];
            if let Some(r64s) = r64_perm {
                for i in 0..n {
                    if fg_valid[i] && elem_steps[i] >= 3 {
                        let d = dither_int_mulhi64(r64s[i], elem_steps[i]);
                        d_vec[i] = d;
                        u_q8_perm[i] = d_to_u_q8(d, elem_steps[i]);
                    }
                }
            }
            let q_perm = decode_q_adaptive_elem(
                reader,
                &u_q8_perm,
                &fg_valid,
                eff_shape,
                None,
                decode_cascade_q_fn,
            )?;
            let wide_opt = if want_wide_int && valid_range.is_none() && use_dither {
                Some(
                    (0..n)
                        .map(|i| {
                            (fg_valid[i] && elem_steps[i] >= 3).then(|| {
                                int_dither_recon_wide(dtype, q_perm[i], elem_steps[i], d_vec[i])
                            })
                        })
                        .collect(),
                )
            } else {
                None
            };
            let raw_out = assemble_lossy_output(
                n,
                dtype,
                nodata,
                sem_cat_dict,
                valid_range,
                use_dither,
                &nodata_valid,
                all_canon,
                &nan_payloads,
                &cat_overlay,
                bg_raw,
                &fg_non_bg,
                &outlier_mask,
                &pt_words,
                |i| {
                    let st = elem_steps[i];
                    if st <= 1 {
                        int_signed_to_raw(dtype, q_perm[i])
                    } else {
                        int_dither_recon(dtype, q_perm[i], st, d_vec[i])
                    }
                },
            )?;
            Ok((raw_out, wide_opt))
        }

        ChunkLossySpec::ExactSlicesFloat { axis, scales } => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidHeader(
                    "exact_slices_float on integer dtype",
                ));
            }
            let elem_scales = per_slice_subchunk_perm(*axis, scales, origin, sc_shape, plan_perm);
            let mut u_q8_perm = vec![0i64; n];
            if let Some(r64s) = r64_perm {
                for i in 0..n {
                    if fg_valid[i]
                        && let Some((_, bb)) = elem_scales[i]
                    {
                        let u_odd = dither_dyadic_odd(r64s[i], bb);
                        u_q8_perm[i] = (u_odd * 128) >> bb;
                    }
                }
            }
            let q_perm = decode_q_adaptive_elem(
                reader,
                &u_q8_perm,
                &fg_valid,
                eff_shape,
                None,
                decode_cascade_q_fn,
            )?;
            let raw_out = assemble_lossy_output(
                n,
                dtype,
                nodata,
                sem_cat_dict,
                valid_range,
                use_dither,
                &nodata_valid,
                all_canon,
                &nan_payloads,
                &cat_overlay,
                bg_raw,
                &fg_non_bg,
                &outlier_mask,
                &pt_words,
                |i| {
                    let Some((sb, bb)) = elem_scales[i] else {
                        return 0;
                    };
                    if use_dither {
                        let r64 = r64_perm.map_or(0, |a| a[i]);
                        float_abs_dither_recon(dtype, q_perm[i], sb, bb, r64)
                    } else {
                        soft_ieee_mul_i64(q_perm[i] << (bb + 1), sb, dtype)
                    }
                },
            )?;
            Ok((raw_out, None))
        }

        ChunkLossySpec::SmoothKnotInt {
            axis_modes,
            knot_shape,
            knot_strides,
            knots,
            base_half,
        } => {
            if dtype.is_float() {
                return Err(LpcodecError::InvalidHeader(
                    "smooth_knot_int on float dtype",
                ));
            }
            let q4_levels = eval_subchunk_knot_levels_perm(
                axis_modes,
                knot_shape,
                knot_strides,
                knots,
                origin,
                sc_shape,
                plan_perm,
            );
            let elem_steps: Vec<u64> = q4_levels
                .iter()
                .map(|&lv| int_q4_step(dtype, *base_half, lv))
                .collect();
            let mut d_vec = vec![0i64; n];
            let mut u_q8_perm = vec![0i64; n];
            if let Some(r64s) = r64_perm {
                for i in 0..n {
                    if fg_valid[i] && elem_steps[i] >= 3 {
                        let d = dither_int_mulhi64(r64s[i], elem_steps[i]);
                        d_vec[i] = d;
                        u_q8_perm[i] = d_to_u_q8(d, elem_steps[i]);
                    }
                }
            }
            let first_st = elem_steps
                .iter()
                .zip(fg_valid.iter())
                .find_map(|(&st, &ok)| ok.then_some(st));
            let is_uniform_tile = elem_steps
                .iter()
                .zip(fg_valid.iter())
                .all(|(&st, &ok)| !ok || Some(st) == first_st);
            let elem_scale = if is_uniform_tile {
                None
            } else {
                Some(DitherElemScale::IntStep {
                    dtype,
                    steps: &elem_steps,
                    d_vec: &d_vec,
                })
            };
            let q_perm = decode_q_adaptive_elem(
                reader,
                &u_q8_perm,
                &fg_valid,
                eff_shape,
                elem_scale,
                decode_cascade_q_fn,
            )?;
            let wide_opt = if want_wide_int && valid_range.is_none() && use_dither {
                Some(
                    (0..n)
                        .map(|i| {
                            (fg_valid[i] && elem_steps[i] >= 3).then(|| {
                                int_dither_recon_wide(dtype, q_perm[i], elem_steps[i], d_vec[i])
                            })
                        })
                        .collect(),
                )
            } else {
                None
            };
            let raw_out = assemble_lossy_output(
                n,
                dtype,
                nodata,
                sem_cat_dict,
                valid_range,
                use_dither,
                &nodata_valid,
                all_canon,
                &nan_payloads,
                &cat_overlay,
                bg_raw,
                &fg_non_bg,
                &outlier_mask,
                &pt_words,
                |i| {
                    let st = elem_steps[i];
                    if st <= 1 {
                        int_signed_to_raw(dtype, q_perm[i])
                    } else {
                        int_dither_recon(dtype, q_perm[i], st, d_vec[i])
                    }
                },
            )?;
            Ok((raw_out, wide_opt))
        }

        ChunkLossySpec::SmoothKnotFloat {
            axis_modes,
            knot_shape,
            knot_strides,
            knots,
            base_sbits,
            b_bits,
        } => {
            if !dtype.is_float() {
                return Err(LpcodecError::InvalidHeader(
                    "smooth_knot_float on integer dtype",
                ));
            }
            let q4_levels = eval_subchunk_knot_levels_perm(
                axis_modes,
                knot_shape,
                knot_strides,
                knots,
                origin,
                sc_shape,
                plan_perm,
            );
            let m = dtype.mantissa_bits();
            let r0_q4 = ((*base_sbits >> (m - 4)) & 15) as u8;
            let bb = *b_bits;
            let mut u_q8_perm = vec![0i64; n];
            if let Some(r64s) = r64_perm {
                for i in 0..n {
                    if fg_valid[i] {
                        let u_odd = dither_dyadic_odd(r64s[i], bb);
                        u_q8_perm[i] = (u_odd * 128) >> bb;
                    }
                }
            }
            let first_lv = q4_levels
                .iter()
                .zip(fg_valid.iter())
                .find_map(|(&lv, &ok)| ok.then_some(lv));
            let is_uniform_tile = q4_levels
                .iter()
                .zip(fg_valid.iter())
                .all(|(&lv, &ok)| !ok || Some(lv) == first_lv);
            let elem_scale = if is_uniform_tile {
                None
            } else {
                Some(DitherElemScale::FloatQ4 {
                    q4_levels: &q4_levels,
                    r0: r0_q4,
                })
            };
            let q_perm = decode_q_adaptive_elem(
                reader,
                &u_q8_perm,
                &fg_valid,
                eff_shape,
                elem_scale,
                decode_cascade_q_fn,
            )?;
            let raw_out = assemble_lossy_output(
                n,
                dtype,
                nodata,
                sem_cat_dict,
                valid_range,
                use_dither,
                &nodata_valid,
                all_canon,
                &nan_payloads,
                &cat_overlay,
                bg_raw,
                &fg_non_bg,
                &outlier_mask,
                &pt_words,
                |i| {
                    let sbits = float_q4_sbits(dtype, *base_sbits, q4_levels[i]);
                    if use_dither {
                        let r64 = r64_perm.map_or(0, |a| a[i]);
                        float_abs_dither_recon(dtype, q_perm[i], sbits, bb, r64)
                    } else {
                        soft_ieee_mul_i64(q_perm[i] << (bb + 1), sbits, dtype)
                    }
                },
            )?;
            Ok((raw_out, None))
        }
    }
}

/// Pure-integer FPU-free decoder for native-dtype output (`want_wide_int = false`).
#[allow(clippy::too_many_arguments)]
pub fn decode_lossy_subchunk(
    reader: &mut BitReader<'_>,
    n: usize,
    origin: &[usize],
    sc_shape: &[usize],
    plan_perm: &[usize],
    eff_shape: &[usize],
    dtype: Dtype,
    nodata: NodataValue,
    spec: &ChunkLossySpec,
    valid_range: ResolvedValidRange,
    allow_lossy_bg: bool,
    sem_cat_dict: Option<&ChunkCategoricalDict>,
    r64_perm: Option<&[u64]>,
    decode_cascade_q_fn: &dyn Fn(&mut BitReader<'_>, &[bool], u32) -> Result<Vec<i64>, LpcodecError>,
) -> Result<Vec<u64>, LpcodecError> {
    Ok(decode_lossy_subchunk_ext(
        reader,
        n,
        origin,
        sc_shape,
        plan_perm,
        eff_shape,
        dtype,
        nodata,
        spec,
        valid_range,
        allow_lossy_bg,
        sem_cat_dict,
        r64_perm,
        false,
        decode_cascade_q_fn,
    )?
    .0)
}

/// Extract a sub-chunk's per-element `max_error` values from a broadcastable `f64` little-endian map
/// `(map_le, map_shape)` (`scale` = `1.0` for `max_error_map`, `0.5 * step_over_sigma` for `sigma_map`),
/// permuted into `plan_perm`.
pub fn extract_subchunk_max_err_perm(
    map_le: &[u8],
    map_shape: &[usize],
    scale: f64,
    full_shape: &[usize],
    origin: &[usize],
    sc_shape: &[usize],
    plan_perm: &[usize],
) -> Vec<f64> {
    let ndim = full_shape.len();
    let m_rank = map_shape.len();
    let offset_rank = ndim - m_rank;
    let mut map_strides = vec![1usize; m_rank];
    for a in (0..m_rank.saturating_sub(1)).rev() {
        map_strides[a] = map_strides[a + 1] * map_shape[a + 1];
    }

    let n: usize = sc_shape.iter().product();
    if n == 0 {
        return Vec::new();
    }
    let mut out_orig = Vec::with_capacity(n);
    if ndim == 0 {
        let raw_v = f64::from_le_bytes([
            map_le[0], map_le[1], map_le[2], map_le[3], map_le[4], map_le[5], map_le[6], map_le[7],
        ]);
        out_orig.push(raw_v * scale);
        return out_orig;
    }

    let row_len = sc_shape[ndim - 1];
    let outer_rows = n / row_len;
    let outer_ndim = ndim - 1;
    let last_varies = m_rank > 0 && map_shape[m_rank - 1] > 1;
    let last_orig = origin[ndim - 1];
    let mut coord = [0usize; 16];

    for _ in 0..outer_rows {
        let mut base_m_idx = 0usize;
        for d in 0..outer_ndim {
            if d >= offset_rank {
                let ma = d - offset_rank;
                if map_shape[ma] > 1 {
                    base_m_idx += (origin[d] + coord[d]) * map_strides[ma];
                }
            }
        }
        if last_varies {
            let b0 = (base_m_idx + last_orig) * 8;
            for ch in map_le[b0..b0 + row_len * 8].chunks_exact(8) {
                let raw_v = f64::from_le_bytes([
                    ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                ]);
                out_orig.push(raw_v * scale);
            }
        } else {
            let b0 = base_m_idx * 8;
            let val = f64::from_le_bytes([
                map_le[b0],
                map_le[b0 + 1],
                map_le[b0 + 2],
                map_le[b0 + 3],
                map_le[b0 + 4],
                map_le[b0 + 5],
                map_le[b0 + 6],
                map_le[b0 + 7],
            ]) * scale;
            out_orig.resize(out_orig.len() + row_len, val);
        }
        for d in (0..outer_ndim).rev() {
            coord[d] += 1;
            if coord[d] < sc_shape[d] {
                break;
            }
            coord[d] = 0;
        }
    }
    permute_slice(&out_orig, sc_shape, plan_perm)
}
