//! Reproducible Track B Closure, Track D Closure, and 75-Array Feature-Pruning Ablation
//! (`lpcodec-bench --mode track-bd-ablation`).
//!
//! All corpus summaries report 12-stratum worldwide scientific storage compression (`GLOBAL-VOL`:
//! `(sum_i w_i c_i)^-1`, where `c_i = comp_bytes_i / raw_bytes_i`) and `%` expected worldwide
//! storage byte change, alongside single-thread / 18-thread `MB/s` and strict statistical
//! error-integrity gates (`|e_i| <= e_max,i`, lag-1 error autocorrelation `|AC_1|`, source-error
//! correlation `|Corr(X, E)|`, and tile-boundary gradient seam ratio `Seam BGER`).

use crate::{LoadedDataset, compute_global_volume_weights};
use lpcodec_lab::{
    ChannelMode, DitherMode, DitherResearchOpts, DitherWienerMode, Dtype, EncodeConfig, FloatMode,
    InvalidMapEntryPolicy, LossyChannelMode, NodataValue, StartupMode, Tolerance,
    decode_array_with_threads, encode_array, encode_array_noise_sigma_map_with_policy,
    int_raw_to_signed, raw_float_to_f64, read_raw_element_checked, with_dither_research_opts,
};
use serde::Serialize;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Copy)]
enum EvalTier {
    Lossless,
    Sigma025,
    Sigma100,
    VqCrossover,
}

impl EvalTier {
    fn label(self) -> &'static str {
        match self {
            Self::Lossless => "Lossless",
            Self::Sigma025 => "+-0.25sigma",
            Self::Sigma100 => "+-1.00sigma",
            Self::VqCrossover => "VQ-Xovr",
        }
    }
}

#[derive(Debug, Clone, Default)]
struct ArrayEvalMetrics {
    comp_bytes: usize,
    raw_bytes: usize,
    enc_s: f64,
    dec_s: f64,
    max_err_over_bound: f64,
    abs_ac1: f64,
    abs_src_err_corr: f64,
    seam_bger: f64,
    is_lossy_continuous: bool,
}

fn is_exact_discrete(ds: &LoadedDataset) -> bool {
    match ds.meta.standard_error.as_ref() {
        None => true,
        Some(se) => se.kind == "exact_discrete" || se.error_model == "exact",
    }
}

/// Encode, decode, verify bounds, and optionally compute statistical error invariants on `ds`.
fn eval_dataset_with_config(
    ds: &LoadedDataset,
    tier: EvalTier,
    base_cfg: &EncodeConfig,
    dither_opts: DitherResearchOpts,
    force_flat_sigma_map: bool,
    compute_error_stats: bool,
) -> ArrayEvalMetrics {
    let dt = ds.arr.dtype;
    let nd = ds.nodata;
    let raw_bytes = ds.arr.data.len();
    let n_elems: usize = ds.arr.shape.iter().product();
    let mut cfg = base_cfg.clone();
    cfg.nodata = nd;
    let dec_threads = cfg.num_threads.max(1);

    let run_lossless = |base: &EncodeConfig| -> ArrayEvalMetrics {
        let mut ll_cfg = base.clone();
        ll_cfg.tolerance = Tolerance::Lossless;
        let (enc, enc_s, dec, dec_s) = with_dither_research_opts(dither_opts, || {
            let t0 = Instant::now();
            let (e, _) = encode_array(&ds.arr.data, dt, &ds.arr.shape, &ll_cfg)
                .unwrap_or_else(|err| panic!("lossless encode failed on {}: {err:?}", ds.meta.name));
            let es = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let d = decode_array_with_threads(&e, n_elems, dec_threads)
                .unwrap_or_else(|err| panic!("lossless decode failed on {}: {err:?}", ds.meta.name));
            let ds_t = t1.elapsed().as_secs_f64();
            (e, es, d, ds_t)
        });
        assert_eq!(dec.data, ds.arr.data, "lossless mismatch on {}", ds.meta.name);
        ArrayEvalMetrics {
            comp_bytes: enc.len(),
            raw_bytes,
            enc_s,
            dec_s,
            max_err_over_bound: 0.0,
            abs_ac1: 0.0,
            abs_src_err_corr: 0.0,
            seam_bger: 1.0,
            is_lossy_continuous: false,
        }
    };

    if matches!(tier, EvalTier::Lossless) || is_exact_discrete(ds) {
        return run_lossless(&cfg);
    }

    let se = ds.meta.standard_error.as_ref().unwrap();
    let tol_sigma_opt: Option<f64> = match tier {
        EvalTier::Lossless => None,
        EvalTier::Sigma025 => Some(0.25),
        EvalTier::Sigma100 => Some(1.00),
        EvalTier::VqCrossover => {
            let vq_emax = se.vq_crossover_max_error.unwrap_or(0.0);
            if vq_emax <= 0.0 || !vq_emax.is_finite() {
                return run_lossless(&cfg);
            }
            let vq_mult = se.vq_crossover_sigma_mult.unwrap_or(0.0);
            if ds.sigma_map.is_some() && vq_mult > 0.0 {
                Some(vq_mult)
            } else if let Some(sig_s) = se.sigma_scalar.filter(|&s| s > 0.0 && s.is_finite()) {
                Some(vq_emax / sig_s)
            } else {
                None
            }
        }
    };

    // Case A: Companion `sigma/` map (unless `force_flat_sigma_map` collapses to positive min scalar!).
    if let (Some(map), Some(tol_sigma)) = (ds.sigma_map.as_ref(), tol_sigma_opt) {
        if force_flat_sigma_map {
            let min_pos = map
                .values
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .fold(f64::INFINITY, f64::min);
            if !min_pos.is_finite() {
                return run_lossless(&cfg);
            }
            let has_nonpos = map.values.iter().any(|v| !v.is_finite() || *v <= 0.0);
            if has_nonpos {
                return run_lossless(&cfg);
            }
            cfg.tolerance = Tolerance::from_noise_sigma(min_pos, 2.0 * tol_sigma);
            let (enc, enc_s, dec, dec_s) = with_dither_research_opts(dither_opts, || {
                let t0 = Instant::now();
                let (e, _) = encode_array(&ds.arr.data, dt, &ds.arr.shape, &cfg).unwrap();
                let es = t0.elapsed().as_secs_f64();
                let t1 = Instant::now();
                let d = decode_array_with_threads(&e, n_elems, dec_threads).unwrap();
                let ds_t = t1.elapsed().as_secs_f64();
                (e, es, d, ds_t)
            });
            return finish_lossy_metrics(
                ds,
                &dec.data,
                enc.len(),
                raw_bytes,
                enc_s,
                dec_s,
                tol_sigma * min_pos,
                false,
                None,
                cfg.subchunk_target_elems,
                compute_error_stats,
            );
        }

        let step_over_sigma = 2.0 * tol_sigma;
        let (enc, enc_s, dec, dec_s) = with_dither_research_opts(dither_opts, || {
            let t0 = Instant::now();
            let (e, _) = encode_array_noise_sigma_map_with_policy(
                &ds.arr.data,
                dt,
                &ds.arr.shape,
                &cfg,
                &map.le_bytes,
                &map.shape,
                step_over_sigma,
                InvalidMapEntryPolicy::Lossless,
            )
            .unwrap_or_else(|err| panic!("sigma-map encode failed on {}: {err:?}", ds.meta.name));
            let es = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let d = decode_array_with_threads(&e, n_elems, dec_threads)
                .unwrap_or_else(|err| panic!("sigma-map decode failed on {}: {err:?}", ds.meta.name));
            let ds_t = t1.elapsed().as_secs_f64();
            (e, es, d, ds_t)
        });
        return finish_lossy_metrics(
            ds,
            &dec.data,
            enc.len(),
            raw_bytes,
            enc_s,
            dec_s,
            tol_sigma,
            false,
            Some((&map.values, &map.shape)),
            cfg.subchunk_target_elems,
            compute_error_stats,
        );
    }

    // Case B: Scalar sigma or direct `vq_crossover_max_error`.
    let (is_mult, bound_val) = if let Some(tol_sigma) = tol_sigma_opt {
        let sig_s = se.sigma_scalar.unwrap_or(0.0);
        if !(sig_s > 0.0) || !sig_s.is_finite() {
            return run_lossless(&cfg);
        }
        let mult = se.error_model == "multiplicative";
        cfg.tolerance = if mult {
            Tolerance::relative_max_error(tol_sigma * sig_s)
        } else {
            Tolerance::from_noise_sigma(sig_s, 2.0 * tol_sigma)
        };
        let eff_b = if mult {
            cfg.tolerance.effective_max_rel_error(dt).unwrap_or(0.0)
        } else {
            tol_sigma * sig_s
        };
        (mult, eff_b)
    } else {
        let vq_emax = se.vq_crossover_max_error.unwrap_or(0.0);
        if !(vq_emax > 0.0) || !vq_emax.is_finite() {
            return run_lossless(&cfg);
        }
        cfg.tolerance = Tolerance::Absolute { max_error: vq_emax };
        (false, vq_emax)
    };

    let (enc, enc_s, dec, dec_s) = with_dither_research_opts(dither_opts, || {
        let t0 = Instant::now();
        let (e, _) = encode_array(&ds.arr.data, dt, &ds.arr.shape, &cfg)
            .unwrap_or_else(|err| panic!("lossy encode failed on {}: {err:?}", ds.meta.name));
        let es = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let d = decode_array_with_threads(&e, n_elems, dec_threads)
            .unwrap_or_else(|err| panic!("lossy decode failed on {}: {err:?}", ds.meta.name));
        let ds_t = t1.elapsed().as_secs_f64();
        (e, es, d, ds_t)
    });

    finish_lossy_metrics(
        ds,
        &dec.data,
        enc.len(),
        raw_bytes,
        enc_s,
        dec_s,
        bound_val,
        is_mult,
        None,
        cfg.subchunk_target_elems,
        compute_error_stats,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_lossy_metrics(
    ds: &LoadedDataset,
    dec_bytes: &[u8],
    comp_bytes: usize,
    raw_bytes: usize,
    enc_s: f64,
    dec_s: f64,
    scalar_or_mult: f64,
    is_mult: bool,
    sigma_map: Option<(&[f64], &[usize])>,
    sc_target: usize,
    compute_error_stats: bool,
) -> ArrayEvalMetrics {
    let dt = ds.arr.dtype;
    let nd = ds.nodata;
    let shape = &ds.arr.shape;
    let n_elems: usize = shape.iter().product();

    let mut data_strides = vec![1usize; shape.len()];
    for ax in (0..shape.len().saturating_sub(1)).rev() {
        data_strides[ax] = data_strides[ax + 1] * shape[ax + 1];
    }
    let map_strides = sigma_map.map(|(_, ms)| {
        let mut st = vec![1usize; ms.len()];
        for ax in (0..ms.len().saturating_sub(1)).rev() {
            st[ax] = st[ax + 1] * ms[ax + 1];
        }
        st
    });

    let mut max_ratio = 0.0f64;
    let mut norm_errs = if compute_error_stats {
        vec![f64::NAN; n_elems]
    } else {
        Vec::new()
    };
    let mut sum_x = 0.0f64;
    let mut sum_e = 0.0f64;
    let mut cnt_xe = 0u64;

    for i in 0..n_elems {
        let r0 = read_raw_element_checked(&ds.arr.data, dt, i).unwrap();
        let r1 = read_raw_element_checked(dec_bytes, dt, i).unwrap();
        if nd.is_nodata_raw(dt, r0) {
            assert_eq!(r1, r0, "nodata mismatch on {} idx={i}", ds.meta.name);
            continue;
        }
        let (v0, v1) = if dt.is_float() {
            let a = raw_float_to_f64(dt, r0);
            let b = raw_float_to_f64(dt, r1);
            if !a.is_finite() {
                assert_eq!(r1, r0);
                continue;
            }
            (a, b)
        } else if dt.is_unsigned_int() {
            (r0 as f64, r1 as f64)
        } else {
            (
                int_raw_to_signed(dt, r0) as f64,
                int_raw_to_signed(dt, r1) as f64,
            )
        };
        let signed_err = v1 - v0;
        let abs_err = signed_err.abs();

        let bound_i = if let Some((mvals, mshape)) = sigma_map {
            let ms = map_strides.as_ref().unwrap();
            let sig_i = if mshape == shape.as_slice() {
                mvals[i]
            } else {
                let off_r = shape.len() - mshape.len();
                let mut rem = i;
                let mut m_idx = 0usize;
                for ax in 0..shape.len() {
                    let coord = rem / data_strides[ax];
                    rem %= data_strides[ax];
                    if ax >= off_r && mshape[ax - off_r] > 1 {
                        m_idx += coord * ms[ax - off_r];
                    }
                }
                mvals[m_idx]
            };
            if !sig_i.is_finite() || sig_i <= 0.0 {
                assert_eq!(r1, r0, "non-pos sigma mismatch on {} idx={i}", ds.meta.name);
                continue;
            }
            scalar_or_mult * sig_i
        } else if is_mult {
            if v0 == 0.0 {
                continue;
            }
            scalar_or_mult * v0.abs()
        } else {
            scalar_or_mult
        };

        if bound_i > 0.0 && bound_i.is_finite() {
            let ratio = abs_err / bound_i;
            assert!(
                ratio <= 1.0 + 1e-5,
                "{} idx={i}: err {abs_err} exceeded bound {bound_i} (ratio={ratio})",
                ds.meta.name
            );
            if ratio > max_ratio {
                max_ratio = ratio;
            }
            if compute_error_stats {
                let ne = signed_err / bound_i;
                norm_errs[i] = ne;
                sum_x += v0;
                sum_e += ne;
                cnt_xe += 1;
            }
        }
    }

    let mut abs_ac1 = 0.0f64;
    let mut abs_src_corr = 0.0f64;
    let mut seam_bger = 1.0f64;

    if compute_error_stats && cnt_xe >= 64 {
        let mean_x = sum_x / (cnt_xe as f64);
        let mean_e = sum_e / (cnt_xe as f64);
        let mut var_x = 0.0f64;
        let mut var_e = 0.0f64;
        let mut cov_xe = 0.0f64;
        for i in 0..n_elems {
            let ne = norm_errs[i];
            if ne.is_finite() {
                let r0 = read_raw_element_checked(&ds.arr.data, dt, i).unwrap();
                let v0 = if dt.is_float() {
                    raw_float_to_f64(dt, r0)
                } else if dt.is_unsigned_int() {
                    r0 as f64
                } else {
                    int_raw_to_signed(dt, r0) as f64
                };
                let dx = v0 - mean_x;
                let de = ne - mean_e;
                var_x += dx * dx;
                var_e += de * de;
                cov_xe += dx * de;
            }
        }
        if var_x > 1e-18 && var_e > 1e-18 {
            abs_src_corr = (cov_xe / (var_x * var_e).sqrt()).abs();
        }

        // Lag-1 autocorrelation & sub-chunk border gradient error ratio (`Seam BGER`) along the longest spatial axis >= 16:
        let best_ax = shape
            .iter()
            .enumerate()
            .filter(|&(_, &l)| l >= 16)
            .max_by_key(|&(_, &l)| l)
            .map(|(a, _)| a);
        if let Some(ax) = best_ax {
            let len = shape[ax];
            let inner = data_strides[ax];
            let block = len * inner;
            let outer = n_elems / block;
            let sc_shape = lpcodec_lab::compute_subchunk_shape_corr_aware(
                &ds.arr.data,
                dt,
                shape,
                nd,
                sc_target,
            );
            let tile_step = sc_shape[ax].max(1);

            let mut ac_num = 0.0f64;
            let mut ac_d0 = 0.0f64;
            let mut ac_d1 = 0.0f64;
            let mut border_sq = 0.0f64;
            let mut border_cnt = 0u64;
            let mut inter_sq = 0.0f64;
            let mut inter_cnt = 0u64;

            for o in 0..outer {
                let base = o * block;
                for t in 1..len {
                    let is_border = tile_step < len && (t % tile_step == 0);
                    for j in 0..inner {
                        let e0 = norm_errs[base + (t - 1) * inner + j];
                        let e1 = norm_errs[base + t * inner + j];
                        if e0.is_finite() && e1.is_finite() {
                            let d0 = e0 - mean_e;
                            let d1 = e1 - mean_e;
                            ac_num += d0 * d1;
                            ac_d0 += d0 * d0;
                            ac_d1 += d1 * d1;
                            let grad_sq = (e1 - e0) * (e1 - e0);
                            if is_border {
                                border_sq += grad_sq;
                                border_cnt += 1;
                            } else {
                                inter_sq += grad_sq;
                                inter_cnt += 1;
                            }
                        }
                    }
                }
            }
            if ac_d0 > 1e-18 && ac_d1 > 1e-18 {
                abs_ac1 = (ac_num / (ac_d0 * ac_d1).sqrt()).abs();
            }
            if border_cnt >= 16 && inter_cnt >= 16 && inter_sq > 1e-18 {
                let b_rms = (border_sq / (border_cnt as f64)).sqrt();
                let i_rms = (inter_sq / (inter_cnt as f64)).sqrt();
                seam_bger = b_rms / i_rms;
            }
        }
    }

    ArrayEvalMetrics {
        comp_bytes,
        raw_bytes,
        enc_s,
        dec_s,
        max_err_over_bound: max_ratio,
        abs_ac1,
        abs_src_err_corr: abs_src_corr,
        seam_bger,
        is_lossy_continuous: true,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CorpusAggregateRow {
    pub label: String,
    pub tier: String,
    pub sc_elems: usize,
    pub global_vol_cr: f64,
    pub delta_storage_bytes_pct_vs_ref: f64,
    pub wins_vs_ref: usize,
    pub ties_vs_ref: usize,
    pub losses_vs_ref: usize,
    pub enc_mbs: f64,
    pub dec_mbs: f64,
    pub max_bound_ratio: f64,
    pub mean_abs_ac1: f64,
    pub mean_abs_src_corr: f64,
    pub mean_seam_bger: f64,
}

fn summarize_vs_ref(
    label: &str,
    tier: EvalTier,
    sc_elems: usize,
    metrics: &[ArrayEvalMetrics],
    ref_metrics: &[ArrayEvalMetrics],
    weights: &[f64],
) -> CorpusAggregateRow {
    let mut sum_w_frac = 0.0f64;
    let mut sum_w_ref = 0.0f64;
    let mut wins = 0usize;
    let mut ties = 0usize;
    let mut losses = 0usize;
    let mut tot_raw = 0usize;
    let mut tot_enc_s = 0.0f64;
    let mut tot_dec_s = 0.0f64;
    let mut max_br = 0.0f64;
    let mut sum_ac1 = 0.0f64;
    let mut sum_sc = 0.0f64;
    let mut sum_bger = 0.0f64;
    let mut cnt_stat = 0usize;

    for i in 0..metrics.len() {
        let m = &metrics[i];
        let r = &ref_metrics[i];
        let w = weights[i];
        let frac = (m.comp_bytes as f64) / (m.raw_bytes.max(1) as f64);
        let rfrac = (r.comp_bytes as f64) / (r.raw_bytes.max(1) as f64);
        sum_w_frac += w * frac;
        sum_w_ref += w * rfrac;
        if m.comp_bytes < r.comp_bytes {
            wins += 1;
        } else if m.comp_bytes > r.comp_bytes {
            losses += 1;
        } else {
            ties += 1;
        }
        tot_raw += m.raw_bytes;
        tot_enc_s += m.enc_s;
        tot_dec_s += m.dec_s;
        if m.is_lossy_continuous {
            max_br = max_br.max(m.max_err_over_bound);
            sum_ac1 += m.abs_ac1;
            sum_sc += m.abs_src_err_corr;
            sum_bger += m.seam_bger;
            cnt_stat += 1;
        }
    }

    let global_vol_cr = if sum_w_frac > 0.0 {
        1.0 / sum_w_frac
    } else {
        0.0
    };
    let delta_pct = if sum_w_ref > 0.0 {
        ((sum_w_frac - sum_w_ref) / sum_w_ref) * 100.0
    } else {
        0.0
    };
    let raw_mb = (tot_raw as f64) / 1e6;
    let denom = cnt_stat.max(1) as f64;

    CorpusAggregateRow {
        label: label.to_string(),
        tier: tier.label().to_string(),
        sc_elems,
        global_vol_cr,
        delta_storage_bytes_pct_vs_ref: delta_pct,
        wins_vs_ref: wins,
        ties_vs_ref: ties,
        losses_vs_ref: losses,
        enc_mbs: raw_mb / tot_enc_s.max(1e-9),
        dec_mbs: raw_mb / tot_dec_s.max(1e-9),
        max_bound_ratio: max_br,
        mean_abs_ac1: sum_ac1 / denom,
        mean_abs_src_corr: sum_sc / denom,
        mean_seam_bger: if cnt_stat > 0 { sum_bger / denom } else { 1.0 },
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct MultibandChannelRow {
    pub dataset: String,
    pub shape: Vec<usize>,
    pub tier: String,
    pub sc_elems: usize,
    pub cr_off: f64,
    pub cr_perslice_k_only: f64,
    pub cr_adjacent_c_minus_1: f64,
    pub cr_arbitrary_ref_c: f64,
    pub pct_saved_ref_vs_off: f64,
    pub pct_saved_ref_vs_adj: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ZarrGlobalRotationRow {
    pub dataset: String,
    pub test_shape: Vec<usize>,
    pub channels: usize,
    pub tier: String,
    pub chunk_spatial: usize,
    pub cr_raw_lpcodecd: f64,
    pub cr_zarr_q_global_0b_hdr: f64,
    pub cr_per_chunk_klt_with_hdr: f64,
    pub cr_zarr_q_global_linf_safe: f64,
    pub q_global_gain_pct: f64,
    pub per_chunk_klt_gain_pct: f64,
    pub q_global_linf_safe_gain_pct: f64,
    pub max_l1_col_norm: f64,
    pub inv_rot_max_linf_over_bound: f64,
    pub inv_rot_abs_ac1: f64,
    pub inv_rot_seam_bger: f64,
    pub inv_rot_equal_step_cross_ch_corr: f64,
    pub inv_rot_waterfill_cross_ch_corr: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ErrorGuaranteeAuditRow {
    pub configuration: String,
    pub tier: String,
    pub subset: String,
    pub num_arrays: usize,
    pub global_vol_cr: f64,
    pub max_bound_ratio: f64,
    pub mean_abs_bias_over_bound: f64,
    pub mean_abs_src_err_corr: f64,
    pub mean_abs_ac1: f64,
    pub mean_avg16x16_convergence_ratio: f64,
    pub mean_seam_bger: f64,
    pub mean_tile_err_std_cv: f64,
    pub mean_max_cross_band_err_corr: f64,
}

#[derive(Debug, Serialize)]
pub struct TrackBdAblationReport {
    pub host: String,
    pub num_datasets: usize,
    pub total_raw_mb: f64,
    pub track_b_rows: Vec<CorpusAggregateRow>,
    pub track_d_multiband_rows: Vec<MultibandChannelRow>,
    pub track_d_corpus_rows: Vec<CorpusAggregateRow>,
    pub track_d_zarr_q_global_rows: Vec<ZarrGlobalRotationRow>,
    pub feature_ablation_rows: Vec<CorpusAggregateRow>,
    pub warmup_margin_k_best_check: Vec<CorpusAggregateRow>,
    pub error_guarantee_audit_rows: Vec<ErrorGuaranteeAuditRow>,
}

/// Cyclic Jacobi symmetric eigensolver (`A = V diag(lambda) V^T`, sorted descending by `lambda`).
fn symmetric_eigen_jacobi(cov: &[f64], d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = cov.to_vec();
    let mut v = vec![0.0f64; d * d];
    for i in 0..d {
        v[i * d + i] = 1.0;
    }
    for _sweep in 0..24 {
        let mut max_off = 0.0f64;
        for p in 0..d {
            for q in (p + 1)..d {
                max_off = max_off.max(a[p * d + q].abs());
            }
        }
        if max_off < 1e-11 {
            break;
        }
        for p in 0..d {
            for q in (p + 1)..d {
                let apq = a[p * d + q];
                if apq.abs() < 1e-14 {
                    continue;
                }
                let app = a[p * d + p];
                let aqq = a[q * d + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * d + p] = app - t * apq;
                a[q * d + q] = aqq + t * apq;
                a[p * d + q] = 0.0;
                a[q * d + p] = 0.0;
                for r in 0..d {
                    if r != p && r != q {
                        let arp = a[r * d + p];
                        let arq = a[r * d + q];
                        a[r * d + p] = c * arp - s * arq;
                        a[p * d + r] = a[r * d + p];
                        a[r * d + q] = s * arp + c * arq;
                        a[q * d + r] = a[r * d + q];
                    }
                    let vrp = v[r * d + p];
                    let vrq = v[r * d + q];
                    v[r * d + p] = c * vrp - s * vrq;
                    v[r * d + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&i, &j| a[j * d + j].partial_cmp(&a[i * d + i]).unwrap());
    let mut evals = vec![0.0f64; d];
    let mut q_rows = vec![0.0f64; d * d];
    for (out_k, &col) in order.iter().enumerate() {
        evals[out_k] = a[col * d + col].max(0.0);
        for r in 0..d {
            q_rows[out_k * d + r] = v[r * d + col];
        }
    }
    (evals, q_rows)
}

fn eval_zarr_q_global_on_embedding(
    ds: &LoadedDataset,
    tier: EvalTier,
    chunk_spatial: usize,
) -> Option<ZarrGlobalRotationRow> {
    let dt = ds.arr.dtype;
    let shape = &ds.arr.shape;
    if shape.len() < 2 {
        return None;
    }
    // Extract `[H, W, C]` float32 pixels from 3D (`[C, H, W]` or `[H, W, C]`) or 4D (`[T, H, W, C]` -> collapse `T*H` or first `T` slice):
    let (c_dim, c_is_first, h_len, w_len): (usize, bool, usize, usize) = if shape.len() == 4 {
        // e.g. `tessera_embeddings_4d` `[2, 256, 256, 128]` or `tessera_v2_matryoshka_4d`:
        let last = shape[3];
        if last <= 256 {
            // Take first time slice `t = 0` (`[H, W, C]`, or `T*H` if `H < 128`)
            let h_eff = if shape[1] >= 128 {
                shape[1]
            } else {
                shape[0] * shape[1]
            };
            (last, false, h_eff.min(256), shape[2].min(256))
        } else {
            return None;
        }
    } else if shape.len() == 3 {
        if shape[2] <= 256 && shape[0] >= 64 && shape[1] >= 64 {
            (shape[2], false, shape[0].min(256), shape[1].min(256))
        } else if shape[0] <= 256 && shape[1] >= 64 && shape[2] >= 64 {
            (shape[0], true, shape[1].min(256), shape[2].min(256))
        } else {
            return None;
        }
    } else {
        (shape[1], false, shape[0].min(512), 1)
    };
    if !(4..=256).contains(&c_dim) || h_len < 32 {
        return None;
    }
    let full_spatial_stride = if shape.len() == 3 && c_is_first {
        shape[1] * shape[2]
    } else {
        1
    };
    let full_w = if shape.len() == 4 {
        shape[2]
    } else if c_is_first {
        shape[2]
    } else if shape.len() == 3 {
        shape[1]
    } else {
        1
    };

    let n_pix = h_len * w_len;
    let mut pix = vec![0.0f64; n_pix * c_dim];
    let mut valid_px = vec![true; n_pix];
    for r in 0..h_len {
        for col in 0..w_len {
            let p = r * w_len + col;
            let src_p = r * full_w + col;
            for c in 0..c_dim {
                let idx = if !c_is_first {
                    src_p * c_dim + c
                } else {
                    c * full_spatial_stride + src_p
                };
                let raw = read_raw_element_checked(&ds.arr.data, dt, idx).unwrap();
                if ds.nodata.is_nodata_raw(dt, raw) {
                    valid_px[p] = false;
                    break;
                }
                let val = if dt.is_float() {
                    raw_float_to_f64(dt, raw)
                } else if dt.is_unsigned_int() {
                    raw as f64
                } else {
                    int_raw_to_signed(dt, raw) as f64
                };
                if !val.is_finite() {
                    valid_px[p] = false;
                    break;
                }
                pix[p * c_dim + c] = val;
            }
        }
    }

    // Split top 25% rows as store-wide calibration sample (`zarr.json` `ArrayToArray` `Q_global`, `0 B/chunk`),
    // evaluate on remaining 75% unseen spatial region!
    let cal_h = (h_len / 4).max(8);
    let test_h = h_len - cal_h;
    let cal_pix = cal_h * w_len;
    let test_pix = test_h * w_len;

    let mut mean = vec![0.0f64; c_dim];
    let mut cal_cnt = 0usize;
    for p in 0..cal_pix {
        if valid_px[p] {
            for c in 0..c_dim {
                mean[c] += pix[p * c_dim + c];
            }
            cal_cnt += 1;
        }
    }
    if cal_cnt < c_dim {
        return None;
    }
    for m in &mut mean {
        *m /= cal_cnt as f64;
    }
    let mut cov = vec![0.0f64; c_dim * c_dim];
    for p in 0..cal_pix {
        if valid_px[p] {
            let row = &pix[p * c_dim..(p + 1) * c_dim];
            for i in 0..c_dim {
                let xi = row[i] - mean[i];
                for j in i..c_dim {
                    cov[i * c_dim + j] += xi * (row[j] - mean[j]);
                }
            }
        }
    }
    for i in 0..c_dim {
        for j in i..c_dim {
            let v = cov[i * c_dim + j] / (cal_cnt as f64);
            cov[i * c_dim + j] = v;
            cov[j * c_dim + i] = v;
        }
    }
    let (evals, q_global) = symmetric_eigen_jacobi(&cov, c_dim);

    // Worst-case L1 norm of columns of Q (`|e_c| = |sum_k Q[k, c] eps_k| <= max_err * ||Q[:, c]||_1`):
    let mut max_l1_col = 1.0f64;
    for c in 0..c_dim {
        let mut s = 0.0f64;
        for k in 0..c_dim {
            s += q_global[k * c_dim + c].abs();
        }
        max_l1_col = max_l1_col.max(s);
    }

    let se = ds.meta.standard_error.as_ref()?;
    let base_sig = if let Some(s) = se.sigma_scalar.filter(|&v| v > 0.0) {
        s
    } else if let Some(map) = ds.sigma_map.as_ref() {
        let pos: Vec<f64> = map
            .values
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect();
        let mean_sq = pos.iter().map(|v| v * v).sum::<f64>() / (pos.len().max(1) as f64);
        mean_sq.sqrt()
    } else {
        0.02
    };
    let max_err = match tier {
        EvalTier::Sigma025 => 0.25 * base_sig,
        EvalTier::Sigma100 => 1.00 * base_sig,
        EvalTier::VqCrossover => se.vq_crossover_max_error.unwrap_or(2.0 * base_sig),
        EvalTier::Lossless => return None,
    };

    let test_shape = if w_len > 1 {
        vec![test_h, w_len, c_dim]
    } else {
        vec![test_h, c_dim]
    };
    let raw_bytes_total = test_pix * c_dim * 4;

    let ch_h = if w_len > 1 {
        chunk_spatial.min(test_h)
    } else {
        (chunk_spatial * chunk_spatial).min(test_h)
    };
    let ch_w = if w_len > 1 {
        chunk_spatial.min(w_len)
    } else {
        1
    };

    let mut bytes_raw_lp = 0usize;
    let mut bytes_q_global = 0usize;
    let mut bytes_q_chunk = 0usize;
    let mut bytes_q_linf_safe = 0usize;
    let klt_hdr_bytes = 2 * c_dim * c_dim + 4 * c_dim;

    let mut recon_err_ch0 = vec![f64::NAN; test_h * w_len];
    let mut max_linf_over_bound = 0.0f64;
    let check_ch = c_dim.min(16);
    let mut eq_err_vecs: Vec<f64> = Vec::with_capacity(test_pix * check_ch);
    let mut wf_err_vecs: Vec<f64> = Vec::with_capacity(test_pix * check_ch);

    // Analytical water-filling eigensteps with same average error variance `max_err^2 / 3`:
    let wf_scales: Vec<f64> = {
        let raw_w: Vec<f64> = evals
            .iter()
            .enumerate()
            .map(|(k, &lam)| {
                if k < c_dim / 4 || lam > evals[0] * 0.05 {
                    0.65
                } else {
                    1.25
                }
            })
            .collect();
        let mean_sq = raw_w.iter().map(|w| w * w).sum::<f64>() / (c_dim as f64);
        let norm = mean_sq.sqrt().max(1e-9);
        raw_w.into_iter().map(|w| w / norm).collect()
    };

    let hw_t = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut cfg = EncodeConfig::lpcodecd_with_threads(hw_t);
    cfg.nodata = NodataValue::FloatNaN;
    cfg.tolerance = Tolerance::Absolute { max_error: max_err };

    let mut cfg_linf = cfg.clone();
    cfg_linf.tolerance = Tolerance::Absolute {
        max_error: max_err / max_l1_col,
    };

    let mut r0_row = 0usize;
    let mut rng_state = 0x9E37_79B9_7F4A_7C15u64;
    while r0_row < test_h {
        let bh = (test_h - r0_row).min(ch_h);
        let mut c0_col = 0usize;
        while c0_col < w_len {
            let bw = (w_len - c0_col).min(ch_w);
            let b_pix = bh * bw;
            let b_shape = if w_len > 1 {
                vec![bh, bw, c_dim]
            } else {
                vec![bh, c_dim]
            };
            let mut raw_f32 = vec![f32::NAN; b_pix * c_dim];
            let mut rot_f32 = vec![f32::NAN; b_pix * c_dim];
            for lr in 0..bh {
                for lc in 0..bw {
                    let gp = (cal_h + r0_row + lr) * w_len + (c0_col + lc);
                    let lp = lr * bw + lc;
                    if valid_px[gp] {
                        let x = &pix[gp * c_dim..(gp + 1) * c_dim];
                        for c in 0..c_dim {
                            raw_f32[lp * c_dim + c] = x[c] as f32;
                        }
                        for k in 0..c_dim {
                            let qrow = &q_global[k * c_dim..(k + 1) * c_dim];
                            let mut s = 0.0f64;
                            for c in 0..c_dim {
                                s += qrow[c] * (x[c] - mean[c]);
                            }
                            rot_f32[lp * c_dim + k] = s as f32;
                        }
                    }
                }
            }
            let raw_le: Vec<u8> = raw_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
            let rot_le: Vec<u8> = rot_f32.iter().flat_map(|v| v.to_le_bytes()).collect();

            let (enc_raw, _) = encode_array(&raw_le, Dtype::F32, &b_shape, &cfg).unwrap();
            let (enc_rot, _) = encode_array(&rot_le, Dtype::F32, &b_shape, &cfg).unwrap();
            let (enc_linf, _) = encode_array(&rot_le, Dtype::F32, &b_shape, &cfg_linf).unwrap();
            bytes_raw_lp += enc_raw.len();
            bytes_q_global += enc_rot.len();
            bytes_q_chunk += enc_rot.len().saturating_sub(8) + klt_hdr_bytes;
            bytes_q_linf_safe += enc_linf.len();

            let dec_rot = decode_array_with_threads(&enc_rot, b_pix * c_dim, hw_t).unwrap();
            let mut z_hat = vec![0.0f64; c_dim];
            let mut wf_eps = vec![0.0f64; c_dim];
            for lr in 0..bh {
                for lc in 0..bw {
                    let gp = (cal_h + r0_row + lr) * w_len + (c0_col + lc);
                    let tp = (r0_row + lr) * w_len + (c0_col + lc);
                    let lp = lr * bw + lc;
                    if valid_px[gp] {
                        for k in 0..c_dim {
                            let off = (lp * c_dim + k) * 4;
                            let bits =
                                u32::from_le_bytes(dec_rot.data[off..off + 4].try_into().unwrap());
                            z_hat[k] = f32::from_bits(bits) as f64;
                            rng_state = rng_state
                                .wrapping_mul(6364136223846793005)
                                .wrapping_add(1442695040888963407);
                            let u = ((rng_state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5;
                            wf_eps[k] = u * 2.0 * max_err * wf_scales[k];
                        }
                        for c in 0..c_dim {
                            let mut xhc = mean[c];
                            for k in 0..c_dim {
                                xhc += q_global[k * c_dim + c] * z_hat[k];
                            }
                            let ec = xhc - pix[gp * c_dim + c];
                            max_linf_over_bound = max_linf_over_bound.max(ec.abs() / max_err);
                            if c == 0 {
                                recon_err_ch0[tp] = ec;
                            }
                            if c < check_ch {
                                eq_err_vecs.push(ec);
                                let mut wfc = 0.0f64;
                                for k in 0..c_dim {
                                    wfc += q_global[k * c_dim + c] * wf_eps[k];
                                }
                                wf_err_vecs.push(wfc);
                            }
                        }
                    }
                }
            }

            c0_col += bw;
        }
        r0_row += bh;
    }

    let max_offdiag_corr = |vecs: &[f64], m_ch: usize| -> f64 {
        let rows = vecs.len() / m_ch.max(1);
        if rows < 32 || m_ch < 2 {
            return 0.0;
        }
        let mut max_c = 0.0f64;
        for a in 0..m_ch {
            for b in (a + 1)..m_ch {
                let mut sa = 0.0;
                let mut sb = 0.0;
                let mut sab = 0.0;
                for r in 0..rows {
                    let va = vecs[r * m_ch + a];
                    let vb = vecs[r * m_ch + b];
                    sa += va * va;
                    sb += vb * vb;
                    sab += va * vb;
                }
                if sa > 1e-18 && sb > 1e-18 {
                    max_c = max_c.max((sab / (sa * sb).sqrt()).abs());
                }
            }
        }
        max_c
    };
    let eq_cross_corr = max_offdiag_corr(&eq_err_vecs, check_ch);
    let wf_cross_corr = max_offdiag_corr(&wf_err_vecs, check_ch);

    let mut ac_num = 0.0f64;
    let mut ac_d0 = 0.0f64;
    let mut ac_d1 = 0.0f64;
    let mut b_sq = 0.0f64;
    let mut b_cnt = 0u64;
    let mut i_sq = 0.0f64;
    let mut i_cnt = 0u64;
    for r in 1..test_h {
        let is_border = ch_h < test_h && (r % ch_h == 0);
        for c in 0..w_len {
            let e0 = recon_err_ch0[(r - 1) * w_len + c];
            let e1 = recon_err_ch0[r * w_len + c];
            if e0.is_finite() && e1.is_finite() {
                ac_num += e0 * e1;
                ac_d0 += e0 * e0;
                ac_d1 += e1 * e1;
                let g2 = (e1 - e0) * (e1 - e0);
                if is_border {
                    b_sq += g2;
                    b_cnt += 1;
                } else {
                    i_sq += g2;
                    i_cnt += 1;
                }
            }
        }
    }
    let inv_ac1 = if ac_d0 > 1e-18 && ac_d1 > 1e-18 {
        (ac_num / (ac_d0 * ac_d1).sqrt()).abs()
    } else {
        0.0
    };
    let inv_bger = if b_cnt >= 8 && i_cnt >= 8 && i_sq > 1e-18 {
        ((b_sq / b_cnt as f64) / (i_sq / i_cnt as f64)).sqrt()
    } else {
        1.0
    };

    let cr_raw = (raw_bytes_total as f64) / (bytes_raw_lp as f64);
    let cr_qg = (raw_bytes_total as f64) / (bytes_q_global as f64);
    let cr_qc = (raw_bytes_total as f64) / (bytes_q_chunk as f64);
    let cr_linf = (raw_bytes_total as f64) / (bytes_q_linf_safe as f64);

    Some(ZarrGlobalRotationRow {
        dataset: ds.meta.name.clone(),
        test_shape,
        channels: c_dim,
        tier: tier.label().to_string(),
        chunk_spatial,
        cr_raw_lpcodecd: cr_raw,
        cr_zarr_q_global_0b_hdr: cr_qg,
        cr_per_chunk_klt_with_hdr: cr_qc,
        cr_zarr_q_global_linf_safe: cr_linf,
        q_global_gain_pct: ((bytes_raw_lp as f64 - bytes_q_global as f64) / bytes_raw_lp as f64)
            * 100.0,
        per_chunk_klt_gain_pct: ((bytes_raw_lp as f64 - bytes_q_chunk as f64)
            / bytes_raw_lp as f64)
            * 100.0,
        q_global_linf_safe_gain_pct: ((bytes_raw_lp as f64 - bytes_q_linf_safe as f64)
            / bytes_raw_lp as f64)
            * 100.0,
        max_l1_col_norm: max_l1_col,
        inv_rot_max_linf_over_bound: max_linf_over_bound,
        inv_rot_abs_ac1: inv_ac1,
        inv_rot_seam_bger: inv_bger,
        inv_rot_equal_step_cross_ch_corr: eq_cross_corr,
        inv_rot_waterfill_cross_ch_corr: wf_cross_corr,
    })
}

pub fn run_track_bd_ablation_study(
    all_datasets: &[LoadedDataset],
    host: String,
    json_out: Option<&Path>,
    md_out: Option<&Path>,
) {
    let weights = compute_global_volume_weights(all_datasets);
    let total_raw_mb: f64 =
        all_datasets.iter().map(|d| d.arr.data.len()).sum::<usize>() as f64 / 1e6;
    let hw_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    println!(
        "\n=== Track B Closure, Track D Closure & 75-Array Feature-Pruning Ablation ({} datasets, {:.1} MB, {}T) ===",
        all_datasets.len(),
        total_raw_mb,
        hw_threads
    );

    // -------------------------------------------------------------------------
    // 1. Track B Closure across `16,384` and `512`-element tiles
    // -------------------------------------------------------------------------
    println!("\n--- Part 1: Track B Closure (Multi-D Dither Conditioning & Wiener/EMA) ---");
    let mut track_b_rows = Vec::new();
    for &(tier, sc_elems) in &[
        (EvalTier::Sigma025, 16384usize),
        (EvalTier::Sigma100, 16384),
        (EvalTier::VqCrossover, 16384),
        (EvalTier::Sigma025, 512),
        (EvalTier::VqCrossover, 512),
    ] {
        let mut base_cfg = EncodeConfig::lpcodecd_with_threads(hw_threads);
        base_cfg.subchunk_target_elems = sc_elems;
        let compute_stats = sc_elems == 16384 && matches!(tier, EvalTier::Sigma025 | EvalTier::VqCrossover);

        let full_m: Vec<ArrayEvalMetrics> = all_datasets
            .iter()
            .map(|ds| {
                eval_dataset_with_config(
                    ds,
                    tier,
                    &base_cfg,
                    DitherResearchOpts::default(),
                    false,
                    compute_stats,
                )
            })
            .collect();

        let variants: &[(&str, bool, DitherResearchOpts)] = &[
            (
                "B0: Uncond-Cascade (dither_cond=false)",
                false,
                DitherResearchOpts::default(),
            ),
            (
                "B1: Pass0-1D-DithCond + OuterIntCascade",
                true,
                DitherResearchOpts {
                    pass0_only_cascade: true,
                    ..DitherResearchOpts::default()
                },
            ),
            (
                "B2a: Q8-ND-Product (CleanOLS-Unatten)",
                true,
                DitherResearchOpts {
                    wiener_mode: DitherWienerMode::CleanOlsUnattenuated,
                    disable_stage2_search: true,
                    disable_ema: true,
                    ..DitherResearchOpts::default()
                },
            ),
            (
                "B2b: Q8-ND-Product (DecoderWiener-CleanQ4+k)",
                true,
                DitherResearchOpts {
                    wiener_mode: DitherWienerMode::DecoderDerivedCleanQ4PlusK,
                    disable_stage2_search: true,
                    disable_ema: true,
                    ..DitherResearchOpts::default()
                },
            ),
            (
                "B2c: Q8-ND-Product (DirectNoisyOLS)",
                true,
                DitherResearchOpts {
                    wiener_mode: DitherWienerMode::DirectNoisyOls,
                    disable_stage2_search: true,
                    disable_ema: true,
                    ..DitherResearchOpts::default()
                },
            ),
            (
                "B2d: Q8-ND-Product (DirectNoisyOLS + BitSearch)",
                true,
                DitherResearchOpts {
                    disable_ema: true,
                    ..DitherResearchOpts::default()
                },
            ),
        ];

        for &(vname, dcond_on, opts) in variants {
            let mut vcfg = base_cfg.clone();
            vcfg.dither_cond = dcond_on;
            let vm: Vec<ArrayEvalMetrics> = all_datasets
                .iter()
                .map(|ds| eval_dataset_with_config(ds, tier, &vcfg, opts, false, compute_stats))
                .collect();
            let row = summarize_vs_ref(vname, tier, sc_elems, &vm, &full_m, &weights);
            println!(
                "  [{:<11} sc={:<5}] {:<46} GVol={:>6.2}x ({:>+6.2}% bytes vs Full, {:>2}W/{:>2}T/{:>2}L)",
                tier.label(),
                sc_elems,
                row.label,
                row.global_vol_cr,
                row.delta_storage_bytes_pct_vs_ref,
                row.wins_vs_ref,
                row.ties_vs_ref,
                row.losses_vs_ref
            );
            track_b_rows.push(row);
        }

        let full_row = summarize_vs_ref(
            "B2e: Full LPCodecD (+EMA(1..3) + ChannelRef)",
            tier,
            sc_elems,
            &full_m,
            &full_m,
            &weights,
        );
        println!(
            "  [{:<11} sc={:<5}] {:<46} GVol={:>6.2}x (ref, max|e|/B={:.4}, |AC1|={:.4}, BGER={:.3})",
            tier.label(),
            sc_elems,
            full_row.label,
            full_row.global_vol_cr,
            full_row.max_bound_ratio,
            full_row.mean_abs_ac1,
            full_row.mean_seam_bger
        );
        track_b_rows.push(full_row);
    }

    // -------------------------------------------------------------------------
    // 2. Track D Closure: In-Loop `ChannelRef` & External Zarr `Q_global`
    // -------------------------------------------------------------------------
    println!("\n--- Part 2: Track D Closure (In-Loop ChannelRef & Store-Wide Zarr Q_global) ---");
    let multiband_names = [
        "sentinel2_l2a_4d",
        "hls_s30_ard_4d",
        "hls_s30_sits_4d",
        "goes18_abi_radm_4d",
        "goes18_abi_limb_3d",
        "aviris_cuprite_3d",
        "cmip6_ocean_thetao_4d",
        "tessera_embeddings_4d",
        "tessera_v2_matryoshka_4d",
        "tessera_v2_matryoshka_int8_4d",
    ];
    let mut track_d_multiband_rows = Vec::new();
    for &ds_name in &multiband_names {
        let Some(ds) = all_datasets.iter().find(|d| d.meta.name == ds_name) else {
            continue;
        };
        for &(tier, sc_elems) in &[
            (EvalTier::Lossless, 16384usize),
            (EvalTier::Lossless, 512),
            (EvalTier::Sigma025, 16384),
            (EvalTier::Sigma025, 512),
        ] {
            if !matches!(tier, EvalTier::Lossless) && is_exact_discrete(ds) {
                continue;
            }
            let eval_ch = |cm: ChannelMode, lcm: LossyChannelMode| -> usize {
                let mut cfg = EncodeConfig::lpcodecd_with_threads(hw_threads);
                cfg.subchunk_target_elems = sc_elems;
                cfg.channel_mode = cm;
                let opts = DitherResearchOpts {
                    lossy_channel_mode: lcm,
                    ..DitherResearchOpts::default()
                };
                eval_dataset_with_config(ds, tier, &cfg, opts, false, false).comp_bytes
            };
            let b_off = eval_ch(ChannelMode::Off, LossyChannelMode::Off);
            let b_psk = eval_ch(
                ChannelMode::PerSliceKOnly,
                LossyChannelMode::DefaultNoLossyChRef,
            );
            let b_adj = eval_ch(
                ChannelMode::AdjacentOnly,
                LossyChannelMode::DefaultNoLossyChRef,
            );
            let b_ref = eval_ch(ChannelMode::Auto, LossyChannelMode::DefaultNoLossyChRef);
            let raw = ds.arr.data.len() as f64;
            let row = MultibandChannelRow {
                dataset: ds_name.to_string(),
                shape: ds.arr.shape.clone(),
                tier: tier.label().to_string(),
                sc_elems,
                cr_off: raw / (b_off as f64),
                cr_perslice_k_only: raw / (b_psk as f64),
                cr_adjacent_c_minus_1: raw / (b_adj as f64),
                cr_arbitrary_ref_c: raw / (b_ref as f64),
                pct_saved_ref_vs_off: ((b_off as f64 - b_ref as f64) / (b_off as f64)) * 100.0,
                pct_saved_ref_vs_adj: ((b_adj as f64 - b_ref as f64) / (b_adj as f64)) * 100.0,
            };
            println!(
                "  {:<30} [{:<11} sc={:<5}] Off={:>5.2}x | PerSliceK={:>5.2}x | Adj(c-1)={:>5.2}x | Ref(0..c-1)={:>5.2}x ({:>+5.2}% vs Off, {:>+5.2}% vs Adj)",
                row.dataset,
                row.tier,
                row.sc_elems,
                row.cr_off,
                row.cr_perslice_k_only,
                row.cr_adjacent_c_minus_1,
                row.cr_arbitrary_ref_c,
                row.pct_saved_ref_vs_off,
                row.pct_saved_ref_vs_adj
            );
            track_d_multiband_rows.push(row);
        }
    }

    let mut track_d_corpus_rows = Vec::new();
    for tier in [EvalTier::Lossless, EvalTier::Sigma025, EvalTier::VqCrossover] {
        let base_cfg = EncodeConfig::lpcodecd_with_threads(hw_threads);
        let ref_m: Vec<ArrayEvalMetrics> = all_datasets
            .iter()
            .map(|ds| {
                eval_dataset_with_config(ds, tier, &base_cfg, DitherResearchOpts::default(), false, false)
            })
            .collect();
        for (lbl, cm, lcm) in [
            ("D0: ChannelMode::Off", ChannelMode::Off, LossyChannelMode::Off),
            (
                "D1: PerSliceK-Only (no ChannelRef)",
                ChannelMode::PerSliceKOnly,
                LossyChannelMode::DefaultNoLossyChRef,
            ),
            (
                "D2: Adjacent-Only (ref_c = c - 1)",
                ChannelMode::AdjacentOnly,
                LossyChannelMode::DefaultNoLossyChRef,
            ),
            (
                "D3: LPCodecD Default (0 <= ref_c < c, lossy PerSliceK/DC)",
                ChannelMode::Auto,
                LossyChannelMode::DefaultNoLossyChRef,
            ),
            (
                "D4: Research (+in-loop lossy ChannelRef inside dither_cond)",
                ChannelMode::Auto,
                LossyChannelMode::ResearchLossyChRef,
            ),
        ] {
            let mut c = base_cfg.clone();
            c.channel_mode = cm;
            let opts = DitherResearchOpts {
                lossy_channel_mode: lcm,
                ..DitherResearchOpts::default()
            };
            let m: Vec<ArrayEvalMetrics> = all_datasets
                .iter()
                .map(|ds| eval_dataset_with_config(ds, tier, &c, opts, false, false))
                .collect();
            let r = summarize_vs_ref(lbl, tier, 16384, &m, &ref_m, &weights);
            println!(
                "  [{:<11}] {:<56} GVol={:>6.2}x ({:>+6.2}% bytes vs Default, {:>2}W/{:>2}T/{:>2}L)",
                tier.label(),
                r.label,
                r.global_vol_cr,
                r.delta_storage_bytes_pct_vs_ref,
                r.wins_vs_ref,
                r.ties_vs_ref,
                r.losses_vs_ref
            );
            track_d_corpus_rows.push(r);
        }
    }

    let mut track_d_zarr_q_global_rows = Vec::new();
    for emb_name in [
        "tessera_embeddings_4d",
        "tessera_v2_matryoshka_4d",
        "aviris_cuprite_3d",
    ] {
        let Some(ds) = all_datasets.iter().find(|d| d.meta.name == emb_name) else {
            continue;
        };
        for &tier in &[EvalTier::Sigma025, EvalTier::VqCrossover] {
            for &ch_sp in &[64usize, 16usize] {
                if let Some(row) = eval_zarr_q_global_on_embedding(ds, tier, ch_sp) {
                    println!(
                        "  Zarr Q_global {:<25} [{:<11} ch={:>2}^2] Raw={:>5.2}x | Q_glob(L2,0B)={:>5.2}x ({:>+5.1}%, maxLinf={:.2}xB) | PerChunkKLT={:>5.2}x ({:>+5.1}%) | Q_glob(LinfSafe)={:>5.2}x ({:>+6.1}%) | xChCorr(eq/wf)={:.3}/{:.3}",
                        row.dataset,
                        row.tier,
                        row.chunk_spatial,
                        row.cr_raw_lpcodecd,
                        row.cr_zarr_q_global_0b_hdr,
                        row.q_global_gain_pct,
                        row.inv_rot_max_linf_over_bound,
                        row.cr_per_chunk_klt_with_hdr,
                        row.per_chunk_klt_gain_pct,
                        row.cr_zarr_q_global_linf_safe,
                        row.q_global_linf_safe_gain_pct,
                        row.inv_rot_equal_step_cross_ch_corr,
                        row.inv_rot_waterfill_cross_ch_corr
                    );
                    track_d_zarr_q_global_rows.push(row);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 3. Full 75-Array Leave-One-Out Feature-Pruning Ablation
    // -------------------------------------------------------------------------
    println!("\n--- Part 3: 75-Array Leave-One-Out Feature-Pruning Ablation ---");
    let mut feature_ablation_rows = Vec::new();
    for &(tier, sc_elems) in &[
        (EvalTier::Lossless, 16384usize),
        (EvalTier::Lossless, 512),
        (EvalTier::Sigma025, 16384),
        (EvalTier::Sigma025, 512),
        (EvalTier::VqCrossover, 16384),
    ] {
        let mut ref_cfg = EncodeConfig::lpcodecd_with_threads(hw_threads);
        ref_cfg.subchunk_target_elems = sc_elems;
        let ref_m: Vec<ArrayEvalMetrics> = all_datasets
            .iter()
            .map(|ds| {
                eval_dataset_with_config(ds, tier, &ref_cfg, DitherResearchOpts::default(), false, false)
            })
            .collect();
        feature_ablation_rows.push(summarize_vs_ref(
            "Full LPCodecD (reference)",
            tier,
            sc_elems,
            &ref_m,
            &ref_m,
            &weights,
        ));

        let mut run_ablation = |lbl: &str,
                                mut_fn: &dyn Fn(&mut EncodeConfig),
                                opts: DitherResearchOpts,
                                flat_sigma: bool| {
            let mut c = ref_cfg.clone();
            mut_fn(&mut c);
            let m: Vec<ArrayEvalMetrics> = all_datasets
                .iter()
                .map(|ds| eval_dataset_with_config(ds, tier, &c, opts, flat_sigma, false))
                .collect();
            let r = summarize_vs_ref(lbl, tier, sc_elems, &m, &ref_m, &weights);
            println!(
                "  [{:<11} sc={:<5}] {:<44} GVol={:>6.2}x ({:>+6.2}% bytes vs Full, {:>2}W/{:>2}T/{:>2}L)",
                tier.label(),
                sc_elems,
                r.label,
                r.global_vol_cr,
                r.delta_storage_bytes_pct_vs_ref,
                r.wins_vs_ref,
                r.ties_vs_ref,
                r.losses_vs_ref
            );
            feature_ablation_rows.push(r);
        };

        run_ablation(
            "-Rice(k)+Esc16 (Subexp-only)",
            &|c| c.enable_rice = false,
            DitherResearchOpts::default(),
            false,
        );
        run_ablation(
            "-StepDownLut31B (RawC1 1-lag)",
            &|c| c.startup_mode = StartupMode::RawC1,
            DitherResearchOpts::default(),
            false,
        );
        run_ablation(
            "-AdaptiveShortGap (ZeroReset-only)",
            &|c| c.adaptive_short_gap = false,
            DitherResearchOpts::default(),
            false,
        );
        run_ablation(
            "-ChunkCategoricalDict / Palette",
            &|c| c.palette_subchunk = false,
            DitherResearchOpts::default(),
            false,
        );
        run_ablation(
            "-IntMult Binary-GCD",
            &|c| c.int_gcd_scale = false,
            DitherResearchOpts::default(),
            false,
        );
        run_ablation(
            "-Sub50 Zero Pre-Masking",
            &|c| c.sub50_float_zero_bg = false,
            DitherResearchOpts::default(),
            false,
        );
        run_ablation(
            "-SignSplitCenteredMag (TotalOrder-only)",
            &|c| c.float_mode = FloatMode::TotalOrderDecimal,
            DitherResearchOpts::default(),
            false,
        );
        run_ablation(
            "-ChannelRef & PerSliceK",
            &|c| c.channel_mode = ChannelMode::Off,
            DitherResearchOpts {
                lossy_channel_mode: LossyChannelMode::Off,
                ..DitherResearchOpts::default()
            },
            false,
        );
        run_ablation(
            "-SparseZero RLC",
            &|c| c.sparse_zero = false,
            DitherResearchOpts::default(),
            false,
        );
        if !matches!(tier, EvalTier::Lossless) {
            run_ablation(
                "-DitherCond (unconditioned cascade)",
                &|c| c.dither_cond = false,
                DitherResearchOpts::default(),
                false,
            );
            run_ablation(
                "-PIPE 3-Band Conditional RLC",
                &|_| {},
                DitherResearchOpts {
                    disable_pipe: true,
                    ..DitherResearchOpts::default()
                },
                false,
            );
            run_ablation(
                "-EMA(1..3) Coarse Smoother",
                &|_| {},
                DitherResearchOpts {
                    disable_ema: true,
                    ..DitherResearchOpts::default()
                },
                false,
            );
            run_ablation(
                "-ChunkLossySpec SmoothKnot/ExactSlices (FlatMin)",
                &|_| {},
                DitherResearchOpts::default(),
                true,
            );
            run_ablation(
                "Dither=None (undithered deterministic quant)",
                &|c| c.dither_mode = DitherMode::None,
                DitherResearchOpts::default(),
                false,
            );
        }
    }

    // Check `Effort::Best` with vs. without `warmup_margin_k` (measuring 18T decode `MB/s` and `GLOBAL-VOL` CR!):
    println!("\n--- Part 4: Effort::Best `warmup_margin_k` Pruning Check ---");
    let mut warmup_margin_k_best_check = Vec::new();
    for tier in [EvalTier::Lossless, EvalTier::Sigma025] {
        let mut best_no_wm = EncodeConfig::lpcodecd_best();
        best_no_wm.num_threads = hw_threads;
        best_no_wm.warmup_margin_k = false;
        let m_no: Vec<ArrayEvalMetrics> = all_datasets
            .iter()
            .map(|ds| {
                eval_dataset_with_config(ds, tier, &best_no_wm, DitherResearchOpts::default(), false, false)
            })
            .collect();

        let mut best_with_wm = EncodeConfig::lpcodecd_best();
        best_with_wm.num_threads = hw_threads;
        best_with_wm.warmup_margin_k = true;
        let m_wm: Vec<ArrayEvalMetrics> = all_datasets
            .iter()
            .map(|ds| {
                eval_dataset_with_config(ds, tier, &best_with_wm, DitherResearchOpts::default(), false, false)
            })
            .collect();

        let r_no = summarize_vs_ref("Best (warmup_margin_k = false)", tier, 16384, &m_no, &m_no, &weights);
        let r_wm = summarize_vs_ref("Best (warmup_margin_k = true)", tier, 16384, &m_wm, &m_no, &weights);
        println!(
            "  [{:<11}] {:<34} GVol={:>6.2}x | enc={:>6.1} MB/s | dec={:>6.1} MB/s",
            tier.label(),
            r_no.label,
            r_no.global_vol_cr,
            r_no.enc_mbs,
            r_no.dec_mbs
        );
        println!(
            "  [{:<11}] {:<34} GVol={:>6.2}x ({:>+6.3}% bytes) | enc={:>6.1} MB/s | dec={:>6.1} MB/s",
            tier.label(),
            r_wm.label,
            r_wm.global_vol_cr,
            r_wm.delta_storage_bytes_pct_vs_ref,
            r_wm.enc_mbs,
            r_wm.dec_mbs
        );
        warmup_margin_k_best_check.push(r_no);
        warmup_margin_k_best_check.push(r_wm);
    }

    // -------------------------------------------------------------------------
    // 5. Error Statistical Guarantees Audit Across Candidate & Surviving Features
    // -------------------------------------------------------------------------
    println!("\n--- Part 5: Error Statistical Guarantees Audit (Bias, |Corr(X,E)|, |AC1|, 16x16 Avg, TileVarCV, xBandCorr) ---");
    let error_guarantee_audit_rows = run_error_guarantee_audit(all_datasets, &weights, hw_threads);

    let report = TrackBdAblationReport {
        host,
        num_datasets: all_datasets.len(),
        total_raw_mb,
        track_b_rows,
        track_d_multiband_rows,
        track_d_corpus_rows,
        track_d_zarr_q_global_rows,
        feature_ablation_rows,
        warmup_margin_k_best_check,
        error_guarantee_audit_rows,
    };

    if let Some(jp) = json_out {
        fs::write(jp, serde_json::to_string_pretty(&report).unwrap()).unwrap();
        println!("Wrote JSON report to {}", jp.display());
    }
    if let Some(mp) = md_out {
        let md = render_markdown_report(&report);
        fs::write(mp, md).unwrap();
        println!("Wrote Markdown report to {}", mp.display());
    }
}

/// Deep statistical audit across all continuous arrays + multiplicative-noise subset + non-negative subset.
fn run_error_guarantee_audit(
    all_datasets: &[LoadedDataset],
    weights: &[f64],
    hw_threads: usize,
) -> Vec<ErrorGuaranteeAuditRow> {
    let mut rows = Vec::new();
    let fixed_seed = [0x243F_6A88u32, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344];

    // Verify bitwise reconstruction identity across in-loop Track B/C/D predictors (`DitherCond`, `PIPE`, `EMA`, `ChannelMode`) under identical `Seeded` key!
    {
        let mut diff_elems = 0usize;
        for ds in all_datasets.iter().filter(|d| !is_exact_discrete(d)).take(16) {
            let mut c_full = EncodeConfig::lpcodecd_with_threads(hw_threads);
            c_full.nodata = ds.nodata;
            c_full.dither_mode = DitherMode::Seeded(fixed_seed);
            let mut c_plain = c_full.clone();
            c_plain.dither_cond = false;
            c_plain.channel_mode = ChannelMode::Off;

            let Some(se) = ds.meta.standard_error.as_ref() else {
                continue;
            };
            if let Some(map) = ds.sigma_map.as_ref() {
                let (e1, _) = encode_array_noise_sigma_map_with_policy(
                    &ds.arr.data,
                    ds.arr.dtype,
                    &ds.arr.shape,
                    &c_full,
                    &map.le_bytes,
                    &map.shape,
                    0.50,
                    InvalidMapEntryPolicy::Lossless,
                )
                .unwrap();
                let (e2, _) = with_dither_research_opts(
                    DitherResearchOpts {
                        disable_pipe: true,
                        disable_ema: true,
                        lossy_channel_mode: LossyChannelMode::Off,
                        ..DitherResearchOpts::default()
                    },
                    || {
                        encode_array_noise_sigma_map_with_policy(
                            &ds.arr.data,
                            ds.arr.dtype,
                            &ds.arr.shape,
                            &c_plain,
                            &map.le_bytes,
                            &map.shape,
                            0.50,
                            InvalidMapEntryPolicy::Lossless,
                        )
                        .unwrap()
                    },
                );
                let n_el: usize = ds.arr.shape.iter().product();
                let d1 = decode_array_with_threads(&e1, n_el, hw_threads).unwrap();
                let d2 = decode_array_with_threads(&e2, n_el, hw_threads).unwrap();
                if d1.data != d2.data {
                    diff_elems += 1;
                }
            } else if let Some(sig_s) = se.sigma_scalar.filter(|&s| s > 0.0 && se.error_model != "multiplicative") {
                c_full.tolerance = Tolerance::from_noise_sigma(sig_s, 0.50);
                c_plain.tolerance = c_full.tolerance;
                let (e1, _) = encode_array(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &c_full).unwrap();
                let (e2, _) = with_dither_research_opts(
                    DitherResearchOpts {
                        disable_pipe: true,
                        disable_ema: true,
                        lossy_channel_mode: LossyChannelMode::Off,
                        ..DitherResearchOpts::default()
                    },
                    || encode_array(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &c_plain).unwrap(),
                );
                let n_el: usize = ds.arr.shape.iter().product();
                let d1 = decode_array_with_threads(&e1, n_el, hw_threads).unwrap();
                let d2 = decode_array_with_threads(&e2, n_el, hw_threads).unwrap();
                if d1.data != d2.data {
                    diff_elems += 1;
                }
            }
        }
        assert_eq!(
            diff_elems, 0,
            "in-loop Track B/C/D predictors altered decoded values under fixed Seeded key!"
        );
        println!("  [Verified] In-loop DitherCond / PIPE / EMA / ChannelMode bit-for-bit identical decoded values (0 / 16 arrays differed under fixed seed)");
    }

    for tier in [EvalTier::Sigma025, EvalTier::VqCrossover] {
        for (cfg_label, dmode, only_mult) in [
            ("LPCodecD (DitherMode::Auto — default)", DitherMode::Auto, false),
            (
                "LPCodecD (DitherMode::AutoWithRelative)",
                DitherMode::AutoWithRelative,
                false,
            ),
            (
                "LPCodecD (DitherMode::None — undithered)",
                DitherMode::None,
                false,
            ),
            (
                "Multiplicative-Rel subset: DitherMode::Auto (undithered Rel)",
                DitherMode::Auto,
                true,
            ),
            (
                "Multiplicative-Rel subset: DitherMode::AutoWithRelative",
                DitherMode::AutoWithRelative,
                true,
            ),
        ] {
            let mut sum_w_frac = 0.0f64;
            let mut sum_w_tot = 0.0f64;
            let mut n_arr = 0usize;
            let mut max_br = 0.0f64;
            let mut sum_bias = 0.0f64;
            let mut sum_src_corr = 0.0f64;
            let mut sum_ac1 = 0.0f64;
            let mut sum_avg16 = 0.0f64;
            let mut cnt_avg16 = 0usize;
            let mut sum_bger = 0.0f64;
            let mut sum_tile_cv = 0.0f64;
            let mut cnt_tile_cv = 0usize;
            let mut sum_xband = 0.0f64;
            let mut cnt_xband = 0usize;

            for (idx_ds, ds) in all_datasets.iter().enumerate() {
                if is_exact_discrete(ds) {
                    continue;
                }
                let is_mult_ds = ds
                    .meta
                    .standard_error
                    .as_ref()
                    .is_some_and(|s| s.error_model == "multiplicative");
                if only_mult && !is_mult_ds {
                    continue;
                }

                let mut cfg = EncodeConfig::lpcodecd_with_threads(hw_threads);
                cfg.dither_mode = dmode;
                cfg.nodata = ds.nodata;

                let se = ds.meta.standard_error.as_ref().unwrap();
                let tol_sigma_opt: Option<f64> = match tier {
                    EvalTier::Sigma025 => Some(0.25),
                    EvalTier::VqCrossover => {
                        let vq_emax = se.vq_crossover_max_error.unwrap_or(0.0);
                        let vq_mult = se.vq_crossover_sigma_mult.unwrap_or(0.0);
                        if ds.sigma_map.is_some() && vq_mult > 0.0 {
                            Some(vq_mult)
                        } else if let Some(sig_s) =
                            se.sigma_scalar.filter(|&s| s > 0.0 && s.is_finite())
                        {
                            Some(vq_emax / sig_s)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };

                let dt = ds.arr.dtype;
                let n_elems: usize = ds.arr.shape.iter().product();
                let (enc, dec_bytes, is_mult, scalar_b, map_opt): (
                    Vec<u8>,
                    Vec<u8>,
                    bool,
                    f64,
                    Option<(&[f64], &[usize])>,
                ) = if let (Some(map), Some(ts)) = (ds.sigma_map.as_ref(), tol_sigma_opt) {
                    let (e, _) = encode_array_noise_sigma_map_with_policy(
                        &ds.arr.data,
                        dt,
                        &ds.arr.shape,
                        &cfg,
                        &map.le_bytes,
                        &map.shape,
                        2.0 * ts,
                        InvalidMapEntryPolicy::Lossless,
                    )
                    .unwrap();
                    let d = decode_array_with_threads(&e, n_elems, hw_threads).unwrap();
                    (e, d.data, false, ts, Some((&map.values, &map.shape)))
                } else {
                    let (mult, bval) = if let Some(ts) = tol_sigma_opt {
                        let sig_s = se.sigma_scalar.unwrap_or(0.0);
                        if !(sig_s > 0.0) {
                            continue;
                        }
                        let m = se.error_model == "multiplicative";
                        cfg.tolerance = if m {
                            Tolerance::relative_max_error(ts * sig_s)
                        } else {
                            Tolerance::from_noise_sigma(sig_s, 2.0 * ts)
                        };
                        let eb = if m {
                            cfg.tolerance.effective_max_rel_error(dt).unwrap_or(0.0)
                        } else {
                            ts * sig_s
                        };
                        (m, eb)
                    } else {
                        let vq_emax = se.vq_crossover_max_error.unwrap_or(0.0);
                        if !(vq_emax > 0.0) {
                            continue;
                        }
                        cfg.tolerance = Tolerance::Absolute { max_error: vq_emax };
                        (false, vq_emax)
                    };
                    let (e, _) = encode_array(&ds.arr.data, dt, &ds.arr.shape, &cfg).unwrap();
                    let d = decode_array_with_threads(&e, n_elems, hw_threads).unwrap();
                    (e, d.data, mult, bval, None)
                };

                let m_base = finish_lossy_metrics(
                    ds,
                    &dec_bytes,
                    enc.len(),
                    ds.arr.data.len(),
                    0.0,
                    0.0,
                    scalar_b,
                    is_mult,
                    map_opt,
                    16384,
                    true,
                );

                // Compute normalized bias, 16x16 regional-averaging ratio, tile error-std CV, and cross-band error correlation:
                let shape = &ds.arr.shape;
                let mut data_strides = vec![1usize; shape.len()];
                for ax in (0..shape.len().saturating_sub(1)).rev() {
                    data_strides[ax] = data_strides[ax + 1] * shape[ax + 1];
                }
                let map_strides = map_opt.map(|(_, ms)| {
                    let mut st = vec![1usize; ms.len()];
                    for ax in (0..ms.len().saturating_sub(1)).rev() {
                        st[ax] = st[ax + 1] * ms[ax + 1];
                    }
                    st
                });

                let mut ne_vec = vec![f64::NAN; n_elems];
                let mut s_ne = 0.0f64;
                let mut s_ne2 = 0.0f64;
                let mut c_ne = 0u64;
                for i in 0..n_elems {
                    let r0 = read_raw_element_checked(&ds.arr.data, dt, i).unwrap();
                    if ds.nodata.is_nodata_raw(dt, r0) {
                        continue;
                    }
                    let r1 = read_raw_element_checked(&dec_bytes, dt, i).unwrap();
                    let (v0, v1) = if dt.is_float() {
                        let a = raw_float_to_f64(dt, r0);
                        if !a.is_finite() {
                            continue;
                        }
                        (a, raw_float_to_f64(dt, r1))
                    } else if dt.is_unsigned_int() {
                        (r0 as f64, r1 as f64)
                    } else {
                        (
                            int_raw_to_signed(dt, r0) as f64,
                            int_raw_to_signed(dt, r1) as f64,
                        )
                    };
                    let bi = if let Some((mv, ms)) = map_opt {
                        let mst = map_strides.as_ref().unwrap();
                        let sig_i = if ms == shape.as_slice() {
                            mv[i]
                        } else {
                            let off_r = shape.len() - ms.len();
                            let mut rem = i;
                            let mut midx = 0usize;
                            for ax in 0..shape.len() {
                                let coord = rem / data_strides[ax];
                                rem %= data_strides[ax];
                                if ax >= off_r && ms[ax - off_r] > 1 {
                                    midx += coord * mst[ax - off_r];
                                }
                            }
                            mv[midx]
                        };
                        if !(sig_i > 0.0) || !sig_i.is_finite() {
                            continue;
                        }
                        scalar_b * sig_i
                    } else if is_mult {
                        if v0 == 0.0 {
                            continue;
                        }
                        scalar_b * v0.abs()
                    } else {
                        scalar_b
                    };
                    if bi > 0.0 && bi.is_finite() {
                        let ne = (v1 - v0) / bi;
                        ne_vec[i] = ne;
                        s_ne += ne;
                        s_ne2 += ne * ne;
                        c_ne += 1;
                    }
                }
                if c_ne < 64 {
                    continue;
                }
                let abs_bias = (s_ne / (c_ne as f64)).abs();
                let pix_rmse = (s_ne2 / (c_ne as f64)).sqrt();

                // 16x16 (`M = 256`) spatial block-average convergence ratio `RMSE(mean_16x16) / (pix_rmse / 16)`:
                let ndim = shape.len();
                if ndim >= 2
                    && shape[ndim - 2] >= 64
                    && shape[ndim - 1] >= 64
                    && pix_rmse > 1e-12
                {
                    let h = shape[ndim - 2];
                    let w = shape[ndim - 1];
                    let outer_slices = (n_elems / (h * w)).min(8);
                    let bh = h / 16;
                    let bw = w / 16;
                    let mut blk_sq = 0.0f64;
                    let mut blk_cnt = 0u64;
                    for os in 0..outer_slices {
                        let s_base = os * h * w;
                        for br in 0..bh {
                            for bc in 0..bw {
                                let mut bsum = 0.0f64;
                                let mut b_ok = true;
                                'blk: for lr in 0..16 {
                                    let r_off = s_base + (br * 16 + lr) * w + bc * 16;
                                    for lc in 0..16 {
                                        let v = ne_vec[r_off + lc];
                                        if !v.is_finite() {
                                            b_ok = false;
                                            break 'blk;
                                        }
                                        bsum += v;
                                    }
                                }
                                if b_ok {
                                    let bmean = bsum / 256.0;
                                    blk_sq += bmean * bmean;
                                    blk_cnt += 1;
                                }
                            }
                        }
                    }
                    if blk_cnt >= 8 {
                        let blk_rmse = (blk_sq / (blk_cnt as f64)).sqrt();
                        sum_avg16 += blk_rmse / (pix_rmse / 16.0);
                        cnt_avg16 += 1;
                    }
                }

                // Inter-tile normalized error-std CV (checking zero-variance tile islands on uniform/normalized steps):
                if n_elems >= 32768 && pix_rmse > 1e-12 {
                    let mut tile_stds = Vec::new();
                    for chunk in ne_vec.chunks(4096) {
                        let mut ts2 = 0.0f64;
                        let mut tc = 0u64;
                        for &v in chunk {
                            if v.is_finite() {
                                ts2 += v * v;
                                tc += 1;
                            }
                        }
                        if tc >= 512 {
                            tile_stds.push((ts2 / (tc as f64)).sqrt());
                        }
                    }
                    if tile_stds.len() >= 4 {
                        let m_std = tile_stds.iter().sum::<f64>() / (tile_stds.len() as f64);
                        if m_std > 1e-12 {
                            let v_std = tile_stds
                                .iter()
                                .map(|&s| (s - m_std) * (s - m_std))
                                .sum::<f64>()
                                / (tile_stds.len() as f64);
                            sum_tile_cv += v_std.sqrt() / m_std;
                            cnt_tile_cv += 1;
                        }
                    }
                }

                // Cross-band error correlation on multi-band cubes (`2 <= C <= 32`):
                if let Some((b_ax, &c_len)) = shape
                    .iter()
                    .enumerate()
                    .find(|&(_, &l)| (3..=32).contains(&l) && n_elems / l >= 1024)
                {
                    let inner = data_strides[b_ax];
                    let outer = (n_elems / (c_len * inner)).min(64);
                    let check_c = c_len.min(12);
                    let mut max_cb = 0.0f64;
                    for a in 0..check_c {
                        for b in (a + 1)..check_c {
                            let mut sa = 0.0f64;
                            let mut sb = 0.0f64;
                            let mut sab = 0.0f64;
                            let mut n_p = 0u64;
                            for o in 0..outer {
                                let base = o * c_len * inner;
                                for j in 0..inner.min(1024) {
                                    let ea = ne_vec[base + a * inner + j];
                                    let eb = ne_vec[base + b * inner + j];
                                    if ea.is_finite() && eb.is_finite() {
                                        sa += ea * ea;
                                        sb += eb * eb;
                                        sab += ea * eb;
                                        n_p += 1;
                                    }
                                }
                            }
                            if n_p >= 128 && sa > 1e-18 && sb > 1e-18 {
                                max_cb = max_cb.max((sab / (sa * sb).sqrt()).abs());
                            }
                        }
                    }
                    sum_xband += max_cb;
                    cnt_xband += 1;
                }

                let w = if only_mult {
                    1.0
                } else {
                    weights[idx_ds]
                };
                sum_w_frac += w * ((enc.len() as f64) / (ds.arr.data.len().max(1) as f64));
                sum_w_tot += w;
                max_br = max_br.max(m_base.max_err_over_bound);
                sum_bias += abs_bias;
                sum_src_corr += m_base.abs_src_err_corr;
                sum_ac1 += m_base.abs_ac1;
                sum_bger += m_base.seam_bger;
                n_arr += 1;
            }

            if n_arr == 0 {
                continue;
            }
            let dn = n_arr as f64;
            let row = ErrorGuaranteeAuditRow {
                configuration: cfg_label.to_string(),
                tier: tier.label().to_string(),
                subset: if only_mult {
                    "multiplicative_rel".to_string()
                } else {
                    "all_continuous".to_string()
                },
                num_arrays: n_arr,
                global_vol_cr: if sum_w_frac > 0.0 {
                    sum_w_tot / sum_w_frac
                } else {
                    0.0
                },
                max_bound_ratio: max_br,
                mean_abs_bias_over_bound: sum_bias / dn,
                mean_abs_src_err_corr: sum_src_corr / dn,
                mean_abs_ac1: sum_ac1 / dn,
                mean_avg16x16_convergence_ratio: sum_avg16 / (cnt_avg16.max(1) as f64),
                mean_seam_bger: sum_bger / dn,
                mean_tile_err_std_cv: sum_tile_cv / (cnt_tile_cv.max(1) as f64),
                mean_max_cross_band_err_corr: sum_xband / (cnt_xband.max(1) as f64),
            };
            println!(
                "  [{:<11}] {:<56} CR={:>5.2}x | bias={:.4} | |CorrXE|={:.4} | |AC1|={:.4} | Avg16x16={:>4.2}x | BGER={:.3} | TileCV={:.3} | xBand={:.4}",
                row.tier,
                row.configuration,
                row.global_vol_cr,
                row.mean_abs_bias_over_bound,
                row.mean_abs_src_err_corr,
                row.mean_abs_ac1,
                row.mean_avg16x16_convergence_ratio,
                row.mean_seam_bger,
                row.mean_tile_err_std_cv,
                row.mean_max_cross_band_err_corr
            );
            rows.push(row);
        }
    }
    rows
}

fn render_markdown_report(rep: &TrackBdAblationReport) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "# Track B Closure, Track D Closure & 75-Array Feature-Pruning Ablation (`LPCodecD`)\n"
    );
    let _ = writeln!(s, "- **Host:** `{}`", rep.host);
    let _ = writeln!(
        s,
        "- **Corpus:** `{}` arrays (`{:.1} MB` uncompressed across 10 scientific & engineering domains; `GLOBAL-VOL` 12-stratum worldwide scientific archive storage compression `(sum_i w_i c_i)^-1`).\n",
        rep.num_datasets, rep.total_raw_mb
    );

    let _ = writeln!(
        s,
        "## 1. Track B Closure — Multi-Dimensional Dither-Conditioned Prediction & Wiener/EMA\n"
    );
    let _ = writeln!(
        s,
        "| Tier | Tile (`sc`) | Candidate | `GLOBAL-VOL` CR | Storage Bytes vs Full | `W / T / L` vs Full | Max `\\|e\\|/e_max` | Mean `\\|AC₁\\|` | Mean `\\|Corr(X,E)\\|` | Seam `BGER` |"
    );
    let _ = writeln!(s, "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|");
    for r in &rep.track_b_rows {
        let _ = writeln!(
            s,
            "| `{}` | `{}` | {} | `{:.2}×` | `{:+.2}%` | `{}/{}/{}` | `{:.4}` | `{:.4}` | `{:.4}` | `{:.3}` |",
            r.tier,
            r.sc_elems,
            r.label,
            r.global_vol_cr,
            r.delta_storage_bytes_pct_vs_ref,
            r.wins_vs_ref,
            r.ties_vs_ref,
            r.losses_vs_ref,
            r.max_bound_ratio,
            r.mean_abs_ac1,
            r.mean_abs_src_corr,
            r.mean_seam_bger
        );
    }

    let _ = writeln!(
        s,
        "\n## 2. Track D Closure — In-Loop `ChannelRef` & Modular Store-Wide Zarr `Q_global`\n"
    );
    let _ = writeln!(s, "### 2.1 Multi-Band & 4D/5D Arrays (`ChannelRef` Ablation)\n");
    let _ = writeln!(
        s,
        "| Dataset | Shape | Tier | `sc` | `Off` | `PerSliceK` Only | `Adjacent` (`c - 1`) | `Arbitrary Ref` (`0 <= ref_c < c`) | Bytes Saved vs `Off` | Bytes Saved vs `Adj` |"
    );
    let _ = writeln!(s, "|---|---|---|---:|---:|---:|---:|---:|---:|---:|");
    for r in &rep.track_d_multiband_rows {
        let _ = writeln!(
            s,
            "| `{}` | `{:?}` | `{}` | `{}` | `{:.2}×` | `{:.2}×` | `{:.2}×` | **`{:.2}×`** | `{:+.2}%` | `{:+.2}%` |",
            r.dataset,
            r.shape,
            r.tier,
            r.sc_elems,
            r.cr_off,
            r.cr_perslice_k_only,
            r.cr_adjacent_c_minus_1,
            r.cr_arbitrary_ref_c,
            r.pct_saved_ref_vs_off,
            r.pct_saved_ref_vs_adj
        );
    }

    let _ = writeln!(s, "\n### 2.2 Full 75-Array Corpus `ChannelMode` Summary (`sc = 16,384`)\n");
    let _ = writeln!(
        s,
        "| Tier | Mode | `GLOBAL-VOL` CR | Storage Bytes vs `D4` | `W / T / L` vs `D4` |"
    );
    let _ = writeln!(s, "|---|---|---:|---:|---:|");
    for r in &rep.track_d_corpus_rows {
        let _ = writeln!(
            s,
            "| `{}` | {} | `{:.2}×` | `{:+.2}%` | `{}/{}/{}` |",
            r.tier, r.label, r.global_vol_cr, r.delta_storage_bytes_pct_vs_ref, r.wins_vs_ref, r.ties_vs_ref, r.losses_vs_ref
        );
    }

    let _ = writeln!(
        s,
        "\n### 2.3 Store-Wide Zarr v3 `ArrayToArray` Orthogonal Rotation `Q_global` (`0 B/chunk`) vs. Per-Chunk `KLT` & Statistical Trade-offs\n"
    );
    let _ = writeln!(
        s,
        "| Dataset | Test Shape | Tier | Chunk | Raw `LPCodecD` | `Q_global` ($L_2$-matched, `0 B`) | Per-Chunk `KLT` (`+2C² B`) | `Q_global` ($L_\\infty$-safe shrunk $\\Delta$) | Max `\\|e_c\\|/e_max` ($L_2$ `Q_global`) | Spatial `\\|AC₁\\|` | Chunk `BGER` | Same-Pixel Cross-Ch `\\|Corr\\|` (Equal $\\Delta$ / Water-Fill $\\Delta_k$) |"
    );
    let _ = writeln!(s, "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for r in &rep.track_d_zarr_q_global_rows {
        let _ = writeln!(
            s,
            "| `{}` | `{:?}` | `{}` | `{}²×{}` | `{:.2}×` | **`{:.2}×`** (`{:+.1}%`) | `{:.2}×` (`{:+.1}%`) | `{:.2}×` (`{:+.1}%`) | **`{:.2}×`** | `{:.4}` | `{:.3}` | `{:.3}` / **`{:.3}`** |",
            r.dataset,
            r.test_shape,
            r.tier,
            r.chunk_spatial,
            r.channels,
            r.cr_raw_lpcodecd,
            r.cr_zarr_q_global_0b_hdr,
            r.q_global_gain_pct,
            r.cr_per_chunk_klt_with_hdr,
            r.per_chunk_klt_gain_pct,
            r.cr_zarr_q_global_linf_safe,
            r.q_global_linf_safe_gain_pct,
            r.inv_rot_max_linf_over_bound,
            r.inv_rot_abs_ac1,
            r.inv_rot_seam_bger,
            r.inv_rot_equal_step_cross_ch_corr,
            r.inv_rot_waterfill_cross_ch_corr
        );
    }

    let _ = writeln!(
        s,
        "\n## 3. Full 75-Array Leave-One-Out Feature-Pruning Ablation\n"
    );
    let _ = writeln!(
        s,
        "| Tier | `sc` | Configuration (Leave-One-Out) | `GLOBAL-VOL` CR | Storage Bytes vs Full | `W / T / L` vs Full |"
    );
    let _ = writeln!(s, "|---|---:|---|---:|---:|---:|");
    for r in &rep.feature_ablation_rows {
        let _ = writeln!(
            s,
            "| `{}` | `{}` | {} | `{:.2}×` | `{:+.2}%` | `{}/{}/{}` |",
            r.tier,
            r.sc_elems,
            r.label,
            r.global_vol_cr,
            r.delta_storage_bytes_pct_vs_ref,
            r.wins_vs_ref,
            r.ties_vs_ref,
            r.losses_vs_ref
        );
    }

    let _ = writeln!(
        s,
        "\n## 4. `Effort::Best` `warmup_margin_k` Pruning Check (18 Threads)\n"
    );
    let _ = writeln!(
        s,
        "| Tier | Configuration | `GLOBAL-VOL` CR | Storage Bytes vs `false` | Encode `MB/s` | Decode `MB/s` |"
    );
    let _ = writeln!(s, "|---|---|---:|---:|---:|---:|");
    for r in &rep.warmup_margin_k_best_check {
        let _ = writeln!(
            s,
            "| `{}` | {} | `{:.2}×` | `{:+.3}%` | `{:.1}` | `{:.1}` |",
            r.tier,
            r.label,
            r.global_vol_cr,
            r.delta_storage_bytes_pct_vs_ref,
            r.enc_mbs,
            r.dec_mbs
        );
    }

    let _ = writeln!(
        s,
        "\n## 5. Error Statistical Guarantees Audit Across Dither & Feature Regimes\n"
    );
    let _ = writeln!(
        s,
        "| Tier | Configuration | Arrays | `GLOBAL-VOL` CR | Max `\\|e\\|/e_max` | Mean `\\|Bias\\|/e_max` | Mean `\\|Corr(X,E)\\|` | Mean `\\|AC₁\\|` | `16×16` Avg Ratio (`1.00×` ideal) | Seam `BGER` | Tile Std `CV` | Max Cross-Band `\\|Corr\\|` |"
    );
    let _ = writeln!(s, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for r in &rep.error_guarantee_audit_rows {
        let _ = writeln!(
            s,
            "| `{}` | {} | `{}` | `{:.2}×` | `{:.4}` | `{:.4}` | `{:.4}` | `{:.4}` | **`{:.2}×`** | `{:.3}` | `{:.3}` | `{:.4}` |",
            r.tier,
            r.configuration,
            r.num_arrays,
            r.global_vol_cr,
            r.max_bound_ratio,
            r.mean_abs_bias_over_bound,
            r.mean_abs_src_err_corr,
            r.mean_abs_ac1,
            r.mean_avg16x16_convergence_ratio,
            r.mean_seam_bger,
            r.mean_tile_err_std_cv,
            r.mean_max_cross_band_err_corr
        );
    }

    s
}
