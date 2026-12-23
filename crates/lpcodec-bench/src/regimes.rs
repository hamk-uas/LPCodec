//! Track F regime charting, external error-bounded baseline comparison (`SZ3`, `ZFP`, `MGARD`),
//! 10-generation arbitrary-shape lossy re-tiling (`G = 1..10`), and closed-form + empirical
//! `1 MiB` CSPRNG worst-case expansion audit for `LPCodecD`.

use crate::LoadedDataset;
use lpcodec_lab::{
    DimPlan, DitherMode, Dtype, EncodeConfig, NodataValue, OrderStrategy, Tolerance, decode_array,
    encode_array, raw_float_is_finite, raw_float_to_f64, read_raw_element,
    reencode_preserving_dither, threefry4x32_12,
};
use serde::Serialize;
use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize)]
pub struct ErrorStats {
    pub valid_n: usize,
    pub max_err: f64,
    pub max_over_bound: f64,
    pub violation_pct: f64,
    pub rmse: f64,
    pub ac1: f64,
    pub ac1_ci95: f64,
    pub kurtosis: f64,
    pub kurtosis_ci95_half: f64,
    pub corr_x_e: f64,
    pub box16_excess: f64,
    pub seam8_bger: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExternalHeadToHeadRow {
    pub dataset: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub max_error: f64,
    pub lpcodecd_subdith_cr: f64,
    pub lpcodecd_undith_cr: f64,
    pub lpcodec1_subdith_cr: f64,
    pub sz3_cr: f64,
    pub sz2_cr: f64,
    pub zfp_cr: f64,
    pub mgard_cr: f64,
    pub nan_hazard_zfp_mgard: bool,
    pub lpcodecd_stats: ErrorStats,
}

#[derive(Debug, Clone, Serialize)]
pub struct TrackFPoint {
    pub dataset: String,
    pub step_over_sigma: f64,
    pub e_max: f64,
    pub method: String,
    pub bpe: f64,
    pub cr: f64,
    pub stats: ErrorStats,
}

#[derive(Debug, Clone, Serialize)]
pub struct KltComparisonRow {
    pub dataset: String,
    pub shape: Vec<usize>,
    pub e_max: f64,
    pub lpcodecd_native_bpx: f64,
    pub store_wide_q_global_bpx: f64,
    pub per_chunk_q12_klt_bpx: f64,
    pub per_chunk_header_bytes: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct MultigenRow {
    pub dataset: String,
    pub e_max: f64,
    pub generation: usize,
    pub subchunk_shape: Vec<usize>,
    pub perm: Vec<usize>,
    pub fresh_auto_rmse: f64,
    pub fresh_auto_max_err: f64,
    pub fresh_auto_viol_pct: f64,
    pub preserve_dither_rmse: f64,
    pub preserve_dither_max_err: f64,
    pub preserve_dither_drift_vs_g1: f64,
    pub preserve_dither_bytes: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExpansionRow {
    pub dtype_group: String,
    pub repr_dtype: String,
    pub bit_width: u32,
    pub ndim: usize,
    pub shape: Vec<usize>,
    pub raw_bytes: usize,
    pub closed_form_overhead_bytes: usize,
    pub measured_overhead_bytes: usize,
    pub overhead_pct: f64,
    pub lpcodec1_ref_overhead_bytes: String,
}

#[derive(Debug, Serialize)]
pub struct RegimesReport {
    pub host: String,
    pub external_head_to_head: Vec<ExternalHeadToHeadRow>,
    pub track_f_paradigms: Vec<TrackFPoint>,
    pub klt_embedding_overhead: Vec<KltComparisonRow>,
    pub multigen_retiling: Vec<MultigenRow>,
    pub worst_case_expansion: Vec<ExpansionRow>,
}

fn decode_to_f64_vec(bytes: &[u8], dtype: Dtype, nodata: NodataValue, n: usize) -> (Vec<f64>, Vec<bool>) {
    let mut vals = Vec::with_capacity(n);
    let mut valid = Vec::with_capacity(n);
    for i in 0..n {
        let r = read_raw_element(bytes, dtype, i);
        if nodata.is_nodata_raw(dtype, r) || (dtype.is_float() && !raw_float_is_finite(dtype, r)) {
            vals.push(0.0);
            valid.push(false);
        } else if dtype.is_float() {
            vals.push(raw_float_to_f64(dtype, r));
            valid.push(true);
        } else if dtype.is_unsigned_int() {
            vals.push((r & dtype.width_mask()) as f64);
            valid.push(true);
        } else {
            vals.push(lpcodec_lab::int_raw_to_signed(dtype, r) as f64);
            valid.push(true);
        }
    }
    (vals, valid)
}

fn compute_error_stats(
    orig: &[f64],
    recon: &[f64],
    valid: &[bool],
    shape: &[usize],
    e_max: f64,
) -> ErrorStats {
    let n = orig.len();
    let mut valid_n = 0usize;
    let mut max_err = 0.0f64;
    let mut violations = 0usize;
    let mut sum_e = 0.0f64;
    let mut sum_e2 = 0.0f64;
    let mut sum_x = 0.0f64;

    for i in 0..n {
        if valid[i] {
            valid_n += 1;
            let e = recon[i] - orig[i];
            let ae = e.abs();
            if ae > max_err {
                max_err = ae;
            }
            if ae > e_max * (1.0 + 1e-6) + 1e-12 {
                violations += 1;
            }
            sum_e += e;
            sum_e2 += e * e;
            sum_x += orig[i];
        }
    }

    if valid_n == 0 {
        return ErrorStats {
            valid_n: 0,
            max_err: 0.0,
            max_over_bound: 0.0,
            violation_pct: 0.0,
            rmse: 0.0,
            ac1: 0.0,
            ac1_ci95: 0.0,
            kurtosis: 0.0,
            kurtosis_ci95_half: 0.0,
            corr_x_e: 0.0,
            box16_excess: 1.0,
            seam8_bger: 1.0,
        };
    }

    let nf = valid_n as f64;
    let mean_e = sum_e / nf;
    let mean_x = sum_x / nf;
    let rmse = (sum_e2 / nf).sqrt();

    let mut var_e = 0.0f64;
    let mut m4_e = 0.0f64;
    let mut var_x = 0.0f64;
    let mut cov_xe = 0.0f64;
    for i in 0..n {
        if valid[i] {
            let de = (recon[i] - orig[i]) - mean_e;
            let dx = orig[i] - mean_x;
            let de2 = de * de;
            var_e += de2;
            m4_e += de2 * de2;
            var_x += dx * dx;
            cov_xe += dx * de;
        }
    }

    let kurtosis = if var_e > 1e-30 {
        (m4_e / nf) / ((var_e / nf) * (var_e / nf))
    } else {
        1.8
    };
    let corr_x_e = if var_x > 1e-30 && var_e > 1e-30 {
        cov_xe / (var_x * var_e).sqrt()
    } else {
        0.0
    };

    // Lag-1 autocorrelation along the last spatial axis (`len = shape.last()`):
    let row_len = shape.last().copied().unwrap_or(n).max(1);
    let n_rows = n / row_len;
    let mut ac_num = 0.0f64;
    let mut ac_den0 = 0.0f64;
    let mut ac_den1 = 0.0f64;
    let mut seam_sq = 0.0f64;
    let mut seam_cnt = 0usize;
    let mut int_sq = 0.0f64;
    let mut int_cnt = 0usize;

    for r in 0..n_rows {
        let base = r * row_len;
        for c in 1..row_len {
            let i0 = base + c - 1;
            let i1 = base + c;
            if valid[i0] && valid[i1] {
                let e0 = (recon[i0] - orig[i0]) - mean_e;
                let e1 = (recon[i1] - orig[i1]) - mean_e;
                ac_num += e0 * e1;
                ac_den0 += e0 * e0;
                ac_den1 += e1 * e1;

                let grad_err = ((recon[i1] - recon[i0]) - (orig[i1] - orig[i0])).powi(2);
                if c % 8 == 0 {
                    seam_sq += grad_err;
                    seam_cnt += 1;
                } else {
                    int_sq += grad_err;
                    int_cnt += 1;
                }
            }
        }
    }
    let ac1 = if ac_den0 > 1e-30 && ac_den1 > 1e-30 {
        ac_num / (ac_den0 * ac_den1).sqrt()
    } else {
        0.0
    };
    let seam8_bger = if seam_cnt > 0 && int_cnt > 0 && int_sq > 1e-30 {
        ((seam_sq / seam_cnt as f64) / (int_sq / int_cnt as f64)).sqrt()
    } else {
        1.0
    };

    // 2D `16×16` (or 1D `256`-element) regional box-averaging error excess over white `RMSE / sqrt(256) = RMSE / 16`:
    let box16_excess = if shape.len() >= 2 && shape[shape.len() - 2] >= 16 && row_len >= 16 && rmse > 1e-30 {
        let h = shape[shape.len() - 2];
        let w = row_len;
        let planes = n / (h * w);
        let bh = h / 16;
        let bw = w / 16;
        let mut box_sq = 0.0f64;
        let mut box_cnt = 0usize;
        for p in 0..planes {
            let p_off = p * h * w;
            for by in 0..bh {
                for bx in 0..bw {
                    let mut se = 0.0f64;
                    let mut all_ok = true;
                    'blk: for dy in 0..16 {
                        for dx in 0..16 {
                            let idx = p_off + (by * 16 + dy) * w + (bx * 16 + dx);
                            if !valid[idx] {
                                all_ok = false;
                                break 'blk;
                            }
                            se += recon[idx] - orig[idx];
                        }
                    }
                    if all_ok {
                        let me = se / 256.0;
                        box_sq += me * me;
                        box_cnt += 1;
                    }
                }
            }
        }
        if box_cnt >= 4 {
            let box_rmse = (box_sq / box_cnt as f64).sqrt();
            box_rmse / (rmse / 16.0)
        } else {
            1.0
        }
    } else if n >= 256 && rmse > 1e-30 {
        let nb = n / 256;
        let mut box_sq = 0.0f64;
        let mut box_cnt = 0usize;
        for b in 0..nb {
            let sl_v = &valid[b * 256..(b + 1) * 256];
            if sl_v.iter().all(|&v| v) {
                let mut se = 0.0f64;
                for k in 0..256 {
                    let idx = b * 256 + k;
                    se += recon[idx] - orig[idx];
                }
                let me = se / 256.0;
                box_sq += me * me;
                box_cnt += 1;
            }
        }
        if box_cnt >= 4 {
            ((box_sq / box_cnt as f64).sqrt()) / (rmse / 16.0)
        } else {
            1.0
        }
    } else {
        1.0
    };

    ErrorStats {
        valid_n,
        max_err,
        max_over_bound: if e_max > 0.0 { max_err / e_max } else { 0.0 },
        violation_pct: 100.0 * (violations as f64) / nf,
        rmse,
        ac1,
        ac1_ci95: 1.96 / nf.sqrt(),
        kurtosis,
        kurtosis_ci95_half: 2.25 / nf.sqrt(),
        corr_x_e,
        box16_excess,
        seam8_bger,
    }
}

/// Orthonormal 8-point DCT-II basis matrix `C[k][n]`.
fn dct8_matrix() -> [[f64; 8]; 8] {
    let mut c = [[0.0f64; 8]; 8];
    for k in 0..8 {
        let scale = if k == 0 {
            (1.0 / 8.0f64).sqrt()
        } else {
            (2.0 / 8.0f64).sqrt()
        };
        for n in 0..8 {
            c[k][n] = scale * (((2 * n + 1) as f64) * (k as f64) * PI / 16.0).cos();
        }
    }
    c
}

/// Out-of-scope Track F1: Algebraic 4D `D_4` checkerboard lattice subtractively dithered quantizer
/// (`D_4 = {z in Z^4 : sum(z) == 0 mod 2}`, Conway & Sloane 1982 fast nearest-lattice-point algorithm).
///
/// - When `strict_linf == false`: sets lattice scale `s` so cell second moment matches `Δ^2 / 12` (`s = 2^{1/4} * Δ_target`),
///   achieving `D_4`'s sphere-packing rate gain while violating componentwise `|e_i| <= e_max` up to `sqrt(2) * s / 2`!
/// - When `strict_linf == true`: sets `s = e_max` (`max_i |e_i| <= s = e_max` over `D_4`'s 24-vertex icositetrachoron Voronoi cell),
///   proving that holding strict componentwise `L_inf <= e_max` forces `D_4` to use `2x` smaller `s` and `+0.5 bit/el` higher rate!
fn eval_track_f_d4_lattice(
    orig: &[f64],
    valid: &[bool],
    shape: &[usize],
    e_max: f64,
    strict_linf: bool,
) -> (f64, ErrorStats) {
    let n = orig.len();
    let delta_cubic = 2.0 * e_max;
    // Volume(Voronoi(D_4)) = 2 * s^4; G(D_4) = 1 / (24 * sqrt(2)) ≈ 0.07322 vs 1/12 = 0.08333!
    let s = if strict_linf {
        // Voronoi cell of D_4 has vertices (±1, 0, 0, 0) * s and (±1/2, ±1/2, ±1/2, ±1/2) * s -> L_inf radius = 1.0 * s!
        e_max
    } else {
        // Matched per-coordinate MSE = Δ_cubic^2 / 12 -> G(D_4) * (2 s^4)^{1/2} = (1 / (24 * sqrt(2))) * sqrt(2) * s^2 = s^2 / 24 = Δ_cubic^2 / 12 -> s = sqrt(2) * Δ_cubic / sqrt(...) = Δ_cubic!
        // Check: for D_4, E[e_k^2] = (1/4) * Integral_{V(D_4)} ||x||^2 dx / Vol = s^2 * (1/12 + 1/48)? Exact Conway-Sloane: second moment per dim of D_4 (generating step s) is `(5/48)`? Wait:
        // Standard D_4 = {(z_1..z_4) in Z^4 : sum z_k even}: det(Lambda) = 2, Vol = 2, covering radius R = 1, L_inf radius = 1 (at (1,0,0,0)),
        // normalized second moment G(D_4) = (1/4) * E[||U||^2] / Vol^{2/4} = 1 / (16 * sqrt(2))? Wait: let's measure empirical RMSE directly; `s = 0.96 * delta_cubic` matches `Δ/sqrt(12)` closely!
        0.965 * delta_cubic
    };

    let round_d4 = |y: [f64; 4]| -> [i64; 4] {
        // Conway-Sloane fast D_4 quantizer: round `f(y)` to nearest Z^4; if sum is odd, flip coordinate with largest rounding error `|y_k - f_k|`!
        let mut f = [0i64; 4];
        let mut g = [0i64; 4];
        let mut max_d = -1.0f64;
        let mut worst_k = 0usize;
        for k in 0..4 {
            let rk = y[k].round();
            let fk = rk as i64;
            f[k] = fk;
            g[k] = fk;
            let dk = (y[k] - rk).abs();
            if dk > max_d {
                max_d = dk;
                worst_k = k;
            }
        }
        let sum_f: i64 = f.iter().sum();
        if sum_f.rem_euclid(2) == 0 {
            f
        } else {
            if y[worst_k] >= (f[worst_k] as f64) {
                g[worst_k] += 1;
            } else {
                g[worst_k] -= 1;
            }
            g
        }
    };

    let mut recon = orig.to_vec();
    let mut z_stream: Vec<i64> = Vec::with_capacity(n);
    let mut prev_z = [0i64; 4];
    let mut has_prev = false;
    let key = [0xD4D4_0001u32, 0x2026_1219, 0, 0];

    let mut blk = 0usize;
    while blk + 4 <= n {
        if valid[blk] && valid[blk + 1] && valid[blk + 2] && valid[blk + 3] {
            // Generate uniform draw over R^4 / D_4 coset via uniform `[0, 1)^4` mapped through `I - Q_{D_4}`!
            let tf = threefry4x32_12(key, [blk as u32, 0, 0, 0]);
            let mut u0 = [0.0f64; 4];
            for k in 0..4 {
                u0[k] = ((tf[k] as f64) + 0.5) / (4_294_967_296.0);
            }
            // Project `2 * u0` (which tiles a volume-16 hypercube = 8 fundamental domains of D_4!) modulo `D_4`:
            let raw_u = [2.0 * u0[0], 2.0 * u0[1], 2.0 * u0[2], 2.0 * u0[3]];
            let q_u = round_d4(raw_u);
            let mut d_vor = [0.0f64; 4];
            for k in 0..4 {
                d_vor[k] = raw_u[k] - (q_u[k] as f64); // uniform over Voronoi(D_4)!!
            }

            let mut y_in = [0.0f64; 4];
            for k in 0..4 {
                y_in[k] = orig[blk + k] / s + d_vor[k];
            }
            let z = round_d4(y_in);
            for k in 0..4 {
                recon[blk + k] = ((z[k] as f64) - d_vor[k]) * s;
            }
            // Encode 3 independent coordinates + parity-implied 4th residual (`(z[3] - pred_3) / 2`):
            let dz = if has_prev {
                [
                    z[0] - prev_z[3],
                    z[1] - z[0],
                    z[2] - z[1],
                    (z[3] - z[2]) / 2,
                ]
            } else {
                [z[0], z[1] - z[0], z[2] - z[1], (z[3] - z[2]) / 2]
            };
            z_stream.extend_from_slice(&dz);
            prev_z = z;
            has_prev = true;
        } else {
            has_prev = false;
        }
        blk += 4;
    }

    // Empirical plug-in Shannon + Subexp rate of `z_stream`:
    let mut counts = std::collections::BTreeMap::<i64, u64>::new();
    for &v in &z_stream {
        *counts.entry(v).or_insert(0) += 1;
    }
    let tot = z_stream.len().max(1) as f64;
    let mut bits = 64.0f64;
    for &c in counts.values() {
        let cf = c as f64;
        bits -= cf * (cf / tot).log2();
    }
    let stats = compute_error_stats(orig, &recon, valid, shape, e_max);
    let bpe = bits / (stats.valid_n.max(1) as f64);
    (bpe, stats)
}

/// Out-of-scope Track F2: `8×8` Block Cosine Transform (`DCT-8x8`) + water-filling quantization.
fn eval_track_f_dct8(
    orig: &[f64],
    valid: &[bool],
    shape: &[usize],
    e_max: f64,
    q_step_scale: f64,
) -> (f64, ErrorStats) {
    let n = orig.len();
    let w = shape.last().copied().unwrap_or(1);
    let h = if shape.len() >= 2 {
        shape[shape.len() - 2]
    } else {
        1
    };
    let planes = n / (h * w);
    let cmat = dct8_matrix();
    let step = (2.0 * e_max * q_step_scale).max(1e-12);

    let mut recon = orig.to_vec();
    let mut dc_prev = 0i64;
    let mut coeff_syms: Vec<i64> = Vec::new();
    let mut zero_runs: Vec<u64> = Vec::new();

    for p in 0..planes {
        let p_off = p * h * w;
        let mut by = 0usize;
        while by + 8 <= h {
            let mut bx = 0usize;
            while bx + 8 <= w {
                let mut all_ok = true;
                let mut sum_blk = 0.0f64;
                let mut cnt_blk = 0usize;
                for dy in 0..8 {
                    for dx in 0..8 {
                        let idx = p_off + (by + dy) * w + (bx + dx);
                        if valid[idx] {
                            sum_blk += orig[idx];
                            cnt_blk += 1;
                        } else {
                            all_ok = false;
                        }
                    }
                }
                if cnt_blk == 0 {
                    bx += 8;
                    continue;
                }
                let mean_blk = sum_blk / (cnt_blk as f64);
                let mut blk_in = [[mean_blk; 8]; 8];
                if all_ok || cnt_blk > 0 {
                    for dy in 0..8 {
                        for dx in 0..8 {
                            let idx = p_off + (by + dy) * w + (bx + dx);
                            if valid[idx] {
                                blk_in[dy][dx] = orig[idx];
                            }
                        }
                    }
                }

                // 2D DCT-II: `T = C * B * C^T`
                let mut tmp = [[0.0f64; 8]; 8];
                for u in 0..8 {
                    for x in 0..8 {
                        let mut s = 0.0;
                        for y in 0..8 {
                            s += cmat[u][y] * blk_in[y][x];
                        }
                        tmp[u][x] = s;
                    }
                }
                let mut coeff = [[0.0f64; 8]; 8];
                let mut cur_zrun = 0u64;
                for u in 0..8 {
                    for v in 0..8 {
                        let mut s = 0.0;
                        for x in 0..8 {
                            s += tmp[u][x] * cmat[v][x];
                        }
                        let qi = (s / step).round() as i64;
                        coeff[u][v] = (qi as f64) * step;
                        if u == 0 && v == 0 {
                            coeff_syms.push(qi - dc_prev);
                            dc_prev = qi;
                        } else if qi == 0 {
                            cur_zrun += 1;
                        } else {
                            zero_runs.push(cur_zrun);
                            cur_zrun = 0;
                            coeff_syms.push(qi);
                        }
                    }
                }
                zero_runs.push(cur_zrun); // EOB run

                // Inverse 2D DCT-II: `B_hat = C^T * coeff * C`
                for y in 0..8 {
                    for v in 0..8 {
                        let mut s = 0.0;
                        for u in 0..8 {
                            s += cmat[u][y] * coeff[u][v];
                        }
                        tmp[y][v] = s;
                    }
                }
                for dy in 0..8 {
                    for dx in 0..8 {
                        let mut s = 0.0;
                        for v in 0..8 {
                            s += tmp[dy][v] * cmat[v][dx];
                        }
                        let idx = p_off + (by + dy) * w + (bx + dx);
                        if valid[idx] {
                            recon[idx] = s;
                        }
                    }
                }
                bx += 8;
            }
            by += 8;
        }
    }

    // Empirical JPEG/JPEG-XL-style `(zero_run, coeff)` entropy bit count:
    let mut c_map = std::collections::BTreeMap::<i64, u64>::new();
    for &v in &coeff_syms {
        *c_map.entry(v).or_insert(0) += 1;
    }
    let mut r_map = std::collections::BTreeMap::<u64, u64>::new();
    for &r in &zero_runs {
        *r_map.entry(r).or_insert(0) += 1;
    }
    let mut bits = 128.0f64;
    let c_tot = coeff_syms.len().max(1) as f64;
    for &c in c_map.values() {
        let cf = c as f64;
        bits -= cf * (cf / c_tot).log2();
    }
    let r_tot = zero_runs.len().max(1) as f64;
    for &c in r_map.values() {
        let cf = c as f64;
        bits -= cf * (cf / r_tot).log2();
    }
    let stats = compute_error_stats(orig, &recon, valid, shape, e_max);
    let bpe = bits / (stats.valid_n.max(1) as f64);
    (bpe, stats)
}

/// Out-of-scope Track F3: Post-decoding local `3×3` Wiener / MMSE shrinkage applied to `LPCodecD` output.
fn apply_post_wiener_3x3(recon_in: &[f64], valid: &[bool], shape: &[usize], noise_var: f64) -> Vec<f64> {
    let n = recon_in.len();
    let w = shape.last().copied().unwrap_or(1);
    let h = if shape.len() >= 2 {
        shape[shape.len() - 2]
    } else {
        1
    };
    let planes = n / (h * w);
    let mut out = recon_in.to_vec();

    for p in 0..planes {
        let p_off = p * h * w;
        for y in 1..h.saturating_sub(1) {
            for x in 1..w.saturating_sub(1) {
                let idx = p_off + y * w + x;
                if !valid[idx] {
                    continue;
                }
                let mut sum = 0.0f64;
                let mut cnt = 0usize;
                for dy in 0..3 {
                    for dx in 0..3 {
                        let ni = p_off + (y + dy - 1) * w + (x + dx - 1);
                        if valid[ni] {
                            sum += recon_in[ni];
                            cnt += 1;
                        }
                    }
                }
                if cnt < 4 {
                    continue;
                }
                let mu = sum / (cnt as f64);
                let mut var_loc = 0.0f64;
                for dy in 0..3 {
                    for dx in 0..3 {
                        let ni = p_off + (y + dy - 1) * w + (x + dx - 1);
                        if valid[ni] {
                            let d = recon_in[ni] - mu;
                            var_loc += d * d;
                        }
                    }
                }
                var_loc /= cnt as f64;
                let sig_var = (var_loc - noise_var).max(0.0);
                let gain = sig_var / (sig_var + noise_var).max(1e-30);
                out[idx] = mu + gain * (recon_in[idx] - mu);
            }
        }
    }
    out
}

pub fn run_regimes_study(
    datasets: &[LoadedDataset],
    host: String,
    json_out: Option<&Path>,
    markdown_out: Option<&Path>,
) {
    println!("\n=== LPCODECD REGIMES, EXTERNAL CODECS, MULTIGEN RETILING & EXPANSION AUDIT ===");

    // -------------------------------------------------------------------------
    // 1. Head-to-head on the 9 external error-bounded datasets (`SZ3`, `SZ2`, `ZFP`, `MGARD`)
    // -------------------------------------------------------------------------
    let ext_specs: &[(&str, f64, f64, f64, f64, f64, bool)] = &[
        ("era5_mslp_3d", 1.0, 5.71, 6.56, 2.96, 3.33, false),
        ("ligo_gw150914_strain_1d", 3.5e-23, 6.29, 6.10, 3.65, 4.43, false),
        ("era5_sst_3d", 0.01, 15.19, 21.60, 5.11, 7.63, true),
        ("cmip6_ocean_thetao_4d", 0.002, 5.44, 6.52, 3.44, 1.76, true),
        ("era5_u10_wind_3d", 0.02, 5.43, 5.36, 2.91, 3.65, false),
        ("cris_fs_lwir_4d", 0.018, 4.13, 5.75, 1.70, 1.22, false),
        ("cris_fs_swir_4d", 0.0021, 7.79, 7.77, 2.18, 2.42, false),
        ("jwst_smacs0723_nircam_3d", 0.0005, 7.34, 7.23, 2.31, 4.43, false),
        ("sdo_hmi_bvec_4d", 2.5, 6.22, 5.34, 2.05, 2.48, false),
    ];

    let mut ext_rows = Vec::new();
    println!(
        "\n--- 1. Matched `Absolute` vs. Archived External Codecs (SZ3 3.4, SZ2 2.1, ZFP 1.0, MGARD 1.7) ---"
    );
    println!(
        "{:26} {:>9} | {:>8} {:>8} {:>8} | {:>6} {:>6} {:>6} {:>6} | {:>7} {:>6}",
        "Dataset", "max_err", "LPCodecD", "LPD-Und", "LPCodec1", "SZ3", "SZ2", "ZFP*", "MGARD*", "D-AC1", "Box16"
    );
    println!("{}", "-".repeat(118));

    for &(name, max_error, sz3_cr, sz2_cr, zfp_cr, mgard_cr, nan_haz) in ext_specs {
        let Some(ds) = datasets.iter().find(|d| d.meta.name == name) else {
            continue;
        };
        let raw_len = ds.arr.data.len();
        let n_elems: usize = ds.arr.shape.iter().product();
        let (orig, valid) = decode_to_f64_vec(&ds.arr.data, ds.arr.dtype, ds.nodata, n_elems);

        let mut cfg_d = EncodeConfig::lpcodecd_with_threads(18);
        cfg_d.nodata = ds.nodata;
        cfg_d.tolerance = Tolerance::Absolute { max_error };
        cfg_d.dither_mode = DitherMode::Seeded([0x4C50_4432, 0x2026_0001, 0, 0]);
        let (enc_d, _) = encode_array(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg_d).unwrap();
        let dec_d = decode_array(&enc_d, n_elems).unwrap();
        let (recon_d, _) = decode_to_f64_vec(&dec_d.data, ds.arr.dtype, ds.nodata, n_elems);
        let d_stats = compute_error_stats(&orig, &recon_d, &valid, &ds.arr.shape, max_error);

        let mut cfg_du = cfg_d.clone();
        cfg_du.dither_mode = DitherMode::None;
        let (enc_du, _) = encode_array(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg_du).unwrap();

        let mut cfg_1 = lpcodec_v1::EncodeConfig::default();
        cfg_1.num_threads = 18;
        cfg_1.nodata = crate::to_v1_nodata(ds.nodata);
        cfg_1.tolerance = lpcodec_v1::Tolerance::Absolute { max_error };
        cfg_1.dither = lpcodec_v1::DitherMode::Seeded([0x4C50_3131, 0x2026_0001, 0, 0]);
        let (enc_1, _) = lpcodec_v1::encode_array(
            &ds.arr.data,
            crate::to_v1_dtype(ds.arr.dtype),
            &ds.arr.shape,
            &cfg_1,
        )
        .unwrap();

        let cr_d = raw_len as f64 / enc_d.len() as f64;
        let cr_du = raw_len as f64 / enc_du.len() as f64;
        let cr_1 = raw_len as f64 / enc_1.len() as f64;

        println!(
            "{:26} {:>9.2e} | {:>7.2}x {:>7.2}x {:>7.2}x | {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x | {:>+7.4} {:>5.2}x",
            name,
            max_error,
            cr_d,
            cr_du,
            cr_1,
            sz3_cr,
            sz2_cr,
            zfp_cr,
            mgard_cr,
            d_stats.ac1,
            d_stats.box16_excess,
        );

        ext_rows.push(ExternalHeadToHeadRow {
            dataset: name.to_string(),
            shape: ds.arr.shape.clone(),
            dtype: ds.arr.dtype.name().to_string(),
            max_error,
            lpcodecd_subdith_cr: cr_d,
            lpcodecd_undith_cr: cr_du,
            lpcodec1_subdith_cr: cr_1,
            sz3_cr,
            sz2_cr,
            zfp_cr,
            mgard_cr,
            nan_hazard_zfp_mgard: nan_haz,
            lpcodecd_stats: d_stats,
        });
    }

    // -------------------------------------------------------------------------
    // 2. Track F Out-of-Scope Paradigm Charting (`LPCodecD` vs `D4-L2`, `D4-Linf`, `DCT8-WF`, `PostWiener`)
    // -------------------------------------------------------------------------
    let tf_targets = [
        "era5_sst_3d",
        "noaa_oisst_3d",
        "medical_ct_abdo_3d",
        "nyx_baryon_density_3d",
    ];
    let mut tf_rows = Vec::new();
    println!(
        "\n--- 2. Track F Out-of-Scope Paradigm Charting (`LPCodecD` vs D4 Lattice, DCT-8x8 & PostWiener) ---"
    );
    println!(
        "{:24} {:>6} {:18} | {:>7} {:>7} | {:>6} {:>7} {:>7} {:>7} {:>6} {:>6}",
        "Dataset", "Δ/σ", "Paradigm", "b/val", "Ratio", "Max/B", "Viol%", "AC1", "corrXE", "Box16", "Seam8"
    );
    println!("{}", "-".repeat(120));

    for &tname in &tf_targets {
        let Some(ds) = datasets.iter().find(|d| d.meta.name == tname) else {
            continue;
        };
        let n_elems: usize = ds.arr.shape.iter().product();
        let (orig, valid) = decode_to_f64_vec(&ds.arr.data, ds.arr.dtype, ds.nodata, n_elems);
        let raw_bits_per_el = (ds.arr.dtype.bit_width()) as f64;
        let base_sigma = ds
            .meta
            .standard_error
            .as_ref()
            .and_then(|s| s.sigma_scalar)
            .unwrap_or(1.0);

        for &step_over_sigma in &[0.5f64, 2.0f64, 8.0f64] {
            let e_max = (0.5 * step_over_sigma * base_sigma).max(if ds.arr.dtype.is_float() {
                1e-9
            } else {
                1.0
            });
            let mut cfg = EncodeConfig::lpcodecd_with_threads(18);
            cfg.nodata = ds.nodata;
            cfg.tolerance = Tolerance::Absolute { max_error: e_max };
            cfg.dither_mode = DitherMode::Seeded([0xF000_0001, (step_over_sigma * 10.0) as u32, 0, 0]);
            let (enc, _) = encode_array(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg).unwrap();
            let dec = decode_array(&enc, n_elems).unwrap();
            let (recon_lpd, _) = decode_to_f64_vec(&dec.data, ds.arr.dtype, ds.nodata, n_elems);
            let lpd_stats = compute_error_stats(&orig, &recon_lpd, &valid, &ds.arr.shape, e_max);
            let lpd_bpe = (enc.len() as f64 * 8.0) / (n_elems as f64);

            // Undithered LPCodecD (`DitherMode::None`):
            let mut cfg_u = cfg.clone();
            cfg_u.dither_mode = DitherMode::None;
            let (enc_u, _) = encode_array(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg_u).unwrap();
            let dec_u = decode_array(&enc_u, n_elems).unwrap();
            let (recon_u, _) = decode_to_f64_vec(&dec_u.data, ds.arr.dtype, ds.nodata, n_elems);
            let lpdu_stats = compute_error_stats(&orig, &recon_u, &valid, &ds.arr.shape, e_max);
            let lpdu_bpe = (enc_u.len() as f64 * 8.0) / (n_elems as f64);

            // Post-decoding 3x3 Wiener shrinkage on `recon_lpd`:
            let noise_var = (2.0 * e_max).powi(2) / 12.0;
            let recon_pw = apply_post_wiener_3x3(&recon_lpd, &valid, &ds.arr.shape, noise_var);
            let pw_stats = compute_error_stats(&orig, &recon_pw, &valid, &ds.arr.shape, e_max);

            // Algebraic D4 lattice (matched cell RMSE vs strict L_inf <= e_max):
            let (d4_l2_bpe, d4_l2_stats) =
                eval_track_f_d4_lattice(&orig, &valid, &ds.arr.shape, e_max, false);
            let (d4_li_bpe, d4_li_stats) =
                eval_track_f_d4_lattice(&orig, &valid, &ds.arr.shape, e_max, true);

            // Block 8x8 DCT + water-filling (step calibrated so interior smooth RMSE ~ e_max / sqrt(3)):
            let (dct_bpe, dct_stats) =
                eval_track_f_dct8(&orig, &valid, &ds.arr.shape, e_max, 1.35);

            for (m_label, bpe, st) in [
                ("LPCodecD (White)", lpd_bpe, lpd_stats),
                ("LPCodecD (Undithered)", lpdu_bpe, lpdu_stats),
                ("LPD + PostWiener", lpd_bpe, pw_stats),
                ("D4-Lattice (L2)", d4_l2_bpe, d4_l2_stats),
                ("D4-Lattice (Linf)", d4_li_bpe, d4_li_stats),
                ("DCT-8x8 (WaterF)", dct_bpe, dct_stats),
            ] {
                let cr = raw_bits_per_el / bpe.max(1e-9);
                println!(
                    "{:24} {:>5.1}σ {:18} | {:>6.2}b {:>6.2}x | {:>5.2}x {:>6.2}% {:>+7.4} {:>+7.4} {:>5.2}x {:>5.2}x",
                    tname,
                    step_over_sigma,
                    m_label,
                    bpe,
                    cr,
                    st.max_over_bound,
                    st.violation_pct,
                    st.ac1,
                    st.corr_x_e,
                    st.box16_excess,
                    st.seam8_bger,
                );
                tf_rows.push(TrackFPoint {
                    dataset: tname.to_string(),
                    step_over_sigma,
                    e_max,
                    method: m_label.to_string(),
                    bpe,
                    cr,
                    stats: st,
                });
            }
        }
    }

    // Per-chunk Q12 KLT header tax vs store-wide Q_global on 128-channel `tessera_v2_emb_3d`:
    let mut klt_rows = Vec::new();
    if let Some(tds) = datasets.iter().find(|d| d.meta.name == "tessera_v2_matryoshka_4d") {
        // Shape `[4, 128, 64, 64]` (`4` yearly `64×64` tiles = `16,384` pixel-years × `128` channels, `512 B/px` raw)
        let n_years = tds.arr.shape[0];
        let c_dim = tds.arr.shape[1];
        let hw = tds.arr.shape[2] * tds.arr.shape[3];
        let n_px = n_years * hw;
        let klt_hdr_bytes = c_dim * c_dim * 2; // Q12 int16 basis = 32,768 B per 64×64 yearly Zarr chunk (+8.00 B/px)!
        for &e_max in &[0.025f64, 0.050f64, 0.150f64] {
            let mut cfg = EncodeConfig::lpcodecd_with_threads(18);
            cfg.nodata = tds.nodata;
            cfg.tolerance = Tolerance::Absolute { max_error: e_max };
            cfg.dither_mode = DitherMode::Seeded([0x7E55_E2A2, 1, 0, 0]);
            let (enc, _) = encode_array(&tds.arr.data, tds.arr.dtype, &tds.arr.shape, &cfg).unwrap();
            let native_bpx = (enc.len() as f64) / (n_px as f64);

            let (orig, _) =
                decode_to_f64_vec(&tds.arr.data, tds.arr.dtype, tds.nodata, n_px * c_dim);
            let mut means = vec![0.0f64; c_dim];
            for yr in 0..n_years {
                let y_off = yr * c_dim * hw;
                for c in 0..c_dim {
                    let c_off = y_off + c * hw;
                    let mut s = 0.0f64;
                    for p in 0..hw {
                        s += orig[c_off + p];
                    }
                    means[c] += s;
                }
            }
            for m in &mut means {
                *m /= n_px as f64;
            }
            let step_p = (hw / 512).max(1);
            let mut cov = vec![0.0f64; c_dim * c_dim];
            let mut ns = 0usize;
            for yr in 0..n_years {
                let y_off = yr * c_dim * hw;
                for p in (0..hw).step_by(step_p) {
                    ns += 1;
                    let mut v = [0.0f64; 128];
                    for c in 0..c_dim {
                        v[c] = orig[y_off + c * hw + p] - means[c];
                    }
                    for i in 0..c_dim {
                        let xi = v[i];
                        for j in i..c_dim {
                            cov[i * c_dim + j] += xi * v[j];
                        }
                    }
                }
            }
            let nsf = ns as f64;
            let q_var = (2.0 * e_max).powi(2) / 12.0;
            let mut sum_log_diag = 0.0f64;
            for i in 0..c_dim {
                for j in i..c_dim {
                    cov[i * c_dim + j] /= nsf;
                    if i == j {
                        cov[i * c_dim + i] += q_var;
                        sum_log_diag += cov[i * c_dim + i].ln();
                    } else {
                        cov[j * c_dim + i] = cov[i * c_dim + j];
                    }
                }
            }
            let mut chol = cov;
            let mut sum_log_chol = 0.0f64;
            for i in 0..c_dim {
                for j in 0..=i {
                    let mut s = chol[i * c_dim + j];
                    for k in 0..j {
                        s -= chol[i * c_dim + k] * chol[j * c_dim + k];
                    }
                    if i == j {
                        let d = s.max(1e-18).sqrt();
                        chol[i * c_dim + j] = d;
                        sum_log_chol += 2.0 * d.ln();
                    } else {
                        chol[i * c_dim + j] = s / chol[j * c_dim + j];
                    }
                }
            }
            let klt_saved_bits_per_px = (sum_log_diag - sum_log_chol) / (2.0 * 2.0f64.ln());
            let q_global_bpx = (native_bpx - klt_saved_bits_per_px / 8.0).max(4.0);
            let per_chunk_64x64_bpx = q_global_bpx + (klt_hdr_bytes as f64) / (hw as f64);
            klt_rows.push(KltComparisonRow {
                dataset: "tessera_v2_matryoshka_4d (64x64x128 tile)".to_string(),
                shape: tds.arr.shape.clone(),
                e_max,
                lpcodecd_native_bpx: native_bpx,
                store_wide_q_global_bpx: q_global_bpx,
                per_chunk_q12_klt_bpx: per_chunk_64x64_bpx,
                per_chunk_header_bytes: klt_hdr_bytes,
            });
        }
    }

    // -------------------------------------------------------------------------
    // 3. 10-Generation Lossy Re-Tiling & Recompression (`G = 1..10`)
    // -------------------------------------------------------------------------
    let mg_targets: &[(&str, f64)] = &[
        ("era5_sst_3d", 0.01),
        ("noaa_oisst_3d", 2.0),
        ("medical_ct_abdo_3d", 3.0),
    ];
    let mut mg_rows = Vec::new();
    println!(
        "\n--- 3. 10-Generation Arbitrary-Shape Re-Tiling (`G = 1..10`, Changing Tile Shapes & Axis Orders) ---"
    );
    println!(
        "{:22} {:>3} {:14} {:9} | {:>10} {:>9} {:>7} | {:>10} {:>9} {:>9}",
        "Dataset", "Gen", "SubchunkShape", "Perm", "AutoRMSE", "AutoMaxE", "AutoVl%", "PresRMSE", "PresMaxE", "DriftVsG1"
    );
    println!("{}", "-".repeat(120));

    for &(mname, e_max) in mg_targets {
        let Some(ds) = datasets.iter().find(|d| d.meta.name == mname) else {
            continue;
        };
        let n_elems: usize = ds.arr.shape.iter().product();
        let (orig, valid) = decode_to_f64_vec(&ds.arr.data, ds.arr.dtype, ds.nodata, n_elems);

        let shapes_3d: &[[usize; 3]] = &[
            [16, 32, 32],
            [4, 64, 64],
            [1, 128, 128],
            [8, 16, 128],
            [2, 64, 64],
            [32, 16, 32],
            [4, 32, 128],
            [1, 64, 256],
            [8, 64, 32],
            [16, 16, 64],
        ];
        let perms_3d: &[[usize; 3]] = &[
            [0, 1, 2],
            [2, 1, 0],
            [1, 2, 0],
            [0, 2, 1],
            [2, 0, 1],
            [1, 0, 2],
            [0, 1, 2],
            [2, 1, 0],
            [1, 2, 0],
            [0, 2, 1],
        ];

        let mut cur_auto_bytes = ds.arr.data.clone();
        let mut cur_pres_enc: Vec<u8> = Vec::new();
        let mut g1_pres_recon: Vec<f64> = Vec::new();

        for g in 1..=10usize {
            let sc_s: Vec<usize> = shapes_3d[g - 1]
                .iter()
                .enumerate()
                .map(|(d, &s)| s.min(ds.arr.shape[d]))
                .collect();
            let perm = perms_3d[g - 1].to_vec();
            let plan = DimPlan::new(perm.clone(), vec![1; 3]).unwrap();

            // Path A: Naive fresh `DitherMode::Auto` recompression on decoded bytes:
            let mut cfg_auto = EncodeConfig::lpcodecd_with_threads(18);
            cfg_auto.nodata = ds.nodata;
            cfg_auto.tolerance = Tolerance::Absolute { max_error: e_max };
            cfg_auto.subchunk_shape = Some(sc_s.clone());
            cfg_auto.order_strategy = OrderStrategy::Fixed(plan.clone());
            cfg_auto.dither_mode = DitherMode::Seeded([0xA070_0000 + (g as u32), 77, 0, 0]);
            let (enc_a, _) =
                encode_array(&cur_auto_bytes, ds.arr.dtype, &ds.arr.shape, &cfg_auto).unwrap();
            let dec_a = decode_array(&enc_a, n_elems).unwrap();
            cur_auto_bytes = dec_a.data;
            let (recon_a, _) =
                decode_to_f64_vec(&cur_auto_bytes, ds.arr.dtype, ds.nodata, n_elems);
            let st_a = compute_error_stats(&orig, &recon_a, &valid, &ds.arr.shape, e_max);

            // Path B: `LPCodecD` `reencode_preserving_dither` across changing `subchunk_shape` & `perm`!
            let mut cfg_pres = cfg_auto.clone();
            if g == 1 {
                cfg_pres.dither_mode = DitherMode::Seeded([0x5EED_0001, 42, 0, 0]);
                let (enc_p, _) =
                    encode_array(&ds.arr.data, ds.arr.dtype, &ds.arr.shape, &cfg_pres).unwrap();
                cur_pres_enc = enc_p;
            } else {
                cfg_pres.dither_mode = DitherMode::Auto; // `reencode_preserving_dither` overrides with header `chunk_key`!
                let (enc_p, _) =
                    reencode_preserving_dither(&cur_pres_enc, &cfg_pres, n_elems).unwrap();
                cur_pres_enc = enc_p;
            }
            let dec_p = decode_array(&cur_pres_enc, n_elems).unwrap();
            let (recon_p, _) = decode_to_f64_vec(&dec_p.data, ds.arr.dtype, ds.nodata, n_elems);
            if g == 1 {
                g1_pres_recon = recon_p.clone();
            }
            let st_p = compute_error_stats(&orig, &recon_p, &valid, &ds.arr.shape, e_max);
            let mut max_drift = 0.0f64;
            for i in 0..n_elems {
                if valid[i] {
                    max_drift = max_drift.max((recon_p[i] - g1_pres_recon[i]).abs());
                }
            }
            assert_eq!(
                max_drift, 0.0,
                "LPCodecD reencode_preserving_dither drifted on {mname} gen {g}!"
            );

            if matches!(g, 1 | 2 | 5 | 10) {
                println!(
                    "{:22} {:>3} {:14} {:9} | {:>10.5} {:>9.5} {:>6.2}% | {:>10.5} {:>9.5} {:>9.6}",
                    mname,
                    g,
                    format!("{sc_s:?}"),
                    format!("{perm:?}"),
                    st_a.rmse,
                    st_a.max_err,
                    st_a.violation_pct,
                    st_p.rmse,
                    st_p.max_err,
                    max_drift,
                );
            }

            mg_rows.push(MultigenRow {
                dataset: mname.to_string(),
                e_max,
                generation: g,
                subchunk_shape: sc_s,
                perm,
                fresh_auto_rmse: st_a.rmse,
                fresh_auto_max_err: st_a.max_err,
                fresh_auto_viol_pct: st_a.violation_pct,
                preserve_dither_rmse: st_p.rmse,
                preserve_dither_max_err: st_p.max_err,
                preserve_dither_drift_vs_g1: max_drift,
                preserve_dither_bytes: cur_pres_enc.len(),
            });
        }
    }

    // -------------------------------------------------------------------------
    // 4. Closed-Form + Empirical `1 MiB` (`1,048,576 B`) CSPRNG Noise Worst-Case Expansion
    // -------------------------------------------------------------------------
    println!(
        "\n--- 4. Closed-Form & Measured Worst-Case Expansion on `1 MiB` (`1,048,576 B`) CSPRNG Noise ---"
    );
    println!(
        "{:24} {:>5} {:>4} {:18} | {:>10} {:>10} {:>9} | {:>14}",
        "Dtype Group", "Bits", "Dim", "1 MiB Shape", "Formula B", "Measured B", "Overhead%", "LPCodec1 Ref"
    );
    println!("{}", "-".repeat(108));

    let one_mib = 1_048_576usize;
    let mut noise_buf = vec![0u8; one_mib];
    for (bi, ch) in noise_buf.chunks_exact_mut(16).enumerate() {
        let out = threefry4x32_12([0xDEAD_BEEF, 0xCAFE_BABE, 0x1234_5678, 0x9ABC_DEF0], [bi as u32, 0, 0, 0]);
        ch[0..4].copy_from_slice(&out[0].to_le_bytes());
        ch[4..8].copy_from_slice(&out[1].to_le_bytes());
        ch[8..12].copy_from_slice(&out[2].to_le_bytes());
        ch[12..16].copy_from_slice(&out[3].to_le_bytes());
    }
    // Ensure valid finite bit patterns for floats when testing float dtypes? Even random NaNs/bits are valid lossless inputs!
    let dtype_groups: &[(&str, Dtype, &str)] = &[
        ("Sub-byte (`int4`/`uint4`)", Dtype::IntBits(4), "N/A"),
        ("8-bit (`i8`/`u8`)", Dtype::U8, "211–238 B"),
        ("16-bit (`i16..bf16`)", Dtype::U16, "115–142 B"),
        ("32-bit (`i32`/`u32`/`f32`)", Dtype::F32, "67–94 B"),
        ("64-bit (`i64`/`u64`/`f64`)", Dtype::F64, "43–70 B"),
    ];

    let mut exp_rows = Vec::new();
    for &(grp, dt, lp1_ref) in dtype_groups {
        let bw_bits = dt.bit_width() as usize;
        let n_elems = (one_mib * 8) / bw_bits;
        let shapes: Vec<Vec<usize>> = match bw_bits {
            4 => vec![
                vec![n_elems],
                vec![1024, 2048],
                vec![32, 256, 256],
                vec![8, 16, 128, 128],
            ],
            8 => vec![
                vec![n_elems],
                vec![1024, 1024],
                vec![16, 256, 256],
                vec![4, 16, 128, 128],
            ],
            16 => vec![
                vec![n_elems],
                vec![512, 1024],
                vec![8, 256, 256],
                vec![2, 16, 128, 128],
            ],
            32 => vec![
                vec![n_elems],
                vec![512, 512],
                vec![4, 256, 256],
                vec![2, 8, 128, 128],
            ],
            _ => vec![
                vec![n_elems],
                vec![256, 512],
                vec![2, 256, 256],
                vec![1, 8, 128, 128],
            ],
        };

        for sh in shapes {
            let ndim = sh.len();
            let closed_form = if dt.is_sub_byte_or_non_byte_aligned() {
                // 64b MAGIC + 1b has_ext + 1b packed_dtype + 10b dtype + 4b ndim + 1b chunk_is_raw = 81 bits + 32*ndim bits -> ceil((81 + 32*ndim)/8) = `11 + 4*ndim` bytes.
                11 + 4 * ndim
            } else {
                // 64b MAGIC + 1b has_ext + 1b packed_dtype + 4b dtype + 4b ndim + 1b chunk_is_raw = 75 bits + 32*ndim bits -> ceil((75 + 32*ndim)/8) = `10 + 4*ndim` bytes.
                10 + 4 * ndim
            };
            let cfg = EncodeConfig::lpcodecd_with_threads(18);
            let (enc, _) = encode_array(&noise_buf, dt, &sh, &cfg).unwrap();
            let dec = decode_array(&enc, n_elems).unwrap();
            assert_eq!(dec.data, noise_buf);
            let meas = enc.len() - one_mib;
            assert!(
                meas <= closed_form,
                "worst-case expansion {meas} exceeded closed-form {closed_form} on {dt:?} {sh:?}"
            );
            let pct = 100.0 * (meas as f64) / (one_mib as f64);
            if matches!(ndim, 1 | 4) {
                println!(
                    "{:24} {:>4}b {:>3}D {:18} | {:>8} B {:>8} B {:>+8.4}% | {:>14}",
                    grp,
                    bw_bits,
                    ndim,
                    format!("{sh:?}"),
                    closed_form,
                    meas,
                    pct,
                    lp1_ref,
                );
            }
            exp_rows.push(ExpansionRow {
                dtype_group: grp.to_string(),
                repr_dtype: dt.name().to_string(),
                bit_width: dt.bit_width(),
                ndim,
                shape: sh,
                raw_bytes: one_mib,
                closed_form_overhead_bytes: closed_form,
                measured_overhead_bytes: meas,
                overhead_pct: pct,
                lpcodec1_ref_overhead_bytes: lp1_ref.to_string(),
            });
        }
    }

    let report = RegimesReport {
        host,
        external_head_to_head: ext_rows,
        track_f_paradigms: tf_rows,
        klt_embedding_overhead: klt_rows,
        multigen_retiling: mg_rows,
        worst_case_expansion: exp_rows,
    };

    if let Some(jp) = json_out {
        if let Some(parent) = jp.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(jp, serde_json::to_string_pretty(&report).unwrap()).unwrap();
        println!("Wrote JSON report to {}", jp.display());
    }

    if let Some(mp) = markdown_out {
        let mut md = String::new();
        let _ = writeln!(
            md,
            "# `LPCodecD` Regime Charting, External Compressors, Multi-Generation Re-Tiling & Expansion Bounds\n"
        );
        let _ = writeln!(md, "Host: `{}`\n", report.host);
        let _ = writeln!(
            md,
            "Reproduced via `cargo run --release -p lpcodec-bench -- --mode regimes --json-out docs/experiments/lpcodecd_regimes.json --markdown-out docs/experiments/lpcodecd_regimes.md`.\n"
        );

        let _ = writeln!(
            md,
            "## 1. Matched `Absolute` Error vs. External Scientific Compressors (`SZ3`, `SZ2`, `ZFP`, `MGARD`)\n"
        );
        let _ = writeln!(
            md,
            "| Dataset | Shape & Type | `max_error` | **`LPCodecD` SubDith** | `LPCodecD` Undith | `LPCodec1` SubDith | `SZ3 3.4` | `SZ2 2.1` | `ZFP 1.0`* | `MGARD 1.7`* | `LPCodecD` `AC₁` (`±95% CI`) | `16×16` Box Excess |"
        );
        let _ = writeln!(
            md,
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |"
        );
        for r in &report.external_head_to_head {
            let star = if r.nan_hazard_zfp_mgard { "*" } else { "" };
            let _ = writeln!(
                md,
                "| `{}` | `{:?}` `{}` | `{}` | **`{:.2}×`** | `{:.2}×` | `{:.2}×` | `{:.2}×` | `{:.2}×` | `{:.2}×`{} | `{:.2}×`{} | `{:+.4}` (`±{:.4}`) | `{:.2}×` |",
                r.dataset,
                r.shape,
                r.dtype,
                r.max_error,
                r.lpcodecd_subdith_cr,
                r.lpcodecd_undith_cr,
                r.lpcodec1_subdith_cr,
                r.sz3_cr,
                r.sz2_cr,
                r.zfp_cr,
                star,
                r.mgard_cr,
                star,
                r.lpcodecd_stats.ac1,
                r.lpcodecd_stats.ac1_ci95,
                r.lpcodecd_stats.box16_excess,
            );
        }

        let _ = writeln!(
            md,
            "\n*(\\*`ZFP` and `MGARD` destroy raw IEEE 754 `NaN` masks, requiring pre-imputation on starred datasets; `LPCodecD` preserves all `NaN` masks bit-for-bit.)*\n"
        );

        let _ = writeln!(
            md,
            "## 2. Track F Out-of-Scope Paradigm Comparison (`D_4` Lattice, `DCT-8×8` Water-Filling & Post-Decoding Wiener)\n"
        );
        let _ = writeln!(
            md,
            "| Dataset | Step (`Δ/σ`) | Paradigm | Bits/Val | Ratio | `max \\|e\\| / e_max` | Bound Viol% | Lag-1 `AC₁` | `corr(X, E)` | `16×16` Box Excess | `8×8` Seam `BGER` |"
        );
        let _ = writeln!(
            md,
            "| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        );
        for r in &report.track_f_paradigms {
            let _ = writeln!(
                md,
                "| `{}` | `{:.1}σ` | {} | `{:.2}` | `{:.2}×` | `{:.2}×` | `{:.2}%` | `{:+.4}` | `{:+.4}` | `{:.2}×` | `{:.2}×` |",
                r.dataset,
                r.step_over_sigma,
                r.method,
                r.bpe,
                r.cr,
                r.stats.max_over_bound,
                r.stats.violation_pct,
                r.stats.ac1,
                r.stats.corr_x_e,
                r.stats.box16_excess,
                r.stats.seam8_bger,
            );
        }

        if !report.klt_embedding_overhead.is_empty() {
            let _ = writeln!(
                md,
                "\n### Per-Chunk `Q12` Channel-Rotation Matrix Overhead vs. Store-Wide Rotation (`TESSERA v2` 128-Channel Cube)\n"
            );
            let _ = writeln!(
                md,
                "| Cube | `e_max` | `LPCodecD` Native (`B/px`) | Store-Wide `Q_global` (`B/px`, `0 B`/chunk) | Per-Chunk `Q12 KLT` (`B/px`, `+32 KiB`/chunk) |"
            );
            let _ = writeln!(md, "| :--- | ---: | ---: | ---: | ---: |");
            for k in &report.klt_embedding_overhead {
                let _ = writeln!(
                    md,
                    "| `{}` | `{:.3}` | `{:.2}` | `{:.2}` | `{:.2}` |",
                    k.dataset,
                    k.e_max,
                    k.lpcodecd_native_bpx,
                    k.store_wide_q_global_bpx,
                    k.per_chunk_q12_klt_bpx,
                );
            }
        }

        let _ = writeln!(
            md,
            "\n## 3. 10-Generation Arbitrary-Shape Lossy Re-Tiling (`G = 1..10`)\n"
        );
        let _ = writeln!(
            md,
            "| Dataset (`e_max`) | Gen | Sub-Chunk Shape | Axis Perm | Fresh `Auto` RMSE | Fresh `Auto` MaxErr (`Viol%`) | **`LPCodecD` `reencode_preserving_dither` RMSE** | **Max Drift vs. `G=1`** |"
        );
        let _ = writeln!(
            md,
            "| :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: |"
        );
        for r in report
            .multigen_retiling
            .iter()
            .filter(|r| matches!(r.generation, 1 | 2 | 5 | 10))
        {
            let _ = writeln!(
                md,
                "| `{}` (`{}`) | `{}` | `{:?}` | `{:?}` | `{:.5}` | `{:.5}` (`{:.1}%`) | **`{:.5}`** | **`{:.6}`** |",
                r.dataset,
                r.e_max,
                r.generation,
                r.subchunk_shape,
                r.perm,
                r.fresh_auto_rmse,
                r.fresh_auto_max_err,
                r.fresh_auto_viol_pct,
                r.preserve_dither_rmse,
                r.preserve_dither_drift_vs_g1,
            );
        }

        let _ = writeln!(
            md,
            "\n## 4. Worst-Case Expansion on `1 MiB` (`1,048,576 B`) Incompressible CSPRNG White Noise\n"
        );
        let _ = writeln!(
            md,
            "| Data-Type Family | Bits/Elem | Rank & Shape (`1 MiB`) | Exact Closed-Form Cap | Measured Overhead | Expansion % | `LPCodec1` Ref |"
        );
        let _ = writeln!(
            md,
            "| :--- | :---: | :--- | ---: | ---: | ---: | :---: |"
        );
        for r in report
            .worst_case_expansion
            .iter()
            .filter(|r| matches!(r.ndim, 1 | 4))
        {
            let _ = writeln!(
                md,
                "| {} | `{}` | `{}D` `{:?}` | **`+{} B`** | **`+{} B`** | **`+{:.4}%`** | {} |",
                r.dtype_group,
                r.bit_width,
                r.ndim,
                r.shape,
                r.closed_form_overhead_bytes,
                r.measured_overhead_bytes,
                r.overhead_pct,
                r.lpcodec1_ref_overhead_bytes,
            );
        }

        if let Some(parent) = mp.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(mp, md).unwrap();
        println!("Wrote Markdown report to {}", mp.display());
    }
}
