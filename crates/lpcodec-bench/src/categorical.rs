//! Research study on unified categorical values, segmentation & multi-class compression,
//! parametric (Zipf/Pareto `Subexp`, Geometric `Rice`, `MTF`) vs. non-parametric (`CanonicalHuffman`,
//! `Adaptive-KT-Range`, `Oracle-H0`) rank entropy coding, mixed categorical + continuous lossy/lossless
//! decomposition, and known-value predictor conditioning (`0` / physical caps as linear predictors vs.
//! `ZeroReset`).

use crate::LoadedDataset;
use crate::baselines::{bench_zstd_bit_shuffle, bench_zstd_raw};
use lpcodec_lab::bitstream::BitWriter;
use lpcodec_lab::dither::{
    DitherMode, dither_int_mulhi64, fill_subchunk_global_r64, int_dither_recon,
    quantize_int_odd_step, select_float_dither_scale,
};
use lpcodec_lab::dtype::{
    Dtype, NodataValue, int_raw_to_signed, raw_float_is_finite, raw_float_to_f64, read_raw_element,
    write_raw_element,
};
use lpcodec_lab::float_map::soft_ieee_mul_i64;
use lpcodec_lab::mask::{MaskCoding, encode_mask};
use lpcodec_lab::nd::{EncodeConfig, encode_array};
use lpcodec_lab::order::{DimPlan, OrderStrategy, compute_strides, permute_slice};
use lpcodec_lab::quant::{Tolerance, int_odd_step_for_max_error};
use lpcodec_lab::subexp::{best_unsigned_subexp_k, unsigned_bit_depth, write_unsigned_subexp};
use serde::Serialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

const CATEGORICAL_CORPUS_NAMES: &[&str] = &[
    "esa_worldcover_2d",
    "janelia_organelle_seg_3d",
    "hls_s30_fmask_3d",
    "totalseg_ct_organs_3d",
    "usda_cdl_crops_3d",
    "allen_brain_ccfv3_3d",
];

#[derive(Debug, Clone, Serialize)]
pub struct PureCatRow {
    pub dataset: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub unique_global: usize,
    pub sc_target: usize,
    pub zstd3_cr: f64,
    pub bshuf_zstd_cr: f64,
    pub lpcodec1_cr: f64,
    pub lpcodecd_cur_cr: f64,
    pub nm2d_truncbin_k256_cr: f64,
    pub nm3d_truncbin_k256_cr: f64,
    pub nm3d_freq_subexp_cr: f64,
    pub nm3d_freq_dual_cr: f64,
    pub nm3d_mtf_dual_cr: f64,
    pub nm3d_canon_huff_cr: f64,
    pub nm3d_kt_range_cr: f64,
    pub nm3d_chunkdict_dual_cr: f64,
    pub nm3d_oracle_h0_cr: f64,
    pub eq_order: Vec<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SynthDistRow {
    pub distribution: String,
    pub k_symbols: usize,
    pub sc_target: usize,
    pub trunc_bin_bpe: f64,
    pub freq_subexp_bpe: f64,
    pub freq_rice_bpe: f64,
    pub freq_dual_bpe: f64,
    pub mtf_dual_bpe: f64,
    pub canon_huff_bpe: f64,
    pub kt_range_bpe: f64,
    pub oracle_h0_bpe: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct MixedSentinelRow {
    pub case_name: String,
    pub mode: String,
    pub num_categorical_vals: usize,
    pub cat_fraction_pct: f64,
    pub sc_target: usize,
    pub unaware_cr: f64,
    pub unaware_corrupted_cat_pct: f64,
    pub unaware_false_cat_pct: f64,
    pub multi_ptwords_cr: f64,
    pub unified_cat_cr: f64,
    pub bytes_delta_vs_ptwords_pct: f64,
    pub unified_cat_iff_exact: bool,
    pub max_cont_err_over_bound: f64,
    pub multigen10_drift: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ZeroPredictorRow {
    pub dataset: String,
    pub pinned_desc: String,
    pub pinned_pct: f64,
    pub mode: String,
    pub unmasked_lp_cr: f64,
    pub mask_zero_reset_cr: f64,
    pub mask_known_hist_cr: f64,
    pub adaptive_1bit_cr: f64,
    pub known_hist_win_tiles_pct: f64,
}

#[derive(Debug, Serialize)]
pub struct CategoricalStudyReport {
    pub host_specs: String,
    pub pure_categorical: Vec<PureCatRow>,
    pub rank_distributions: Vec<SynthDistRow>,
    pub mixed_categorical_continuous: Vec<MixedSentinelRow>,
    pub zero_as_predictor: Vec<ZeroPredictorRow>,
}

#[inline]
fn ceil_log2_usize(k: usize) -> u32 {
    if k <= 1 {
        0
    } else {
        usize::BITS - (k - 1).leading_zeros()
    }
}

#[inline]
fn trunc_bin_bits(x: usize, alphabet: usize) -> u64 {
    if alphabet <= 1 {
        return 0;
    }
    let b = ceil_log2_usize(alphabet);
    let hi = 1usize << b;
    let thresh = hi - alphabet;
    if x < thresh { (b - 1) as u64 } else { b as u64 }
}

/// Compute optimal unsigned `Subexp(k)` bits over `ranks` in `0..max_alpha`.
fn cost_unsigned_subexp_ranks(ranks: &[usize], max_alpha: usize) -> u64 {
    if ranks.is_empty() || max_alpha <= 1 {
        return 0;
    }
    let w = ceil_log2_usize(max_alpha).max(1);
    let mut counts = [0u64; 65];
    for &r in ranks {
        let d = unsigned_bit_depth(r as u64).min(w) as usize;
        counts[d] += 1;
    }
    let (_, body) = best_unsigned_subexp_k(&counts, w, 0);
    let k_hdr = ceil_log2_usize(w as usize).max(1) as u64;
    k_hdr + body
}

/// Compute optimal unsigned `Rice(k)+Esc16` bits over `ranks` in `0..max_alpha` via exact `BitWriter`.
fn cost_unsigned_rice_ranks(ranks: &[usize], max_alpha: usize) -> u64 {
    if ranks.is_empty() || max_alpha <= 1 {
        return 0;
    }
    let w = ceil_log2_usize(max_alpha).clamp(1, 16);
    let k_hdr = ceil_log2_usize(w as usize).max(1) as u64;
    let mut best = u64::MAX;
    for k in 0..w {
        let mut bw = BitWriter::new();
        for &r in ranks {
            let z = r as u64;
            let q = z >> k;
            if q < 16 {
                for _ in 0..q {
                    bw.write_bit(true);
                }
                bw.write_bit(false);
                if k > 0 {
                    bw.write_bits(z & ((1u64 << k) - 1), k);
                }
            } else {
                bw.write_bits(0xFFFF, 16);
                let d = unsigned_bit_depth(z).min(w);
                bw.write_bits((d - 1) as u64, 4);
                if d > 1 {
                    bw.write_bits(z & ((1u64 << (d - 1)) - 1), d - 1);
                }
            }
        }
        best = best.min(k_hdr + bw.bit_len() as u64);
    }
    best
}

/// 1-bit selector between `Subexp(k)` (Pareto/Zipf) and `Rice(k)+Esc16` (Geometric/NegBin).
fn cost_dual_subexp_or_rice(ranks: &[usize], max_alpha: usize) -> u64 {
    if ranks.is_empty() || max_alpha <= 1 {
        return 0;
    }
    let s = cost_unsigned_subexp_ranks(ranks, max_alpha);
    let r = cost_unsigned_rice_ranks(ranks, max_alpha);
    1 + s.min(r)
}

/// Non-parametric Canonical Huffman bit cost INCLUDING code-length header (`len[0..max_s+1]`).
fn cost_canonical_huffman(ranks: &[usize], max_alpha: usize) -> u64 {
    if ranks.is_empty() || max_alpha <= 1 {
        return 0;
    }
    let m = max_alpha.min(512);
    let mut freq = vec![0u64; m];
    let mut max_sym = 0usize;
    for &r in ranks {
        let rc = r.min(m - 1);
        freq[rc] += 1;
        max_sym = max_sym.max(rc);
    }
    let active: Vec<(usize, u64)> = (0..=max_sym)
        .filter(|&s| freq[s] > 0)
        .map(|s| (s, freq[s]))
        .collect();
    if active.len() <= 1 {
        return 1 + ceil_log2_usize(m) as u64;
    }

    // Build standard binary Huffman tree over `active`:
    #[derive(Clone)]
    enum Node {
        Leaf(usize),
        Inner(Box<Node>, Box<Node>),
    }
    let mut heap: Vec<(u64, usize, Node)> = active
        .iter()
        .enumerate()
        .map(|(tie, &(s, f))| (f, tie, Node::Leaf(s)))
        .collect();
    let mut next_tie = heap.len();
    while heap.len() > 1 {
        heap.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        let n1 = heap.pop().unwrap();
        let n2 = heap.pop().unwrap();
        heap.push((
            n1.0 + n2.0,
            next_tie,
            Node::Inner(Box::new(n1.2), Box::new(n2.2)),
        ));
        next_tie += 1;
    }
    let mut lens = vec![0u32; max_sym + 1];
    fn walk(n: &Node, depth: u32, lens: &mut [u32]) {
        match n {
            Node::Leaf(s) => lens[*s] = depth.max(1).min(15),
            Node::Inner(l, r) => {
                walk(l, depth + 1, lens);
                walk(r, depth + 1, lens);
            }
        }
    }
    walk(&heap[0].2, 0, &mut lens);

    let mut payload_bits = 0u64;
    for (s, &f) in freq.iter().enumerate().take(max_sym + 1) {
        payload_bits += f * (lens[s] as u64);
    }

    // Header: `max_sym` (9 bits) + delta/4-bit code lengths (zero-runs compressed via Subexp):
    let mut hdr_w = BitWriter::new();
    hdr_w.write_bits(max_sym as u64, 9);
    let mut prev_l = 4i64;
    for &l in &lens {
        if l == 0 {
            hdr_w.write_bit(false);
        } else {
            hdr_w.write_bit(true);
            let dl = (l as i64) - prev_l;
            let z = if dl >= 0 {
                (dl as u64) * 2
            } else {
                ((-dl) as u64) * 2 - 1
            };
            write_unsigned_subexp(&mut hdr_w, z, 1, 6);
            prev_l = l as i64;
        }
    }
    (hdr_w.bit_len() as u64) + payload_bits
}

/// Non-parametric Krichevsky–Trofimov (`+1/2` Dirichlet prior) adaptive arithmetic/range bit cost (`0` table bits).
fn cost_kt_adaptive_range(ranks: &[usize], max_alpha: usize) -> u64 {
    if ranks.is_empty() || max_alpha <= 1 {
        return 0;
    }
    let m = max_alpha.clamp(2, 512);
    let mut counts_2x = vec![1u64; m]; // 2 * (count + 0.5)
    let mut total_2x = m as u64;
    let mut bits_f = 0.0f64;
    for &r in ranks {
        let rc = r.min(m - 1);
        let p = (counts_2x[rc] as f64) / (total_2x as f64);
        bits_f -= p.log2();
        counts_2x[rc] += 2;
        total_2x += 2;
    }
    // +16 bits range-coder flush overhead:
    bits_f.ceil() as u64 + 16
}

/// Exact empirical plug-in Shannon entropy `H_0` of `ranks` (oracle non-parametric lower bound, `0` header bits).
fn cost_oracle_shannon_h0(ranks: &[usize], max_alpha: usize) -> f64 {
    if ranks.is_empty() || max_alpha <= 1 {
        return 0.0;
    }
    let mut freq: HashMap<usize, usize> = HashMap::new();
    for &r in ranks {
        *freq.entry(r).or_insert(0) += 1;
    }
    let n = ranks.len() as f64;
    let mut bits = 0.0f64;
    for &c in freq.values() {
        if c > 0 {
            let p = (c as f64) / n;
            bits -= (c as f64) * p.log2();
        }
    }
    bits
}

/// Rank axes by exact neighbor equality probability `P(X[i] == X[i - e_d])` so highest-equality axes
/// sit innermost (`perm[ndim - 1]` = `left`, `perm[ndim - 2]` = `above`, `perm[ndim - 3]` = `prev_slice`).
fn select_equality_axis_order(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
) -> (Vec<usize>, Vec<f64>) {
    let ndim = shape.len();
    if ndim <= 1 {
        return ((0..ndim).collect(), vec![1.0; ndim]);
    }
    let strides = compute_strides(shape);
    let n: usize = shape.iter().product();
    let sample_step = (n / 131_072).max(1);
    let mut eq_cnt = vec![0u64; ndim];
    let mut tot_cnt = vec![0u64; ndim];

    for idx in (0..n).step_by(sample_step) {
        let r0 = read_raw_element(data, dtype, idx) & dtype.width_mask();
        if nodata.is_nodata_raw(dtype, r0) {
            continue;
        }
        let mut rem = idx;
        for d in 0..ndim {
            let c = rem / strides[d];
            rem %= strides[d];
            if c > 0 {
                let r1 = read_raw_element(data, dtype, idx - strides[d]) & dtype.width_mask();
                if !nodata.is_nodata_raw(dtype, r1) {
                    tot_cnt[d] += 1;
                    if r0 == r1 {
                        eq_cnt[d] += 1;
                    }
                }
            }
        }
    }

    let probs: Vec<f64> = (0..ndim)
        .map(|d| {
            if tot_cnt[d] > 0 {
                (eq_cnt[d] as f64) / (tot_cnt[d] as f64)
            } else {
                0.0
            }
        })
        .collect();

    // Sort ASCENDING so `perm[ndim - 1]` has the HIGHEST `P(equal)` (`same_left` RLC!),
    // `perm[ndim - 2]` has the second highest (`above`), and `perm[ndim - 3]` has the third highest (`prev_slice`).
    let mut perm: Vec<usize> = (0..ndim).collect();
    perm.sort_by(|&a, &b| {
        let sa = if shape[a] <= 1 { -1.0 } else { probs[a] };
        let sb = if shape[b] <= 1 { -1.0 } else { probs[b] };
        sa.total_cmp(&sb)
            .then_with(|| shape[a].cmp(&shape[b]))
            .then_with(|| a.cmp(&b))
    });
    // Put length-1 axes at the very front (`0..`) so `eff_shape` squeezes them cleanly:
    perm.sort_by_key(|&a| usize::from(shape[a] > 1));
    let mut non_unit: Vec<usize> = perm.iter().copied().filter(|&a| shape[a] > 1).collect();
    non_unit.sort_by(|&a, &b| {
        probs[a]
            .total_cmp(&probs[b])
            .then_with(|| shape[a].cmp(&shape[b]))
            .then_with(|| a.cmp(&b))
    });
    let mut out: Vec<usize> = (0..ndim).filter(|&a| shape[a] <= 1).collect();
    out.extend(non_unit);
    (out, probs)
}

/// Compute equality-aware sub-chunk shape for `target_elems` using `p_eq[d]`.
fn compute_equality_subchunk_shape(shape: &[usize], p_eq: &[f64], target_elems: usize) -> Vec<usize> {
    let ndim = shape.len();
    if ndim <= 1 {
        return vec![shape.first().copied().unwrap_or(1).min(target_elems.max(1))];
    }
    let total: u128 = shape.iter().map(|&d| d as u128).product();
    if total <= target_elems as u128 {
        return shape.to_vec();
    }
    let weights: Vec<f64> = (0..ndim)
        .map(|d| {
            let p = p_eq[d].clamp(0.0, 0.998);
            if p < 0.20 {
                0.05
            } else {
                (1.0 / (1.0 - p)).sqrt()
            }
        })
        .collect();
    let mut sc = shape.to_vec();
    while sc.iter().map(|&d| d as u128).product::<u128>() > target_elems as u128 {
        let mut best_ax = None;
        let mut best_sc = -1.0f64;
        for d in 0..ndim {
            if sc[d] <= 1 {
                continue;
            }
            let s = (sc[d] as f64) / weights[d];
            if s > best_sc {
                best_sc = s;
                best_ax = Some(d);
            }
        }
        let Some(ax) = best_ax else { break };
        sc[ax] = if sc[ax] == 2 { 1 } else { sc[ax].div_ceil(2) };
    }
    sc
}

#[derive(Default)]
struct TileCatCosts {
    nm2d_truncbin_bits: usize,
    nm3d_truncbin_bits: usize,
    nm3d_freq_subexp_bits: usize,
    nm3d_freq_dual_bits: usize,
    nm3d_mtf_dual_bits: usize,
    nm3d_canon_huff_bits: usize,
    nm3d_kt_range_bits: usize,
    nm3d_chunkdict_dual_bits: usize,
    nm3d_oracle_h0_bits: f64,
}

/// Evaluate all categorical sub-chunk variants on one `raw_perm` tile (`K <= 256`, fallback to LP bytes if `K > 256`).
fn eval_categorical_subchunk_variants(
    raw_perm: &[u64],
    eff_shape: &[usize],
    dtype: Dtype,
    global_dict_index: Option<&HashMap<u64, usize>>,
    global_dict_len: usize,
    lp_fallback_bits: usize,
) -> TileCatCosts {
    let n = raw_perm.len();
    if n == 0 {
        return TileCatCosts::default();
    }
    let w = dtype.bit_width();
    let mask_w = dtype.width_mask();

    let mut counts_map: HashMap<u64, usize> = HashMap::new();
    for &r in raw_perm {
        *counts_map.entry(r & mask_w).or_insert(0) += 1;
        if counts_map.len() > 256 {
            return TileCatCosts {
                nm2d_truncbin_bits: lp_fallback_bits,
                nm3d_truncbin_bits: lp_fallback_bits,
                nm3d_freq_subexp_bits: lp_fallback_bits,
                nm3d_freq_dual_bits: lp_fallback_bits,
                nm3d_mtf_dual_bits: lp_fallback_bits,
                nm3d_canon_huff_bits: lp_fallback_bits,
                nm3d_kt_range_bits: lp_fallback_bits,
                nm3d_chunkdict_dual_bits: lp_fallback_bits,
                nm3d_oracle_h0_bits: lp_fallback_bits as f64,
            };
        }
    }

    if counts_map.len() <= 1 {
        let const_bits = (4 + w as usize).div_ceil(8) * 8;
        let cb_chunk = if global_dict_index.is_some() {
            (4 + ceil_log2_usize(global_dict_len.max(2)) as usize).div_ceil(8) * 8
        } else {
            const_bits
        };
        return TileCatCosts {
            nm2d_truncbin_bits: const_bits,
            nm3d_truncbin_bits: const_bits,
            nm3d_freq_subexp_bits: const_bits,
            nm3d_freq_dual_bits: const_bits,
            nm3d_mtf_dual_bits: const_bits,
            nm3d_canon_huff_bits: const_bits,
            nm3d_kt_range_bits: const_bits,
            nm3d_chunkdict_dual_bits: cb_chunk,
            nm3d_oracle_h0_bits: 8.0,
        };
    }

    let mut pal: Vec<(u64, usize)> = counts_map.into_iter().collect();
    pal.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let k_sym = pal.len();
    let sym_lookup: HashMap<u64, usize> = pal
        .iter()
        .enumerate()
        .map(|(i, &(sym, _))| (sym, i))
        .collect();
    let sym_idx: Vec<usize> = raw_perm
        .iter()
        .map(|&r| sym_lookup[&(r & mask_w)])
        .collect();

    // Per-subchunk palette table cost (`unsigned_subexp(k_sym - 2, k=3, w=8)` + `k_sym * w` bits):
    let mut lpw = BitWriter::new();
    lpw.write_bits(0, 4);
    write_unsigned_subexp(&mut lpw, (k_sym - 2) as u64, 3, 8);
    let local_pal_bits = lpw.bit_len() + k_sym * (w as usize);

    // Chunk-shared dictionary active-subset header cost:
    // Delta-coded sorted indices into `0..global_dict_len` + frequency permutation!
    let chunk_pal_bits = if let Some(gmap) = global_dict_index {
        let mut cw = BitWriter::new();
        cw.write_bits(0, 4);
        write_unsigned_subexp(&mut cw, (k_sym - 2) as u64, 3, 8);
        let mut g_idxs: Vec<usize> = pal
            .iter()
            .map(|&(sym, _)| gmap.get(&sym).copied().unwrap_or(0))
            .collect();
        let mut sorted_g = g_idxs.clone();
        sorted_g.sort_unstable();
        write_unsigned_subexp(&mut cw, sorted_g[0] as u64, 3, 16);
        for w_pair in sorted_g.windows(2) {
            write_unsigned_subexp(&mut cw, (w_pair[1] - w_pair[0] - 1) as u64, 2, 16);
        }
        // Encode frequency order over the `k_sym` active symbols (`~k_sym * log2(k_sym)` bits, or 0 if already freq-sorted!):
        for i in 0..k_sym {
            let rem = k_sym - i;
            let pos = sorted_g.iter().position(|&x| x == g_idxs[i]).unwrap_or(0);
            let tb = trunc_bin_bits(pos, rem);
            for _ in 0..tb {
                cw.write_bit(false);
            }
            if pos < sorted_g.len() {
                sorted_g.remove(pos);
            }
        }
        let _ = &mut g_idxs;
        cw.bit_len()
    } else {
        local_pal_bits
    };

    // Candidate 0: Gray-coded bit-planes (uses `XorRlc` across all strides — strong on 2..4-class membrane sheets!):
    let bits_idx = ceil_log2_usize(k_sym) as usize;
    let gray_body_bits = if k_sym <= 32 {
        let mut gw = BitWriter::new();
        gw.write_bit(false);
        let mut plane = vec![false; n];
        for bp in 0..bits_idx {
            for i in 0..n {
                let g = sym_idx[i] ^ (sym_idx[i] >> 1);
                plane[i] = ((g >> bp) & 1) != 0;
            }
            encode_mask(&mut gw, &plane, eff_shape, MaskCoding::Auto);
        }
        gw.bit_len()
    } else {
        usize::MAX / 4
    };

    let m = eff_shape.len();
    let inner_len = eff_shape.last().copied().unwrap_or(1);
    let row_stride = if m >= 2 { inner_len } else { 0 };
    let plane_stride = if m >= 2 {
        eff_shape[m - 2] * inner_len
    } else {
        0
    };
    let vol_stride = if m >= 3 {
        eff_shape[m - 3] * plane_stride
    } else {
        0
    };

    let mut same_left = vec![false; n];
    for i in 0..n {
        let col = if m >= 1 { i % inner_len } else { 0 };
        if col > 0 && sym_idx[i] == sym_idx[i - 1] {
            same_left[i] = true;
        }
    }
    let mut sl_w = BitWriter::new();
    encode_mask(&mut sl_w, &same_left, eff_shape, MaskCoding::Auto);
    let same_left_bits = sl_w.bit_len();

    // 1. 2D `(left, above)` + TruncatedBinary:
    let mut above_2d_bits = 0usize;
    let mut tb_2d_bits = 0u64;
    for i in 0..n {
        if same_left[i] {
            continue;
        }
        let col = if m >= 1 { i % inner_len } else { 0 };
        let left_s = (col > 0).then(|| sym_idx[i - 1]);
        let above_s = (m >= 2 && (i % plane_stride) >= row_stride)
            .then(|| sym_idx[i - row_stride])
            .filter(|&a| Some(a) != left_s);
        let cur = sym_idx[i];
        if let Some(ab) = above_s {
            above_2d_bits += 1;
            if cur == ab {
                continue;
            }
        }
        let mut rank = 0usize;
        let mut rem_a = 0usize;
        for s in 0..k_sym {
            if Some(s) == left_s || Some(s) == above_s {
                continue;
            }
            if s < cur {
                rank += 1;
            }
            rem_a += 1;
        }
        tb_2d_bits += trunc_bin_bits(rank, rem_a);
    }

    // 2. 3D `(left, above, prev_slice)` + collect frequency-ordered & MTF-ordered mismatch ranks!
    let mut ctx_3d_bits = 0usize;
    let mut tb_3d_bits = 0u64;
    let mut ranks_freq: Vec<usize> = Vec::new();
    let mut ranks_mtf: Vec<usize> = Vec::new();
    let mut mtf_list: Vec<usize> = (0..k_sym).collect();

    for i in 0..n {
        let cur = sym_idx[i];
        if same_left[i] {
            // Update MTF softly on run starts only (keeps `O(runs)` cost, zero work inside runs!):
            continue;
        }
        let col = if m >= 1 { i % inner_len } else { 0 };
        let left_s = (col > 0).then(|| sym_idx[i - 1]);
        let above_s = (m >= 2 && (i % plane_stride) >= row_stride)
            .then(|| sym_idx[i - row_stride])
            .filter(|&a| Some(a) != left_s);
        let prev_s = (m >= 3 && (i % vol_stride) >= plane_stride)
            .then(|| sym_idx[i - plane_stride])
            .filter(|&p| Some(p) != left_s && Some(p) != above_s);

        let mut matched = false;
        if let Some(ab) = above_s {
            ctx_3d_bits += 1;
            if cur == ab {
                matched = true;
            }
        }
        if !matched && let Some(pr) = prev_s {
            ctx_3d_bits += 1;
            if cur == pr {
                matched = true;
            }
        }
        if !matched {
            let mut rank = 0usize;
            let mut rem_a = 0usize;
            for s in 0..k_sym {
                if Some(s) == left_s || Some(s) == above_s || Some(s) == prev_s {
                    continue;
                }
                if s < cur {
                    rank += 1;
                }
                rem_a += 1;
            }
            tb_3d_bits += trunc_bin_bits(rank, rem_a);
            if rem_a > 1 {
                ranks_freq.push(rank);

                let mut m_rank = 0usize;
                for &ms in &mtf_list {
                    if Some(ms) == left_s || Some(ms) == above_s || Some(ms) == prev_s {
                        continue;
                    }
                    if ms == cur {
                        break;
                    }
                    m_rank += 1;
                }
                ranks_mtf.push(m_rank);
            }
        }
        if let Some(pos) = mtf_list.iter().position(|&x| x == cur)
            && pos > 0
        {
            mtf_list.remove(pos);
            mtf_list.insert(0, cur);
        }
    }

    let max_rem_alpha = k_sym.saturating_sub(1).max(1);
    let subexp_b = cost_unsigned_subexp_ranks(&ranks_freq, max_rem_alpha) as usize;
    let dual_b = cost_dual_subexp_or_rice(&ranks_freq, max_rem_alpha) as usize;
    let mtf_dual_b = cost_dual_subexp_or_rice(&ranks_mtf, max_rem_alpha) as usize;
    let huff_b = cost_canonical_huffman(&ranks_freq, max_rem_alpha) as usize;
    let kt_b = cost_kt_adaptive_range(&ranks_freq, max_rem_alpha) as usize;
    let h0_b = cost_oracle_shannon_h0(&ranks_freq, max_rem_alpha);

    let base_3d = 1 + same_left_bits + ctx_3d_bits;
    let to_byte_bits = |b: usize| -> usize { b.div_ceil(8) * 8 };
    let nm2d_body = (1 + same_left_bits + above_2d_bits + tb_2d_bits as usize).min(gray_body_bits);
    let nm3d_tb_body = (base_3d + tb_3d_bits as usize).min(gray_body_bits);
    let nm3d_sub_body = (base_3d + subexp_b).min(gray_body_bits);
    let nm3d_dual_body = (base_3d + dual_b).min(gray_body_bits);
    let nm3d_mtf_body = (base_3d + mtf_dual_b).min(gray_body_bits);
    let nm3d_huff_body = (base_3d + huff_b).min(gray_body_bits);
    let nm3d_kt_body = (base_3d + kt_b).min(gray_body_bits);
    let nm3d_h0_body = ((base_3d as f64) + h0_b).min(gray_body_bits as f64);

    TileCatCosts {
        nm2d_truncbin_bits: to_byte_bits(local_pal_bits + nm2d_body).min(lp_fallback_bits),
        nm3d_truncbin_bits: to_byte_bits(local_pal_bits + nm3d_tb_body).min(lp_fallback_bits),
        nm3d_freq_subexp_bits: to_byte_bits(local_pal_bits + nm3d_sub_body).min(lp_fallback_bits),
        nm3d_freq_dual_bits: to_byte_bits(local_pal_bits + nm3d_dual_body).min(lp_fallback_bits),
        nm3d_mtf_dual_bits: to_byte_bits(local_pal_bits + nm3d_mtf_body).min(lp_fallback_bits),
        nm3d_canon_huff_bits: to_byte_bits(local_pal_bits + nm3d_huff_body).min(lp_fallback_bits),
        nm3d_kt_range_bits: to_byte_bits(local_pal_bits + nm3d_kt_body).min(lp_fallback_bits),
        nm3d_chunkdict_dual_bits: to_byte_bits(chunk_pal_bits + nm3d_dual_body)
            .min(lp_fallback_bits),
        nm3d_oracle_h0_bits: ((local_pal_bits as f64) + nm3d_h0_body).min(lp_fallback_bits as f64),
    }
}

fn extract_tile_raw_u64(
    data: &[u8],
    dtype: Dtype,
    full_strides: &[usize],
    origin: &[usize],
    sc_shape: &[usize],
) -> Vec<u64> {
    let ndim = sc_shape.len();
    let n: usize = sc_shape.iter().product();
    let mut out = Vec::with_capacity(n);
    let mut lc = vec![0usize; ndim];
    for _ in 0..n {
        let mut gi = 0usize;
        for d in 0..ndim {
            gi += (origin[d] + lc[d]) * full_strides[d];
        }
        out.push(read_raw_element(data, dtype, gi) & dtype.width_mask());
        for d in (0..ndim).rev() {
            lc[d] += 1;
            if lc[d] < sc_shape[d] {
                break;
            }
            lc[d] = 0;
        }
    }
    out
}

/// Part 1: Evaluate all 6 real pure categorical / segmentation datasets across `16,384`, `2,048`, and `512`.
fn run_part1_pure_categorical(datasets: &[LoadedDataset]) -> Vec<PureCatRow> {
    let mut rows = Vec::new();
    for &target_name in CATEGORICAL_CORPUS_NAMES {
        let Some(ds) = datasets.iter().find(|d| d.meta.name == target_name) else {
            continue;
        };
        let data = &ds.arr.data;
        let dtype = ds.arr.dtype;
        let shape = &ds.arr.shape;
        let ndim = shape.len();
        let raw_bytes = data.len() as f64;
        let n_elems: usize = shape.iter().product();

        let zstd3 = bench_zstd_raw(data, 3).bytes as f64;
        let bshuf = bench_zstd_bit_shuffle(data, dtype.byte_width(), 3).bytes as f64;

        // Collect global unique symbols (note: treat ALL values including any `nodata` code as categories!):
        let mut global_counts: HashMap<u64, usize> = HashMap::new();
        for i in 0..n_elems {
            let r = read_raw_element(data, dtype, i) & dtype.width_mask();
            *global_counts.entry(r).or_insert(0) += 1;
        }
        let unique_global = global_counts.len();
        let mut g_vec: Vec<(u64, usize)> = global_counts.into_iter().collect();
        g_vec.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let g_dict_opt: Option<HashMap<u64, usize>> = (unique_global <= 2048).then(|| {
            g_vec
                .iter()
                .enumerate()
                .map(|(i, &(sym, _))| (sym, i))
                .collect()
        });
        let chunk_dict_hdr_bytes = if g_dict_opt.is_some() {
            4 + (unique_global * dtype.bit_width() as usize).div_ceil(8)
        } else {
            0
        };

        let (eq_perm, p_eq) = select_equality_axis_order(data, dtype, shape, NodataValue::None);
        let full_strides = compute_strides(shape);

        for &sc_target in &[16384usize, 2048, 512] {
            // LPCodec1 baseline (no Palette):
            let mut cfg_lp1 = EncodeConfig::default();
            cfg_lp1.nodata = ds.nodata;
            cfg_lp1.subchunk_target_elems = sc_target;
            cfg_lp1.palette_subchunk = false;
            let (enc_lp1, _) = encode_array(data, dtype, shape, &cfg_lp1).unwrap();

            // LPCodecD current baseline:
            let mut cfg_lpd = EncodeConfig::lpcodecd_default();
            cfg_lpd.nodata = ds.nodata;
            cfg_lpd.subchunk_target_elems = sc_target;
            let (enc_lpd, _) = encode_array(data, dtype, shape, &cfg_lpd).unwrap();

            // Tile-by-tile evaluation under equality-aware sub-chunk shape + axis order:
            let sc_shape = compute_equality_subchunk_shape(shape, &p_eq, sc_target);
            let grid_dims: Vec<usize> = (0..ndim).map(|d| shape[d].div_ceil(sc_shape[d])).collect();
            let num_tiles: usize = grid_dims.iter().product();
            let base_hdr_bytes = 12 + 8 * ndim + num_tiles * 2;

            let mut sum_2d_tb = base_hdr_bytes * 8;
            let mut sum_3d_tb = base_hdr_bytes * 8;
            let mut sum_3d_subexp = base_hdr_bytes * 8;
            let mut sum_3d_dual = base_hdr_bytes * 8;
            let mut sum_3d_mtf = base_hdr_bytes * 8;
            let mut sum_3d_huff = base_hdr_bytes * 8;
            let mut sum_3d_kt = base_hdr_bytes * 8;
            let mut sum_3d_cdict = (base_hdr_bytes + chunk_dict_hdr_bytes) * 8;
            let mut sum_3d_h0 = (base_hdr_bytes * 8) as f64;

            // LP fallback config per tile when `K > 256`:
            let mut tile_lp_cfg = EncodeConfig::lpcodecd_fast();
            tile_lp_cfg.palette_subchunk = false;
            tile_lp_cfg.order_strategy =
                OrderStrategy::Fixed(DimPlan::from_perm(eq_perm.clone()).unwrap());

            tile_lp_cfg.subchunk_target_elems = usize::MAX;
            let tile_chunk_hdr_bytes = 12 + 8 * ndim + 2;

            let mut tc = vec![0usize; ndim];
            for _ in 0..num_tiles {
                let origin: Vec<usize> = (0..ndim).map(|d| tc[d] * sc_shape[d]).collect();
                let clipped: Vec<usize> = (0..ndim)
                    .map(|d| (shape[d] - origin[d]).min(sc_shape[d]))
                    .collect();
                let raw_orig = extract_tile_raw_u64(data, dtype, &full_strides, &origin, &clipped);
                let mut tile_bytes = vec![0u8; raw_orig.len() * dtype.byte_width()];
                for (ei, &rv) in raw_orig.iter().enumerate() {
                    write_raw_element(&mut tile_bytes, dtype, ei, rv);
                }
                let lp_tile_bytes = encode_array(&tile_bytes, dtype, &clipped, &tile_lp_cfg)
                    .map(|(b, _)| b.len().saturating_sub(tile_chunk_hdr_bytes).max(1))
                    .unwrap_or(tile_bytes.len() + 1);
                let raw_perm = permute_slice(&raw_orig, &clipped, &eq_perm);
                let eff_shape: Vec<usize> = eq_perm
                    .iter()
                    .map(|&p| clipped[p])
                    .filter(|&l| l > 1)
                    .collect();

                let lp_fallback_bits =
                    (lp_tile_bytes * 8).min(raw_orig.len() * (dtype.bit_width() as usize) + 8);
                let tc_res = eval_categorical_subchunk_variants(
                    &raw_perm,
                    &eff_shape,
                    dtype,
                    g_dict_opt.as_ref(),
                    unique_global,
                    lp_fallback_bits,
                );
                sum_2d_tb += tc_res.nm2d_truncbin_bits;
                sum_3d_tb += tc_res.nm3d_truncbin_bits;
                sum_3d_subexp += tc_res.nm3d_freq_subexp_bits;
                sum_3d_dual += tc_res.nm3d_freq_dual_bits;
                sum_3d_mtf += tc_res.nm3d_mtf_dual_bits;
                sum_3d_huff += tc_res.nm3d_canon_huff_bits;
                sum_3d_kt += tc_res.nm3d_kt_range_bits;
                sum_3d_cdict += tc_res.nm3d_chunkdict_dual_bits;
                sum_3d_h0 += tc_res.nm3d_oracle_h0_bits;

                for d in (0..ndim).rev() {
                    tc[d] += 1;
                    if tc[d] < grid_dims[d] {
                        break;
                    }
                    tc[d] = 0;
                }
            }

            rows.push(PureCatRow {
                dataset: target_name.to_string(),
                dtype: format!("{dtype:?}"),
                shape: shape.clone(),
                unique_global,
                sc_target,
                zstd3_cr: raw_bytes / zstd3,
                bshuf_zstd_cr: raw_bytes / bshuf,
                lpcodec1_cr: raw_bytes / (enc_lp1.len() as f64),
                lpcodecd_cur_cr: raw_bytes / (enc_lpd.len() as f64),
                nm2d_truncbin_k256_cr: raw_bytes / ((sum_2d_tb / 8) as f64),
                nm3d_truncbin_k256_cr: raw_bytes / ((sum_3d_tb / 8) as f64),
                nm3d_freq_subexp_cr: raw_bytes / ((sum_3d_subexp / 8) as f64),
                nm3d_freq_dual_cr: raw_bytes / ((sum_3d_dual / 8) as f64),
                nm3d_mtf_dual_cr: raw_bytes / ((sum_3d_mtf / 8) as f64),
                nm3d_canon_huff_cr: raw_bytes / ((sum_3d_huff / 8) as f64),
                nm3d_kt_range_cr: raw_bytes / ((sum_3d_kt / 8) as f64),
                nm3d_chunkdict_dual_cr: raw_bytes / ((sum_3d_cdict / 8) as f64),
                nm3d_oracle_h0_cr: raw_bytes / (sum_3d_h0 / 8.0),
                eq_order: eq_perm.clone(),
            });
        }
    }
    rows
}

/// Part 1B: Controlled distribution study (Zipf s=1.0, Pareto s=1.8, Geometric p=0.25, LogNormal, Bimodal-Irregular)
/// across `K = 64` and `sc_target in {16384, 2048, 512}`.
fn run_part1b_rank_distributions() -> Vec<SynthDistRow> {
    let mut rows = Vec::new();
    let k = 64usize;
    let dists: &[(&str, fn(usize) -> f64)] = &[
        ("Zipf (s=1.0, 1/(r+1))", |r| 1.0 / ((r + 1) as f64)),
        ("Pareto-Mandelbrot (s=2.0, 1/(r+2)^2)", |r| {
            let x = (r + 2) as f64;
            1.0 / (x * x)
        }),
        ("Geometric / NegBin (0.72^r)", |r| 0.72_f64.powi(r as i32)),
        ("Log-Normal (exp(-(ln(r+1))^2 / 2))", |r| {
            let lr = ((r + 1) as f64).ln();
            (-0.5 * lr * lr).exp()
        }),
        ("Irregular-Plateau (4x equal + 60x tail)", |r| {
            if r < 4 { 0.22 } else { 0.12 / 60.0 }
        }),
    ];

    for &(name, w_fn) in dists {
        let mut weights: Vec<f64> = (0..k).map(w_fn).collect();
        let sum_w: f64 = weights.iter().sum();
        for w in &mut weights {
            *w /= sum_w;
        }
        let mut cdf = Vec::with_capacity(k);
        let mut acc = 0.0f64;
        for &w in &weights {
            acc += w;
            cdf.push(acc);
        }

        for &n in &[16384usize, 2048, 512] {
            // Deterministic Weyl quasi-random draws from `cdf`:
            let mut draws = Vec::with_capacity(n);
            for i in 0..n {
                let u = (((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11) as f64)
                    * (1.0 / ((1u64 << 53) as f64));
                let sym = cdf.partition_point(|&c| c < u).min(k - 1);
                draws.push(sym);
            }
            // Frequency-sort empirically within the tile (just like a real sub-chunk encoder!):
            let mut cnt = vec![0usize; k];
            for &s in &draws {
                cnt[s] += 1;
            }
            let mut order: Vec<usize> = (0..k).filter(|&s| cnt[s] > 0).collect();
            order.sort_by(|&a, &b| cnt[b].cmp(&cnt[a]).then_with(|| a.cmp(&b)));
            let k_act = order.len().max(2);
            let mut rank_of = vec![0usize; k];
            for (rk, &s) in order.iter().enumerate() {
                rank_of[s] = rk;
            }
            let ranks: Vec<usize> = draws.iter().map(|&s| rank_of[s]).collect();
            let mut mtf: Vec<usize> = (0..k_act).collect();
            let mut mtf_ranks = Vec::with_capacity(n);
            for &rk in &ranks {
                let pos = mtf.iter().position(|&x| x == rk).unwrap();
                mtf_ranks.push(pos);
                if pos > 0 {
                    mtf.remove(pos);
                    mtf.insert(0, rk);
                }
            }

            let nf = n as f64;
            let tb = ranks.iter().map(|&r| trunc_bin_bits(r, k_act)).sum::<u64>() as f64 / nf;
            let se = cost_unsigned_subexp_ranks(&ranks, k_act) as f64 / nf;
            let ri = cost_unsigned_rice_ranks(&ranks, k_act) as f64 / nf;
            let du = cost_dual_subexp_or_rice(&ranks, k_act) as f64 / nf;
            let mtf_du = cost_dual_subexp_or_rice(&mtf_ranks, k_act) as f64 / nf;
            let hf = cost_canonical_huffman(&ranks, k_act) as f64 / nf;
            let kt = cost_kt_adaptive_range(&ranks, k_act) as f64 / nf;
            let h0 = cost_oracle_shannon_h0(&ranks, k_act) / nf;

            rows.push(SynthDistRow {
                distribution: name.to_string(),
                k_symbols: k_act,
                sc_target: n,
                trunc_bin_bpe: tb,
                freq_subexp_bpe: se,
                freq_rice_bpe: ri,
                freq_dual_bpe: du,
                mtf_dual_bpe: mtf_du,
                canon_huff_bpe: hf,
                kt_range_bpe: kt,
                oracle_h0_bpe: h0,
            });
        }
    }
    rows
}

/// Encode a sub-chunk's `(K_active + 1)`-ary tag stream (`0 = CONT`, `1..=K_active = active categoricals`)
/// using 3D causal neighbor-match + `Dual(Subexp | Rice)`.
fn cost_unified_categorical_tag_map(
    tag_perm: &[usize],
    alpha_len: usize,
    eff_shape: &[usize],
) -> usize {
    let n = tag_perm.len();
    if alpha_len <= 1 || n == 0 {
        return 4;
    }
    if alpha_len == 2 {
        let bits_bool: Vec<bool> = tag_perm.iter().map(|&t| t == 0).collect();
        let mut bw = BitWriter::new();
        encode_mask(&mut bw, &bits_bool, eff_shape, MaskCoding::Auto);
        return 6 + bw.bit_len();
    }

    // Frequency-reorder `0..alpha_len` within the tile so dominant tag (`CONT` or dominant sentinel) is `0`:
    let mut cnts = vec![0usize; alpha_len];
    for &t in tag_perm {
        cnts[t] += 1;
    }
    let mut order: Vec<usize> = (0..alpha_len).collect();
    order.sort_by(|&a, &b| cnts[b].cmp(&cnts[a]).then_with(|| a.cmp(&b)));
    let mut remap = vec![0usize; alpha_len];
    for (ni, &oi) in order.iter().enumerate() {
        remap[oi] = ni;
    }
    let sym_idx: Vec<usize> = tag_perm.iter().map(|&t| remap[t]).collect();

    let m = eff_shape.len();
    let inner_len = eff_shape.last().copied().unwrap_or(1);
    let row_stride = if m >= 2 { inner_len } else { 0 };
    let plane_stride = if m >= 2 {
        eff_shape[m - 2] * inner_len
    } else {
        0
    };
    let vol_stride = if m >= 3 {
        eff_shape[m - 3] * plane_stride
    } else {
        0
    };

    let mut same_left = vec![false; n];
    for i in 0..n {
        let col = if m >= 1 { i % inner_len } else { 0 };
        if col > 0 && sym_idx[i] == sym_idx[i - 1] {
            same_left[i] = true;
        }
    }
    let mut bw = BitWriter::new();
    encode_mask(&mut bw, &same_left, eff_shape, MaskCoding::Auto);

    let mut ctx_bits = 0usize;
    let mut ranks = Vec::new();
    for i in 0..n {
        if same_left[i] {
            continue;
        }
        let col = if m >= 1 { i % inner_len } else { 0 };
        let left_s = (col > 0).then(|| sym_idx[i - 1]);
        let above_s = (m >= 2 && (i % plane_stride) >= row_stride)
            .then(|| sym_idx[i - row_stride])
            .filter(|&a| Some(a) != left_s);
        let prev_s = (m >= 3 && (i % vol_stride) >= plane_stride)
            .then(|| sym_idx[i - plane_stride])
            .filter(|&p| Some(p) != left_s && Some(p) != above_s);

        let cur = sym_idx[i];
        let mut matched = false;
        if let Some(ab) = above_s {
            ctx_bits += 1;
            if cur == ab {
                matched = true;
            }
        }
        if !matched && let Some(pr) = prev_s {
            ctx_bits += 1;
            if cur == pr {
                matched = true;
            }
        }
        if !matched {
            let mut rk = 0usize;
            let mut rem_a = 0usize;
            for s in 0..alpha_len {
                if Some(s) == left_s || Some(s) == above_s || Some(s) == prev_s {
                    continue;
                }
                if s < cur {
                    rk += 1;
                }
                rem_a += 1;
            }
            if rem_a > 1 {
                ranks.push(rk);
            }
        }
    }
    let rank_b = cost_dual_subexp_or_rice(&ranks, alpha_len.saturating_sub(1).max(1)) as usize;
    // Active subset mask (`alpha_len` bits) + permutation order + `same_left` + context + ranks:
    alpha_len * 4 + bw.bit_len() + ctx_bits + rank_b
}

/// Part 2: Mixed Continuous + Multi-Categorical (Lossless & Lossy `±0.25σ` + 10-gen decode-blind re-tiling).
fn run_part2_mixed_sentinels(datasets: &[LoadedDataset]) -> Vec<MixedSentinelRow> {
    let mut rows = Vec::new();

    struct MixedCase {
        name: String,
        data: Vec<u8>,
        dtype: Dtype,
        shape: Vec<usize>,
        primary_nodata: NodataValue,
        cat_raws: Vec<u64>,
        max_error: f64,
    }
    let mut cases: Vec<MixedCase> = Vec::new();

    // Case 1: MODIS/HLS biophysical surface reflectance + 6 categorical QA/land/cloud flags (`int16` `[32, 128, 128]`)
    if let (Some(ard), Some(fmask)) = (
        datasets.iter().find(|d| d.meta.name == "hls_s30_ard_4d"),
        datasets.iter().find(|d| d.meta.name == "hls_s30_fmask_3d"),
    ) {
        // Extract NIR band (`band = 3`) `[32, 128, 128]` and stamp distinct MODIS-style QA category codes
        // (`-9999=fill, 32761=water, 32762=cloud_shadow, 32763=snow, 32764=aerosol_high, 32765=cloud`):
        let nt = 32usize;
        let hw = 128 * 128;
        let mut mixed = vec![0u8; nt * hw * 2];
        for t in 0..nt {
            for p in 0..hw {
                let fm = fmask.arr.data[t * hw + p];
                let ard_idx = ((t * 6) + 3) * hw + p;
                let v_raw = read_raw_element(&ard.arr.data, Dtype::I16, ard_idx);
                let out_i16: i16 = if fm == 255 || v_raw == ((-9999i16 as u16) as u64) {
                    -9999
                } else if (fm & 2) != 0 {
                    32765 // cloud
                } else if (fm & 4) != 0 {
                    32762 // cloud shadow
                } else if (fm & 16) != 0 {
                    32763 // snow/ice
                } else if (fm & 32) != 0 {
                    32761 // water
                } else if ((fm >> 6) & 3) == 3 {
                    32764 // high aerosol
                } else {
                    (v_raw as u16) as i16
                };
                write_raw_element(&mut mixed, Dtype::I16, t * hw + p, (out_i16 as u16) as u64);
            }
        }
        cases.push(MixedCase {
            name: "hls_nir_plus_6_qa_categories_3d".to_string(),
            data: mixed,
            dtype: Dtype::I16,
            shape: vec![32, 128, 128],
            primary_nodata: NodataValue::Bits((-9999i16 as u16) as u64),
            cat_raws: [-9999i16, 32761, 32762, 32763, 32764, 32765]
                .iter()
                .map(|&v| (v as u16) as u64)
                .collect(),
            max_error: 12.0, // +-12 reflectance units (step=25)
        });
    }

    // Case 2: `noaa_oisst_3d` (`[-999 land, -180 sea-ice freezing cap]`)
    if let Some(ds) = datasets.iter().find(|d| d.meta.name == "noaa_oisst_3d") {
        cases.push(MixedCase {
            name: "noaa_oisst_land_plus_seaice_3d".to_string(),
            data: ds.arr.data.clone(),
            dtype: Dtype::I16,
            shape: ds.arr.shape.clone(),
            primary_nodata: NodataValue::Bits((-999i16 as u16) as u64),
            cat_raws: vec![(-999i16 as u16) as u64, (-180i16 as u16) as u64],
            max_error: 4.0, // +-0.04 C (step=9)
        });
    }

    // Case 3: `goes18_abi_rrqpe_3d` (`[0 dry, 31585 qpe_cap]`)
    if let Some(ds) = datasets.iter().find(|d| d.meta.name == "goes18_abi_rrqpe_3d") {
        cases.push(MixedCase {
            name: "goes18_rrqpe_dry_plus_cap_3d".to_string(),
            data: ds.arr.data.clone(),
            dtype: Dtype::U16,
            shape: ds.arr.shape.clone(),
            primary_nodata: NodataValue::Bits(65535),
            cat_raws: vec![0u64, 31585u64, 65535u64],
            max_error: 16.0,
        });
    }

    // Case 4: `medical_ct_abdo_3d` (`[-1024 scanner_pad, -1000 air]`)
    if let Some(ds) = datasets.iter().find(|d| d.meta.name == "medical_ct_abdo_3d") {
        cases.push(MixedCase {
            name: "medical_ct_pad_plus_air_3d".to_string(),
            data: ds.arr.data.clone(),
            dtype: Dtype::I16,
            shape: ds.arr.shape.clone(),
            primary_nodata: NodataValue::Bits((-1024i16 as u16) as u64),
            cat_raws: vec![(-1024i16 as u16) as u64, (-1000i16 as u16) as u64],
            max_error: 3.0, // +-3 HU (step=7)
        });
    }

    for mc in &cases {
        let n_elems: usize = mc.shape.iter().product();
        let raw_bytes = mc.data.len() as f64;
        let cat_set: std::collections::HashSet<u64> = mc.cat_raws.iter().copied().collect();
        let n_cat = (0..n_elems)
            .filter(|&i| cat_set.contains(&(read_raw_element(&mc.data, mc.dtype, i) & mc.dtype.width_mask())))
            .count();
        let cat_pct = (n_cat as f64) * 100.0 / (n_elems as f64);

        for &(mode_lbl, is_lossy) in &[("lossless", false), ("lossy_bounded", true)] {
            for &sc_target in &[16384usize, 2048] {
                // 1. Unaware baseline (only `primary_nodata` known; other categories treated as ordinary numbers):
                let mut cfg_unaware = EncodeConfig::lpcodecd_default();
                cfg_unaware.nodata = mc.primary_nodata;
                cfg_unaware.subchunk_target_elems = sc_target;
                if is_lossy {
                    cfg_unaware.tolerance = Tolerance::Absolute {
                        max_error: mc.max_error,
                    };
                    cfg_unaware.dither_mode = DitherMode::Seeded([0xCA70_2026, 1, 2, 3]);
                }
                let (enc_unaware, _) =
                    encode_array(&mc.data, mc.dtype, &mc.shape, &cfg_unaware).unwrap();
                let dec_unaware = lpcodec_lab::decode_array(&enc_unaware, n_elems).unwrap();

                let mut corrupted_cat = 0usize;
                let mut false_cat = 0usize;
                let mut n_cont = 0usize;
                for i in 0..n_elems {
                    let r_in = read_raw_element(&mc.data, mc.dtype, i) & mc.dtype.width_mask();
                    let r_out =
                        read_raw_element(&dec_unaware.data, mc.dtype, i) & mc.dtype.width_mask();
                    if cat_set.contains(&r_in) {
                        if r_out != r_in {
                            corrupted_cat += 1;
                        }
                    } else {
                        n_cont += 1;
                        if cat_set.contains(&r_out) {
                            false_cat += 1;
                        }
                    }
                }

                // 2. Production `LPCodecD` with unified `categorical_values` (`nodata = primary_nodata` +
                // `categorical_values = extra categories`): encode REAL wire packet, decode & verify!
                let mut cfg_unified = cfg_unaware.clone();
                cfg_unified.categorical_values = mc
                    .cat_raws
                    .iter()
                    .copied()
                    .filter(|&r| !mc.primary_nodata.is_nodata_raw(mc.dtype, r))
                    .collect();
                let (enc_unified, _) =
                    encode_array(&mc.data, mc.dtype, &mc.shape, &cfg_unified).unwrap();
                let dec_unified = lpcodec_lab::decode_array(&enc_unified, n_elems).unwrap();

                let mut iff_ok = true;
                let mut max_err_ratio = 0.0f64;
                for i in 0..n_elems {
                    let r_in = read_raw_element(&mc.data, mc.dtype, i) & mc.dtype.width_mask();
                    let r_g1 =
                        read_raw_element(&dec_unified.data, mc.dtype, i) & mc.dtype.width_mask();
                    let in_cat = cat_set.contains(&r_in);
                    let g1_cat = cat_set.contains(&r_g1);
                    if in_cat != g1_cat || (in_cat && r_in != r_g1) {
                        iff_ok = false;
                    } else if !in_cat {
                        if !is_lossy && r_in != r_g1 {
                            iff_ok = false;
                        } else if is_lossy {
                            let err = if mc.dtype.is_unsigned_int() {
                                r_g1.abs_diff(r_in) as f64
                            } else {
                                (int_raw_to_signed(mc.dtype, r_g1)
                                    - int_raw_to_signed(mc.dtype, r_in))
                                .abs() as f64
                            };
                            max_err_ratio = max_err_ratio.max(err / mc.max_error);
                        }
                    }
                }
                assert!(
                    iff_ok,
                    "Unified categorical iff-exactness failed on {} ({mode_lbl})",
                    mc.name
                );
                if is_lossy {
                    assert!(
                        max_err_ratio <= 1.0 + 1e-9,
                        "Lossy bound exceeded on {} ({max_err_ratio})",
                        mc.name
                    );
                }

                // Verify 10-generation decode-blind re-tiling on REAL `enc_unified` packet (WITHOUT
                // passing `categorical_values` or `tolerance` at `Gen 2..10`!):
                let mut multigen_drift = 0.0f64;
                if is_lossy {
                    let mut cur_pkt = enc_unified.clone();
                    let shapes_3d: &[&[usize]] = &[
                        &[8, 32, 64],
                        &[4, 64, 64],
                        &[16, 16, 32],
                        &[2, 32, 32],
                        &[8, 16, 32],
                    ];
                    let perms_3d: &[&[usize]] =
                        &[&[0, 1, 2], &[2, 1, 0], &[1, 2, 0], &[0, 2, 1], &[1, 0, 2]];
                    for g in 2..=10usize {
                        let sc_g = shapes_3d[(g - 2) % shapes_3d.len()];
                        let pm_g = perms_3d[(g - 2) % perms_3d.len()];
                        let mut rcfg = EncodeConfig::lpcodecd_fast();
                        rcfg.subchunk_shape = Some(
                            sc_g.iter()
                                .enumerate()
                                .map(|(d, &s)| s.min(mc.shape[d]))
                                .collect(),
                        );
                        rcfg.order_strategy =
                            OrderStrategy::Fixed(DimPlan::from_perm(pm_g.to_vec()).unwrap());
                        cur_pkt = lpcodec_lab::reencode_preserving_dither(&cur_pkt, &rcfg, n_elems)
                            .unwrap()
                            .0;
                    }
                    let dec_g10 = lpcodec_lab::decode_array(&cur_pkt, n_elems).unwrap();
                    if dec_g10.data != dec_unified.data {
                        multigen_drift = 1.0;
                    }
                }

                // Baseline `Multi-PtWords` byte count: continuous stream with extra categories masked +
                // `outlier_mask` + `W`-bit raw passthrough words per extra-categorical pixel:
                let nd_raw = match mc.primary_nodata {
                    NodataValue::Bits(b) => b & mc.dtype.width_mask(),
                    _ => 0,
                };
                let mut masked_cont_bytes = mc.data.clone();
                for i in 0..n_elems {
                    let r = read_raw_element(&mc.data, mc.dtype, i) & mc.dtype.width_mask();
                    if cat_set.contains(&r) {
                        write_raw_element(&mut masked_cont_bytes, mc.dtype, i, nd_raw);
                    }
                }
                let mut cfg_masked = cfg_unaware.clone();
                cfg_masked.nodata = NodataValue::Bits(nd_raw);
                let (enc_masked_cont, _) =
                    encode_array(&masked_cont_bytes, mc.dtype, &mc.shape, &cfg_masked).unwrap();
                let dec_masked_cont =
                    lpcodec_lab::decode_array(&enc_masked_cont, n_elems).unwrap();
                let collision_cnt = (0..n_elems)
                    .filter(|&i| {
                        let r_in = read_raw_element(&mc.data, mc.dtype, i) & mc.dtype.width_mask();
                        let rh = read_raw_element(&dec_masked_cont.data, mc.dtype, i)
                            & mc.dtype.width_mask();
                        !cat_set.contains(&r_in) && cat_set.contains(&rh)
                    })
                    .count();

                let ndim = mc.shape.len();
                let full_strides = compute_strides(&mc.shape);
                let (eq_perm, p_eq) =
                    select_equality_axis_order(&mc.data, mc.dtype, &mc.shape, NodataValue::None);
                let sc_shape = compute_equality_subchunk_shape(&mc.shape, &p_eq, sc_target);
                let grid_dims: Vec<usize> =
                    (0..ndim).map(|d| mc.shape[d].div_ceil(sc_shape[d])).collect();
                let num_tiles: usize = grid_dims.iter().product();
                let mut extra_ptwords_bits = 0usize;
                let mut tc = vec![0usize; ndim];
                for _ in 0..num_tiles {
                    let origin: Vec<usize> = (0..ndim).map(|d| tc[d] * sc_shape[d]).collect();
                    let clipped: Vec<usize> = (0..ndim)
                        .map(|d| (mc.shape[d] - origin[d]).min(sc_shape[d]))
                        .collect();
                    let raw_orig =
                        extract_tile_raw_u64(&mc.data, mc.dtype, &full_strides, &origin, &clipped);
                    let raw_perm = permute_slice(&raw_orig, &clipped, &eq_perm);
                    let eff_shape: Vec<usize> = eq_perm
                        .iter()
                        .map(|&p| clipped[p])
                        .filter(|&l| l > 1)
                        .collect();
                    let mut is_extra_cat = Vec::with_capacity(raw_perm.len());
                    let mut n_extra = 0usize;
                    for &r in &raw_perm {
                        let ex = r != nd_raw && cat_set.contains(&r);
                        if ex {
                            n_extra += 1;
                        }
                        is_extra_cat.push(ex);
                    }
                    if n_extra > 0 {
                        let mut mw = BitWriter::new();
                        encode_mask(&mut mw, &is_extra_cat, &eff_shape, MaskCoding::Auto);
                        extra_ptwords_bits +=
                            1 + mw.bit_len() + n_extra * (mc.dtype.bit_width() as usize);
                    } else {
                        extra_ptwords_bits += 1;
                    }
                    for d in (0..ndim).rev() {
                        tc[d] += 1;
                        if tc[d] < grid_dims[d] {
                            break;
                        }
                        tc[d] = 0;
                    }
                }
                let _ = cost_unified_categorical_tag_map;
                let coll_bits = collision_cnt * (mc.dtype.bit_width() as usize + 4);
                let ptwords_bytes =
                    enc_masked_cont.len() + (extra_ptwords_bits + coll_bits).div_ceil(8);
                let unified_bytes = enc_unified.len();

                rows.push(MixedSentinelRow {
                    case_name: mc.name.clone(),
                    mode: mode_lbl.to_string(),
                    num_categorical_vals: mc.cat_raws.len(),
                    cat_fraction_pct: cat_pct,
                    sc_target,
                    unaware_cr: raw_bytes / (enc_unaware.len() as f64),
                    unaware_corrupted_cat_pct: if n_cat > 0 {
                        (corrupted_cat as f64) * 100.0 / (n_cat as f64)
                    } else {
                        0.0
                    },
                    unaware_false_cat_pct: if n_cont > 0 {
                        (false_cat as f64) * 100.0 / (n_cont as f64)
                    } else {
                        0.0
                    },
                    multi_ptwords_cr: raw_bytes / (ptwords_bytes as f64),
                    unified_cat_cr: raw_bytes / (unified_bytes as f64),
                    bytes_delta_vs_ptwords_pct: ((unified_bytes as f64) - (ptwords_bytes as f64))
                        * 100.0
                        / (ptwords_bytes as f64),
                    unified_cat_iff_exact: iff_ok,
                    max_cont_err_over_bound: max_err_ratio,
                    multigen10_drift: multigen_drift,
                });
            }
        }
    }
    rows
}

/// Part 3: Test whether `0` (or physical freezing cap `-180`) helps or hurts as a causal linear predictor!
/// Compares `Unmasked` vs `Mask-ZeroReset` (`valid = false`) vs `Mask-KnownHistory` (`emit_res = false`,
/// `history = exact_val` in causal 2D/3D `Q4` dithered/lossless prediction) vs `Adaptive-1bit`.
fn run_part3_zero_as_predictor(datasets: &[LoadedDataset]) -> Vec<ZeroPredictorRow> {
    let mut rows = Vec::new();

    struct PinProbe<'a> {
        ds_name: &'a str,
        desc: &'a str,
        pin_raw_fn: fn(Dtype) -> u64,
        lossy_max_err: f64,
    }
    let probes: &[PinProbe<'_>] = &[
        PinProbe {
            ds_name: "goes18_abi_rrqpe_3d",
            desc: "0 (69.3% dry rain-rate floor, smooth taper)",
            pin_raw_fn: |_| 0,
            lossy_max_err: 16.0,
        },
        PinProbe {
            ds_name: "silesia_mr_3d",
            desc: "0 (28.1% head MRI exterior air)",
            pin_raw_fn: |_| 0,
            lossy_max_err: 6.0,
        },
        PinProbe {
            ds_name: "openneuro_mri_t1w_3d",
            desc: "0 (12.2% skull-stripped / air background)",
            pin_raw_fn: |_| 0,
            lossy_max_err: 3.0,
        },
        PinProbe {
            ds_name: "cloudnet_lidar_beta_2d",
            desc: "+0.0f (positive backscatter floor)",
            pin_raw_fn: |_| 0,
            lossy_max_err: 2e-7,
        },
        PinProbe {
            ds_name: "noaa_oisst_3d",
            desc: "-180 (-1.80 C physical sea-ice freezing margin)",
            pin_raw_fn: |_| (-180i16 as u16) as u64,
            lossy_max_err: 4.0,
        },
        PinProbe {
            ds_name: "noaa_oisst_3d",
            desc: "-999 (non-physical continental land sentinel!)",
            pin_raw_fn: |_| (-999i16 as u16) as u64,
            lossy_max_err: 4.0,
        },
        PinProbe {
            ds_name: "hls_s30_ard_4d",
            desc: "-9999 (non-physical orbital swath fill!)",
            pin_raw_fn: |_| (-9999i16 as u16) as u64,
            lossy_max_err: 12.0,
        },
    ];

    for pr in probes {
        let Some(ds) = datasets.iter().find(|d| d.meta.name == pr.ds_name) else {
            continue;
        };
        let dtype = ds.arr.dtype;
        let shape = &ds.arr.shape;
        let ndim = shape.len();
        let n_elems: usize = shape.iter().product();
        let raw_bytes = ds.arr.data.len() as f64;
        let pin_raw = (pr.pin_raw_fn)(dtype) & dtype.width_mask();
        let base_nd = if ds.nodata.is_nodata_raw(dtype, pin_raw) {
            NodataValue::None
        } else {
            ds.nodata
        };

        let mut n_pin = 0usize;
        let mut n_valid = 0usize;
        for i in 0..n_elems {
            let r = read_raw_element(&ds.arr.data, dtype, i) & dtype.width_mask();
            if !base_nd.is_nodata_raw(dtype, r) && (!dtype.is_float() || raw_float_is_finite(dtype, r))
            {
                n_valid += 1;
                if r == pin_raw {
                    n_pin += 1;
                }
            }
        }
        if n_pin == 0 || n_valid == 0 {
            continue;
        }
        let pin_pct = (n_pin as f64) * 100.0 / (n_valid as f64);

        for &(mode_lbl, is_lossy) in &[("lossless", false), ("lossy_dithered", true)] {
            // Partition into `16,384`-element tiles and measure causal 2D/3D predictor bits on:
            // (a) Unmasked (pin_raw coded in residual stream),
            // (b) Mask + ZeroReset (pin_raw masked, predictor resets to tile mean `dc` at `pin_raw`),
            // (c) Mask + KnownHistory (pin_raw masked so `0` residual bits emitted at `pin_raw`,
            //     AND exact `q_pin` stays in predictor history `(left, above)` for neighboring pixels!).
            let sc_shape = {
                let mut sc = shape.clone();
                while sc.iter().product::<usize>() > 16384 {
                    let (ax, &mx) = sc.iter().enumerate().max_by_key(|&(_, &v)| v).unwrap();
                    if mx <= 1 {
                        break;
                    }
                    sc[ax] = mx.div_ceil(2);
                }
                sc
            };
            let full_strides = compute_strides(shape);
            let grid_dims: Vec<usize> = (0..ndim).map(|d| shape[d].div_ceil(sc_shape[d])).collect();
            let num_tiles: usize = grid_dims.iter().product();
            let hdr_bits = (12 + 8 * ndim + num_tiles * 2) * 8;

            let mut bits_unmasked = hdr_bits as u64;
            let mut bits_zero_reset = hdr_bits as u64;
            let mut bits_known_hist = hdr_bits as u64;
            let mut bits_adaptive = hdr_bits as u64;
            let mut kh_wins = 0usize;
            let mut mixed_tiles = 0usize;

            let step_int = if is_lossy && !dtype.is_float() {
                int_odd_step_for_max_error(pr.lossy_max_err, dtype).max(3)
            } else {
                1
            };
            let flt_scale = if is_lossy && dtype.is_float() {
                select_float_dither_scale(dtype, pr.lossy_max_err)
            } else {
                None
            };

            let mut tc = vec![0usize; ndim];
            for _ in 0..num_tiles {
                let origin: Vec<usize> = (0..ndim).map(|d| tc[d] * sc_shape[d]).collect();
                let clipped: Vec<usize> = (0..ndim)
                    .map(|d| (shape[d] - origin[d]).min(sc_shape[d]))
                    .collect();
                let tn: usize = clipped.iter().product();
                let raw_t = extract_tile_raw_u64(&ds.arr.data, dtype, &full_strides, &origin, &clipped);
                let r64_t = if is_lossy {
                    fill_subchunk_global_r64([0x5150_2026, 7, 8, 9], &full_strides, &origin, &clipped)
                } else {
                    vec![0u64; tn]
                };

                // Map each element to integer lattice `q[i]` + `u_q8[i]`:
                let mut valid_base = vec![false; tn];
                let mut is_pinned = vec![false; tn];
                let mut q_vec = vec![0i64; tn];
                let mut y_q8 = vec![0i64; tn];
                let mut u_q8 = vec![0i64; tn];

                for i in 0..tn {
                    let r = raw_t[i];
                    if base_nd.is_nodata_raw(dtype, r)
                        || (dtype.is_float() && !raw_float_is_finite(dtype, r))
                    {
                        continue;
                    }
                    valid_base[i] = true;
                    if r == pin_raw {
                        is_pinned[i] = true;
                    }
                    if !dtype.is_float() {
                        if step_int <= 1 {
                            let v = if dtype.is_unsigned_int() {
                                r as i64
                            } else {
                                int_raw_to_signed(dtype, r)
                            };
                            q_vec[i] = v;
                            y_q8[i] = v.saturating_mul(256);
                        } else {
                            let d = dither_int_mulhi64(r64_t[i], step_int);
                            let qi = quantize_int_odd_step(dtype, r, step_int, d);
                            let _ = int_dither_recon(dtype, qi, step_int, d);
                            let uq = ((d * 256) / (step_int as i64)).clamp(-128, 127);
                            q_vec[i] = qi;
                            u_q8[i] = uq;
                            y_q8[i] = (qi << 8) - uq;
                        }
                    } else if let Some((sbits, bb, st)) = flt_scale {
                        let two_b = 1i64 << bb;
                        let u_odd = 2 * ((r64_t[i] >> (64 - bb)) as i64) + 1 - two_b;
                        let x = raw_float_to_f64(dtype, r);
                        let qi = (x / st + (u_odd as f64) / ((2 * two_b) as f64)).round() as i64;
                        let _ = soft_ieee_mul_i64((qi << (bb + 1)) - u_odd, sbits, dtype);
                        let uq = ((u_odd * 128) >> bb).clamp(-128, 127);
                        q_vec[i] = qi;
                        u_q8[i] = uq;
                        y_q8[i] = (qi << 8) - uq;
                    } else {
                        let x = raw_float_to_f64(dtype, r);
                        let qi = (x * 1e7).round().clamp(-1e15, 1e15) as i64;
                        q_vec[i] = qi;
                        y_q8[i] = qi.saturating_mul(256);
                    }
                }

                let pin_cnt = is_pinned.iter().filter(|&&p| p).count();
                let fg_cnt = valid_base
                    .iter()
                    .zip(is_pinned.iter())
                    .filter(|&(&v, &p)| v && !p)
                    .count();

                let eff_s: Vec<usize> = clipped.iter().copied().filter(|&l| l > 1).collect();
                let inner_l = eff_s.last().copied().unwrap_or(1);
                let row_st = if eff_s.len() >= 2 { inner_l } else { 0 };
                let plane_st = if eff_s.len() >= 2 {
                    eff_s[eff_s.len() - 2] * inner_l
                } else {
                    0
                };

                // Helper: causal 2D bilinear `(left + above)/2` / `left` predictor residual cost
                let eval_pred = |emit_mask: &[bool], hist_mask: &[bool]| -> u64 {
                    let mut sum_y = 0i128;
                    let mut cnt_y = 0i128;
                    for i in 0..tn {
                        if emit_mask[i] {
                            sum_y += y_q8[i] as i128;
                            cnt_y += 1;
                        }
                    }
                    if cnt_y == 0 {
                        return 8;
                    }
                    let dc_q8 = (sum_y / cnt_y) as i64;
                    let mut res_z = Vec::with_capacity(cnt_y as usize);
                    let mut zero_flags = Vec::with_capacity(cnt_y as usize);
                    for i in 0..tn {
                        if !emit_mask[i] {
                            continue;
                        }
                        let col = if !eff_s.is_empty() { i % inner_l } else { 0 };
                        let has_l = col > 0 && hist_mask[i - 1];
                        let has_a =
                            eff_s.len() >= 2 && (i % plane_st) >= row_st && hist_mask[i - row_st];
                        let pred_y = match (has_l, has_a) {
                            (true, true) => (y_q8[i - 1] + y_q8[i - row_st]) / 2,
                            (true, false) => y_q8[i - 1],
                            (false, true) => y_q8[i - row_st],
                            (false, false) => dc_q8,
                        };
                        let q_hat = (pred_y + u_q8[i] + 128) >> 8;
                        let r = q_vec[i] - q_hat;
                        zero_flags.push(r == 0);
                        if r != 0 {
                            let z = if r > 0 {
                                (r as u64) * 2 - 1
                            } else {
                                ((-r) as u64) * 2 - 2
                            };
                            res_z.push(z as usize);
                        }
                    }
                    let mut zw = BitWriter::new();
                    encode_mask(&mut zw, &zero_flags, &[zero_flags.len()], MaskCoding::Auto);
                    let max_z = res_z.iter().copied().max().unwrap_or(1) + 1;
                    24 + (zw.bit_len() as u64) + cost_dual_subexp_or_rice(&res_z, max_z.max(2))
                };

                let base_mask_bits = if valid_base.iter().any(|&v| !v) {
                    let mut bw = BitWriter::new();
                    encode_mask(&mut bw, &valid_base, &eff_s, MaskCoding::Auto);
                    bw.bit_len() as u64
                } else {
                    0
                };

                let unm = base_mask_bits + eval_pred(&valid_base, &valid_base);

                if pin_cnt == 0 || fg_cnt == 0 {
                    let m_cost = if fg_cnt == 0 { 16 } else { unm };
                    bits_unmasked += unm;
                    bits_zero_reset += m_cost;
                    bits_known_hist += m_cost;
                    bits_adaptive += m_cost + 1;
                } else {
                    mixed_tiles += 1;
                    let fg_emit: Vec<bool> = (0..tn)
                        .map(|i| valid_base[i] && !is_pinned[i])
                        .collect();
                    let mut pw = BitWriter::new();
                    encode_mask(&mut pw, &is_pinned, &eff_s, MaskCoding::Auto);
                    let pin_mask_b = (pw.bit_len() as u64) + (dtype.bit_width() as u64);

                    let zr = base_mask_bits + pin_mask_b + eval_pred(&fg_emit, &fg_emit);
                    // Known-history: `fg_emit` omits residuals at `is_pinned`, while `valid_base`
                    // includes `is_pinned`'s exact `y_q8` in `(left, above)` history!
                    let kh = base_mask_bits
                        + pin_mask_b
                        + eval_pred(&fg_emit, &valid_base);
                    if kh < zr {
                        kh_wins += 1;
                    }
                    bits_unmasked += unm;
                    bits_zero_reset += zr;
                    bits_known_hist += kh;
                    bits_adaptive += 1 + zr.min(kh);
                }

                for d in (0..ndim).rev() {
                    tc[d] += 1;
                    if tc[d] < grid_dims[d] {
                        break;
                    }
                    tc[d] = 0;
                }
            }

            rows.push(ZeroPredictorRow {
                dataset: pr.ds_name.to_string(),
                pinned_desc: pr.desc.to_string(),
                pinned_pct: pin_pct,
                mode: mode_lbl.to_string(),
                unmasked_lp_cr: raw_bytes / ((bits_unmasked / 8) as f64),
                mask_zero_reset_cr: raw_bytes / ((bits_zero_reset / 8) as f64),
                mask_known_hist_cr: raw_bytes / ((bits_known_hist / 8) as f64),
                adaptive_1bit_cr: raw_bytes / ((bits_adaptive / 8) as f64),
                known_hist_win_tiles_pct: if mixed_tiles > 0 {
                    (kh_wins as f64) * 100.0 / (mixed_tiles as f64)
                } else {
                    0.0
                },
            });
        }
    }
    rows
}

pub fn run_categorical_study(
    datasets: &[LoadedDataset],
    host_specs: String,
    json_out: Option<&Path>,
    markdown_out: Option<&Path>,
) {
    println!("=== LPCodecD Unified Categorical Values, Segmentation & Rank-Entropy Study ===");
    println!("Host: {host_specs}");

    let pure_categorical = run_part1_pure_categorical(datasets);
    println!("\n--- 1. Pure Classification & Segmentation Datasets (Multi-Scale 16K / 2K / 512) ---");
    println!(
        "{:26} {:>5} {:>4} | {:>6} {:>6} {:>6} | {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
        "Dataset", "Tile", "Uniq", "Zstd3", "LP1", "LPDcur", "2D-TB", "3D-TB", "3D-Subx", "3D-Dual", "3D-Huff", "ChkDict", "OracH0"
    );
    println!("{}", "-".repeat(122));
    for r in &pure_categorical {
        println!(
            "{:26} {:>5} {:>4} | {:>5.2}x {:>5.2}x {:>5.2}x | {:>6.2}x {:>6.2}x {:>6.2}x {:>6.2}x {:>6.2}x {:>6.2}x {:>6.2}x",
            r.dataset,
            r.sc_target,
            r.unique_global,
            r.zstd3_cr,
            r.lpcodec1_cr,
            r.lpcodecd_cur_cr,
            r.nm2d_truncbin_k256_cr,
            r.nm3d_truncbin_k256_cr,
            r.nm3d_freq_subexp_cr,
            r.nm3d_freq_dual_cr,
            r.nm3d_canon_huff_cr,
            r.nm3d_chunkdict_dual_cr,
            r.nm3d_oracle_h0_cr,
        );
    }

    let rank_distributions = run_part1b_rank_distributions();
    println!("\n--- 1B. Parametric (`Subexp` Pareto / `Rice` Geometric / `MTF`) vs. Non-Parametric (`Huffman` / `KT-Range` / `H0`) ---");
    println!(
        "{:40} {:>5} | {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6}",
        "Distribution (K=64)", "Tile", "TrBin", "Subexp", "Rice16", "Dual", "MTFDul", "Huff", "KTRng", "OracH0"
    );
    println!("{}", "-".repeat(110));
    for r in &rank_distributions {
        println!(
            "{:40} {:>5} | {:>6.3} {:>6.3} {:>6.3} {:>6.3} {:>6.3} {:>6.3} {:>6.3} {:>6.3}",
            r.distribution,
            r.sc_target,
            r.trunc_bin_bpe,
            r.freq_subexp_bpe,
            r.freq_rice_bpe,
            r.freq_dual_bpe,
            r.mtf_dual_bpe,
            r.canon_huff_bpe,
            r.kt_range_bpe,
            r.oracle_h0_bpe,
        );
    }

    let mixed_categorical_continuous = run_part2_mixed_sentinels(datasets);
    println!("\n--- 2. Mixed Categorical + Continuous Rasters (Lossless & Lossy + 10-Gen Re-Tiling) ---");
    println!(
        "{:32} {:13} {:>5} {:>6} | {:>7} {:>7} {:>7} {:>7} | {:>6} {:>6} {:>5} {:>6}",
        "Case", "Mode", "Tile", "Cat%", "UnawCR", "PtWrdCR", "UnifCR", "ΔvsPtW", "CorCat", "FlsCat", "IffOk", "G10Drf"
    );
    println!("{}", "-".repeat(126));
    for r in &mixed_categorical_continuous {
        println!(
            "{:32} {:13} {:>5} {:>5.1}% | {:>6.2}x {:>6.2}x {:>6.2}x {:>+6.1}% | {:>5.1}% {:>5.2}% {:>5} {:>6.4}",
            r.case_name,
            r.mode,
            r.sc_target,
            r.cat_fraction_pct,
            r.unaware_cr,
            r.multi_ptwords_cr,
            r.unified_cat_cr,
            r.bytes_delta_vs_ptwords_pct,
            r.unaware_corrupted_cat_pct,
            r.unaware_false_cat_pct,
            r.unified_cat_iff_exact,
            r.multigen10_drift,
        );
    }

    let zero_as_predictor = run_part3_zero_as_predictor(datasets);
    println!("\n--- 3. Does `0` (or Physical Freezing Cap `-180`) Have Value as a Linear Predictor? ---");
    println!(
        "{:24} {:14} {:>5} | {:>7} {:>8} {:>8} {:>8} | {:>7}  {}",
        "Dataset", "Mode", "Pin%", "Unmask", "ZeroRst", "KnownHst", "Adapt1b", "KHWin%", "Pinned Value"
    );
    println!("{}", "-".repeat(128));
    for r in &zero_as_predictor {
        println!(
            "{:24} {:14} {:>4.1}% | {:>6.2}x {:>7.2}x {:>7.2}x {:>7.2}x | {:>6.1}%  {}",
            r.dataset,
            r.mode,
            r.pinned_pct,
            r.unmasked_lp_cr,
            r.mask_zero_reset_cr,
            r.mask_known_hist_cr,
            r.adaptive_1bit_cr,
            r.known_hist_win_tiles_pct,
            r.pinned_desc,
        );
    }

    let report = CategoricalStudyReport {
        host_specs,
        pure_categorical,
        rank_distributions,
        mixed_categorical_continuous,
        zero_as_predictor,
    };

    if let Some(jp) = json_out {
        if let Some(parent) = jp.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(jp, serde_json::to_string_pretty(&report).unwrap()).unwrap();
        println!("Wrote JSON study report to {}", jp.display());
    }
    if let Some(mp) = markdown_out {
        if let Some(parent) = mp.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let mut md = String::new();
        md.push_str("# `LPCodecD` Unified Categorical Values, Segmentation & Rank-Entropy Study\n\n");
        md.push_str(&format!("- **Host:** `{}`\n", report.host_specs));
        md.push_str("- **Reproduce:** `cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode categorical --json-out docs/experiments/categorical_values_study.json --markdown-out docs/experiments/categorical_values_study.md`\n\n");

        md.push_str("## 1. Pure Classification & 3D Segmentation Datasets (`16,384` / `2,048` / `512` Tiles)\n\n");
        md.push_str("| Dataset | Tile | Uniq | `Zstd-3` | `LPCodec1` | **`LPCodecD` (Prod)** | `2D-TB` | `3D-TB` | `3D-Dual` | `3D-Huff` | `Oracle-H0` |\n");
        md.push_str("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        for r in &report.pure_categorical {
            md.push_str(&format!(
                "| `{}` | `{}` | `{}` | `{:.2}×` | `{:.2}×` | **`{:.2}×`** | `{:.2}×` | `{:.2}×` | `{:.2}×` | `{:.2}×` | `{:.2}×` |\n",
                r.dataset,
                r.sc_target,
                r.unique_global,
                r.zstd3_cr,
                r.lpcodec1_cr,
                r.lpcodecd_cur_cr,
                r.nm2d_truncbin_k256_cr,
                r.nm3d_truncbin_k256_cr,
                r.nm3d_freq_dual_cr,
                r.nm3d_canon_huff_cr,
                r.nm3d_oracle_h0_cr,
            ));
        }

        md.push_str("\n## 2. Parametric (`Subexp` Pareto / `Rice` Geometric / `MTF`) vs. Non-Parametric (`Huffman` / `KT-Range` / `H0`) Rank Coding (`b/sym`)\n\n");
        md.push_str("| Distribution (`K = 64`) | Tile | `TruncBin` | `Subexp` | `Rice+Esc16` | **`Dual(Sub\\|Rice)`** | `MTF+Dual` | `CanonHuff` | `KT-Range` | `Oracle-H0` |\n");
        md.push_str("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        for r in &report.rank_distributions {
            md.push_str(&format!(
                "| `{}` | `{}` | `{:.3}` | `{:.3}` | `{:.3}` | **`{:.3}`** | `{:.3}` | `{:.3}` | `{:.3}` | `{:.3}` |\n",
                r.distribution,
                r.sc_target,
                r.trunc_bin_bpe,
                r.freq_subexp_bpe,
                r.freq_rice_bpe,
                r.freq_dual_bpe,
                r.mtf_dual_bpe,
                r.canon_huff_bpe,
                r.kt_range_bpe,
                r.oracle_h0_bpe,
            ));
        }

        md.push_str("\n## 3. Mixed Categorical + Continuous Rasters (Production `LPCodecD` Wire Verification & 10-Gen Re-Tiling)\n\n");
        md.push_str("| Case | Mode | Tile | Cat% | `Unaware` | `Multi-PtWords` | **`LPCodecD (categorical_values)`** | `Δ vs PtWords` | `Unaware Corrupted%` | `Unaware FalseCat%` | `iff Exact` | `10-Gen Drift` |\n");
        md.push_str("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |\n");
        for r in &report.mixed_categorical_continuous {
            md.push_str(&format!(
                "| `{}` | `{}` | `{}` | `{:.1}%` | `{:.2}×` | `{:.2}×` | **`{:.2}×`** | `{:+.1}%` | `{:.1}%` | `{:.2}%` | `{}` | `{:.6}` |\n",
                r.case_name,
                r.mode,
                r.sc_target,
                r.cat_fraction_pct,
                r.unaware_cr,
                r.multi_ptwords_cr,
                r.unified_cat_cr,
                r.bytes_delta_vs_ptwords_pct,
                r.unaware_corrupted_cat_pct,
                r.unaware_false_cat_pct,
                r.unified_cat_iff_exact,
                r.multigen10_drift,
            ));
        }

        md.push_str("\n## 4. Does `0` (or Physical Freezing Cap `-1.80 °C`) Help as a Linear Predictor vs. `ZeroReset`?\n\n");
        md.push_str("| Dataset | Mode | Pinned% | `Unmasked` | `Mask + ZeroReset` | `Mask + KnownHistory` | `Adaptive-1b` | `KnownHist Win Tiles%` | Value Meaning |\n");
        md.push_str("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |\n");
        for r in &report.zero_as_predictor {
            md.push_str(&format!(
                "| `{}` | `{}` | `{:.1}%` | `{:.2}×` | **`{:.2}×`** | `{:.2}×` | `{:.2}×` | `{:.1}%` | {} |\n",
                r.dataset,
                r.mode,
                r.pinned_pct,
                r.unmasked_lp_cr,
                r.mask_zero_reset_cr,
                r.mask_known_hist_cr,
                r.adaptive_1bit_cr,
                r.known_hist_win_tiles_pct,
                r.pinned_desc,
            ));
        }

        fs::write(mp, md).unwrap();
        println!("Wrote Markdown study report to {}", mp.display());
    }
}
