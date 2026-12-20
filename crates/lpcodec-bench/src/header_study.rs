//! Empirical study of chunk & sub-chunk header overhead (1D, bioacoustics/audio, and 2D–5D
//! worst cases) and optimal mode/parameter coding (`lpcodec-bench --mode header-study`).

use crate::{LoadedDataset, compute_global_volume_weights};
use lpcodec_lab::subexp::{signed_bit_depth, signed_subexp_len, unsigned_subexp_len};
use lpcodec_lab::{
    EncodeConfig, HeaderAuditReport, InvalidMapEntryPolicy, Tolerance, decode_array, encode_array,
    encode_array_noise_sigma_map_with_policy, with_header_audit,
};
use serde::Serialize;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StudyTier {
    Lossless,
    Sigma025,
    VqCrossover,
}

impl StudyTier {
    fn label(self) -> &'static str {
        match self {
            Self::Lossless => "Lossless",
            Self::Sigma025 => "+-0.25sigma",
            Self::VqCrossover => "VQ-Xovr",
        }
    }
}

fn is_exact_discrete(ds: &LoadedDataset) -> bool {
    match ds.meta.standard_error.as_ref() {
        None => true,
        Some(se) => se.kind == "exact_discrete" || se.error_model == "exact",
    }
}

fn is_1d_or_audio(ds: &LoadedDataset) -> bool {
    ds.arr.shape.len() == 1 || ds.meta.domain == "audio" || ds.meta.name == "mbari_hydrophone_1d"
}

fn base_lab_config(ds: &LoadedDataset, sc_elems: usize) -> EncodeConfig {
    let mut cfg = EncodeConfig::lpcodecd_default();
    cfg.nodata = ds.nodata;
    cfg.num_threads = 1;
    cfg.subchunk_target_elems = sc_elems;
    cfg
}

/// Encode + decode `ds` (or a 1D slice chunk) under `with_header_audit`, verifying 100% bit accounting.
fn audit_encode_decode(
    ds: &LoadedDataset,
    tier: StudyTier,
    sc_elems: usize,
) -> Option<(usize, HeaderAuditReport)> {
    let dt = ds.arr.dtype;
    let mut cfg = base_lab_config(ds, sc_elems);
    let n_elems: usize = ds.arr.shape.iter().product();

    let encoded: Vec<u8> = if matches!(tier, StudyTier::Lossless) || is_exact_discrete(ds) {
        if !matches!(tier, StudyTier::Lossless) && is_exact_discrete(ds) {
            // Keep exact discrete datasets in corpus aggregate (they fall back to lossless at lossy tiers)
        }
        cfg.tolerance = Tolerance::Lossless;
        encode_array(&ds.arr.data, dt, &ds.arr.shape, &cfg).ok()?.0
    } else {
        let se = ds.meta.standard_error.as_ref()?;
        let tol_sigma: f64 = match tier {
            StudyTier::Lossless => unreachable!(),
            StudyTier::Sigma025 => 0.25,
            StudyTier::VqCrossover => {
                let vq_emax = se.vq_crossover_max_error.unwrap_or(0.0);
                if vq_emax <= 0.0 || !vq_emax.is_finite() {
                    cfg.tolerance = Tolerance::Lossless;
                    return Some({
                        let enc = encode_array(&ds.arr.data, dt, &ds.arr.shape, &cfg).ok()?.0;
                        let (_, rep) = with_header_audit(|| {
                            decode_array(&enc, n_elems).expect("decode failed")
                        });
                        verify_bit_accounting(&ds.meta.name, &rep);
                        (enc.len(), rep)
                    });
                }
                let vq_mult = se.vq_crossover_sigma_mult.unwrap_or(0.0);
                if ds.sigma_map.is_some() && vq_mult > 0.0 {
                    vq_mult
                } else if let Some(sig_s) = se.sigma_scalar.filter(|&s| s > 0.0 && s.is_finite()) {
                    vq_emax / sig_s
                } else {
                    cfg.tolerance = Tolerance::Absolute { max_error: vq_emax };
                    let enc = encode_array(&ds.arr.data, dt, &ds.arr.shape, &cfg).ok()?.0;
                    let (_, rep) =
                        with_header_audit(|| decode_array(&enc, n_elems).expect("decode failed"));
                    verify_bit_accounting(&ds.meta.name, &rep);
                    return Some((enc.len(), rep));
                }
            }
        };

        if let Some(map) = ds.sigma_map.as_ref() {
            encode_array_noise_sigma_map_with_policy(
                &ds.arr.data,
                dt,
                &ds.arr.shape,
                &cfg,
                &map.le_bytes,
                &map.shape,
                2.0 * tol_sigma,
                InvalidMapEntryPolicy::Lossless,
            )
            .ok()?
            .0
        } else {
            let sig_s = se.sigma_scalar.unwrap_or(0.0);
            if !(sig_s > 0.0) || !sig_s.is_finite() {
                cfg.tolerance = Tolerance::Lossless;
            } else if se.error_model == "multiplicative" {
                cfg.tolerance = Tolerance::relative_max_error(tol_sigma * sig_s);
            } else {
                cfg.tolerance = Tolerance::from_noise_sigma(sig_s, 2.0 * tol_sigma);
            }
            encode_array(&ds.arr.data, dt, &ds.arr.shape, &cfg).ok()?.0
        }
    };

    let (_, rep) = with_header_audit(|| {
        decode_array(&encoded, n_elems)
            .unwrap_or_else(|e| panic!("decode failed on {}: {e:?}", ds.meta.name))
    });
    verify_bit_accounting(&ds.meta.name, &rep);
    Some((encoded.len(), rep))
}

/// Audit short streaming / microcontroller packets (`chunk_len` samples per independent chunk, `sc = chunk_len`)
/// across up to `max_packets` evenly spaced slices of a 1D/2D-audio dataset.
fn audit_short_packets_1d_audio(
    ds: &LoadedDataset,
    tier: StudyTier,
    chunk_len: usize,
    max_packets: usize,
) -> HeaderAuditReport {
    let dt = ds.arr.dtype;
    let elem_bytes = (dt.bit_width() as usize) / 8;
    let (n_frames, ch) = if ds.arr.shape.len() == 1 {
        (ds.arr.shape[0], 1usize)
    } else {
        (ds.arr.shape[0], ds.arr.shape[1])
    };
    let pkt_frames = (chunk_len / ch.max(1)).max(8).min(n_frames);
    let pkt_shape: Vec<usize> = if ds.arr.shape.len() == 1 {
        vec![pkt_frames]
    } else {
        vec![pkt_frames, ch]
    };
    let pkt_elems = pkt_frames * ch;
    let pkt_bytes = pkt_elems * elem_bytes;
    let total_pkts_avail = n_frames / pkt_frames;
    let n_pkts = total_pkts_avail.clamp(1, max_packets);
    let stride_pkts = (total_pkts_avail / n_pkts).max(1);

    let mut cfg = base_lab_config(ds, pkt_elems);
    if !matches!(tier, StudyTier::Lossless)
        && !is_exact_discrete(ds)
        && let Some(se) = ds.meta.standard_error.as_ref()
    {
        let sig_s = se.sigma_scalar.unwrap_or(0.0);
        match tier {
            StudyTier::Lossless => {}
            StudyTier::Sigma025 => {
                if sig_s > 0.0 {
                    cfg.tolerance = if se.error_model == "multiplicative" {
                        Tolerance::relative_max_error(0.25 * sig_s)
                    } else {
                        Tolerance::from_noise_sigma(sig_s, 0.50)
                    };
                }
            }
            StudyTier::VqCrossover => {
                let vq_emax = se.vq_crossover_max_error.unwrap_or(0.0);
                if vq_emax > 0.0 {
                    cfg.tolerance = Tolerance::Absolute { max_error: vq_emax };
                }
            }
        }
    }

    let mut total_rep = HeaderAuditReport::default();
    for p in 0..n_pkts {
        let start_frame = p * stride_pkts * pkt_frames;
        let off = start_frame * ch * elem_bytes;
        let slice = &ds.arr.data[off..off + pkt_bytes];
        let enc = if let Some(map) = ds.sigma_map.as_ref()
            && !matches!(cfg.tolerance, Tolerance::Lossless)
        {
            // All 1D datasets with sigma_map (`jason3_range_ocean_1d`, `tess_wasp18b_lc_1d`, `wmap_cmb_healpix_1d`)
            // are 1D so slicing `map.le_bytes` matches `start_frame..start_frame+pkt_frames`:
            let m_off = start_frame * 8;
            let m_slice = &map.le_bytes[m_off..m_off + pkt_frames * 8];
            let mult = match tier {
                StudyTier::Sigma025 => 0.50,
                StudyTier::VqCrossover => {
                    2.0 * ds
                        .meta
                        .standard_error
                        .as_ref()
                        .and_then(|s| s.vq_crossover_sigma_mult)
                        .unwrap_or(1.0)
                }
                StudyTier::Lossless => 0.0,
            };
            encode_array_noise_sigma_map_with_policy(
                slice,
                dt,
                &pkt_shape,
                &cfg,
                m_slice,
                &[pkt_frames],
                mult,
                InvalidMapEntryPolicy::Lossless,
            )
            .unwrap()
            .0
        } else {
            encode_array(slice, dt, &pkt_shape, &cfg).unwrap().0
        };
        let (_, rep) = with_header_audit(|| decode_array(&enc, pkt_elems).unwrap());
        verify_bit_accounting(&ds.meta.name, &rep);
        total_rep.merge(&rep);
    }
    total_rep
}

fn verify_bit_accounting(name: &str, r: &HeaderAuditReport) {
    let sum = r.total_chunk_and_dir_bits()
        + r.total_subchunk_hdr_bits()
        + r.sc_mask_and_dict_bits
        + r.sc_payload_bits
        + r.sc_byte_pad_bits;
    assert_eq!(
        sum, r.total_encoded_bits,
        "bit accounting mismatch on {name}: accounted={sum} vs encoded={}",
        r.total_encoded_bits
    );
}

/// Compute Shannon entropy (bits/symbol) and exact Huffman average code length (bits/symbol)
/// for a symbol count slice.
fn shannon_and_huffman(counts: &[u64]) -> (f64, f64, Vec<u32>) {
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return (0.0, 0.0, vec![0; counts.len()]);
    }
    let tot_f = total as f64;
    let mut h = 0.0f64;
    for &c in counts {
        if c > 0 {
            let p = (c as f64) / tot_f;
            h -= p * p.log2();
        }
    }

    // Build exact binary Huffman tree over nonzero symbols (or length 0 if <=1 symbol).
    let active: Vec<(usize, u64)> = counts
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, c)| c > 0)
        .collect();
    let mut lens = vec![0u32; counts.len()];
    if active.len() <= 1 {
        return (h, 0.0, lens);
    }

    #[derive(Clone)]
    struct Node {
        weight: u64,
        leaves: Vec<usize>,
    }
    let mut nodes: Vec<Node> = active
        .iter()
        .map(|&(idx, w)| Node {
            weight: w,
            leaves: vec![idx],
        })
        .collect();
    while nodes.len() >= 2 {
        nodes.sort_by(|a, b| b.weight.cmp(&a.weight));
        let n1 = nodes.pop().unwrap();
        let n2 = nodes.pop().unwrap();
        for &lf in &n1.leaves {
            lens[lf] += 1;
        }
        for &lf in &n2.leaves {
            lens[lf] += 1;
        }
        let mut merged = n1.leaves;
        merged.extend(n2.leaves);
        nodes.push(Node {
            weight: n1.weight + n2.weight,
            leaves: merged,
        });
    }
    let huff_bits: u64 = counts
        .iter()
        .zip(lens.iter())
        .map(|(&c, &l)| c * (l as u64))
        .sum();
    (h, (huff_bits as f64) / tot_f, lens)
}

/// Evaluate `(c1, c2)` coding schemes on a `BTreeMap<(i32, i32), u64>` of `(c1, c2)` counts
/// (excluding `(0, 0)` which is handled by the 1-bit `active` flag, or separating `(0, 0)` explicitly).
#[derive(Debug, Clone, Serialize)]
pub struct Ar2CodingAnalysis {
    pub label: String,
    pub total_passes: u64,
    pub zero_pair_pct: f64,
    pub ar1_only_c2_zero_pct_of_active: f64,
    pub current_bits_per_active: f64,
    pub best_subexp_k1_k2: (u32, u32),
    pub best_subexp_bits_per_active: f64,
    pub best_with_c2_zero_flag_k1_k2: (u32, u32),
    pub best_with_c2_zero_flag_bits_per_active: f64,
    pub centered_c1_sub16_best_bits_per_active: f64,
    pub joint_huffman_bits_per_active: f64,
    pub joint_shannon_bits_per_active: f64,
    pub top_pairs: Vec<((i32, i32), u64, f64)>,
}

fn analyze_ar2_map(
    label: &str,
    map: &BTreeMap<(i32, i32), u64>,
    cur_k1: u32,
    cur_w1: u32,
    cur_k2: u32,
    cur_w2: u32,
) -> Ar2CodingAnalysis {
    let total_passes: u64 = map.values().sum();
    let zero_cnt = map.get(&(0, 0)).copied().unwrap_or(0);
    let active: Vec<((i32, i32), u64)> = map
        .iter()
        .filter(|&(&(c1, c2), &cnt)| cnt > 0 && (c1 != 0 || c2 != 0))
        .map(|(&pair, &cnt)| (pair, cnt))
        .collect();
    let active_tot: u64 = active.iter().map(|&(_, c)| c).sum();
    if active_tot == 0 {
        return Ar2CodingAnalysis {
            label: label.to_string(),
            total_passes,
            zero_pair_pct: 100.0,
            ar1_only_c2_zero_pct_of_active: 0.0,
            current_bits_per_active: 0.0,
            best_subexp_k1_k2: (cur_k1, cur_k2),
            best_subexp_bits_per_active: 0.0,
            best_with_c2_zero_flag_k1_k2: (cur_k1, cur_k2),
            best_with_c2_zero_flag_bits_per_active: 0.0,
            centered_c1_sub16_best_bits_per_active: 0.0,
            joint_huffman_bits_per_active: 0.0,
            joint_shannon_bits_per_active: 0.0,
            top_pairs: Vec::new(),
        };
    }

    let c2_zero_cnt: u64 = active
        .iter()
        .filter(|&&((_, c2), _)| c2 == 0)
        .map(|&(_, cnt)| cnt)
        .sum();

    let eval_k1_k2 = |k1: u32, k2: u32, c2_zero_flag: bool, center_c1_16: bool| -> u64 {
        let mut tot = 0u64;
        for &((c1, c2), cnt) in &active {
            let v1 = if center_c1_16 {
                (c1 - 16) as i64
            } else {
                c1 as i64
            };
            let d1 = signed_bit_depth(v1).min(cur_w1);
            let b1 = signed_subexp_len(d1, k1, cur_w1) as u64;
            let b2 = if c2_zero_flag {
                if c2 == 0 {
                    1
                } else {
                    let v2 = if c2 > 0 { (c2 - 1) as i64 } else { c2 as i64 };
                    1 + signed_subexp_len(signed_bit_depth(v2).min(cur_w2), k2, cur_w2) as u64
                }
            } else {
                signed_subexp_len(signed_bit_depth(c2 as i64).min(cur_w2), k2, cur_w2) as u64
            };
            tot += cnt * (b1 + b2);
        }
        tot
    };

    let cur_bits = eval_k1_k2(cur_k1, cur_k2, false, false);
    let mut best_plain = (u64::MAX, cur_k1, cur_k2);
    let mut best_c2z = (u64::MAX, cur_k1, cur_k2);
    for k1 in 0..cur_w1 {
        for k2 in 0..cur_w2 {
            let bp = eval_k1_k2(k1, k2, false, false);
            if bp < best_plain.0 {
                best_plain = (bp, k1, k2);
            }
            let bz = eval_k1_k2(k1, k2, true, false);
            if bz < best_c2z.0 {
                best_c2z = (bz, k1, k2);
            }
        }
    }
    let eval_sheared_s_c2 = |ks: u32, kc2: u32, center_s15: bool| -> u64 {
        let mut tot = 0u64;
        for &((c1, c2), cnt) in &active {
            // Inside Q4 stability triangle + unit-sum boundary: `s = c1 + c2` is in `[-15, +16]` (`w = 6` centered at 0, or `s - 15 in [-30, +1]` `w = 6`!).
            // Notice `u = c1 + c2 - 1` is ALWAYS in `[-16, +15]` (`w = 5` bits exact!) whenever `c1 + c2 in [-15, +16]`!
            let s = c1 + c2;
            let vs = if center_s15 {
                (s - 15) as i64
            } else {
                (s - 1) as i64
            };
            let ws = if center_s15 { 6u32 } else { 5u32 };
            let ds = signed_bit_depth(vs).min(ws);
            let bs = signed_subexp_len(ds, ks.min(ws - 1), ws) as u64;
            let dc2 = signed_bit_depth(c2 as i64).min(5);
            let bc2 = signed_subexp_len(dc2, kc2.min(4), 5) as u64;
            tot += cnt * (bs + bc2);
        }
        tot
    };
    let mut best_shear = (u64::MAX, 0u32, 0u32, false);
    for center15 in [false, true] {
        for ks in 0..5 {
            for kc2 in 0..5 {
                let b = eval_sheared_s_c2(ks, kc2, center15);
                if b < best_shear.0 {
                    best_shear = (b, ks, kc2, center15);
                }
            }
        }
    }
    let _ = best_shear;
    let best_cent = best_shear.0;

    let counts_vec: Vec<u64> = active.iter().map(|&(_, c)| c).collect();
    let (shannon, huff, _) = shannon_and_huffman(&counts_vec);

    let mut sorted = active;
    sorted.sort_by(|a, b| b.1.cmp(&a.1));
    let top_pairs = sorted
        .into_iter()
        .take(8)
        .map(|(p, c)| (p, c, (c as f64) * 100.0 / (active_tot as f64)))
        .collect();

    Ar2CodingAnalysis {
        label: label.to_string(),
        total_passes,
        zero_pair_pct: if total_passes > 0 {
            (zero_cnt as f64) * 100.0 / (total_passes as f64)
        } else {
            0.0
        },
        ar1_only_c2_zero_pct_of_active: (c2_zero_cnt as f64) * 100.0 / (active_tot as f64),
        current_bits_per_active: (cur_bits as f64) / (active_tot as f64),
        best_subexp_k1_k2: (best_plain.1, best_plain.2),
        best_subexp_bits_per_active: (best_plain.0 as f64) / (active_tot as f64),
        best_with_c2_zero_flag_k1_k2: (best_c2z.1, best_c2z.2),
        best_with_c2_zero_flag_bits_per_active: (best_c2z.0 as f64) / (active_tot as f64),
        centered_c1_sub16_best_bits_per_active: (best_cent as f64) / (active_tot as f64),
        joint_huffman_bits_per_active: huff,
        joint_shannon_bits_per_active: shannon,
        top_pairs,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct DatasetOverheadRow {
    pub name: String,
    pub domain: String,
    pub ndim: usize,
    pub dtype: String,
    pub tier: String,
    pub sc_elems: usize,
    pub comp_ratio: f64,
    pub total_bytes: usize,
    pub num_tiles: u64,
    pub chunk_hdr_pct: f64,
    pub tile_dir_pct: f64,
    pub sc_hdr_pct: f64,
    pub byte_pad_pct: f64,
    pub total_framing_pct: f64,
    pub mask_dict_pct: f64,
    pub payload_pct: f64,
    pub est_opt_framing_saved_pct_of_file: f64,
}

/// Estimate exact file-byte savings on a `HeaderAuditReport` from our candidate wire header &
/// parameter coding improvements!
fn estimate_wire_savings_bits(r: &HeaderAuditReport, ndim: usize, is_float: bool) -> i64 {
    let mut saved: i64 = 0;

    // 1. Remove 25 legacy research flags per chunk:
    saved += r.chunk_legacy_flags_bits as i64;

    // 2. Compact `shape` + `1`-bit `single_tile` (`sc_shape == shape`):
    saved += (r.chunk_shape_scshape_bits as i64) - (r.shape_compact_hyp_bits as i64);

    // 3. `1`-bit `is_canonical_plan` (`perm == 0..ndim, groups == [ndim]`):
    let cur_plan_per_chunk = (8 * ndim + 4) as i64;
    let noncanon_chunks = r.num_chunks.saturating_sub(r.num_raw_chunks + r.chunks_canonical_plan);
    let new_plan_bits = (r.chunks_canonical_plan as i64)
        + (noncanon_chunks as i64) * (1 + cur_plan_per_chunk);
    saved += (r.chunk_plan_bits as i64) - new_plan_bits;

    // 4. `u8` (`1..=256` B) tile directory when all tiles in chunk fit in `<= 256` B (`8` bits saved/tile - 1 mode bit):
    if r.num_tiles >= 2 && r.dir_tiles_fit_u16 == 0 && r.dir_tiles_u32 == 0 && r.dir_tiles_fit_u8 > 0
    {
        saved += (r.dir_tiles_fit_u8 as i64) * 8 - (r.num_chunks as i64);
    }

    // 5. Conditional `sc_mode` (`0` = LP `1` bit vs `2` bits; `10` = Constant `2` bits vs `3` bits):
    for lossy_i in 0..2 {
        for nd_i in 0..2 {
            let h = &r.sc_mode_hist[lossy_i][nd_i];
            let lp_tiles = h[0] + h[1];
            let const_tiles = h[2];
            let pal_tiles = h[3];
            let all_nd_tiles = h[4];
            let raw_tiles = h[5];
            // Current `sc_mode` + `is_palette` bits (excluding `is_lossy` bit):
            // LP: 2b, Constant: 3b (`11`+`0`), Palette: 3b (`11`+`1`), AllNodata: 2b, Raw: 2b
            let cur_b = lp_tiles * 2 + const_tiles * 3 + pal_tiles * 3 + all_nd_tiles * 2 + raw_tiles * 2;
            // New prefix tree:
            // `0` (1b) = LP; `10` (2b) = Constant;
            // If `!chunk_has_nd`: `110` (3b) = Palette, `111` (3b) = Raw
            // If `chunk_has_nd`: `110` (3b) = AllNodata, `1110` (4b) = Palette, `1111` (4b) = Raw
            let new_b = if nd_i == 0 {
                lp_tiles + const_tiles * 2 + pal_tiles * 3 + raw_tiles * 3
            } else {
                lp_tiles + const_tiles * 2 + all_nd_tiles * 3 + pal_tiles * 4 + raw_tiles * 4
            };
            saved += (cur_b as i64) - (new_b as i64);
        }
    }

    // 6. Gate `has_nodata` off when `chunk.nodata == None`, and gate `has_bg` off on dithered lossy tiles without `preserve_zero`:
    saved += r.dense_chunk_wasted_has_nodata_bits as i64;
    saved += r.lossy_dither_wasted_has_bg_bits as i64;

    // 7. `FloatTransformMeta`: `0` (1b) = TotalOrder + 1b `has_tz` + 1b `has_emin` (`3`b when `tz=0, emin=0` vs `15`/`19`b):
    if is_float {
        for (&(w_bits, kind_id, has_tz, has_emin), &(cnt, spent)) in &r.float_meta_hist {
            if kind_id == 0 {
                let tz_b = if w_bits == 64 { 6 } else if w_bits == 32 { 5 } else { 4 };
                let em_b = if w_bits == 64 { 11 } else if w_bits == 32 { 8 } else if w_bits == 16 { 5 } else { 8 };
                let new_per = 1 + 1 + 1 + if has_tz { tz_b } else { 0 } + if has_emin { em_b } else { 0 };
                // Note `spent` may include 1b `all_nans_canonical` if `has_nan_nodata`:
                let cur_base = (2 + tz_b + em_b) as u64;
                if spent >= cnt * cur_base {
                    let nan_extra = spent - cnt * cur_base;
                    saved += (spent as i64) - ((cnt * (new_per as u64) + nan_extra) as i64);
                }
            }
        }
    }

    // 8. `dither_cond`: gate `dc_is_perslice` off on 1D + move `r_mode` before `eff_w` + `unsigned_subexp(eff_w-2, k=2, w=6)` + adaptive `PIPE` `k_len` & 1-bit `tau == 128`:
    saved += r.dither_1d_wasted_dc_flag_bits as i64;
    saved += r.dither_allzero_wasted_effw_bits as i64;
    for (ew, &cnt) in r.dither_effw_nonzero_hist.iter().enumerate() {
        if cnt > 0 && ew >= 2 {
            let v = (ew - 2) as u64;
            let d = (64 - v.leading_zeros()).min(6);
            let new_b = unsigned_subexp_len(d, 2, 6) as i64;
            saved += (cnt as i64) * (6 - new_b);
        }
    }
    let tau_128 = r.dither_pipe_tau_hist[128];
    let tau_lt = r.dither_pipe_tau_hist[..128].iter().sum::<u64>();
    saved += (tau_128 as i64) * 7 - (tau_lt as i64) * 0; // 1b when 128 (saves 7b), 1+7=8b when <128 (0b change!)

    let mut new_pipe_len_bits = 0u64;
    for (logn, row) in r.dither_pipe_len_depth_by_logn.iter().enumerate() {
        let k_adapt = (logn as u32).saturating_sub(2).clamp(3, 12);
        for (d, &cnt) in row.iter().enumerate() {
            if cnt > 0 {
                new_pipe_len_bits += cnt * (unsigned_subexp_len(d as u32, k_adapt, 28) as u64);
            }
        }
    }
    saved += (r.dither_pipe_len_bits_spent as i64) - (new_pipe_len_bits as i64);

    saved
}

#[derive(Debug, Serialize)]
pub struct HeaderStudyJson {
    pub host: String,
    pub num_datasets: usize,
    pub num_1d_and_audio_datasets: usize,
    pub corpus_framing_summary: Vec<CorpusScaleSummary>,
    pub worst_case_rows: Vec<DatasetOverheadRow>,
    pub one_d_and_audio_rows: Vec<DatasetOverheadRow>,
    pub short_packet_1d_audio_rows: Vec<DatasetOverheadRow>,
    pub ar2_coding_analyses: Vec<Ar2CodingAnalysis>,
    pub mode_and_param_findings: ModeParamFindings,
}

#[derive(Debug, Clone, Serialize)]
pub struct CorpusScaleSummary {
    pub tier: String,
    pub sc_elems: usize,
    pub global_vol_cr: f64,
    pub global_vol_framing_pct: f64,
    pub total_comp_mb: f64,
    pub chunk_hdr_pct: f64,
    pub tile_dir_pct: f64,
    pub sc_hdr_pct: f64,
    pub byte_pad_pct: f64,
    pub total_framing_pct: f64,
    pub est_wire_opt_saved_pct_equal_bytes: f64,
    pub est_wire_opt_saved_pct_global_vol: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModeParamFindings {
    pub sc_mode_lossless_dense_shannon_vs_cur_vs_opt: (f64, f64, f64),
    pub sc_mode_lossless_nodata_shannon_vs_cur_vs_opt: (f64, f64, f64),
    pub sc_mode_lossy_dense_shannon_vs_cur_vs_opt: (f64, f64, f64),
    pub sc_mode_lossy_nodata_shannon_vs_cur_vs_opt: (f64, f64, f64),
    pub float_meta_total_tiles: u64,
    pub float_meta_cur_bits_per_tile: f64,
    pub float_meta_opt_bits_per_tile: f64,
    pub lossless_dk_zero_pct: f64,
    pub lossless_dk_cur_bits: f64,
    pub lossless_dk_opt_1bit_zero_bits: f64,
    pub dither_scalar_dc_zero_pct: f64,
    pub dither_scalar_dc_cur_k4_bits: f64,
    pub dither_scalar_dc_best_k: u32,
    pub dither_scalar_dc_best_k_bits: f64,
    pub dither_scalar_dc_zeroflag_best_bits: f64,
    pub dither_rmode_counts: [u64; 7],
    pub dither_rmode_shannon_vs_cur_vs_opt: (f64, f64, f64),
    pub dither_effw_cur_bits_per_dither_tile: f64,
    pub dither_effw_opt_bits_per_dither_tile: f64,
    pub pipe_tau_eq_128_pct: f64,
    pub pipe_len_cur_bits_per_pipe_tile: f64,
    pub pipe_len_adapt_k_bits_per_pipe_tile: f64,
    pub pipe_len_omit_b2_bits_per_pipe_tile: f64,
}

pub fn run_header_study(
    datasets: &[LoadedDataset],
    host: String,
    json_out: Option<&Path>,
    markdown_out: Option<&Path>,
) {
    let weights = compute_global_volume_weights(datasets);
    let one_d_audio_ds: Vec<&LoadedDataset> =
        datasets.iter().filter(|d| is_1d_or_audio(d)).collect();
    println!(
        "\n=== HEADER & PARAMETER CODING STUDY ({} datasets total, {} 1D/Audio datasets) ===",
        datasets.len(),
        one_d_audio_ds.len()
    );

    let mut corpus_summaries = Vec::new();
    let mut worst_case_rows = Vec::new();
    let mut one_d_rows = Vec::new();
    let mut global_ll_audit = HeaderAuditReport::default();
    let mut global_lossy_audit = HeaderAuditReport::default();
    let mut audio_1d_ll_audit = HeaderAuditReport::default();
    let mut audio_1d_lossy_audit = HeaderAuditReport::default();

    let tiers = [
        StudyTier::Lossless,
        StudyTier::Sigma025,
        StudyTier::VqCrossover,
    ];
    let corpus_scales = [16_384usize, 1_024, 256];

    for &tier in &tiers {
        for &sc in &corpus_scales {
            let mut scale_rep = HeaderAuditReport::default();
            let mut sum_w_frac = 0.0f64;
            let mut sum_w_frame_frac = 0.0f64;
            let mut sum_w_opt_frac = 0.0f64;
            let mut ds_rows = Vec::with_capacity(datasets.len());

            for (i, ds) in datasets.iter().enumerate() {
                let (comp_bytes, rep) = audit_encode_decode(ds, tier, sc)
                    .unwrap_or_else(|| panic!("audit failed on {}", ds.meta.name));
                let tot_b = rep.total_encoded_bits.max(1) as f64;
                let chunk_b = (rep.total_chunk_and_dir_bits() - rep.tile_dir_bits) as f64;
                let dir_b = rep.tile_dir_bits as f64;
                let schdr_b = rep.total_subchunk_hdr_bits() as f64;
                let pad_b = rep.sc_byte_pad_bits as f64;
                let frame_b = rep.total_framing_overhead_bits() as f64;
                let mask_b = rep.sc_mask_and_dict_bits as f64;
                let pay_b = rep.sc_payload_bits as f64;

                let saved_bits =
                    estimate_wire_savings_bits(&rep, ds.arr.shape.len(), ds.arr.dtype.is_float());
                let saved_pct = (saved_bits.max(0) as f64) * 100.0 / tot_b;

                let w = weights[i];
                let raw_b = ds.arr.data.len().max(1) as f64;
                let c_frac = (comp_bytes as f64) / raw_b;
                sum_w_frac += w * c_frac;
                sum_w_frame_frac += w * c_frac * (frame_b / tot_b);
                let opt_bytes = ((rep.total_encoded_bits as i64 - saved_bits).max(80) as f64) / 8.0;
                sum_w_opt_frac += w * (opt_bytes / raw_b);

                let row = DatasetOverheadRow {
                    name: ds.meta.name.clone(),
                    domain: ds.meta.domain.clone(),
                    ndim: ds.arr.shape.len(),
                    dtype: ds.arr.dtype.name().to_string(),
                    tier: tier.label().to_string(),
                    sc_elems: sc,
                    comp_ratio: raw_b / (comp_bytes.max(1) as f64),
                    total_bytes: comp_bytes,
                    num_tiles: rep.num_tiles,
                    chunk_hdr_pct: chunk_b * 100.0 / tot_b,
                    tile_dir_pct: dir_b * 100.0 / tot_b,
                    sc_hdr_pct: schdr_b * 100.0 / tot_b,
                    byte_pad_pct: pad_b * 100.0 / tot_b,
                    total_framing_pct: frame_b * 100.0 / tot_b,
                    mask_dict_pct: mask_b * 100.0 / tot_b,
                    payload_pct: pay_b * 100.0 / tot_b,
                    est_opt_framing_saved_pct_of_file: saved_pct,
                };
                if is_1d_or_audio(ds) {
                    one_d_rows.push(row.clone());
                    if tier == StudyTier::Lossless && sc == 16_384 {
                        audio_1d_ll_audit.merge(&rep);
                    } else if tier != StudyTier::Lossless && sc == 1_024 {
                        audio_1d_lossy_audit.merge(&rep);
                    }
                }
                ds_rows.push(row);
                scale_rep.merge(&rep);
                if tier == StudyTier::Lossless {
                    global_ll_audit.merge(&rep);
                } else {
                    global_lossy_audit.merge(&rep);
                }
            }

            ds_rows.sort_by(|a, b| b.total_framing_pct.total_cmp(&a.total_framing_pct));
            worst_case_rows.extend(ds_rows.iter().take(8).cloned());

            let tot_b = scale_rep.total_encoded_bits.max(1) as f64;
            let chunk_b = (scale_rep.total_chunk_and_dir_bits() - scale_rep.tile_dir_bits) as f64;
            let equal_saved_bits: i64 = ds_rows
                .iter()
                .map(|r| {
                    ((r.est_opt_framing_saved_pct_of_file / 100.0) * ((r.total_bytes * 8) as f64))
                        as i64
                })
                .sum();
            let summary = CorpusScaleSummary {
                tier: tier.label().to_string(),
                sc_elems: sc,
                global_vol_cr: 1.0 / sum_w_frac.max(1e-12),
                global_vol_framing_pct: (sum_w_frame_frac / sum_w_frac.max(1e-12)) * 100.0,
                total_comp_mb: (scale_rep.total_encoded_bits as f64) / 8.0 / 1e6,
                chunk_hdr_pct: chunk_b * 100.0 / tot_b,
                tile_dir_pct: (scale_rep.tile_dir_bits as f64) * 100.0 / tot_b,
                sc_hdr_pct: (scale_rep.total_subchunk_hdr_bits() as f64) * 100.0 / tot_b,
                byte_pad_pct: (scale_rep.sc_byte_pad_bits as f64) * 100.0 / tot_b,
                total_framing_pct: (scale_rep.total_framing_overhead_bits() as f64) * 100.0 / tot_b,
                est_wire_opt_saved_pct_equal_bytes: (equal_saved_bits as f64) * 100.0 / tot_b,
                est_wire_opt_saved_pct_global_vol: ((sum_w_frac - sum_w_opt_frac)
                    / sum_w_frac.max(1e-12))
                    * 100.0,
            };
            println!(
                "  [{:11} sc={:5}] GLOBAL-VOL CR={:6.2}x | Framing={:5.2}% (GLOBAL-VOL {:5.2}%: chunk {:4.2}%, dir {:4.2}%, sc_hdr {:4.2}%, pad {:4.2}%) | Est.Save={:5.2}% GV | Worst={} ({:.1}%)",
                summary.tier,
                sc,
                summary.global_vol_cr,
                summary.total_framing_pct,
                summary.global_vol_framing_pct,
                summary.chunk_hdr_pct,
                summary.tile_dir_pct,
                summary.sc_hdr_pct,
                summary.byte_pad_pct,
                summary.est_wire_opt_saved_pct_global_vol,
                ds_rows[0].name,
                ds_rows[0].total_framing_pct,
            );
            corpus_summaries.push(summary);
        }
    }

    // Extra fine sub-chunk `sc = 64` sweep on all 14 1D/Audio datasets + short packet sweep (`chunk_len ∈ {64, 256, 1024}`)!
    for &tier in &[StudyTier::Lossless, StudyTier::Sigma025, StudyTier::VqCrossover] {
        for ds in &one_d_audio_ds {
            let (comp_bytes, rep) = audit_encode_decode(ds, tier, 64).unwrap();
            let tot_b = rep.total_encoded_bits.max(1) as f64;
            let chunk_b = (rep.total_chunk_and_dir_bits() - rep.tile_dir_bits) as f64;
            let saved_bits =
                estimate_wire_savings_bits(&rep, ds.arr.shape.len(), ds.arr.dtype.is_float());
            one_d_rows.push(DatasetOverheadRow {
                name: ds.meta.name.clone(),
                domain: ds.meta.domain.clone(),
                ndim: ds.arr.shape.len(),
                dtype: ds.arr.dtype.name().to_string(),
                tier: tier.label().to_string(),
                sc_elems: 64,
                comp_ratio: (ds.arr.data.len() as f64) / (comp_bytes.max(1) as f64),
                total_bytes: comp_bytes,
                num_tiles: rep.num_tiles,
                chunk_hdr_pct: chunk_b * 100.0 / tot_b,
                tile_dir_pct: (rep.tile_dir_bits as f64) * 100.0 / tot_b,
                sc_hdr_pct: (rep.total_subchunk_hdr_bits() as f64) * 100.0 / tot_b,
                byte_pad_pct: (rep.sc_byte_pad_bits as f64) * 100.0 / tot_b,
                total_framing_pct: (rep.total_framing_overhead_bits() as f64) * 100.0 / tot_b,
                mask_dict_pct: (rep.sc_mask_and_dict_bits as f64) * 100.0 / tot_b,
                payload_pct: (rep.sc_payload_bits as f64) * 100.0 / tot_b,
                est_opt_framing_saved_pct_of_file: (saved_bits.max(0) as f64) * 100.0 / tot_b,
            });
        }
    }

    let mut short_packet_rows = Vec::new();
    for &pkt_len in &[64usize, 256, 1_024] {
        for &tier in &[StudyTier::Lossless, StudyTier::VqCrossover] {
            for ds in &one_d_audio_ds {
                let rep = audit_short_packets_1d_audio(ds, tier, pkt_len, 32);
                let tot_b = rep.total_encoded_bits.max(1) as f64;
                let chunk_b = (rep.total_chunk_and_dir_bits() - rep.tile_dir_bits) as f64;
                let saved_bits =
                    estimate_wire_savings_bits(&rep, ds.arr.shape.len(), ds.arr.dtype.is_float());
                short_packet_rows.push(DatasetOverheadRow {
                    name: ds.meta.name.clone(),
                    domain: ds.meta.domain.clone(),
                    ndim: ds.arr.shape.len(),
                    dtype: ds.arr.dtype.name().to_string(),
                    tier: tier.label().to_string(),
                    sc_elems: pkt_len,
                    comp_ratio: (rep.total_raw_data_bits as f64) / tot_b,
                    total_bytes: (rep.total_encoded_bits / 8) as usize,
                    num_tiles: rep.num_tiles,
                    chunk_hdr_pct: chunk_b * 100.0 / tot_b,
                    tile_dir_pct: (rep.tile_dir_bits as f64) * 100.0 / tot_b,
                    sc_hdr_pct: (rep.total_subchunk_hdr_bits() as f64) * 100.0 / tot_b,
                    byte_pad_pct: (rep.sc_byte_pad_bits as f64) * 100.0 / tot_b,
                    total_framing_pct: (rep.total_framing_overhead_bits() as f64) * 100.0 / tot_b,
                    mask_dict_pct: (rep.sc_mask_and_dict_bits as f64) * 100.0 / tot_b,
                    payload_pct: (rep.sc_payload_bits as f64) * 100.0 / tot_b,
                    est_opt_framing_saved_pct_of_file: (saved_bits.max(0) as f64) * 100.0 / tot_b,
                });
            }
        }
    }

    // Analyze empirical mode & parameter distributions across the combined multi-scale audit!
    let mut all_audit = global_ll_audit.clone();
    all_audit.merge(&global_lossy_audit);

    let ar2_analyses = vec![
        analyze_ar2_map(
            "Lossless Undiff+Delta AR(2) (all 77 arrays)",
            &global_ll_audit.lossless_ar2_undiff_delta,
            3,
            6,
            3,
            5,
        ),
        analyze_ar2_map(
            "Lossless Undiff NoDelta AR(2) (all 77 arrays)",
            &global_ll_audit.lossless_ar2_undiff_nodelta,
            3,
            6,
            3,
            5,
        ),
        analyze_ar2_map(
            "Lossless Body AR(2) (already-differentiated, 2D-5D)",
            &global_ll_audit.lossless_ar2_body,
            3,
            6,
            3,
            5,
        ),
        analyze_ar2_map(
            "Lossless 1D & Bioacoustics/Audio Undiff+Delta AR(2)",
            &audio_1d_ll_audit.lossless_ar2_undiff_delta,
            3,
            6,
            3,
            5,
        ),
        analyze_ar2_map(
            "Lossy dither_cond Q4 AR(2) (all 77 arrays)",
            &global_lossy_audit.dither_ar2_pairs,
            2,
            7,
            2,
            6,
        ),
        analyze_ar2_map(
            "Lossy 1D & Bioacoustics/Audio dither_cond Q4 AR(2)",
            &audio_1d_lossy_audit.dither_ar2_pairs,
            2,
            7,
            2,
            6,
        ),
    ];

    let findings = compute_mode_param_findings(&all_audit);
    print_findings_summary(&ar2_analyses, &findings);

    let report = HeaderStudyJson {
        host,
        num_datasets: datasets.len(),
        num_1d_and_audio_datasets: one_d_audio_ds.len(),
        corpus_framing_summary: corpus_summaries,
        worst_case_rows,
        one_d_and_audio_rows: one_d_rows,
        short_packet_1d_audio_rows: short_packet_rows,
        ar2_coding_analyses: ar2_analyses,
        mode_and_param_findings: findings,
    };

    if let Some(jp) = json_out {
        fs::write(jp, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
        println!("Wrote header study JSON to {}", jp.display());
    }
    if let Some(mp) = markdown_out {
        let md = render_markdown(&report);
        fs::write(mp, md).unwrap();
        println!("Wrote header study Markdown to {}", mp.display());
    }
}

fn eval_sc_mode_bucket(h: &[u64; 6], chunk_has_nd: bool, lossy_chunk: bool) -> (f64, f64, f64) {
    // Collapse LP_lossless + LP_lossy into LP (`is_lossy` bit on lossy chunks is separate when lossless fallback is possible, or count exact!)
    let sym_counts = [h[0] + h[1], h[2], h[3], h[4], h[5]]; // LP, Constant, Palette, AllNodata, Raw
    let tot: u64 = sym_counts.iter().sum();
    if tot == 0 {
        return (0.0, 0.0, 0.0);
    }
    let (sh, _huff, _) = shannon_and_huffman(&sym_counts);
    let cur = (sym_counts[0] * 2
        + sym_counts[1] * (if lossy_chunk { 3 } else { 3 })
        + sym_counts[2] * 3
        + sym_counts[3] * 2
        + sym_counts[4] * 2) as f64
        / (tot as f64);
    let opt = if !chunk_has_nd {
        (sym_counts[0] + sym_counts[1] * 2 + sym_counts[2] * 3 + sym_counts[4] * 3) as f64
            / (tot as f64)
    } else {
        (sym_counts[0]
            + sym_counts[1] * 2
            + sym_counts[3] * 3
            + sym_counts[2] * 4
            + sym_counts[4] * 4) as f64
            / (tot as f64)
    };
    (sh, cur, opt)
}

fn compute_mode_param_findings(a: &HeaderAuditReport) -> ModeParamFindings {
    let ll_dense = eval_sc_mode_bucket(&a.sc_mode_hist[0][0], false, false);
    let ll_nd = eval_sc_mode_bucket(&a.sc_mode_hist[0][1], true, false);
    let ls_dense = eval_sc_mode_bucket(&a.sc_mode_hist[1][0], false, true);
    let ls_nd = eval_sc_mode_bucket(&a.sc_mode_hist[1][1], true, true);

    let mut fm_tot = 0u64;
    let mut fm_cur = 0u64;
    let mut fm_opt = 0u64;
    for (&(w_bits, kind_id, has_tz, has_emin), &(cnt, spent)) in &a.float_meta_hist {
        fm_tot += cnt;
        fm_cur += spent;
        if kind_id == 0 {
            let tz_b = if w_bits == 64 { 6 } else if w_bits == 32 { 5 } else { 4 };
            let em_b = if w_bits == 64 { 11 } else if w_bits == 32 { 8 } else if w_bits == 16 { 5 } else { 8 };
            let cur_base = (2 + tz_b + em_b) as u64;
            let nan_extra = spent.saturating_sub(cnt * cur_base);
            let new_per = (3 + if has_tz { tz_b } else { 0 } + if has_emin { em_b } else { 0 }) as u64;
            fm_opt += cnt * new_per + nan_extra;
        } else {
            fm_opt += spent;
        }
    }

    let mut dk_tot = 0u64;
    let mut dk_zero = 0u64;
    let mut dk_cur_bits = 0u64;
    let mut dk_opt_bits = 0u64;
    for (&dk, &(cnt, spent)) in &a.lossless_dk_hist {
        dk_tot += cnt;
        dk_cur_bits += spent;
        if dk == 0 {
            dk_zero += cnt;
            dk_opt_bits += cnt; // 1-bit `changed == 0`
        } else {
            let v = if dk > 0 { dk - 1 } else { dk };
            let b = 1 + signed_subexp_len(signed_bit_depth(v).min(6), 1, 6) as u64;
            dk_opt_bits += cnt * b;
        }
    }

    // Scalar DC depth analysis:
    let dc_tot: u64 = a.dither_scalar_dc_depth_hist.iter().sum();
    let dc_zero = a.dither_scalar_dc_depth_hist[0];
    let eval_dc_k = |k: u32, zero_flag: bool| -> u64 {
        let mut s = 0u64;
        for (d, &cnt) in a.dither_scalar_dc_depth_hist.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            if zero_flag {
                if d == 0 {
                    s += cnt;
                } else {
                    s += cnt * (1 + signed_subexp_len(d as u32, k, 64) as u64);
                }
            } else {
                s += cnt * (signed_subexp_len(d as u32, k, 64) as u64);
            }
        }
        s
    };
    let dc_cur = eval_dc_k(4, false);
    let mut best_dc_k = (0u32, u64::MAX);
    let mut best_dc_zf = u64::MAX;
    for k in 0..16 {
        let b = eval_dc_k(k, false);
        if b < best_dc_k.1 {
            best_dc_k = (k, b);
        }
        let bz = eval_dc_k(k, true);
        if bz < best_dc_zf {
            best_dc_zf = bz;
        }
    }

    // Dither `r_mode` (`AllZero`, `SparseMask`, `PIPE`, `DenseSubexp`, `DenseRice`, `PerSliceSubexp`, `PerSliceRice`):
    let rm = a.dither_rmode_hist;
    let rm_tot: u64 = rm.iter().sum();
    let (rm_sh, rm_huff, _) = shannon_and_huffman(&rm);
    // Current `r_mode` + submode bits: AllZero=2, SparseMask=3, PIPE=3, DenseSubexp=3, DenseRice=3, PerSlice=3
    let rm_cur = (rm[0] * 2 + (rm[1] + rm[2] + rm[3] + rm[4] + rm[5] + rm[6]) * 3) as f64
        / (rm_tot.max(1) as f64);

    // `eff_w` bits per dither tile:
    let cur_effw_bits = rm_tot * 6;
    let mut opt_effw_bits = 0u64; // 0 bits on AllZero!
    for (ew, &cnt) in a.dither_effw_nonzero_hist.iter().enumerate() {
        if cnt > 0 && ew >= 2 {
            let v = (ew - 2) as u64;
            let d = (64 - v.leading_zeros()).min(6);
            opt_effw_bits += cnt * (unsigned_subexp_len(d, 2, 6) as u64);
        }
    }

    // PIPE tau & band lengths:
    let pipe_tiles = rm[2].max(1);
    let tau_tot = a.dither_pipe_tau_hist.iter().sum::<u64>().max(1);
    let tau_128_pct = (a.dither_pipe_tau_hist[128] as f64) * 100.0 / (tau_tot as f64);
    let mut adapt_pipe_len_bits = 0u64;
    for (logn, row) in a.dither_pipe_len_depth_by_logn.iter().enumerate() {
        let k_adapt = (logn as u32).saturating_sub(2).clamp(3, 12);
        for (d, &cnt) in row.iter().enumerate() {
            if cnt > 0 {
                adapt_pipe_len_bits += cnt * (unsigned_subexp_len(d as u32, k_adapt, 28) as u64);
            }
        }
    }

    ModeParamFindings {
        sc_mode_lossless_dense_shannon_vs_cur_vs_opt: ll_dense,
        sc_mode_lossless_nodata_shannon_vs_cur_vs_opt: ll_nd,
        sc_mode_lossy_dense_shannon_vs_cur_vs_opt: ls_dense,
        sc_mode_lossy_nodata_shannon_vs_cur_vs_opt: ls_nd,
        float_meta_total_tiles: fm_tot,
        float_meta_cur_bits_per_tile: (fm_cur as f64) / (fm_tot.max(1) as f64),
        float_meta_opt_bits_per_tile: (fm_opt as f64) / (fm_tot.max(1) as f64),
        lossless_dk_zero_pct: (dk_zero as f64) * 100.0 / (dk_tot.max(1) as f64),
        lossless_dk_cur_bits: (dk_cur_bits as f64) / (dk_tot.max(1) as f64),
        lossless_dk_opt_1bit_zero_bits: (dk_opt_bits as f64) / (dk_tot.max(1) as f64),
        dither_scalar_dc_zero_pct: (dc_zero as f64) * 100.0 / (dc_tot.max(1) as f64),
        dither_scalar_dc_cur_k4_bits: (dc_cur as f64) / (dc_tot.max(1) as f64),
        dither_scalar_dc_best_k: best_dc_k.0,
        dither_scalar_dc_best_k_bits: (best_dc_k.1 as f64) / (dc_tot.max(1) as f64),
        dither_scalar_dc_zeroflag_best_bits: (best_dc_zf as f64) / (dc_tot.max(1) as f64),
        dither_rmode_counts: rm,
        dither_rmode_shannon_vs_cur_vs_opt: (rm_sh, rm_cur, rm_huff),
        dither_effw_cur_bits_per_dither_tile: (cur_effw_bits as f64) / (rm_tot.max(1) as f64),
        dither_effw_opt_bits_per_dither_tile: (opt_effw_bits as f64) / (rm_tot.max(1) as f64),
        pipe_tau_eq_128_pct: tau_128_pct,
        pipe_len_cur_bits_per_pipe_tile: (a.dither_pipe_len_bits_spent as f64) / (pipe_tiles as f64),
        pipe_len_adapt_k_bits_per_pipe_tile: (adapt_pipe_len_bits as f64) / (pipe_tiles as f64),
        pipe_len_omit_b2_bits_per_pipe_tile: (adapt_pipe_len_bits as f64) * (2.0 / 3.0)
            / (pipe_tiles as f64),
    }
}

fn print_findings_summary(ar2: &[Ar2CodingAnalysis], f: &ModeParamFindings) {
    println!("\n=== MODE & PARAMETER CODING OPTIMALITY SUMMARY ===");
    println!(
        "  sc_mode (bits/tile, H vs cur -> opt): LL-dense=({:.3}, {:.3} -> {:.3}), LL-nodata=({:.3}, {:.3} -> {:.3}), Lossy-dense=({:.3}, {:.3} -> {:.3}), Lossy-nodata=({:.3}, {:.3} -> {:.3})",
        f.sc_mode_lossless_dense_shannon_vs_cur_vs_opt.0,
        f.sc_mode_lossless_dense_shannon_vs_cur_vs_opt.1,
        f.sc_mode_lossless_dense_shannon_vs_cur_vs_opt.2,
        f.sc_mode_lossless_nodata_shannon_vs_cur_vs_opt.0,
        f.sc_mode_lossless_nodata_shannon_vs_cur_vs_opt.1,
        f.sc_mode_lossless_nodata_shannon_vs_cur_vs_opt.2,
        f.sc_mode_lossy_dense_shannon_vs_cur_vs_opt.0,
        f.sc_mode_lossy_dense_shannon_vs_cur_vs_opt.1,
        f.sc_mode_lossy_dense_shannon_vs_cur_vs_opt.2,
        f.sc_mode_lossy_nodata_shannon_vs_cur_vs_opt.0,
        f.sc_mode_lossy_nodata_shannon_vs_cur_vs_opt.1,
        f.sc_mode_lossy_nodata_shannon_vs_cur_vs_opt.2,
    );
    println!(
        "  FloatTransformMeta ({} tiles): {:.2} -> {:.2} bits/tile",
        f.float_meta_total_tiles, f.float_meta_cur_bits_per_tile, f.float_meta_opt_bits_per_tile
    );
    println!(
        "  Lossless per-slice dk: dk==0 is {:.1}% ({:.2} -> {:.2} bits/step with 1-bit dk==0 flag)",
        f.lossless_dk_zero_pct, f.lossless_dk_cur_bits, f.lossless_dk_opt_1bit_zero_bits
    );
    println!(
        "  Dither scalar_dc: dc==0 is {:.1}% | cur(k=4)={:.2}b, best(k={})={:.2}b, 1b-zero+subexp={:.2}b",
        f.dither_scalar_dc_zero_pct,
        f.dither_scalar_dc_cur_k4_bits,
        f.dither_scalar_dc_best_k,
        f.dither_scalar_dc_best_k_bits,
        f.dither_scalar_dc_zeroflag_best_bits,
    );
    println!(
        "  Dither r_mode {:?}: Shannon={:.3}b, cur={:.3}b, Huffman={:.3}b | eff_w: {:.2}b -> {:.2}b/tile",
        f.dither_rmode_counts,
        f.dither_rmode_shannon_vs_cur_vs_opt.0,
        f.dither_rmode_shannon_vs_cur_vs_opt.1,
        f.dither_rmode_shannon_vs_cur_vs_opt.2,
        f.dither_effw_cur_bits_per_dither_tile,
        f.dither_effw_opt_bits_per_dither_tile,
    );
    println!(
        "  PIPE framing: tau==128 is {:.1}% | 3-band lengths: cur(k=6)={:.2}b -> adapt_k={:.2}b (2-len omit b2: {:.2}b)",
        f.pipe_tau_eq_128_pct,
        f.pipe_len_cur_bits_per_pipe_tile,
        f.pipe_len_adapt_k_bits_per_pipe_tile,
        f.pipe_len_omit_b2_bits_per_pipe_tile,
    );
    for a in ar2 {
        println!(
            "  AR(2) [{}]: N={} (zero {:.1}%, c2==0 {:.1}% of active) | cur={:.2}b, best(k1={},k2={})={:.2}b, +c2==0(k1={},k2={})={:.2}b, cent16={:.2}b, Huff={:.2}b (H={:.2}b) | top={:?}",
            a.label,
            a.total_passes,
            a.zero_pair_pct,
            a.ar1_only_c2_zero_pct_of_active,
            a.current_bits_per_active,
            a.best_subexp_k1_k2.0,
            a.best_subexp_k1_k2.1,
            a.best_subexp_bits_per_active,
            a.best_with_c2_zero_flag_k1_k2.0,
            a.best_with_c2_zero_flag_k1_k2.1,
            a.best_with_c2_zero_flag_bits_per_active,
            a.centered_c1_sub16_best_bits_per_active,
            a.joint_huffman_bits_per_active,
            a.joint_shannon_bits_per_active,
            a.top_pairs.iter().take(4).collect::<Vec<_>>(),
        );
    }
}

fn render_markdown(r: &HeaderStudyJson) -> String {
    let mut md = String::new();
    let _ = writeln!(
        md,
        "# Chunk & Sub-Chunk Header Space and Mode/Parameter Coding Study (`77` Arrays + Bioacoustics PAM)\n"
    );
    let _ = writeln!(md, "- **Host:** `{}`", r.host);
    let _ = writeln!(
        md,
        "- **Corpus:** `{}` arrays across `13` global scientific volume strata (`{}` 1D & bioacoustics/audio waveforms).\n",
        r.num_datasets, r.num_1d_and_audio_datasets
    );

    let _ = writeln!(
        md,
        "## 1. Corpus-Wide Framing Overhead Across Scales (`sc = 16,384`, `1,024`, `256`)\n"
    );
    let _ = writeln!(
        md,
        "| Tier | `sc` | `GLOBAL-VOL` CR | Framing (`GLOBAL-VOL`) | Chunk Hdr | Tile Dir | Sub-Chunk Hdr | Byte Pad | Est. Wire Savings (`GLOBAL-VOL`) |"
    );
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for s in &r.corpus_framing_summary {
        let _ = writeln!(
            md,
            "| `{}` | `{}` | `{:.2}x` | `{:.2}%` | `{:.2}%` | `{:.2}%` | `{:.2}%` | `{:.2}%` | **`-{:.2}%`** |",
            s.tier,
            s.sc_elems,
            s.global_vol_cr,
            s.global_vol_framing_pct,
            s.chunk_hdr_pct,
            s.tile_dir_pct,
            s.sc_hdr_pct,
            s.byte_pad_pct,
            s.est_wire_opt_saved_pct_global_vol,
        );
    }

    let _ = writeln!(
        md,
        "\n## 2. All 14 `1D` & Bioacoustics/Audio Waveforms (`sc = 16,384`, `1,024`, `256`, `64`)\n"
    );
    let _ = writeln!(
        md,
        "| Dataset | Tier | `sc` | CR | Bytes | Tiles | Chunk% | Dir% | SC-Hdr% | Pad% | **Total Framing%** | Payload% | Est.Save% |"
    );
    let _ = writeln!(
        md,
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    );
    for row in &r.one_d_and_audio_rows {
        if matches!(row.sc_elems, 16_384 | 256 | 64) && row.tier != "+-0.25sigma" {
            let _ = writeln!(
                md,
                "| `{}` | `{}` | `{}` | `{:.2}x` | `{}` | `{}` | `{:.2}%` | `{:.2}%` | `{:.2}%` | `{:.2}%` | **`{:.2}%`** | `{:.2}%` | `-{:.2}%` |",
                row.name,
                row.tier,
                row.sc_elems,
                row.comp_ratio,
                row.total_bytes,
                row.num_tiles,
                row.chunk_hdr_pct,
                row.tile_dir_pct,
                row.sc_hdr_pct,
                row.byte_pad_pct,
                row.total_framing_pct,
                row.payload_pct,
                row.est_opt_framing_saved_pct_of_file,
            );
        }
    }

    let _ = writeln!(
        md,
        "\n## 3. Short Streaming / Microcontroller 1D & Audio Packets (`chunk_len = sc = 64, 256, 1,024`)\n"
    );
    let _ = writeln!(
        md,
        "| Dataset | Tier | `pkt_elems` | CR | Chunk% | SC-Hdr% | Pad% | **Total Framing%** | Est.Save% |"
    );
    let _ = writeln!(md, "|---|---|---:|---:|---:|---:|---:|---:|---:|");
    for row in &r.short_packet_1d_audio_rows {
        if row.sc_elems == 64 || row.sc_elems == 256 {
            let _ = writeln!(
                md,
                "| `{}` | `{}` | `{}` | `{:.2}x` | `{:.2}%` | `{:.2}%` | `{:.2}%` | **`{:.2}%`** | `-{:.2}%` |",
                row.name,
                row.tier,
                row.sc_elems,
                row.comp_ratio,
                row.chunk_hdr_pct,
                row.sc_hdr_pct,
                row.byte_pad_pct,
                row.total_framing_pct,
                row.est_opt_framing_saved_pct_of_file,
            );
        }
    }

    let _ = writeln!(md, "\n## 4. Worst-Case Relative Header Space Across All 77 Datasets\n");
    let _ = writeln!(
        md,
        "| Dataset | Dim/Type | Tier | `sc` | CR | Chunk% | Dir% | SC-Hdr% | Pad% | **Total Framing%** | Est.Save% |"
    );
    let _ = writeln!(md, "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for row in &r.worst_case_rows {
        let _ = writeln!(
            md,
            "| `{}` | `{}D {}` | `{}` | `{}` | `{:.2}x` | `{:.2}%` | `{:.2}%` | `{:.2}%` | `{:.2}%` | **`{:.2}%`** | `-{:.2}%` |",
            row.name,
            row.ndim,
            row.dtype,
            row.tier,
            row.sc_elems,
            row.comp_ratio,
            row.chunk_hdr_pct,
            row.tile_dir_pct,
            row.sc_hdr_pct,
            row.byte_pad_pct,
            row.total_framing_pct,
            row.est_opt_framing_saved_pct_of_file,
        );
    }

    let _ = writeln!(md, "\n## 5. `AR(2)` Predictor Coefficient `(c1, c2)` Coding Optimality\n");
    let _ = writeln!(
        md,
        "| Regime | Passes | `(0,0)%` | `c2==0%` | Current `b/act` | Best `(k1,k2)` | `+ 1b c2==0` | Joint Huffman | Joint Shannon `H` |"
    );
    let _ = writeln!(md, "|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for a in &r.ar2_coding_analyses {
        let _ = writeln!(
            md,
            "| {} | `{}` | `{:.1}%` | `{:.1}%` | `{:.2}b` | `{:.2}b` `({},{})` | `{:.2}b` `({},{})` | `{:.2}b` | `{:.2}b` |",
            a.label,
            a.total_passes,
            a.zero_pair_pct,
            a.ar1_only_c2_zero_pct_of_active,
            a.current_bits_per_active,
            a.best_subexp_bits_per_active,
            a.best_subexp_k1_k2.0,
            a.best_subexp_k1_k2.1,
            a.best_with_c2_zero_flag_bits_per_active,
            a.best_with_c2_zero_flag_k1_k2.0,
            a.best_with_c2_zero_flag_k1_k2.1,
            a.joint_huffman_bits_per_active,
            a.joint_shannon_bits_per_active,
        );
    }

    md
}
