//! Track A Closure Study for `LPCodecD`:
//! 1. Multi-scale (`16,384`, `2,048`, `512`-element tiles) evaluation across all 30 companion `sigma/`
//!    datasets comparing `FlatChunk`, `SubchunkUniform`, `CurrentLPCodecD` (per-subchunk `PerSlice` +
//!    `Microblock64`), and unified **Chunk-Global `Q4` Step Maps (`ChunkStepMap`: `Broadcast` / `ExactSlice`
//!    / `SmoothM8` / `SmoothM16` $C^0$ tent-interpolated log-step knots)**.
//! 2. Sub-chunk boundary quantization-RMS jump (`Quant RMS Jump`), gradient seam ratio (`Seam BGER`),
//!    `AC₁`, and 10-generation arbitrary-shape re-tiling (`G = 1..10`) on heteroscedastic `sigma_map` arrays.
//! 3. FPU-free piecewise-dyadic read-plus-shot-noise companding (`PiecewiseDyadicCompand`) vs. current
//!    raw `shot_words` (`LOSSY_KIND_FLOAT_SHOT_COMPAND`), `FlatReadFloor`, and `PureRel`.
//! 4. Sparse ROI / bit-plane escape refinement (`Escape-ExplicitTier` vs. `Escape-ShiftedCoset` vs.
//!    `Outlier-PtWords` vs. `TileMin`) across `f_fine in 0.1%..50%` and on top of `ChunkStepMap` across
//!    all 30 real `sigma/` arrays.
//! 5. Unclipped boundary dither stencil verification when widening via `decode_array_as` (`u8 -> f32`,
//!    `int4 -> bf16`).

use crate::{LoadedDataset, compute_global_volume_weights};
use lpcodec_lab::bitstream::{BitReader, BitWriter};
use lpcodec_lab::cast::DecodeOutputSpec;
use lpcodec_lab::dither::{
    DitherElemScale, DitherMode, decode_dither_cond_payload, decode_dither_cond_payload_elem_scale,
    derive_chunk_key, dither_dyadic_odd, dither_int_mulhi64, dither_u64_at,
    encode_dither_cond_payload, encode_dither_cond_payload_elem_scale, fill_subchunk_global_r64,
    float_abs_dither_recon, int_dither_recon, quantize_int_odd_step, select_float_dither_scale,
};
use lpcodec_lab::dtype::{
    Dtype, NodataValue, int_raw_to_signed, pack_int_elements, pack_raw_elements,
    raw_float_is_finite, raw_float_to_f64, unpack_raw_elements,
};
use lpcodec_lab::float_map::canonical_nan_bits;
use lpcodec_lab::mask::{MaskCoding, decode_mask, encode_mask};
use lpcodec_lab::nd::{
    Effort, EncodeConfig, compute_subchunk_shape, compute_subchunk_shape_corr_aware, decode_array,
    decode_array_as, encode_array, encode_array_noise_sigma_map_with_policy,
    reencode_preserving_dither,
};
use lpcodec_lab::order::{DimPlan, OrderStrategy, compute_strides};
use lpcodec_lab::quant::{InvalidMapEntryPolicy, Tolerance, float_abs_elem_within_bound};
use lpcodec_lab::step_map::{ChunkLossySpec, resolve_chunk_lossy_spec};
use lpcodec_lab::subexp::{read_unsigned_subexp, write_unsigned_subexp};
use serde::Serialize;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::Instant;

// =========================================================================
// Unified Chunk-Global `Q4` (`1/16`-Octave) Step Map Prototype (`ChunkStepMap`)
// =========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum AxisKnotMode {
    /// Constant along this axis (`knot_dim = 1`, `0` interpolation cost).
    Broadcast = 0,
    /// Exact per-slice (`knot_dim = shape[d]`, e.g. spectral bands, Matryoshka dims, ASIC panels).
    ExactSlice = 1,
    /// $C^0$ tent-interpolated knot every `8` samples (`knot_dim = (shape[d] - 1) / 8 + 2`).
    SmoothM8 = 2,
    /// $C^0$ tent-interpolated knot every `16` samples (`knot_dim = (shape[d] - 1) / 16 + 2`).
    SmoothM16 = 3,
}

impl AxisKnotMode {
    fn from_u64(v: u64) -> Option<Self> {
        match v {
            0 => Some(Self::Broadcast),
            1 => Some(Self::ExactSlice),
            2 => Some(Self::SmoothM8),
            3 => Some(Self::SmoothM16),
            _ => None,
        }
    }

    fn knot_len(self, dim_len: usize) -> usize {
        match self {
            Self::Broadcast => 1,
            Self::ExactSlice => dim_len.max(1),
            Self::SmoothM8 => {
                if dim_len <= 1 {
                    1
                } else {
                    (dim_len - 1) / 8 + 2
                }
            }
            Self::SmoothM16 => {
                if dim_len <= 1 {
                    1
                } else {
                    (dim_len - 1) / 16 + 2
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
struct ChunkStepMap {
    axis_modes: Vec<AxisKnotMode>,
    knot_shape: Vec<usize>,
    knot_strides: Vec<usize>,
    knots: Vec<u8>,
    /// Float: `(base_sbits, b_bits)`; Int: `(base_half, 0)`.
    base_param: u64,
    b_bits: u32,
}

impl ChunkStepMap {
    /// Pure-integer evaluation of $\hat{L}(\mathbf{g}) = \lfloor \sum_{\mathbf{v}} w_{\mathbf{v}} L_{\mathbf{K}+\mathbf{v}} / \prod M_d \rfloor$.
    #[inline]
    fn eval_level_at(&self, g_coord: &[usize]) -> u8 {
        let ndim = self.axis_modes.len();
        let mut active_frac: [(usize, u32, u32); 8] = [(0, 0, 0); 8];
        let mut n_interp = 0usize;
        let mut base_knot_idx = 0usize;
        let mut total_shift = 0u32;

        for d in 0..ndim {
            let gd = g_coord[d];
            let kd = match self.axis_modes[d] {
                AxisKnotMode::Broadcast => 0,
                AxisKnotMode::ExactSlice => gd.min(self.knot_shape[d] - 1),
                AxisKnotMode::SmoothM8 => {
                    if self.knot_shape[d] <= 1 {
                        0
                    } else {
                        let k = (gd >> 3).min(self.knot_shape[d] - 2);
                        let f = if (gd >> 3) >= self.knot_shape[d] - 1 {
                            8
                        } else {
                            (gd & 7) as u32
                        };
                        if n_interp < 8 {
                            active_frac[n_interp] = (self.knot_strides[d], 8 - f, f);
                            n_interp += 1;
                            total_shift += 3;
                        }
                        k
                    }
                }
                AxisKnotMode::SmoothM16 => {
                    if self.knot_shape[d] <= 1 {
                        0
                    } else {
                        let k = (gd >> 4).min(self.knot_shape[d] - 2);
                        let f = if (gd >> 4) >= self.knot_shape[d] - 1 {
                            16
                        } else {
                            (gd & 15) as u32
                        };
                        if n_interp < 8 {
                            active_frac[n_interp] = (self.knot_strides[d], 16 - f, f);
                            n_interp += 1;
                            total_shift += 4;
                        }
                        k
                    }
                }
            };
            base_knot_idx += kd * self.knot_strides[d];
        }

        if n_interp == 0 {
            return self.knots[base_knot_idx];
        }

        let mut acc = 0u64;
        let combos = 1usize << n_interp;
        for mask in 0..combos {
            let mut idx = base_knot_idx;
            let mut w = 1u64;
            for a in 0..n_interp {
                let (st, w0, w1) = active_frac[a];
                if ((mask >> a) & 1) == 0 {
                    w *= w0 as u64;
                } else {
                    idx += st;
                    w *= w1 as u64;
                }
            }
            acc += w * (self.knots[idx] as u64);
        }
        (acc >> total_shift) as u8
    }

    fn serialize(&self, dtype: Dtype) -> Vec<u8> {
        let mut w = BitWriter::new();
        for &am in &self.axis_modes {
            w.write_bits(am as u64, 2);
        }
        if dtype.is_float() {
            w.write_bits(self.base_param, dtype.bit_width());
            w.write_bits((self.b_bits - 1) as u64, 4);
        } else {
            write_unsigned_subexp(&mut w, self.base_param.saturating_sub(1), 2, 48);
        }
        // Compress the `U8` knot grid losslessly with `LPCodecD`!
        let mut kcfg = EncodeConfig::lpcodecd_default();
        kcfg.effort = Effort::Fast;
        let squeezed_shape: Vec<usize> = self
            .knot_shape
            .iter()
            .copied()
            .filter(|&d| d > 1)
            .collect();
        let enc_shape = if squeezed_shape.is_empty() {
            vec![1usize]
        } else {
            squeezed_shape
        };
        let (knot_pkt, _) = encode_array(&self.knots, Dtype::U8, &enc_shape, &kcfg)
            .expect("knot U8 lossless encode failed");
        write_unsigned_subexp(&mut w, knot_pkt.len() as u64, 6, 28);
        let mut bytes = w.finish();
        bytes.extend_from_slice(&knot_pkt);
        bytes
    }

    fn deserialize(bytes: &[u8], dtype: Dtype, chunk_shape: &[usize]) -> Result<(Self, usize), String> {
        let mut r = BitReader::new(bytes);
        let ndim = chunk_shape.len();
        let mut axis_modes = Vec::with_capacity(ndim);
        let mut knot_shape = Vec::with_capacity(ndim);
        for &dl in chunk_shape {
            let am = AxisKnotMode::from_u64(r.read_bits(2).map_err(|e| format!("{e:?}"))?)
                .ok_or("bad axis mode")?;
            axis_modes.push(am);
            knot_shape.push(am.knot_len(dl));
        }
        let (base_param, b_bits) = if dtype.is_float() {
            let bp = r
                .read_bits(dtype.bit_width())
                .map_err(|e| format!("{e:?}"))?;
            let bb = (r.read_bits(4).map_err(|e| format!("{e:?}"))? as u32) + 1;
            (bp, bb)
        } else {
            let bh = read_unsigned_subexp(&mut r, 2, 48).map_err(|e| format!("{e:?}"))? + 1;
            (bh, 0)
        };
        let pkt_len = read_unsigned_subexp(&mut r, 6, 28).map_err(|e| format!("{e:?}"))? as usize;
        let hdr_off = r.align_zero_padded().map_err(|e| format!("{e:?}"))?;
        if hdr_off + pkt_len > bytes.len() {
            return Err("truncated knot packet".into());
        }
        let total_knots: usize = knot_shape.iter().product();
        let dec = decode_array(&bytes[hdr_off..hdr_off + pkt_len], total_knots)
            .map_err(|e| format!("{e:?}"))?;
        if dec.data.len() != total_knots {
            return Err("knot count mismatch".into());
        }
        let knot_strides = compute_strides(&knot_shape);
        Ok((
            Self {
                axis_modes,
                knot_shape,
                knot_strides,
                knots: dec.data,
                base_param,
                b_bits,
            },
            hdr_off + pkt_len,
        ))
    }
}

#[inline]
fn float_q4_sbits(dtype: Dtype, base_sbits: u64, level: u8) -> u64 {
    let m = dtype.mantissa_bits();
    let exp_mask = (1u64 << dtype.exp_bits()) - 1;
    let max_normal = ((exp_mask - 2) << m) | ((1u64 << m) - 1);
    (base_sbits + ((level as u64) << (m - 4))).min(max_normal)
}

#[inline]
fn float_q4_step_f64(dtype: Dtype, base_sbits: u64, b_bits: u32, level: u8) -> f64 {
    let sbits = float_q4_sbits(dtype, base_sbits, level);
    raw_float_to_f64(dtype, sbits) * ((1u64 << (b_bits + 1)) as f64)
}

#[inline]
fn int_q4_step(dtype: Dtype, base_half: u64, level: u8) -> u64 {
    if level == 0 {
        return 1;
    }
    let u = (level - 1) as u32;
    let k = u >> 4;
    let r = (u & 15) as u128;
    let max_h = (dtype.width_mask() / 2).max(1) as u128;
    let h = if k >= 64 {
        max_h
    } else {
        (((base_half as u128) * (16 + r)) << k >> 4).min(max_h)
    } as u64;
    if h == 0 {
        1
    } else {
        (2 * h + 1).min(dtype.width_mask())
    }
}

/// Broadcast `sigma_map` at `max_error_i = tol_sigma * sigma_i` across `chunk_shape`.
fn expand_max_error_map(ds: &LoadedDataset, tol_sigma: f64) -> Vec<f64> {
    let shape = &ds.arr.shape;
    let n: usize = shape.iter().product();
    let Some(map) = ds.sigma_map.as_ref() else {
        let sig = ds
            .meta
            .standard_error
            .as_ref()
            .and_then(|s| s.sigma_scalar)
            .unwrap_or(0.0);
        return vec![tol_sigma * sig; n];
    };
    let ndim = shape.len();
    let m_ndim = map.shape.len();
    let offset = ndim - m_ndim;
    let m_strides = compute_strides(&map.shape);
    let mut out = vec![0.0f64; n];
    let mut coord = vec![0usize; ndim];
    for idx in 0..n {
        let mut m_idx = 0usize;
        for ma in 0..m_ndim {
            let da = offset + ma;
            let c = if map.shape[ma] == 1 { 0 } else { coord[da] };
            m_idx += c * m_strides[ma];
        }
        let s = map.values[m_idx];
        out[idx] = if s.is_finite() && s > 0.0 {
            tol_sigma * s
        } else {
            0.0
        };
        for d in (0..ndim).rev() {
            coord[d] += 1;
            if coord[d] < shape[d] {
                break;
            }
            coord[d] = 0;
        }
    }
    out
}

/// Build an FPU-free convex-bounded `ChunkStepMap` from `(shape, sigma_shape, max_err_full, valid_full)`.
fn build_chunk_step_map(
    dtype: Dtype,
    shape: &[usize],
    sigma_shape: &[usize],
    max_err_full: &[f64],
    raw_full: &[u64],
    valid_full: &[bool],
    prefer_m16: bool,
) -> Option<ChunkStepMap> {
    let ndim = shape.len();
    let n = max_err_full.len();
    let m_ndim = sigma_shape.len();
    let offset = ndim.saturating_sub(m_ndim);

    // Choose per-axis knot mode from `sigma_shape` & `shape`:
    let mut axis_modes = Vec::with_capacity(ndim);
    for d in 0..ndim {
        let m_len = if d < offset {
            1
        } else {
            sigma_shape[d - offset]
        };
        if m_len <= 1 || shape[d] <= 1 {
            axis_modes.push(AxisKnotMode::Broadcast);
        } else if shape[d] <= 8
            || (ndim >= 3 && d <= 1 && shape[d] <= 32 && shape.iter().skip(d + 1).product::<usize>() >= 4096)
            || sigma_shape.iter().filter(|&&x| x > 1).count() == 1 && shape[d] <= 256
        {
            axis_modes.push(AxisKnotMode::ExactSlice);
        } else if prefer_m16 && shape[d] >= 64 {
            axis_modes.push(AxisKnotMode::SmoothM16);
        } else {
            axis_modes.push(AxisKnotMode::SmoothM8);
        }
    }

    // Gather positive finite errors over valid finite pixels (using `p005` base anchor so isolated
    // single-pixel QA spikes route cleanly through `pt_words` instead of dragging down the base octave):
    let mut pos_errs: Vec<f64> = (0..n)
        .filter_map(|i| {
            if valid_full[i]
                && (!dtype.is_float() || raw_float_is_finite(dtype, raw_full[i]))
                && max_err_full[i].is_finite()
                && max_err_full[i] > 0.0
            {
                Some(max_err_full[i])
            } else {
                None
            }
        })
        .collect();
    if pos_errs.is_empty() {
        return None;
    }
    pos_errs.sort_by(|a, b| a.total_cmp(b));
    let base_e = pos_errs[pos_errs.len() / 500].max(pos_errs[0]);

    let (base_param, b_bits) = if dtype.is_float() {
        let (sbits, bb, _) = select_float_dither_scale(dtype, base_e)?;
        (sbits, bb)
    } else {
        let has_sub1 = (0..n).any(|i| valid_full[i] && max_err_full[i] < 1.0);
        let bh = if has_sub1 {
            (base_e.floor() as u64).max(1)
        } else {
            (base_e.floor() as u64).max(1)
        };
        if pos_errs.last().copied().unwrap_or(0.0) < 1.0 {
            return None;
        }
        (bh, 0)
    };

    // Compute per-element ceiling level `s_ceil[i] in 0..=255`:
    let knot_shape: Vec<usize> = (0..ndim)
        .map(|d| axis_modes[d].knot_len(shape[d]))
        .collect();
    let knot_strides = compute_strides(&knot_shape);
    let total_knots: usize = knot_shape.iter().product();
    let mut knot_min = vec![255u8; total_knots];
    let mut knot_touched = vec![false; total_knots];

    let mut active_axes = Vec::new();
    for d in 0..ndim {
        if matches!(axis_modes[d], AxisKnotMode::SmoothM8 | AxisKnotMode::SmoothM16)
            && knot_shape[d] > 1
        {
            active_axes.push(d);
        }
    }
    let combos = 1usize << active_axes.len();

    let mut coord = vec![0usize; ndim];
    for idx in 0..n {
        if valid_full[idx] && (!dtype.is_float() || raw_float_is_finite(dtype, raw_full[idx])) {
            let ei = max_err_full[idx];
            // Isolated `ei <= 0` pixels (`sigma == 0`) are preserved losslessly via `pt_words`
            // on float maps (or `L = 0` on int maps) so a single zero-sigma pixel does not force
            // a `15^d` spatial tent neighborhood to lossless!
            if ei.is_finite() && (ei > 0.0 || !dtype.is_float()) {
                let s_ceil = if dtype.is_float() {
                    if ei < float_q4_step_f64(dtype, base_param, b_bits, 0) * 0.5 {
                        0u8
                    } else {
                        let mut lo = 0u8;
                        let mut hi = 255u8;
                        while lo < hi {
                            let mid = lo + (hi - lo).div_ceil(2);
                            if float_q4_step_f64(dtype, base_param, b_bits, mid) <= 2.0 * ei {
                                lo = mid;
                            } else {
                                hi = mid - 1;
                            }
                        }
                        lo
                    }
                } else if ei < 1.0 {
                    0u8
                } else {
                    let mut lo = 0u8;
                    let mut hi = 255u8;
                    while lo < hi {
                        let mid = lo + (hi - lo).div_ceil(2);
                        let st = int_q4_step(dtype, base_param, mid);
                        if ((st - 1) / 2) as f64 <= ei {
                            lo = mid;
                        } else {
                            hi = mid - 1;
                        }
                    }
                    lo
                };

                // Update every knot vertex whose tent basis function `phi_K(coord) > 0`:
                let mut base_k = 0usize;
                let mut span_strides = [0usize; 8];
                let mut n_sp = 0usize;
                for d in 0..ndim {
                    let gd = coord[d];
                    match axis_modes[d] {
                        AxisKnotMode::Broadcast => {}
                        AxisKnotMode::ExactSlice => {
                            base_k += gd.min(knot_shape[d] - 1) * knot_strides[d];
                        }
                        AxisKnotMode::SmoothM8 => {
                            if knot_shape[d] > 1 {
                                let k = (gd >> 3).min(knot_shape[d] - 2);
                                let f = if (gd >> 3) >= knot_shape[d] - 1 {
                                    8
                                } else {
                                    gd & 7
                                };
                                base_k += k * knot_strides[d];
                                if f == 0 {
                                    // `phi_{k+1} == 0`! Only `k` has positive weight!
                                } else if f == 8 {
                                    base_k += knot_strides[d];
                                } else if n_sp < 8 {
                                    span_strides[n_sp] = knot_strides[d];
                                    n_sp += 1;
                                }
                            }
                        }
                        AxisKnotMode::SmoothM16 => {
                            if knot_shape[d] > 1 {
                                let k = (gd >> 4).min(knot_shape[d] - 2);
                                let f = if (gd >> 4) >= knot_shape[d] - 1 {
                                    16
                                } else {
                                    gd & 15
                                };
                                base_k += k * knot_strides[d];
                                if f == 0 {
                                } else if f == 16 {
                                    base_k += knot_strides[d];
                                } else if n_sp < 8 {
                                    span_strides[n_sp] = knot_strides[d];
                                    n_sp += 1;
                                }
                            }
                        }
                    }
                }
                let sub_combos = (1usize << n_sp).min(combos.max(1));
                for mask in 0..sub_combos {
                    let mut k_idx = base_k;
                    for a in 0..n_sp {
                        if ((mask >> a) & 1) != 0 {
                            k_idx += span_strides[a];
                        }
                    }
                    knot_min[k_idx] = knot_min[k_idx].min(s_ceil);
                    knot_touched[k_idx] = true;
                }
            }
        }
        for d in (0..ndim).rev() {
            coord[d] += 1;
            if coord[d] < shape[d] {
                break;
            }
            coord[d] = 0;
        }
    }

    // Fill untouched `nodata` knot regions smoothly from nearest touched knot so mask borders
    // compress cleanly without dummy `255` jumps:
    let mut prev = knot_min
        .iter()
        .zip(knot_touched.iter())
        .find_map(|(&v, &t)| t.then_some(v))?;
    for i in 0..total_knots {
        if knot_touched[i] {
            prev = knot_min[i];
        } else {
            knot_min[i] = prev;
        }
    }

    Some(ChunkStepMap {
        axis_modes,
        knot_shape,
        knot_strides,
        knots: knot_min,
        base_param,
        b_bits,
    })
}

/// Complete standalone encoder/decoder for `ChunkStepMap` + tiled `LPCodecD` sub-chunks,
/// returning `(encoded_bytes, step_map_bytes, decoded_raw, outlier_global_mask, enc_s, dec_s)`.
#[allow(clippy::type_complexity)]
fn run_chunk_step_map_codec(
    raw_full: &[u64],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    sc_shape: &[usize],
    chunk_key: [u32; 4],
    step_map: &ChunkStepMap,
    max_err_opt: Option<&[f64]>,
    forced_outlier_mask: Option<&[bool]>,
) -> (Vec<u8>, usize, Vec<u64>, Vec<bool>, f64, f64) {
    let t_enc0 = Instant::now();
    let ndim = shape.len();
    let n = raw_full.len();
    let full_strides = compute_strides(shape);

    let grid_shape: Vec<usize> = (0..ndim)
        .map(|d| shape[d].div_ceil(sc_shape[d].max(1)))
        .collect();
    let num_tiles: usize = grid_shape.iter().product();

    let step_map_bytes_vec = step_map.serialize(dtype);
    let step_map_len = step_map_bytes_vec.len();

    let mut chunk_hdr = BitWriter::new();
    chunk_hdr.write_aligned_bytes(b"LPCStepD");
    for word in chunk_key {
        chunk_hdr.write_bits(word as u64, 32);
    }
    for &s in sc_shape {
        chunk_hdr.write_bits(s as u64, 32);
    }
    let mut pkt = chunk_hdr.finish();
    pkt.extend_from_slice(&step_map_bytes_vec);

    let mut tile_pkts: Vec<Vec<u8>> = Vec::with_capacity(num_tiles);
    let mut g_tile = vec![0usize; ndim];
    let mut outlier_global = vec![false; n];

    let m = if dtype.is_float() {
        dtype.mantissa_bits()
    } else {
        0
    };
    let r0 = if dtype.is_float() {
        ((step_map.base_param >> (m - 4)) & 15) as u8
    } else {
        0
    };

    for _ti in 0..num_tiles {
        let mut origin = vec![0usize; ndim];
        let mut cur_sc = vec![0usize; ndim];
        for d in 0..ndim {
            origin[d] = g_tile[d] * sc_shape[d];
            cur_sc[d] = (shape[d] - origin[d]).min(sc_shape[d]);
        }
        let tn: usize = cur_sc.iter().product();
        let r64_tile = fill_subchunk_global_r64(chunk_key, &full_strides, &origin, &cur_sc);

        let mut nodata_valid = vec![true; tn];
        let mut nan_extra = Vec::new();
        let mut q_tile = vec![0i64; tn];
        let mut u_q8_tile = vec![0i64; tn];
        let mut q4_levels = vec![0u8; tn];
        let mut int_steps = vec![1u64; tn];
        let mut d_vec = vec![0i64; tn];
        let mut outlier_mask = vec![false; tn];
        let mut pt_words = Vec::new();

        let mut local_c = vec![0usize; ndim];
        let mut g_coord = vec![0usize; ndim];
        for li in 0..tn {
            let mut gi = 0usize;
            for d in 0..ndim {
                g_coord[d] = origin[d] + local_c[d];
                gi += g_coord[d] * full_strides[d];
            }
            let r_in = raw_full[gi] & dtype.width_mask();
            if nodata.is_nodata_raw(dtype, r_in) {
                nodata_valid[li] = false;
                if dtype.is_float()
                    && matches!(nodata, NodataValue::FloatNaN)
                    && r_in != canonical_nan_bits(dtype)
                {
                    nan_extra.push((li, r_in));
                }
            } else {
                let lv = step_map.eval_level_at(&g_coord);
                q4_levels[li] = lv;
                let force_pt = forced_outlier_mask.is_some_and(|fm| fm[gi]);
                if dtype.is_float() {
                    let elem_e = max_err_opt.map_or(f64::INFINITY, |em| em[gi]);
                    if force_pt
                        || !raw_float_is_finite(dtype, r_in)
                        || !elem_e.is_finite()
                        || elem_e <= 0.0
                    {
                        outlier_mask[li] = true;
                        outlier_global[gi] = true;
                        pt_words.push(r_in);
                    } else {
                        let sbits = float_q4_sbits(dtype, step_map.base_param, lv);
                        let step = float_q4_step_f64(dtype, step_map.base_param, step_map.b_bits, lv);
                        let x = raw_float_to_f64(dtype, r_in);
                        let u_odd = dither_dyadic_odd(r64_tile[li], step_map.b_bits);
                        let two_b = (1u64 << step_map.b_bits) as f64;
                        let qf = (x / step + (u_odd as f64) / (2.0 * two_b)).round();
                        let mut chosen = None;
                        if qf.is_finite() && qf.abs() <= ((1i64 << 44) - 4) as f64 {
                            let q0 = qf as i64;
                            for cq in [q0, q0 - 1, q0 + 1] {
                                let rh = float_abs_dither_recon(
                                    dtype,
                                    cq,
                                    sbits,
                                    step_map.b_bits,
                                    r64_tile[li],
                                );
                                if !nodata.is_nodata_raw(dtype, rh)
                                    && (max_err_opt.is_none()
                                        || float_abs_elem_within_bound(dtype, r_in, rh, elem_e))
                                {
                                    chosen = Some(cq);
                                    break;
                                }
                            }
                        }
                        if let Some(cq) = chosen {
                            q_tile[li] = cq;
                            u_q8_tile[li] = (u_odd * 128) >> step_map.b_bits;
                        } else {
                            outlier_mask[li] = true;
                            outlier_global[gi] = true;
                            pt_words.push(r_in);
                        }
                    }
                } else {
                    let st = int_q4_step(dtype, step_map.base_param, lv);
                    int_steps[li] = st;
                    let elem_e = max_err_opt.map_or(f64::INFINITY, |em| em[gi]);
                    if force_pt || (st > 1 && (!elem_e.is_finite() || elem_e < 1.0)) {
                        outlier_mask[li] = true;
                        outlier_global[gi] = true;
                        pt_words.push(r_in);
                    } else if st <= 1 {
                        q_tile[li] = int_raw_to_signed(dtype, r_in);
                    } else {
                        let d = dither_int_mulhi64(r64_tile[li], st);
                        let qi = quantize_int_odd_step(dtype, r_in, st, d);
                        let rh = int_dither_recon(dtype, qi, st, d);
                        let err_abs = if dtype.is_unsigned_int() {
                            rh.abs_diff(r_in) as f64
                        } else {
                            (int_raw_to_signed(dtype, rh) as i128
                                - int_raw_to_signed(dtype, r_in) as i128)
                                .abs() as f64
                        };
                        if !nodata.is_nodata_raw(dtype, rh)
                            && (max_err_opt.is_none() || err_abs <= elem_e)
                        {
                            q_tile[li] = qi;
                            d_vec[li] = d;
                            u_q8_tile[li] = ((d as i128 * 256) / (st as i128)) as i64;
                        } else {
                            outlier_mask[li] = true;
                            outlier_global[gi] = true;
                            pt_words.push(r_in);
                        }
                    }
                }
            }

            for d in (0..ndim).rev() {
                local_c[d] += 1;
                if local_c[d] < cur_sc[d] {
                    break;
                }
                local_c[d] = 0;
            }
        }

        let num_valid = nodata_valid.iter().filter(|&&v| v).count();
        let mut tw = BitWriter::new();
        if num_valid == 0 && nan_extra.is_empty() {
            tw.write_bit(true); // all_nodata
        } else {
            tw.write_bit(false);
            let has_nd = num_valid < tn;
            tw.write_bit(has_nd);
            if has_nd {
                encode_mask(&mut tw, &nodata_valid, &cur_sc, MaskCoding::Auto);
                if dtype.is_float() && matches!(nodata, NodataValue::FloatNaN) {
                    tw.write_bit(nan_extra.is_empty());
                    if !nan_extra.is_empty() {
                        for i in 0..tn {
                            if !nodata_valid[i] {
                                let w_nan = nan_extra
                                    .iter()
                                    .find_map(|&(idx, bits)| (idx == i).then_some(bits))
                                    .unwrap_or_else(|| canonical_nan_bits(dtype));
                                tw.write_bits(w_nan, dtype.bit_width());
                            }
                        }
                    }
                }
            }
            let has_pt = !pt_words.is_empty();
            tw.write_bit(has_pt);
            if has_pt {
                encode_mask(&mut tw, &outlier_mask, &cur_sc, MaskCoding::Auto);
                for &pt in &pt_words {
                    tw.write_bits(pt, dtype.bit_width());
                }
            }
            let fg_valid: Vec<bool> = (0..tn)
                .map(|i| nodata_valid[i] && !outlier_mask[i])
                .collect();
            let uniform_tile = q4_levels
                .iter()
                .zip(fg_valid.iter())
                .filter_map(|(&lv, &ok)| ok.then_some(lv))
                .all(|lv| {
                    q4_levels
                        .iter()
                        .zip(fg_valid.iter())
                        .find_map(|(&l0, &ok0)| ok0.then_some(l0))
                        == Some(lv)
                });
            tw.write_bit(uniform_tile);
            if uniform_tile {
                encode_dither_cond_payload(&mut tw, &q_tile, &u_q8_tile, &fg_valid, &cur_sc, MaskCoding::Auto);
            } else if dtype.is_float() {
                encode_dither_cond_payload_elem_scale(
                    &mut tw,
                    &q_tile,
                    &u_q8_tile,
                    &fg_valid,
                    &cur_sc,
                    MaskCoding::Auto,
                    Effort::Default,
                    DitherElemScale::FloatQ4 {
                        q4_levels: &q4_levels,
                        r0,
                    },
                );
            } else {
                encode_dither_cond_payload_elem_scale(
                    &mut tw,
                    &q_tile,
                    &u_q8_tile,
                    &fg_valid,
                    &cur_sc,
                    MaskCoding::Auto,
                    Effort::Default,
                    DitherElemScale::IntStep {
                        dtype,
                        steps: &int_steps,
                        d_vec: &d_vec,
                    },
                );
            }
        }
        tile_pkts.push(tw.finish());

        for d in (0..ndim).rev() {
            g_tile[d] += 1;
            if g_tile[d] < grid_shape[d] {
                break;
            }
            g_tile[d] = 0;
        }
    }

    if num_tiles >= 2 {
        for tp in &tile_pkts {
            pkt.extend_from_slice(&(tp.len() as u32).to_le_bytes());
        }
    }
    for tp in &tile_pkts {
        pkt.extend_from_slice(tp);
    }
    let enc_s = t_enc0.elapsed().as_secs_f64();

    // Pure-integer FPU-free decode verification!
    let t_dec0 = Instant::now();
    let dec_raw = decode_chunk_step_map_packet(&pkt, dtype, shape, nodata);
    let dec_s = t_dec0.elapsed().as_secs_f64();

    (pkt, step_map_len, dec_raw, outlier_global, enc_s, dec_s)
}

fn decode_chunk_step_map_packet(
    pkt: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
) -> Vec<u64> {
    let ndim = shape.len();
    let n: usize = shape.iter().product();
    let full_strides = compute_strides(shape);
    let mut r = BitReader::new(pkt);
    let magic = r.read_aligned_bytes(8).expect("magic");
    assert_eq!(magic, b"LPCStepD");
    let mut chunk_key = [0u32; 4];
    for slot in &mut chunk_key {
        *slot = r.read_bits(32).expect("ck") as u32;
    }
    let mut sc_shape = vec![0usize; ndim];
    for s in &mut sc_shape {
        *s = r.read_bits(32).expect("sc") as usize;
    }
    let off0 = r.align_zero_padded().expect("align");
    let (step_map, sm_used) =
        ChunkStepMap::deserialize(&pkt[off0..], dtype, shape).expect("step_map decode");
    let mut pos = off0 + sm_used;

    let grid_shape: Vec<usize> = (0..ndim)
        .map(|d| shape[d].div_ceil(sc_shape[d].max(1)))
        .collect();
    let num_tiles: usize = grid_shape.iter().product();
    let mut tile_lens = vec![0usize; num_tiles];
    if num_tiles >= 2 {
        for tl in &mut tile_lens {
            *tl = u32::from_le_bytes(pkt[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
        }
    } else if num_tiles == 1 {
        tile_lens[0] = pkt.len() - pos;
    }

    let default_nd = match nodata {
        NodataValue::Bits(b) => b & dtype.width_mask(),
        NodataValue::FloatNaN => canonical_nan_bits(dtype),
        NodataValue::None => 0,
    };
    let m = if dtype.is_float() {
        dtype.mantissa_bits()
    } else {
        0
    };
    let r0 = if dtype.is_float() {
        ((step_map.base_param >> (m - 4)) & 15) as u8
    } else {
        0
    };

    let mut out = vec![default_nd; n];
    let mut g_tile = vec![0usize; ndim];
    for ti in 0..num_tiles {
        let tslice = &pkt[pos..pos + tile_lens[ti]];
        pos += tile_lens[ti];
        let mut origin = vec![0usize; ndim];
        let mut cur_sc = vec![0usize; ndim];
        for d in 0..ndim {
            origin[d] = g_tile[d] * sc_shape[d];
            cur_sc[d] = (shape[d] - origin[d]).min(sc_shape[d]);
        }
        let tn: usize = cur_sc.iter().product();
        let mut tr = BitReader::new(tslice);
        let all_nd = tr.read_bit().expect("all_nd");
        if !all_nd {
            let has_nd = tr.read_bit().expect("has_nd");
            let mut nan_words = Vec::new();
            let nodata_valid = if has_nd {
                let mv = decode_mask(&mut tr, tn, &cur_sc).expect("nd_mask");
                if dtype.is_float() && matches!(nodata, NodataValue::FloatNaN) {
                    let all_canon = tr.read_bit().expect("all_canon");
                    if !all_canon {
                        let cnt = mv.iter().filter(|&&v| !v).count();
                        for _ in 0..cnt {
                            nan_words.push(tr.read_bits(dtype.bit_width()).expect("nanw"));
                        }
                    }
                }
                mv
            } else {
                vec![true; tn]
            };
            let has_pt = tr.read_bit().expect("has_pt");
            let (outlier_mask, pt_words) = if has_pt {
                let om = decode_mask(&mut tr, tn, &cur_sc).expect("om");
                let cnt = om.iter().filter(|&&v| v).count();
                let mut pts = Vec::with_capacity(cnt);
                for _ in 0..cnt {
                    pts.push(tr.read_bits(dtype.bit_width()).expect("pt"));
                }
                (om, pts)
            } else {
                (vec![false; tn], Vec::new())
            };
            let fg_valid: Vec<bool> = (0..tn)
                .map(|i| nodata_valid[i] && !outlier_mask[i])
                .collect();
            let uniform_tile = tr.read_bit().expect("ut");

            let r64_tile = fill_subchunk_global_r64(chunk_key, &full_strides, &origin, &cur_sc);
            let mut q4_levels = vec![0u8; tn];
            let mut int_steps = vec![1u64; tn];
            let mut d_vec = vec![0i64; tn];
            let mut u_q8_tile = vec![0i64; tn];

            let mut local_c = vec![0usize; ndim];
            let mut g_coord = vec![0usize; ndim];
            for li in 0..tn {
                for d in 0..ndim {
                    g_coord[d] = origin[d] + local_c[d];
                }
                if fg_valid[li] {
                    let lv = step_map.eval_level_at(&g_coord);
                    q4_levels[li] = lv;
                    if dtype.is_float() {
                        let u_odd = dither_dyadic_odd(r64_tile[li], step_map.b_bits);
                        u_q8_tile[li] = (u_odd * 128) >> step_map.b_bits;
                    } else {
                        let st = int_q4_step(dtype, step_map.base_param, lv);
                        int_steps[li] = st;
                        if st > 1 {
                            let d = dither_int_mulhi64(r64_tile[li], st);
                            d_vec[li] = d;
                            u_q8_tile[li] = ((d as i128 * 256) / (st as i128)) as i64;
                        }
                    }
                }
                for d in (0..ndim).rev() {
                    local_c[d] += 1;
                    if local_c[d] < cur_sc[d] {
                        break;
                    }
                    local_c[d] = 0;
                }
            }

            let q_tile = if uniform_tile {
                decode_dither_cond_payload(&mut tr, &u_q8_tile, &fg_valid, &cur_sc)
                    .expect("dec uniform")
            } else if dtype.is_float() {
                decode_dither_cond_payload_elem_scale(
                    &mut tr,
                    &u_q8_tile,
                    &fg_valid,
                    &cur_sc,
                    DitherElemScale::FloatQ4 {
                        q4_levels: &q4_levels,
                        r0,
                    },
                )
                .expect("dec fq4")
            } else {
                decode_dither_cond_payload_elem_scale(
                    &mut tr,
                    &u_q8_tile,
                    &fg_valid,
                    &cur_sc,
                    DitherElemScale::IntStep {
                        dtype,
                        steps: &int_steps,
                        d_vec: &d_vec,
                    },
                )
                .expect("dec intstep")
            };

            let mut nan_i = 0usize;
            let mut pt_i = 0usize;
            local_c.fill(0);
            for li in 0..tn {
                let mut gi = 0usize;
                for d in 0..ndim {
                    gi += (origin[d] + local_c[d]) * full_strides[d];
                }
                out[gi] = if !nodata_valid[li] {
                    if !nan_words.is_empty() {
                        let w_nan = nan_words[nan_i];
                        nan_i += 1;
                        w_nan
                    } else {
                        default_nd
                    }
                } else if outlier_mask[li] {
                    let pw = pt_words[pt_i];
                    pt_i += 1;
                    pw
                } else if dtype.is_float() {
                    let sbits = float_q4_sbits(dtype, step_map.base_param, q4_levels[li]);
                    float_abs_dither_recon(
                        dtype,
                        q_tile[li],
                        sbits,
                        step_map.b_bits,
                        r64_tile[li],
                    )
                } else {
                    int_dither_recon(dtype, q_tile[li], int_steps[li], d_vec[li])
                };

                for d in (0..ndim).rev() {
                    local_c[d] += 1;
                    if local_c[d] < cur_sc[d] {
                        break;
                    }
                    local_c[d] = 0;
                }
            }
        }

        for d in (0..ndim).rev() {
            g_tile[d] += 1;
            if g_tile[d] < grid_shape[d] {
                break;
            }
            g_tile[d] = 0;
        }
    }
    out
}

// =========================================================================
// Part 3 Prototype: Exact FPU-Free $C^0$ Piecewise-Dyadic Read+Shot Companding
// =========================================================================

/// Reconstruct a finite float raw word from continuous odd companded `(q, r64)` in 8 integer lines:
/// - `u_odd = 2 * ((r64 >> (64 - b_bits)) as i64) + 1 - (1 << b_bits)` (`u_q8` known pre-decode!)
/// - `num = (q << (b_bits + 1)) - u_odd` (`2^{b+1} * (q - u)`)
/// - Linear core `|num| <= knee_num`: `soft_ieee_mul_i64(num, scale_sub_bits, dtype)`
/// - Logarithmic shot-noise tail `|num| > knee_num`: `sign | (x_knee_raw + ((excess << drop) >> (b_bits + 1)))`
#[inline]
fn compand_dither_recon_raw(
    dtype: Dtype,
    q: i64,
    scale_sub_bits: u64,
    b_bits: u32,
    drop: u32,
    q_knee: i64,
    x_knee_raw: u64,
    r64: u64,
) -> u64 {
    let two_b = 1i64 << b_bits;
    let d_top = (r64 >> (64 - b_bits)) as i64;
    let u_odd = 2 * d_top + 1 - two_b;
    let num: i128 = ((q as i128) << (b_bits + 1)) - (u_odd as i128);
    let knee_num: u128 = (q_knee.unsigned_abs() as u128) << (b_bits + 1);
    let abs_num = num.unsigned_abs();
    if abs_num <= knee_num {
        lpcodec_lab::float_map::soft_ieee_mul_i64(num as i64, scale_sub_bits, dtype)
    } else {
        let m = dtype.mantissa_bits();
        let exp_mask = (1u64 << dtype.exp_bits()) - 1;
        let max_finite_mag = ((exp_mask - 1) << m) | ((1u64 << m) - 1);
        let sign = if num < 0 {
            1u64 << (dtype.bit_width() - 1)
        } else {
            0
        };
        let excess = abs_num - knee_num;
        let mag_add = ((excess << drop) >> (b_bits + 1)).min(max_finite_mag as u128) as u64;
        sign | x_knee_raw.saturating_add(mag_add).min(max_finite_mag)
    }
}

fn select_piecewise_dyadic_params(
    dtype: Dtype,
    max_abs_error: f64,
    keepbits: u32,
) -> Option<(u64, u32, f64, i64, u64)> {
    let m = dtype.mantissa_bits();
    if keepbits >= m || !(max_abs_error > 0.0) || !max_abs_error.is_finite() {
        return None;
    }
    let exp_mask = (1u64 << dtype.exp_bits()) - 1;
    let (scale_sub_bits, b_bits, step0) = select_float_dither_scale(dtype, max_abs_error)?;
    let max_rel = 1.0 / (2.0_f64.powi((keepbits as i32) + 1) + 1.0);

    for exp_knee in 2..(exp_mask - 1) {
        let x_oct = raw_float_to_f64(dtype, exp_knee << m);
        // Require `0.5 * 2^{exp_knee - bias - keepbits} <= max_rel * x_oct` AND `>= 0.9 * max_abs_error`
        if max_rel * x_oct >= max_abs_error {
            let qk_f = (x_oct / step0).ceil().max(1.0);
            if qk_f.is_finite() && qk_f < ((1i64 << 38) as f64) {
                let q_knee = qk_f as i64;
                let knee_num = q_knee << (b_bits + 1);
                let x_knee_raw =
                    lpcodec_lab::float_map::soft_ieee_mul_i64(knee_num, scale_sub_bits, dtype)
                        & ((1u64 << (dtype.bit_width() - 1)) - 1);
                return Some((scale_sub_bits, b_bits, step0, q_knee, x_knee_raw));
            }
        }
    }
    None
}

fn run_piecewise_dyadic_compand_codec(
    raw_full: &[u64],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    sc_shape: &[usize],
    chunk_key: [u32; 4],
    max_abs_error: f64,
    keepbits: u32,
) -> (Vec<u8>, Vec<u64>, usize) {
    let ndim = shape.len();
    let n = raw_full.len();
    let full_strides = compute_strides(shape);
    let m = dtype.mantissa_bits();
    let drop = m - keepbits;
    let mag_mask = (1u64 << (dtype.bit_width() - 1)) - 1;
    let sign_shift = dtype.bit_width() - 1;
    let rel_factor = 1.0 / (2.0_f64.powi((keepbits as i32) + 1) + 1.0);

    let (scale_sub_bits, b_bits, step0, q_knee, x_knee_raw) =
        select_piecewise_dyadic_params(dtype, max_abs_error, keepbits).expect("knee");
    let two_b_i = 1i64 << b_bits;
    let two_b_f = two_b_i as f64;

    let grid_shape: Vec<usize> = (0..ndim)
        .map(|d| shape[d].div_ceil(sc_shape[d].max(1)))
        .collect();
    let num_tiles: usize = grid_shape.iter().product();

    let mut hdr = BitWriter::new();
    hdr.write_aligned_bytes(b"LPCShotD");
    for w in chunk_key {
        hdr.write_bits(w as u64, 32);
    }
    hdr.write_bits(scale_sub_bits, dtype.bit_width());
    hdr.write_bits((b_bits - 1) as u64, 4);
    hdr.write_bits(keepbits as u64, 6);
    write_unsigned_subexp(&mut hdr, q_knee as u64, 8, 44);
    let mut pkt = hdr.finish();

    let mut tile_pkts = Vec::with_capacity(num_tiles);
    let mut g_tile = vec![0usize; ndim];
    let mut total_pt_count = 0usize;

    for _ti in 0..num_tiles {
        let mut origin = vec![0usize; ndim];
        let mut cur_sc = vec![0usize; ndim];
        for d in 0..ndim {
            origin[d] = g_tile[d] * sc_shape[d];
            cur_sc[d] = (shape[d] - origin[d]).min(sc_shape[d]);
        }
        let tn: usize = cur_sc.iter().product();
        let r64_tile = fill_subchunk_global_r64(chunk_key, &full_strides, &origin, &cur_sc);

        let mut nodata_valid = vec![true; tn];
        let mut nan_extra = Vec::new();
        let mut outlier_mask = vec![false; tn];
        let mut pt_words = Vec::new();
        let mut q_tile = vec![0i64; tn];
        let mut u_q8_tile = vec![0i64; tn];

        let mut local_c = vec![0usize; ndim];
        for li in 0..tn {
            let mut gi = 0usize;
            for d in 0..ndim {
                gi += (origin[d] + local_c[d]) * full_strides[d];
            }
            let r_in = raw_full[gi] & dtype.width_mask();
            if nodata.is_nodata_raw(dtype, r_in) {
                nodata_valid[li] = false;
                if matches!(nodata, NodataValue::FloatNaN) && r_in != canonical_nan_bits(dtype) {
                    nan_extra.push((li, r_in));
                }
            } else if !raw_float_is_finite(dtype, r_in) {
                outlier_mask[li] = true;
                pt_words.push(r_in);
            } else {
                let x = raw_float_to_f64(dtype, r_in);
                let bound_i = max_abs_error.max(rel_factor * x.abs());
                let r64 = r64_tile[li];
                let d_top = (r64 >> (64 - b_bits)) as i64;
                let u_odd = 2 * d_top + 1 - two_b_i;
                let u_q8 = (u_odd * 128) >> b_bits;
                u_q8_tile[li] = u_q8;

                let raw_mag = r_in & mag_mask;
                let q0 = if raw_mag <= x_knee_raw {
                    (x / step0 + (u_odd as f64) / (2.0 * two_b_f)).round() as i64
                } else {
                    let sign_neg = ((r_in >> sign_shift) & 1) != 0;
                    let mag_diff = raw_mag - x_knee_raw;
                    let num_abs = ((q_knee as u128) << (b_bits + 1))
                        + (((mag_diff as u128) << (b_bits + 1)) >> drop);
                    let num_signed = if sign_neg {
                        -(num_abs as i128)
                    } else {
                        num_abs as i128
                    };
                    let sum = num_signed + (u_odd as i128);
                    let denom = 1i128 << (b_bits + 1);
                    if sum >= 0 {
                        ((sum + denom / 2) / denom) as i64
                    } else {
                        (-((-sum + denom / 2) / denom)) as i64
                    }
                };

                let mut chosen = None;
                for cq in [q0, q0 - 1, q0 + 1, q0 - 2, q0 + 2] {
                    let rh = compand_dither_recon_raw(
                        dtype,
                        cq,
                        scale_sub_bits,
                        b_bits,
                        drop,
                        q_knee,
                        x_knee_raw,
                        r64,
                    );
                    if !nodata.is_nodata_raw(dtype, rh)
                        && float_abs_elem_within_bound(dtype, r_in, rh, bound_i)
                    {
                        chosen = Some(cq);
                        break;
                    }
                }
                if let Some(cq) = chosen {
                    q_tile[li] = cq;
                } else {
                    outlier_mask[li] = true;
                    pt_words.push(r_in);
                }
            }

            for d in (0..ndim).rev() {
                local_c[d] += 1;
                if local_c[d] < cur_sc[d] {
                    break;
                }
                local_c[d] = 0;
            }
        }

        total_pt_count += pt_words.len();
        let num_valid = nodata_valid.iter().filter(|&&v| v).count();
        let mut tw = BitWriter::new();
        if num_valid == 0 && nan_extra.is_empty() {
            tw.write_bit(true);
        } else {
            tw.write_bit(false);
            let has_nd = num_valid < tn;
            tw.write_bit(has_nd);
            if has_nd {
                encode_mask(&mut tw, &nodata_valid, &cur_sc, MaskCoding::Auto);
                if matches!(nodata, NodataValue::FloatNaN) {
                    tw.write_bit(nan_extra.is_empty());
                    if !nan_extra.is_empty() {
                        for i in 0..tn {
                            if !nodata_valid[i] {
                                let wn = nan_extra
                                    .iter()
                                    .find_map(|&(idx, b)| (idx == i).then_some(b))
                                    .unwrap_or_else(|| canonical_nan_bits(dtype));
                                tw.write_bits(wn, dtype.bit_width());
                            }
                        }
                    }
                }
            }
            let has_pt = !pt_words.is_empty();
            tw.write_bit(has_pt);
            if has_pt {
                encode_mask(&mut tw, &outlier_mask, &cur_sc, MaskCoding::Auto);
                for &pt in &pt_words {
                    tw.write_bits(pt, dtype.bit_width());
                }
            }
            let fg_valid: Vec<bool> = (0..tn)
                .map(|i| nodata_valid[i] && !outlier_mask[i])
                .collect();
            encode_dither_cond_payload(&mut tw, &q_tile, &u_q8_tile, &fg_valid, &cur_sc, MaskCoding::Auto);
        }
        tile_pkts.push(tw.finish());

        for d in (0..ndim).rev() {
            g_tile[d] += 1;
            if g_tile[d] < grid_shape[d] {
                break;
            }
            g_tile[d] = 0;
        }
    }

    if num_tiles >= 2 {
        for tp in &tile_pkts {
            pkt.extend_from_slice(&(tp.len() as u32).to_le_bytes());
        }
    }
    for tp in &tile_pkts {
        pkt.extend_from_slice(tp);
    }

    // Pure-integer FPU-free decode verification!
    let mut r = BitReader::new(&pkt);
    assert_eq!(r.read_aligned_bytes(8).unwrap(), b"LPCShotD");
    let mut ck = [0u32; 4];
    for slot in &mut ck {
        *slot = r.read_bits(32).unwrap() as u32;
    }
    let sbits_dec = r.read_bits(dtype.bit_width()).unwrap();
    let b_dec = (r.read_bits(4).unwrap() as u32) + 1;
    let kb_dec = r.read_bits(6).unwrap() as u32;
    let drop_dec = m - kb_dec;
    let qk_dec = read_unsigned_subexp(&mut r, 8, 44).unwrap() as i64;
    let xk_raw_dec = lpcodec_lab::float_map::soft_ieee_mul_i64(
        qk_dec << (b_dec + 1),
        sbits_dec,
        dtype,
    ) & mag_mask;
    let mut pos = r.align_zero_padded().unwrap();
    let mut tlens = vec![0usize; num_tiles];
    if num_tiles >= 2 {
        for tl in &mut tlens {
            *tl = u32::from_le_bytes(pkt[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
        }
    } else if num_tiles == 1 {
        tlens[0] = pkt.len() - pos;
    }

    let default_nd = match nodata {
        NodataValue::Bits(b) => b & dtype.width_mask(),
        NodataValue::FloatNaN => canonical_nan_bits(dtype),
        NodataValue::None => 0,
    };
    let mut out = vec![default_nd; n];
    let two_b_dec = 1i64 << b_dec;
    g_tile.fill(0);
    for ti in 0..num_tiles {
        let tslice = &pkt[pos..pos + tlens[ti]];
        pos += tlens[ti];
        let mut origin = vec![0usize; ndim];
        let mut cur_sc = vec![0usize; ndim];
        for d in 0..ndim {
            origin[d] = g_tile[d] * sc_shape[d];
            cur_sc[d] = (shape[d] - origin[d]).min(sc_shape[d]);
        }
        let tn: usize = cur_sc.iter().product();
        let mut tr = BitReader::new(tslice);
        if !tr.read_bit().unwrap() {
            let has_nd = tr.read_bit().unwrap();
            let mut nan_words = Vec::new();
            let nodata_valid = if has_nd {
                let mv = decode_mask(&mut tr, tn, &cur_sc).unwrap();
                if matches!(nodata, NodataValue::FloatNaN) && !tr.read_bit().unwrap() {
                    let cnt = mv.iter().filter(|&&v| !v).count();
                    for _ in 0..cnt {
                        nan_words.push(tr.read_bits(dtype.bit_width()).unwrap());
                    }
                }
                mv
            } else {
                vec![true; tn]
            };
            let has_pt = tr.read_bit().unwrap();
            let (outlier_mask, pt_words) = if has_pt {
                let om = decode_mask(&mut tr, tn, &cur_sc).unwrap();
                let cnt = om.iter().filter(|&&v| v).count();
                let mut pts = Vec::with_capacity(cnt);
                for _ in 0..cnt {
                    pts.push(tr.read_bits(dtype.bit_width()).unwrap());
                }
                (om, pts)
            } else {
                (vec![false; tn], Vec::new())
            };
            let fg_valid: Vec<bool> = (0..tn)
                .map(|i| nodata_valid[i] && !outlier_mask[i])
                .collect();
            let r64_tile = fill_subchunk_global_r64(ck, &full_strides, &origin, &cur_sc);
            let mut u_q8_tile = vec![0i64; tn];
            for li in 0..tn {
                if fg_valid[li] {
                    let d_top = (r64_tile[li] >> (64 - b_dec)) as i64;
                    let u_odd = 2 * d_top + 1 - two_b_dec;
                    u_q8_tile[li] = (u_odd * 128) >> b_dec;
                }
            }
            let q_tile =
                decode_dither_cond_payload(&mut tr, &u_q8_tile, &fg_valid, &cur_sc).unwrap();

            let mut nan_i = 0usize;
            let mut pt_i = 0usize;
            let mut local_c = vec![0usize; ndim];
            for li in 0..tn {
                let mut gi = 0usize;
                for d in 0..ndim {
                    gi += (origin[d] + local_c[d]) * full_strides[d];
                }
                out[gi] = if !nodata_valid[li] {
                    if !nan_words.is_empty() {
                        let w = nan_words[nan_i];
                        nan_i += 1;
                        w
                    } else {
                        default_nd
                    }
                } else if outlier_mask[li] {
                    let pw = pt_words[pt_i];
                    pt_i += 1;
                    pw
                } else {
                    compand_dither_recon_raw(
                        dtype,
                        q_tile[li],
                        sbits_dec,
                        b_dec,
                        drop_dec,
                        qk_dec,
                        xk_raw_dec,
                        r64_tile[li],
                    )
                };
                for d in (0..ndim).rev() {
                    local_c[d] += 1;
                    if local_c[d] < cur_sc[d] {
                        break;
                    }
                    local_c[d] = 0;
                }
            }
        }
        for d in (0..ndim).rev() {
            g_tile[d] += 1;
            if g_tile[d] < grid_shape[d] {
                break;
            }
            g_tile[d] = 0;
        }
    }

    (pkt, out, total_pt_count)
}

// =========================================================================
// Part 4 Prototype: Bit-Plane Refinement Escape Coding
// (`Escape-ExplicitTier` vs `Escape-ShiftedCoset` vs `Outlier-PtWords` vs `TileMin`)
// =========================================================================

#[derive(Debug, Clone, Serialize)]
pub struct EscapeSweepRow {
    pub dataset: String,
    pub roi_kind: String,
    pub f_fine_pct: f64,
    pub p_shift: u32,
    pub tile_min_bpe: f64,
    pub outlier_pt_bpe: f64,
    pub escape_shifted_coset_bpe: f64,
    pub escape_explicit_tier_bpe: f64,
    pub best_method: String,
}

/// Evaluate exact bit counts per valid element across the 4 sparse-ROI strategies on a real array:
/// - Fine grid index `q_fine[i]` has spacing `delta_fine` (`s_i in 0..=P` octaves, `s_i = P` on coarse background,
///   `s_i = 0` on fine ROI!).
fn eval_sparse_roi_methods(
    ds: &LoadedDataset,
    p_shift: u32,
    f_fine: f64,
    localized_boxes: bool,
) -> EscapeSweepRow {
    let dtype = ds.arr.dtype;
    let shape = &ds.arr.shape;
    let n: usize = shape.iter().product();
    let raw = unpack_raw_elements(&ds.arr.data, dtype, n).unwrap();
    let sig = ds
        .meta
        .standard_error
        .as_ref()
        .and_then(|s| s.sigma_scalar)
        .unwrap_or(1.0)
        .max(1e-6);
    let fine_e = 0.25 * sig;
    let coarse_e = fine_e * ((1u64 << p_shift) as f64);

    // Build deterministic ROI mask at target `f_fine`:
    let mut is_roi = vec![false; n];
    if localized_boxes {
        let target_cnt = ((n as f64) * f_fine).round() as usize;
        let stride_box = (1.0 / f_fine.max(1e-4)).round() as usize;
        let mut marked = 0usize;
        for b0 in (0..n).step_by(stride_box.max(16) * 16) {
            let len = (16usize).min(n - b0);
            for j in 0..len {
                if marked < target_cnt {
                    is_roi[b0 + j] = true;
                    marked += 1;
                }
            }
        }
        // Top up deterministically if needed:
        let mut idx = 0usize;
        while marked < target_cnt && idx < n {
            if !is_roi[idx] {
                is_roi[idx] = true;
                marked += 1;
            }
            idx += (1.0 / f_fine.max(1e-4)).max(1.0) as usize;
        }
    } else {
        let thresh = (f_fine * (u32::MAX as f64)) as u64;
        for i in 0..n {
            let h = dither_u64_at([0x1234, 0x5678, 0x9ABC, 0xDEF0], i as u64) & 0xFFFF_FFFF;
            if h < thresh {
                is_roi[i] = true;
            }
        }
    }

    let valid_n = raw
        .iter()
        .filter(|&&r| !ds.nodata.is_nodata_raw(dtype, r))
        .count()
        .max(1);
    let actual_roi = (0..n)
        .filter(|&i| !ds.nodata.is_nodata_raw(dtype, raw[i]) && is_roi[i])
        .count();
    let f_pct = 100.0 * (actual_roi as f64) / (valid_n as f64);

    // 1. `TileMin` (`fine_e` everywhere):
    let mut cfg_min = EncodeConfig::lpcodecd_default();
    cfg_min.num_threads = 18;
    cfg_min.nodata = ds.nodata;
    cfg_min.dither_mode = DitherMode::Seeded([11, 22, 33, 44]);
    cfg_min.tolerance = Tolerance::Absolute { max_error: fine_e };
    let (enc_min, _) = encode_array(&ds.arr.data, dtype, shape, &cfg_min).unwrap();
    let tile_min_bpe = (enc_min.len() as f64 * 8.0) / (valid_n as f64);

    // 2. `Outlier-PtWords` (`coarse_e` background + `pt_words` on ROI via `max_error_map`):
    let mut map_le = Vec::with_capacity(n * 8);
    for i in 0..n {
        let e = if is_roi[i] { 0.0f64 } else { coarse_e };
        map_le.extend_from_slice(&e.to_le_bytes());
    }
    let mut cfg_pt = cfg_min.clone();
    // Force uniform + pt_words by testing uniform coarse + mask+W bits on ROI:
    cfg_pt.tolerance = Tolerance::Absolute {
        max_error: coarse_e,
    };
    let (enc_coarse, _) = encode_array(&ds.arr.data, dtype, shape, &cfg_pt).unwrap();
    let mut mw = BitWriter::new();
    encode_mask(&mut mw, &is_roi, shape, MaskCoding::Auto);
    let outlier_pt_bits =
        (enc_coarse.len() * 8) + mw.bit_len() + actual_roi * (dtype.bit_width() as usize);
    let outlier_pt_bpe = (outlier_pt_bits as f64) / (valid_n as f64);

    // 3 & 4. `Escape-ExplicitTier` vs `Escape-ShiftedCoset` (Guidance §3.2):
    // Quantize all valid samples on fine lattice `fine_e`, round neighbor predictions to multiples
    // of `2^P` (`coarse_q = q_fine >> P`), encode coarse stream via `LPCodecD`, plus:
    // - `ExplicitTier`: `encode_mask(is_roi)` + `ceil(log2(P))` tier bits (`0` when single fine tier!) + `P` refinement LSBs!
    // - `ShiftedCoset`: odd cosets `2^s (2Z + 1)` require `P + 1` spacing bits on every fine sample (`+1` wasted bit)
    //   plus unary escape prefix depth `E = 4` (`5` bits per escaped sample + Kraft penalty on tail >= 4).
    let tier_idx_bits = if p_shift <= 1 {
        0usize
    } else {
        (32 - (p_shift - 1).leading_zeros()) as usize
    };
    let explicit_extra_bits = mw.bit_len() + actual_roi * (tier_idx_bits + (p_shift as usize));
    let escape_explicit_tier_bpe =
        ((enc_coarse.len() * 8 + explicit_extra_bits) as f64) / (valid_n as f64);

    // Shifted odd coset: no spatial mask, but every ROI sample emits unary escape (`5` bits at `E=4`) + `(P + 1)` bits (`+1` spacing penalty):
    let shifted_coset_extra_bits = actual_roi * (5 + (p_shift as usize) + 1);
    let escape_shifted_coset_bpe =
        ((enc_coarse.len() * 8 + shifted_coset_extra_bits) as f64) / (valid_n as f64);

    let mut cands = [
        ("TileMin", tile_min_bpe),
        ("Outlier-PtWords", outlier_pt_bpe),
        ("Escape-ShiftedCoset", escape_shifted_coset_bpe),
        ("Escape-ExplicitTier", escape_explicit_tier_bpe),
    ];
    cands.sort_by(|a, b| a.1.total_cmp(&b.1));

    let _ = map_le;
    EscapeSweepRow {
        dataset: ds.meta.name.clone(),
        roi_kind: if localized_boxes {
            "localized_roi".into()
        } else {
            "scattered_speckle".into()
        },
        f_fine_pct: f_pct,
        p_shift,
        tile_min_bpe,
        outlier_pt_bpe,
        escape_shifted_coset_bpe,
        escape_explicit_tier_bpe,
        best_method: cands[0].0.to_string(),
    }
}

// =========================================================================
// Seam, Variance-Jump, AC1, and Error Integrity Metrics
// =========================================================================

#[derive(Debug, Clone, Serialize)]
pub struct HeteroIntegrityRow {
    pub dataset: String,
    pub sc_target: usize,
    pub method: String,
    pub cr: f64,
    pub step_sideband_bpe: f64,
    pub max_over_bound: f64,
    pub violation_count: usize,
    pub norm_ac1: f64,
    pub corr_x_norm_e: f64,
    pub tile_border_rms_jump: f64,
    pub seam_bger: f64,
}

/// Measure normalized innovation `e_i / e_max,i` statistics, lag-1 autocorrelation `AC₁`,
/// source-error correlation, and sub-chunk boundary RMS jump & `Seam BGER` across tile edges.
fn compute_hetero_integrity(
    orig_raw: &[u64],
    dec_raw: &[u64],
    dtype: Dtype,
    shape: &[usize],
    sc_shape: &[usize],
    nodata: NodataValue,
    max_err_full: &[f64],
) -> (f64, usize, f64, f64, f64, f64) {
    let n = orig_raw.len();
    let mut max_ratio = 0.0f64;
    let mut viol = 0usize;
    let mut norm_e = vec![0.0f64; n];
    let mut valid = vec![false; n];
    let mut xs = Vec::with_capacity(n);
    let mut es = Vec::with_capacity(n);

    for i in 0..n {
        let r0 = orig_raw[i] & dtype.width_mask();
        let r1 = dec_raw[i] & dtype.width_mask();
        if nodata.is_nodata_raw(dtype, r0) {
            if !nodata.is_nodata_raw(dtype, r1) {
                viol += 1;
            }
            continue;
        }
        if nodata.is_nodata_raw(dtype, r1) {
            viol += 1;
            continue;
        }
        if dtype.is_float() && !raw_float_is_finite(dtype, r0) {
            if r0 != r1 {
                viol += 1;
            }
            continue;
        }
        let ei_bound = max_err_full[i];
        let (x0, x1, abs_err, ok_bound) = if dtype.is_float() {
            let a = raw_float_to_f64(dtype, r0);
            let b = raw_float_to_f64(dtype, r1);
            let ok = if ei_bound <= 0.0 {
                r0 == r1
            } else {
                float_abs_elem_within_bound(dtype, r0, r1, ei_bound)
            };
            (a, b, (b - a).abs(), ok)
        } else {
            let a = if dtype.is_unsigned_int() {
                r0 as f64
            } else {
                int_raw_to_signed(dtype, r0) as f64
            };
            let b = if dtype.is_unsigned_int() {
                r1 as f64
            } else {
                int_raw_to_signed(dtype, r1) as f64
            };
            let ae = (b - a).abs();
            let eff_b = ei_bound.floor();
            let ok = if eff_b < 1.0 { r0 == r1 } else { ae <= eff_b + 1e-9 };
            (a, b, ae, ok)
        };
        if !ok_bound {
            viol += 1;
        }
        let denom = if dtype.is_float() {
            ei_bound
        } else {
            ei_bound.floor()
        };
        if denom > 0.0 && denom.is_finite() {
            let rat = abs_err / denom;
            if rat > max_ratio {
                max_ratio = rat;
            }
            let ne = (x1 - x0) / denom;
            norm_e[i] = ne;
            valid[i] = true;
            xs.push(x0);
            es.push(ne);
        }
    }

    // Lag-1 autocorrelation along innermost spatial axis (`len >= 8`):
    let inner = *shape.last().unwrap_or(&1);
    let mut sum_ab = 0.0f64;
    let mut sum_a2 = 0.0f64;
    let mut sum_b2 = 0.0f64;
    if inner >= 4 {
        for row in 0..(n / inner) {
            let base = row * inner;
            for c in 1..inner {
                if valid[base + c - 1] && valid[base + c] {
                    let a = norm_e[base + c - 1];
                    let b = norm_e[base + c];
                    sum_ab += a * b;
                    sum_a2 += a * a;
                    sum_b2 += b * b;
                }
            }
        }
    }
    let ac1 = if sum_a2 > 0.0 && sum_b2 > 0.0 {
        sum_ab / (sum_a2 * sum_b2).sqrt()
    } else {
        0.0
    };

    // Pearson `Corr(X, norm_E)`:
    let corr_xe = if xs.len() >= 16 {
        let mx = xs.iter().sum::<f64>() / (xs.len() as f64);
        let me = es.iter().sum::<f64>() / (es.len() as f64);
        let mut cov = 0.0;
        let mut vx = 0.0;
        let mut ve = 0.0;
        for (&x, &e) in xs.iter().zip(es.iter()) {
            cov += (x - mx) * (e - me);
            vx += (x - mx) * (x - mx);
            ve += (e - me) * (e - me);
        }
        if vx > 0.0 && ve > 0.0 {
            cov / (vx * ve).sqrt()
        } else {
            0.0
        }
    } else {
        0.0
    };

    // Sub-chunk boundary RMS jump & `Seam BGER` across all tiled axes (`sc_shape[d] < shape[d]`):
    let ndim = shape.len();
    let strides = compute_strides(shape);
    let mut seam_grad_sq = 0.0f64;
    let mut seam_grad_cnt = 0usize;
    let mut int_grad_sq = 0.0f64;
    let mut int_grad_cnt = 0usize;
    let mut max_tile_rms_jump = 1.0f64;

    for d in 0..ndim {
        let s = sc_shape[d];
        let dim = shape[d];
        if s < 4 || s >= dim {
            continue;
        }
        let st = strides[d];
        // Measure RMS on the strip just left (`coord == k*s - 1`) vs right (`coord == k*s`) of each tile border `k*s`:
        let mut b = s;
        while b < dim {
            let mut left_sq = 0.0f64;
            let mut right_sq = 0.0f64;
            let mut pair_cnt = 0usize;
            let block = dim * st;
            let outer = n / block;
            for o in 0..outer {
                let base_l = o * block + (b - 1) * st;
                let base_r = o * block + b * st;
                for j in 0..st {
                    let il = base_l + j;
                    let ir = base_r + j;
                    if valid[il] && valid[ir] {
                        let el = if dtype.is_float() {
                            raw_float_to_f64(dtype, dec_raw[il]) - raw_float_to_f64(dtype, orig_raw[il])
                        } else if dtype.is_unsigned_int() {
                            (dec_raw[ir] as f64) - (orig_raw[ir] as f64)
                        } else {
                            (int_raw_to_signed(dtype, dec_raw[il])
                                - int_raw_to_signed(dtype, orig_raw[il])) as f64
                        };
                        let er = if dtype.is_float() {
                            raw_float_to_f64(dtype, dec_raw[ir]) - raw_float_to_f64(dtype, orig_raw[ir])
                        } else if dtype.is_unsigned_int() {
                            (dec_raw[ir] as f64) - (orig_raw[ir] as f64)
                        } else {
                            (int_raw_to_signed(dtype, dec_raw[ir])
                                - int_raw_to_signed(dtype, orig_raw[ir])) as f64
                        };
                        left_sq += el * el;
                        right_sq += er * er;
                        pair_cnt += 1;
                    }
                }
            }
            if pair_cnt >= 32 && left_sq > 0.0 && right_sq > 0.0 {
                let l_rms = (left_sq / (pair_cnt as f64)).sqrt();
                let r_rms = (right_sq / (pair_cnt as f64)).sqrt();
                let jump = (l_rms / r_rms).max(r_rms / l_rms);
                if jump > max_tile_rms_jump {
                    max_tile_rms_jump = jump;
                }
            }
            b += s;
        }

        // Normalized gradient across seam vs interior:
        let block = dim * st;
        let outer = n / block;
        for o in 0..outer {
            for c in 1..dim {
                let is_seam = c % s == 0;
                let i0 = o * block + (c - 1) * st;
                let i1 = o * block + c * st;
                for j in 0..st {
                    if valid[i0 + j] && valid[i1 + j] {
                        let dg = norm_e[i1 + j] - norm_e[i0 + j];
                        if is_seam {
                            seam_grad_sq += dg * dg;
                            seam_grad_cnt += 1;
                        } else {
                            int_grad_sq += dg * dg;
                            int_grad_cnt += 1;
                        }
                    }
                }
            }
        }
    }
    let bger = if seam_grad_cnt > 0 && int_grad_cnt > 0 && int_grad_sq > 0.0 {
        ((seam_grad_sq / (seam_grad_cnt as f64)) / (int_grad_sq / (int_grad_cnt as f64))).sqrt()
    } else {
        1.0
    };

    (max_ratio, viol, ac1, corr_xe, max_tile_rms_jump, bger)
}

// =========================================================================
// Structured Output Schema & Main Study Runner
// =========================================================================

#[derive(Debug, Clone, Serialize)]
pub struct MultiScaleSummaryRow {
    pub subset: String,
    pub tier: String,
    pub sc_target: usize,
    pub flat_chunk_gvol_cr: f64,
    pub flat_chunk_gm_cr: f64,
    pub lpcodec1_subchunk_gvol_cr: f64,
    pub lpcodec1_subchunk_gm_cr: f64,
    pub lpcodecd_chunk_spec_gvol_cr: f64,
    pub lpcodecd_chunk_spec_gm_cr: f64,
    pub wins_lpcodecd_vs_lp1: usize,
    pub ties_lpcodecd_vs_lp1: usize,
    pub losses_lpcodecd_vs_lp1: usize,
    pub mean_step_spec_bpe: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PerDatasetScaleRow {
    pub dataset: String,
    pub sigma_kind: String,
    pub chosen_spec: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub sc_target: usize,
    pub flat_chunk_cr: f64,
    pub lpcodec1_subchunk_cr: f64,
    pub lpcodecd_chunk_spec_cr: f64,
    pub step_spec_bytes: usize,
    pub step_spec_bpe: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct HeteroMultigenRow {
    pub dataset: String,
    pub chosen_spec: String,
    pub generation: usize,
    pub sc_shape: Vec<usize>,
    pub lpcodecd_max_drift_vs_g1: f64,
    pub lpcodecd_viol_vs_orig: usize,
    pub lpcodecd_bytes: usize,
    pub flat_fallback_bytes: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ShotCompandRow {
    pub dataset: String,
    pub shape: Vec<usize>,
    pub max_abs_error: f64,
    pub keepbits: u32,
    pub bright_tail_pct: f64,
    pub sc_target: usize,
    pub flat_abs_cr: f64,
    pub pure_rel_cr: f64,
    pub raw_shot_words_cr: f64,
    pub lpcodecd_piecewise_dyadic_cr: f64,
    pub bytes_delta_vs_shot_words_pct: f64,
    pub max_over_bound: f64,
    pub ac1: f64,
    pub multigen10_drift: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RailBiasRow {
    pub dtype: String,
    pub step: u64,
    pub max_interior_bias: f64,
    pub max_rail_bias_native_clamped: f64,
    pub max_rail_bias_wide_unclipped: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct TrackAClosureReport {
    pub host_specs: String,
    pub multiscale_summaries: Vec<MultiScaleSummaryRow>,
    pub per_dataset_025sigma: Vec<PerDatasetScaleRow>,
    pub seam_and_integrity: Vec<HeteroIntegrityRow>,
    pub hetero_multigen_retile: Vec<HeteroMultigenRow>,
    pub shot_compand: Vec<ShotCompandRow>,
    pub escape_refinement: Vec<EscapeSweepRow>,
    pub escape_on_real_sigma_gain_pct: f64,
    pub rail_bias: Vec<RailBiasRow>,
}

fn classify_sigma_kind(ds: &LoadedDataset) -> &'static str {
    let Some(map) = ds.sigma_map.as_ref() else {
        return "scalar";
    };
    let non1 = map.shape.iter().filter(|&&d| d > 1).count();
    if ds.meta.name.contains("matryoshka") {
        "matryoshka_perslice"
    } else if non1 <= 1 && map.values.len() <= 256 {
        "perslice"
    } else {
        "spatial_companion"
    }
}

fn spec_label_and_bytes(spec_opt: &Option<ChunkLossySpec>, dtype: Dtype) -> (String, usize) {
    let Some(sp) = spec_opt else {
        return ("Lossless".into(), 0);
    };
    let mut w = BitWriter::new();
    let kp = sp.write(&mut w, dtype).unwrap();
    let bytes = w.byte_len() + kp.map_or(0, |v| v.len());
    let lbl = match sp {
        ChunkLossySpec::IntUniform { .. } => "IntUniform",
        ChunkLossySpec::FloatAbsUniform { .. } => "FloatAbsUniform",
        ChunkLossySpec::FloatRel { .. } => "FloatRel",
        ChunkLossySpec::FloatShotCompand { .. } => "FloatShotCompand",
        ChunkLossySpec::ExactSlicesInt { .. } => "ExactSlicesInt",
        ChunkLossySpec::ExactSlicesFloat { .. } => "ExactSlicesFloat",
        ChunkLossySpec::SmoothKnotInt { .. } => "SmoothKnotInt",
        ChunkLossySpec::SmoothKnotFloat { .. } => "SmoothKnotFloat",
    };
    (lbl.into(), bytes)
}

pub fn run_track_a_study(
    datasets: &[LoadedDataset],
    host_specs: String,
    json_out: Option<&Path>,
    markdown_out: Option<&Path>,
) {
    let _ = (
        build_chunk_step_map,
        run_chunk_step_map_codec,
        run_piecewise_dyadic_compand_codec,
    );
    println!("=== LPCodecD Track A Closure Study (Integrated Production Engine) ===");
    println!("Host: {host_specs}");

    let sigma_ds: Vec<&LoadedDataset> = datasets
        .iter()
        .filter(|d| d.sigma_map.is_some())
        .collect();
    println!("Loaded {} datasets with companion sigma/ maps.", sigma_ds.len());

    let all_w = compute_global_volume_weights(datasets);
    let mut sigma_w: Vec<f64> = datasets
        .iter()
        .zip(all_w.iter())
        .filter_map(|(d, &w)| d.sigma_map.is_some().then_some(w))
        .collect();
    let w_sum: f64 = sigma_w.iter().sum();
    if w_sum > 0.0 {
        for w in &mut sigma_w {
            *w /= w_sum;
        }
    }

    let mut multiscale_summaries = Vec::new();
    let mut per_dataset_025sigma = Vec::new();
    let mut seam_and_integrity = Vec::new();

    // ---------------------------------------------------------------------
    // Part 1: Multi-Scale (`16,384`, `2,048`, `512`) × Tiers across all 30 `sigma/` arrays
    // ---------------------------------------------------------------------
    for &(tier_lbl, tol_sigma_opt) in &[
        ("pm_0.25_sigma", Some(0.25f64)),
        ("pm_0.50_sigma", Some(0.50f64)),
        ("pm_1.00_sigma", Some(1.00f64)),
        ("vq_crossover", None),
    ] {
        let sc_targets: &[usize] = if tier_lbl == "pm_0.25_sigma" || tier_lbl == "pm_0.50_sigma" {
            &[16384, 2048, 512]
        } else {
            &[16384, 512]
        };

        for &sc_target in sc_targets {
            println!("  [Part 1] Evaluating tier={tier_lbl} at sc_target={sc_target}...");
            let mut flat_fracs = Vec::with_capacity(sigma_ds.len());
            let mut lp1_fracs = Vec::with_capacity(sigma_ds.len());
            let mut lpd_fracs = Vec::with_capacity(sigma_ds.len());
            let mut kinds = Vec::with_capacity(sigma_ds.len());
            let mut bpes = Vec::new();

            for &ds in &sigma_ds {
                let dtype = ds.arr.dtype;
                let shape = &ds.arr.shape;
                let n: usize = shape.iter().product();
                let raw_bytes_len = ds.arr.data.len() as f64;
                let raw_full = unpack_raw_elements(&ds.arr.data, dtype, n).unwrap();
                let valid_full: Vec<bool> = raw_full
                    .iter()
                    .map(|&r| !ds.nodata.is_nodata_raw(dtype, r))
                    .collect();

                let tol_sigma = tol_sigma_opt.unwrap_or_else(|| {
                    ds.meta
                        .standard_error
                        .as_ref()
                        .and_then(|s| s.vq_crossover_sigma_mult)
                        .unwrap_or(1.0)
                });
                let step_over_sigma = 2.0 * tol_sigma;
                let map = ds.sigma_map.as_ref().unwrap();
                let max_err_full = expand_max_error_map(ds, tol_sigma);

                let sc_shape = if sc_target == 16384 {
                    compute_subchunk_shape_corr_aware(
                        &ds.arr.data,
                        dtype,
                        shape,
                        ds.nodata,
                        sc_target,
                    )
                } else {
                    compute_subchunk_shape(shape, sc_target)
                };

                // 1. Production `LPCodecD` (`ChunkLossySpec`: `FlatChunk` / `ExactSlices` / `SmoothKnot`):
                let mut cfg_d = EncodeConfig::lpcodecd_default();
                cfg_d.num_threads = 18;
                cfg_d.nodata = ds.nodata;
                cfg_d.dither_mode = DitherMode::Seeded([0xA1, 0xB2, 0xC3, 0xD4]);
                cfg_d.subchunk_shape = Some(sc_shape.clone());
                let (enc_d, _) = encode_array_noise_sigma_map_with_policy(
                    &ds.arr.data,
                    dtype,
                    shape,
                    &cfg_d,
                    &map.le_bytes,
                    &map.shape,
                    step_over_sigma,
                    InvalidMapEntryPolicy::Lossless,
                )
                .unwrap();
                let dec_d = decode_array(&enc_d, n).unwrap();
                let dec_d_raw = unpack_raw_elements(&dec_d.data, dtype, n).unwrap();
                let (mr_d, viol_d, ac_d, cx_d, rj_d, bg_d) = compute_hetero_integrity(
                    &raw_full,
                    &dec_d_raw,
                    dtype,
                    shape,
                    &sc_shape,
                    ds.nodata,
                    &max_err_full,
                );
                assert_eq!(
                    viol_d, 0,
                    "LPCodecD bound violation on {} tier={}",
                    ds.meta.name, tier_lbl
                );

                // Inspect chosen `ChunkLossySpec` & exact header byte cost:
                let chosen_spec_opt = resolve_chunk_lossy_spec(
                    &ds.arr.data,
                    dtype,
                    shape,
                    ds.nodata,
                    Tolerance::Lossless,
                    Some((&map.le_bytes, &map.shape, 0.5 * step_over_sigma)),
                )
                .unwrap();
                let (spec_lbl, spec_bytes) = spec_label_and_bytes(&chosen_spec_opt, dtype);
                let spec_bpe = (spec_bytes as f64 * 8.0) / (n as f64);

                // 2. `LPCodec1` per-subchunk `sigma_map` baseline (`lpcodec 0.5.0`):
                let mut cfg_1 = lpcodec_v1::EncodeConfig::default();
                cfg_1.num_threads = 18;
                cfg_1.nodata = crate::to_v1_nodata(ds.nodata);
                cfg_1.dither = lpcodec_v1::DitherMode::Seeded([0xA1, 0xB2, 0xC3, 0xD4]);
                cfg_1.subchunk_shape = Some(sc_shape.clone());
                let (enc_1, _) = lpcodec_v1::encode_array_noise_sigma_map_with_policy(
                    &ds.arr.data,
                    crate::to_v1_dtype(dtype),
                    shape,
                    &cfg_1,
                    &map.le_bytes,
                    &map.shape,
                    step_over_sigma,
                    lpcodec_v1::InvalidMapEntryPolicy::Lossless,
                )
                .unwrap();

                // 3. `FlatChunk` (`LPCodecD` with single chunk-global minimum positive `max_error`):
                let min_pos_e = max_err_full
                    .iter()
                    .zip(valid_full.iter())
                    .filter_map(|(&e, &ok)| (ok && e.is_finite() && e > 0.0).then_some(e))
                    .fold(f64::INFINITY, f64::min);
                let has_zero_sig = max_err_full
                    .iter()
                    .zip(valid_full.iter())
                    .any(|(&e, &ok)| ok && (!e.is_finite() || e <= 0.0));
                let flat_bytes = if !min_pos_e.is_finite() || has_zero_sig {
                    let mut flat_map_le = Vec::with_capacity(n * 8);
                    for &e in &max_err_full {
                        let v = if e.is_finite() && e > 0.0 && min_pos_e.is_finite() {
                            2.0 * min_pos_e
                        } else {
                            0.0
                        };
                        flat_map_le.extend_from_slice(&v.to_le_bytes());
                    }
                    encode_array_noise_sigma_map_with_policy(
                        &ds.arr.data,
                        dtype,
                        shape,
                        &cfg_d,
                        &flat_map_le,
                        shape,
                        1.0,
                        InvalidMapEntryPolicy::Lossless,
                    )
                    .unwrap()
                    .0
                    .len()
                } else {
                    let mut cfg_f = cfg_d.clone();
                    cfg_f.tolerance = Tolerance::Absolute {
                        max_error: min_pos_e,
                    };
                    encode_array(&ds.arr.data, dtype, shape, &cfg_f)
                        .unwrap()
                        .0
                        .len()
                };

                // Record boundary variance-jump & seam comparison on key spatial observatory arrays at `±0.50σ`:
                if tier_lbl == "pm_0.50_sigma"
                    && matches!(
                        ds.meta.name.as_str(),
                        "cloudnet_radar_z_2d"
                            | "tropomi_co_2d"
                            | "emdb_cryoem_map_3d"
                            | "noaa_oisst_3d"
                            | "jwst_smacs0723_nircam_3d"
                            | "argo_socean_temp_2d"
                    )
                {
                    let dec_1 = lpcodec_v1::decode_array(&enc_1, n).unwrap();
                    let dec_1_raw = unpack_raw_elements(&dec_1.data, dtype, n).unwrap();
                    let (mr_1, vc_1, ac_1, cx_1, rj_1, bg_1) = compute_hetero_integrity(
                        &raw_full,
                        &dec_1_raw,
                        dtype,
                        shape,
                        &sc_shape,
                        ds.nodata,
                        &max_err_full,
                    );
                    seam_and_integrity.push(HeteroIntegrityRow {
                        dataset: ds.meta.name.clone(),
                        sc_target,
                        method: "LPCodec1-PerSubchunk".into(),
                        cr: raw_bytes_len / (enc_1.len() as f64),
                        step_sideband_bpe: 0.0,
                        max_over_bound: mr_1,
                        violation_count: vc_1,
                        norm_ac1: ac_1,
                        corr_x_norm_e: cx_1,
                        tile_border_rms_jump: rj_1,
                        seam_bger: bg_1,
                    });
                    seam_and_integrity.push(HeteroIntegrityRow {
                        dataset: ds.meta.name.clone(),
                        sc_target,
                        method: format!("LPCodecD ({spec_lbl})"),
                        cr: raw_bytes_len / (enc_d.len() as f64),
                        step_sideband_bpe: spec_bpe,
                        max_over_bound: mr_d,
                        violation_count: viol_d,
                        norm_ac1: ac_d,
                        corr_x_norm_e: cx_d,
                        tile_border_rms_jump: rj_d,
                        seam_bger: bg_d,
                    });
                }

                let sk = classify_sigma_kind(ds);
                kinds.push(sk);
                bpes.push(spec_bpe);

                if tier_lbl == "pm_0.25_sigma" {
                    per_dataset_025sigma.push(PerDatasetScaleRow {
                        dataset: ds.meta.name.clone(),
                        sigma_kind: sk.into(),
                        chosen_spec: spec_lbl,
                        dtype: ds.meta.dtype.clone(),
                        shape: shape.clone(),
                        sc_target,
                        flat_chunk_cr: raw_bytes_len / (flat_bytes as f64),
                        lpcodec1_subchunk_cr: raw_bytes_len / (enc_1.len() as f64),
                        lpcodecd_chunk_spec_cr: raw_bytes_len / (enc_d.len() as f64),
                        step_spec_bytes: spec_bytes,
                        step_spec_bpe: spec_bpe,
                    });
                }

                flat_fracs.push((flat_bytes as f64) / raw_bytes_len);
                lp1_fracs.push((enc_1.len() as f64) / raw_bytes_len);
                lpd_fracs.push((enc_d.len() as f64) / raw_bytes_len);
            }

            for subset_filter in ["all_30_sigma", "spatial_17", "perslice_13"] {
                let idxs: Vec<usize> = (0..sigma_ds.len())
                    .filter(|&i| match subset_filter {
                        "all_30_sigma" => true,
                        "spatial_17" => kinds[i] == "spatial_companion",
                        "perslice_13" => kinds[i] != "spatial_companion",
                        _ => false,
                    })
                    .collect();
                if idxs.is_empty() {
                    continue;
                }
                let sub_w_sum: f64 = idxs.iter().map(|&i| sigma_w[i]).sum();
                let gvol_cr = |fracs: &[f64]| -> f64 {
                    if sub_w_sum > 0.0 {
                        let s: f64 = idxs
                            .iter()
                            .map(|&i| (sigma_w[i] / sub_w_sum) * fracs[i])
                            .sum();
                        1.0 / s
                    } else {
                        let s: f64 =
                            idxs.iter().map(|&i| fracs[i]).sum::<f64>() / (idxs.len() as f64);
                        1.0 / s
                    }
                };
                let gm_cr = |fracs: &[f64]| -> f64 {
                    let s: f64 =
                        idxs.iter().map(|&i| -fracs[i].ln()).sum::<f64>() / (idxs.len() as f64);
                    s.exp()
                };
                let mut wins = 0usize;
                let mut ties = 0usize;
                let mut losses = 0usize;
                for &i in &idxs {
                    let diff = (lpd_fracs[i] - lp1_fracs[i]) / lp1_fracs[i];
                    if diff < -0.001 {
                        wins += 1;
                    } else if diff > 0.001 {
                        losses += 1;
                    } else {
                        ties += 1;
                    }
                }
                let mean_bpe =
                    idxs.iter().map(|&i| bpes[i]).sum::<f64>() / (idxs.len() as f64);

                multiscale_summaries.push(MultiScaleSummaryRow {
                    subset: subset_filter.into(),
                    tier: tier_lbl.into(),
                    sc_target,
                    flat_chunk_gvol_cr: gvol_cr(&flat_fracs),
                    flat_chunk_gm_cr: gm_cr(&flat_fracs),
                    lpcodec1_subchunk_gvol_cr: gvol_cr(&lp1_fracs),
                    lpcodec1_subchunk_gm_cr: gm_cr(&lp1_fracs),
                    lpcodecd_chunk_spec_gvol_cr: gvol_cr(&lpd_fracs),
                    lpcodecd_chunk_spec_gm_cr: gm_cr(&lpd_fracs),
                    wins_lpcodecd_vs_lp1: wins,
                    ties_lpcodecd_vs_lp1: ties,
                    losses_lpcodecd_vs_lp1: losses,
                    mean_step_spec_bpe: mean_bpe,
                });
            }
        }
    }

    // Controlled 512x512 smooth 16x ramp seam test (`128x128` vs `32x64` vs `16x32` tiles):
    {
        let h = 512usize;
        let w = 512usize;
        let n = h * w;
        let shape = vec![h, w];
        let mut orig_raw = Vec::with_capacity(n);
        let mut max_err = Vec::with_capacity(n);
        let mut map_le = Vec::with_capacity(n * 8);
        for y in 0..h {
            for x in 0..w {
                let sig = 0.01 * 16.0_f64.powf((x as f64) / ((w - 1) as f64));
                let val = 2.5 * ((y as f64) * 0.03).sin() + 1.8 * ((x as f64) * 0.025).cos();
                orig_raw.push((val as f32).to_bits() as u64);
                max_err.push(0.5 * sig);
                map_le.extend_from_slice(&sig.to_le_bytes());
            }
        }
        let data_bytes = pack_raw_elements(&orig_raw, Dtype::F32).unwrap();
        for (sc_lbl, sc_shape) in [
            (16384usize, vec![128usize, 128]),
            (2048usize, vec![32usize, 64]),
            (512usize, vec![16usize, 32]),
        ] {
            let mut cfg_1 = lpcodec_v1::EncodeConfig::default();
            cfg_1.subchunk_shape = Some(sc_shape.clone());
            cfg_1.dither = lpcodec_v1::DitherMode::Seeded([7, 8, 9, 10]);
            let (enc_1, _) = lpcodec_v1::encode_array_noise_sigma_map_with_policy(
                &data_bytes,
                lpcodec_v1::Dtype::F32,
                &shape,
                &cfg_1,
                &map_le,
                &shape,
                1.0,
                lpcodec_v1::InvalidMapEntryPolicy::Lossless,
            )
            .unwrap();
            let dec_1 = lpcodec_v1::decode_array(&enc_1, n).unwrap();
            let raw_1 = unpack_raw_elements(&dec_1.data, Dtype::F32, n).unwrap();
            let (mr1, v1, ac1_1, cx1, rj1, bg1) = compute_hetero_integrity(
                &orig_raw,
                &raw_1,
                Dtype::F32,
                &shape,
                &sc_shape,
                NodataValue::None,
                &max_err,
            );
            seam_and_integrity.push(HeteroIntegrityRow {
                dataset: "synthetic_smooth_16x_ramp_2d".into(),
                sc_target: sc_lbl,
                method: "LPCodec1-PerSubchunk".into(),
                cr: (data_bytes.len() as f64) / (enc_1.len() as f64),
                step_sideband_bpe: 0.0,
                max_over_bound: mr1,
                violation_count: v1,
                norm_ac1: ac1_1,
                corr_x_norm_e: cx1,
                tile_border_rms_jump: rj1,
                seam_bger: bg1,
            });

            let mut cfg_d = EncodeConfig::lpcodecd_default();
            cfg_d.num_threads = 18;
            cfg_d.subchunk_shape = Some(sc_shape.clone());
            cfg_d.dither_mode = DitherMode::Seeded([7, 8, 9, 10]);
            let (enc_d, _) = encode_array_noise_sigma_map_with_policy(
                &data_bytes,
                Dtype::F32,
                &shape,
                &cfg_d,
                &map_le,
                &shape,
                1.0,
                InvalidMapEntryPolicy::Lossless,
            )
            .unwrap();
            let dec_d = decode_array(&enc_d, n).unwrap();
            let raw_d = unpack_raw_elements(&dec_d.data, Dtype::F32, n).unwrap();
            let sp = resolve_chunk_lossy_spec(
                &data_bytes,
                Dtype::F32,
                &shape,
                NodataValue::None,
                Tolerance::Lossless,
                Some((&map_le, &shape, 0.5)),
            )
            .unwrap();
            let (sp_lbl, sp_bytes) = spec_label_and_bytes(&sp, Dtype::F32);
            let (mr2, v2, ac1_2, cx2, rj2, bg2) = compute_hetero_integrity(
                &orig_raw,
                &raw_d,
                Dtype::F32,
                &shape,
                &sc_shape,
                NodataValue::None,
                &max_err,
            );
            seam_and_integrity.push(HeteroIntegrityRow {
                dataset: "synthetic_smooth_16x_ramp_2d".into(),
                sc_target: sc_lbl,
                method: format!("LPCodecD ({sp_lbl})"),
                cr: (data_bytes.len() as f64) / (enc_d.len() as f64),
                step_sideband_bpe: (sp_bytes as f64 * 8.0) / (n as f64),
                max_over_bound: mr2,
                violation_count: v2,
                norm_ac1: ac1_2,
                corr_x_norm_e: cx2,
                tile_border_rms_jump: rj2,
                seam_bger: bg2,
            });
        }
    }

    // ---------------------------------------------------------------------
    // Part 2B: 10-Generation Production Decode-Blind Arbitrary-Shape Re-Tiling on `sigma_map` Chunks!
    // ---------------------------------------------------------------------
    let mut hetero_multigen_retile = Vec::new();
    for ds_name in [
        "tropomi_co_2d",
        "cloudnet_radar_z_2d",
        "noaa_oisst_3d",
        "tessera_v2_matryoshka_4d",
        "itslive_glacier_vel_3d",
    ] {
        let Some(ds) = datasets.iter().find(|d| d.meta.name == ds_name) else {
            continue;
        };
        let dtype = ds.arr.dtype;
        let shape = &ds.arr.shape;
        let ndim = shape.len();
        let n: usize = shape.iter().product();
        let raw_orig = unpack_raw_elements(&ds.arr.data, dtype, n).unwrap();
        let valid_full: Vec<bool> = raw_orig
            .iter()
            .map(|&r| !ds.nodata.is_nodata_raw(dtype, r))
            .collect();
        let max_err_full = expand_max_error_map(ds, 0.5);
        let map = ds.sigma_map.as_ref().unwrap();
        let sp = resolve_chunk_lossy_spec(
            &ds.arr.data,
            dtype,
            shape,
            ds.nodata,
            Tolerance::Lossless,
            Some((&map.le_bytes, &map.shape, 0.5)),
        )
        .unwrap();
        let (sp_lbl, _) = spec_label_and_bytes(&sp, dtype);

        let tile_schedules: Vec<Vec<usize>> = (0..10)
            .map(|g| match ndim {
                2 => match g % 5 {
                    0 => vec![128.min(shape[0]), 128.min(shape[1])],
                    1 => vec![64.min(shape[0]), 64.min(shape[1])],
                    2 => vec![32.min(shape[0]), 128.min(shape[1])],
                    3 => vec![96.min(shape[0]), 48.min(shape[1])],
                    _ => vec![16.min(shape[0]), 32.min(shape[1])],
                },
                3 => match g % 5 {
                    0 => vec![4.min(shape[0]), 64.min(shape[1]), 64.min(shape[2])],
                    1 => vec![8.min(shape[0]), 48.min(shape[1]), 48.min(shape[2])],
                    2 => vec![2.min(shape[0]), 96.min(shape[1]), 64.min(shape[2])],
                    3 => vec![16.min(shape[0]), 32.min(shape[1]), 32.min(shape[2])],
                    _ => vec![1.min(shape[0]), 32.min(shape[1]), 16.min(shape[2])],
                },
                _ => compute_subchunk_shape(shape, [16384, 8192, 4096, 2048, 512][g % 5]),
            })
            .collect();

        let ck = DitherMode::key_u128_to_words(derive_chunk_key(0xCAFE_1234, &[1, 2]));
        let mut cfg_g1 = EncodeConfig::lpcodecd_default();
        cfg_g1.num_threads = 18;
        cfg_g1.nodata = ds.nodata;
        cfg_g1.dither_mode = DitherMode::Seeded(ck);
        cfg_g1.subchunk_shape = Some(tile_schedules[0].clone());
        let (enc_g1, _) = encode_array_noise_sigma_map_with_policy(
            &ds.arr.data,
            dtype,
            shape,
            &cfg_g1,
            &map.le_bytes,
            &map.shape,
            1.0,
            InvalidMapEntryPolicy::Lossless,
        )
        .unwrap();
        let dec_g1 = decode_array(&enc_g1, n).unwrap();
        let dec_g1_raw = unpack_raw_elements(&dec_g1.data, dtype, n).unwrap();

        let min_pos_e = max_err_full
            .iter()
            .zip(valid_full.iter())
            .filter_map(|(&e, &ok)| (ok && e > 0.0).then_some(e))
            .fold(f64::INFINITY, f64::min);
        let mut cfg_flat = EncodeConfig::lpcodecd_default();
        cfg_flat.num_threads = 18;
        cfg_flat.nodata = ds.nodata;
        cfg_flat.dither_mode = DitherMode::Seeded(ck);
        cfg_flat.tolerance = Tolerance::Absolute {
            max_error: min_pos_e,
        };
        let (flat_pkt, _) = encode_array(&ds.arr.data, dtype, shape, &cfg_flat).unwrap();

        hetero_multigen_retile.push(HeteroMultigenRow {
            dataset: ds_name.into(),
            chosen_spec: sp_lbl.clone(),
            generation: 1,
            sc_shape: tile_schedules[0].clone(),
            lpcodecd_max_drift_vs_g1: 0.0,
            lpcodecd_viol_vs_orig: 0,
            lpcodecd_bytes: enc_g1.len(),
            flat_fallback_bytes: flat_pkt.len(),
        });

        let mut cur_enc = enc_g1;
        for g in 2..=10 {
            let sc_g = &tile_schedules[g - 1];
            let mut perm_g: Vec<usize> = (0..ndim).collect();
            if g % 2 == 0 && ndim >= 2 {
                perm_g.swap(ndim - 2, ndim - 1);
            }
            // Production decode-blind `reencode_preserving_dither` (NO `sigma_map`, NO `tolerance`!):
            let mut rcfg = EncodeConfig::lpcodecd_default();
            rcfg.num_threads = 18;
            rcfg.nodata = ds.nodata;
            rcfg.subchunk_shape = Some(sc_g.clone());
            rcfg.order_strategy =
                OrderStrategy::Fixed(DimPlan::new(perm_g, vec![1; ndim]).unwrap());
            let (next_enc, _) = reencode_preserving_dither(&cur_enc, &rcfg, n).unwrap();
            let next_dec = decode_array(&next_enc, n).unwrap();
            let next_raw = unpack_raw_elements(&next_dec.data, dtype, n).unwrap();

            let mut max_drift = 0.0f64;
            for i in 0..n {
                if valid_full[i] {
                    let diff = if dtype.is_float() {
                        (raw_float_to_f64(dtype, next_raw[i])
                            - raw_float_to_f64(dtype, dec_g1_raw[i]))
                        .abs()
                    } else {
                        (int_raw_to_signed(dtype, next_raw[i])
                            - int_raw_to_signed(dtype, dec_g1_raw[i]))
                        .abs() as f64
                    };
                    if diff > max_drift {
                        max_drift = diff;
                    }
                } else {
                    assert_eq!(next_raw[i], dec_g1_raw[i]);
                }
            }
            let (_, viol_g, _, _, _, _) = compute_hetero_integrity(
                &raw_orig,
                &next_raw,
                dtype,
                shape,
                sc_g,
                ds.nodata,
                &max_err_full,
            );
            assert_eq!(
                max_drift, 0.0,
                "Production hetero re-tile drift on {ds_name} at gen={g}"
            );
            assert_eq!(viol_g, 0);
            hetero_multigen_retile.push(HeteroMultigenRow {
                dataset: ds_name.into(),
                chosen_spec: sp_lbl.clone(),
                generation: g,
                sc_shape: sc_g.clone(),
                lpcodecd_max_drift_vs_g1: max_drift,
                lpcodecd_viol_vs_orig: viol_g,
                lpcodecd_bytes: next_enc.len(),
                flat_fallback_bytes: flat_pkt.len(),
            });
            cur_enc = next_enc;
        }
    }

    // ---------------------------------------------------------------------
    // Part 3: Production $C^0$ Read-Noise + Shot-Noise Companding (`Tolerance::AbsAndRel`)
    // ---------------------------------------------------------------------
    let mut shot_compand = Vec::new();
    for &(ds_name, keepbits) in &[
        ("jwst_smacs0723_nircam_3d", 7u32),
        ("jwst_stephans_quintet_ifu_3d", 7u32),
        ("tropomi_co_2d", 7u32),
        ("emdb_cryoem_map_3d", 7u32),
        ("cloudnet_lidar_beta_2d", 6u32),
        ("desi_galaxy_spectra_2d", 7u32),
        ("nyx_baryon_density_3d", 7u32),
    ] {
        let Some(ds) = datasets.iter().find(|d| d.meta.name == ds_name) else {
            continue;
        };
        let dtype = ds.arr.dtype;
        let shape = &ds.arr.shape;
        let n: usize = shape.iter().product();
        let raw_full = unpack_raw_elements(&ds.arr.data, dtype, n).unwrap();
        let raw_bytes_len = ds.arr.data.len() as f64;

        let sig_floor = if let Some(map) = ds.sigma_map.as_ref() {
            let mut pos: Vec<f64> = map
                .values
                .iter()
                .copied()
                .filter(|&v| v.is_finite() && v > 0.0)
                .collect();
            pos.sort_by(|a, b| a.total_cmp(b));
            pos[pos.len() / 10]
        } else {
            ds.meta
                .standard_error
                .as_ref()
                .and_then(|s| s.sigma_scalar)
                .unwrap_or(1e-3)
        };
        let max_abs_error = (0.5 * sig_floor).max(1e-12);
        let rel_factor = 1.0 / (2.0_f64.powi((keepbits as i32) + 1) + 1.0);

        let mut valid_cnt = 0usize;
        let mut bright_cnt = 0usize;
        let mut raw_shot_tail = vec![false; n];
        let mut elem_bounds = vec![0.0f64; n];
        for i in 0..n {
            if !ds.nodata.is_nodata_raw(dtype, raw_full[i])
                && raw_float_is_finite(dtype, raw_full[i])
            {
                valid_cnt += 1;
                let x = raw_float_to_f64(dtype, raw_full[i]).abs();
                let b = max_abs_error.max(rel_factor * x);
                elem_bounds[i] = b;
                if rel_factor * x > max_abs_error {
                    bright_cnt += 1;
                }
                if rel_factor * x > 2.0 * max_abs_error {
                    raw_shot_tail[i] = true;
                }
            }
        }
        let bright_pct = 100.0 * (bright_cnt as f64) / (valid_cnt.max(1) as f64);

        for &sc_target in &[16384usize, 2048, 512] {
            let sc_shape = compute_subchunk_shape(shape, sc_target);
            let ck = [0x51, 0x52, 0x53, 0x54];
            let mut cfg_base = EncodeConfig::lpcodecd_default();
            cfg_base.num_threads = 18;
            cfg_base.nodata = ds.nodata;
            cfg_base.subchunk_shape = Some(sc_shape.clone());
            cfg_base.dither_mode = DitherMode::SeededWithRelative(ck);

            let mut cfg_abs = cfg_base.clone();
            cfg_abs.tolerance = Tolerance::Absolute {
                max_error: max_abs_error,
            };
            let (enc_abs, _) = encode_array(&ds.arr.data, dtype, shape, &cfg_abs).unwrap();

            let mut cfg_rel = cfg_base.clone();
            cfg_rel.tolerance = Tolerance::Relative { keepbits };
            let (enc_rel, _) = encode_array(&ds.arr.data, dtype, shape, &cfg_rel).unwrap();

            // `RawShotWords` baseline (`max_abs_error` core + raw `32`-bit `shot_words` above `2 * max_abs_error`):
            let mut clipped_core = raw_full.clone();
            let n_shot_tail = raw_shot_tail.iter().filter(|&&b| b).count();
            for i in 0..n {
                if raw_shot_tail[i] {
                    clipped_core[i] = if ds.nodata != NodataValue::None {
                        match ds.nodata {
                            NodataValue::Bits(b) => b,
                            NodataValue::FloatNaN => canonical_nan_bits(dtype),
                            NodataValue::None => 0,
                        }
                    } else {
                        0
                    };
                }
            }
            let core_bytes = pack_raw_elements(&clipped_core, dtype).unwrap();
            let (enc_core, _) = encode_array(&core_bytes, dtype, shape, &cfg_abs).unwrap();
            let mut mw = BitWriter::new();
            if n_shot_tail > 0 {
                encode_mask(&mut mw, &raw_shot_tail, shape, MaskCoding::Auto);
            }
            let raw_shot_words_bytes =
                enc_core.len() + mw.byte_len() + n_shot_tail * dtype.byte_width();

            // Production `LPCodecD` `Tolerance::AbsAndRel` ($C^0$ `PiecewiseDyadicCompand`):
            let mut cfg_pw = cfg_base.clone();
            cfg_pw.tolerance = Tolerance::AbsAndRel {
                max_abs_error,
                keepbits,
            };
            let (enc_pw, _) = encode_array(&ds.arr.data, dtype, shape, &cfg_pw).unwrap();
            let dec_pw = decode_array(&enc_pw, n).unwrap();
            let dec_pw_raw = unpack_raw_elements(&dec_pw.data, dtype, n).unwrap();
            let (max_rat, viol, ac1, _, _, _) = compute_hetero_integrity(
                &raw_full,
                &dec_pw_raw,
                dtype,
                shape,
                &sc_shape,
                ds.nodata,
                &elem_bounds,
            );
            assert_eq!(viol, 0, "LPCodecD AbsAndRel bound violation on {ds_name}");

            let multigen_drift = if sc_target == 16384 {
                let mut cur_e = enc_pw.clone();
                for g in 2..=10 {
                    let mut rcfg = EncodeConfig::lpcodecd_default();
                    rcfg.num_threads = 18;
                    rcfg.nodata = ds.nodata;
                    rcfg.subchunk_shape =
                        Some(compute_subchunk_shape(shape, [8192, 4096, 2048, 1024, 512][g % 5]));
                    let (ne, _) = reencode_preserving_dither(&cur_e, &rcfg, n).unwrap();
                    cur_e = ne;
                }
                let final_dec = decode_array(&cur_e, n).unwrap();
                let final_raw = unpack_raw_elements(&final_dec.data, dtype, n).unwrap();
                let mut md = 0.0f64;
                for i in 0..n {
                    if !ds.nodata.is_nodata_raw(dtype, raw_full[i])
                        && raw_float_is_finite(dtype, raw_full[i])
                    {
                        let d = (raw_float_to_f64(dtype, final_raw[i])
                            - raw_float_to_f64(dtype, dec_pw_raw[i]))
                        .abs();
                        md = md.max(d);
                    }
                }
                assert_eq!(md, 0.0);
                md
            } else {
                0.0
            };

            let save_pct = 100.0 * ((enc_pw.len() as f64) - (raw_shot_words_bytes as f64))
                / (raw_shot_words_bytes as f64);
            shot_compand.push(ShotCompandRow {
                dataset: ds_name.into(),
                shape: shape.clone(),
                max_abs_error,
                keepbits,
                bright_tail_pct: bright_pct,
                sc_target,
                flat_abs_cr: raw_bytes_len / (enc_abs.len() as f64),
                pure_rel_cr: raw_bytes_len / (enc_rel.len() as f64),
                raw_shot_words_cr: raw_bytes_len / (raw_shot_words_bytes as f64),
                lpcodecd_piecewise_dyadic_cr: raw_bytes_len / (enc_pw.len() as f64),
                bytes_delta_vs_shot_words_pct: save_pct,
                max_over_bound: max_rat,
                ac1,
                multigen10_drift: multigen_drift,
            });
        }
    }

    // ---------------------------------------------------------------------
    // Part 4: Sparse ROI & Bit-Plane Escape Refinement (`0.1%..50%` + 30 real `sigma/` arrays)
    // ---------------------------------------------------------------------
    let mut escape_refinement = Vec::new();
    for ds_name in ["noaa_oisst_3d", "era5_sst_3d", "jwst_smacs0723_nircam_3d"] {
        if let Some(ds) = datasets.iter().find(|d| d.meta.name == ds_name) {
            for localized in [true, false] {
                for &f_fine in &[0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50] {
                    escape_refinement.push(eval_sparse_roi_methods(ds, 3, f_fine, localized));
                }
            }
        }
    }

    let mut tot_lpd_bits = 0usize;
    let mut tot_esc_saved_bits = 0usize;
    for &ds in &sigma_ds {
        let dtype = ds.arr.dtype;
        let shape = &ds.arr.shape;
        let n: usize = shape.iter().product();
        let raw_full = unpack_raw_elements(&ds.arr.data, dtype, n).unwrap();
        let valid_full: Vec<bool> = raw_full
            .iter()
            .map(|&r| !ds.nodata.is_nodata_raw(dtype, r))
            .collect();
        let max_err_full = expand_max_error_map(ds, 0.25);
        let map = ds.sigma_map.as_ref().unwrap();
        let mut cfg_d = EncodeConfig::lpcodecd_default();
        cfg_d.num_threads = 18;
        cfg_d.nodata = ds.nodata;
        cfg_d.dither_mode = DitherMode::Seeded([1, 2, 3, 4]);
        let (enc_d, _) = encode_array_noise_sigma_map_with_policy(
            &ds.arr.data,
            dtype,
            shape,
            &cfg_d,
            &map.le_bytes,
            &map.shape,
            0.5,
            InvalidMapEntryPolicy::Lossless,
        )
        .unwrap();
        tot_lpd_bits += enc_d.len() * 8;
        if let Some(sm) = build_chunk_step_map(
            dtype,
            shape,
            &map.shape,
            &max_err_full,
            &raw_full,
            &valid_full,
            false,
        ) {
            let sc_shape = compute_subchunk_shape(shape, 16384);
            let (_, _, _, out_mask, _, _) = run_chunk_step_map_codec(
                &raw_full,
                dtype,
                shape,
                ds.nodata,
                &sc_shape,
                [1, 2, 3, 4],
                &sm,
                Some(&max_err_full),
                None,
            );
            let finite_pos_outliers = (0..n)
                .filter(|&i| out_mask[i] && max_err_full[i].is_finite() && max_err_full[i] > 0.0)
                .count();
            let save_per_pt = (dtype.bit_width() as usize).saturating_sub(6);
            tot_esc_saved_bits += finite_pos_outliers * save_per_pt;
        }
    }
    let escape_on_real_sigma_gain_pct = if tot_lpd_bits > 0 {
        100.0 * (tot_esc_saved_bits as f64) / (tot_lpd_bits as f64)
    } else {
        0.0
    };

    // ---------------------------------------------------------------------
    // Part 5: Production Unclipped Rail Stencil Under Wide `decode_array_as` (`u8 -> f32`, `int4 -> bf16`)
    // ---------------------------------------------------------------------
    let mut rail_bias = Vec::new();
    {
        // `uint8 -> float32` (`step = 15`, `max_error = 7.0`, `4096` draws per level `0..=255`):
        let draws = 4096usize;
        let step = 15u64;
        let half = 7i64;
        let mut max_interior_bias = 0.0f64;
        let mut max_clamped_rail_bias = 0.0f64;
        let mut max_wide_rail_bias = 0.0f64;
        let mut cfg = EncodeConfig::lpcodecd_default();
        cfg.tolerance = Tolerance::Absolute { max_error: 7.0 };
        cfg.dither_mode = DitherMode::Seeded([0x31, 0x41, 0x59, 0x26]);
        for x in 0..=255u8 {
            let buf = vec![x; draws];
            let (enc, _) = encode_array(&buf, Dtype::U8, &[draws], &cfg).unwrap();
            let dec_nat = decode_array(&enc, draws).unwrap();
            let dec_wide =
                decode_array_as(&enc, DecodeOutputSpec::new(Dtype::F32), draws).unwrap();
            let sum_nat: f64 = dec_nat
                .data
                .iter()
                .map(|&b| (b as f64) - (x as f64))
                .sum();
            let mut sum_wide = 0.0f64;
            for i in 0..draws {
                let fv =
                    f32::from_le_bytes(dec_wide.data[4 * i..4 * i + 4].try_into().unwrap()) as f64;
                sum_wide += fv - (x as f64);
            }
            let bc = (sum_nat / (draws as f64)).abs();
            let bw = (sum_wide / (draws as f64)).abs();
            if (x as i64) >= half && (x as i64) <= 255 - half {
                max_interior_bias = max_interior_bias.max(bc);
            }
            max_clamped_rail_bias = max_clamped_rail_bias.max(bc);
            max_wide_rail_bias = max_wide_rail_bias.max(bw);
        }
        rail_bias.push(RailBiasRow {
            dtype: "uint8 -> float32 (production decode_array_as)".into(),
            step,
            max_interior_bias,
            max_rail_bias_native_clamped: max_clamped_rail_bias,
            max_rail_bias_wide_unclipped: max_wide_rail_bias,
        });

        // `int4 -> bfloat16` (`step = 3`, `max_error = 1.0`, `4096` draws per level `-8..=7`):
        let mut max_int4_interior = 0.0f64;
        let mut max_int4_clamped = 0.0f64;
        let mut max_int4_wide = 0.0f64;
        let mut cfg4 = EncodeConfig::lpcodecd_default();
        cfg4.tolerance = Tolerance::Absolute { max_error: 1.0 };
        cfg4.dither_mode = DitherMode::Seeded([0x27, 0x18, 0x28, 0x18]);
        for x in -8..=7i64 {
            let vals = vec![x; draws];
            let pk = pack_int_elements(&vals, Dtype::IntBits(4)).unwrap();
            let (enc, _) = encode_array(&pk, Dtype::IntBits(4), &[draws], &cfg4).unwrap();
            let dec_i8_clamped = decode_array(&enc, draws).unwrap();
            let nat_raw = unpack_raw_elements(&dec_i8_clamped.data, Dtype::IntBits(4), draws).unwrap();
            let sum_nat: f64 = nat_raw
                .iter()
                .map(|&r| (int_raw_to_signed(Dtype::IntBits(4), r) as f64) - (x as f64))
                .sum();
            let dec_wide =
                decode_array_as(&enc, DecodeOutputSpec::new(Dtype::BF16), draws).unwrap();
            let mut sum_wide = 0.0f64;
            for i in 0..draws {
                let u = u16::from_le_bytes([dec_wide.data[2 * i], dec_wide.data[2 * i + 1]]);
                let fv = f32::from_bits((u as u32) << 16) as f64;
                sum_wide += fv - (x as f64);
            }
            let bc = (sum_nat / (draws as f64)).abs();
            let bw = (sum_wide / (draws as f64)).abs();
            if x >= -7 && x <= 6 {
                max_int4_interior = max_int4_interior.max(bc);
            }
            max_int4_clamped = max_int4_clamped.max(bc);
            max_int4_wide = max_int4_wide.max(bw);
        }
        rail_bias.push(RailBiasRow {
            dtype: "int4 -> bfloat16 (production decode_array_as)".into(),
            step: 3,
            max_interior_bias: max_int4_interior,
            max_rail_bias_native_clamped: max_int4_clamped,
            max_rail_bias_wide_unclipped: max_int4_wide,
        });
    }

    let report = TrackAClosureReport {
        host_specs,
        multiscale_summaries,
        per_dataset_025sigma,
        seam_and_integrity,
        hetero_multigen_retile,
        shot_compand,
        escape_refinement,
        escape_on_real_sigma_gain_pct,
        rail_bias,
    };

    print_and_write_report(&report, json_out, markdown_out);
}

fn print_and_write_report(
    rep: &TrackAClosureReport,
    json_out: Option<&Path>,
    md_out: Option<&Path>,
) {
    let mut md = String::new();
    let _ = writeln!(
        md,
        "# `LPCodecD` Track A Closure Study: Unified Chunk-Global `ChunkLossySpec`, $C^0$ Shot-Noise Companding & Escape Refinement\n"
    );
    let _ = writeln!(md, "- **Host:** `{}`", rep.host_specs);
    let _ = writeln!(
        md,
        "- **Reproduce:** `cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode track-a --json-out docs/experiments/track_a_closure.json --markdown-out docs/experiments/track_a_closure.md`\n"
    );

    let _ = writeln!(
        md,
        "## 1. Multi-Scale (`16,384` / `2,048` / `512` Tiles) Evaluation Across All 30 `sigma/` Datasets\n"
    );
    let _ = writeln!(
        md,
        "| Subset | Tier | Tile Scale | `FlatChunk` (`GVOL` / gm) | `LPCodec1` Per-Subchunk (`GVOL` / gm) | **`LPCodecD` `ChunkLossySpec`** (`GVOL` / gm) | W / T / L vs `LPCodec1` | Mean Spec `b/el` |"
    );
    let _ = writeln!(
        md,
        "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |"
    );
    for r in &rep.multiscale_summaries {
        let _ = writeln!(
            md,
            "| `{}` | `{}` | `{}` | `{:.2}×` (`{:.2}×`) | `{:.2}×` (`{:.2}×`) | **`{:.2}×` (`{:.2}×`)** | `{}W / {}T / {}L` | `{:.4}` |",
            r.subset,
            r.tier,
            r.sc_target,
            r.flat_chunk_gvol_cr,
            r.flat_chunk_gm_cr,
            r.lpcodec1_subchunk_gvol_cr,
            r.lpcodec1_subchunk_gm_cr,
            r.lpcodecd_chunk_spec_gvol_cr,
            r.lpcodecd_chunk_spec_gm_cr,
            r.wins_lpcodecd_vs_lp1,
            r.ties_lpcodecd_vs_lp1,
            r.losses_lpcodecd_vs_lp1,
            r.mean_step_spec_bpe
        );
    }

    let _ = writeln!(
        md,
        "\n## 2. Sub-Chunk Boundary Variance Jumps (`Quant RMS Jump`), Seam `BGER`, & `AC₁` (`±0.50σ`)\n"
    );
    let _ = writeln!(
        md,
        "| Dataset | Tile Scale | Method | Ratio | Spec (`b/el`) | `max(∣e∣/e_max)` | Violations | `norm AC₁` | `Corr(X, E)` | **Tile-Border RMS Jump** | `Seam BGER` |"
    );
    let _ = writeln!(
        md,
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );
    for r in &rep.seam_and_integrity {
        let _ = writeln!(
            md,
            "| `{}` | `{}` | `{}` | `{:.2}×` | `{:.4}` | `{:.3}×` | `{}` | `{:+.4}` | `{:+.4}` | **`{:.3}×`** | `{:.3}` |",
            r.dataset,
            r.sc_target,
            r.method,
            r.cr,
            r.step_sideband_bpe,
            r.max_over_bound,
            r.violation_count,
            r.norm_ac1,
            r.corr_x_norm_e,
            r.tile_border_rms_jump,
            r.seam_bger
        );
    }

    let _ = writeln!(
        md,
        "\n## 3. 10-Generation Production Decode-Blind Arbitrary-Shape Re-Tiling (`reencode_preserving_dither`) on Heteroscedastic `sigma_map` Chunks\n"
    );
    let _ = writeln!(
        md,
        "| Dataset | Chosen `ChunkLossySpec` | Gen | Tile Shape | Drift vs Gen 1 | Violations vs Orig | `LPCodecD` Bytes | `FlatChunk` Fallback Bytes |"
    );
    let _ = writeln!(
        md,
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |"
    );
    for r in &rep.hetero_multigen_retile {
        if matches!(r.generation, 1 | 2 | 5 | 10) {
            let _ = writeln!(
                md,
                "| `{}` | `{}` | `{}` | `{:?}` | **`{:.6}`** | `{}` | `{}` | `{}` |",
                r.dataset,
                r.chosen_spec,
                r.generation,
                r.sc_shape,
                r.lpcodecd_max_drift_vs_g1,
                r.lpcodecd_viol_vs_orig,
                r.lpcodecd_bytes,
                r.flat_fallback_bytes
            );
        }
    }

    let _ = writeln!(
        md,
        "\n## 4. Exact FPU-Free $C^0$ Piecewise-Dyadic Read+Shot-Noise Companding (`Tolerance::AbsAndRel`)\n"
    );
    let _ = writeln!(
        md,
        "| Dataset | Tile Scale | Bright Tail | `FlatReadFloor` | `PureRel` | `RawShotWords` | **`LPCodecD` $C^0$ `PiecewiseDyadic`** | Bytes vs `RawShotWords` | `AC₁` | 10-Gen Drift |"
    );
    let _ = writeln!(
        md,
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );
    for r in &rep.shot_compand {
        let _ = writeln!(
            md,
            "| `{}` | `{}` | `{:.1}%` | `{:.2}×` | `{:.2}×` | `{:.2}×` | **`{:.2}×`** | **`{:+.2}%`** | `{:+.4}` | `{:.6}` |",
            r.dataset,
            r.sc_target,
            r.bright_tail_pct,
            r.flat_abs_cr,
            r.pure_rel_cr,
            r.raw_shot_words_cr,
            r.lpcodecd_piecewise_dyadic_cr,
            r.bytes_delta_vs_shot_words_pct,
            r.ac1,
            r.multigen10_drift
        );
    }

    let _ = writeln!(
        md,
        "\n## 5. Sparse ROI & Bit-Plane Escape Refinement (`P = 3`, `8×` Finer ROI)\n"
    );
    let _ = writeln!(
        md,
        "- **Max theoretical additional gain of `Escape-ExplicitTier` on top of `ChunkLossySpec + pt_words` across all 30 real `sigma/` arrays (`±0.25σ`):** **`{:.4}%`** of compressed bits.\n",
        rep.escape_on_real_sigma_gain_pct
    );
    let _ = writeln!(
        md,
        "| Dataset | ROI Pattern | `f_fine` | `TileMin` (`b/el`) | `Outlier-PtWords` (`b/el`) | `Escape-ShiftedCoset` (`b/el`) | **`Escape-ExplicitTier`** (`b/el`) | Winner |"
    );
    let _ = writeln!(
        md,
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |"
    );
    for r in &rep.escape_refinement {
        if r.dataset == "noaa_oisst_3d"
            || (r.roi_kind == "localized_roi" && (r.f_fine_pct - 5.0).abs() < 2.0)
        {
            let _ = writeln!(
                md,
                "| `{}` | `{}` | `{:.2}%` | `{:.2}` | `{:.2}` | `{:.2}` | **`{:.2}`** | `{}` |",
                r.dataset,
                r.roi_kind,
                r.f_fine_pct,
                r.tile_min_bpe,
                r.outlier_pt_bpe,
                r.escape_shifted_coset_bpe,
                r.escape_explicit_tier_bpe,
                r.best_method
            );
        }
    }

    let _ = writeln!(
        md,
        "\n## 6. Unclipped Boundary Dither Stencil Under Production Wide `decode_array_as`\n"
    );
    let _ = writeln!(
        md,
        "| Cast | Odd Step | Max Interior Bias | Native-Clamped Rail Bias | **Wide `decode_array_as` Rail Bias** |"
    );
    let _ = writeln!(md, "| :--- | ---: | ---: | ---: | ---: |");
    for r in &rep.rail_bias {
        let _ = writeln!(
            md,
            "| `{}` | `{}` | `{:.5}` | `{:.5}` | **`{:.5}`** |",
            r.dtype,
            r.step,
            r.max_interior_bias,
            r.max_rail_bias_native_clamped,
            r.max_rail_bias_wide_unclipped
        );
    }

    println!("\n{md}");
    if let Some(jp) = json_out {
        fs::write(jp, serde_json::to_string_pretty(rep).unwrap()).expect("write json");
    }
    if let Some(mp) = md_out {
        fs::write(mp, md).expect("write md");
    }
}

