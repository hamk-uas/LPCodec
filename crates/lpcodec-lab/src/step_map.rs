//! Chunk-global lossy lattice & spatially varying step-map specifications (`ChunkLossySpec`)
//! for `LPCodecD`:
//! - Uniform chunk lattices (`IntUniform`, `FloatAbsUniform`, `FloatRel`),
//! - Exact FPU-free $C^0$ piecewise-dyadic read-plus-shot-noise companding (`FloatShotCompand`),
//! - Chunk-global exact 1D per-slice step tables (`ExactSlicesInt`, `ExactSlicesFloat`),
//! - Chunk-global $C^0$ multilinear `Q4` (`1/16`-octave) knot step maps (`SmoothKnotInt`, `SmoothKnotFloat`).
//!
//! Storing `ChunkLossySpec` once in the chunk header eliminates repeated per-subchunk step headers
//! (cutting sub-chunk lossy framing to `4` bits even on `512`-element partial-read tiles), eliminates
//! rectangular sub-chunk variance seams on smooth $\sigma(\mathbf{g})$ fields, and guarantees
//! `0.000000`-drift decode-blind arbitrary-shape re-tiling (`reencode_preserving_dither`) across
//! all lossy modes.

use crate::bitstream::{BitReader, BitWriter};
use crate::categorical::ChunkCategoricalDict;
use crate::dither::select_float_dither_scale;
use crate::dtype::{
    Dtype, NodataValue, checked_num_elements, raw_float_is_finite, raw_float_to_f64,
    read_raw_element,
};
use crate::error::LpcodecError;
use crate::float_map::soft_ieee_mul_i64;
use crate::nd::Effort;
use crate::order::compute_strides;
use crate::quant::{Tolerance, int_odd_step_for_max_error};
use crate::subexp::{
    read_signed_subexp, read_unsigned_subexp, write_signed_subexp, write_unsigned_subexp,
};

const SPEC_TAG_INT_UNIFORM: u64 = 0;
const SPEC_TAG_FLOAT_ABS_UNIFORM: u64 = 1;
const SPEC_TAG_FLOAT_REL: u64 = 2;
const SPEC_TAG_FLOAT_SHOT_COMPAND: u64 = 3;
const SPEC_TAG_EXACT_SLICES_INT: u64 = 4;
const SPEC_TAG_EXACT_SLICES_FLOAT: u64 = 5;
const SPEC_TAG_SMOOTH_KNOT_INT: u64 = 6;
const SPEC_TAG_SMOOTH_KNOT_FLOAT: u64 = 7;

/// Per-axis knot topology for chunk-global $C^0$ multilinear step maps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisKnotMode {
    /// Constant along this axis (`knot_len = 1`, `0` interpolation ops).
    Broadcast = 0,
    /// Exact per-slice (`knot_len = shape[d]`, e.g. spectral channels, filters, detector panels).
    ExactSlice = 1,
    /// $C^0$ tent-interpolated knot every `8` samples (`knot_len = (shape[d] - 1) / 8 + 2`).
    SmoothM8 = 2,
    /// $C^0$ tent-interpolated knot every `16` samples (`knot_len = (shape[d] - 1) / 16 + 2`).
    SmoothM16 = 3,
}

impl AxisKnotMode {
    #[inline]
    pub const fn from_u64(v: u64) -> Option<Self> {
        match v {
            0 => Some(Self::Broadcast),
            1 => Some(Self::ExactSlice),
            2 => Some(Self::SmoothM8),
            3 => Some(Self::SmoothM16),
            _ => None,
        }
    }

    #[inline]
    pub const fn knot_len(self, dim_len: usize) -> usize {
        match self {
            Self::Broadcast => 1,
            Self::ExactSlice => {
                if dim_len == 0 {
                    1
                } else {
                    dim_len
                }
            }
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

/// Chunk-global lossy quantization lattice specification stored once in `LPCodecD` chunk headers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkLossySpec {
    IntUniform {
        step: u64,
    },
    FloatAbsUniform {
        scale_sub_bits: u64,
        b_bits: u32,
    },
    FloatRel {
        keepbits: u32,
        unsigned_zero: bool,
    },
    FloatShotCompand {
        scale_sub_bits: u64,
        b_bits: u32,
        keepbits: u32,
        q_knee: i64,
    },
    ExactSlicesInt {
        axis: usize,
        steps: Vec<u64>,
    },
    ExactSlicesFloat {
        axis: usize,
        scales: Vec<Option<(u64, u32)>>,
    },
    SmoothKnotInt {
        axis_modes: Vec<AxisKnotMode>,
        knot_shape: Vec<usize>,
        knot_strides: Vec<usize>,
        knots: Vec<u8>,
        base_half: u64,
    },
    SmoothKnotFloat {
        axis_modes: Vec<AxisKnotMode>,
        knot_shape: Vec<usize>,
        knot_strides: Vec<usize>,
        knots: Vec<u8>,
        base_sbits: u64,
        b_bits: u32,
    },
}

/// Strictly monotonic FPU-free `1/16`-octave (`Q4`) float sub-step bit pattern:
/// `sbits(L) = base_sbits + (L << (m - 4))`, carrying cleanly into the IEEE-754 exponent every `+16` steps.
#[inline]
pub fn float_q4_sbits(dtype: Dtype, base_sbits: u64, level: u8) -> u64 {
    let m = dtype.mantissa_bits();
    let exp_mask = (1u64 << dtype.exp_bits()) - 1;
    let max_normal = ((exp_mask - 2) << m) | ((1u64 << m) - 1);
    (base_sbits + ((level as u64) << (m - 4))).min(max_normal)
}

#[inline]
pub fn float_q4_step_f64(dtype: Dtype, base_sbits: u64, b_bits: u32, level: u8) -> f64 {
    let sbits = float_q4_sbits(dtype, base_sbits, level);
    raw_float_to_f64(dtype, sbits) * ((1u64 << (b_bits + 1)) as f64)
}

/// Strictly monotonic FPU-free integer odd step `2 * h(L) + 1`:
/// - `level == 0` -> `step = 1` (exact lossless),
/// - When `base_half <= 1`: `1 <= level < 32` maps 1-to-1 to `h = level` (`step = 3, 5, ..., 63`),
///   and `level >= 32` steps in `1/16`-octaves `(16 + r) << (k + 1)` (`h = 32 .. 507,904`),
/// - When `base_half >= 16`: `level >= 1` maps to `((base_half * (16 + r)) << k) >> 4`.
#[inline]
pub fn int_q4_step(dtype: Dtype, base_half: u64, level: u8) -> u64 {
    if level == 0 {
        return 1;
    }
    let max_h = (dtype.width_mask() / 2).max(1) as u128;
    let h = if base_half <= 1 {
        if level < 32 {
            (level as u128).min(max_h)
        } else {
            let u = (level - 16) as u32;
            let k = (u >> 4) - 1;
            let r = (u & 15) as u128;
            ((16 + r) << (k + 1)).min(max_h)
        }
    } else {
        let u = (level - 1) as u32;
        let k = u >> 4;
        let r = (u & 15) as u128;
        if k >= 64 {
            max_h
        } else {
            ((((base_half as u128) * (16 + r)) << k) >> 4).min(max_h)
        }
    } as u64;
    if h == 0 {
        1
    } else {
        h.saturating_mul(2).saturating_add(1).min(dtype.width_mask())
    }
}

/// Exact FPU-free $C^0$ odd-symmetric piecewise-dyadic read-plus-shot-noise reconstruction:
/// - `u_odd = 2 * ((r64 >> (64 - b_bits)) as i64) + 1 - (1 << b_bits)` (`u_q8` known pre-decode!)
/// - Linear core `|num| <= (q_knee << (b_bits + 1))`: `soft_ieee_mul_i64(num, scale_sub_bits, dtype)`
/// - Logarithmic shot-noise tail `|num| > knee_num`: `sign | (x_knee_raw + ((excess << drop) >> (b_bits + 1)))`
#[inline]
pub fn compand_dither_recon_raw(
    dtype: Dtype,
    q: i64,
    scale_sub_bits: u64,
    b_bits: u32,
    drop: u32,
    q_knee: i64,
    x_knee_raw: u64,
    use_dither: bool,
    r64: u64,
) -> u64 {
    let u_odd = if use_dither {
        let two_b = 1i64 << b_bits;
        let d_top = (r64 >> (64 - b_bits)) as i64;
        2 * d_top + 1 - two_b
    } else {
        0
    };
    let num: i128 = ((q as i128) << (b_bits + 1)) - (u_odd as i128);
    let knee_num: u128 = (q_knee.unsigned_abs() as u128) << (b_bits + 1);
    let abs_num = num.unsigned_abs();
    if abs_num <= knee_num {
        soft_ieee_mul_i64(num as i64, scale_sub_bits, dtype)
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
        let sh_b1 = b_bits + 1;
        let mag_add = if drop >= sh_b1 {
            let lsh = drop - sh_b1;
            if excess > (max_finite_mag as u128) >> lsh {
                max_finite_mag
            } else {
                (excess << lsh) as u64
            }
        } else {
            (excess >> (sh_b1 - drop)).min(max_finite_mag as u128) as u64
        };
        sign | x_knee_raw.saturating_add(mag_add).min(max_finite_mag)
    }
}

/// Select `(scale_sub_bits, b_bits, step0, q_knee, x_knee_raw)` for `Tolerance::AbsAndRel`.
pub fn select_shot_compand_params(
    dtype: Dtype,
    max_abs_error: f64,
    keepbits: u32,
) -> Option<(u64, u32, f64, i64, u64)> {
    let m = dtype.mantissa_bits();
    if !dtype.is_float() || keepbits >= m || !(max_abs_error > 0.0) || !max_abs_error.is_finite() {
        return None;
    }
    let exp_mask = (1u64 << dtype.exp_bits()) - 1;
    let (scale_sub_bits, b_bits, step0) = select_float_dither_scale(dtype, max_abs_error)?;
    let max_rel = 1.0 / (2.0_f64.powi((keepbits as i32) + 1) + 1.0);
    let mag_mask = (1u64 << (dtype.bit_width() - 1)) - 1;

    for exp_knee in 2..(exp_mask - 1) {
        let x_oct = raw_float_to_f64(dtype, exp_knee << m);
        if max_rel * x_oct >= max_abs_error {
            let qk_f = (x_oct / step0).ceil().max(1.0);
            if qk_f.is_finite() && qk_f < ((1i64 << 38) as f64) {
                let q_knee = qk_f as i64;
                let knee_num = q_knee << (b_bits + 1);
                let x_knee_raw = soft_ieee_mul_i64(knee_num, scale_sub_bits, dtype) & mag_mask;
                return Some((scale_sub_bits, b_bits, step0, q_knee, x_knee_raw));
            }
        }
    }
    None
}

/// Pure-integer evaluation of $\hat{L}(\mathbf{g}) = \lfloor \sum_{\mathbf{v}} w_{\mathbf{v}} L_{\mathbf{K}+\mathbf{v}} / \prod M_d \rfloor$.
#[inline]
pub fn eval_smooth_knot_level_at(
    axis_modes: &[AxisKnotMode],
    knot_shape: &[usize],
    knot_strides: &[usize],
    knots: &[u8],
    g_coord: &[usize],
) -> u8 {
    let ndim = axis_modes.len();
    let mut active_frac: [(usize, u32, u32); 16] = [(0, 0, 0); 16];
    let mut n_interp = 0usize;
    let mut base_knot_idx = 0usize;
    let mut total_shift = 0u32;

    for d in 0..ndim {
        let gd = g_coord[d];
        let kd = match axis_modes[d] {
            AxisKnotMode::Broadcast => 0,
            AxisKnotMode::ExactSlice => gd.min(knot_shape[d] - 1),
            AxisKnotMode::SmoothM8 => {
                if knot_shape[d] <= 1 {
                    0
                } else {
                    let k = (gd >> 3).min(knot_shape[d] - 2);
                    let f = if (gd >> 3) >= knot_shape[d] - 1 {
                        8
                    } else {
                        (gd & 7) as u32
                    };
                    if n_interp < 12 {
                        active_frac[n_interp] = (knot_strides[d], 8 - f, f);
                        n_interp += 1;
                        total_shift += 3;
                    }
                    k
                }
            }
            AxisKnotMode::SmoothM16 => {
                if knot_shape[d] <= 1 {
                    0
                } else {
                    let k = (gd >> 4).min(knot_shape[d] - 2);
                    let f = if (gd >> 4) >= knot_shape[d] - 1 {
                        16
                    } else {
                        (gd & 15) as u32
                    };
                    if n_interp < 12 {
                        active_frac[n_interp] = (knot_strides[d], 16 - f, f);
                        n_interp += 1;
                        total_shift += 4;
                    }
                    k
                }
            }
        };
        base_knot_idx += kd * knot_strides[d];
    }

    if n_interp == 0 {
        return knots[base_knot_idx];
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
        acc += w * (knots[idx] as u64);
    }
    (acc >> total_shift) as u8
}

/// Append `len_in` evaluated `SmoothKnot` levels along axis `d_in` starting at `g_coord_base`
/// (`g_coord_base[d_in] .. g_coord_base[d_in] + len_in`), matching `eval_smooth_knot_level_at` bit-for-bit.
#[inline]
pub fn eval_smooth_knot_row_append(
    axis_modes: &[AxisKnotMode],
    knot_shape: &[usize],
    knot_strides: &[usize],
    knots: &[u8],
    g_coord_base: &[usize],
    d_in: usize,
    len_in: usize,
    out: &mut Vec<u8>,
) {
    let ndim = axis_modes.len();
    if len_in == 0 {
        return;
    }
    if ndim > 12 {
        let mut gc = g_coord_base.to_vec();
        let g0 = g_coord_base[d_in];
        for j in 0..len_in {
            gc[d_in] = g0 + j;
            out.push(eval_smooth_knot_level_at(
                axis_modes,
                knot_shape,
                knot_strides,
                knots,
                &gc,
            ));
        }
        return;
    }

    let mut outer_frac: [(usize, u64, u64); 12] = [(0, 0, 0); 12];
    let mut n_outer = 0usize;
    let mut outer_base_idx = 0usize;
    let mut outer_shift = 0u32;

    for d in 0..ndim {
        if d == d_in {
            continue;
        }
        let gd = g_coord_base[d];
        let kd = match axis_modes[d] {
            AxisKnotMode::Broadcast => 0,
            AxisKnotMode::ExactSlice => gd.min(knot_shape[d] - 1),
            AxisKnotMode::SmoothM8 => {
                if knot_shape[d] <= 1 {
                    0
                } else {
                    let k = (gd >> 3).min(knot_shape[d] - 2);
                    let f = if (gd >> 3) >= knot_shape[d] - 1 {
                        8u64
                    } else {
                        (gd & 7) as u64
                    };
                    outer_frac[n_outer] = (knot_strides[d], 8 - f, f);
                    n_outer += 1;
                    outer_shift += 3;
                    k
                }
            }
            AxisKnotMode::SmoothM16 => {
                if knot_shape[d] <= 1 {
                    0
                } else {
                    let k = (gd >> 4).min(knot_shape[d] - 2);
                    let f = if (gd >> 4) >= knot_shape[d] - 1 {
                        16u64
                    } else {
                        (gd & 15) as u64
                    };
                    outer_frac[n_outer] = (knot_strides[d], 16 - f, f);
                    n_outer += 1;
                    outer_shift += 4;
                    k
                }
            }
        };
        outer_base_idx += kd * knot_strides[d];
    }

    let outer_combos = 1usize << n_outer;
    let mut outer_corners: [(usize, u64); 64] = [(0, 0); 64];
    if outer_combos > 64 {
        let mut gc = g_coord_base.to_vec();
        let g0 = g_coord_base[d_in];
        for j in 0..len_in {
            gc[d_in] = g0 + j;
            out.push(eval_smooth_knot_level_at(
                axis_modes,
                knot_shape,
                knot_strides,
                knots,
                &gc,
            ));
        }
        return;
    }
    for (mask, slot) in outer_corners.iter_mut().enumerate().take(outer_combos) {
        let mut idx = outer_base_idx;
        let mut w = 1u64;
        for (a, &(st, w0, w1)) in outer_frac.iter().enumerate().take(n_outer) {
            if ((mask >> a) & 1) == 0 {
                w *= w0;
            } else {
                idx += st;
                w *= w1;
            }
        }
        *slot = (idx, w);
    }

    let g0 = g_coord_base[d_in];
    let ks_in = knot_shape[d_in];
    let st_in = knot_strides[d_in];

    match axis_modes[d_in] {
        AxisKnotMode::Broadcast => {
            let mut s = 0u64;
            for &(idx, w) in &outer_corners[..outer_combos] {
                s += w * (knots[idx] as u64);
            }
            let lv = (s >> outer_shift) as u8;
            out.resize(out.len() + len_in, lv);
        }
        AxisKnotMode::ExactSlice => {
            if n_outer == 0 {
                for j in 0..len_in {
                    let kd = (g0 + j).min(ks_in - 1);
                    out.push(knots[outer_base_idx + kd * st_in]);
                }
            } else {
                for j in 0..len_in {
                    let off = (g0 + j).min(ks_in - 1) * st_in;
                    let mut s = 0u64;
                    for &(idx, w) in &outer_corners[..outer_combos] {
                        s += w * (knots[idx + off] as u64);
                    }
                    out.push((s >> outer_shift) as u8);
                }
            }
        }
        AxisKnotMode::SmoothM8 | AxisKnotMode::SmoothM16 => {
            if ks_in <= 1 {
                let mut s = 0u64;
                for &(idx, w) in &outer_corners[..outer_combos] {
                    s += w * (knots[idx] as u64);
                }
                let lv = (s >> outer_shift) as u8;
                out.resize(out.len() + len_in, lv);
            } else {
                let (m_val, m_sh): (u64, u32) =
                    if matches!(axis_modes[d_in], AxisKnotMode::SmoothM8) {
                        (8, 3)
                    } else {
                        (16, 4)
                    };
                let tot_sh = outer_shift + m_sh;
                let mut cached_k = usize::MAX;
                let mut s0 = 0u64;
                let mut s1 = 0u64;
                for j in 0..len_in {
                    let gd = g0 + j;
                    let rk = gd >> m_sh;
                    let (k, f) = if rk >= ks_in - 1 {
                        (ks_in - 2, m_val)
                    } else {
                        (rk, (gd as u64) & (m_val - 1))
                    };
                    if k != cached_k {
                        cached_k = k;
                        let off0 = k * st_in;
                        let off1 = off0 + st_in;
                        s0 = 0;
                        s1 = 0;
                        for &(idx, w) in &outer_corners[..outer_combos] {
                            s0 += w * (knots[idx + off0] as u64);
                            s1 += w * (knots[idx + off1] as u64);
                        }
                    }
                    out.push((((m_val - f) * s0 + f * s1) >> tot_sh) as u8);
                }
            }
        }
    }
}

/// Evaluate a sub-chunk's per-element `SmoothKnot` levels at `(origin, sc_shape)` directly in `plan_perm` order.
pub fn eval_subchunk_knot_levels_perm(
    axis_modes: &[AxisKnotMode],
    knot_shape: &[usize],
    knot_strides: &[usize],
    knots: &[u8],
    origin: &[usize],
    sc_shape: &[usize],
    plan_perm: &[usize],
) -> Vec<u8> {
    let ndim = sc_shape.len();
    let n: usize = sc_shape.iter().product();
    if n == 0 {
        return Vec::new();
    }
    if ndim == 0 {
        return vec![knots[0]];
    }
    let d_in = plan_perm[ndim - 1];
    let row_len = sc_shape[d_in];
    let outer_rows = n / row_len;
    let outer_ndim = ndim - 1;

    let mut out = Vec::with_capacity(n);
    let mut perm_c = [0usize; 16];
    let mut g_coord: Vec<usize> = origin.to_vec();

    for _ in 0..outer_rows {
        g_coord[d_in] = origin[d_in];
        for p in 0..outer_ndim {
            let ax = plan_perm[p];
            g_coord[ax] = origin[ax] + perm_c[p];
        }
        eval_smooth_knot_row_append(
            axis_modes,
            knot_shape,
            knot_strides,
            knots,
            &g_coord,
            d_in,
            row_len,
            &mut out,
        );
        for p in (0..outer_ndim).rev() {
            perm_c[p] += 1;
            if perm_c[p] < sc_shape[plan_perm[p]] {
                break;
            }
            perm_c[p] = 0;
        }
    }
    out
}

impl ChunkLossySpec {
    /// Serialize `self` into `writer` (plus an optional byte-aligned knot payload appended after `writer.finish()`).
    pub fn write(&self, writer: &mut BitWriter, dtype: Dtype) -> Result<Option<Vec<u8>>, LpcodecError> {
        match self {
            Self::IntUniform { step } => {
                writer.write_bits(SPEC_TAG_INT_UNIFORM, 3);
                let k_half = step.saturating_sub(1) / 2;
                write_unsigned_subexp(writer, k_half.saturating_sub(1), 2, 63);
                Ok(None)
            }
            Self::FloatAbsUniform {
                scale_sub_bits,
                b_bits,
            } => {
                writer.write_bits(SPEC_TAG_FLOAT_ABS_UNIFORM, 3);
                writer.write_bits(*scale_sub_bits & dtype.width_mask(), dtype.bit_width());
                writer.write_bits((*b_bits - 1) as u64, 4);
                Ok(None)
            }
            Self::FloatRel {
                keepbits,
                unsigned_zero,
            } => {
                writer.write_bits(SPEC_TAG_FLOAT_REL, 3);
                writer.write_bits(*keepbits as u64, 6);
                writer.write_bit(*unsigned_zero);
                Ok(None)
            }
            Self::FloatShotCompand {
                scale_sub_bits,
                b_bits,
                keepbits,
                q_knee,
            } => {
                writer.write_bits(SPEC_TAG_FLOAT_SHOT_COMPAND, 3);
                writer.write_bits(*scale_sub_bits & dtype.width_mask(), dtype.bit_width());
                writer.write_bits((*b_bits - 1) as u64, 4);
                writer.write_bits(*keepbits as u64, 6);
                write_unsigned_subexp(writer, (*q_knee).max(1) as u64 - 1, 8, 44);
                Ok(None)
            }
            Self::ExactSlicesInt { axis, steps } => {
                writer.write_bits(SPEC_TAG_EXACT_SLICES_INT, 3);
                writer.write_bits(*axis as u64, 4);
                if !steps.is_empty() {
                    let kh0 = (steps[0].saturating_sub(1) / 2) as i64;
                    write_signed_subexp(writer, kh0, 2, 63);
                    let mut prev = kh0;
                    for &st in &steps[1..] {
                        let kh = (st.saturating_sub(1) / 2) as i64;
                        let d = kh - prev;
                        if d == 0 {
                            writer.write_bit(false);
                        } else {
                            writer.write_bit(true);
                            write_signed_subexp(writer, d, 2, 64);
                        }
                        prev = kh;
                    }
                }
                Ok(None)
            }
            Self::ExactSlicesFloat { axis, scales } => {
                writer.write_bits(SPEC_TAG_EXACT_SLICES_FLOAT, 3);
                writer.write_bits(*axis as u64, 4);
                let all_some = scales.iter().all(|s| s.is_some());
                writer.write_bit(all_some);
                let first_b = scales.iter().find_map(|s| s.map(|(_, b)| b)).unwrap_or(12);
                let uniform_b = scales
                    .iter()
                    .all(|s| s.map_or(true, |(_, b)| b == first_b));
                writer.write_bit(uniform_b);
                if uniform_b {
                    writer.write_bits((first_b - 1) as u64, 4);
                }
                let mut prev_sb: Option<u64> = None;
                for sc in scales {
                    if !all_some {
                        writer.write_bit(sc.is_some());
                    }
                    if let Some((sb, bb)) = *sc {
                        let sb_m = sb & dtype.width_mask();
                        match prev_sb {
                            None => {
                                writer.write_bits(sb_m, dtype.bit_width());
                            }
                            Some(ps) => {
                                let d = (sb_m as i64).wrapping_sub(ps as i64);
                                if d == 0 {
                                    writer.write_bit(false);
                                } else {
                                    writer.write_bit(true);
                                    write_signed_subexp(writer, d, 4, 64);
                                }
                            }
                        }
                        prev_sb = Some(sb_m);
                        if !uniform_b {
                            writer.write_bits((bb - 1) as u64, 4);
                        }
                    }
                }
                Ok(None)
            }
            Self::SmoothKnotInt {
                axis_modes,
                knot_shape,
                knots,
                base_half,
                ..
            } => {
                writer.write_bits(SPEC_TAG_SMOOTH_KNOT_INT, 3);
                for &am in axis_modes {
                    writer.write_bits(am as u64, 2);
                }
                let is_bh1 = *base_half <= 1;
                writer.write_bit(is_bh1);
                if !is_bh1 {
                    write_unsigned_subexp(writer, *base_half - 16, 4, 56);
                }
                let knot_pkt = encode_knots_u8_lossless(knots, knot_shape)?;
                write_unsigned_subexp(writer, knot_pkt.len() as u64, 6, 28);
                Ok(Some(knot_pkt))
            }
            Self::SmoothKnotFloat {
                axis_modes,
                knot_shape,
                knots,
                base_sbits,
                b_bits,
                ..
            } => {
                writer.write_bits(SPEC_TAG_SMOOTH_KNOT_FLOAT, 3);
                for &am in axis_modes {
                    writer.write_bits(am as u64, 2);
                }
                writer.write_bits(*base_sbits & dtype.width_mask(), dtype.bit_width());
                writer.write_bits((*b_bits - 1) as u64, 4);
                let knot_pkt = encode_knots_u8_lossless(knots, knot_shape)?;
                write_unsigned_subexp(writer, knot_pkt.len() as u64, 6, 28);
                Ok(Some(knot_pkt))
            }
        }
    }

    /// Read `ChunkLossySpec` from `reader` (plus any byte-aligned `SmoothKnot` packet at the end of the header).
    /// Returns `(spec, optional_knot_pkt_len_after_header_alignment)`.
    pub fn read_header_meta(
        reader: &mut BitReader<'_>,
        dtype: Dtype,
        shape: &[usize],
    ) -> Result<(Self, Option<usize>), LpcodecError> {
        let tag = reader.read_bits(3)?;
        match tag {
            SPEC_TAG_INT_UNIFORM => {
                if dtype.is_float() {
                    return Err(LpcodecError::InvalidHeader("int_uniform spec on float chunk"));
                }
                let kh_m1 = read_unsigned_subexp(reader, 2, 63)?;
                let kh = kh_m1
                    .checked_add(1)
                    .ok_or(LpcodecError::InvalidHeader("int_uniform k_half overflow"))?;
                let step = kh
                    .checked_mul(2)
                    .and_then(|v| v.checked_add(1))
                    .ok_or(LpcodecError::InvalidHeader("int_uniform step overflow"))?
                    .min(dtype.width_mask());
                if step < 3 {
                    return Err(LpcodecError::InvalidHeader("int_uniform step < 3"));
                }
                Ok((Self::IntUniform { step }, None))
            }
            SPEC_TAG_FLOAT_ABS_UNIFORM => {
                if !dtype.is_float() {
                    return Err(LpcodecError::InvalidHeader(
                        "float_abs_uniform spec on integer chunk",
                    ));
                }
                let scale_sub_bits = reader.read_bits(dtype.bit_width())? & dtype.width_mask();
                let b_bits = (reader.read_bits(4)? as u32) + 1;
                validate_float_scale_bits(dtype, scale_sub_bits)?;
                Ok((
                    Self::FloatAbsUniform {
                        scale_sub_bits,
                        b_bits,
                    },
                    None,
                ))
            }
            SPEC_TAG_FLOAT_REL => {
                if !dtype.is_float() {
                    return Err(LpcodecError::InvalidHeader("float_rel spec on integer chunk"));
                }
                let keepbits = reader.read_bits(6)? as u32;
                if keepbits >= dtype.mantissa_bits() {
                    return Err(LpcodecError::InvalidHeader("float_rel keepbits >= m"));
                }
                let unsigned_zero = reader.read_bit()?;
                Ok((
                    Self::FloatRel {
                        keepbits,
                        unsigned_zero,
                    },
                    None,
                ))
            }
            SPEC_TAG_FLOAT_SHOT_COMPAND => {
                if !dtype.is_float() {
                    return Err(LpcodecError::InvalidHeader(
                        "float_shot_compand spec on integer chunk",
                    ));
                }
                let scale_sub_bits = reader.read_bits(dtype.bit_width())? & dtype.width_mask();
                let b_bits = (reader.read_bits(4)? as u32) + 1;
                let keepbits = reader.read_bits(6)? as u32;
                if keepbits >= dtype.mantissa_bits() {
                    return Err(LpcodecError::InvalidHeader(
                        "float_shot_compand keepbits >= m",
                    ));
                }
                validate_float_scale_bits(dtype, scale_sub_bits)?;
                let qk_m1 = read_unsigned_subexp(reader, 8, 44)?;
                let q_knee = (qk_m1 + 1).min(1u64 << 40) as i64;
                Ok((
                    Self::FloatShotCompand {
                        scale_sub_bits,
                        b_bits,
                        keepbits,
                        q_knee,
                    },
                    None,
                ))
            }
            SPEC_TAG_EXACT_SLICES_INT => {
                if dtype.is_float() {
                    return Err(LpcodecError::InvalidHeader(
                        "exact_slices_int spec on float chunk",
                    ));
                }
                let axis = reader.read_bits(4)? as usize;
                if axis >= shape.len() {
                    return Err(LpcodecError::InvalidHeader("exact_slices_int axis >= ndim"));
                }
                let c_len = shape[axis];
                let mut steps = Vec::with_capacity(c_len);
                if c_len > 0 {
                    let kh0 = read_signed_subexp(reader, 2, 63)?;
                    if kh0 < 0 {
                        return Err(LpcodecError::InvalidHeader("negative slice k_half"));
                    }
                    steps.push(k_half_to_step(dtype, kh0 as u64)?);
                    let mut prev = kh0;
                    for _ in 1..c_len {
                        let changed = reader.read_bit()?;
                        let kh = if !changed {
                            prev
                        } else {
                            let d = read_signed_subexp(reader, 2, 64)?;
                            prev.checked_add(d)
                                .ok_or(LpcodecError::InvalidHeader("slice k_half overflow"))?
                        };
                        if kh < 0 {
                            return Err(LpcodecError::InvalidHeader("negative slice k_half"));
                        }
                        steps.push(k_half_to_step(dtype, kh as u64)?);
                        prev = kh;
                    }
                }
                Ok((Self::ExactSlicesInt { axis, steps }, None))
            }
            SPEC_TAG_EXACT_SLICES_FLOAT => {
                if !dtype.is_float() {
                    return Err(LpcodecError::InvalidHeader(
                        "exact_slices_float spec on integer chunk",
                    ));
                }
                let axis = reader.read_bits(4)? as usize;
                if axis >= shape.len() {
                    return Err(LpcodecError::InvalidHeader(
                        "exact_slices_float axis >= ndim",
                    ));
                }
                let c_len = shape[axis];
                let all_some = reader.read_bit()?;
                let uniform_b = reader.read_bit()?;
                let common_b = if uniform_b {
                    (reader.read_bits(4)? as u32) + 1
                } else {
                    12
                };
                let mut scales = Vec::with_capacity(c_len);
                let mut prev_sb: Option<u64> = None;
                for _ in 0..c_len {
                    let present = if all_some { true } else { reader.read_bit()? };
                    if present {
                        let sb = match prev_sb {
                            None => reader.read_bits(dtype.bit_width())? & dtype.width_mask(),
                            Some(ps) => {
                                let changed = reader.read_bit()?;
                                if !changed {
                                    ps
                                } else {
                                    let d = read_signed_subexp(reader, 4, 64)?;
                                    ((ps as i64).wrapping_add(d) as u64) & dtype.width_mask()
                                }
                            }
                        };
                        validate_float_scale_bits(dtype, sb)?;
                        prev_sb = Some(sb);
                        let bb = if uniform_b {
                            common_b
                        } else {
                            (reader.read_bits(4)? as u32) + 1
                        };
                        scales.push(Some((sb, bb)));
                    } else {
                        scales.push(None);
                    }
                }
                Ok((Self::ExactSlicesFloat { axis, scales }, None))
            }
            SPEC_TAG_SMOOTH_KNOT_INT => {
                if dtype.is_float() {
                    return Err(LpcodecError::InvalidHeader(
                        "smooth_knot_int spec on float chunk",
                    ));
                }
                let mut axis_modes = Vec::with_capacity(shape.len());
                let mut knot_shape = Vec::with_capacity(shape.len());
                for &dl in shape {
                    let am = AxisKnotMode::from_u64(reader.read_bits(2)?)
                        .ok_or(LpcodecError::InvalidHeader("bad axis knot mode"))?;
                    axis_modes.push(am);
                    knot_shape.push(am.knot_len(dl));
                }
                let _ = checked_num_elements(&knot_shape)?;
                let is_bh1 = reader.read_bit()?;
                let base_half = if is_bh1 {
                    1
                } else {
                    read_unsigned_subexp(reader, 4, 56)?
                        .checked_add(16)
                        .ok_or(LpcodecError::InvalidHeader("base_half overflow"))?
                };
                let knot_pkt_len = read_unsigned_subexp(reader, 6, 28)? as usize;
                let knot_strides = compute_strides(&knot_shape);
                Ok((
                    Self::SmoothKnotInt {
                        axis_modes,
                        knot_shape,
                        knot_strides,
                        knots: Vec::new(),
                        base_half,
                    },
                    Some(knot_pkt_len),
                ))
            }
            SPEC_TAG_SMOOTH_KNOT_FLOAT => {
                if !dtype.is_float() {
                    return Err(LpcodecError::InvalidHeader(
                        "smooth_knot_float spec on integer chunk",
                    ));
                }
                let mut axis_modes = Vec::with_capacity(shape.len());
                let mut knot_shape = Vec::with_capacity(shape.len());
                for &dl in shape {
                    let am = AxisKnotMode::from_u64(reader.read_bits(2)?)
                        .ok_or(LpcodecError::InvalidHeader("bad axis knot mode"))?;
                    axis_modes.push(am);
                    knot_shape.push(am.knot_len(dl));
                }
                let _ = checked_num_elements(&knot_shape)?;
                let base_sbits = reader.read_bits(dtype.bit_width())? & dtype.width_mask();
                let b_bits = (reader.read_bits(4)? as u32) + 1;
                validate_float_scale_bits(dtype, base_sbits)?;
                let knot_pkt_len = read_unsigned_subexp(reader, 6, 28)? as usize;
                let knot_strides = compute_strides(&knot_shape);
                Ok((
                    Self::SmoothKnotFloat {
                        axis_modes,
                        knot_shape,
                        knot_strides,
                        knots: Vec::new(),
                        base_sbits,
                        b_bits,
                    },
                    Some(knot_pkt_len),
                ))
            }
            _ => Err(LpcodecError::InvalidHeader("unknown ChunkLossySpec tag")),
        }
    }

    /// Populate `knots` from the byte-aligned `knot_pkt` slice immediately following the header bits.
    pub fn attach_knot_packet(&mut self, knot_pkt: &[u8]) -> Result<(), LpcodecError> {
        match self {
            Self::SmoothKnotInt {
                knot_shape, knots, ..
            }
            | Self::SmoothKnotFloat {
                knot_shape, knots, ..
            } => {
                let total_knots = checked_num_elements(knot_shape)?;
                let decoded = crate::nd::decode_lossless_u8_knot_packet(knot_pkt, total_knots)?;
                if decoded.len() != total_knots {
                    return Err(LpcodecError::InvalidHeader("decoded knot count mismatch"));
                }
                *knots = decoded;
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

#[inline]
fn k_half_to_step(dtype: Dtype, kh: u64) -> Result<u64, LpcodecError> {
    if kh == 0 {
        return Ok(1);
    }
    Ok(kh
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or(LpcodecError::InvalidHeader("slice odd step overflow"))?
        .min(dtype.width_mask()))
}

#[inline]
fn validate_float_scale_bits(dtype: Dtype, sbits: u64) -> Result<(), LpcodecError> {
    let m = dtype.mantissa_bits();
    let exp_mask = (1u64 << dtype.exp_bits()) - 1;
    let sign_bit = 1u64 << (dtype.bit_width() - 1);
    let exp = (sbits >> m) & exp_mask;
    if (sbits & sign_bit) != 0 || exp == 0 || exp >= exp_mask {
        return Err(LpcodecError::InvalidHeader("invalid float scale_sub_bits"));
    }
    Ok(())
}

fn encode_knots_u8_lossless(knots: &[u8], knot_shape: &[usize]) -> Result<Vec<u8>, LpcodecError> {
    let squeezed: Vec<usize> = knot_shape.iter().copied().filter(|&d| d > 1).collect();
    let enc_shape = if squeezed.is_empty() {
        vec![1usize]
    } else {
        squeezed
    };
    let mut cfg = crate::nd::EncodeConfig::lpcodecd_default();
    cfg.effort = Effort::Fast;
    cfg.tolerance = Tolerance::Lossless;
    let (pkt, _) = crate::nd::encode_array(knots, Dtype::U8, &enc_shape, &cfg)?;
    Ok(pkt)
}

/// Resolve the chunk-global `ChunkLossySpec` from `(dtype, shape, nodata, tol, err_map)` (single-threaded wrapper).
pub fn resolve_chunk_lossy_spec(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    tol: Tolerance,
    err_map: Option<(&[u8], &[usize], f64)>,
) -> Result<Option<ChunkLossySpec>, LpcodecError> {
    resolve_chunk_lossy_spec_with_threads(data, dtype, shape, nodata, None, tol, err_map, 1)
}

fn chunk_is_prequantized_decimal_grid_ge(
    data: &[u8],
    dtype: Dtype,
    n: usize,
    nodata: NodataValue,
    sem_cat_dict: Option<&ChunkCategoricalDict>,
    min_grid: f64,
) -> bool {
    if !matches!(dtype, Dtype::F32 | Dtype::F64) || n < 16 || !(min_grid > 0.0) || min_grid > 0.25 {
        return false;
    }
    // Strictly non-dyadic decimal sensor grids (`10^-k`, `2*10^-k`, `5*10^-k`, `2.5*10^-k` for `<= 0.2`):
    // excludes `1.0`, `0.5`, and `0.25` so integer-valued or binary-dyadic constant arrays (`2.5f32`, `200.0f32`)
    // always receive active subtractive dithering.
    const DEC_GRIDS: &[f64] = &[
        1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 2e-4, 2.5e-4, 5e-4, 1e-3, 2e-3, 2.5e-3, 5e-3, 1e-2, 2e-2,
        2.5e-2, 5e-2, 1e-1, 2e-1,
    ];
    let step_probe = (n / 64).max(1);
    let mut cand_grids: Vec<(f64, u64)> = Vec::new();
    for &g in DEC_GRIDS {
        if g >= min_grid {
            let sbits = if dtype == Dtype::F32 {
                (g as f32).to_bits() as u64
            } else {
                g.to_bits()
            };
            cand_grids.push((g, sbits));
        }
    }
    if cand_grids.is_empty() {
        return false;
    }

    let mut distinct_probe_raw: Vec<u64> = Vec::with_capacity(16);
    let mut idx = 0usize;
    while idx < n && !cand_grids.is_empty() {
        let r = read_raw_element(data, dtype, idx);
        if !nodata.is_nodata_raw(dtype, r) && !sem_cat_dict.is_some_and(|sd| sd.contains(dtype, r)) {
            let f = raw_float_to_f64(dtype, r);
            if f.is_finite() {
                if f != 0.0 && distinct_probe_raw.len() < 8 && !distinct_probe_raw.contains(&r) {
                    distinct_probe_raw.push(r);
                }
                cand_grids.retain(|&(g, sbits)| {
                    let qf = (f / g).round();
                    if !qf.is_finite() || qf.abs() > ((i64::MAX / 4) as f64) {
                        return false;
                    }
                    let q = qf as i64;
                    if q == 0 {
                        return f == 0.0;
                    }
                    let approx = crate::float_map::soft_ieee_mul_i64(q, sbits, dtype);
                    r.abs_diff(approx) <= 1
                });
            }
        }
        idx += step_probe;
    }
    // Require >= 8 distinct non-zero grid values so constant or binary-valued arrays never skip dither:
    if distinct_probe_raw.len() < 8 || cand_grids.is_empty() {
        return false;
    }

    // Confirm on the full chunk so any non-grid value still uses active dithered FloatAbsUniform:
    let (g, sbits) = cand_grids[0];
    for i in 0..n {
        let r = read_raw_element(data, dtype, i);
        if nodata.is_nodata_raw(dtype, r) || sem_cat_dict.is_some_and(|sd| sd.contains(dtype, r)) {
            continue;
        }
        let f = raw_float_to_f64(dtype, r);
        if !f.is_finite() || f == 0.0 {
            continue;
        }
        let qf = (f / g).round();
        if !qf.is_finite() || qf.abs() > ((i64::MAX / 4) as f64) {
            return false;
        }
        let approx = crate::float_map::soft_ieee_mul_i64(qf as i64, sbits, dtype);
        if r.abs_diff(approx) > 1 {
            return false;
        }
    }
    true
}

/// Resolve the chunk-global `ChunkLossySpec` deterministically (`1T == MT` bit-exact across `num_threads`).
#[allow(clippy::too_many_arguments)]
pub fn resolve_chunk_lossy_spec_with_threads(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    sem_cat_dict: Option<&ChunkCategoricalDict>,
    tol: Tolerance,
    err_map: Option<(&[u8], &[usize], f64)>,
    num_threads: usize,
) -> Result<Option<ChunkLossySpec>, LpcodecError> {
    let n = checked_num_elements(shape)?;
    if n == 0 {
        return Ok(None);
    }

    if let Some((map_le, map_shape, map_scale)) = err_map {
        return resolve_error_map_chunk_spec(
            data,
            dtype,
            shape,
            nodata,
            sem_cat_dict,
            map_le,
            map_shape,
            map_scale,
            num_threads,
        );
    }

    match tol {
        Tolerance::Lossless | Tolerance::LosslessUnsignedZero => Ok(None),
        Tolerance::Absolute { max_error } => {
            if !(max_error > 0.0) || !max_error.is_finite() {
                return Ok(None);
            }
            if dtype.is_float() {
                if chunk_is_prequantized_decimal_grid_ge(
                    data,
                    dtype,
                    n,
                    nodata,
                    sem_cat_dict,
                    2.0 * max_error,
                ) {
                    return Ok(None);
                }
                Ok(select_float_dither_scale(dtype, max_error).map(|(sbits, b_bits, _)| {
                    ChunkLossySpec::FloatAbsUniform {
                        scale_sub_bits: sbits,
                        b_bits,
                    }
                }))
            } else {
                let step = int_odd_step_for_max_error(max_error, dtype);
                if step >= 3 {
                    Ok(Some(ChunkLossySpec::IntUniform { step }))
                } else {
                    Ok(None)
                }
            }
        }
        Tolerance::Relative { keepbits } => {
            if dtype.is_float() && keepbits < dtype.mantissa_bits() {
                Ok(Some(ChunkLossySpec::FloatRel {
                    keepbits,
                    unsigned_zero: false,
                }))
            } else {
                Ok(None)
            }
        }
        Tolerance::RelativeUnsignedZero { keepbits } => {
            if dtype.is_float() && keepbits < dtype.mantissa_bits() {
                Ok(Some(ChunkLossySpec::FloatRel {
                    keepbits,
                    unsigned_zero: true,
                }))
            } else {
                Ok(None)
            }
        }
        Tolerance::AbsAndRel {
            max_abs_error,
            keepbits,
        } => {
            if !dtype.is_float() {
                return Ok(None);
            }
            let m = dtype.mantissa_bits();
            if !(max_abs_error > 0.0) {
                return if keepbits < m {
                    Ok(Some(ChunkLossySpec::FloatRel {
                        keepbits,
                        unsigned_zero: false,
                    }))
                } else {
                    Ok(None)
                };
            }
            if keepbits >= m {
                return Ok(
                    select_float_dither_scale(dtype, max_abs_error).map(|(sbits, b_bits, _)| {
                        ChunkLossySpec::FloatAbsUniform {
                            scale_sub_bits: sbits,
                            b_bits,
                        }
                    }),
                );
            }
            if let Some((sbits, b_bits, _, q_knee, _)) =
                select_shot_compand_params(dtype, max_abs_error, keepbits)
            {
                Ok(Some(ChunkLossySpec::FloatShotCompand {
                    scale_sub_bits: sbits,
                    b_bits,
                    keepbits,
                    q_knee,
                }))
            } else {
                Ok(
                    select_float_dither_scale(dtype, max_abs_error).map(|(sbits, b_bits, _)| {
                        ChunkLossySpec::FloatAbsUniform {
                            scale_sub_bits: sbits,
                            b_bits,
                        }
                    }),
                )
            }
        }
    }
}

#[inline]
fn s_ceil_from_thresh(ei: f64, thresh: &[f64; 256]) -> u8 {
    if ei < thresh[0] {
        return 0;
    }
    let mut base = 0usize;
    if ei >= thresh[128] {
        base += 128;
    }
    if ei >= thresh[base + 64] {
        base += 64;
    }
    if ei >= thresh[base + 32] {
        base += 32;
    }
    if ei >= thresh[base + 16] {
        base += 16;
    }
    if ei >= thresh[base + 8] {
        base += 8;
    }
    if ei >= thresh[base + 4] {
        base += 4;
    }
    if ei >= thresh[base + 2] {
        base += 2;
    }
    if ei >= thresh[base + 1] {
        base += 1;
    }
    base as u8
}

/// Deterministic 64-block parallel runner: partitions `0..outer_rows` into `num_blocks = outer_rows.min(64)`
/// fixed blocks and executes them across `num_threads` while returning `Vec<R>` in exact block order `0..num_blocks`,
/// guaranteeing `1T == MT` bit-for-bit identical reductions.
fn run_deterministic_row_blocks<R: Send>(
    outer_rows: usize,
    num_threads: usize,
    n_elems: usize,
    f: impl Fn(usize, usize) -> R + Sync,
) -> Vec<R> {
    let num_blocks = outer_rows.clamp(1, 64);
    let block_rows = outer_rows.div_ceil(num_blocks);
    let mut ranges = Vec::with_capacity(num_blocks);
    for b in 0..num_blocks {
        let r0 = b * block_rows;
        let r1 = ((b + 1) * block_rows).min(outer_rows);
        if r0 < r1 {
            ranges.push((r0, r1));
        }
    }
    let nb = ranges.len();
    if num_threads <= 1 || nb <= 1 || n_elems < 16_384 {
        ranges.into_iter().map(|(r0, r1)| f(r0, r1)).collect()
    } else {
        let n_workers = num_threads.min(nb).min(32);
        let chunk_b = nb.div_ceil(n_workers);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_workers);
            let f_ref = &f;
            let ranges_ref = &ranges;
            for w in 0..n_workers {
                let b0 = w * chunk_b;
                let b1 = ((w + 1) * chunk_b).min(nb);
                if b0 >= b1 {
                    break;
                }
                let h_res = std::thread::Builder::new().spawn_scoped(s, move || {
                    let mut part = Vec::with_capacity(b1 - b0);
                    for &(r0, r1) in &ranges_ref[b0..b1] {
                        part.push(f_ref(r0, r1));
                    }
                    part
                });
                handles.push((b0, b1, h_res));
            }
            let mut out = Vec::with_capacity(nb);
            for (b0, b1, h_res) in handles {
                if let Ok(h) = h_res
                    && let Ok(part) = h.join()
                {
                    out.extend(part);
                } else {
                    for &(r0, r1) in &ranges[b0..b1] {
                        out.push(f(r0, r1));
                    }
                }
            }
            out
        })
    }
}

#[inline]
fn unflatten_outer_coord(mut row_idx: usize, shape: &[usize], coord: &mut [usize]) {
    let outer_ndim = shape.len().saturating_sub(1);
    for d in (0..outer_ndim).rev() {
        let len = shape[d].max(1);
        coord[d] = row_idx % len;
        row_idx /= len;
    }
    if !coord.is_empty() {
        coord[shape.len() - 1] = 0;
    }
}

/// Zamir–Feder rate-distortion selector across `FlatChunk`, `ExactSlices`, `SmoothKnot(M8)`, and `SmoothKnot(M16)`
/// for broadcastable per-element error maps `(map_le, map_shape, map_scale)` (`1T == MT` bit-exact).
#[allow(clippy::too_many_arguments)]
fn resolve_error_map_chunk_spec(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    sem_cat_dict: Option<&ChunkCategoricalDict>,
    map_le: &[u8],
    map_shape: &[usize],
    map_scale: f64,
    num_threads: usize,
) -> Result<Option<ChunkLossySpec>, LpcodecError> {
    let ndim = shape.len();
    let n = checked_num_elements(shape)?;
    let m_rank = map_shape.len();
    let offset = ndim - m_rank;
    let map_strides = compute_strides(map_shape);
    let sem_active = sem_cat_dict.filter(|d| d.is_semantic_protected);

    if ndim == 0 {
        let r = read_raw_element(data, dtype, 0);
        if !nodata.is_nodata_raw(dtype, r)
            && !sem_active.is_some_and(|sd| sd.contains(dtype, r))
            && (!dtype.is_float() || raw_float_is_finite(dtype, r))
        {
            let v = f64::from_le_bytes(map_le[0..8].try_into().unwrap()) * map_scale;
            if v.is_finite() && v > 0.0 {
                return resolve_chunk_lossy_spec(
                    data,
                    dtype,
                    shape,
                    nodata,
                    Tolerance::Absolute { max_error: v },
                    None,
                );
            }
        }
        return Ok(None);
    }

    let m_elems = checked_num_elements(map_shape)?;
    let map_vals: Vec<f64> = map_le[..m_elems * 8]
        .chunks_exact(8)
        .map(|ch| {
            f64::from_le_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]) * map_scale
        })
        .collect();

    let slice_axes: Vec<usize> = (0..ndim)
        .filter(|&ax| {
            let m_len = if ax < offset { 1 } else { map_shape[ax - offset] };
            let c_len = shape[ax];
            m_len > 1 && (2..=4096).contains(&c_len) && n / c_len >= 8
        })
        .collect();

    let row_len = shape[ndim - 1];
    let outer_rows = n / row_len;
    let outer_ndim = ndim - 1;
    let last_map_varies = m_rank > 0 && map_shape[m_rank - 1] > 1;
    // Period-free deterministic Fibonacci/Weyl multiplicative hash sampling (`1T == MT` bit-exact,
    // immune to aliasing with periodic spectral/spatial row lengths such as `224 = 2 * 112`!).
    let sample_hash_thresh: u64 = if n <= 65_536 {
        u64::MAX
    } else {
        (((65_536u128) << 64) / (n as u128)) as u64
    };

    struct BlockSummary {
        min_e: f64,
        max_e: f64,
        n_pos: usize,
        n_sub1: usize,
        abs_sum: f64,
        samples: Vec<f64>,
        slice_mins: Vec<Vec<f64>>,
        slice_cnts: Vec<Vec<usize>>,
    }

    let block_summaries = run_deterministic_row_blocks(outer_rows, num_threads, n, |r0, r1| {
        let mut min_e = f64::INFINITY;
        let mut max_e = 0.0f64;
        let mut n_pos = 0usize;
        let mut n_sub1 = 0usize;
        let mut abs_sum = 0.0f64;
        let mut samples =
            Vec::with_capacity(((r1 - r0) * row_len).min(65_536) / outer_rows.clamp(1, 64) + 16);
        let mut slice_mins: Vec<Vec<f64>> = slice_axes
            .iter()
            .map(|&ax| vec![f64::INFINITY; shape[ax]])
            .collect();
        let mut slice_cnts: Vec<Vec<usize>> =
            slice_axes.iter().map(|&ax| vec![0usize; shape[ax]]).collect();

        let mut coord = vec![0usize; ndim];
        unflatten_outer_coord(r0, shape, &mut coord);

        for r in r0..r1 {
            let mut base_mi = 0usize;
            for ma in 0..m_rank.saturating_sub(if last_map_varies { 1 } else { 0 }) {
                let da = offset + ma;
                if map_shape[ma] > 1 {
                    base_mi += coord[da] * map_strides[ma];
                }
            }
            let row_start = r * row_len;
            let fixed_v = if !last_map_varies {
                map_vals[base_mi]
            } else {
                0.0
            };

            for j in 0..row_len {
                let idx = row_start + j;
                let raw = read_raw_element(data, dtype, idx);
                if !nodata.is_nodata_raw(dtype, raw)
                    && !sem_active.is_some_and(|sd| sd.contains(dtype, raw))
                    && (!dtype.is_float() || raw_float_is_finite(dtype, raw))
                {
                    let xv = if dtype.is_float() {
                            raw_float_to_f64(dtype, raw)
                    } else if dtype.is_unsigned_int() {
                            raw as f64
                    } else {
                            crate::dtype::int_raw_to_signed(dtype, raw) as f64
                    };
                    abs_sum += xv.abs();
                    let v = if last_map_varies {
                            map_vals[base_mi + j]
                    } else {
                            fixed_v
                    };
                    if v.is_finite() && v > 0.0 {
                            if v < min_e {
                                min_e = v;
                            }
                            if v > max_e {
                                max_e = v;
                            }
                            n_pos += 1;
                            if v < 1.0 {
                                n_sub1 += 1;
                            }
                            if (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) <= sample_hash_thresh {
                                samples.push(v);
                            }
                            for (si, &ax) in slice_axes.iter().enumerate() {
                                let c = if ax == ndim - 1 { j } else { coord[ax] };
                                if v < slice_mins[si][c] {
                                    slice_mins[si][c] = v;
                                }
                                slice_cnts[si][c] += 1;
                            }
                    }
                }
            }

            for d in (0..outer_ndim).rev() {
                coord[d] += 1;
                if coord[d] < shape[d] {
                    break;
                }
                coord[d] = 0;
            }
        }

        BlockSummary {
            min_e,
            max_e,
            n_pos,
            n_sub1,
            abs_sum,
            samples,
            slice_mins,
            slice_cnts,
        }
    });

    let mut min_e = f64::INFINITY;
    let mut max_e = 0.0f64;
    let mut n_pos_u = 0usize;
    let mut n_sub1_u = 0usize;
    let mut abs_sum = 0.0f64;
    let mut pos_samples = Vec::new();
    let mut merged_slice_mins: Vec<Vec<f64>> = slice_axes
        .iter()
        .map(|&ax| vec![f64::INFINITY; shape[ax]])
        .collect();
    let mut merged_slice_cnts: Vec<Vec<usize>> =
        slice_axes.iter().map(|&ax| vec![0usize; shape[ax]]).collect();

    for bs in block_summaries {
        min_e = min_e.min(bs.min_e);
        max_e = max_e.max(bs.max_e);
        n_pos_u += bs.n_pos;
        n_sub1_u += bs.n_sub1;
        abs_sum += bs.abs_sum;
        pos_samples.extend(bs.samples);
        for si in 0..slice_axes.len() {
            for c in 0..shape[slice_axes[si]] {
                merged_slice_mins[si][c] = merged_slice_mins[si][c].min(bs.slice_mins[si][c]);
                merged_slice_cnts[si][c] += bs.slice_cnts[si][c];
            }
        }
    }

    if n_pos_u == 0 || !min_e.is_finite() {
        return Ok(None);
    }
    if pos_samples.is_empty() {
        pos_samples.push(min_e);
        pos_samples.push(max_e);
    }
    pos_samples.sort_by(|a, b| a.total_cmp(b));
    let n_pos = n_pos_u as f64;
    let sample_scale = n_pos / (pos_samples.len() as f64);

    if !dtype.is_float() && int_odd_step_for_max_error(max_e, dtype) < 3 {
        return Ok(None);
    }

    if dtype.is_float() && select_float_dither_scale(dtype, max_e).is_none() {
        return Ok(None);
    }

    let first_repr_flt = if dtype.is_float() {
        select_float_dither_scale(dtype, min_e).or_else(|| {
            pos_samples
                .iter()
                .copied()
                .find_map(|e| select_float_dither_scale(dtype, e))
        })
    } else {
        None
    };

    let ref_step = if dtype.is_float() {
        let Some((_, _, st)) = first_repr_flt else {
            return Ok(None);
        };
        st
    } else {
        int_odd_step_for_max_error(min_e, dtype).max(1) as f64
    };

    // Baseline Candidate 0: `FlatChunk` at `min_e` (`net_saved_bits = 0.0`) or `p01` (with `pt_words` on `<1%` outliers).
    let n_sub_flt_u = if dtype.is_float() && select_float_dither_scale(dtype, min_e).is_none() {
        (pos_samples
            .iter()
            .filter(|&&e| select_float_dither_scale(dtype, e).is_none())
            .count() as f64)
            * sample_scale
    } else {
        0.0
    };
    let mut best_spec = if dtype.is_float() {
        let (sb, bb, _) = first_repr_flt.unwrap();
        ChunkLossySpec::FloatAbsUniform {
            scale_sub_bits: sb,
            b_bits: bb,
        }
    } else {
        let st = int_odd_step_for_max_error(min_e, dtype);
        if st >= 3 {
            ChunkLossySpec::IntUniform { step: st }
        } else {
            let first_ge1 = pos_samples.iter().copied().find(|&e| e >= 1.0).unwrap_or(1.0);
            ChunkLossySpec::IntUniform {
                step: int_odd_step_for_max_error(first_ge1, dtype).max(3),
            }
        }
    };
    let mut best_net_saved_bits = if !dtype.is_float() && min_e < 1.0 {
        let st0 = match &best_spec {
            ChunkLossySpec::IntUniform { step } => *step as f64,
            _ => 3.0,
        };
        let n_sub1 = n_sub1_u as f64;
        (n_pos - n_sub1) * (st0 / ref_step).log2() - n_sub1 * ((dtype.bit_width() + 2) as f64)
    } else if n_sub_flt_u > 0.0 {
        -n_sub_flt_u * ((dtype.bit_width() + 2) as f64)
    } else {
        0.0f64
    };

    // Also check `FlatChunk` at `p01` when `1%` tight spikes exist:
    if pos_samples.len() >= 100 {
        let p01_e = pos_samples[pos_samples.len() / 100];
        if p01_e > 1.8 * min_e {
            if dtype.is_float() {
                if let Some((sb, bb, st_p01)) = select_float_dither_scale(dtype, p01_e) {
                    let n_out = (pos_samples.iter().filter(|&&e| 2.0 * e < st_p01).count() as f64)
                            * sample_scale;
                    let saved = (n_pos - n_out) * (st_p01 / ref_step).log2()
                        - n_out * ((dtype.bit_width() + 2) as f64);
                    if saved > best_net_saved_bits + 0.02 * n_pos {
                        best_net_saved_bits = saved;
                        best_spec = ChunkLossySpec::FloatAbsUniform {
                            scale_sub_bits: sb,
                            b_bits: bb,
                        };
                    }
                }
            } else {
                let st_p01 = int_odd_step_for_max_error(p01_e, dtype);
                if st_p01 >= 3 {
                    let half_p01 = ((st_p01 - 1) / 2) as f64;
                    let n_out = (pos_samples.iter().filter(|&&e| e < half_p01).count() as f64)
                            * sample_scale;
                    let saved = (n_pos - n_out) * ((st_p01 as f64) / ref_step).log2()
                        - n_out * ((dtype.bit_width() + 2) as f64);
                    if saved > best_net_saved_bits + 0.02 * n_pos {
                        best_net_saved_bits = saved;
                        best_spec = ChunkLossySpec::IntUniform { step: st_p01 };
                    }
                }
            }
        }
    }

    if max_e <= 1.06 * min_e {
        return Ok(Some(best_spec));
    }

    // Candidate Family 1: `ExactSlices(ax)` along each varying axis (already accumulated in Pass 1!).
    for (si, &ax) in slice_axes.iter().enumerate() {
        let c_len = shape[ax];
        let mut slice_min = std::mem::take(&mut merged_slice_mins[si]);
        let slice_cnt = &merged_slice_cnts[si];
        let mut prev_e = min_e;
        for sm in &mut slice_min {
            if sm.is_finite() {
                prev_e = *sm;
            } else {
                *sm = prev_e;
            }
        }

        if dtype.is_float() {
            let mut scales = Vec::with_capacity(c_len);
            let mut gross_bits = 0.0f64;
            for c in 0..c_len {
                if let Some((sb, bb, st_c)) = select_float_dither_scale(dtype, slice_min[c]) {
                    scales.push(Some((sb, bb)));
                    gross_bits += (slice_cnt[c] as f64) * (st_c / ref_step).log2();
                } else {
                    scales.push(None);
                }
            }
            let cand = ChunkLossySpec::ExactSlicesFloat {
                axis: ax,
                scales,
            };
            let mut hw = BitWriter::new();
            let _ = cand.write(&mut hw, dtype)?;
            let net = gross_bits - (hw.bit_len() as f64);
            if net > best_net_saved_bits + 0.02 * n_pos {
                best_net_saved_bits = net;
                best_spec = cand;
            }
        } else {
            let mut steps = Vec::with_capacity(c_len);
            let mut gross_bits = 0.0f64;
            let mut any_lossy = false;
            for c in 0..c_len {
                let st_c = int_odd_step_for_max_error(slice_min[c], dtype);
                if st_c >= 3 {
                    any_lossy = true;
                }
                steps.push(st_c);
                gross_bits += (slice_cnt[c] as f64) * ((st_c as f64) / ref_step).log2();
            }
            if any_lossy {
                let cand = ChunkLossySpec::ExactSlicesInt { axis: ax, steps };
                let mut hw = BitWriter::new();
                let _ = cand.write(&mut hw, dtype)?;
                let net = gross_bits - (hw.bit_len() as f64);
                if net > best_net_saved_bits + 0.02 * n_pos {
                    best_net_saved_bits = net;
                    best_spec = cand;
                }
            }
        }
    }

    // Candidate Family 2: `SmoothKnot` (`M8` and `M16`) when `error_map` varies across spatial coordinates.
    let varying_axes: Vec<usize> = (0..ndim)
        .filter(|&d| {
            let m_len = if d < offset { 1 } else { map_shape[d - offset] };
            m_len > 1 && shape[d] > 1
        })
        .collect();
    let want_smooth_knot = varying_axes.len() >= 2
        || (varying_axes.len() == 1 && shape[varying_axes[0]] > 512);

    if want_smooth_knot {
        let mean_abs = abs_sum / n_pos.max(1.0);
        let carrier_mod_bpe = 0.08 * (1.0 + mean_abs / (16.0 * ref_step.max(1e-300))).log2();
        let knot_margin_bpe = carrier_mod_bpe.max(0.06);
        let base_e = pos_samples[pos_samples.len() / 500].max(min_e);
        for prefer_m16 in [false, true] {
            if let Some((cand, net_saved)) = build_and_score_smooth_knot_spec(
                data,
                dtype,
                shape,
                nodata,
                sem_active,
                map_shape,
                &map_strides,
                &map_vals,
                base_e,
                ref_step,
                prefer_m16,
                num_threads,
            )? && net_saved > best_net_saved_bits + knot_margin_bpe * n_pos
            {
                best_net_saved_bits = net_saved;
                best_spec = cand;
            }
        }
    }

    Ok(Some(best_spec))
}

#[allow(clippy::too_many_arguments)]
fn build_and_score_smooth_knot_spec(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    sem_active: Option<&ChunkCategoricalDict>,
    map_shape: &[usize],
    map_strides: &[usize],
    map_vals: &[f64],
    base_e: f64,
    ref_step: f64,
    prefer_m16: bool,
    num_threads: usize,
) -> Result<Option<(ChunkLossySpec, f64)>, LpcodecError> {
    let ndim = shape.len();
    let n = checked_num_elements(shape)?;
    let m_rank = map_shape.len();
    let offset = ndim - m_rank;

    let mut axis_modes = Vec::with_capacity(ndim);
    let mut has_m16 = false;
    for d in 0..ndim {
        let m_len = if d < offset { 1 } else { map_shape[d - offset] };
        if m_len <= 1 || shape[d] <= 1 {
            axis_modes.push(AxisKnotMode::Broadcast);
        } else if shape[d] <= 16
            || (ndim >= 3
                && d <= 1
                && shape[d] <= 32
                && shape.iter().skip(d + 1).product::<usize>() >= 4096)
        {
            axis_modes.push(AxisKnotMode::ExactSlice);
        } else if prefer_m16 && shape[d] >= 64 {
            axis_modes.push(AxisKnotMode::SmoothM16);
            has_m16 = true;
        } else {
            axis_modes.push(AxisKnotMode::SmoothM8);
        }
    }
    if prefer_m16 && !has_m16 {
        return Ok(None);
    }

    let knot_shape: Vec<usize> = (0..ndim)
        .map(|d| axis_modes[d].knot_len(shape[d]))
        .collect();
    let total_knots = checked_num_elements(&knot_shape)?;
    if total_knots > n {
        return Ok(None);
    }
    let knot_strides = compute_strides(&knot_shape);

    let (base_param, b_bits) = if dtype.is_float() {
        let Some((sbits, bb, _)) = select_float_dither_scale(dtype, base_e) else {
            return Ok(None);
        };
        (sbits, bb)
    } else {
        let min_h = (base_e.floor() as u64).max(1);
        let bh = if min_h < 16 { 1 } else { min_h };
        (bh, 0)
    };

    // Precompute `256`-entry threshold & bit-gain tables (`4 KiB` stack-resident, `0` per-pixel `log2()`!).
    let mut thresh = [0.0f64; 256];
    let mut gain_bits = [0.0f64; 256];
    for lv in 0..256usize {
        if dtype.is_float() {
            let st = float_q4_step_f64(dtype, base_param, b_bits, lv as u8);
            thresh[lv] = 0.5 * st;
            gain_bits[lv] = (st / ref_step).log2();
        } else {
            let st = int_q4_step(dtype, base_param, lv as u8);
            thresh[lv] = ((st - 1) / 2) as f64;
            gain_bits[lv] = ((st as f64) / ref_step).log2();
        }
    }

    let row_len = shape[ndim - 1];
    let outer_rows = n / row_len;
    let outer_ndim = ndim - 1;
    let last_map_varies = m_rank > 0 && map_shape[m_rank - 1] > 1;
    let d_in = ndim - 1;
    let ks_in = knot_shape[d_in];
    let st_in = knot_strides[d_in];
    let mode_in = axis_modes[d_in];

    let knot_parts = run_deterministic_row_blocks(outer_rows, num_threads, n, |r0, r1| {
        let mut local_min = vec![255u8; total_knots];
        let mut local_touched = vec![false; total_knots];
        let mut coord = vec![0usize; ndim];
        unflatten_outer_coord(r0, shape, &mut coord);

        for r in r0..r1 {
            // Outer knot base + span strides (`0..outer_ndim`):
            let mut outer_base_k = 0usize;
            let mut outer_spans = [0usize; 12];
            let mut n_osp = 0usize;
            for d in 0..outer_ndim {
                let gd = coord[d];
                match axis_modes[d] {
                    AxisKnotMode::Broadcast => {}
                    AxisKnotMode::ExactSlice => {
                            outer_base_k += gd.min(knot_shape[d] - 1) * knot_strides[d];
                    }
                    AxisKnotMode::SmoothM8 => {
                            if knot_shape[d] > 1 {
                                let k = (gd >> 3).min(knot_shape[d] - 2);
                                let f = if (gd >> 3) >= knot_shape[d] - 1 { 8 } else { gd & 7 };
                                outer_base_k += k * knot_strides[d];
                                if f == 8 {
                                    outer_base_k += knot_strides[d];
                                } else if f > 0 && n_osp < 11 {
                                    outer_spans[n_osp] = knot_strides[d];
                                    n_osp += 1;
                                }
                            }
                    }
                    AxisKnotMode::SmoothM16 => {
                            if knot_shape[d] > 1 {
                                let k = (gd >> 4).min(knot_shape[d] - 2);
                                let f = if (gd >> 4) >= knot_shape[d] - 1 { 16 } else { gd & 15 };
                                outer_base_k += k * knot_strides[d];
                                if f == 16 {
                                    outer_base_k += knot_strides[d];
                                } else if f > 0 && n_osp < 11 {
                                    outer_spans[n_osp] = knot_strides[d];
                                    n_osp += 1;
                                }
                            }
                    }
                }
            }
            let outer_combos = 1usize << n_osp;
            let mut outer_k_idxs = [0usize; 2048];
            for mask in 0..outer_combos {
                let mut ki = outer_base_k;
                for (a, &sp) in outer_spans.iter().enumerate().take(n_osp) {
                    if ((mask >> a) & 1) != 0 {
                            ki += sp;
                    }
                }
                outer_k_idxs[mask] = ki;
            }

            let mut base_mi = 0usize;
            for ma in 0..m_rank.saturating_sub(if last_map_varies { 1 } else { 0 }) {
                let da = offset + ma;
                if map_shape[ma] > 1 {
                    base_mi += coord[da] * map_strides[ma];
                }
            }
            let fixed_v = if !last_map_varies {
                map_vals[base_mi]
            } else {
                0.0
            };
            let row_start = r * row_len;

            for j in 0..row_len {
                let idx = row_start + j;
                let raw = read_raw_element(data, dtype, idx);
                if nodata.is_nodata_raw(dtype, raw)
                    || sem_active.is_some_and(|sd| sd.contains(dtype, raw))
                    || (dtype.is_float() && !raw_float_is_finite(dtype, raw))
                {
                    continue;
                }
                let ei = if last_map_varies {
                    map_vals[base_mi + j]
                } else {
                    fixed_v
                };
                if !(ei > 0.0 || !dtype.is_float()) {
                    continue;
                }
                let sc = if ei < 1.0 && !dtype.is_float() {
                    0u8
                } else if ei.is_finite() && ei > 0.0 {
                    s_ceil_from_thresh(ei, &thresh)
                } else {
                    0u8
                };

                let (in_off0, in_off1_opt): (usize, Option<usize>) = match mode_in {
                    AxisKnotMode::Broadcast => (0, None),
                    AxisKnotMode::ExactSlice => (j.min(ks_in - 1) * st_in, None),
                    AxisKnotMode::SmoothM8 => {
                            if ks_in <= 1 {
                                (0, None)
                            } else {
                                let k = (j >> 3).min(ks_in - 2);
                                let f = if (j >> 3) >= ks_in - 1 { 8 } else { j & 7 };
                                if f == 8 {
                                    ((k + 1) * st_in, None)
                                } else if f == 0 {
                                    (k * st_in, None)
                            } else {
                                    (k * st_in, Some((k + 1) * st_in))
                            }
                        }
                    }
                    AxisKnotMode::SmoothM16 => {
                            if ks_in <= 1 {
                                (0, None)
                        } else {
                                let k = (j >> 4).min(ks_in - 2);
                                let f = if (j >> 4) >= ks_in - 1 { 16 } else { j & 15 };
                                if f == 16 {
                                    ((k + 1) * st_in, None)
                                } else if f == 0 {
                                    (k * st_in, None)
                                } else {
                                    (k * st_in, Some((k + 1) * st_in))
                                }
                        }
                    }
                };

                for &ok_idx in &outer_k_idxs[..outer_combos] {
                    let k0 = ok_idx + in_off0;
                    if sc < local_min[k0] {
                            local_min[k0] = sc;
                    }
                    local_touched[k0] = true;
                    if let Some(off1) = in_off1_opt {
                            let k1 = ok_idx + off1;
                            if sc < local_min[k1] {
                                local_min[k1] = sc;
                        }
                            local_touched[k1] = true;
                    }
                }
            }

            for d in (0..outer_ndim).rev() {
                coord[d] += 1;
                if coord[d] < shape[d] {
                    break;
                }
                coord[d] = 0;
            }
        }
        (local_min, local_touched)
    });

    let mut knot_min = vec![255u8; total_knots];
    let mut knot_touched = vec![false; total_knots];
    for (lm, lt) in knot_parts {
        for i in 0..total_knots {
            if lt[i] {
                knot_touched[i] = true;
                if lm[i] < knot_min[i] {
                    knot_min[i] = lm[i];
                }
            }
        }
    }

    let Some(mut prev) = knot_min
        .iter()
        .zip(knot_touched.iter())
        .find_map(|(&v, &t)| t.then_some(v))
    else {
        return Ok(None);
    };
    for i in 0..total_knots {
        if knot_touched[i] {
            prev = knot_min[i];
        } else {
            knot_min[i] = prev;
        }
    }

    // Score expected net saved bits across valid finite pixels using row-incremental `SmoothKnot` evaluation:
    let pt_cost_elem = (dtype.bit_width() + 2) as f64;
    let score_parts = run_deterministic_row_blocks(outer_rows, num_threads, n, |r0, r1| {
        let mut blk_gross = 0.0f64;
        let mut blk_out = 0.0f64;
        let mut coord = vec![0usize; ndim];
        unflatten_outer_coord(r0, shape, &mut coord);
        let mut row_lvs = Vec::with_capacity(row_len);

        for r in r0..r1 {
            coord[d_in] = 0;
            row_lvs.clear();
            eval_smooth_knot_row_append(
                &axis_modes,
                &knot_shape,
                &knot_strides,
                &knot_min,
                &coord,
                d_in,
                row_len,
                &mut row_lvs,
            );

            let mut base_mi = 0usize;
            for ma in 0..m_rank.saturating_sub(if last_map_varies { 1 } else { 0 }) {
                let da = offset + ma;
                if map_shape[ma] > 1 {
                    base_mi += coord[da] * map_strides[ma];
                }
            }
            let fixed_v = if !last_map_varies {
                map_vals[base_mi]
            } else {
                0.0
            };
            let row_start = r * row_len;

            for (j, &lv) in row_lvs.iter().enumerate() {
                let idx = row_start + j;
                let raw = read_raw_element(data, dtype, idx);
                if nodata.is_nodata_raw(dtype, raw)
                    || sem_active.is_some_and(|sd| sd.contains(dtype, raw))
                    || (dtype.is_float() && !raw_float_is_finite(dtype, raw))
                {
                    continue;
                }
                let ei = if last_map_varies {
                    map_vals[base_mi + j]
                } else {
                    fixed_v
                };
                if ei <= 0.0 && dtype.is_float() {
                    continue;
                }
                if thresh[lv as usize] <= ei {
                    blk_gross += gain_bits[lv as usize];
                } else {
                    blk_out += pt_cost_elem;
                }
            }

            for d in (0..outer_ndim).rev() {
                coord[d] += 1;
                if coord[d] < shape[d] {
                    break;
                }
                coord[d] = 0;
            }
        }
        (blk_gross, blk_out)
    });

    let mut gross_saved = 0.0f64;
    let mut outlier_cost = 0.0f64;
    for (bg, bo) in score_parts {
        gross_saved += bg;
        outlier_cost += bo;
    }

    let spec = if dtype.is_float() {
        ChunkLossySpec::SmoothKnotFloat {
            axis_modes,
            knot_shape,
            knot_strides,
            knots: knot_min,
            base_sbits: base_param,
            b_bits,
        }
    } else {
        ChunkLossySpec::SmoothKnotInt {
            axis_modes,
            knot_shape,
            knot_strides,
            knots: knot_min,
            base_half: base_param,
        }
    };

    let mut hw = BitWriter::new();
    let kp = spec.write(&mut hw, dtype)?;
    let hdr_bits = (hw.bit_len() + kp.map_or(0, |b| b.len() * 8)) as f64;
    let net_saved = gross_saved - outlier_cost - hdr_bits;
    Ok(Some((spec, net_saved)))
}

/// When `DitherMode::None` is active and `nodata` is an in-band finite scalar (`IntBits` or finite
/// `FloatBits`), a quantization step in `(max_error, 2 * max_error]` whose lattice hits `nodata`
/// leaves a `2 * (step - max_error)` dead zone around `nodata` where neither `q_nd` (forbidden)
/// nor `q_nd +- 1` satisfies `|x_hat - x| <= max_error`, forcing near-`nodata` foreground samples
/// into raw `pt_words`. Stepping down by 1 octave (`step <= max_error` on floats, `step <= floor(max_error) + 1`
/// on integers) whenever sampled collisions cost `> 1` bit/element eliminates `pt_words` completely.
#[allow(clippy::too_many_arguments)]
pub fn adjust_spec_for_undithered_nodata_collision(
    spec: ChunkLossySpec,
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    sem_cat_dict: Option<&ChunkCategoricalDict>,
    tol: Tolerance,
    err_map: Option<(&[u8], &[usize], f64)>,
) -> ChunkLossySpec {
    let Ok(n) = checked_num_elements(shape) else {
        return spec;
    };
    if n == 0 {
        return spec;
    }
    let width_mask = dtype.width_mask();
    let bw_bits = dtype.bit_width() as usize;
    let NodataValue::Bits(nd_raw_bits) = nodata else {
        return spec;
    };
    if dtype.is_float() && !raw_float_is_finite(dtype, nd_raw_bits) {
        return spec;
    }

    let scalar_e = match tol {
        Tolerance::Absolute { max_error } => max_error,
        Tolerance::AbsAndRel { max_abs_error, .. } if max_abs_error > 0.0 => max_abs_error,
        _ => 0.0,
    };
    if err_map.is_none() && !(scalar_e > 0.0 && scalar_e.is_finite()) {
        return spec;
    }

    let ndim = shape.len();
    let data_strides = compute_strides(shape);
    let map_info = err_map.map(|(mle, msh, msc)| {
        let mr = msh.len();
        (mle, msh, msc, compute_strides(msh), ndim.saturating_sub(mr))
    });
    let sem_active = sem_cat_dict.filter(|d| d.is_semantic_protected);
    let sample_thresh: u64 = if n <= 32_768 {
        u64::MAX
    } else {
        (((32_768u128) << 64) / (n as u128)) as u64
    };

    let slice_ax_opt = match &spec {
        ChunkLossySpec::ExactSlicesInt { axis, .. }
        | ChunkLossySpec::ExactSlicesFloat { axis, .. } => Some(*axis),
        _ => None,
    };

    // Deterministic Weyl sample of valid elements `(slice_coord, raw_val, elem_max_err)`:
    let mut samples: Vec<(usize, u64, f64)> = Vec::with_capacity(n.min(32_768));
    for idx in 0..n {
        if (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) > sample_thresh {
            continue;
        }
        let r0 = read_raw_element(data, dtype, idx) & width_mask;
        if nodata.is_nodata_raw(dtype, r0)
            || sem_active.is_some_and(|sd| sd.contains(dtype, r0))
            || (dtype.is_float() && !raw_float_is_finite(dtype, r0))
        {
            continue;
        }
        let mut sc_c = 0usize;
        let ei = if let Some((mle, msh, msc, ref mst, off)) = map_info {
            let mut rem = idx;
            let mut mi = 0usize;
            for d in 0..ndim {
                let c = rem / data_strides[d];
                rem %= data_strides[d];
                if slice_ax_opt == Some(d) {
                    sc_c = c;
                }
                if d >= off {
                    let md = d - off;
                    if msh[md] > 1 {
                        mi += c * mst[md];
                    }
                }
            }
            let b = mi * 8;
            f64::from_le_bytes(mle[b..b + 8].try_into().unwrap()) * msc
        } else {
            if let Some(ax) = slice_ax_opt {
                sc_c = (idx / data_strides[ax]) % shape[ax];
            }
            scalar_e
        };
        if ei.is_finite() && ei > 0.0 {
            samples.push((sc_c, r0, ei));
        }
    }
    if samples.is_empty() {
        return spec;
    }

    let eval_int_step_ok = |st_cand: u64, slice_filter: Option<usize>| -> bool {
        if st_cand < 5 {
            return true;
        }
        let nd_m = nd_raw_bits & width_mask;
        let q_nd = crate::dither::quantize_int_odd_step(dtype, nd_m, st_cand, 0);
        if (crate::dither::int_dither_recon(dtype, q_nd, st_cand, 0) & width_mask) != nd_m {
            return true;
        }
        let rh_m1 =
            crate::dither::int_dither_recon(dtype, q_nd.saturating_sub(1), st_cand, 0) & width_mask;
        let rh_p1 =
            crate::dither::int_dither_recon(dtype, q_nd.saturating_add(1), st_cand, 0) & width_mask;
        let ok_m1 = !nodata.is_nodata_raw(dtype, rh_m1)
            && !sem_active.is_some_and(|sd| sd.contains(dtype, rh_m1));
        let ok_p1 = !nodata.is_nodata_raw(dtype, rh_p1)
            && !sem_active.is_some_and(|sd| sd.contains(dtype, rh_p1));
        let int_err = |ra: u64, rb: u64| -> f64 {
            if dtype.is_unsigned_int() {
                ra.abs_diff(rb) as f64
            } else {
                (crate::dtype::int_raw_to_signed(dtype, ra) as i128
                    - crate::dtype::int_raw_to_signed(dtype, rb) as i128)
                    .abs() as f64
            }
        };
        let mut n_val = 0usize;
        let mut n_fail = 0usize;
        for &(sc_c, r0, ei) in &samples {
            if slice_filter.is_some_and(|f| f != sc_c) {
                continue;
            }
            n_val += 1;
            if ei >= 1.0 && crate::dither::quantize_int_odd_step(dtype, r0, st_cand, 0) == q_nd {
                let cov_m1 = ok_m1 && int_err(rh_m1, r0) <= ei;
                let cov_p1 = ok_p1 && int_err(rh_p1, r0) <= ei;
                if !cov_m1 && !cov_p1 {
                    n_fail += 1;
                }
            }
        }
        !(n_val > 0 && n_fail * (bw_bits + 12) > n_val)
    };
    let check_int_step = |st: u64, slice_filter: Option<usize>| -> Option<u64> {
        if st < 5 || eval_int_step_ok(st, slice_filter) {
            return None;
        }
        let half_st = (st - 1) / 2;
        if half_st <= 32 {
            let mut m = half_st - 1;
            while m >= 1 {
                let s_cand = 2 * m + 1;
                if eval_int_step_ok(s_cand, slice_filter) {
                    return Some(s_cand);
                }
                m -= 1;
            }
            return Some(3);
        }
        let mut lo = 1u64;
        let mut hi = half_st - 1;
        let mut best = 3u64;
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            let s_cand = 2 * mid + 1;
            if eval_int_step_ok(s_cand, slice_filter) {
                best = s_cand;
                lo = mid + 1;
            } else if mid == 0 {
                break;
            } else {
                hi = mid - 1;
            }
        }
        (best < st).then_some(best)
    };

    let eval_flt_scale_ok = |sb: u64, bb: u32, slice_filter: Option<usize>| -> bool {
        let v_nd = raw_float_to_f64(dtype, nd_raw_bits);
        let step = raw_float_to_f64(dtype, sb) * (2.0 * ((1u64 << bb) as f64));
        if !(step > 0.0) || !step.is_finite() {
            return true;
        }
        let qf_nd = (v_nd / step).round();
        if !qf_nd.is_finite() || qf_nd.abs() > 1e15 {
            return true;
        }
        let q_nd = qf_nd as i64;
        let rh_nd = soft_ieee_mul_i64(q_nd << (bb + 1), sb, dtype) & width_mask;
        if !nodata.is_nodata_raw(dtype, rh_nd) {
            return true;
        }
        let rh_m1 = soft_ieee_mul_i64((q_nd - 1) << (bb + 1), sb, dtype) & width_mask;
        let rh_p1 = soft_ieee_mul_i64((q_nd + 1) << (bb + 1), sb, dtype) & width_mask;
        let xm1 = raw_float_to_f64(dtype, rh_m1);
        let xp1 = raw_float_to_f64(dtype, rh_p1);
        let ok_m1 = raw_float_is_finite(dtype, rh_m1)
            && !nodata.is_nodata_raw(dtype, rh_m1)
            && !sem_active.is_some_and(|sd| sd.contains(dtype, rh_m1));
        let ok_p1 = raw_float_is_finite(dtype, rh_p1)
            && !nodata.is_nodata_raw(dtype, rh_p1)
            && !sem_active.is_some_and(|sd| sd.contains(dtype, rh_p1));
        let mut n_val = 0usize;
        let mut n_fail = 0usize;
        for &(sc_c, r0, ei) in &samples {
            if slice_filter.is_some_and(|f| f != sc_c) {
                continue;
            }
            n_val += 1;
            let x = raw_float_to_f64(dtype, r0);
            let qf = (x / step).round();
            if qf.is_finite() && (qf as i64) == q_nd {
                let cov_m1 = ok_m1 && (xm1 - x).abs() <= ei;
                let cov_p1 = ok_p1 && (xp1 - x).abs() <= ei;
                if !cov_m1 && !cov_p1 {
                    n_fail += 1;
                }
            }
        }
        !(n_val > 0 && n_fail * (bw_bits + 12) > n_val)
    };
    let check_flt_scale = |sb: u64, bb: u32, slice_filter: Option<usize>| -> Option<(u64, u32)> {
        if eval_flt_scale_ok(sb, bb, slice_filter) {
            return None;
        }
        let step = raw_float_to_f64(dtype, sb) * (2.0 * ((1u64 << bb) as f64));
        if !(step > 0.0) || !step.is_finite() {
            return None;
        }
        for mult in [
            0.42044820762685725,
            0.3535533905932738,
            0.29730177875068026,
            0.25,
            0.1767766952966369,
            0.125,
        ] {
            if let Some((sb2, bb2, st2)) = select_float_dither_scale(dtype, mult * step)
                && st2 < step
                && eval_flt_scale_ok(sb2, bb2, slice_filter)
            {
                return Some((sb2, bb2));
            }
        }
        if let Some((sb2, bb2, st2)) = select_float_dither_scale(dtype, 0.125 * step)
            && st2 < step
        {
            return Some((sb2, bb2));
        }
        None
    };

    match spec {
        ChunkLossySpec::IntUniform { step } => {
            if let Some(st2) = check_int_step(step, None) {
                ChunkLossySpec::IntUniform { step: st2 }
            } else {
                ChunkLossySpec::IntUniform { step }
            }
        }
        ChunkLossySpec::ExactSlicesInt { axis, mut steps } => {
            for (c, st) in steps.iter_mut().enumerate() {
                if let Some(st2) = check_int_step(*st, Some(c)) {
                    *st = st2;
                }
            }
            ChunkLossySpec::ExactSlicesInt { axis, steps }
        }
        ChunkLossySpec::FloatAbsUniform {
            scale_sub_bits,
            b_bits,
        } => {
            if let Some((sb2, bb2)) = check_flt_scale(scale_sub_bits, b_bits, None) {
                ChunkLossySpec::FloatAbsUniform {
                    scale_sub_bits: sb2,
                    b_bits: bb2,
                }
            } else {
                ChunkLossySpec::FloatAbsUniform {
                    scale_sub_bits,
                    b_bits,
                }
            }
        }
        ChunkLossySpec::ExactSlicesFloat { axis, mut scales } => {
            for (c, sc_opt) in scales.iter_mut().enumerate() {
                if let Some((sb, bb)) = *sc_opt
                    && let Some((sb2, bb2)) = check_flt_scale(sb, bb, Some(c))
                {
                    *sc_opt = Some((sb2, bb2));
                }
            }
            ChunkLossySpec::ExactSlicesFloat { axis, scales }
        }
        ChunkLossySpec::SmoothKnotInt {
            axis_modes,
            knot_shape,
            knot_strides,
            knots,
            base_half,
        } => {
            let st0 = base_half.saturating_mul(2).saturating_add(1);
            if base_half >= 2 && check_int_step(st0, None).is_some() {
                ChunkLossySpec::SmoothKnotInt {
                    axis_modes,
                    knot_shape,
                    knot_strides,
                    knots,
                    base_half: base_half / 2,
                }
            } else {
                ChunkLossySpec::SmoothKnotInt {
                    axis_modes,
                    knot_shape,
                    knot_strides,
                    knots,
                    base_half,
                }
            }
        }
        ChunkLossySpec::SmoothKnotFloat {
            axis_modes,
            knot_shape,
            knot_strides,
            knots,
            base_sbits,
            b_bits,
        } => {
            let m = dtype.mantissa_bits();
            if (base_sbits >> m) > 1 && check_flt_scale(base_sbits, b_bits, None).is_some() {
                ChunkLossySpec::SmoothKnotFloat {
                    axis_modes,
                    knot_shape,
                    knot_strides,
                    knots,
                    base_sbits: base_sbits - (1u64 << m),
                    b_bits,
                }
            } else {
                ChunkLossySpec::SmoothKnotFloat {
                    axis_modes,
                    knot_shape,
                    knot_strides,
                    knots,
                    base_sbits,
                    b_bits,
                }
            }
        }
        other => other,
    }
}
