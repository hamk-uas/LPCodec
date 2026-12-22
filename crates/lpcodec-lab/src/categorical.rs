//! Unified categorical-value dictionary, 3D causal neighbor-match + `Dual(Subexp | Rice)` rank
//! coding, pure classification/segmentation sub-chunks (`2 <= K <= 256`), and mixed
//! categorical-plus-continuous sub-chunk overlays for `LPCodecD`.
//!
//! Design invariants:
//! 1. **Zero new probability tables or state machines:** Reuses `encode_mask`/`decode_mask` (`mask.rs`)
//!    and bounded Howard–Vitter `Subexp(k)` / escape-bounded `Rice(k)+Esc16` (`subexp.rs`).
//! 2. **100% FPU-free integer-only decoder:** All dictionary lookups, Lehmer/truncated-binary active
//!    subset permutations, and 3D `(left, above, prev_slice)` neighbor-match reconstructions execute
//!    in bounded integer arithmetic with strict range validation on untrusted bytes.
//! 3. **Unified treatment across pure classification and mixed continuous+sentinel arrays:**
//!    - `is_semantic_protected == false`: Auto-discovered chunk dictionary (`2 <= D <= 4096`) for
//!      lossless categorical/segmentation arrays (`esa_worldcover_2d`, `hls_s30_fmask_3d`,
//!      `usda_cdl_crops_3d`, `totalseg_ct_organs_3d`, `janelia_organelle_seg_3d`, `allen_brain_ccfv3_3d`).
//!    - `is_semantic_protected == true`: User-declared `categorical_values` (`1 <= D <= 4096`) kept
//!      100% bit-exact in both lossless and lossy modes, isolated from continuous linear prediction,
//!      protected against lossy reconstruction collisions (`out[i] in C <=> in[i] in C`), and
//!      preserved with `0.000000` drift across decode-blind `reencode_preserving_dither`.

use crate::bitstream::{BitReader, BitWriter};
use crate::dtype::{Dtype, NodataValue, raw_float_is_finite, read_raw_element};
use crate::error::LpcodecError;
use crate::mask::{MaskCoding, decode_mask, encode_mask};
use crate::order::compute_strides;
use crate::subexp::{
    best_unsigned_subexp_k, read_unsigned_subexp, unsigned_bit_depth, write_unsigned_subexp,
};

pub const MAX_CHUNK_CAT_DICT: usize = 4096;
pub const MAX_TILE_PALETTE: usize = 256;
const UNSIGNED_RICE_ESC_CAP: u64 = 16;

/// Chunk-level dictionary of distinct `W`-bit categorical values stored once in the chunk header.
#[derive(Debug, Clone)]
pub struct ChunkCategoricalDict {
    /// Distinct raw element bit patterns (`1..=MAX_CHUNK_CAT_DICT`), masked to `dtype.width_mask()`,
    /// ordered by descending chunk frequency.
    pub symbols: Vec<u64>,
    /// Sorted `(symbol_raw, dict_index)` pairs for zero-allocation `O(log D)` membership & index lookup.
    sorted_lookup: Vec<(u64, usize)>,
    /// `true` when explicitly requested by user `categorical_values`
    /// (enables mixed categorical+continuous overlays and bidirectional lossy collision protection);
    /// `false` when auto-discovered for a pure lossless categorical/segmentation chunk.
    pub is_semantic_protected: bool,
}

impl PartialEq for ChunkCategoricalDict {
    fn eq(&self, other: &Self) -> bool {
        self.is_semantic_protected == other.is_semantic_protected && self.symbols == other.symbols
    }
}
impl Eq for ChunkCategoricalDict {}

impl ChunkCategoricalDict {
    /// Construct a validated `ChunkCategoricalDict` from an ordered deduplicated symbol list.
    pub fn from_ordered_symbols(
        symbols: Vec<u64>,
        dtype: Dtype,
        is_semantic_protected: bool,
    ) -> Result<Self, LpcodecError> {
        if symbols.is_empty() || symbols.len() > MAX_CHUNK_CAT_DICT {
            return Err(LpcodecError::InvalidConfig(
                "ChunkCategoricalDict length must be in 1..=4096",
            ));
        }
        let mask = dtype.width_mask();
        let mut masked = Vec::with_capacity(symbols.len());
        for s in symbols {
            masked.push(s & mask);
        }
        let mut sorted_lookup: Vec<(u64, usize)> = masked
            .iter()
            .copied()
            .enumerate()
            .map(|(i, s)| (s, i))
            .collect();
        sorted_lookup.sort_unstable_by_key(|&(s, _)| s);
        for w in sorted_lookup.windows(2) {
            if w[0].0 == w[1].0 {
                return Err(LpcodecError::InvalidHeader(
                    "duplicate symbol in ChunkCategoricalDict",
                ));
            }
        }
        Ok(Self {
            symbols: masked,
            sorted_lookup,
            is_semantic_protected,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.symbols.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.symbols.is_empty()
    }

    #[inline]
    pub fn index_of(&self, dtype: Dtype, raw: u64) -> Option<usize> {
        let rc = raw & dtype.width_mask();
        self.sorted_lookup
            .binary_search_by_key(&rc, |&(s, _)| s)
            .ok()
            .map(|pos| self.sorted_lookup[pos].1)
    }

    #[inline]
    pub fn contains(&self, dtype: Dtype, raw: u64) -> bool {
        self.index_of(dtype, raw).is_some()
    }

    /// Serialize `has_cat_dict` + optional `ChunkCategoricalDict` into `writer`.
    pub fn write_opt(
        opt: Option<&Self>,
        writer: &mut BitWriter,
        dtype: Dtype,
    ) {
        let Some(dict) = opt else {
            writer.write_bit(false);
            return;
        };
        writer.write_bit(true);
        writer.write_bit(dict.is_semantic_protected);
        write_unsigned_subexp(writer, (dict.symbols.len() - 1) as u64, 4, 16);
        let w = dtype.bit_width();
        let mask = dtype.width_mask();
        for &sym in &dict.symbols {
            writer.write_bits(sym & mask, w);
        }
    }

    /// Deserialize `has_cat_dict` + optional `ChunkCategoricalDict` from `reader`.
    pub fn read_opt(
        reader: &mut BitReader<'_>,
        dtype: Dtype,
        nodata: NodataValue,
    ) -> Result<Option<Self>, LpcodecError> {
        if !reader.read_bit()? {
            return Ok(None);
        }
        let is_semantic_protected = reader.read_bit()?;
        let len_m1 = read_unsigned_subexp(reader, 4, 16)? as usize;
        let len = len_m1
            .checked_add(1)
            .ok_or(LpcodecError::InvalidHeader("ChunkCategoricalDict length overflow"))?;
        if len == 0 || len > MAX_CHUNK_CAT_DICT || (!is_semantic_protected && len < 2) {
            return Err(LpcodecError::InvalidHeader(
                "invalid ChunkCategoricalDict length",
            ));
        }
        let w = dtype.bit_width();
        let mask = dtype.width_mask();
        let mut symbols = Vec::with_capacity(len);
        for _ in 0..len {
            let sym = reader.read_bits(w)? & mask;
            if nodata.is_nodata_raw(dtype, sym) {
                return Err(LpcodecError::InvalidHeader(
                    "nodata symbol inside ChunkCategoricalDict",
                ));
            }
            symbols.push(sym);
        }
        Self::from_ordered_symbols(symbols, dtype, is_semantic_protected).map(Some)
    }
}

#[inline]
pub fn ceil_log2_usize(k: usize) -> u32 {
    if k <= 1 {
        0
    } else {
        usize::BITS - (k - 1).leading_zeros()
    }
}

/// Write a truncated binary symbol `x in 0..alphabet` (`alphabet >= 1`).
#[inline]
pub fn write_truncated_binary(writer: &mut BitWriter, x: usize, alphabet: usize) {
    if alphabet <= 1 {
        return;
    }
    let b = ceil_log2_usize(alphabet);
    let hi = 1usize << b;
    let threshold = hi - alphabet;
    if x < threshold {
        if b > 1 {
            writer.write_bits(x as u64, b - 1);
        }
    } else {
        let code = x + threshold;
        if b > 1 {
            writer.write_bits((code >> 1) as u64, b - 1);
        }
        writer.write_bit((code & 1) != 0);
    }
}

/// Read a truncated binary symbol in `0..alphabet`.
#[inline]
pub fn read_truncated_binary(
    reader: &mut BitReader<'_>,
    alphabet: usize,
) -> Result<usize, LpcodecError> {
    if alphabet <= 1 {
        return Ok(0);
    }
    let b = ceil_log2_usize(alphabet);
    let hi = 1usize << b;
    let threshold = hi - alphabet;
    let v = if b > 1 {
        reader.read_bits(b - 1)? as usize
    } else {
        0
    };
    if v < threshold {
        Ok(v)
    } else {
        let next_bit = reader.read_bit()? as usize;
        let idx = ((v << 1) | next_bit) - threshold;
        if idx >= alphabet {
            Err(LpcodecError::InvalidHeader(
                "truncated binary index out of range",
            ))
        } else {
            Ok(idx)
        }
    }
}

#[inline]
fn write_unsigned_rice_esc16(writer: &mut BitWriter, z: u64, k: u32, width: u32) {
    let q = z >> k;
    if q < UNSIGNED_RICE_ESC_CAP {
        if q > 0 {
            writer.write_ones(q as u32);
        }
        writer.write_bit(false);
        if k > 0 {
            writer.write_bits(z & ((1u64 << k) - 1), k);
        }
    } else {
        writer.write_ones(UNSIGNED_RICE_ESC_CAP as u32);
        let d = unsigned_bit_depth(z).clamp(1, width);
        let d_bits = ceil_log2_usize(width as usize).max(1);
        writer.write_bits((d - 1) as u64, d_bits);
        if d > 1 {
            writer.write_bits(z & ((1u64 << (d - 1)) - 1), d - 1);
        }
    }
}

#[inline]
fn read_unsigned_rice_esc16(
    reader: &mut BitReader<'_>,
    k: u32,
    width: u32,
) -> Result<u64, LpcodecError> {
    let q = reader.read_unary_ones_capped(UNSIGNED_RICE_ESC_CAP as u32)? as u64;
    if q < UNSIGNED_RICE_ESC_CAP {
        let rem = if k > 0 { reader.read_bits(k)? } else { 0 };
        Ok((q << k) | rem)
    } else {
        let d_bits = ceil_log2_usize(width as usize).max(1);
        let d = (reader.read_bits(d_bits)? as u32) + 1;
        if d == 0 || d > width {
            return Err(LpcodecError::InvalidHeader(
                "categorical Rice escape bit depth out of range",
            ));
        }
        if d == 1 {
            Ok(1)
        } else {
            let low = reader.read_bits(d - 1)?;
            Ok((1u64 << (d - 1)) | low)
        }
    }
}

#[inline]
fn solve_dual_rank_coder(ranks: &[usize], max_alpha: usize) -> (bool, u32) {
    if ranks.is_empty() || max_alpha <= 1 {
        return (false, 0);
    }
    let width = ceil_log2_usize(max_alpha).clamp(1, 16);
    let mut counts = [0u64; 65];
    for &r in ranks {
        let d = unsigned_bit_depth(r as u64).min(width) as usize;
        counts[d] += 1;
    }
    let (best_sk, sub_body) = best_unsigned_subexp_k(&counts, width, 0);

    let mut best_rice: Option<(u32, usize)> = None;
    for rk in 0..width {
        let mut wr = BitWriter::new();
        for &r in ranks {
            write_unsigned_rice_esc16(&mut wr, r as u64, rk, width);
            if wr.bit_len() >= sub_body as usize {
                break;
            }
        }
        if (wr.bit_len() as u64) < sub_body
            && best_rice.is_none_or(|(_, b)| wr.bit_len() < b)
        {
            best_rice = Some((rk, wr.bit_len()));
        }
    }

    if let Some((rk, _)) = best_rice {
        (true, rk)
    } else {
        (false, best_sk)
    }
}

/// Write an ordered subset `active_dict_idxs[0..k_sym]` (`1 <= k_sym <= 256`, frequency-ordered)
/// chosen from `0..dict_len` using sorted delta coding + Lehmer truncated-binary permutation.
fn write_ordered_dict_subset(
    writer: &mut BitWriter,
    active_dict_idxs: &[usize],
    dict_len: usize,
) {
    let k_sym = active_dict_idxs.len();
    debug_assert!((1..=MAX_TILE_PALETTE).contains(&k_sym));
    if k_sym == 1 {
        write_truncated_binary(writer, active_dict_idxs[0], dict_len);
        return;
    }
    let idx_w = ceil_log2_usize(dict_len.max(2)).max(1);
    let mut sorted = active_dict_idxs.to_vec();
    sorted.sort_unstable();
    write_unsigned_subexp(writer, sorted[0] as u64, 3.min(idx_w - 1), idx_w);
    for pair in sorted.windows(2) {
        let gap = (pair[1] - pair[0] - 1) as u64;
        write_unsigned_subexp(writer, gap, 2.min(idx_w - 1), idx_w);
    }

    let is_sorted_ident = active_dict_idxs.windows(2).all(|w| w[0] < w[1]);
    writer.write_bit(is_sorted_ident);
    if !is_sorted_ident {
        let mut pool = sorted;
        for &target in active_dict_idxs {
            let pos = pool.iter().position(|&x| x == target).unwrap_or(0);
            write_truncated_binary(writer, pos, pool.len());
            pool.remove(pos);
        }
    }
}

fn read_ordered_dict_subset(
    reader: &mut BitReader<'_>,
    k_sym: usize,
    dict_len: usize,
) -> Result<Vec<usize>, LpcodecError> {
    if k_sym == 0 || k_sym > MAX_TILE_PALETTE || k_sym > dict_len {
        return Err(LpcodecError::InvalidHeader(
            "invalid active subset size for ChunkCategoricalDict",
        ));
    }
    if k_sym == 1 {
        let idx = read_truncated_binary(reader, dict_len)?;
        return Ok(vec![idx]);
    }
    let idx_w = ceil_log2_usize(dict_len.max(2)).max(1);
    let mut sorted = Vec::with_capacity(k_sym);
    let first = read_unsigned_subexp(reader, 3.min(idx_w - 1), idx_w)? as usize;
    if first >= dict_len {
        return Err(LpcodecError::InvalidHeader(
            "categorical subset start index out of range",
        ));
    }
    sorted.push(first);
    for _ in 1..k_sym {
        let gap = read_unsigned_subexp(reader, 2.min(idx_w - 1), idx_w)? as usize;
        let prev = *sorted.last().unwrap();
        let next = prev
            .checked_add(gap)
            .and_then(|v| v.checked_add(1))
            .ok_or(LpcodecError::InvalidHeader("categorical subset index overflow"))?;
        if next >= dict_len {
            return Err(LpcodecError::InvalidHeader(
                "categorical subset index exceeds dict_len",
            ));
        }
        sorted.push(next);
    }

    let is_sorted_ident = reader.read_bit()?;
    if is_sorted_ident {
        return Ok(sorted);
    }
    let mut pool = sorted;
    let mut ordered = Vec::with_capacity(k_sym);
    for _ in 0..k_sym {
        let pos = read_truncated_binary(reader, pool.len())?;
        ordered.push(pool.remove(pos));
    }
    Ok(ordered)
}

/// Encode an `n`-element categorical index grid `sym_idx[0..n]` (`0 <= sym_idx[i] < k_sym` on
/// `valid[i] == true`, `2 <= k_sym <= 257`), competing Gray-coded bit-planes (`k_sym <= 32`)
/// against 3D causal neighbor-match (`left`, `above`, `prev_slice`) + `Dual(Subexp | Rice)` ranks.
pub fn encode_nd_index_grid(
    writer: &mut BitWriter,
    sym_idx: &[usize],
    valid: &[bool],
    k_sym: usize,
    eff_shape: &[usize],
    mask_coding: MaskCoding,
) {
    let n = sym_idx.len();
    debug_assert_eq!(n, valid.len());
    debug_assert!((2..=MAX_TILE_PALETTE + 1).contains(&k_sym));

    // Candidate A (`submode = false`): Gray-coded bit-planes (available when `k_sym <= 32`).
    let gray_opt = if k_sym <= 32 {
        let bits_idx = ceil_log2_usize(k_sym) as usize;
        let mut gw = BitWriter::new();
        gw.write_bit(false);
        let mut plane = vec![false; n];
        for bp in 0..bits_idx {
            let first_val = (0..n)
                .find(|&i| valid[i])
                .map_or(false, |i0| (((sym_idx[i0] ^ (sym_idx[i0] >> 1)) >> bp) & 1) != 0);
            let mut prev_b = first_val;
            for i in 0..n {
                if valid[i] {
                    let g = sym_idx[i] ^ (sym_idx[i] >> 1);
                    prev_b = ((g >> bp) & 1) != 0;
                }
                plane[i] = prev_b;
            }
            encode_mask(&mut gw, &plane, eff_shape, mask_coding);
        }
        Some(gw)
    } else {
        None
    };

    // Candidate B (`submode = true` when `k_sym <= 32`, unconditional when `k_sym > 32`):
    // Single-pass interleaved 3D Causal Neighbor-Match (`left`, `above`, `prev_slice`) + `Dual(Subexp | Rice)`.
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

    // Carry forward `same_left` across don't-care positions (`!valid[i] || col == 0 || !valid[i - 1]`)
    // so row starts and `nodata` spans never inject artificial run-breaking transitions!
    let first_sl = (0..n)
        .find_map(|i| {
            let col = if m >= 1 { i % inner_len } else { 0 };
            (valid[i] && col > 0 && valid[i - 1]).then(|| sym_idx[i] == sym_idx[i - 1])
        })
        .unwrap_or(false);
    let mut same_left = vec![false; n];
    let mut prev_sl = first_sl;
    for i in 0..n {
        let col = if m >= 1 { i % inner_len } else { 0 };
        if valid[i] && col > 0 && valid[i - 1] {
            prev_sl = sym_idx[i] == sym_idx[i - 1];
        }
        same_left[i] = prev_sl;
    }

    // Dry pass to collect mismatch ranks (`rem_alpha > 1`) when `k_sym > 4` (`k_sym <= 4` uses truncated binary directly):
    // Note: at `i = 0` (or after `nodata` with no valid neighbors), `rem_alpha == k_sym`, so `max_rem_alpha = k_sym`!
    let max_rem_alpha = k_sym.max(2);
    let rank_width = ceil_log2_usize(max_rem_alpha).clamp(1, 16);
    let use_dual_coder = k_sym > 4;
    let mut dry_ranks: Vec<usize> = Vec::new();
    if use_dual_coder {
        for i in 0..n {
            if !valid[i] {
                continue;
            }
            let col = if m >= 1 { i % inner_len } else { 0 };
            let has_left = col > 0 && valid[i - 1];
            if has_left && same_left[i] {
                continue;
            }
            let left_sym = has_left.then(|| sym_idx[i - 1]);
            let above_sym = (m >= 2 && (i % plane_stride) >= row_stride && valid[i - row_stride])
                .then(|| sym_idx[i - row_stride])
                .filter(|&a| Some(a) != left_sym);
            let prev_sym = (m >= 3 && (i % vol_stride) >= plane_stride && valid[i - plane_stride])
                .then(|| sym_idx[i - plane_stride])
                .filter(|&p| Some(p) != left_sym && Some(p) != above_sym);

            let cur = sym_idx[i];
            if above_sym == Some(cur) || prev_sym == Some(cur) {
                continue;
            }
            let mut rank = 0usize;
            let mut rem_alpha = 0usize;
            for s in 0..k_sym {
                if Some(s) == left_sym || Some(s) == above_sym || Some(s) == prev_sym {
                    continue;
                }
                if s < cur {
                    rank += 1;
                }
                rem_alpha += 1;
            }
            if rem_alpha > 1 {
                dry_ranks.push(rank);
            }
        }
    }
    let (is_rice, rank_k) = if use_dual_coder && !dry_ranks.is_empty() {
        solve_dual_rank_coder(&dry_ranks, max_rem_alpha)
    } else {
        (false, 0)
    };

    let mut nm_w = BitWriter::new();
    if k_sym <= 32 {
        nm_w.write_bit(true);
    }
    encode_mask(&mut nm_w, &same_left, eff_shape, mask_coding);
    if use_dual_coder {
        let has_any_rank = !dry_ranks.is_empty();
        nm_w.write_bit(has_any_rank);
        if has_any_rank {
            let k_hdr_bits = ceil_log2_usize(rank_width as usize).max(1);
            nm_w.write_bit(is_rice);
            nm_w.write_bits(rank_k as u64, k_hdr_bits);
        }
    }

    for i in 0..n {
        if !valid[i] {
            continue;
        }
        let col = if m >= 1 { i % inner_len } else { 0 };
        let has_left = col > 0 && valid[i - 1];
        if has_left && same_left[i] {
            continue;
        }
        let left_sym = has_left.then(|| sym_idx[i - 1]);
        let above_sym = (m >= 2 && (i % plane_stride) >= row_stride && valid[i - row_stride])
            .then(|| sym_idx[i - row_stride])
            .filter(|&a| Some(a) != left_sym);
        let prev_sym = (m >= 3 && (i % vol_stride) >= plane_stride && valid[i - plane_stride])
            .then(|| sym_idx[i - plane_stride])
            .filter(|&p| Some(p) != left_sym && Some(p) != above_sym);

        let cur = sym_idx[i];
        if let Some(ab) = above_sym {
            if cur == ab {
                nm_w.write_bit(true);
                continue;
            }
            nm_w.write_bit(false);
        }
        if let Some(pr) = prev_sym {
            if cur == pr {
                nm_w.write_bit(true);
                continue;
            }
            nm_w.write_bit(false);
        }

        let mut rank = 0usize;
        let mut rem_alpha = 0usize;
        for s in 0..k_sym {
            if Some(s) == left_sym || Some(s) == above_sym || Some(s) == prev_sym {
                continue;
            }
            if s < cur {
                rank += 1;
            }
            rem_alpha += 1;
        }
        if rem_alpha > 1 {
            if !use_dual_coder {
                write_truncated_binary(&mut nm_w, rank, rem_alpha);
            } else if is_rice {
                write_unsigned_rice_esc16(&mut nm_w, rank as u64, rank_k, rank_width);
            } else {
                write_unsigned_subexp(&mut nm_w, rank as u64, rank_k, rank_width);
            }
        }
    }

    if let Some(gw) = gray_opt
        && gw.bit_len() <= nm_w.bit_len()
    {
        writer.append_bitwriter(&gw);
    } else {
        writer.append_bitwriter(&nm_w);
    }
}

/// Decode an `n`-element categorical index grid written by `encode_nd_index_grid`.
pub fn decode_nd_index_grid(
    reader: &mut BitReader<'_>,
    n: usize,
    valid: &[bool],
    k_sym: usize,
    eff_shape: &[usize],
) -> Result<Vec<usize>, LpcodecError> {
    if !(2..=MAX_TILE_PALETTE + 1).contains(&k_sym) {
        return Err(LpcodecError::InvalidHeader("categorical k_sym out of range"));
    }
    let is_neighbor_match = if k_sym <= 32 {
        reader.read_bit()?
    } else {
        true
    };

    let mut sym_idx = vec![0usize; n];
    if !is_neighbor_match {
        let bits_idx = ceil_log2_usize(k_sym) as usize;
        let mut gray = vec![0usize; n];
        for bp in 0..bits_idx {
            let plane = decode_mask(reader, n, eff_shape)?;
            for i in 0..n {
                if plane[i] {
                    gray[i] |= 1usize << bp;
                }
            }
        }
        for i in 0..n {
            if valid[i] {
                let mut g = gray[i];
                let mut idx = g;
                while g > 0 {
                    g >>= 1;
                    idx ^= g;
                }
                if idx >= k_sym {
                    return Err(LpcodecError::InvalidHeader("palette Gray index out of range"));
                }
                sym_idx[i] = idx;
            }
        }
        return Ok(sym_idx);
    }

    let same_left = decode_mask(reader, n, eff_shape)?;
    let max_rem_alpha = k_sym.max(2);
    let rank_width = ceil_log2_usize(max_rem_alpha).clamp(1, 16);
    let use_dual_coder = k_sym > 4;
    let (has_any_rank, is_rice, rank_k) = if use_dual_coder {
        let har = reader.read_bit()?;
        if har {
            let k_hdr_bits = ceil_log2_usize(rank_width as usize).max(1);
            let ir = reader.read_bit()?;
            let rk = reader.read_bits(k_hdr_bits)? as u32;
            if rk >= rank_width {
                return Err(LpcodecError::InvalidHeader(
                    "categorical rank k out of range",
                ));
            }
            (true, ir, rk)
        } else {
            (false, false, 0)
        }
    } else {
        (true, false, 0)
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

    for i in 0..n {
        if !valid[i] {
            continue;
        }
        let col = if m >= 1 { i % inner_len } else { 0 };
        let has_left = col > 0 && valid[i - 1];
        if has_left && same_left[i] {
            sym_idx[i] = sym_idx[i - 1];
            continue;
        }
        let left_sym = has_left.then(|| sym_idx[i - 1]);
        let above_sym = (m >= 2 && (i % plane_stride) >= row_stride && valid[i - row_stride])
            .then(|| sym_idx[i - row_stride])
            .filter(|&a| Some(a) != left_sym);
        let prev_sym = (m >= 3 && (i % vol_stride) >= plane_stride && valid[i - plane_stride])
            .then(|| sym_idx[i - plane_stride])
            .filter(|&p| Some(p) != left_sym && Some(p) != above_sym);

        if let Some(ab) = above_sym
            && reader.read_bit()?
        {
            sym_idx[i] = ab;
            continue;
        }
        if let Some(pr) = prev_sym
            && reader.read_bit()?
        {
            sym_idx[i] = pr;
            continue;
        }

        let rem_alpha = k_sym
            - usize::from(left_sym.is_some())
            - usize::from(above_sym.is_some())
            - usize::from(prev_sym.is_some());
        if rem_alpha == 0 {
            return Err(LpcodecError::InvalidHeader(
                "categorical remaining alphabet empty",
            ));
        }
        let rank = if rem_alpha == 1 {
            0usize
        } else if !use_dual_coder {
            read_truncated_binary(reader, rem_alpha)?
        } else {
            if !has_any_rank {
                return Err(LpcodecError::InvalidHeader(
                    "categorical mismatch rank required when has_any_rank is false",
                ));
            }
            let rv = if is_rice {
                read_unsigned_rice_esc16(reader, rank_k, rank_width)?
            } else {
                read_unsigned_subexp(reader, rank_k, rank_width)?
            } as usize;
            if rv >= rem_alpha {
                return Err(LpcodecError::InvalidHeader(
                    "categorical rank exceeds remaining alphabet",
                ));
            }
            rv
        };

        let mut seen = 0usize;
        let mut decoded = None;
        for s in 0..k_sym {
            if Some(s) == left_sym || Some(s) == above_sym || Some(s) == prev_sym {
                continue;
            }
            if seen == rank {
                decoded = Some(s);
                break;
            }
            seen += 1;
        }
        sym_idx[i] = decoded.ok_or(LpcodecError::InvalidHeader(
            "categorical rank failed to resolve symbol",
        ))?;
    }

    Ok(sym_idx)
}

/// Try encoding a pure categorical (`2 <= K <= 256`) sub-chunk via `Palette` coding
/// (conditional prefix `110` on dense chunks, `1110` on `nodata`-capable chunks).
#[allow(clippy::too_many_arguments)]
pub fn try_encode_palette_subchunk(
    raw_perm: &[u64],
    valid: &[bool],
    eff_shape: &[usize],
    dtype: Dtype,
    nodata: NodataValue,
    has_nodata: bool,
    nan_payloads: &[u64],
    mask_coding: MaskCoding,
    chunk_dict: Option<&ChunkCategoricalDict>,
) -> Option<(BitWriter, usize, usize, usize, usize)> {
    let n = raw_perm.len();
    let num_valid = valid.iter().filter(|&&v| v).count();
    if num_valid < 16 {
        return None;
    }

    let mask_w = dtype.width_mask();
    let tile_cap = if chunk_dict.is_some() {
        MAX_TILE_PALETTE
    } else {
        32
    };
    let mut pal: Vec<(u64, usize)> = Vec::with_capacity(tile_cap.min(64));
    // Stack-resident 512-slot open-addressed hash table (`u16::MAX = empty`, `O(1)` lookup!):
    let mut ht_slot = [u16::MAX; 512];
    for (&r, &ok) in raw_perm.iter().zip(valid.iter()) {
        if !ok {
            continue;
        }
        let rc = r & mask_w;
        let mut h = ((rc.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 55) as usize;
        loop {
            let entry_idx = ht_slot[h];
            if entry_idx == u16::MAX {
                if pal.len() >= tile_cap {
                    return None;
                }
                ht_slot[h] = pal.len() as u16;
                pal.push((rc, 1));
                break;
            }
            let ei = entry_idx as usize;
            if pal[ei].0 == rc {
                pal[ei].1 += 1;
                break;
            }
            h = (h + 1) & 511;
        }
    }
    if pal.len() < 2 {
        return None;
    }

    pal.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let k_sym = pal.len();

    // Build sorted `(sym, pal_pos)` for `O(log K)` tile symbol lookup:
    let mut sorted_tile: Vec<(u64, usize)> = pal
        .iter()
        .enumerate()
        .map(|(i, &(sym, _))| (sym, i))
        .collect();
    sorted_tile.sort_unstable_by_key(|&(s, _)| s);

    let mut sym_idx = vec![0usize; n];
    for i in 0..n {
        if valid[i] {
            let rc = raw_perm[i] & mask_w;
            if let Ok(pos) = sorted_tile.binary_search_by_key(&rc, |&(s, _)| s) {
                sym_idx[i] = sorted_tile[pos].1;
            }
        }
    }

    let mut w_out = BitWriter::new();
    // Conditional `sc_mode` prefix for `Palette`: `110` (3b) when `nodata == None`, `1110` (4b) when `nodata != None`.
    w_out.write_bit(true);
    w_out.write_bit(true);
    if !matches!(nodata, NodataValue::None) {
        w_out.write_bit(true);
        w_out.write_bit(false);
        w_out.write_bit(has_nodata);
    } else {
        w_out.write_bit(false);
    }
    let sc_mode_bits = w_out.bit_len();

    let mut mask_bits = 0usize;
    if has_nodata {
        let b0 = w_out.bit_len();
        encode_mask(&mut w_out, valid, eff_shape, mask_coding);
        mask_bits += w_out.bit_len() - b0;
    }
    let mut float_meta_bits = 0usize;
    if dtype.is_float() && has_nodata && matches!(nodata, NodataValue::FloatNaN) {
        let all_canon = nan_payloads.is_empty();
        w_out.write_bit(all_canon);
        let b_nan0 = w_out.bit_len();
        if !all_canon {
            crate::float_map::write_nan_payloads(&mut w_out, nan_payloads, dtype.bit_width());
        }
        float_meta_bits += 1 + (w_out.bit_len() - b_nan0);
    }

    let bc0 = w_out.bit_len();
    write_unsigned_subexp(&mut w_out, (k_sym - 2) as u64, 3, 8);
    if let Some(cd) = chunk_dict {
        let mut dict_idxs = Vec::with_capacity(k_sym);
        let mut all_in_cd = k_sym <= cd.len();
        if all_in_cd {
            for &(sym, _) in &pal {
                if let Some(di) = cd.index_of(dtype, sym) {
                    dict_idxs.push(di);
                } else {
                    all_in_cd = false;
                    break;
                }
            }
        }
        // Compare compact chunk-dict subset vs raw local palette (pick smaller!):
        if all_in_cd {
            let mut sub_w = BitWriter::new();
            write_ordered_dict_subset(&mut sub_w, &dict_idxs, cd.len());
            let raw_pal_bits = k_sym * (dtype.bit_width() as usize);
            if sub_w.bit_len() <= raw_pal_bits {
                w_out.write_bit(true); // uses_chunk_dict = 1
                w_out.append_bitwriter(&sub_w);
            } else {
                w_out.write_bit(false);
                let w = dtype.bit_width();
                for &(sym, _) in &pal {
                    w_out.write_bits(sym, w);
                }
            }
        } else {
            w_out.write_bit(false);
            let w = dtype.bit_width();
            for &(sym, _) in &pal {
                w_out.write_bits(sym, w);
            }
        }
    } else {
        let w = dtype.bit_width();
        for &(sym, _) in &pal {
            w_out.write_bits(sym, w);
        }
    }
    let corner_bits = w_out.bit_len() - bc0;

    let b_grid0 = w_out.bit_len();
    encode_nd_index_grid(&mut w_out, &sym_idx, valid, k_sym, eff_shape, mask_coding);
    mask_bits += w_out.bit_len() - b_grid0;

    Some((w_out, sc_mode_bits, mask_bits, float_meta_bits, corner_bits))
}

/// Decode a `Palette` sub-chunk written by `try_encode_palette_subchunk` (right after its `sc_mode` prefix).
pub fn decode_palette_subchunk(
    reader: &mut BitReader<'_>,
    n: usize,
    eff_shape: &[usize],
    dtype: Dtype,
    nodata: NodataValue,
    chunk_dict: Option<&ChunkCategoricalDict>,
) -> Result<Vec<u64>, LpcodecError> {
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
    let valid = if has_nodata {
        decode_mask(reader, n, eff_shape)?
    } else {
        vec![true; n]
    };
    let mut nan_payloads = Vec::new();
    let mut all_canon = true;
    if dtype.is_float() && has_nodata && matches!(nodata, NodataValue::FloatNaN) {
        all_canon = reader.read_bit()?;
        if !all_canon {
            let n_nan = valid.iter().filter(|&&v| !v).count();
            nan_payloads = crate::float_map::read_nan_payloads(reader, n_nan, dtype.bit_width())?;
        }
    }

    let k_m2 = read_unsigned_subexp(reader, 3, 8)? as usize;
    let k_sym = k_m2
        .checked_add(2)
        .ok_or(LpcodecError::InvalidHeader("palette k_sym overflow"))?;
    if !(2..=MAX_TILE_PALETTE).contains(&k_sym) {
        return Err(LpcodecError::InvalidHeader(
            "palette size out of 2..=256 range",
        ));
    }

    let uses_chunk_dict = if chunk_dict.is_some() {
        reader.read_bit()?
    } else {
        false
    };

    let pal: Vec<u64> = if uses_chunk_dict {
        let cd = chunk_dict.ok_or(LpcodecError::InvalidHeader("missing ChunkCategoricalDict"))?;
        let idxs = read_ordered_dict_subset(reader, k_sym, cd.len())?;
        idxs.into_iter().map(|di| cd.symbols[di]).collect()
    } else {
        let w = dtype.bit_width();
        let mask = dtype.width_mask();
        let mut p = Vec::with_capacity(k_sym);
        for _ in 0..k_sym {
            p.push(reader.read_bits(w)? & mask);
        }
        p
    };

    let sym_idx = decode_nd_index_grid(reader, n, &valid, k_sym, eff_shape)?;

    let default_nd = match nodata {
        NodataValue::Bits(b) => b & dtype.width_mask(),
        NodataValue::FloatNaN => crate::float_map::canonical_nan_bits(dtype),
        NodataValue::None => 0,
    };
    let mut out = Vec::with_capacity(n);
    let mut ni = 0usize;
    for i in 0..n {
        if valid[i] {
            out.push(pal[sym_idx[i]]);
        } else if !all_canon {
            out.push(*nan_payloads.get(ni).ok_or(LpcodecError::TruncatedInput)?);
            ni += 1;
        } else {
            out.push(default_nd);
        }
    }
    Ok(out)
}

/// Encode a sub-chunk's semantic categorical overlay (`cat_overlay[i] = Some(raw)` on elements
/// belonging to `sem_dict` where `nodata_valid[i] == true`, `None` on continuous elements).
///
/// If a rare tile has `> 255` distinct active semantic categories alongside continuous data,
/// only the top `255` most frequent categories in the tile are placed in the overlay (any residual
/// `>= 256`th rare category stays in the LP stream Losslessly or routes through `pt_words` Lossily).
pub fn encode_semantic_cat_overlay(
    writer: &mut BitWriter,
    raw_perm: &[u64],
    nodata_valid: &[bool],
    eff_shape: &[usize],
    dtype: Dtype,
    sem_dict: &ChunkCategoricalDict,
    mask_coding: MaskCoding,
) -> Vec<Option<u64>> {
    let n = raw_perm.len();
    let mut active_counts: Vec<(usize, u64, usize)> = Vec::new();
    let mut n_cont = 0usize;

    for i in 0..n {
        if !nodata_valid[i] {
            continue;
        }
        let rc = raw_perm[i] & dtype.width_mask();
        if let Some(di) = sem_dict.index_of(dtype, rc) {
            if let Some(e) = active_counts.iter_mut().find(|x| x.0 == di) {
                e.2 += 1;
            } else {
                active_counts.push((di, rc, 1));
            }
        } else {
            n_cont += 1;
        }
    }

    if active_counts.is_empty() {
        writer.write_bit(false); // has_tile_sem_cat = 0
        return vec![None; n];
    }

    active_counts.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    if active_counts.len() > 255 {
        active_counts.truncate(255);
    }
    let a_len = active_counts.len();
    let active_dict_idxs: Vec<usize> = active_counts.iter().map(|x| x.0).collect();

    // Check if any pixel remains continuous (including any truncated `>= 256`th rare category):
    let mut has_any_cont = n_cont > 0;
    let mut raw_tags = vec![0usize; n]; // `0 = CONT`, `1..=a_len = active_counts[pos]`
    for i in 0..n {
        if !nodata_valid[i] {
            continue;
        }
        let rc = raw_perm[i] & dtype.width_mask();
        if let Some(pos) = active_counts.iter().position(|x| x.1 == rc) {
            raw_tags[i] = pos + 1;
        } else {
            raw_tags[i] = 0;
            has_any_cont = true;
        }
    }

    writer.write_bit(true); // has_tile_sem_cat = 1
    write_unsigned_subexp(writer, (a_len - 1) as u64, 2, 8);
    write_ordered_dict_subset(writer, &active_dict_idxs, sem_dict.len());
    writer.write_bit(has_any_cont);

    let mut overlay = vec![None; n];
    if !has_any_cont {
        // Every `nodata_valid` element in this tile belongs to `active_counts`:
        if a_len == 1 {
            let sym = active_counts[0].1;
            for i in 0..n {
                if nodata_valid[i] {
                    overlay[i] = Some(sym);
                }
            }
            return overlay;
        }
        let pure_idx: Vec<usize> = (0..n)
            .map(|i| if nodata_valid[i] { raw_tags[i] - 1 } else { 0 })
            .collect();
        encode_nd_index_grid(writer, &pure_idx, nodata_valid, a_len, eff_shape, mask_coding);
        for i in 0..n {
            if nodata_valid[i] {
                overlay[i] = Some(active_counts[pure_idx[i]].1);
            }
        }
        return overlay;
    }

    // Both `CONT` (`0`) and `1..=a_len` exist!
    // Place `CONT` at index `0` if `n_cont >= active_counts[0].2`, or sort `(CONT, active_counts)`
    // deterministically by placing `CONT` at `0` when `a_len == 1` (`encode_nd_index_grid` uses Gray
    // bit-plane = `encode_mask` for `k_sym = 2`!) and frequency-sorting `{CONT, 1..=a_len}`?
    // Notice: we do NOT even need extra permutation bits if `CONT` is placed at `0` when `a_len == 1`
    // and `1`-bit `cont_is_dominant` chooses `CONT = 0` vs `CONT = 1` (shifted after top category)!
    let cont_cnt = (0..n)
        .filter(|&i| nodata_valid[i] && raw_tags[i] == 0)
        .count();
    let cont_first = cont_cnt >= active_counts[0].2;
    if a_len >= 2 {
        writer.write_bit(cont_first);
    }
    let grid_idx: Vec<usize> = (0..n)
        .map(|i| {
            if !nodata_valid[i] {
                0
            } else if a_len == 1 || cont_first {
                raw_tags[i]
            } else {
                // `active_counts[0]` is dominant -> map `tag=1 -> 0`, `tag=0 (CONT) -> 1`, `tag>=2 -> tag`!
                match raw_tags[i] {
                    1 => 0,
                    0 => 1,
                    t => t,
                }
            }
        })
        .collect();
    encode_nd_index_grid(
        writer,
        &grid_idx,
        nodata_valid,
        a_len + 1,
        eff_shape,
        mask_coding,
    );

    for i in 0..n {
        if nodata_valid[i] && raw_tags[i] >= 1 {
            overlay[i] = Some(active_counts[raw_tags[i] - 1].1);
        }
    }
    overlay
}

/// Decode a sub-chunk's semantic categorical overlay written by `encode_semantic_cat_overlay`.
pub fn decode_semantic_cat_overlay(
    reader: &mut BitReader<'_>,
    n: usize,
    nodata_valid: &[bool],
    eff_shape: &[usize],
    sem_dict: &ChunkCategoricalDict,
) -> Result<Vec<Option<u64>>, LpcodecError> {
    if !reader.read_bit()? {
        return Ok(vec![None; n]);
    }
    let a_m1 = read_unsigned_subexp(reader, 2, 8)? as usize;
    let a_len = a_m1
        .checked_add(1)
        .ok_or(LpcodecError::InvalidHeader("semantic cat a_len overflow"))?;
    if a_len == 0 || a_len > 255 || a_len > sem_dict.len() {
        return Err(LpcodecError::InvalidHeader(
            "semantic cat a_len out of range",
        ));
    }
    let dict_idxs = read_ordered_dict_subset(reader, a_len, sem_dict.len())?;
    let active_syms: Vec<u64> = dict_idxs.into_iter().map(|di| sem_dict.symbols[di]).collect();
    let has_any_cont = reader.read_bit()?;

    let mut overlay = vec![None; n];
    if !has_any_cont {
        if a_len == 1 {
            let sym = active_syms[0];
            for i in 0..n {
                if nodata_valid[i] {
                    overlay[i] = Some(sym);
                }
            }
            return Ok(overlay);
        }
        let pure_idx = decode_nd_index_grid(reader, n, nodata_valid, a_len, eff_shape)?;
        for i in 0..n {
            if nodata_valid[i] {
                overlay[i] = Some(active_syms[pure_idx[i]]);
            }
        }
        return Ok(overlay);
    }

    let cont_first = if a_len >= 2 { reader.read_bit()? } else { true };
    let grid_idx = decode_nd_index_grid(reader, n, nodata_valid, a_len + 1, eff_shape)?;
    for i in 0..n {
        if !nodata_valid[i] {
            continue;
        }
        let raw_tag = if a_len == 1 || cont_first {
            grid_idx[i]
        } else {
            match grid_idx[i] {
                0 => 1,
                1 => 0,
                t => t,
            }
        };
        if raw_tag >= 1 {
            overlay[i] = Some(active_syms[raw_tag - 1]);
        }
    }
    Ok(overlay)
}

/// Probe per-axis exact neighbor equality probabilities `P(X[i] == X[i - e_d])` over non-`nodata` elements.
pub fn probe_axis_equality_probs(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
) -> Vec<f64> {
    let ndim = shape.len();
    if ndim == 0 {
        return Vec::new();
    }
    let n: usize = shape.iter().product();
    if n == 0 {
        return vec![0.0; ndim];
    }
    let strides = compute_strides(shape);
    let mask = dtype.width_mask();
    let mut eq_cnt = vec![0u64; ndim];
    let mut tot_cnt = vec![0u64; ndim];

    let max_samples = 16_384usize;
    let step = (n / max_samples).max(1);
    let num_buckets = if step == 1 { n } else { n / step };

    for b in 0..num_buckets {
        let jitter = if step <= 1 {
            0
        } else {
            ((b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize) % step
        };
        let idx = (b * step + jitter).min(n - 1);
        let r0 = read_raw_element(data, dtype, idx) & mask;
        let nd0 = nodata.is_nodata_raw(dtype, r0);
        let mut rem = idx;
        for d in 0..ndim {
            let c = rem / strides[d];
            rem %= strides[d];
            if c > 0 {
                let r1 = read_raw_element(data, dtype, idx - strides[d]) & mask;
                let nd1 = nodata.is_nodata_raw(dtype, r1);
                if !nd0 || !nd1 {
                    tot_cnt[d] += 1;
                    if !nd0 && !nd1 && r0 == r1 {
                        eq_cnt[d] += 1;
                    }
                }
            }
        }
    }

    (0..ndim)
        .map(|d| {
            if tot_cnt[d] > 0 {
                (eq_cnt[d] as f64) / (tot_cnt[d] as f64)
            } else {
                0.0
            }
        })
        .collect()
}

/// Rank axes by neighbor equality probability so the highest-equality axes sit innermost
/// (`perm[ndim - 1]` = `left`, `perm[ndim - 2]` = `above`, `perm[ndim - 3]` = `prev_slice`).
pub fn select_equality_axis_perm(shape: &[usize], p_eq: &[f64]) -> Vec<usize> {
    let ndim = shape.len();
    let mut out: Vec<usize> = (0..ndim).filter(|&a| shape[a] <= 1).collect();
    let mut non_unit: Vec<usize> = (0..ndim).filter(|&a| shape[a] > 1).collect();
    non_unit.sort_by(|&a, &b| {
        p_eq[a]
            .total_cmp(&p_eq[b])
            .then_with(|| shape[a].cmp(&shape[b]))
            .then_with(|| a.cmp(&b))
    });
    out.extend(non_unit);
    out
}

/// Compute equality-aware sub-chunk shape for pure categorical chunks (`p_eq < 0.20` shrinks toward `1`).
pub fn compute_equality_subchunk_shape(
    shape: &[usize],
    p_eq: &[f64],
    target_elems: usize,
    max_subchunk_shape: Option<&[usize]>,
) -> Vec<usize> {
    let ndim = shape.len();
    if ndim == 0 {
        return Vec::new();
    }
    let mut sc: Vec<usize> = (0..ndim)
        .map(|d| {
            let lim = max_subchunk_shape
                .and_then(|ms| ms.get(d).copied())
                .filter(|&m| m >= 1)
                .unwrap_or(usize::MAX);
            shape[d].min(lim)
        })
        .collect();
    if target_elems == usize::MAX || shape.contains(&0) {
        return sc;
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
    let target = target_elems.max(1) as u128;
    while sc.iter().map(|&d| d as u128).product::<u128>() > target {
        let mut best_ax = None;
        let mut best_score = -1.0f64;
        for d in 0..ndim {
            if sc[d] <= 1 {
                continue;
            }
            let s = (sc[d] as f64) / weights[d];
            if s > best_score {
                best_score = s;
                best_ax = Some(d);
            }
        }
        let Some(ax) = best_ax else { break };
        sc[ax] = if sc[ax] == 2 { 1 } else { sc[ax].div_ceil(2) };
    }
    sc
}

/// Resolve the chunk-header `ChunkCategoricalDict` (plus `is_pure_categorical_chunk` hint for
/// equality-aware axis ordering and sub-chunk shaping):
/// - If the caller configured `categorical_values`: builds a semantic
///   protected dictionary (`is_semantic_protected = true`, `1..=4096` non-`nodata` symbols sorted
///   by descending chunk frequency).
/// - Otherwise, when `!lossy_enabled && allow_palette && float_is_bit_exact`: checks whether all
///   valid elements come from `2..=4096` distinct symbols with strong spatial/temporal piece-wise
///   constancy (`U <= 32 && max_p_eq >= 0.45`, or `U <= 4096 && max_p_eq >= 0.65 && U * 16 <= n_valid`),
///   returning an auto-discovered lossless dictionary (`is_semantic_protected = false`).
#[allow(clippy::too_many_arguments)]
pub fn resolve_chunk_categorical_dict(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    nodata: NodataValue,
    user_categorical_values: &[u64],
    preserve_signed_zero: Option<bool>,
    lossy_enabled: bool,
    allow_palette: bool,
    float_is_bit_exact: bool,
    num_threads: usize,
) -> Result<(Option<ChunkCategoricalDict>, bool, Vec<f64>), LpcodecError> {
    let n: usize = shape.iter().product();
    let mask = dtype.width_mask();

    // 1. User-declared semantic categorical values:
    let mut decl: Vec<u64> = Vec::new();
    for &v in user_categorical_values {
        if (v & mask) != v {
            return Err(LpcodecError::InvalidConfig(
                "categorical_values bit pattern exceeds dtype width",
            ));
        }
        if dtype.is_float() && NodataValue::FloatNaN.is_nodata_raw(dtype, v) {
            return Err(LpcodecError::InvalidConfig(
                "categorical_values cannot contain NaN; use nodata = FloatNaN",
            ));
        }
        if !nodata.is_nodata_raw(dtype, v) && !decl.contains(&v) {
            decl.push(v);
        }
    }
    // Note: `preserve_signed_zero == Some(true)` on floats continues to pass `-0.0` through
    // `LossyExactPolicy` without forbidding `+0.0` reconstructions on continuous values.
    let _ = preserve_signed_zero;

    if !decl.is_empty() {
        if decl.len() > MAX_CHUNK_CAT_DICT {
            return Err(LpcodecError::InvalidConfig(
                "categorical_values exceeds MAX_CHUNK_CAT_DICT (4096)",
            ));
        }
        let mut counts = vec![0usize; decl.len()];
        let mut decl_sorted: Vec<(u64, usize)> =
            decl.iter().copied().enumerate().map(|(i, s)| (s, i)).collect();
        decl_sorted.sort_unstable_by_key(|&(s, _)| s);

        let mut n_valid = 0usize;
        let mut n_in_decl = 0usize;
        for i in 0..n {
            let r = read_raw_element(data, dtype, i) & mask;
            if nodata.is_nodata_raw(dtype, r) {
                continue;
            }
            n_valid += 1;
            if let Ok(pos) = decl_sorted.binary_search_by_key(&r, |&(s, _)| s) {
                counts[decl_sorted[pos].1] += 1;
                n_in_decl += 1;
            }
        }
        let mut order: Vec<usize> = (0..decl.len()).collect();
        order.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then_with(|| a.cmp(&b)));
        let ordered_syms: Vec<u64> = order.into_iter().map(|i| decl[i]).collect();
        let dict = ChunkCategoricalDict::from_ordered_symbols(ordered_syms, dtype, true)?;
        let is_pure = n_valid > 0 && n_in_decl == n_valid && dict.len() >= 2;
        let p_eq = if is_pure {
            probe_axis_equality_probs(data, dtype, shape, nodata)
        } else {
            Vec::new()
        };
        return Ok((Some(dict), is_pure, p_eq));
    }

    // 2. Auto-discovery on pure categorical / segmentation chunks in lossless mode:
    if lossy_enabled || !allow_palette || (dtype.is_float() && !float_is_bit_exact) || n < 64 {
        return Ok((None, false, Vec::new()));
    }

    // Stage A (`O(16,384)`, `< 40 µs`): check exact neighbor equality probability first — aborts
    // immediately on 100% of continuous/noisy arrays without scanning `0..n`!
    let p_eq = probe_axis_equality_probs(data, dtype, shape, nodata);
    let max_p_eq = p_eq.iter().copied().fold(0.0f64, f64::max);
    if max_p_eq < 0.45 {
        return Ok((None, false, Vec::new()));
    }

    // Stage B (`O(4,096)` direct bucket samples): verify low distinct symbol count before full scan!
    let pre_step = (n / 4096).max(1);
    let pre_buckets = if pre_step == 1 { n } else { n / pre_step };
    let mut pre_seen: Vec<u64> = Vec::with_capacity(128);
    let pre_cap = if max_p_eq >= 0.65 {
        MAX_CHUNK_CAT_DICT
    } else {
        32
    };
    for b in 0..pre_buckets {
        let jitter = if pre_step <= 1 {
            0
        } else {
            ((b as u64).wrapping_mul(0x517C_C1B7_2722_0A95) as usize) % pre_step
        };
        let i = (b * pre_step + jitter).min(n - 1);
        let r = read_raw_element(data, dtype, i) & mask;
        if nodata.is_nodata_raw(dtype, r) {
            continue;
        }
        if dtype.is_float() && !raw_float_is_finite(dtype, r) {
            return Ok((None, false, Vec::new()));
        }
        if let Err(pos) = pre_seen.binary_search(&r) {
            if pre_seen.len() >= pre_cap {
                return Ok((None, false, Vec::new()));
            }
            pre_seen.insert(pos, r);
        }
    }
    if pre_seen.len() < 2 {
        return Ok((None, false, Vec::new()));
    }

    // Stage C: Deterministic 64-block parallel exact symbol count (`1T == MT` bit-exact, `O(1)` hash lookup):
    let num_blocks = (n / 16_384).clamp(1, 64);
    let blk_sz = n.div_ceil(num_blocks);
    let scan_block = |i0: usize, i1: usize| -> Option<(Vec<(u64, usize)>, usize)> {
        let mut syms: Vec<(u64, usize)> = Vec::with_capacity(128);
        let mut ht = vec![u16::MAX; 8192];
        let mut nv = 0usize;
        for i in i0..i1 {
            let r = read_raw_element(data, dtype, i) & mask;
            if nodata.is_nodata_raw(dtype, r) {
                continue;
            }
            if dtype.is_float() && !raw_float_is_finite(dtype, r) {
                return None;
            }
            nv += 1;
            let mut h = ((r.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 51) as usize;
            loop {
                let slot = ht[h];
                if slot == u16::MAX {
                    if syms.len() >= pre_cap {
                        return None;
                    }
                    ht[h] = syms.len() as u16;
                    syms.push((r, 1));
                    break;
                }
                let si = slot as usize;
                if syms[si].0 == r {
                    syms[si].1 += 1;
                    break;
                }
                h = (h + 1) & 8191;
            }
        }
        Some((syms, nv))
    };

    let mut ranges = Vec::with_capacity(num_blocks);
    for b in 0..num_blocks {
        let i0 = b * blk_sz;
        let i1 = ((b + 1) * blk_sz).min(n);
        if i0 < i1 {
            ranges.push((i0, i1));
        }
    }
    let nb = ranges.len();
    let block_results: Vec<Option<(Vec<(u64, usize)>, usize)>> =
        if num_threads <= 1 || nb <= 1 || n < 32_768 {
            ranges.into_iter().map(|(i0, i1)| scan_block(i0, i1)).collect()
        } else {
            let n_workers = num_threads.min(nb).min(32);
            let cb = nb.div_ceil(n_workers);
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_workers);
                let ranges_ref = &ranges;
                let scan_ref = &scan_block;
                for w in 0..n_workers {
                    let b0 = w * cb;
                    let b1 = ((w + 1) * cb).min(nb);
                    if b0 >= b1 {
                        break;
                    }
                    let h_res = std::thread::Builder::new().spawn_scoped(s, move || {
                        ranges_ref[b0..b1]
                            .iter()
                            .map(|&(i0, i1)| scan_ref(i0, i1))
                            .collect::<Vec<_>>()
                    });
                    handles.push((b0, b1, h_res));
                }
                let mut merged = Vec::with_capacity(nb);
                for (b0, b1, h_res) in handles {
                    if let Ok(h) = h_res
                        && let Ok(part) = h.join()
                    {
                        merged.extend(part);
                    } else {
                        for &(i0, i1) in &ranges[b0..b1] {
                            merged.push(scan_block(i0, i1));
                        }
                    }
                }
                merged
            })
        };

    let mut sorted_syms: Vec<(u64, usize)> = Vec::with_capacity(pre_seen.len() + 16);
    let mut merge_ht = vec![u16::MAX; 8192];
    let mut n_valid = 0usize;
    for part_opt in block_results {
        let Some((part_syms, part_nv)) = part_opt else {
            return Ok((None, false, Vec::new()));
        };
        n_valid += part_nv;
        for (sym, cnt) in part_syms {
            let mut h = ((sym.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 51) as usize;
            loop {
                let slot = merge_ht[h];
                if slot == u16::MAX {
                    if sorted_syms.len() >= pre_cap {
                        return Ok((None, false, Vec::new()));
                    }
                    merge_ht[h] = sorted_syms.len() as u16;
                    sorted_syms.push((sym, cnt));
                    break;
                }
                let si = slot as usize;
                if sorted_syms[si].0 == sym {
                    sorted_syms[si].1 += cnt;
                    break;
                }
                h = (h + 1) & 8191;
            }
        }
    }

    let u_len = sorted_syms.len();
    if u_len < 2
        || (u_len > 32 && max_p_eq < 0.65)
        || u_len.saturating_mul(16) > n_valid
    {
        return Ok((None, false, Vec::new()));
    }

    sorted_syms.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let ordered_syms: Vec<u64> = sorted_syms.into_iter().map(|(s, _)| s).collect();
    let dict = ChunkCategoricalDict::from_ordered_symbols(ordered_syms, dtype, false)?;
    Ok((Some(dict), true, p_eq))
}

