//! Bit-exact chunk & sub-chunk header overhead and empirical mode/parameter distribution auditor.
//!
//! Zero overhead in normal execution (`HEADER_AUDIT_ACTIVE == false`). When activated via
//! [`with_header_audit`], `decode_array` records exact bit boundaries for every chunk header field,
//! tile directory, sub-chunk mode/transform/predictor/entropy header, mask, residual payload, and
//! byte-alignment padding, along with empirical symbol histograms for optimal prefix/parameter coding.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

pub static HEADER_AUDIT_ACTIVE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static AUDIT_TLS: RefCell<HeaderAuditReport> = RefCell::new(HeaderAuditReport::default());
}

#[inline(always)]
pub fn is_header_audit_active() -> bool {
    HEADER_AUDIT_ACTIVE.load(Ordering::Relaxed)
}

pub fn with_audit_mut<F: FnOnce(&mut HeaderAuditReport)>(f: F) {
    if is_header_audit_active() {
        AUDIT_TLS.with(|cell| f(&mut cell.borrow_mut()));
    }
}

/// Run `f` while collecting exact header/mode/parameter statistics from `decode_array` calls on this thread.
pub fn with_header_audit<R, F: FnOnce() -> R>(f: F) -> (R, HeaderAuditReport) {
    AUDIT_TLS.with(|cell| {
        *cell.borrow_mut() = HeaderAuditReport::default();
    });
    let prev = HEADER_AUDIT_ACTIVE.swap(true, Ordering::SeqCst);
    let out = f();
    HEADER_AUDIT_ACTIVE.store(prev, Ordering::SeqCst);
    let rep = AUDIT_TLS.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
    (out, rep)
}

#[derive(Debug, Clone)]
pub struct HeaderAuditReport {
    pub num_chunks: u64,
    pub num_raw_chunks: u64,
    pub num_tiles: u64,
    pub total_raw_data_bits: u64,
    pub total_encoded_bits: u64,

    // Chunk-level breakdown
    pub chunk_magic_dtype_ndim_bits: u64,
    pub chunk_legacy_flags_bits: u64,
    pub chunk_key_vrange_bits: u64,
    pub chunk_shape_scshape_bits: u64,
    pub chunk_plan_bits: u64,
    pub chunk_lossy_cat_spec_bits: u64,
    pub chunk_hdr_pad_bits: u64,
    pub chunk_knot_pkt_bits: u64,
    pub tile_dir_bits: u64,

    // Counterfactual chunk/directory counters
    pub chunks_single_tile_shape_eq: u64,
    pub chunks_canonical_plan: u64,
    pub shape_compact_hyp_bits: u64,
    pub dir_tiles_fit_u8: u64,
    pub dir_tiles_fit_u16: u64,
    pub dir_tiles_u32: u64,

    // Sub-chunk breakdown
    pub sc_mode_and_flags_bits: u64,
    pub sc_transform_meta_bits: u64,
    pub sc_pred_param_bits: u64,
    pub sc_entropy_hdr_bits: u64,
    pub sc_mask_and_dict_bits: u64,
    pub sc_payload_bits: u64,
    pub sc_byte_pad_bits: u64,

    // Mode & flag histograms
    /// `[is_lossy_chunk as usize][chunk_has_nodata as usize][kind]`
    /// where `kind`: 0=LP_lossless, 1=LP_lossy, 2=Constant, 3=Palette, 4=AllNodata, 5=Raw
    pub sc_mode_hist: [[[u64; 6]; 2]; 2],
    pub dense_chunk_wasted_has_nodata_bits: u64,
    pub nodata_chunk_tile_has_nodata: [u64; 2],
    pub lossy_dither_wasted_has_bg_bits: u64,
    pub lossy_bg_active_hist: [u64; 2],
    pub lossy_outliers_hist: [u64; 2],
    pub lossless_dom_bg_hist: [u64; 2],
    pub lossless_int_gcd_hist: [u64; 2],
    pub lossy_pred_kind_hist: [u64; 2], // [0: IntCascade, 1: DitherCond]

    /// FloatTransformMeta: `(dtype_bits, kind_id, tz_gt_0, emin_gt_0) -> (count, total_bits_spent)`
    pub float_meta_hist: BTreeMap<(u32, u8, bool, bool), (u64, u64)>,

    // Lossless predictor & entropy parameter histograms
    pub lossless_use_delta_hist: [u64; 2],
    pub lossless_ar2_undiff_delta: BTreeMap<(i32, i32), u64>,
    pub lossless_ar2_undiff_nodelta: BTreeMap<(i32, i32), u64>,
    pub lossless_ar2_body: BTreeMap<(i32, i32), u64>,
    pub lossless_body_identity_count: u64,
    pub lossless_body_channel_count: u64,
    /// 0=SparseAllZero, 1=SparseNz, 2=SingleSubexp, 3=SingleRice, 4=LastSubexp, 5=LastRice, 6=FirstSubexp, 7=FirstRice
    pub lossless_layer_mode_hist: [u64; 8],
    pub lossless_dk_hist: BTreeMap<i64, (u64, u64)>, // dk -> (count, bits_spent)

    // Lossy `dither_cond` predictor & entropy parameter histograms
    pub dither_1d_wasted_dc_flag_bits: u64,
    pub dither_nd_dc_perslice_hist: [u64; 2],
    pub dither_scalar_dc_depth_hist: [u64; 65],
    pub dither_dq_depth_hist: [u64; 65],
    pub dither_axis_pred_kind_hist: [u64; 4], // 0=Zero, 1=Ar2, 2=Ema, 3=ChannelRef
    pub dither_ema_shift_hist: [u64; 4],
    pub dither_ar2_pairs: BTreeMap<(i32, i32), u64>,
    /// 0=AllZero, 1=SparseMask, 2=PIPE, 3=DenseSubexp, 4=DenseRice, 5=PerSliceSubexp, 6=PerSliceRice
    pub dither_rmode_hist: [u64; 7],
    pub dither_allzero_wasted_effw_bits: u64,
    pub dither_effw_nonzero_hist: [u64; 65],
    pub dither_pipe_tau_hist: [u64; 129],
    /// Bucketed `(ilog2(n).min(19), bit_len_depth.min(29))` for PIPE band lengths
    pub dither_pipe_len_depth_by_logn: [[u64; 30]; 20],
    pub dither_pipe_len_bits_spent: u64,
}

impl Default for HeaderAuditReport {
    fn default() -> Self {
        Self {
            num_chunks: 0,
            num_raw_chunks: 0,
            num_tiles: 0,
            total_raw_data_bits: 0,
            total_encoded_bits: 0,
            chunk_magic_dtype_ndim_bits: 0,
            chunk_legacy_flags_bits: 0,
            chunk_key_vrange_bits: 0,
            chunk_shape_scshape_bits: 0,
            chunk_plan_bits: 0,
            chunk_lossy_cat_spec_bits: 0,
            chunk_hdr_pad_bits: 0,
            chunk_knot_pkt_bits: 0,
            tile_dir_bits: 0,
            chunks_single_tile_shape_eq: 0,
            chunks_canonical_plan: 0,
            shape_compact_hyp_bits: 0,
            dir_tiles_fit_u8: 0,
            dir_tiles_fit_u16: 0,
            dir_tiles_u32: 0,
            sc_mode_and_flags_bits: 0,
            sc_transform_meta_bits: 0,
            sc_pred_param_bits: 0,
            sc_entropy_hdr_bits: 0,
            sc_mask_and_dict_bits: 0,
            sc_payload_bits: 0,
            sc_byte_pad_bits: 0,
            sc_mode_hist: [[[0; 6]; 2]; 2],
            dense_chunk_wasted_has_nodata_bits: 0,
            nodata_chunk_tile_has_nodata: [0; 2],
            lossy_dither_wasted_has_bg_bits: 0,
            lossy_bg_active_hist: [0; 2],
            lossy_outliers_hist: [0; 2],
            lossless_dom_bg_hist: [0; 2],
            lossless_int_gcd_hist: [0; 2],
            lossy_pred_kind_hist: [0; 2],
            float_meta_hist: BTreeMap::new(),
            lossless_use_delta_hist: [0; 2],
            lossless_ar2_undiff_delta: BTreeMap::new(),
            lossless_ar2_undiff_nodelta: BTreeMap::new(),
            lossless_ar2_body: BTreeMap::new(),
            lossless_body_identity_count: 0,
            lossless_body_channel_count: 0,
            lossless_layer_mode_hist: [0; 8],
            lossless_dk_hist: BTreeMap::new(),
            dither_1d_wasted_dc_flag_bits: 0,
            dither_nd_dc_perslice_hist: [0; 2],
            dither_scalar_dc_depth_hist: [0; 65],
            dither_dq_depth_hist: [0; 65],
            dither_axis_pred_kind_hist: [0; 4],
            dither_ema_shift_hist: [0; 4],
            dither_ar2_pairs: BTreeMap::new(),
            dither_rmode_hist: [0; 7],
            dither_allzero_wasted_effw_bits: 0,
            dither_effw_nonzero_hist: [0; 65],
            dither_pipe_tau_hist: [0; 129],
            dither_pipe_len_depth_by_logn: [[0; 30]; 20],
            dither_pipe_len_bits_spent: 0,
        }
    }
}

impl HeaderAuditReport {
    pub fn total_chunk_and_dir_bits(&self) -> u64 {
        self.chunk_magic_dtype_ndim_bits
            + self.chunk_legacy_flags_bits
            + self.chunk_key_vrange_bits
            + self.chunk_shape_scshape_bits
            + self.chunk_plan_bits
            + self.chunk_lossy_cat_spec_bits
            + self.chunk_hdr_pad_bits
            + self.chunk_knot_pkt_bits
            + self.tile_dir_bits
    }

    pub fn total_subchunk_hdr_bits(&self) -> u64 {
        self.sc_mode_and_flags_bits
            + self.sc_transform_meta_bits
            + self.sc_pred_param_bits
            + self.sc_entropy_hdr_bits
    }

    pub fn total_framing_overhead_bits(&self) -> u64 {
        self.total_chunk_and_dir_bits() + self.total_subchunk_hdr_bits() + self.sc_byte_pad_bits
    }

    pub fn merge(&mut self, o: &Self) {
        self.num_chunks += o.num_chunks;
        self.num_raw_chunks += o.num_raw_chunks;
        self.num_tiles += o.num_tiles;
        self.total_raw_data_bits += o.total_raw_data_bits;
        self.total_encoded_bits += o.total_encoded_bits;

        self.chunk_magic_dtype_ndim_bits += o.chunk_magic_dtype_ndim_bits;
        self.chunk_legacy_flags_bits += o.chunk_legacy_flags_bits;
        self.chunk_key_vrange_bits += o.chunk_key_vrange_bits;
        self.chunk_shape_scshape_bits += o.chunk_shape_scshape_bits;
        self.chunk_plan_bits += o.chunk_plan_bits;
        self.chunk_lossy_cat_spec_bits += o.chunk_lossy_cat_spec_bits;
        self.chunk_hdr_pad_bits += o.chunk_hdr_pad_bits;
        self.chunk_knot_pkt_bits += o.chunk_knot_pkt_bits;
        self.tile_dir_bits += o.tile_dir_bits;

        self.chunks_single_tile_shape_eq += o.chunks_single_tile_shape_eq;
        self.chunks_canonical_plan += o.chunks_canonical_plan;
        self.shape_compact_hyp_bits += o.shape_compact_hyp_bits;
        self.dir_tiles_fit_u8 += o.dir_tiles_fit_u8;
        self.dir_tiles_fit_u16 += o.dir_tiles_fit_u16;
        self.dir_tiles_u32 += o.dir_tiles_u32;

        self.sc_mode_and_flags_bits += o.sc_mode_and_flags_bits;
        self.sc_transform_meta_bits += o.sc_transform_meta_bits;
        self.sc_pred_param_bits += o.sc_pred_param_bits;
        self.sc_entropy_hdr_bits += o.sc_entropy_hdr_bits;
        self.sc_mask_and_dict_bits += o.sc_mask_and_dict_bits;
        self.sc_payload_bits += o.sc_payload_bits;
        self.sc_byte_pad_bits += o.sc_byte_pad_bits;

        for a in 0..2 {
            for b in 0..2 {
                for k in 0..6 {
                    self.sc_mode_hist[a][b][k] += o.sc_mode_hist[a][b][k];
                }
            }
        }
        self.dense_chunk_wasted_has_nodata_bits += o.dense_chunk_wasted_has_nodata_bits;
        for i in 0..2 {
            self.nodata_chunk_tile_has_nodata[i] += o.nodata_chunk_tile_has_nodata[i];
            self.lossy_bg_active_hist[i] += o.lossy_bg_active_hist[i];
            self.lossy_outliers_hist[i] += o.lossy_outliers_hist[i];
            self.lossless_dom_bg_hist[i] += o.lossless_dom_bg_hist[i];
            self.lossless_int_gcd_hist[i] += o.lossless_int_gcd_hist[i];
            self.lossy_pred_kind_hist[i] += o.lossy_pred_kind_hist[i];
            self.lossless_use_delta_hist[i] += o.lossless_use_delta_hist[i];
            self.dither_nd_dc_perslice_hist[i] += o.dither_nd_dc_perslice_hist[i];
        }
        self.lossy_dither_wasted_has_bg_bits += o.lossy_dither_wasted_has_bg_bits;

        for (&k, &(c, b)) in &o.float_meta_hist {
            let e = self.float_meta_hist.entry(k).or_insert((0, 0));
            e.0 += c;
            e.1 += b;
        }
        for (&k, &v) in &o.lossless_ar2_undiff_delta {
            *self.lossless_ar2_undiff_delta.entry(k).or_insert(0) += v;
        }
        for (&k, &v) in &o.lossless_ar2_undiff_nodelta {
            *self.lossless_ar2_undiff_nodelta.entry(k).or_insert(0) += v;
        }
        for (&k, &v) in &o.lossless_ar2_body {
            *self.lossless_ar2_body.entry(k).or_insert(0) += v;
        }
        self.lossless_body_identity_count += o.lossless_body_identity_count;
        self.lossless_body_channel_count += o.lossless_body_channel_count;
        for i in 0..8 {
            self.lossless_layer_mode_hist[i] += o.lossless_layer_mode_hist[i];
        }
        for (&k, &(c, b)) in &o.lossless_dk_hist {
            let e = self.lossless_dk_hist.entry(k).or_insert((0, 0));
            e.0 += c;
            e.1 += b;
        }

        self.dither_1d_wasted_dc_flag_bits += o.dither_1d_wasted_dc_flag_bits;
        for i in 0..65 {
            self.dither_scalar_dc_depth_hist[i] += o.dither_scalar_dc_depth_hist[i];
            self.dither_dq_depth_hist[i] += o.dither_dq_depth_hist[i];
            self.dither_effw_nonzero_hist[i] += o.dither_effw_nonzero_hist[i];
        }
        for i in 0..4 {
            self.dither_axis_pred_kind_hist[i] += o.dither_axis_pred_kind_hist[i];
            self.dither_ema_shift_hist[i] += o.dither_ema_shift_hist[i];
        }
        for (&k, &v) in &o.dither_ar2_pairs {
            *self.dither_ar2_pairs.entry(k).or_insert(0) += v;
        }
        for i in 0..7 {
            self.dither_rmode_hist[i] += o.dither_rmode_hist[i];
        }
        self.dither_allzero_wasted_effw_bits += o.dither_allzero_wasted_effw_bits;
        for i in 0..129 {
            self.dither_pipe_tau_hist[i] += o.dither_pipe_tau_hist[i];
        }
        for ln in 0..20 {
            for d in 0..30 {
                self.dither_pipe_len_depth_by_logn[ln][d] += o.dither_pipe_len_depth_by_logn[ln][d];
            }
        }
        self.dither_pipe_len_bits_spent += o.dither_pipe_len_bits_spent;
    }
}
