pub mod bitstream;
pub mod cast;
pub mod categorical;
pub mod dither;
pub mod dtype;
pub mod entropy_eval;
pub mod error;
pub mod float_map;
pub mod header_audit;
pub mod lossy_subchunk;
pub mod mask;
pub mod nd;
pub mod ols;
pub mod order;
pub mod predictor;
pub mod pretransform;
pub mod quant;
pub mod step_map;
pub mod subexp;

pub use cast::{DecodeOutputSpec, RoundingMode, cast_raw_element, cast_wide_int_element};
pub use categorical::{ChunkCategoricalDict, MAX_CHUNK_CAT_DICT, MAX_TILE_PALETTE};
pub use step_map::{AxisKnotMode, ChunkLossySpec, resolve_chunk_lossy_spec};
pub use dither::{
    DitherMode, DitherResearchOpts, DitherWienerMode, LossyChannelMode, PipeEntropyAudit,
    derive_chunk_key, derive_subchunk_key, fill_subchunk_global_r64, threefry4x32_12,
    with_dither_research_opts, with_pipe_entropy_audit,
};
pub use dtype::{
    Dtype, NodataValue, f64_to_raw_float_rne, int_raw_to_signed, int_signed_to_raw,
    pack_int_elements, pack_raw_elements, raw_elem_cmp, raw_float_is_finite, raw_float_is_nan,
    raw_float_to_f64, raw_float_total_order_key, read_raw_element, read_raw_element_checked,
    unpack_int_elements, unpack_raw_elements, write_raw_element,
};
pub use error::LpcodecError;
pub use float_map::FloatMode;
pub use header_audit::{HeaderAuditReport, with_header_audit};
pub use mask::MaskCoding;
pub use entropy_eval::{
    EntropyTotals, PARTITION_BLOCK_SIZES, PairTotals, PartitionTotals, evaluate_pair_group,
};
pub use nd::{
    BitBreakdown, BoxPartialDecodePlan, BoxTileOverlap, ChannelMode, ChunkDirectory,
    ChunkExtensionBlock, DecodedArray, DeltaPolicy, Effort, EncodeConfig, EncodeStats, FORMAT_REV,
    KalmanMaMode, MAGIC, SubchunkPolicy, SubchunkTileMeta, compute_subchunk_shape,
    compute_subchunk_shape_corr_aware, decode_array, decode_array_as,
    decode_array_as_with_threads, decode_array_with_threads, decode_subchunks_box, encode_array,
    encode_array_max_error_map_with_policy, encode_array_noise_sigma_map_with_policy,
    encode_subchunk_frame_at_index, evaluate_entropy_coders, evaluate_pair_coders,
    evaluate_partition_coders, gather_box_partial_decode, gather_box_partial_decode_as_with_threads,
    inspect_chunk_categorical_dict, inspect_chunk_dither_key, inspect_chunk_extensions,
    inspect_chunk_valid_range, mux_subchunk_frames, parse_chunk_directory,
    parse_chunk_directory_prefix, plan_box_partial_decode, reencode_preserving_dither,
};
pub use order::{DimPlan, OrderStrategy};
pub use predictor::{ShadowMode, StartupMode, stepdown_ar2_for_mode, stepdown_ar2_to_ar1};
pub use quant::{InvalidMapEntryPolicy, ResolvedValidRange, Tolerance, ValidRange, rel_db_ceil_f64_bits};
