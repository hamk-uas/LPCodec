/*
 * lpcodec.h — C99 / C++11 C-ABI for the formally verified LPCodecD array codec.
 *
 * Copyright 2026 HAMK Häme University of Applied Sciences
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef LPCODEC_H
#define LPCODEC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(LPCODEC_DLL_IMPORT)
#define LPCODEC_API __declspec(dllimport)
#else
#define LPCODEC_API
#endif

#define LPCODEC_VERSION_MAJOR 0
#define LPCODEC_VERSION_MINOR 6
#define LPCODEC_VERSION_PATCH 0
#define LPCODEC_WIRE_VERSION 0
#define LPCODEC_MAGIC "LPCodecD"
#define LPCODEC_MAGIC_LEN 8
#define LPCODEC_MAX_NDIM 15

/** Status codes returned by LPCodec C-ABI functions. */
typedef enum lpcodec_status_t {
    LPCODEC_OK = 0,
    LPCODEC_ERR_NULL_POINTER = 1,
    LPCODEC_ERR_TRUNCATED_INPUT = 2,
    LPCODEC_ERR_INVALID_HEADER = 3,
    LPCODEC_ERR_INVALID_CONFIG = 4,
    LPCODEC_ERR_SHAPE_MISMATCH = 5,
    LPCODEC_ERR_ELEMENT_LIMIT_EXCEEDED = 6,
    LPCODEC_ERR_UNSUPPORTED_DTYPE = 7,
    LPCODEC_ERR_BUFFER_TOO_SMALL = 8,
    LPCODEC_ERR_INTERNAL_PANIC = 9,
    LPCODEC_ERR_CALLBACK_ABORTED = 10,
    LPCODEC_ERR_UNSUPPORTED_EXTENSION = 11
} lpcodec_status_t;

/** Scalar element dtypes matching LPCodecD wire dtype IDs 1-to-1. */
typedef enum lpcodec_dtype_t {
    LPCODEC_DTYPE_I8 = 0,
    LPCODEC_DTYPE_U8 = 1,
    LPCODEC_DTYPE_I16 = 2,
    LPCODEC_DTYPE_U16 = 3,
    LPCODEC_DTYPE_I32 = 4,
    LPCODEC_DTYPE_U32 = 5,
    LPCODEC_DTYPE_I64 = 6,
    LPCODEC_DTYPE_U64 = 7,
    LPCODEC_DTYPE_F32 = 8,
    LPCODEC_DTYPE_F64 = 9,
    LPCODEC_DTYPE_F16 = 10,
    LPCODEC_DTYPE_BF16 = 11
} lpcodec_dtype_t;

/** Encoder axis-ordering effort presets. */
typedef enum lpcodec_effort_t {
    LPCODEC_EFFORT_FAST = 0,
    LPCODEC_EFFORT_DEFAULT = 1,
    LPCODEC_EFFORT_BEST = 2
} lpcodec_effort_t;

/** Accuracy / bounded-error tolerance modes. */
typedef enum lpcodec_tolerance_mode_t {
    /** 100% bit-exact lossless (preserves -0.0 vs +0.0, +/-Inf, and NaN payloads). */
    LPCODEC_TOL_LOSSLESS = 0,
    /** Value-exact lossless, canonicalizing non-nodata -0.0 to +0.0 on floats. */
    LPCODEC_TOL_LOSSLESS_UNSIGNED_ZERO = 1,
    /** Uniform absolute bound |x_hat - x| <= tolerance_param_a. */
    LPCODEC_TOL_ABSOLUTE = 2,
    /** Relative bound keeping tolerance_keepbits IEEE mantissa bits (float dtypes). */
    LPCODEC_TOL_RELATIVE_KEEPBITS = 3,
    /** Relative mantissa bound canonicalizing non-nodata -0.0 to +0.0 (float dtypes). */
    LPCODEC_TOL_RELATIVE_KEEPBITS_UNSIGNED_ZERO = 4,
    /** Multiplicative relative bound |x_hat - x| <= tolerance_param_a * |x| (float dtypes). */
    LPCODEC_TOL_RELATIVE_MAX_ERROR = 5,
    /** Multiplicative relative bound specified in decibels tolerance_param_a (float dtypes). */
    LPCODEC_TOL_RELATIVE_DB = 6,
    /** CF physical error: phys_max_error = tolerance_param_a, scale_factor = tolerance_param_b. */
    LPCODEC_TOL_CF_PHYSICAL_ERROR = 7,
    /** Noise-floor calibrated: noise_sigma = tolerance_param_a, step_over_sigma = tolerance_param_b. */
    LPCODEC_TOL_NOISE_SIGMA = 8,
    /** Zarr scale_offset physical error: phys_max_error = tolerance_param_a, scale = tolerance_param_b. */
    LPCODEC_TOL_SCALE_OFFSET_ERROR = 9,
    /** Combined C0 read-plus-shot-noise bound: max_abs_error = tolerance_param_a, keepbits = tolerance_keepbits. */
    LPCODEC_TOL_ABS_AND_REL_KEEPBITS = 10,
    /** Combined C0 read-plus-shot-noise bound: max_abs_error = tolerance_param_a, max_rel_error = tolerance_param_b. */
    LPCODEC_TOL_ABS_AND_REL_MAX_ERROR = 11,
    /** Combined C0 read-plus-shot-noise bound in decibels: max_abs_error = tolerance_param_a, max_error_db = tolerance_param_b. */
    LPCODEC_TOL_ABS_AND_REL_DB = 12
} lpcodec_tolerance_mode_t;

/** Physical domain clamping modes for lossy reconstruction. */
typedef enum lpcodec_valid_range_mode_t {
    /** Unbounded domain (default). */
    LPCODEC_VRANGE_NONE = 0,
    /** Clamp valid non-categorical reconstructions to >= +0.0 / >= 0. */
    LPCODEC_VRANGE_NON_NEGATIVE = 1,
    /** Clamp valid non-categorical reconstructions to strictly > 0. */
    LPCODEC_VRANGE_STRICTLY_POSITIVE = 2,
    /** Clamp valid non-categorical reconstructions to [valid_range_min, valid_range_max]. */
    LPCODEC_VRANGE_BOUNDS = 3
} lpcodec_valid_range_mode_t;

/** Policy when a heteroscedastic sigma/max_error map contains NaN/Inf/<0 at a valid data element. */
typedef enum lpcodec_nan_sigma_policy_t {
    /** Reject invalid map entries at valid pixels with LPCODEC_ERR_INVALID_CONFIG (default). */
    LPCODEC_NAN_SIGMA_ERROR = 0,
    /** Promote sub-chunks / pixels with invalid map entries to exact lossless passthrough. */
    LPCODEC_NAN_SIGMA_LOSSLESS = 1
} lpcodec_nan_sigma_policy_t;

/** Missing / fill sentinel classification. */
typedef enum lpcodec_nodata_kind_t {
    LPCODEC_NODATA_NONE = 0,
    LPCODEC_NODATA_BITS = 1,
    LPCODEC_NODATA_FLOAT_NAN = 2
} lpcodec_nodata_kind_t;

/** Pseudorandom Threefry-4x32-12 subtractive dithering modes. */
typedef enum lpcodec_dither_mode_t {
    LPCODEC_DITHER_NONE = 0,
    LPCODEC_DITHER_AUTO = 1,
    LPCODEC_DITHER_AUTO_WITH_RELATIVE = 2,
    LPCODEC_DITHER_SEEDED = 3,
    LPCODEC_DITHER_SEEDED_WITH_RELATIVE = 4
} lpcodec_dither_mode_t;

/** Deterministic FPU-free rounding modes for reader-side out_dtype conversions. */
typedef enum lpcodec_rounding_mode_t {
    /** IEEE-754 roundTiesToEven (default). */
    LPCODEC_ROUND_NEAREST_EVEN = 0,
    /** Round toward zero (bit truncation; never overflows finite values to +/-Inf). */
    LPCODEC_ROUND_TRUNCATE = 1,
    /** Unbiased stochastic rounding keyed by rounding_seed[4] via Threefry-4x32-12. */
    LPCODEC_ROUND_STOCHASTIC = 2
} lpcodec_rounding_mode_t;

/** Reader-side decode options; initialize with lpcodec_decode_options_init(&opts) before overriding fields. */
typedef struct lpcodec_decode_options_t {
    /** Maximum allowed decoded elements (default: SIZE_MAX). */
    size_t max_elements;
    /** Worker threads (0 = automatic, 1 = single-threaded). */
    size_t num_threads;
    /** Set true to convert decoded elements directly into out_dtype inside L1 scratch; false keeps stored dtype. */
    bool has_out_dtype;
    lpcodec_dtype_t out_dtype;
    lpcodec_rounding_mode_t rounding;
    uint32_t rounding_seed[4];
    /** Clamp finite overflow to +/-MAX_FINITE instead of +/-Inf while preserving stored +/-Inf. */
    bool saturate_overflow;
    /** Map stored nodata sentinels to canonical quiet NaN when out_dtype is floating-point. */
    bool nodata_to_nan;
} lpcodec_decode_options_t;

/**
 * Visitor callback invoked once per decoded ND sub-chunk by lpcodec_decode_subchunks_cb().
 * Return 0 to continue or any non-zero value to abort immediately (returning LPCODEC_ERR_CALLBACK_ABORTED).
 */
typedef int (*lpcodec_subchunk_cb_t)(
    size_t tile_idx,
    size_t ndim,
    const size_t *origin,
    const size_t *shape,
    const uint8_t *data_ptr,
    size_t data_len,
    void *user_ctx
);

/** Heap-allocated byte buffer owned by liblpcodec; release with lpcodec_buffer_free(). */
typedef struct lpcodec_buffer_t {
    uint8_t *data;
    size_t len;
    size_t cap;
} lpcodec_buffer_t;

/** Encoder configuration; initialize with lpcodec_encode_config_init(&cfg) before overriding fields. */
typedef struct lpcodec_encode_config_t {
    lpcodec_effort_t effort;
    lpcodec_tolerance_mode_t tolerance_mode;
    double tolerance_param_a;
    double tolerance_param_b;
    uint32_t tolerance_keepbits;

    lpcodec_nodata_kind_t nodata_kind;
    uint64_t nodata_bits;

    /** Target element count per ND sub-chunk when subchunk_shape is NULL (default: 16384). */
    size_t subchunk_target_elems;
    /** Optional explicit sub-chunk shape of length subchunk_shape_ndim (or NULL for automatic). */
    const size_t *subchunk_shape;
    size_t subchunk_shape_ndim;

    /** Optional explicit axis permutation of length dim_order_ndim (or NULL for automatic). */
    const size_t *dim_order;
    size_t dim_order_ndim;

    lpcodec_dither_mode_t dither_mode;
    uint32_t dither_key[4];

    /** -1 = default policy, 0 = false, 1 = true (float Absolute signed-zero override). */
    int32_t preserve_signed_zero;
    /** Keep exact 0 / +0.0 un-dithered via background masking in lossy modes (default: false). */
    bool preserve_zero_in_lossy;
    /** Preserve an additional non-nodata raw scalar bit pattern bit-exact in lossy modes. */
    bool has_exact_special_bits;
    uint64_t exact_special_bits;

    /** Worker threads for parallel sub-chunk encoding (0 = automatic, 1 = single-threaded). */
    size_t num_threads;

    /** Optional per-axis upper bound on automatic sub-chunk dimensions (0 = uncapped on that axis; NULL for none). */
    const size_t *max_subchunk_shape;
    size_t max_subchunk_shape_ndim;

    /** Optional physical domain clamping in lossy modes (default: LPCODEC_VRANGE_NONE). */
    lpcodec_valid_range_mode_t valid_range_mode;
    bool has_valid_range_min;
    double valid_range_min;
    bool has_valid_range_max;
    double valid_range_max;

    /** Optional array of raw scalar bit patterns preserved 100% bit-exact as unordered categories. */
    const uint64_t *categorical_bits;
    size_t num_categorical_values;

    /** Policy for NaN/Inf/<0 entries in heteroscedastic max_error / noise_sigma maps. */
    lpcodec_nan_sigma_policy_t nan_sigma_policy;
} lpcodec_encode_config_t;

/** Summary statistics returned optionally by lpcodec_encode() / lpcodec_reencode(). */
typedef struct lpcodec_encode_stats_t {
    size_t ndim;
    size_t subchunk_shape[LPCODEC_MAX_NDIM];
    size_t num_subchunks;
    size_t mode_all_nodata;
    size_t mode_constant;
    size_t mode_raw;
    size_t mode_lp;
    size_t mode_palette;
    size_t mode_dithered;
    bool chunk_raw_bypass;
    bool has_dither_chunk_key;
    uint32_t dither_chunk_key[4];
} lpcodec_encode_stats_t;

/** Parsed chunk header and sub-chunk directory metadata. */
typedef struct lpcodec_chunk_info_t {
    lpcodec_dtype_t dtype;
    size_t ndim;
    size_t shape[LPCODEC_MAX_NDIM];
    size_t sc_shape[LPCODEC_MAX_NDIM];
    size_t grid_dims[LPCODEC_MAX_NDIM];
    size_t num_elems;
    size_t num_subchunks;
    size_t data_offset;
    lpcodec_nodata_kind_t nodata_kind;
    uint64_t nodata_bits;
    bool has_dither_chunk_key;
    uint32_t dither_chunk_key[4];
} lpcodec_chunk_info_t;

/** Opaque handle for verified axis-aligned box partial decoding. */
typedef struct lpcodec_box_plan_t lpcodec_box_plan_t;

/** Return the NUL-terminated library version string (e.g. "0.1.0"). */
LPCODEC_API const char *lpcodec_version(void);

/** Return a NUL-terminated human-readable description for a status code. */
LPCODEC_API const char *lpcodec_status_message(lpcodec_status_t status);

/** Return the byte width (1, 2, 4, or 8) for a valid dtype, or 0 if invalid. */
LPCODEC_API size_t lpcodec_dtype_byte_width(lpcodec_dtype_t dtype);

/** Populate cfg with default lossless LPCodecD encoder settings. */
LPCODEC_API void lpcodec_encode_config_init(lpcodec_encode_config_t *cfg);

/** Populate opts with default LPCodecD decode settings (stored dtype, NearestEven, max_elements = SIZE_MAX). */
LPCODEC_API void lpcodec_decode_options_init(lpcodec_decode_options_t *opts);

/** Release memory held by a buffer returned from liblpcodec (safe to call on zeroed buffers). */
LPCODEC_API void lpcodec_buffer_free(lpcodec_buffer_t *buf);

/** Convert a signed 64-bit integer sentinel into (nodata_kind, nodata_bits) for dtype. */
LPCODEC_API lpcodec_status_t lpcodec_nodata_from_int(
    lpcodec_dtype_t dtype,
    int64_t value,
    lpcodec_nodata_kind_t *out_kind,
    uint64_t *out_bits
);

/** Convert an IEEE-754 double sentinel (including NaN) into (nodata_kind, nodata_bits) for dtype. */
LPCODEC_API lpcodec_status_t lpcodec_nodata_from_f64(
    lpcodec_dtype_t dtype,
    double value,
    lpcodec_nodata_kind_t *out_kind,
    uint64_t *out_bits
);

/** Derive a deterministic 128-bit chunk dither key from a 128-bit dataset seed and ND chunk coordinates. */
LPCODEC_API lpcodec_status_t lpcodec_derive_chunk_key(
    const uint32_t dataset_seed[4],
    const uint64_t *chunk_coords,
    size_t ndim,
    uint32_t out_chunk_key[4]
);

/**
 * Encode a little-endian C-contiguous ND array into a self-describing LPCodecD chunk.
 *
 * - data: pointer to little-endian raw element bytes (may be NULL only when data_len == 0).
 * - shape: pointer to ndim dimension lengths (may be NULL when ndim == 0 for a 0D scalar).
 * - cfg: encoder configuration (pass NULL to use default lossless settings).
 * - out_encoded: receives the allocated LPCodecD chunk; free with lpcodec_buffer_free().
 * - out_stats: optional (may be NULL).
 */
LPCODEC_API lpcodec_status_t lpcodec_encode(
    const void *data,
    size_t data_len,
    lpcodec_dtype_t dtype,
    const size_t *shape,
    size_t ndim,
    const lpcodec_encode_config_t *cfg,
    lpcodec_buffer_t *out_encoded,
    lpcodec_encode_stats_t *out_stats
);

/**
 * Encode an ND array with a NumPy-broadcastable heteroscedastic `max_error` map of shape
 * `map_shape[0..map_ndim]` (`map_shape == NULL && map_ndim == 0` for a 1-double 0D scalar map;
 * pass `shape, ndim` for a full-resolution map; `NaN` allowed at `nodata` or non-finite positions).
 */
LPCODEC_API lpcodec_status_t lpcodec_encode_heteroscedastic(
    const void *data,
    size_t data_len,
    lpcodec_dtype_t dtype,
    const size_t *shape,
    size_t ndim,
    const lpcodec_encode_config_t *cfg,
    const double *max_error_map,
    const size_t *map_shape,
    size_t map_ndim,
    lpcodec_buffer_t *out_encoded,
    lpcodec_encode_stats_t *out_stats
);

/**
 * Encode an ND array calibrated to a NumPy-broadcastable heteroscedastic `sigma` map of shape
 * `map_shape[0..map_ndim]` with step ratio `step_over_sigma`
 * (`|x_hat[i] - x[i]| <= 0.5 * step_over_sigma * sigma[i]`).
 */
LPCODEC_API lpcodec_status_t lpcodec_encode_noise_sigma_map(
    const void *data,
    size_t data_len,
    lpcodec_dtype_t dtype,
    const size_t *shape,
    size_t ndim,
    const lpcodec_encode_config_t *cfg,
    const double *sigma_map,
    const size_t *map_shape,
    size_t map_ndim,
    double step_over_sigma,
    lpcodec_buffer_t *out_encoded,
    lpcodec_encode_stats_t *out_stats
);

/** Inspect a full LPCodecD chunk's header and directory without decoding payload bytes. */
LPCODEC_API lpcodec_status_t lpcodec_inspect_chunk(
    const uint8_t *encoded,
    size_t encoded_len,
    size_t max_elements,
    lpcodec_chunk_info_t *out_info
);

/** Inspect an LPCodecD chunk's header and directory from a byte prefix (returns LPCODEC_ERR_TRUNCATED_INPUT if prefix is too short). */
LPCODEC_API lpcodec_status_t lpcodec_inspect_chunk_prefix(
    const uint8_t *prefix,
    size_t prefix_len,
    size_t max_elements,
    lpcodec_chunk_info_t *out_info
);

/** Decode an LPCodecD chunk into a newly allocated buffer; free out_data with lpcodec_buffer_free(). */
LPCODEC_API lpcodec_status_t lpcodec_decode(
    const uint8_t *encoded,
    size_t encoded_len,
    size_t max_elements,
    size_t num_threads,
    lpcodec_buffer_t *out_data,
    lpcodec_chunk_info_t *out_info
);

/** Decode an LPCodecD chunk directly into a caller-allocated buffer of length out_buf_len bytes. */
LPCODEC_API lpcodec_status_t lpcodec_decode_into(
    const uint8_t *encoded,
    size_t encoded_len,
    size_t max_elements,
    size_t num_threads,
    void *out_buf,
    size_t out_buf_len,
    lpcodec_chunk_info_t *out_info
);

/**
 * Plan an axis-aligned box partial decode [box_start[d] .. box_start[d] + box_shape[d]) from a chunk
 * header prefix. Free the returned handle with lpcodec_box_plan_free().
 */
LPCODEC_API lpcodec_status_t lpcodec_box_plan_create(
    const uint8_t *prefix,
    size_t prefix_len,
    size_t max_elements,
    const size_t *box_start,
    const size_t *box_shape,
    size_t ndim,
    lpcodec_box_plan_t **out_plan
);

/** Return the number of intersecting sub-chunks required by plan (0 if plan is NULL). */
LPCODEC_API size_t lpcodec_box_plan_num_tiles(const lpcodec_box_plan_t *plan);

/**
 * Query total compressed byte count across all intersecting sub-chunks in `plan`.
 * Returns true and writes `*out_total_bytes` when all tile byte lengths are known; returns false
 * when `plan` is NULL or a single-subchunk chunk omits its directory byte length.
 */
LPCODEC_API bool lpcodec_box_plan_total_bytes(
    const lpcodec_box_plan_t *plan,
    uint64_t *out_total_bytes
);

/**
 * Query byte-range location for intersecting tile slot `index` in `0 .. lpcodec_box_plan_num_tiles(plan)`.
 * When `*out_to_end` is true (single-subchunk chunks without an explicit length directory), read from
 * `*out_offset` to the end of the chunk object (`*out_length` is set to 0).
 */
LPCODEC_API lpcodec_status_t lpcodec_box_plan_tile_range(
    const lpcodec_box_plan_t *plan,
    size_t index,
    size_t *out_tile_id,
    uint64_t *out_offset,
    uint64_t *out_length,
    bool *out_to_end
);

/** Decode fetched intersecting sub-chunk slices and gather the requested ND box into out_data. */
LPCODEC_API lpcodec_status_t lpcodec_box_plan_gather(
    const lpcodec_box_plan_t *plan,
    const uint8_t *const *tile_ptrs,
    const size_t *tile_lens,
    size_t num_tiles,
    size_t num_threads,
    lpcodec_buffer_t *out_data
);

/** Free a box partial-decode plan created by lpcodec_box_plan_create(). */
LPCODEC_API void lpcodec_box_plan_free(lpcodec_box_plan_t *plan);

/**
 * Decode an LPCodecD chunk with extended reader-side options (including out_dtype rounding);
 * pass opts == NULL for default settings. Free out_data with lpcodec_buffer_free().
 */
LPCODEC_API lpcodec_status_t lpcodec_decode_ex(
    const uint8_t *encoded,
    size_t encoded_len,
    const lpcodec_decode_options_t *opts,
    lpcodec_buffer_t *out_data,
    lpcodec_chunk_info_t *out_info
);

/** Decode an LPCodecD chunk directly into caller-allocated out_buf with extended reader-side options. */
LPCODEC_API lpcodec_status_t lpcodec_decode_into_ex(
    const uint8_t *encoded,
    size_t encoded_len,
    const lpcodec_decode_options_t *opts,
    void *out_buf,
    size_t out_buf_len,
    lpcodec_chunk_info_t *out_info
);

/**
 * Concatenate `num_frames >= 1` pre-encoded single-subchunk `[1, D_1, ..., D_{m-1}]` LPCodecD
 * frames into one `[num_frames, D_1, ..., D_{m-1}]` LPCodecD chunk without re-encoding payloads.
 */
LPCODEC_API lpcodec_status_t lpcodec_mux_subchunk_frames(
    const uint8_t *const *frame_ptrs,
    const size_t *frame_lens,
    size_t num_frames,
    lpcodec_buffer_t *out_encoded
);

/** Gather a planned ND box with extended reader-side options (including out_dtype rounding). */
LPCODEC_API lpcodec_status_t lpcodec_box_gather_ex(
    const lpcodec_box_plan_t *plan,
    const uint8_t *const *tile_ptrs,
    const size_t *tile_lens,
    size_t num_tiles,
    const lpcodec_decode_options_t *opts,
    lpcodec_buffer_t *out_data
);

/**
 * Stream decoded ND sub-chunks (in stored wire dtype, little-endian) to visitor callback `cb`.
 * Decodes tiles in parallel when num_threads != 1 and invokes `cb` sequentially in tile_idx order
 * (0 .. num_subchunks - 1). Non-zero return from `cb` aborts cleanly with LPCODEC_ERR_CALLBACK_ABORTED.
 */
LPCODEC_API lpcodec_status_t lpcodec_decode_subchunks_cb(
    const uint8_t *encoded,
    size_t encoded_len,
    size_t max_elements,
    size_t num_threads,
    lpcodec_subchunk_cb_t cb,
    void *user_ctx
);

/** Stream decoded ND sub-chunks with extended reader-side options (including out_dtype conversion) to `cb`. */
LPCODEC_API lpcodec_status_t lpcodec_decode_subchunks_ex_cb(
    const uint8_t *encoded,
    size_t encoded_len,
    const lpcodec_decode_options_t *opts,
    lpcodec_subchunk_cb_t cb,
    void *user_ctx
);

/**
 * Re-encode an existing LPCodecD chunk (including arbitrary subchunk_shape or dim_order changes)
 * while preserving chunk-global subtractive dither keys so zero additional error is introduced.
 */
LPCODEC_API lpcodec_status_t lpcodec_reencode(
    const uint8_t *encoded,
    size_t encoded_len,
    size_t max_elements,
    const lpcodec_encode_config_t *cfg,
    lpcodec_buffer_t *out_encoded,
    lpcodec_encode_stats_t *out_stats
);

/**
 * Encode a single streaming C-order sensor frame `[1, frame_tail_shape[0..tail_ndim]]` at leading
 * index `frame_idx` (`origin = [frame_idx, 0, ..., 0]`) for zero-transcode concatenation via
 * lpcodec_mux_subchunk_frames().
 */
LPCODEC_API lpcodec_status_t lpcodec_encode_subchunk_frame_at_index(
    const void *frame_data,
    size_t frame_len,
    lpcodec_dtype_t dtype,
    const size_t *frame_tail_shape,
    size_t tail_ndim,
    size_t frame_idx,
    const lpcodec_encode_config_t *cfg,
    lpcodec_buffer_t *out_encoded
);

/**
 * Encode an LSB-packed arbitrary-width (`1..=64`-bit signed or unsigned integer, e.g. int4/uint12/int24)
 * C-contiguous ND array into a self-describing LPCodecD chunk.
 */
LPCODEC_API lpcodec_status_t lpcodec_encode_packed(
    const void *data,
    size_t data_len,
    uint8_t bit_width,
    bool is_signed,
    const size_t *shape,
    size_t ndim,
    const lpcodec_encode_config_t *cfg,
    lpcodec_buffer_t *out_encoded,
    lpcodec_encode_stats_t *out_stats
);

/**
 * Decode any `1..=64`-bit integer or standard floating-point LPCodecD chunk into LSB-packed
 * little-endian bytes (`ceil(num_elems * bit_width / 8)` bytes) plus bit-width/sign/shape metadata.
 */
LPCODEC_API lpcodec_status_t lpcodec_decode_packed(
    const uint8_t *encoded,
    size_t encoded_len,
    size_t max_elements,
    lpcodec_buffer_t *out_data,
    uint8_t *out_bit_width,
    bool *out_is_signed,
    bool *out_is_float,
    size_t out_shape[LPCODEC_MAX_NDIM],
    size_t *out_ndim
);

#ifdef __cplusplus
}
#endif

#endif /* LPCODEC_H */
