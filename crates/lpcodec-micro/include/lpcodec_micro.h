/*
 * lpcodec_micro.h — Single-header C99 LPCodecD encoder for ESP32-C6 (RV32IMAC) & MCUs
 *
 * Copyright 2026 HAMK Häme University of Applied Sciences
 * SPDX-License-Identifier: Apache-2.0
 *
 * Properties:
 *   - 100% wire-compatible with LPCodecD Revision-0 (`b"LPCodecD"`).
 *   - Zero heap (`malloc`/`free`), zero floating-point (`float`/`double`), zero 64-bit divisions.
 *   - Supports I8, U8, I16, U16, I32, U32 (1D `[steps]` and 2D `[steps, channels]`),
 *     lossless (`int_step == 1`) and odd `int_step` bounded-error (`|x_hat - x| <= int_step / 2`),
 *     adaptive integer Q4 AR(2) + exact `d2` `(16, 0)` + per-channel `k[c]`, and
 *     zero-transcode Zarr v3 multi-packet chunk muxing (`u8`/`u16`/`u32` directory).
 */

#ifndef LPCODEC_MICRO_H
#define LPCODEC_MICRO_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Supported integer dtypes: standard `8`/`16`/`32`-bit types (`0..5`) plus arbitrary `1..=32`-bit
 * signed/unsigned sensor bit depths via `LPC_MICRO_INT_BITS(w)` / `LPC_MICRO_UINT_BITS(w)`
 * (e.g., `LPC_MICRO_UINT_BITS(6)` for a 6-bit sensor, `LPC_MICRO_UINT_BITS(12)` for a 12-bit ADC,
 * or `LPC_MICRO_INT_BITS(24)` for 24-bit I2S audio/hydrophones).
 */
typedef uint32_t lpc_micro_dtype_t;

enum {
    LPC_MICRO_I8  = 0u,
    LPC_MICRO_U8  = 1u,
    LPC_MICRO_I16 = 2u,
    LPC_MICRO_U16 = 3u,
    LPC_MICRO_I32 = 4u,
    LPC_MICRO_U32 = 5u
};

#define LPC_MICRO_INT_BITS(w)  ((lpc_micro_dtype_t)(0x80u | ((uint32_t)(w) & 0x3Fu)))
#define LPC_MICRO_UINT_BITS(w) ((lpc_micro_dtype_t)(0xC0u | ((uint32_t)(w) & 0x3Fu)))

/** Predictor family for Pass 0 along the `steps` axis (`Delta1`, `Delta2`, or integer `AdaptiveAr2`). */
typedef enum {
    LPC_MICRO_PRED_DELTA1       = 0,
    LPC_MICRO_PRED_DELTA2       = 1,
    LPC_MICRO_PRED_ADAPTIVE_AR2 = 2
} lpc_micro_pred_t;

/** Configuration for `lpcodec_micro.h` sub-chunk and chunk encoding. */
typedef struct {
    lpc_micro_pred_t predictor;
    uint32_t         int_step;      /* 1 = lossless; odd 2*k+1 = |err| <= k */
    int              per_channel_k; /* non-zero enables LastAxis k[c] for 2..16 channels */
} lpc_micro_cfg_t;

typedef struct {
    uint8_t *out;
    size_t   cap;
    size_t   pos;
    uint32_t acc;
    uint32_t nacc;
    int      overflow;
} lpc_micro_bw_t;

static inline uint32_t lpc_micro_clz32(uint32_t x) {
    if (x == 0u) return 32u;
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_clz(x);
#else
    uint32_t n = 0u;
    if ((x & 0xFFFF0000u) == 0u) { n += 16u; x <<= 16; }
    if ((x & 0xFF000000u) == 0u) { n += 8u;  x <<= 8;  }
    if ((x & 0xF0000000u) == 0u) { n += 4u;  x <<= 4;  }
    if ((x & 0xC0000000u) == 0u) { n += 2u;  x <<= 2;  }
    if ((x & 0x80000000u) == 0u) { n += 1u; }
    return n;
#endif
}

static inline uint32_t lpc_micro_ubd32(uint32_t x) {
    return x == 0u ? 0u : (32u - lpc_micro_clz32(x));
}

static inline uint32_t lpc_micro_sbd32(int32_t x) {
    if (x == 0)  return 0u;
    if (x == -1) return 1u;
    uint32_t ux = (uint32_t)x;
    uint32_t sign_mask = (x < 0) ? 0xFFFFFFFFu : 0u;
    return 33u - lpc_micro_clz32(ux ^ sign_mask);
}

static inline uint32_t lpc_micro_low_mask(uint32_t w) {
    if (w >= 32u) return 0xFFFFFFFFu;
    if (w == 0u)  return 0u;
    return (1u << w) - 1u;
}

static inline int32_t lpc_micro_sign_ext(uint32_t raw, uint32_t w) {
    if (w >= 32u) return (int32_t)raw;
    uint32_t sh = 32u - w;
    uint32_t m = 1u << (w - 1u);
    uint32_t v = raw & ((1u << w) - 1u);
    (void)sh;
    return (int32_t)((v ^ m) - m);
}

static inline int32_t lpc_micro_wrap_sub(int32_t a, int32_t b, uint32_t w) {
    return lpc_micro_sign_ext((uint32_t)a - (uint32_t)b, w);
}

static inline void lpc_micro_bw_put16(lpc_micro_bw_t *bw, uint32_t val, uint32_t nbits) {
    if (bw->overflow || nbits == 0u) return;
    bw->acc |= (val << bw->nacc);
    bw->nacc += nbits;
    while (bw->nacc >= 8u) {
        if (bw->pos >= bw->cap) { bw->overflow = 1; return; }
        bw->out[bw->pos++] = (uint8_t)(bw->acc & 0xFFu);
        bw->acc >>= 8;
        bw->nacc -= 8u;
    }
}

static inline void lpc_micro_bw_put(lpc_micro_bw_t *bw, uint32_t val, uint32_t nbits) {
    if (bw->overflow || nbits == 0u) return;
    uint32_t cur = val & lpc_micro_low_mask(nbits);
    while (nbits > 16u) {
        lpc_micro_bw_put16(bw, cur & 0xFFFFu, 16u);
        cur >>= 16;
        nbits -= 16u;
    }
    if (nbits > 0u) lpc_micro_bw_put16(bw, cur, nbits);
}

static inline int lpc_micro_bw_align(lpc_micro_bw_t *bw, size_t *out_len) {
    if (bw->overflow) return -1;
    if (bw->nacc > 0u) {
        if (bw->pos >= bw->cap) { bw->overflow = 1; return -1; }
        bw->out[bw->pos++] = (uint8_t)(bw->acc & 0xFFu);
        bw->acc = 0u;
        bw->nacc = 0u;
    }
    *out_len = bw->pos;
    return 0;
}

static inline void lpc_micro_put_ssubexp(lpc_micro_bw_t *bw, int32_t x, uint32_t w, uint32_t k) {
    uint32_t d = lpc_micro_sbd32(x);
    if (d <= k) {
        lpc_micro_bw_put16(bw, 0u, 1u);
        if (k > 0u) lpc_micro_bw_put(bw, (uint32_t)x, k);
    } else {
        uint32_t u = d - k;
        int full = (d == w);
        while (u >= 16u) { lpc_micro_bw_put16(bw, 0xFFFFu, 16u); u -= 16u; }
        if (u > 0u) lpc_micro_bw_put16(bw, (1u << u) - 1u, u);
        if (!full) lpc_micro_bw_put16(bw, 0u, 1u);
        if (d >= 2u) lpc_micro_bw_put(bw, (uint32_t)x, d - 1u);
    }
}

static inline void lpc_micro_put_usubexp(lpc_micro_bw_t *bw, uint32_t n, uint32_t w, uint32_t k) {
    uint32_t d = lpc_micro_ubd32(n);
    if (d <= k) {
        lpc_micro_bw_put16(bw, 0u, 1u);
        if (k > 0u) lpc_micro_bw_put(bw, n, k);
    } else {
        uint32_t u = d - k;
        int full = (d == w);
        while (u >= 16u) { lpc_micro_bw_put16(bw, 0xFFFFu, 16u); u -= 16u; }
        if (u > 0u) lpc_micro_bw_put16(bw, (1u << u) - 1u, u);
        if (!full) lpc_micro_bw_put16(bw, 0u, 1u);
        if (d >= 2u) lpc_micro_bw_put(bw, n, d - 1u);
    }
}

static inline uint32_t lpc_micro_best_k(const uint32_t hist[33], uint32_t total, uint32_t w, uint32_t *out_bits) {
    if (w <= 1u || total == 0u) { *out_bits = total; return 0u; }
    uint32_t k = w - 1u;
    uint32_t bits = w * total;
    uint32_t tail = hist[w];
    while (k > 0u) {
        uint32_t prev = tail;
        tail += hist[k];
        if (prev + tail > total) break;
        bits = bits + prev + tail - total;
        k--;
    }
    *out_bits = bits;
    return k;
}

static inline int lpc_micro_canon_dtype(lpc_micro_dtype_t dt, lpc_micro_dtype_t *out_dt, uint32_t *out_w, int *out_unsigned) {
    if (dt <= LPC_MICRO_U32) {
        *out_dt = dt;
        *out_w = (dt <= LPC_MICRO_U8) ? 8u : ((dt <= LPC_MICRO_U16) ? 16u : 32u);
        *out_unsigned = (dt == LPC_MICRO_U8 || dt == LPC_MICRO_U16 || dt == LPC_MICRO_U32) ? 1 : 0;
        return 0;
    }
    if ((dt & 0x80u) == 0u) return -1;
    uint32_t w = dt & 0x3Fu;
    if (w < 1u || w > 32u) return -1;
    int is_u = ((dt & 0x40u) != 0u) ? 1 : 0;
    *out_w = w;
    *out_unsigned = is_u;
    if (w == 8u)       *out_dt = is_u ? LPC_MICRO_U8  : LPC_MICRO_I8;
    else if (w == 16u) *out_dt = is_u ? LPC_MICRO_U16 : LPC_MICRO_I16;
    else if (w == 32u) *out_dt = is_u ? LPC_MICRO_U32 : LPC_MICRO_I32;
    else               *out_dt = is_u ? LPC_MICRO_UINT_BITS(w) : LPC_MICRO_INT_BITS(w);
    return 0;
}

static inline uint32_t lpc_micro_bit_width(lpc_micro_dtype_t dt) {
    lpc_micro_dtype_t cdt = 0u; uint32_t w = 0u; int u = 0;
    return (lpc_micro_canon_dtype(dt, &cdt, &w, &u) == 0) ? w : 0u;
}

static inline int lpc_micro_is_unsigned(lpc_micro_dtype_t dt) {
    lpc_micro_dtype_t cdt = 0u; uint32_t w = 0u; int u = 0;
    return (lpc_micro_canon_dtype(dt, &cdt, &w, &u) == 0) ? u : 0;
}

static inline size_t lpc_micro_packed_bytes(lpc_micro_dtype_t dt, size_t num_elems) {
    uint32_t w = lpc_micro_bit_width(dt);
    if (w == 0u) return 0u;
    uint64_t bits = (uint64_t)num_elems * (uint64_t)w;
    return (size_t)((bits + 7u) >> 3);
}

static inline void lpc_micro_put_dtype(lpc_micro_bw_t *bw, lpc_micro_dtype_t cdt, uint32_t w, int is_u) {
    if (cdt <= LPC_MICRO_U32) {
        lpc_micro_bw_put16(bw, (uint32_t)cdt, 4u);
    } else {
        lpc_micro_bw_put16(bw, is_u ? 13u : 12u, 4u);
        lpc_micro_bw_put16(bw, w - 1u, 6u);
    }
}

static inline uint32_t lpc_micro_div_plus_half(uint32_t a, uint32_t step) {
    uint32_t half = step >> 1;
    if (half == 0u) return a / step;
    return (a / step) + ((a % step) >= (step - half) ? 1u : 0u);
}

static inline uint32_t lpc_micro_sanitize_step(lpc_micro_dtype_t dt, uint32_t raw_step) {
    uint32_t max_u = lpc_micro_low_mask(lpc_micro_bit_width(dt));
    if (raw_step <= 1u || max_u < 3u) return 1u;
    uint32_t capped = raw_step > max_u ? max_u : raw_step;
    uint32_t step = ((capped >> 1) << 1) | 1u;
    if (lpc_micro_is_unsigned(dt) && step > 1u) {
        uint32_t q0 = lpc_micro_div_plus_half(max_u, step);
        if (q0 < 0xFFFFFFFFu && ((q0 + 1u) & q0) == 0u) {
            uint32_t mp1 = q0 + 1u;
            if (mp1 > max_u) return 1u;
            uint64_t denom = (2ULL * (uint64_t)mp1) - 1ULL;
            uint32_t k0 = step >> 1;
            uint32_t k1_raw = (uint32_t)((uint64_t)(max_u - mp1) / denom);
            uint32_t k1 = (k1_raw > k0) ? k0 : k1_raw;
            step = (k1 << 1) | 1u;
            if (step <= 1u) return 1u;
            uint32_t q1 = lpc_micro_div_plus_half(max_u, step);
            if (q1 < 0xFFFFFFFFu && ((q1 + 1u) & q1) == 0u) {
                step = (step >= 5u) ? (step - 2u) : 1u;
            }
        }
    }
    return step;
}

static inline int32_t lpc_micro_predict_gain(int32_t prev, int32_t a1, uint32_t w) {
    int64_t sh = ((int64_t)a1 * (int64_t)prev + 8) >> 4;
    if (w >= 32u) {
        if (sh < -2147483648LL) return -2147483647 - 1;
        if (sh > 2147483647LL)  return 2147483647;
        return (int32_t)sh;
    }
    int64_t half = 1LL << (w - 1u);
    if (sh < -half)     return (int32_t)(-half);
    if (sh > half - 1)  return (int32_t)(half - 1);
    return (int32_t)sh;
}

static inline int32_t lpc_micro_stepdown_lut31_q4(int32_t c1, int32_t c2) {
    static const uint8_t recip31[31] = {
        17u, 17u, 18u, 18u, 19u, 20u, 20u, 21u, 22u, 23u, 24u, 26u, 27u, 28u, 30u, 32u,
        34u, 37u, 39u, 43u, 47u, 51u, 57u, 64u, 73u, 85u, 102u, 128u, 171u, 255u, 0u
    };
    if (c1 == 16 && c2 == 0) return 16;
    if (c1 == 0) return 0;
    int32_t c1_c = (c1 < -30) ? -30 : ((c1 > 30) ? 30 : c1);
    int32_t c2_c = (c2 < -15) ? -15 : ((c2 > 15) ? 15 : c2);
    int32_t r = (int32_t)recip31[c2_c + 15];
    int32_t q = (c1_c >= 0) ? ((c1_c * r + 16) >> 5) : -(((-c1_c) * r + 16) >> 5);
    if (q < -15) q = -15;
    if (q > 15)  q = 15;
    return q;
}

static inline void lpc_micro_put_q4_ar2(lpc_micro_bw_t *bw, int32_t c1, int32_t c2) {
    if (c1 == 0 && c2 == 0) {
        lpc_micro_bw_put16(bw, 0u, 1u);
    } else {
        lpc_micro_bw_put16(bw, 1u, 1u);
        lpc_micro_put_ssubexp(bw, c2, 5u, 3u);
        if (c2 != 15) {
            uint32_t w1 = 33u - lpc_micro_clz32((uint32_t)(15 - c2));
            if (w1 < 2u) w1 = 2u;
            if (w1 > 6u) w1 = 6u;
            uint32_t k1 = (w1 - 1u < 4u) ? (w1 - 1u) : 4u;
            lpc_micro_put_ssubexp(bw, c1 - 1, w1, k1);
        }
    }
}

static inline uint32_t lpc_micro_read_raw(const uint8_t *p, size_t p_len, size_t idx, lpc_micro_dtype_t cdt, uint32_t w) {
    if (cdt <= LPC_MICRO_U8) return p[idx];
    if (cdt <= LPC_MICRO_U16) {
        size_t o = idx * 2u;
        return (uint32_t)p[o] | ((uint32_t)p[o + 1u] << 8);
    }
    if (cdt <= LPC_MICRO_U32) {
        size_t o = idx * 4u;
        return (uint32_t)p[o] | ((uint32_t)p[o + 1u] << 8) |
               ((uint32_t)p[o + 2u] << 16) | ((uint32_t)p[o + 3u] << 24);
    }
    size_t bit_off = idx * (size_t)w;
    size_t byte_off = bit_off >> 3;
    uint32_t bit_rem = (uint32_t)(bit_off & 7u);
    size_t rem_b = p_len - byte_off;
    if (rem_b > 5u) rem_b = 5u;
    uint64_t acc = 0u;
    for (size_t b = 0u; b < rem_b; b++) acc |= ((uint64_t)p[byte_off + b]) << (8u * b);
    return ((uint32_t)(acc >> bit_rem)) & lpc_micro_low_mask(w);
}

static inline int32_t lpc_micro_map_val(uint32_t ru, uint32_t w, int is_u, uint32_t step) {
    if (step <= 1u) {
        if (is_u) {
            uint32_t sb = (w >= 32u) ? 0x80000000u : (1u << (w - 1u));
            return lpc_micro_sign_ext(ru ^ sb, w);
        }
        return lpc_micro_sign_ext(ru, w);
    }
    uint32_t half = step >> 1;
    if (is_u) {
        uint32_t max_qu = lpc_micro_div_plus_half(lpc_micro_low_mask(w), step);
        uint32_t qu = (ru / step) + (((ru % step) > half) ? 1u : 0u);
        return (int32_t)qu - (int32_t)(max_qu >> 1);
    }
    int32_t sv = lpc_micro_sign_ext(ru, w);
    uint32_t mag = (sv >= 0) ? (uint32_t)sv : (0u - (uint32_t)sv);
    uint32_t q = (mag / step) + (((mag % step) > half) ? 1u : 0u);
    return (sv >= 0) ? (int32_t)q : -(int32_t)q;
}

static inline int32_t lpc_micro_predict_ar2(int32_t d1, int32_t d2, int32_t c1, int32_t c2, uint32_t w) {
    int64_t sh = ((int64_t)c1 * (int64_t)d1 + (int64_t)c2 * (int64_t)d2 + 8) >> 4;
    if (w >= 32u) {
        if (sh < -2147483648LL) return -2147483647 - 1;
        if (sh > 2147483647LL)  return 2147483647;
        return (int32_t)sh;
    }
    int64_t half = 1LL << (w - 1u);
    if (sh < -half)     return (int32_t)(-half);
    if (sh > half - 1)  return (int32_t)(half - 1);
    return (int32_t)sh;
}

static inline uint32_t lpc_micro_recon_raw(int32_t q, lpc_micro_dtype_t dt, uint32_t step) {
    if (lpc_micro_is_unsigned(dt)) {
        uint32_t max_u = lpc_micro_low_mask(lpc_micro_bit_width(dt));
        uint32_t max_qu = lpc_micro_div_plus_half(max_u, step);
        int64_t qu = (int64_t)q + (int64_t)(max_qu >> 1);
        if (qu < 0) qu = 0;
        if (qu > (int64_t)max_qu) qu = (int64_t)max_qu;
        uint64_t prod = (uint64_t)qu * (uint64_t)step;
        return (prod > (uint64_t)max_u) ? max_u : (uint32_t)prod;
    } else {
        uint32_t w = lpc_micro_bit_width(dt);
        int64_t half = 1LL << (w - 1u);
        int64_t prod = (int64_t)q * (int64_t)step;
        if (prod < -half) prod = -half;
        if (prod > half - 1) prod = half - 1;
        return ((uint32_t)(int32_t)prod) & lpc_micro_low_mask(w);
    }
}

static inline void lpc_micro_write_layer(
    lpc_micro_bw_t *bw,
    const int32_t *vals,
    size_t valid_rows,
    size_t shape_axis0,
    size_t cols,
    uint32_t eff_w,
    int allow_slice_k
) {
    size_t total = valid_rows * cols;
    uint32_t hist[33];
    memset(hist, 0, sizeof(hist));
    for (size_t i = 0; i < total; i++) hist[lpc_micro_sbd32(vals[i])]++;
    if (hist[0] == (uint32_t)total) {
        lpc_micro_bw_put16(bw, 3u, 2u); /* is_sparse = 1, all_zero = 1 */
        return;
    }
    lpc_micro_bw_put16(bw, 0u, 1u); /* is_sparse = 0 */
    uint32_t k_hdr = (eff_w <= 1u) ? 0u : (32u - lpc_micro_clz32(eff_w - 1u));
    uint32_t single_bits = 0u;
    uint32_t k_single = lpc_micro_best_k(hist, (uint32_t)total, eff_w, &single_bits);
    single_bits += k_hdr;

    int is_2d = (cols >= 2u);
    int can_last  = is_2d ? (cols >= 2u && cols <= 256u) : (shape_axis0 >= 2u && shape_axis0 <= 256u);
    int can_first = is_2d && (shape_axis0 >= 2u && shape_axis0 <= 256u);

    int use_last = 0;
    uint8_t ks[16];
    uint32_t dk_w = (k_hdr + 1u < 2u) ? 2u : (k_hdr + 1u);
    if (allow_slice_k && is_2d && cols <= 16u && eff_w >= 2u) {
        uint32_t sbits = 0u;
        for (size_t c = 0; c < cols; c++) {
            uint32_t ch[33];
            memset(ch, 0, sizeof(ch));
            for (size_t r = 0; r < valid_rows; r++) ch[lpc_micro_sbd32(vals[r * cols + c])]++;
            uint32_t bc = 0u;
            uint32_t kc = lpc_micro_best_k(ch, (uint32_t)valid_rows, eff_w, &bc);
            ks[c] = (uint8_t)kc;
            sbits += bc;
            if (c == 0u) {
                sbits += k_hdr;
            } else {
                int32_t dk = (int32_t)kc - (int32_t)ks[c - 1u];
                if (dk == 0) {
                    sbits += 1u;
                } else {
                    int32_t sv = (dk > 0) ? (dk - 1) : dk;
                    uint32_t d = lpc_micro_sbd32(sv);
                    sbits += 1u + ((d <= 1u) ? 2u : ((d < dk_w) ? (2u * d - 1u) : (2u * dk_w - 2u)));
                }
            }
        }
        if (sbits < single_bits) use_last = 1;
    }

    if (can_last && can_first) {
        lpc_micro_bw_put16(bw, use_last ? 1u : 0u, 2u);
    } else if (can_last) {
        lpc_micro_bw_put16(bw, use_last ? 1u : 0u, 1u);
    } else if (can_first) {
        lpc_micro_bw_put16(bw, 0u, 1u);
    }
    lpc_micro_bw_put16(bw, 0u, 1u); /* use_rice = 0 */

    if (use_last) {
        for (size_t c = 0; c < cols; c++) {
            if (c == 0u) {
                if (k_hdr > 0u) lpc_micro_bw_put(bw, ks[0], k_hdr);
            } else {
                int32_t dk = (int32_t)ks[c] - (int32_t)ks[c - 1u];
                if (dk == 0) {
                    lpc_micro_bw_put16(bw, 0u, 1u);
                } else {
                    lpc_micro_bw_put16(bw, 1u, 1u);
                    lpc_micro_put_ssubexp(bw, (dk > 0) ? (dk - 1) : dk, dk_w, 1u);
                }
            }
            for (size_t r = 0; r < valid_rows; r++) {
                lpc_micro_put_ssubexp(bw, vals[r * cols + c], eff_w, ks[c]);
            }
        }
    } else {
        if (k_hdr > 0u) lpc_micro_bw_put(bw, k_single, k_hdr);
        for (size_t i = 0; i < total; i++) lpc_micro_put_ssubexp(bw, vals[i], eff_w, k_single);
    }
}

static inline int lpc_micro_check_sample_i32(int32_t v, uint32_t w, int is_u, uint32_t *out_raw) {
    if (is_u) {
        if (v < 0) return -1;
        if (w < 32u && (uint32_t)v > lpc_micro_low_mask(w)) return -1;
        *out_raw = (uint32_t)v;
        return 0;
    }
    if (w >= 32u) { *out_raw = (uint32_t)v; return 0; }
    int32_t half = 1 << (w - 1u);
    if (v < -half || v > half - 1) return -1;
    *out_raw = ((uint32_t)v) & lpc_micro_low_mask(w);
    return 0;
}

/**
 * Pack `n` `int32_t` sensor samples into canonical LSB-first bytes (`ceil(n * w / 8)` bytes).
 * Returns written byte count (`>= 0`), or `< 0` on invalid dtype / out-of-range sample / small buffer.
 */
static inline int lpc_micro_pack_i32(
    const int32_t *samples,
    size_t n,
    lpc_micro_dtype_t dt,
    uint8_t *out_packed,
    size_t out_cap
) {
    lpc_micro_dtype_t cdt = 0u; uint32_t w = 0u; int is_u = 0;
    if (!samples || !out_packed || lpc_micro_canon_dtype(dt, &cdt, &w, &is_u) != 0) return -1;
    size_t req = lpc_micro_packed_bytes(cdt, n);
    if (out_cap < req) return -2;
    lpc_micro_bw_t bw = { out_packed, req, 0u, 0u, 0u, 0 };
    for (size_t i = 0u; i < n; i++) {
        uint32_t ru = 0u;
        if (lpc_micro_check_sample_i32(samples[i], w, is_u, &ru) != 0) return -3;
        lpc_micro_bw_put(&bw, ru, w);
    }
    size_t written = 0u;
    return (lpc_micro_bw_align(&bw, &written) == 0) ? (int)written : -2;
}

static inline int lpc_micro_encode_subchunk_core(
    const uint8_t *raw_le,
    const int32_t *samples_i32,
    lpc_micro_dtype_t cdt,
    uint32_t w,
    int is_u,
    size_t steps,
    size_t channels,
    const lpc_micro_cfg_t *cfg,
    int32_t *scratch,
    uint8_t *out,
    size_t out_cap
) {
    size_t n = steps * channels;
    size_t raw_bytes = lpc_micro_packed_bytes(cdt, n);
    size_t raw_cap = raw_bytes + 1u;
    if (out_cap < raw_cap) return -2;
    uint32_t wmask = lpc_micro_low_mask(w);

    if (samples_i32) {
        for (size_t i = 0u; i < n; i++) {
            uint32_t dummy = 0u;
            if (lpc_micro_check_sample_i32(samples_i32[i], w, is_u, &dummy) != 0) return -3;
        }
    }

    uint32_t step = lpc_micro_sanitize_step(cdt, cfg->int_step);
    if (step == 1u) {
        uint32_t first = samples_i32 ? (((uint32_t)samples_i32[0]) & wmask)
                                     : lpc_micro_read_raw(raw_le, raw_bytes, 0u, cdt, w);
        int all_eq = 1;
        for (size_t i = 1u; i < n; i++) {
            uint32_t cur = samples_i32 ? (((uint32_t)samples_i32[i]) & wmask)
                                       : lpc_micro_read_raw(raw_le, raw_bytes, i, cdt, w);
            if (cur != first) { all_eq = 0; break; }
        }
        if (all_eq) {
            lpc_micro_bw_t bw = { out, raw_cap, 0u, 0u, 0u, 0 };
            lpc_micro_bw_put16(&bw, 1u, 2u); /* ScMode::Constant = `10` (LSB-first `0b01 = 1u`) */
            lpc_micro_bw_put(&bw, first, w);
            size_t clen = 0u;
            if (lpc_micro_bw_align(&bw, &clen) == 0 && clen < raw_cap) return (int)clen;
        }
    }

    if (steps == 1u && channels == 1u) {
        uint32_t r0 = samples_i32 ? (((uint32_t)samples_i32[0]) & wmask)
                                  : lpc_micro_read_raw(raw_le, raw_bytes, 0u, cdt, w);
        uint32_t vr = (step == 1u) ? r0 : lpc_micro_recon_raw(lpc_micro_map_val(r0, w, is_u, step), cdt, step);
        out[0] = 0x07u; /* ScMode::Raw = `111` on dense chunks */
        lpc_micro_bw_t rw = { out + 1u, raw_bytes, 0u, 0u, 0u, 0 };
        lpc_micro_bw_put(&rw, vr, w);
        size_t rlen = 0u;
        (void)lpc_micro_bw_align(&rw, &rlen);
        return (int)raw_cap;
    }

    uint32_t max_qd = 0u;
    for (size_t i = 0; i < n; i++) {
        uint32_t ru = samples_i32 ? (((uint32_t)samples_i32[i]) & wmask)
                                  : lpc_micro_read_raw(raw_le, raw_bytes, i, cdt, w);
        int32_t mv = lpc_micro_map_val(ru, w, is_u, step);
        scratch[i] = mv;
        if (step > 1u) {
            uint32_t d = lpc_micro_sbd32(mv);
            if (d > max_qd) max_qd = d;
        }
    }
    uint32_t eff_w = (step <= 1u) ? w : ((max_qd + 1u < 2u) ? 2u : ((max_qd + 1u > 32u) ? 32u : (max_qd + 1u)));

    if (step > 1u) {
        int32_t q0 = scratch[0];
        int all_q_eq = 1;
        for (size_t i = 1u; i < n; i++) {
            if (scratch[i] != q0) { all_q_eq = 0; break; }
        }
        if (all_q_eq) {
            uint32_t vr = lpc_micro_recon_raw(q0, cdt, step);
            lpc_micro_bw_t bw = { out, raw_cap, 0u, 0u, 0u, 0 };
            lpc_micro_bw_put16(&bw, 1u, 2u); /* ScMode::Constant */
            lpc_micro_bw_put(&bw, vr, w);
            size_t clen = 0u;
            if (lpc_micro_bw_align(&bw, &clen) == 0 && clen < raw_cap) return (int)clen;
        }
    }

    size_t t_len = (steps == 1u) ? channels : steps;
    size_t c_len = (steps == 1u) ? 1u : channels;
    for (size_t r = t_len - 1u; r >= 1u; r--) {
        for (size_t c = 0; c < c_len; c++) {
            scratch[r * c_len + c] = lpc_micro_wrap_sub(
                scratch[r * c_len + c], scratch[(r - 1u) * c_len + c], eff_w);
        }
    }

    size_t d_rows = t_len - 1u;
    int32_t c1 = 0, c2 = 0;
    if (cfg->predictor == LPC_MICRO_PRED_DELTA2) {
        c1 = 16; c2 = 0;
    } else if (cfg->predictor == LPC_MICRO_PRED_ADAPTIVE_AR2 && d_rows >= 3u) {
        int32_t cands[2][2] = { {0, 0}, {16, 0} };
        uint32_t best_sc = 0xFFFFFFFFu;
        for (int ci = 0; ci < 2; ci++) {
            uint32_t sc = (ci == 0) ? 0u : 5u;
            int32_t ca1 = lpc_micro_stepdown_lut31_q4(cands[ci][0], cands[ci][1]);
            for (size_t c = 0; c < c_len; c++) {
                int32_t dm1 = 0, dm2 = 0;
                for (size_t rr = 0; rr < d_rows; rr++) {
                    int32_t d = scratch[(rr + 1u) * c_len + c];
                    int32_t pr = (ci == 0 || rr == 0u) ? 0
                               : ((rr == 1u) ? lpc_micro_predict_gain(dm1, ca1, eff_w)
                                             : lpc_micro_predict_ar2(dm1, dm2, cands[ci][0], cands[ci][1], eff_w));
                    sc += lpc_micro_sbd32(lpc_micro_wrap_sub(d, pr, eff_w));
                    dm2 = dm1; dm1 = d;
                }
            }
            if (sc < best_sc) { best_sc = sc; c1 = cands[ci][0]; c2 = cands[ci][1]; }
        }
    }

    if (c1 != 0 || c2 != 0) {
        int32_t a1 = lpc_micro_stepdown_lut31_q4(c1, c2);
        for (size_t c = 0; c < c_len; c++) {
            int32_t dm1 = scratch[c_len + c], dm2 = 0;
            for (size_t rr = 1u; rr < d_rows; rr++) {
                size_t idx = (rr + 1u) * c_len + c;
                int32_t orig_d = scratch[idx];
                int32_t pr = (rr == 1u) ? lpc_micro_predict_gain(dm1, a1, eff_w)
                                        : lpc_micro_predict_ar2(dm1, dm2, c1, c2, eff_w);
                scratch[idx] = lpc_micro_wrap_sub(orig_d, pr, eff_w);
                dm2 = dm1; dm1 = orig_d;
            }
        }
    }

    if (c_len >= 2u) {
        for (size_t c = c_len - 1u; c >= 1u; c--) {
            scratch[c] = lpc_micro_wrap_sub(scratch[c], scratch[c - 1u], eff_w);
        }
    }

    lpc_micro_bw_t bw = { out, raw_cap, 0u, 0u, 0u, 0 };
    lpc_micro_bw_put16(&bw, 0u, 1u); /* ScMode::Lp = `0` (1 bit) */
    if (step == 1u) {
        lpc_micro_bw_put16(&bw, 0u, 2u); /* has_bg=0, has_int_gcd=0 */
    } else {
        lpc_micro_bw_put16(&bw, 0u, 3u); /* has_bg=0, has_outliers=0, is_dither_cond=0 */
        lpc_micro_bw_put(&bw, eff_w - 2u, 6u);
    }
    lpc_micro_bw_put16(&bw, 1u, 1u); /* Pass 0 use_delta = 1 */
    lpc_micro_put_q4_ar2(&bw, c1, c2);
    if (c_len >= 2u) {
        if (c_len <= 32u) lpc_micro_bw_put16(&bw, 0u, 1u); /* is_channel = 0 */
        lpc_micro_bw_put16(&bw, 1u, 1u); /* anchor use_delta = 1 */
        lpc_micro_bw_put16(&bw, 0u, 1u); /* has_body_coefs = 0 */
        lpc_micro_bw_put16(&bw, 0u, 1u); /* anchor has_undiff_coefs = 0 */
    }
    lpc_micro_bw_put(&bw, (uint32_t)scratch[0], eff_w);
    lpc_micro_write_layer(&bw, scratch + c_len, d_rows, t_len, c_len, eff_w, cfg->per_channel_k);
    if (c_len >= 2u) {
        lpc_micro_write_layer(&bw, scratch + 1u, c_len - 1u, c_len, 1u, eff_w, 0);
    }
    size_t lp_len = 0u;
    if (lpc_micro_bw_align(&bw, &lp_len) == 0 && lp_len < raw_cap) return (int)lp_len;

    out[0] = 0x07u;
    if (step == 1u && raw_le != NULL) {
        memcpy(out + 1u, raw_le, raw_bytes);
        uint32_t rem_bits = (uint32_t)(((uint64_t)n * (uint64_t)w) & 7u);
        if (rem_bits != 0u) out[raw_cap - 1u] &= (uint8_t)((1u << rem_bits) - 1u);
    } else {
        lpc_micro_bw_t rw = { out + 1u, raw_bytes, 0u, 0u, 0u, 0 };
        for (size_t i = 0; i < n; i++) {
            uint32_t ru = samples_i32 ? (((uint32_t)samples_i32[i]) & wmask)
                                      : lpc_micro_read_raw(raw_le, raw_bytes, i, cdt, w);
            uint32_t vr = (step == 1u) ? ru : lpc_micro_recon_raw(lpc_micro_map_val(ru, w, is_u, step), cdt, step);
            lpc_micro_bw_put(&rw, vr, w);
        }
        size_t rlen = 0u;
        (void)lpc_micro_bw_align(&rw, &rlen);
    }
    return (int)raw_cap;
}

/**
 * Encode one sensor sub-chunk from LSB-packed bytes (`ceil(steps * channels * w / 8)` bytes).
 * Returns encoded byte count (`>= 1`, `<= 1 + packed_bytes`), or `< 0` on error.
 */
static inline int lpc_micro_encode_subchunk(
    const uint8_t *raw_le,
    lpc_micro_dtype_t dt,
    size_t steps,
    size_t channels,
    const lpc_micro_cfg_t *cfg,
    int32_t *scratch,
    uint8_t *out,
    size_t out_cap
) {
    lpc_micro_dtype_t cdt = 0u; uint32_t w = 0u; int is_u = 0;
    if (!raw_le || !cfg || !scratch || !out || steps == 0u || channels == 0u) return -1;
    if (lpc_micro_canon_dtype(dt, &cdt, &w, &is_u) != 0) return -1;
    return lpc_micro_encode_subchunk_core(raw_le, NULL, cdt, w, is_u, steps, channels, cfg, scratch, out, out_cap);
}

/**
 * Encode one sensor sub-chunk directly from unpacked `int32_t` ADC samples.
 */
static inline int lpc_micro_encode_subchunk_i32(
    const int32_t *samples,
    lpc_micro_dtype_t dt,
    size_t steps,
    size_t channels,
    const lpc_micro_cfg_t *cfg,
    int32_t *scratch,
    uint8_t *out,
    size_t out_cap
) {
    lpc_micro_dtype_t cdt = 0u; uint32_t w = 0u; int is_u = 0;
    if (!samples || !cfg || !scratch || !out || steps == 0u || channels == 0u) return -1;
    if (lpc_micro_canon_dtype(dt, &cdt, &w, &is_u) != 0) return -1;
    return lpc_micro_encode_subchunk_core(NULL, samples, cdt, w, is_u, steps, channels, cfg, scratch, out, out_cap);
}

static inline int lpc_micro_write_single_chunk_hdr(
    lpc_micro_dtype_t cdt,
    uint32_t w,
    int is_u,
    uint32_t steps,
    uint32_t channels,
    uint32_t int_step,
    uint8_t *out,
    size_t out_cap
) {
    if (out_cap < 32u || steps == 0u || channels == 0u) return -1;
    memcpy(out, "LPCodecD", 8u);
    uint32_t ndim = (channels == 1u) ? 1u : 2u;
    uint32_t step = lpc_micro_sanitize_step(cdt, int_step);
    int lossy = (step >= 3u);
    lpc_micro_bw_t bw = { out + 8u, out_cap - 8u, 0u, 0u, 0u, 0 };
    lpc_micro_put_dtype(&bw, cdt, w, is_u);
    lpc_micro_bw_put16(&bw, ndim, 4u);
    lpc_micro_bw_put16(&bw, 0u, 2u); /* chunk_is_raw=0, has_ext=0 */
    lpc_micro_bw_put16(&bw, 0u, 2u); /* nodata_kind = None */
    if (lossy) {
        lpc_micro_bw_put16(&bw, 1u, 1u); /* lossy_enabled = 1 */
        lpc_micro_bw_put16(&bw, 0u, 3u); /* has_chunk_key = 0, valid_range = None, lossy_is_exact = 0 */
    } else {
        lpc_micro_bw_put16(&bw, 0u, 2u); /* lossy_enabled = 0, has_chunk_int_mult = 0 */
    }
    lpc_micro_put_usubexp(&bw, steps, 32u, 10u);
    if (ndim == 2u) lpc_micro_put_usubexp(&bw, channels, 32u, 10u);
    lpc_micro_bw_put16(&bw, 1u, 1u); /* single_tile = 1 (`sc_shape == shape`) */
    if (ndim == 2u) lpc_micro_bw_put16(&bw, 1u, 1u); /* is_canonical_plan = 1 */
    if (lossy) {
        lpc_micro_bw_put16(&bw, 0u, 3u); /* SPEC_TAG_INT_UNIFORM = 0 */
        lpc_micro_put_usubexp(&bw, ((step - 1u) >> 1) - 1u, 63u, 2u);
    }
    lpc_micro_bw_put16(&bw, 0u, 1u); /* cat_dict = None */
    size_t hdr_rem = 0u;
    if (lpc_micro_bw_align(&bw, &hdr_rem) != 0) return -2;
    return (int)(8u + hdr_rem);
}

/**
 * Encode a standalone single-subchunk LPCodecD chunk from LSB-packed bytes.
 */
static inline int lpc_micro_encode_chunk(
    const uint8_t *raw_le,
    lpc_micro_dtype_t dt,
    uint32_t steps,
    uint32_t channels,
    const lpc_micro_cfg_t *cfg,
    int32_t *scratch,
    uint8_t *out,
    size_t out_cap
) {
    lpc_micro_dtype_t cdt = 0u; uint32_t w = 0u; int is_u = 0;
    if (!raw_le || !out || !cfg || lpc_micro_canon_dtype(dt, &cdt, &w, &is_u) != 0) return -1;
    int hdr = lpc_micro_write_single_chunk_hdr(cdt, w, is_u, steps, channels, cfg->int_step, out, out_cap);
    if (hdr < 0) return hdr;
    int sc = lpc_micro_encode_subchunk_core(
        raw_le, NULL, cdt, w, is_u, steps, channels, cfg, scratch, out + hdr, out_cap - (size_t)hdr);
    if (sc < 0) return sc;
    if ((uint64_t)hdr + (uint64_t)sc > 0x7FFFFFFFULL) return -2;
    return hdr + sc;
}

/**
 * Encode a standalone single-subchunk LPCodecD chunk directly from unpacked `int32_t` ADC samples
 * (e.g., `LPC_MICRO_UINT_BITS(6)`, `LPC_MICRO_INT_BITS(6)`, `LPC_MICRO_UINT_BITS(12)`).
 */
static inline int lpc_micro_encode_chunk_i32(
    const int32_t *samples,
    lpc_micro_dtype_t dt,
    uint32_t steps,
    uint32_t channels,
    const lpc_micro_cfg_t *cfg,
    int32_t *scratch,
    uint8_t *out,
    size_t out_cap
) {
    lpc_micro_dtype_t cdt = 0u; uint32_t w = 0u; int is_u = 0;
    if (!samples || !out || !cfg || lpc_micro_canon_dtype(dt, &cdt, &w, &is_u) != 0) return -1;
    int hdr = lpc_micro_write_single_chunk_hdr(cdt, w, is_u, steps, channels, cfg->int_step, out, out_cap);
    if (hdr < 0) return hdr;
    int sc = lpc_micro_encode_subchunk_core(
        NULL, samples, cdt, w, is_u, steps, channels, cfg, scratch, out + hdr, out_cap - (size_t)hdr);
    if (sc < 0) return sc;
    if ((uint64_t)hdr + (uint64_t)sc > 0x7FFFFFFFULL) return -2;
    return hdr + sc;
}

#ifdef __cplusplus
}
#endif

#endif /* LPCODEC_MICRO_H */
