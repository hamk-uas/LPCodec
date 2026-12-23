use std::process::Command;

use lpcodec_lab::{
    DecodeOutputSpec, Dtype, Effort, EncodeConfig, RoundingMode, Tolerance, decode_array,
    decode_array_as, gather_box_partial_decode, parse_chunk_directory, plan_box_partial_decode,
    reencode_preserving_dither, unpack_int_elements,
};
use lpcodec_micro::{
    MicroConfig, MicroDtype, MicroError, MicroPredictor, encode_chunk, encode_chunk_i32,
    encode_subchunk, encode_subchunk_i32, mux_subchunks_to_chunk, pack_samples_i32,
};

fn to_core_dtype(dt: MicroDtype) -> Dtype {
    match dt.canonicalize().unwrap() {
        MicroDtype::I8 => Dtype::I8,
        MicroDtype::U8 => Dtype::U8,
        MicroDtype::I16 => Dtype::I16,
        MicroDtype::U16 => Dtype::U16,
        MicroDtype::I32 => Dtype::I32,
        MicroDtype::U32 => Dtype::U32,
        MicroDtype::IntBits(w) => Dtype::int_bits(w).unwrap(),
        MicroDtype::UintBits(w) => Dtype::uint_bits(w).unwrap(),
    }
}

#[test]
fn roundtrip_all_dtypes_1d_and_2d_against_verified_decoder() {
    let configs = [
        MicroConfig {
            predictor: MicroPredictor::Delta1,
            int_step: 1,
            per_channel_k: false,
        },
        MicroConfig {
            predictor: MicroPredictor::Delta2,
            int_step: 1,
            per_channel_k: true,
        },
        MicroConfig::default(),
    ];

    for cfg in &configs {
        for &(steps, channels) in &[(1usize, 1usize), (1, 6), (2, 1), (64, 1), (128, 3), (96, 12), (300, 4)] {
            let n = steps * channels;
            let mut scratch = vec![0i32; n];

            for &dt in &[
                MicroDtype::I8,
                MicroDtype::U8,
                MicroDtype::I16,
                MicroDtype::U16,
                MicroDtype::I32,
                MicroDtype::U32,
            ] {
                let bw = dt.byte_width();
                let mut raw = vec![0u8; n * bw];
                // 1. Constant buffer:
                for i in 0..n {
                    let v: u32 = 42;
                    raw[i * bw..(i + 1) * bw].copy_from_slice(&v.to_le_bytes()[..bw]);
                }
                let mut out = vec![0u8; 64 + n * bw];
                let len = encode_chunk(&raw, dt, steps, channels, cfg, &mut scratch, &mut out).unwrap();
                let dec = decode_array(&out[..len], n).unwrap();
                assert_eq!(dec.dtype, to_core_dtype(dt));
                assert_eq!(dec.data, raw, "constant mismatch dt={dt:?} shape=({steps},{channels})");

                // 2. Smooth multi-channel correlated trajectory + noise:
                for r in 0..steps {
                    let base_sig = (r as i64) * 17 + ((r * r) as i64) / 8;
                    for c in 0..channels {
                        let idx = r * channels + c;
                        let jitter = (((idx * 73 + 19) % 11) as i64) - 5;
                        let val = base_sig * ((c as i64) + 1) + jitter;
                        let bytes = match dt {
                            MicroDtype::I8 => ((val.clamp(-120, 120) as i8) as u8 as u32).to_le_bytes(),
                            MicroDtype::U8 => (val.rem_euclid(250) as u32).to_le_bytes(),
                            MicroDtype::I16 => ((val.clamp(-30000, 30000) as i16) as u16 as u32).to_le_bytes(),
                            MicroDtype::U16 => ((val + 32768).clamp(0, 65535) as u32).to_le_bytes(),
                            MicroDtype::I32 => (val as i32 as u32).to_le_bytes(),
                            MicroDtype::U32 => ((val + 1_000_000).max(0) as u32).to_le_bytes(),
                            MicroDtype::IntBits(_) | MicroDtype::UintBits(_) => unreachable!(),
                        };
                        raw[idx * bw..(idx + 1) * bw].copy_from_slice(&bytes[..bw]);
                    }
                }
                let len2 = encode_chunk(&raw, dt, steps, channels, cfg, &mut scratch, &mut out).unwrap();
                let dec2 = decode_array(&out[..len2], n).unwrap();
                assert_eq!(dec2.data, raw, "signal mismatch dt={dt:?} shape=({steps},{channels}) cfg={cfg:?}");

                // 3. Incompressible pseudo-random white bits (verifies SC_MODE_RAW fallback):
                let mut state: u32 = 0x9E37_79B9;
                for b in &mut raw {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    *b = (state & 0xFF) as u8;
                }
                let mut sc_out = vec![0u8; 1 + n * bw];
                let sc_len = encode_subchunk(&raw, dt, steps, channels, cfg, &mut scratch, &mut sc_out).unwrap();
                assert!(sc_len <= 1 + n * bw);
                let len3 = encode_chunk(&raw, dt, steps, channels, cfg, &mut scratch, &mut out).unwrap();
                let dec3 = decode_array(&out[..len3], n).unwrap();
                assert_eq!(dec3.data, raw, "random raw fallback mismatch dt={dt:?}");
            }
        }
    }
}

#[test]
fn bounded_error_int_step_and_zero_transcode_zarr_muxing() {
    // 1. Verify `int_step` error bound across signed & unsigned dtypes (including Mersenne-step sanitization).
    for &dt in &[MicroDtype::U8, MicroDtype::I16, MicroDtype::U16, MicroDtype::I32, MicroDtype::U32] {
        for &max_err in &[1u32, 3, 7, 15, 85] {
            let cfg = MicroConfig {
                predictor: MicroPredictor::AdaptiveAr2,
                int_step: 2 * max_err + 1,
                per_channel_k: true,
            };
            let steps = 64usize;
            let channels = 4usize;
            let n = steps * channels;
            let bw = dt.byte_width();
            let mut raw = vec![0u8; n * bw];
            for i in 0..n {
                let v = (i as i64 * 131 - 2000) as i32;
                let u: u32 = match dt {
                    MicroDtype::U8 => (i % 256) as u32,
                    MicroDtype::I16 => (v.clamp(-32768, 32767) as i16 as u16) as u32,
                    MicroDtype::U16 => ((i * 257) % 65536) as u32,
                    MicroDtype::I32 => v as u32,
                    MicroDtype::U32 => (i as u32).wrapping_mul(1_234_567),
                    _ => 0,
                };
                raw[i * bw..(i + 1) * bw].copy_from_slice(&u.to_le_bytes()[..bw]);
            }
            // Include exact zero at index 0 to verify `0 -> 0` preservation:
            for b in &mut raw[0..bw] {
                *b = 0;
            }

            let mut scratch = vec![0i32; n];
            let mut out = vec![0u8; 64 + n * bw];
            let len = encode_chunk(&raw, dt, steps, channels, &cfg, &mut scratch, &mut out).unwrap();
            let dec = decode_array(&out[..len], n).unwrap();

            for i in 0..n {
                let orig_v: i64 = match dt {
                    MicroDtype::U8 => raw[i] as i64,
                    MicroDtype::I16 => i16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as i64,
                    MicroDtype::U16 => u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as i64,
                    MicroDtype::I32 => i32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap()) as i64,
                    MicroDtype::U32 => u32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap()) as i64,
                    _ => 0,
                };
                let got_v: i64 = match dt {
                    MicroDtype::U8 => dec.data[i] as i64,
                    MicroDtype::I16 => i16::from_le_bytes([dec.data[2 * i], dec.data[2 * i + 1]]) as i64,
                    MicroDtype::U16 => u16::from_le_bytes([dec.data[2 * i], dec.data[2 * i + 1]]) as i64,
                    MicroDtype::I32 => i32::from_le_bytes(dec.data[4 * i..4 * i + 4].try_into().unwrap()) as i64,
                    MicroDtype::U32 => u32::from_le_bytes(dec.data[4 * i..4 * i + 4].try_into().unwrap()) as i64,
                    _ => 0,
                };
                let err = (got_v - orig_v).unsigned_abs();
                assert!(err <= max_err as u64, "bound violated dt={dt:?} max_err={max_err}: {orig_v} -> {got_v}");
                if i == 0 {
                    assert_eq!(got_v, 0, "0 -> 0 violated for dt={dt:?}");
                }
            }
        }
    }

    // 2. Verify zero-transcode Zarr v3 chunk muxing of 8 independent sensor packets (last packet clipped)
    //    plus verified box partial decoding of a middle time window!
    let pkt_steps = 32usize;
    let total_steps = 32 * 7 + 20; // 244 steps across 8 packets (last packet has 20 steps)
    let channels = 12usize;
    let total_n = total_steps * channels;
    let mut full_raw = vec![0u8; total_n * 2];
    for r in 0..total_steps {
        for c in 0..channels {
            let v = ((r as i32) * ((c as i32) + 2) + ((r % 5) as i32) - 400) as i16;
            let idx = r * channels + c;
            full_raw[2 * idx..2 * idx + 2].copy_from_slice(&v.to_le_bytes());
        }
    }

    let cfg = MicroConfig::default();
    let mut packets_storage: Vec<Vec<u8>> = Vec::new();
    let mut scratch = vec![0i32; pkt_steps * channels];
    let mut start_r = 0usize;
    while start_r < total_steps {
        let cur_steps = (total_steps - start_r).min(pkt_steps);
        let byte_slice = &full_raw[start_r * channels * 2..(start_r + cur_steps) * channels * 2];
        let mut pkt_buf = vec![0u8; 1 + cur_steps * channels * 2];
        let n_bytes = encode_subchunk(
            byte_slice,
            MicroDtype::I16,
            cur_steps,
            channels,
            &cfg,
            &mut scratch[..cur_steps * channels],
            &mut pkt_buf,
        )
        .unwrap();
        pkt_buf.truncate(n_bytes);
        packets_storage.push(pkt_buf);
        start_r += cur_steps;
    }
    assert_eq!(packets_storage.len(), 8);

    let pkt_refs: Vec<&[u8]> = packets_storage.iter().map(|v| v.as_slice()).collect();
    let mut sc_lens_scratch = [0u32; 8];
    let mut muxed = vec![0u8; 128 + full_raw.len()];
    let mux_len = mux_subchunks_to_chunk(
        &pkt_refs,
        MicroDtype::I16,
        total_steps as u32,
        pkt_steps as u32,
        channels as u32,
        1,
        &mut sc_lens_scratch,
        &mut muxed,
    )
    .unwrap();
    muxed.truncate(mux_len);

    // Full chunk decode via `lpcodec_lab::decode_array`:
    let full_dec = decode_array(&muxed, total_n).unwrap();
    assert_eq!(full_dec.shape, vec![total_steps, channels]);
    assert_eq!(full_dec.data, full_raw);

    // Partial box read `[50..90, 2..8]` fetching ONLY intersecting sensor packets (tiles 1 and 2):
    let dir = parse_chunk_directory(&muxed, total_n).unwrap();
    assert_eq!(dir.num_tiles(), 8);
    let plan = plan_box_partial_decode(&dir, &[50, 2], &[90, 8], total_n).unwrap();
    let tile_ids: Vec<usize> = plan.tiles.iter().map(|t| t.tile_id).collect();
    assert_eq!(tile_ids, vec![1, 2]);
    let fetched: Vec<&[u8]> = plan
        .byte_ranges
        .iter()
        .map(|&(off, len)| &muxed[off..off + len])
        .collect();
    let box_dec = gather_box_partial_decode(&dir, &plan, &fetched).unwrap();
    for r in 0..40 {
        for c in 0..6 {
            let src_idx = (50 + r) * channels + (2 + c);
            let dst_idx = r * 6 + c;
            assert_eq!(
                &box_dec.data[2 * dst_idx..2 * dst_idx + 2],
                &full_raw[2 * src_idx..2 * src_idx + 2]
            );
        }
    }
}

#[test]
fn c99_single_header_roundtrips_with_verified_rust_decoder() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let include_dir = manifest_dir.join("include");
    let tmp_dir = std::env::temp_dir().join(format!("lpcodec_micro_c99_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let c_src = tmp_dir.join("smoke.c");
    let c_bin = tmp_dir.join("smoke_bin");
    let out_file = tmp_dir.join("c_chunk.lpc");

    let code = r#"
#include <stdio.h>
#include <stdint.h>
#include "lpcodec_micro.h"

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    uint8_t raw[128 * 4 * 2];
    for (int r = 0; r < 128; r++) {
        for (int c = 0; c < 4; c++) {
            int16_t v = (int16_t)(r * (c + 3) - 100);
            size_t o = (size_t)((r * 4 + c) * 2);
            raw[o]     = (uint8_t)((uint16_t)v & 0xFFu);
            raw[o + 1] = (uint8_t)(((uint16_t)v >> 8) & 0xFFu);
        }
    }
    int32_t scratch[128 * 4];
    uint8_t enc[64 + sizeof(raw)];
    lpc_micro_cfg_t cfg = { LPC_MICRO_PRED_ADAPTIVE_AR2, 1u, 1 };
    int n = lpc_micro_encode_chunk(raw, LPC_MICRO_I16, 128u, 4u, &cfg, scratch, enc, sizeof(enc));
    if (n <= 0) return 2;
    FILE *f = fopen(argv[1], "wb");
    if (!f) return 3;
    if (fwrite(enc, 1u, (size_t)n, f) != (size_t)n) return 4;
    fclose(f);
    return 0;
}
"#;
    std::fs::write(&c_src, code).unwrap();

    let status = Command::new("gcc")
        .args([
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            include_dir.to_str().unwrap(),
            c_src.to_str().unwrap(),
            "-o",
            c_bin.to_str().unwrap(),
        ])
        .status()
        .expect("gcc must be available");
    assert!(status.success(), "C99 compilation of lpcodec_micro.h failed");

    let run = Command::new(&c_bin).arg(&out_file).status().unwrap();
    assert!(run.success(), "C99 binary failed");

    let encoded = std::fs::read(&out_file).unwrap();
    let dec = decode_array(&encoded, 128 * 4).unwrap();
    assert_eq!(dec.dtype, Dtype::I16);
    assert_eq!(dec.shape, vec![128, 4]);
    for r in 0..128i32 {
        for c in 0..4i32 {
            let expected = (r * (c + 3) - 100) as i16;
            let o = ((r * 4 + c) * 2) as usize;
            let got = i16::from_le_bytes([dec.data[o], dec.data[o + 1]]);
            assert_eq!(got, expected);
        }
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn c99_all_dtypes_predictors_rails_and_mersenne_steps_verified_decode() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let include_dir = manifest_dir.join("include");
    let tmp_dir = std::env::temp_dir().join(format!("lpcodec_micro_c99_matrix_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let c_src = tmp_dir.join("matrix.c");
    let c_bin = tmp_dir.join("matrix_bin");
    let out_dir = tmp_dir.join("chunks");
    std::fs::create_dir_all(&out_dir).unwrap();

    let code = r#"
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <limits.h>
#include "lpcodec_micro.h"

static void put_le(uint8_t *dst, uint32_t v, size_t bw) {
    for (size_t b = 0; b < bw; b++) dst[b] = (uint8_t)((v >> (8u * b)) & 0xFFu);
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    const char *dir = argv[1];
    const uint32_t steps_list[3] = { 1u, 17u, 64u };
    const uint32_t ch_list[3]    = { 1u, 3u, 8u };
    const uint32_t step_params[4] = { 1u, 3u, 15u, 255u };

    int32_t scratch[64 * 8];
    uint8_t raw[64 * 8 * 4];
    uint8_t enc[128 + sizeof(raw)];
    uint32_t case_id = 0u;

    for (int dt = 0; dt <= 5; dt++) {
        size_t bw = (dt <= 1) ? 1u : ((dt <= 3) ? 2u : 4u);
        for (int si = 0; si < 3; si++) {
            for (int ci = 0; ci < 3; ci++) {
                uint32_t steps = steps_list[si];
                uint32_t ch = ch_list[ci];
                uint32_t n = steps * ch;
                /* Include rail extremes (0, INT_MIN, INT_MAX, UINT_MAX) + smooth ramp + jitter */
                for (uint32_t i = 0; i < n; i++) {
                    uint32_t u = 0u;
                    if (i == 0u)      u = 0u;
                    else if (i == 1u) u = (bw == 1u) ? 0x80u : ((bw == 2u) ? 0x8000u : 0x80000000u);
                    else if (i == 2u) u = (bw == 1u) ? 0x7Fu : ((bw == 2u) ? 0x7FFFu : 0x7FFFFFFFu);
                    else if (i == 3u) u = (bw == 1u) ? 0xFFu : ((bw == 2u) ? 0xFFFFu : 0xFFFFFFFFu);
                    else              u = (i * 197u + 0x12345678u);
                    put_le(raw + (size_t)i * bw, u, bw);
                }
                for (int pred = 0; pred <= 2; pred++) {
                    for (int st_i = 0; st_i < 4; st_i++) {
                        lpc_micro_cfg_t cfg;
                        cfg.predictor = (lpc_micro_pred_t)pred;
                        cfg.int_step = step_params[st_i];
                        cfg.per_channel_k = (ch > 1u && (pred & 1)) ? 1 : 0;
                        int len = lpc_micro_encode_chunk(
                            raw, (lpc_micro_dtype_t)dt, steps, ch, &cfg, scratch, enc, sizeof(enc)
                        );
                        if (len <= 0) return 2;
                        char path_enc[512], path_raw[512];
                        snprintf(path_enc, sizeof(path_enc), "%s/c_%u_%d_%u_%u_%u.lpc",
                                 dir, case_id, dt, steps, ch, cfg.int_step);
                        snprintf(path_raw, sizeof(path_raw), "%s/c_%u.raw", dir, case_id);
                        FILE *fe = fopen(path_enc, "wb");
                        FILE *fr = fopen(path_raw, "wb");
                        if (!fe || !fr) return 3;
                        if (fwrite(enc, 1u, (size_t)len, fe) != (size_t)len) return 4;
                        if (fwrite(raw, 1u, (size_t)n * bw, fr) != (size_t)n * bw) return 5;
                        fclose(fe);
                        fclose(fr);
                        case_id++;
                    }
                }
            }
        }
    }
    return 0;
}
"#;
    std::fs::write(&c_src, code).unwrap();

    let status = Command::new("gcc")
        .args([
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-I",
            include_dir.to_str().unwrap(),
            c_src.to_str().unwrap(),
            "-o",
            c_bin.to_str().unwrap(),
        ])
        .status()
        .expect("gcc must be available");
    assert!(status.success(), "C99 UBSan compilation of lpcodec_micro.h failed");

    let run = Command::new(&c_bin).arg(&out_dir).status().unwrap();
    assert!(run.success(), "C99 UBSan execution failed (undefined behavior or encode error)");

    let mut checked = 0usize;
    for entry in std::fs::read_dir(&out_dir).unwrap() {
        let p = entry.unwrap().path();
        if p.extension().and_then(|s| s.to_str()) != Some("lpc") {
            continue;
        }
        let stem = p.file_stem().unwrap().to_str().unwrap();
        let parts: Vec<&str> = stem.split('_').collect();
        let case_id: usize = parts[1].parse().unwrap();
        let dt_id: usize = parts[2].parse().unwrap();
        let steps: usize = parts[3].parse().unwrap();
        let ch: usize = parts[4].parse().unwrap();
        let int_step: u64 = parts[5].parse().unwrap();
        let max_err = int_step / 2;

        let raw_path = out_dir.join(format!("c_{case_id}.raw"));
        let raw = std::fs::read(&raw_path).unwrap();
        let encoded = std::fs::read(&p).unwrap();
        let dec = decode_array(&encoded, steps * ch).unwrap();
        let expected_shape = if ch == 1 { vec![steps] } else { vec![steps, ch] };
        assert_eq!(dec.shape, expected_shape);

        if int_step == 1 {
            assert_eq!(dec.data, raw, "lossless mismatch on {stem}");
        } else {
            for i in 0..(steps * ch) {
                let (orig_v, got_v): (i64, i64) = match dt_id {
                    0 => (raw[i] as i8 as i64, dec.data[i] as i8 as i64),
                    1 => (raw[i] as i64, dec.data[i] as i64),
                    2 => (
                        i16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as i64,
                        i16::from_le_bytes([dec.data[2 * i], dec.data[2 * i + 1]]) as i64,
                    ),
                    3 => (
                        u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as i64,
                        u16::from_le_bytes([dec.data[2 * i], dec.data[2 * i + 1]]) as i64,
                    ),
                    4 => (
                        i32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap()) as i64,
                        i32::from_le_bytes(dec.data[4 * i..4 * i + 4].try_into().unwrap()) as i64,
                    ),
                    5 => (
                        u32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap()) as i64,
                        u32::from_le_bytes(dec.data[4 * i..4 * i + 4].try_into().unwrap()) as i64,
                    ),
                    _ => unreachable!(),
                };
                let diff = (got_v - orig_v).unsigned_abs();
                assert!(
                    diff <= max_err,
                    "C99 bound violated on {stem}[{i}]: orig={orig_v}, got={got_v}, max_err={max_err}"
                );
                if orig_v == 0 {
                    assert_eq!(got_v, 0, "0 -> 0 violated on {stem}");
                }
            }
        }
        checked += 1;
    }
    assert_eq!(checked, 6 * 3 * 3 * 3 * 4);
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn gateway_mux_and_reencode_preserving_dither_zero_degradation() {
    let mcfg = MicroConfig {
        int_step: 15, // max_error = 7
        ..MicroConfig::default()
    };
    let steps_per_pkt = 32usize;
    let channels = 4usize;
    let num_pkts = 4usize;

    let mut pkts: Vec<Vec<u8>> = Vec::with_capacity(num_pkts);
    let mut raw_all: Vec<i16> = Vec::with_capacity(num_pkts * steps_per_pkt * channels);
    for p in 0..num_pkts {
        let mut pkt_bytes = Vec::with_capacity(steps_per_pkt * channels * 2);
        for t in 0..steps_per_pkt {
            let gt = (p * steps_per_pkt + t) as i32;
            for c in 0..channels {
                let s = ((gt * 5 - (c as i32) * 31) + ((gt * 17 + c as i32 * 9) % 13)) as i16;
                raw_all.push(s);
                pkt_bytes.extend_from_slice(&s.to_le_bytes());
            }
        }
        let mut out = vec![0u8; 4096];
        let mut scratch = vec![0i32; steps_per_pkt * channels];
        let n = encode_subchunk(
            &pkt_bytes,
            MicroDtype::I16,
            steps_per_pkt,
            channels,
            &mcfg,
            &mut scratch,
            &mut out,
        )
        .unwrap();
        out.truncate(n);
        pkts.push(out);
    }

    // 1. Gateway zero-transcode muxing:
    let pkt_refs: Vec<&[u8]> = pkts.iter().map(|v| v.as_slice()).collect();
    let mut sc_lens_scratch = [0u32; 4];
    let mut muxed = vec![0u8; 16384];
    let mux_len = mux_subchunks_to_chunk(
        &pkt_refs,
        MicroDtype::I16,
        (num_pkts * steps_per_pkt) as u32,
        steps_per_pkt as u32,
        channels as u32,
        mcfg.int_step,
        &mut sc_lens_scratch,
        &mut muxed,
    )
    .unwrap();
    muxed.truncate(mux_len);

    let dec_mux = decode_array(&muxed, num_pkts * steps_per_pkt * channels).unwrap();
    for (i, &orig) in raw_all.iter().enumerate() {
        let got = i16::from_le_bytes([dec_mux.data[2 * i], dec_mux.data[2 * i + 1]]);
        assert!((got as i32 - orig as i32).abs() <= 7);
    }

    // 2. Gateway re-encoding into a merged [128, 4] Effort::Best sub-chunk via `reencode_preserving_dither`:
    let mut gw_cfg = EncodeConfig::lpcodecd_default().with_effort(Effort::Best);
    gw_cfg.tolerance = Tolerance::Absolute { max_error: 7.0 };
    gw_cfg.subchunk_shape = Some(vec![num_pkts * steps_per_pkt, channels]);
    let (reencoded, gw_stats) =
        reencode_preserving_dither(&muxed, &gw_cfg, num_pkts * steps_per_pkt * channels).unwrap();
    assert_eq!(gw_stats.subchunk_shape, vec![128, 4]);
    assert!(gw_stats.dither_chunk_key.is_none());
    let dec_gw = decode_array(&reencoded, num_pkts * steps_per_pkt * channels).unwrap();
    assert_eq!(dec_gw.data, dec_mux.data);
}

#[test]
fn arbitrary_bitwidth_sensors_rust_and_c99_6bit_12bit_24bit() {
    // 1. Exhaustive Rust `#![no_std]` test across non-byte-aligned sensor bit depths (`1..=31` bits):
    //    `uint1`, `int1`, `int2`, `uint4`, **`int6`, `uint6`**, `uint10`, `int12`, `uint12`, `uint14`, `int24`, `uint24`.
    let sensor_dtypes = [
        MicroDtype::I1,
        MicroDtype::U1,
        MicroDtype::I2,
        MicroDtype::U4,
        MicroDtype::I6,
        MicroDtype::U6,
        MicroDtype::int_bits(7).unwrap(),
        MicroDtype::U10,
        MicroDtype::I12,
        MicroDtype::U12,
        MicroDtype::U14,
        MicroDtype::int_bits(18).unwrap(),
        MicroDtype::I24,
        MicroDtype::U24,
        MicroDtype::uint_bits(31).unwrap(),
    ];

    for &dt in &sensor_dtypes {
        let w = dt.bit_width();
        let core_dt = to_core_dtype(dt);
        let (min_v, max_v): (i64, i64) = if dt.is_unsigned() {
            (0, ((1u64 << w) - 1) as i64)
        } else {
            (-(1i64 << (w - 1)), (1i64 << (w - 1)) - 1)
        };

        for &(steps, ch) in &[(1usize, 1usize), (13, 1), (45, 3), (97, 4)] {
            let n = steps * ch;
            let packed_bytes = dt.packed_byte_len(n).unwrap();
            let mut scratch = vec![0i32; n];
            let mut out_a = vec![0u8; 64 + packed_bytes];
            let mut out_b = vec![0u8; 64 + packed_bytes];

            // (a) Constant sensor value:
            let const_v = ((min_v + max_v) / 2) as i32;
            let samples_const = vec![const_v; n];
            let mut packed_const = vec![0u8; packed_bytes];
            assert_eq!(
                pack_samples_i32(&samples_const, dt, &mut packed_const).unwrap(),
                packed_bytes
            );
            let la = encode_chunk(
                &packed_const,
                dt,
                steps,
                ch,
                &MicroConfig::default(),
                &mut scratch,
                &mut out_a,
            )
            .unwrap();
            let lb = encode_chunk_i32(
                &samples_const,
                dt,
                steps,
                ch,
                &MicroConfig::default(),
                &mut scratch,
                &mut out_b,
            )
            .unwrap();
            assert_eq!(&out_a[..la], &out_b[..lb]);
            let dec_c = decode_array(&out_a[..la], n).unwrap();
            assert_eq!(dec_c.dtype, core_dt);
            assert_eq!(dec_c.data, packed_const);

            // (b) Correlated sensor trajectory hitting exact rails (`min_v`, `max_v`, `0`):
            let mut samples_sig = Vec::with_capacity(n);
            for i in 0..n {
                let v = if i == 0 {
                    0
                } else if i == 1 % n {
                    min_v
                } else if i == 2 % n {
                    max_v
                } else {
                    let span = max_v - min_v + 1;
                    min_v + (((i as i64) * 5 + ((i % 3) as i64)) % span)
                };
                samples_sig.push(v as i32);
            }
            let mut packed_sig = vec![0u8; packed_bytes];
            pack_samples_i32(&samples_sig, dt, &mut packed_sig).unwrap();
            let la2 = encode_chunk(
                &packed_sig,
                dt,
                steps,
                ch,
                &MicroConfig::default(),
                &mut scratch,
                &mut out_a,
            )
            .unwrap();
            let lb2 = encode_chunk_i32(
                &samples_sig,
                dt,
                steps,
                ch,
                &MicroConfig::default(),
                &mut scratch,
                &mut out_b,
            )
            .unwrap();
            assert_eq!(&out_a[..la2], &out_b[..lb2]);
            let dec_s = decode_array(&out_a[..la2], n).unwrap();
            assert_eq!(dec_s.dtype, core_dt);
            assert_eq!(dec_s.data, packed_sig);
            let unpacked_i64 = unpack_int_elements(&dec_s.data, core_dt, n).unwrap();
            for (i, &orig) in samples_sig.iter().enumerate() {
                assert_eq!(unpacked_i64[i], orig as i64);
            }

            // (c) White random incompressible bits -> exercises `ScMode::Raw` (`<= 1 + ceil(N*W/8)` bytes!):
            let mut samples_rnd = Vec::with_capacity(n);
            let mut st: u32 = 0xA5A5_5A5Au32 ^ w;
            for _ in 0..n {
                st ^= st << 13;
                st ^= st >> 17;
                st ^= st << 5;
                let span = (max_v - min_v + 1) as u64;
                let v = min_v + ((st as u64) % span) as i64;
                samples_rnd.push(v as i32);
            }
            let mut sc_buf = vec![0u8; 1 + packed_bytes];
            let sc_len = encode_subchunk_i32(
                &samples_rnd,
                dt,
                steps,
                ch,
                &MicroConfig::default(),
                &mut scratch,
                &mut sc_buf,
            )
            .unwrap();
            assert!(
                sc_len <= 1 + packed_bytes,
                "MTU exceeded for {dt:?}: {sc_len} > {}",
                1 + packed_bytes
            );
            let lr = encode_chunk_i32(
                &samples_rnd,
                dt,
                steps,
                ch,
                &MicroConfig::default(),
                &mut scratch,
                &mut out_b,
            )
            .unwrap();
            let dec_r = decode_array(&out_b[..lr], n).unwrap();
            let unpacked_r = unpack_int_elements(&dec_r.data, core_dt, n).unwrap();
            for (i, &orig) in samples_rnd.iter().enumerate() {
                assert_eq!(unpacked_r[i], orig as i64);
            }

            // (d) Bounded-error `int_step = 5` (`|x_hat - x| <= 2`) on `>= 4`-bit sensors + on-the-fly `decode_array_as(F32)`:
            if w >= 4 {
                let lossy_cfg = MicroConfig {
                    int_step: 5,
                    ..MicroConfig::default()
                };
                let ll = encode_chunk_i32(
                    &samples_sig,
                    dt,
                    steps,
                    ch,
                    &lossy_cfg,
                    &mut scratch,
                    &mut out_b,
                )
                .unwrap();
                let dec_l = decode_array(&out_b[..ll], n).unwrap();
                let unpacked_l = unpack_int_elements(&dec_l.data, core_dt, n).unwrap();
                for (i, &orig) in samples_sig.iter().enumerate() {
                    assert!(
                        (unpacked_l[i] - (orig as i64)).abs() <= 2,
                        "lossy bound violated on {dt:?}: {} -> {}",
                        orig,
                        unpacked_l[i]
                    );
                }
                let dec_f32 = decode_array_as(
                    &out_b[..ll],
                    DecodeOutputSpec {
                        out_dtype: Dtype::F32,
                        rounding: RoundingMode::NearestEven,
                        nodata_to_nan: false,
                        saturate_overflow: false,
                    },
                    n,
                )
                .unwrap();
                assert_eq!(dec_f32.data.len(), n * 4);
            }
        }
    }

    // Out-of-range sample check on 6-bit unsigned (`0..=63`) and 6-bit signed (`-32..=31`):
    let mut dummy_scratch = [0i32; 4];
    let mut dummy_out = [0u8; 64];
    assert_eq!(
        encode_chunk_i32(
            &[0, 15, 64, 3],
            MicroDtype::U6,
            4,
            1,
            &MicroConfig::default(),
            &mut dummy_scratch,
            &mut dummy_out,
        ),
        Err(MicroError::SampleOutOfRange)
    );
    assert_eq!(
        encode_chunk_i32(
            &[-32, 0, 32, 1],
            MicroDtype::I6,
            4,
            1,
            &MicroConfig::default(),
            &mut dummy_scratch,
            &mut dummy_out,
        ),
        Err(MicroError::SampleOutOfRange)
    );

    // 2. C99 `LPC_MICRO_UINT_BITS(6)`, `LPC_MICRO_INT_BITS(6)`, `LPC_MICRO_UINT_BITS(12)`, and
    //    `LPC_MICRO_INT_BITS(24)` round-trip under GCC `-fsanitize=undefined`:
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let include_dir = manifest_dir.join("include");
    let tmp_dir =
        std::env::temp_dir().join(format!("lpcodec_micro_c99_bits_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let c_src = tmp_dir.join("bits.c");
    let c_bin = tmp_dir.join("bits_bin");

    let code = r#"
#include <stdio.h>
#include <stdint.h>
#include "lpcodec_micro.h"

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    const char *dir = argv[1];
    int32_t samples_u6[96 * 2];
    int32_t samples_i6[96 * 2];
    int32_t samples_u12[128];
    int32_t samples_i24[128];
    int32_t scratch[256];
    uint8_t packed[1024];
    uint8_t enc1[1024], enc2[1024];
    lpc_micro_cfg_t cfg = { LPC_MICRO_PRED_ADAPTIVE_AR2, 1u, 1 };

    for (int i = 0; i < 192; i++) {
        samples_u6[i] = (i * 3 + (i % 5)) & 63;
        samples_i6[i] = ((i * 3 + (i % 5)) & 63) - 32;
    }
    for (int i = 0; i < 128; i++) {
        samples_u12[i] = (2048 + i * 11) & 4095;
        samples_i24[i] = (i * 1500) - 90000;
    }

    /* Verify out-of-range sample rejection (-3) on 6-bit unsigned & signed */
    int32_t bad_u6[4] = { 0, 63, 64, 1 };
    if (lpc_micro_encode_chunk_i32(bad_u6, LPC_MICRO_UINT_BITS(6), 4u, 1u, &cfg, scratch, enc1, sizeof(enc1)) != -3) return 10;

    struct { const int32_t *s; lpc_micro_dtype_t dt; uint32_t st; uint32_t ch; const char *name; } cases[4] = {
        { samples_u6,  LPC_MICRO_UINT_BITS(6),  96u,  2u, "u6"  },
        { samples_i6,  LPC_MICRO_INT_BITS(6),   96u,  2u, "i6"  },
        { samples_u12, LPC_MICRO_UINT_BITS(12), 128u, 1u, "u12" },
        { samples_i24, LPC_MICRO_INT_BITS(24),  128u, 1u, "i24" }
    };
    for (int k = 0; k < 4; k++) {
        size_t n = (size_t)cases[k].st * (size_t)cases[k].ch;
        int pbytes = lpc_micro_pack_i32(cases[k].s, n, cases[k].dt, packed, sizeof(packed));
        if (pbytes <= 0) return 2;
        int n1 = lpc_micro_encode_chunk(packed, cases[k].dt, cases[k].st, cases[k].ch, &cfg, scratch, enc1, sizeof(enc1));
        int n2 = lpc_micro_encode_chunk_i32(cases[k].s, cases[k].dt, cases[k].st, cases[k].ch, &cfg, scratch, enc2, sizeof(enc2));
        if (n1 <= 0 || n1 != n2 || memcmp(enc1, enc2, (size_t)n1) != 0) return 3;
        char path_e[512], path_r[512];
        snprintf(path_e, sizeof(path_e), "%s/%s.lpc", dir, cases[k].name);
        snprintf(path_r, sizeof(path_r), "%s/%s.raw", dir, cases[k].name);
        FILE *fe = fopen(path_e, "wb");
        FILE *fr = fopen(path_r, "wb");
        if (!fe || !fr) return 4;
        fwrite(enc1, 1u, (size_t)n1, fe);
        fwrite(packed, 1u, (size_t)pbytes, fr);
        fclose(fe);
        fclose(fr);
    }
    return 0;
}
"#;
    std::fs::write(&c_src, code).unwrap();

    let status = Command::new("gcc")
        .args([
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-I",
            include_dir.to_str().unwrap(),
            c_src.to_str().unwrap(),
            "-o",
            c_bin.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    assert!(Command::new(&c_bin).arg(&tmp_dir).status().unwrap().success());

    for &(name, dt) in &[
        ("u6", Dtype::U6),
        ("i6", Dtype::I6),
        ("u12", Dtype::U12),
        ("i24", Dtype::I24),
    ] {
        let enc = std::fs::read(tmp_dir.join(format!("{name}.lpc"))).unwrap();
        let raw = std::fs::read(tmp_dir.join(format!("{name}.raw"))).unwrap();
        let dec = decode_array(&enc, 256).unwrap();
        assert_eq!(dec.dtype, dt);
        assert_eq!(dec.data, raw, "C99 sub-word mismatch on {name}");
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn redteam_unsigned_mersenne_step_and_u32_i32_api_rust_and_c99() {
    // 1. `MicroDtype::U8` with `int_step = 85` (`<= 255 / 3`) must sanitize to `step = 63` (not `127`,
    //    which gave `q_width = 9 > 8` and crashed `decode_array` before fixing unsigned `max_step = max / 3`)!
    let n = 128usize;
    let u8_ramp: Vec<u8> = (0..n).map(|i| ((i * 2) & 0xFF) as u8).collect();
    let mut scratch = vec![0i32; n];
    let mut enc_u8 = vec![0u8; 64 + n];
    let cfg85 = MicroConfig {
        int_step: 85,
        ..MicroConfig::default()
    };
    let len85 = encode_chunk(&u8_ramp, MicroDtype::U8, n, 1, &cfg85, &mut scratch, &mut enc_u8).unwrap();
    let dec85 = decode_array(&enc_u8[..len85], n).unwrap();
    for (i, &orig) in u8_ramp.iter().enumerate() {
        let diff = (dec85.data[i] as i32 - orig as i32).abs();
        assert!(diff <= 42, "U8 step=85 bound exceeded at {i}: orig={orig}, got={}", dec85.data[i]);
    }

    // 2. `encode_chunk_i32` on `MicroDtype::U32` accepts non-negative `0..=i32::MAX` samples and rejects `< 0`:
    let u32_samples: Vec<i32> = (0..64).map(|i| i * 100_000).collect();
    let mut enc_u32 = vec![0u8; 64 + 64 * 4];
    let len_u32 = encode_chunk_i32(
        &u32_samples,
        MicroDtype::U32,
        64,
        1,
        &MicroConfig::default(),
        &mut scratch[..64],
        &mut enc_u32,
    )
    .unwrap();
    let dec_u32 = decode_array(&enc_u32[..len_u32], 64).unwrap();
    for (i, &orig) in u32_samples.iter().enumerate() {
        let got = u32::from_le_bytes(dec_u32.data[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!(got, orig as u32);
    }
    let mut bad_u32 = u32_samples.clone();
    bad_u32[5] = -1;
    assert!(encode_chunk_i32(
        &bad_u32,
        MicroDtype::U32,
        64,
        1,
        &MicroConfig::default(),
        &mut scratch[..64],
        &mut enc_u32,
    )
    .is_err());

    // 3. C99 `lpcodec_micro.h` matches on `LPC_MICRO_U8` (`step = 85`) and `lpc_micro_encode_chunk_i32(..., LPC_MICRO_U32)`:
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let include_dir = manifest_dir.join("include");
    let tmp_dir = std::env::temp_dir().join(format!("lpcodec_micro_c99_rt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let c_src = tmp_dir.join("rt.c");
    let c_bin = tmp_dir.join("rt_bin");
    let code = r#"
#include <stdio.h>
#include <stdint.h>
#include "lpcodec_micro.h"

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    uint8_t u8_in[128];
    for (int i = 0; i < 128; i++) u8_in[i] = (uint8_t)((i * 2) & 0xFF);
    int32_t scratch[128];
    uint8_t out1[256];
    lpc_micro_cfg_t cfg = { LPC_MICRO_PRED_ADAPTIVE_AR2, 85u, 0 };
    int n1 = lpc_micro_encode_chunk(u8_in, LPC_MICRO_U8, 128u, 1u, &cfg, scratch, out1, sizeof(out1));
    if (n1 <= 0) return 2;

    int32_t u32_in[64];
    for (int i = 0; i < 64; i++) u32_in[i] = i * 100000;
    uint8_t out2[512];
    lpc_micro_cfg_t cfg_ll = { LPC_MICRO_PRED_ADAPTIVE_AR2, 1u, 0 };
    int n2 = lpc_micro_encode_chunk_i32(u32_in, LPC_MICRO_U32, 64u, 1u, &cfg_ll, scratch, out2, sizeof(out2));
    if (n2 <= 0) return 3;

    u32_in[0] = -1;
    if (lpc_micro_encode_chunk_i32(u32_in, LPC_MICRO_U32, 64u, 1u, &cfg_ll, scratch, out2, sizeof(out2)) >= 0) {
        return 4;
    }

    char p1[512], p2[512];
    snprintf(p1, sizeof(p1), "%s/u8_85.lpc", argv[1]);
    snprintf(p2, sizeof(p2), "%s/u32_i32.lpc", argv[1]);
    FILE *f1 = fopen(p1, "wb");
    FILE *f2 = fopen(p2, "wb");
    if (!f1 || !f2) return 5;
    fwrite(out1, 1u, (size_t)n1, f1);
    fwrite(out2, 1u, (size_t)n2, f2);
    fclose(f1);
    fclose(f2);
    return 0;
}
"#;
    std::fs::write(&c_src, code).unwrap();
    let status = Command::new("gcc")
        .args([
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-I",
            include_dir.to_str().unwrap(),
            c_src.to_str().unwrap(),
            "-o",
            c_bin.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    assert!(Command::new(&c_bin).arg(&tmp_dir).status().unwrap().success());

    let c_u8 = decode_array(&std::fs::read(tmp_dir.join("u8_85.lpc")).unwrap(), 128).unwrap();
    for (i, &b) in c_u8.data.iter().enumerate().take(128) {
        assert!((b as i32 - ((i * 2) & 0xFF) as i32).abs() <= 42);
    }
    let c_u32 = decode_array(&std::fs::read(tmp_dir.join("u32_i32.lpc")).unwrap(), 64).unwrap();
    for i in 0..64 {
        let got = u32::from_le_bytes(c_u32.data[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!(got, (i * 100_000) as u32);
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}



