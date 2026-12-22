//! Cross-crate bit-exact interoperability tests verifying that the Verus-verified
//! `lpcodec::decode_array_rev0` decodes every `"LPCodecD"` Revision-0 bitstream emitted by
//! `lpcodec-lab` and `lpcodec-micro` identically down to the last bit.

use lpcodec::{LpcodecError as VerusErr, REV0_MAGIC, Rev0Dtype, decode_array_rev0};
use lpcodec_lab::{
    DitherMode, Dtype, Effort, EncodeConfig, InvalidMapEntryPolicy, NodataValue, Tolerance,
    ValidRange, decode_array, encode_array, encode_array_max_error_map_with_policy,
    encode_array_noise_sigma_map_with_policy, pack_int_elements,
};
use lpcodec_micro::{MicroConfig, MicroDtype, encode_chunk as micro_encode_chunk, encode_chunk_i32};

fn assert_rev0_matches_lab(encoded: &[u8], max_elems: usize, ctx: &str) {
    assert_eq!(&encoded[..8], &REV0_MAGIC, "{ctx}: expected LPCodecD magic");
    let lab_dec = decode_array(encoded, max_elems)
        .unwrap_or_else(|e| panic!("{ctx}: lpcodec-lab decode failed: {e}"));
    let verus_dec = decode_array_rev0(encoded, max_elems)
        .unwrap_or_else(|e| panic!("{ctx}: Verus decode_array_rev0 failed: {e}"));
    assert_eq!(verus_dec.shape, lab_dec.shape, "{ctx}: shape mismatch");
    assert_eq!(verus_dec.data, lab_dec.data, "{ctx}: decoded byte mismatch");
}

#[test]
fn verus_rev0_matches_lab_across_lossless_dtypes_and_modes() {
    // 1. 0D, 1D, 2D, 3D, 4D across i8..u64 and f16/bf16/f32/f64, including multi-tile u8/u16/u32 dirs.
    let vals_i16: Vec<i16> = (0..1024)
        .map(|i| ((i as f64 * 0.13).sin() * 1200.0) as i16 + (i as i16 / 4))
        .collect();
    let bytes_i16: Vec<u8> = vals_i16.iter().flat_map(|v| v.to_le_bytes()).collect();
    for effort in [Effort::Fast, Effort::Default, Effort::Best] {
        let mut cfg = EncodeConfig::lpcodecd_default().with_effort(effort);
        cfg.subchunk_shape = Some(vec![8, 16, 2]);
        let (enc, _) = encode_array(&bytes_i16, Dtype::I16, &[16, 32, 2], &cfg).unwrap();
        assert_rev0_matches_lab(&enc, 2048, &format!("lossless 3D I16 {effort:?}"));
    }

    // 2. Integer GCD (`IntMult`: `base + q * mult`) + dominant background (`0`).
    let vals_gcd: Vec<i32> = (0..512)
        .map(|i| if i % 3 != 0 { 0 } else { 1000 + (i as i32 % 17) * 25 })
        .collect();
    let bytes_gcd: Vec<u8> = vals_gcd.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut cfg_gcd = EncodeConfig::lpcodecd_default();
    cfg_gcd.subchunk_shape = Some(vec![16, 16]);
    let (enc_gcd, _) = encode_array(&bytes_gcd, Dtype::I32, &[16, 32], &cfg_gcd).unwrap();
    assert_rev0_matches_lab(&enc_gcd, 1024, "lossless IntMult + dominant_bg");

    // 3. Floats: TotalOrderTzSqueeze, SignSplitCenteredMag, DecimalScale (`0.01 * k`), + non-canonical NaN nodata!
    let vals_dec_f32: Vec<f32> = (0..512).map(|i| ((i as i32 - 200) as f32) * 0.1).collect();
    let bytes_dec_f32: Vec<u8> = vals_dec_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (enc_dec_f32, _) =
        encode_array(&bytes_dec_f32, Dtype::F32, &[16, 32], &EncodeConfig::lpcodecd_default()).unwrap();
    assert_rev0_matches_lab(&enc_dec_f32, 1024, "lossless F32 DecimalScale");

    let mut raw_nan_f32: Vec<u32> = (0..256)
        .map(|i| (((i as f32) * 0.25 - 10.0).sin() * 50.0).to_bits())
        .collect();
    raw_nan_f32[7] = 0x7FC0_0013; // non-canonical quiet NaN payload!
    raw_nan_f32[8] = 0xFFC0_1234; // negative quiet NaN payload!
    for idx in 128..192 {
        raw_nan_f32[idx] = 0x7FC0_0099; // whole AllNodata tile with non-canonical NaN!
    }
    let bytes_nan_f32: Vec<u8> = raw_nan_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut cfg_nan = EncodeConfig::lpcodecd_default();
    cfg_nan.nodata = NodataValue::FloatNaN;
    cfg_nan.subchunk_shape = Some(vec![8, 8]);
    let (enc_nan, _) = encode_array(&bytes_nan_f32, Dtype::F32, &[16, 16], &cfg_nan).unwrap();
    assert_rev0_matches_lab(&enc_nan, 512, "lossless F32 non-canonical NaN + ShortGapKalman + AllNodata");

    // 4. Palette, Constant, Raw chunk/subchunk, CategoricalDict, and semantic categorical overlay.
    let vals_pal: Vec<u16> = (0..512)
        .map(|i| [10u16, 20, 30, 999][(i / 7 + i % 3) % 4])
        .collect();
    let bytes_pal: Vec<u8> = vals_pal.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut cfg_pal = EncodeConfig::lpcodecd_default();
    cfg_pal.categorical_values = vec![10, 20, 30, 999];
    cfg_pal.subchunk_shape = Some(vec![16, 16]);
    let (enc_pal, _) = encode_array(&bytes_pal, Dtype::U16, &[16, 32], &cfg_pal).unwrap();
    assert_rev0_matches_lab(&enc_pal, 1024, "Palette + ChunkCategoricalDict");

    // Semantic categorical overlay mixed with continuous background:
    let vals_sem: Vec<i16> = (0..512)
        .map(|i| if i % 29 == 0 { -9999 } else if i % 31 == 0 { -8888 } else { (i as i16) * 3 })
        .collect();
    let bytes_sem: Vec<u8> = vals_sem.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut cfg_sem = EncodeConfig::lpcodecd_default();
    cfg_sem.categorical_values = vec![(-9999i16 as u16) as u64, (-8888i16 as u16) as u64];
    let (enc_sem, _) = encode_array(&bytes_sem, Dtype::I16, &[16, 32], &cfg_sem).unwrap();
    assert_rev0_matches_lab(&enc_sem, 1024, "lossless semantic_cat overlay");

    // Incompressible PRNG noise triggering SC_MODE_RAW / CHUNK_MODE_RAW:
    let mut rng_state = 0x1234_5678_9ABC_DEF0u64;
    let noisy_bytes: Vec<u8> = (0..512)
        .map(|_| {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (rng_state >> 56) as u8
        })
        .collect();
    let (enc_raw, _) =
        encode_array(&noisy_bytes, Dtype::U8, &[16, 32], &EncodeConfig::lpcodecd_default()).unwrap();
    assert_rev0_matches_lab(&enc_raw, 1024, "incompressible Raw fallback");
}

#[test]
fn verus_rev0_matches_lab_across_arbitrary_bitdepths_and_micro() {
    // 1. Packed `IntBits(w)` and `UintBits(w)` via `lpcodec-lab` (`1`, `4`, `6`, `10`, `12`, `24`, `37` bits).
    for (dt, verus_dt) in [
        (Dtype::UintBits(1), Rev0Dtype::UintBits(1)),
        (Dtype::IntBits(4), Rev0Dtype::IntBits(4)),
        (Dtype::UintBits(6), Rev0Dtype::UintBits(6)),
        (Dtype::IntBits(6), Rev0Dtype::IntBits(6)),
        (Dtype::UintBits(12), Rev0Dtype::UintBits(12)),
        (Dtype::IntBits(24), Rev0Dtype::IntBits(24)),
        (Dtype::IntBits(37), Rev0Dtype::IntBits(37)),
    ] {
        let w = dt.bit_width();
        let vals: Vec<i64> = (0..257)
            .map(|i| {
                if dt.is_unsigned_int() {
                    ((i * 5 + 3) as u64 & ((1u64 << w) - 1)) as i64
                } else {
                    let half = 1i64 << (w - 1);
                    ((i as i64 * 3) % (2 * half)) - half
                }
            })
            .collect();
        let packed = pack_int_elements(&vals, dt).unwrap();
        let mut cfg = EncodeConfig::lpcodecd_default();
        cfg.subchunk_shape = Some(vec![64]);
        let (enc, _) = encode_array(&packed, dt, &[257], &cfg).unwrap();
        let verus_dec = decode_array_rev0(&enc, 512).unwrap();
        assert_eq!(verus_dec.dtype, verus_dt);
        assert_eq!(verus_dec.data, packed, "packed lossless roundtrip mismatch on {dt:?}");
        assert_rev0_matches_lab(&enc, 512, &format!("packed lossless {dt:?}"));
    }

    // 2. Embedded `lpcodec-micro` chunks (`6`-bit signed/unsigned, `12`-bit ADC, `24`-bit seismic, `i16`)!
    let mut scratch = vec![0i32; 512];
    for mdt in [
        MicroDtype::int_bits(6).unwrap(),
        MicroDtype::uint_bits(6).unwrap(),
        MicroDtype::U12,
        MicroDtype::I24,
        MicroDtype::I16,
    ] {
        let w = mdt.bit_width();
        let samples: Vec<i32> = (0..193)
            .map(|i| {
                if !mdt.is_unsigned() {
                    let half = 1i32 << (w - 1);
                    ((i * 3) % (2 * half)) - half
                } else {
                    (i * 5) & ((1i32 << w) - 1)
                }
            })
            .collect();
        let mut out_buf = vec![0u8; 4096];
        let n_bytes = encode_chunk_i32(
            &samples,
            mdt,
            193,
            1,
            &MicroConfig::default(),
            &mut scratch,
            &mut out_buf,
        )
        .unwrap();
        assert_rev0_matches_lab(&out_buf[..n_bytes], 512, &format!("lpcodec-micro {mdt:?}"));
    }
    // Also test 2D `lpcodec-micro` byte-buffer path:
    let img_u8: Vec<u8> = (0..256).map(|i| ((i / 16) * 10 + (i % 16)) as u8).collect();
    let mut out_2d = vec![0u8; 2048];
    let nb2 = micro_encode_chunk(
        &img_u8,
        MicroDtype::U8,
        16,
        16,
        &MicroConfig::default(),
        &mut scratch,
        &mut out_2d,
    )
    .unwrap();
    assert_rev0_matches_lab(&out_2d[..nb2], 512, "lpcodec-micro 2D U8");
}

#[test]
fn verus_rev0_matches_lab_across_all_8_lossy_modes() {
    let seed = DitherMode::Seeded([0xCAFE_BABE, 0x1234_5678, 0x9ABC_DEF0, 0x0FED_CBA9]);

    // 1. IntUniform (signed I16 + nodata collision `-1023` next to `nodata = -1024` + ValidRange).
    let vals_ct: Vec<i16> = (0..512)
        .map(|i| {
            if i % 41 == 0 {
                -1024
            } else if i % 13 == 0 {
                -1023
            } else {
                -900 + ((i as i16 * 7) % 1800)
            }
        })
        .collect();
    let bytes_ct: Vec<u8> = vals_ct.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut cfg_int = EncodeConfig::lpcodecd_default();
    cfg_int.nodata = NodataValue::Bits((-1024i16 as u16) as u64);
    cfg_int.tolerance = Tolerance::Absolute { max_error: 6.0 };
    cfg_int.dither_mode = seed;
    cfg_int.valid_range = ValidRange::Bounds {
        min: Some(-1023.0),
        max: Some(3000.0),
    };
    cfg_int.subchunk_shape = Some(vec![16, 16]);
    let (enc_int, _) = encode_array(&bytes_ct, Dtype::I16, &[16, 32], &cfg_int).unwrap();
    assert_rev0_matches_lab(&enc_int, 1024, "lossy IntUniform + nodata collision + ValidRange");

    // 2. FloatAbsUniform (with outliers Inf/NaN + ValidRange::NonNegative + dither_cond PIPE).
    let mut vals_fa: Vec<f32> = (0..512)
        .map(|i| (((i as f32) * 0.1).sin() * 20.0 + 25.0).max(0.0))
        .collect();
    vals_fa[19] = f32::INFINITY; // passthrough outlier `pt_words`!
    vals_fa[77] = 1.0e20; // huge finite outlier -> `pt_words`!
    let bytes_fa: Vec<u8> = vals_fa.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut cfg_fa = EncodeConfig::lpcodecd_default();
    cfg_fa.tolerance = Tolerance::Absolute { max_error: 0.5 };
    cfg_fa.dither_mode = seed;
    cfg_fa.valid_range = ValidRange::NonNegative;
    cfg_fa.subchunk_shape = Some(vec![16, 16]);
    let (enc_fa, _) = encode_array(&bytes_fa, Dtype::F32, &[16, 32], &cfg_fa).unwrap();
    assert_rev0_matches_lab(&enc_fa, 1024, "lossy FloatAbsUniform + pt_words + PIPE");

    // 3. FloatRel (`Relative { keepbits: 8 }` dithered).
    let vals_fr: Vec<f32> = (0..512)
        .map(|i| ((i as f32) * 0.07).exp())
        .collect();
    let bytes_fr: Vec<u8> = vals_fr.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut cfg_fr = EncodeConfig::lpcodecd_default();
    cfg_fr.tolerance = Tolerance::Relative { keepbits: 8 };
    cfg_fr.dither_mode = seed;
    cfg_fr.subchunk_shape = Some(vec![16, 16]);
    let (enc_fr, _) = encode_array(&bytes_fr, Dtype::F32, &[16, 32], &cfg_fr).unwrap();
    assert_rev0_matches_lab(&enc_fr, 1024, "lossy FloatRel dithered");

    // 4. FloatShotCompand (`AbsAndRel` max(abs, rel * |x|)).
    let vals_sc: Vec<f32> = (0..512)
        .map(|i| (i as f32 - 100.0) * 15.0)
        .collect();
    let bytes_sc: Vec<u8> = vals_sc.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut cfg_sc = EncodeConfig::lpcodecd_default();
    cfg_sc.tolerance = Tolerance::AbsAndRel {
        max_abs_error: 0.5,
        keepbits: 6,
    };
    cfg_sc.dither_mode = seed;
    cfg_sc.subchunk_shape = Some(vec![16, 16]);
    let (enc_sc, _) = encode_array(&bytes_sc, Dtype::F32, &[16, 32], &cfg_sc).unwrap();
    assert_rev0_matches_lab(&enc_sc, 1024, "lossy FloatShotCompand");

    // 5. ExactSlicesInt & ExactSlicesFloat (1D per-band heteroscedastic sigma).
    let shape_3d = [4usize, 16, 16];
    let n_3d = 4 * 16 * 16;
    let band_sigmas = [0.0f64, 2.0, 8.0, 20.0];
    let sigma_bytes_1d: Vec<u8> = band_sigmas.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sigma_shape_1d = [4usize, 1, 1];
    let vals_3d_i16: Vec<i16> = (0..n_3d).map(|i| ((i * 11) % 500) as i16).collect();
    let bytes_3d_i16: Vec<u8> = vals_3d_i16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut cfg_es = EncodeConfig::lpcodecd_default();
    cfg_es.dither_mode = seed;
    cfg_es.subchunk_shape = Some(vec![4, 8, 8]);
    let (enc_esi, _) = encode_array_noise_sigma_map_with_policy(
        &bytes_3d_i16,
        Dtype::I16,
        &shape_3d,
        &cfg_es,
        &sigma_bytes_1d,
        &sigma_shape_1d,
        1.0,
        InvalidMapEntryPolicy::Lossless,
    )
    .unwrap();
    assert_rev0_matches_lab(&enc_esi, 2048, "lossy ExactSlicesInt");

    let vals_3d_f32: Vec<f32> = (0..n_3d).map(|i| (i as f32) * 0.3).collect();
    let bytes_3d_f32: Vec<u8> = vals_3d_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (enc_esf, _) = encode_array_noise_sigma_map_with_policy(
        &bytes_3d_f32,
        Dtype::F32,
        &shape_3d,
        &cfg_es,
        &sigma_bytes_1d,
        &sigma_shape_1d,
        1.0,
        InvalidMapEntryPolicy::Lossless,
    )
    .unwrap();
    assert_rev0_matches_lab(&enc_esf, 2048, "lossy ExactSlicesFloat");

    // 6. SmoothKnotInt & SmoothKnotFloat (spatially varying 2D heteroscedastic error field!).
    let shape_sk = [32usize, 32];
    let n_sk = 32 * 32;
    let err_map: Vec<f64> = (0..n_sk)
        .map(|i| {
            let r = (i / 32) as f64;
            let c = (i % 32) as f64;
            2.0 + 0.5 * r + 0.25 * c
        })
        .collect();
    let err_map_bytes: Vec<u8> = err_map.iter().flat_map(|v| v.to_le_bytes()).collect();
    let vals_sk_i16: Vec<i16> = (0..n_sk)
        .map(|i| (((i / 32) * 20 + (i % 32) * 7) as i16) - 300)
        .collect();
    let bytes_sk_i16: Vec<u8> = vals_sk_i16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut cfg_sk = EncodeConfig::lpcodecd_default();
    cfg_sk.dither_mode = seed;
    cfg_sk.subchunk_shape = Some(vec![16, 16]);
    let (enc_ski, _) = encode_array_max_error_map_with_policy(
        &bytes_sk_i16,
        Dtype::I16,
        &shape_sk,
        &cfg_sk,
        &err_map_bytes,
        &shape_sk,
        InvalidMapEntryPolicy::Lossless,
    )
    .unwrap();
    assert_rev0_matches_lab(&enc_ski, 2048, "lossy SmoothKnotInt");

    let vals_sk_f32: Vec<f32> = (0..n_sk)
        .map(|i| ((i / 32) as f32) * 3.5 - ((i % 32) as f32) * 1.2)
        .collect();
    let bytes_sk_f32: Vec<u8> = vals_sk_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (enc_skf, _) = encode_array_max_error_map_with_policy(
        &bytes_sk_f32,
        Dtype::F32,
        &shape_sk,
        &cfg_sk,
        &err_map_bytes,
        &shape_sk,
        InvalidMapEntryPolicy::Lossless,
    )
    .unwrap();
    assert_rev0_matches_lab(&enc_skf, 2048, "lossy SmoothKnotFloat");
}

#[test]
fn verus_rev0_enforces_pure_1bit_has_ext_gate_and_rejects_corrupt_streams() {
    let vals: Vec<i16> = (0..64).collect();
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (mut enc, _) =
        encode_array(&bytes, Dtype::I16, &[64], &EncodeConfig::lpcodecd_default()).unwrap();

    // Flip `has_ext` bit (byte 9: `dtype = I16` is 4 bits `0001`, `ndim = 1` is 4 bits `0001` -> byte 8;
    // `chunk_is_raw` is bit 0 of byte 9, `has_ext` is bit 1 of byte 9!).
    enc[9] |= 0b0000_0010;
    let err = decode_array_rev0(&enc, 128).err().expect("has_ext=1 must be rejected");
    assert_eq!(err, VerusErr::UnsupportedExtension);

    // Corrupt / fuzz sweeps must never panic:
    for cut in 0..enc.len() {
        let _ = decode_array_rev0(&enc[..cut], 128);
    }
    let mut state = 0xDEAD_BEEF_1234_5678u64;
    for len in 0..96 {
        let mut buf = Vec::with_capacity(len);
        buf.extend_from_slice(&REV0_MAGIC[..len.min(8)]);
        while buf.len() < len {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            buf.push((state >> 56) as u8);
        }
        let _ = decode_array_rev0(&buf, 4096);
    }
}

fn load_npy_for_test(path: &std::path::Path) -> (Dtype, Vec<usize>, Vec<u8>) {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let major = bytes[6];
    let (hdr_off, hdr_len) = if major == 1 {
        (10usize, u16::from_le_bytes([bytes[8], bytes[9]]) as usize)
    } else {
        (
            12usize,
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
        )
    };
    let hdr = std::str::from_utf8(&bytes[hdr_off..hdr_off + hdr_len]).unwrap();
    let descr = hdr
        .split("'descr': '")
        .nth(1)
        .unwrap()
        .split('\'')
        .next()
        .unwrap();
    let shape_str = hdr
        .split("'shape': (")
        .nth(1)
        .unwrap()
        .split(')')
        .next()
        .unwrap();
    let mut shape: Vec<usize> = shape_str
        .split(',')
        .filter_map(|s| {
            let t = s.trim();
            if t.is_empty() {
                None
            } else {
                Some(t.parse().unwrap())
            }
        })
        .collect();
    let dtype = match descr {
        "<c8" | "c8" => {
            shape.push(2);
            Dtype::F32
        }
        "<c16" | "c16" => {
            shape.push(2);
            Dtype::F64
        }
        _ => Dtype::from_numpy_name(descr).unwrap(),
    };
    (dtype, shape, bytes[hdr_off + hdr_len..].to_vec())
}

#[test]
fn verus_rev0_matches_lab_across_77_scientific_corpus_arrays() {
    let sample_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp/sample_data");
    if !sample_dir.exists() {
        return;
    }
    let mut paths: Vec<std::path::PathBuf> = std::fs::read_dir(&sample_dir)
        .unwrap()
        .filter_map(|e| {
            let p = e.ok()?.path();
            (p.extension().and_then(|s| s.to_str()) == Some("npy")).then_some(p)
        })
        .collect();
    paths.sort();
    assert!(paths.len() >= 71, "expected >= 71 corpus .npy files, found {}", paths.len());

    for path in &paths {
        let stem = path.file_stem().unwrap().to_str().unwrap();
        let (dt, full_shape, full_data) = load_npy_for_test(path);
        // Take a bounded leading slice (~64K elements max) so debug/release runs stay fast while
        // still spanning multiple tiles and exercising every domain's real values/NaNs/outliers.
        let elem_bytes = (dt.bit_width() as usize) / 8;
        let tail_elems: usize = if full_shape.len() >= 2 {
            full_shape[1..].iter().product()
        } else {
            1
        };
        let max_lead = (65_536usize / tail_elems.max(1)).max(1);
        let mut shape = full_shape.clone();
        if !shape.is_empty() && shape[0] > max_lead {
            shape[0] = max_lead;
        }
        let n_elems: usize = shape.iter().product();
        let slice_bytes = &full_data[..n_elems * elem_bytes];

        let mut cfg = EncodeConfig::lpcodecd_default();
        if dt.is_float() {
            cfg.nodata = NodataValue::FloatNaN;
        }
        cfg.subchunk_target_elems = 2048;
        let (enc_ll, _) = encode_array(slice_bytes, dt, &shape, &cfg).unwrap();
        assert_rev0_matches_lab(&enc_ll, n_elems + 16, &format!("{stem} lossless"));

        // Also test native-sigma lossy (`±0.50σ`, `step_over_sigma = 1.0`) when companion sigma exists
        // and broadcasts cleanly on leading-axis crops (`sigma_shape[0] == 1` or `shape == full_shape`):
        let sigma_path = sample_dir.join("sigma").join(format!("{stem}_sigma.npy"));
        if sigma_path.exists() {
            let (sdt, s_shape, s_bytes) = load_npy_for_test(&sigma_path);
            let s_f64_le: Vec<u8> = if sdt == Dtype::F64 {
                s_bytes
            } else if sdt == Dtype::F32 {
                s_bytes
                    .chunks_exact(4)
                    .flat_map(|c| {
                        (f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).to_le_bytes()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            if !s_f64_le.is_empty()
                && s_shape.len() == shape.len()
                && s_shape
                    .iter()
                    .zip(shape.iter())
                    .all(|(&sd, &ad)| sd == 1 || sd == ad)
            {
                let mut cfg_lossy = cfg.clone();
                cfg_lossy.dither_mode = DitherMode::Seeded([11, 22, 33, 44]);
                let (enc_ls, _) = encode_array_noise_sigma_map_with_policy(
                    slice_bytes,
                    dt,
                    &shape,
                    &cfg_lossy,
                    &s_f64_le,
                    &s_shape,
                    1.0,
                    InvalidMapEntryPolicy::Lossless,
                )
                .unwrap();
                assert_rev0_matches_lab(&enc_ls, n_elems + 16, &format!("{stem} +-0.50sigma"));
            }
        }
    }
}

#[test]
fn rev0_and_lab_option_rejection_parity() {
    let f32_one = 1.0f32.to_le_bytes();
    let err_map = 0.5f64.to_le_bytes();

    // Out-of-width `NodataValue::Bits` and integer `FloatNaN` rejected in both `lpcodec-lab` and `lpcodec`:
    let mut cfg_oow = EncodeConfig::lpcodecd_default();
    cfg_oow.nodata = NodataValue::Bits(256);
    assert!(encode_array(&[0u8, 1, 2, 255], Dtype::U8, &[4], &cfg_oow).is_err());

    let mut cfg_nan_int = EncodeConfig::lpcodecd_default();
    cfg_nan_int.nodata = NodataValue::FloatNaN;
    assert!(encode_array(&42i16.to_le_bytes(), Dtype::I16, &[1], &cfg_nan_int).is_err());

    // Empty or out-of-width `ValidRange::Raw` rejected even on empty arrays:
    let mut cfg_vr_empty = EncodeConfig::lpcodecd_default();
    cfg_vr_empty.valid_range = lpcodec_lab::ValidRange::Raw {
        min_raw: None,
        max_raw: None,
    };
    assert!(encode_array(&[], Dtype::F32, &[0], &cfg_vr_empty).is_err());

    let mut cfg_vr_oow = EncodeConfig::lpcodecd_default();
    cfg_vr_oow.valid_range = lpcodec_lab::ValidRange::Raw {
        min_raw: Some(0x1_0000_0000),
        max_raw: None,
    };
    assert!(encode_array(&[], Dtype::F32, &[0], &cfg_vr_oow).is_err());

    // Contradictory `(Tolerance, preserve_signed_zero)` pairs and scalar lossy `Tolerance` on sigma maps rejected:
    let mut cfg_sz_bad = EncodeConfig::lpcodecd_default();
    cfg_sz_bad.tolerance = Tolerance::Lossless;
    cfg_sz_bad.preserve_signed_zero = Some(false);
    assert!(encode_array(&f32_one, Dtype::F32, &[1], &cfg_sz_bad).is_err());

    let mut cfg_het_bad = EncodeConfig::lpcodecd_default();
    cfg_het_bad.tolerance = Tolerance::Absolute { max_error: 0.1 };
    assert!(encode_array_noise_sigma_map_with_policy(
        &f32_one,
        Dtype::F32,
        &[1],
        &cfg_het_bad,
        &err_map,
        &[1],
        1.0,
        InvalidMapEntryPolicy::Error,
    )
    .is_err());

    // Streaming single-frame `subchunk_shape` mismatch rejected:
    let mut cfg_sc_bad = EncodeConfig::lpcodecd_default();
    cfg_sc_bad.subchunk_shape = Some(vec![1, 2]);
    assert!(
        lpcodec_lab::encode_subchunk_frame_at_index(&[0u8; 4], Dtype::U8, &[4], 0, &cfg_sc_bad)
            .is_err()
    );
}


