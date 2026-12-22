//! Exhaustive and property tests for reader-side `out_dtype` rounding (`NearestEven`,
//! `Truncate`, `Stochastic`, `saturate_overflow`, `nodata_to_nan`) and sub-chunk tile streaming.

use lpcodec::{
    DecodeOutputSpec, Dtype, Effort, EncodeConfig, LpcodecError, NodataValue, RoundingMode,
    cast_raw_element, decode_array, decode_array_as, decode_array_as_with_threads, encode_array,
    gather_box_partial_decode_as_with_threads, gather_partial_decode_as_with_threads,
    parse_chunk_directory, parse_chunk_directory_prefix, plan_box_partial_decode,
    plan_partial_decode,
};

fn f16_bits_to_f64_ref(raw: u16) -> f64 {
    let sign = ((raw >> 15) & 1) as u64;
    let exp = ((raw >> 10) & 0x1F) as u32;
    let mant = (raw & 0x03FF) as u64;
    if exp == 0 {
        if mant == 0 {
            return f64::from_bits(sign << 63);
        }
        let v = (mant as f64) * 2.0_f64.powi(-24);
        return if sign == 1 { -v } else { v };
    }
    if exp == 0x1F {
        if mant == 0 {
            return f64::from_bits((sign << 63) | (0x7FFu64 << 52));
        }
        return f64::from_bits(0x7FF8_0000_0000_0000);
    }
    let exp64 = ((exp as u64) + 1008) << 52;
    f64::from_bits((sign << 63) | exp64 | (mant << 42))
}

fn bf16_bits_to_f64_ref(raw: u16) -> f64 {
    let exp = ((raw >> 7) & 0xFF) as u32;
    let mant = (raw & 0x007F) as u64;
    if exp == 0xFF && mant != 0 {
        return f64::from_bits(0x7FF8_0000_0000_0000);
    }
    f32::from_bits((raw as u32) << 16) as f64
}

#[test]
fn exhaustive_f16_and_bf16_widen_and_narrow_all_65536_patterns() {
    let modes = [
        RoundingMode::NearestEven,
        RoundingMode::Truncate,
        RoundingMode::stochastic_u128(0xCAFE_BABE_1234_5678_9ABC_DEF0_1122_3344),
    ];

    for raw_u32 in 0u32..=0xFFFF {
        let raw = raw_u32 as u16;
        let raw64 = raw as u64;

        // 1. F16 -> F32 -> F16 and F16 -> F64 -> F16 across all 65,536 bit patterns.
        let is_f16_nan = (raw & 0x7C00) == 0x7C00 && (raw & 0x03FF) != 0;
        let expected_f16_f64 = f16_bits_to_f64_ref(raw).to_bits();
        let expected_f16 = if is_f16_nan { 0x7E00u64 } else { raw64 };
        for &rm in &modes {
            for &sat in &[false, true] {
                let wide32 = cast_raw_element(
                    Dtype::F16,
                    DecodeOutputSpec::new(Dtype::F32)
                        .with_rounding(rm)
                        .with_saturate_overflow(sat),
                    NodataValue::None,
                    raw64,
                    0xFFFF_FFFF_FFFF_FFFF,
                )
                .unwrap();
                let wide64 = cast_raw_element(
                    Dtype::F16,
                    DecodeOutputSpec::new(Dtype::F64)
                        .with_rounding(rm)
                        .with_saturate_overflow(sat),
                    NodataValue::None,
                    raw64,
                    0xFFFF_FFFF_FFFF_FFFF,
                )
                .unwrap();
                assert_eq!(wide64, expected_f16_f64, "F16->F64 mismatch at {raw:#06x}");

                let back_from_32 = cast_raw_element(
                    Dtype::F32,
                    DecodeOutputSpec::new(Dtype::F16)
                        .with_rounding(rm)
                        .with_saturate_overflow(sat),
                    NodataValue::None,
                    wide32,
                    0xDEAD_BEEF_CAFE_0001,
                )
                .unwrap();
                let back_from_64 = cast_raw_element(
                    Dtype::F64,
                    DecodeOutputSpec::new(Dtype::F16)
                        .with_rounding(rm)
                        .with_saturate_overflow(sat),
                    NodataValue::None,
                    wide64,
                    0xDEAD_BEEF_CAFE_0002,
                )
                .unwrap();
                assert_eq!(back_from_32, expected_f16, "F16->F32->F16 mismatch at {raw:#06x}");
                assert_eq!(back_from_64, expected_f16, "F16->F64->F16 mismatch at {raw:#06x}");
            }
        }

        // 2. BF16 -> F32 -> BF16 and BF16 -> F64 -> BF16 across all 65,536 bit patterns.
        let is_bf16_nan = (raw & 0x7F80) == 0x7F80 && (raw & 0x007F) != 0;
        let expected_bf16_f64 = bf16_bits_to_f64_ref(raw).to_bits();
        let expected_bf16 = if is_bf16_nan { 0x7FC0u64 } else { raw64 };
        for &rm in &modes {
            for &sat in &[false, true] {
                let wide32 = cast_raw_element(
                    Dtype::BF16,
                    DecodeOutputSpec::new(Dtype::F32)
                        .with_rounding(rm)
                        .with_saturate_overflow(sat),
                    NodataValue::None,
                    raw64,
                    0xFFFF_FFFF_FFFF_FFFF,
                )
                .unwrap();
                let wide64 = cast_raw_element(
                    Dtype::BF16,
                    DecodeOutputSpec::new(Dtype::F64)
                        .with_rounding(rm)
                        .with_saturate_overflow(sat),
                    NodataValue::None,
                    raw64,
                    0xFFFF_FFFF_FFFF_FFFF,
                )
                .unwrap();
                assert_eq!(wide64, expected_bf16_f64, "BF16->F64 mismatch at {raw:#06x}");

                let back_from_32 = cast_raw_element(
                    Dtype::F32,
                    DecodeOutputSpec::new(Dtype::BF16)
                        .with_rounding(rm)
                        .with_saturate_overflow(sat),
                    NodataValue::None,
                    wide32,
                    0x9999_8888_7777_6666,
                )
                .unwrap();
                let back_from_64 = cast_raw_element(
                    Dtype::F64,
                    DecodeOutputSpec::new(Dtype::BF16)
                        .with_rounding(rm)
                        .with_saturate_overflow(sat),
                    NodataValue::None,
                    wide64,
                    0x1111_2222_3333_4444,
                )
                .unwrap();
                assert_eq!(back_from_32, expected_bf16, "BF16->F32->BF16 mismatch at {raw:#06x}");
                assert_eq!(back_from_64, expected_bf16, "BF16->F64->BF16 mismatch at {raw:#06x}");
            }
        }
    }
}

#[test]
fn f32_to_f16_and_bf16_ties_subnormals_specials_and_saturation() {
    // 1. Halfway ties in F16: 1.0 + 0.5*ULP_f16 (even mantissa 0 -> rounds down to 0x3C00)
    //    vs. (1.0 + ULP_f16) + 0.5*ULP_f16 (odd mantissa 1 -> rounds up to mantissa 2 = 0x3C02).
    let ulp_f16 = 2.0_f32.powi(-10);
    let tie_even = (1.0_f32 + 0.5 * ulp_f16).to_bits() as u64;
    let tie_odd = (1.0_f32 + 1.5 * ulp_f16).to_bits() as u64;
    assert_eq!(
        cast_raw_element(
            Dtype::F32,
            DecodeOutputSpec::new(Dtype::F16),
            NodataValue::None,
            tie_even,
            0
        )
        .unwrap(),
        0x3C00
    );
    assert_eq!(
        cast_raw_element(
            Dtype::F32,
            DecodeOutputSpec::new(Dtype::F16),
            NodataValue::None,
            tie_odd,
            0
        )
        .unwrap(),
        0x3C02
    );
    assert_eq!(
        cast_raw_element(
            Dtype::F32,
            DecodeOutputSpec::new(Dtype::F16).with_rounding(RoundingMode::Truncate),
            NodataValue::None,
            tie_odd,
            0
        )
        .unwrap(),
        0x3C01
    );

    // 2. Halfway ties in BF16 (`ulp_bf16 = 2^-7`):
    let ulp_bf16 = 2.0_f32.powi(-7);
    let bf_tie_even = (1.0_f32 + 0.5 * ulp_bf16).to_bits() as u64;
    let bf_tie_odd = (1.0_f32 + 1.5 * ulp_bf16).to_bits() as u64;
    assert_eq!(
        cast_raw_element(
            Dtype::F32,
            DecodeOutputSpec::new(Dtype::BF16),
            NodataValue::None,
            bf_tie_even,
            0
        )
        .unwrap(),
        0x3F80
    );
    assert_eq!(
        cast_raw_element(
            Dtype::F32,
            DecodeOutputSpec::new(Dtype::BF16),
            NodataValue::None,
            bf_tie_odd,
            0
        )
        .unwrap(),
        0x3F82
    );

    // 3. Subnormals in F16 (`min_sub = 2^-24`):
    let half_min_sub = 2.0_f32.powi(-25).to_bits() as u64; // exact tie at 0 (even) -> +0.0
    let above_half_min_sub = (2.0_f32.powi(-25) * 1.01).to_bits() as u64; // -> 0x0001
    let three_halves_min_sub = (2.0_f32.powi(-24) * 1.5).to_bits() as u64; // tie at 1 (odd) -> 0x0002
    assert_eq!(
        cast_raw_element(Dtype::F32, DecodeOutputSpec::new(Dtype::F16), NodataValue::None, half_min_sub, 0).unwrap(),
        0x0000
    );
    assert_eq!(
        cast_raw_element(Dtype::F32, DecodeOutputSpec::new(Dtype::F16), NodataValue::None, above_half_min_sub, 0).unwrap(),
        0x0001
    );
    assert_eq!(
        cast_raw_element(Dtype::F32, DecodeOutputSpec::new(Dtype::F16), NodataValue::None, three_halves_min_sub, 0).unwrap(),
        0x0002
    );

    // 4. Signed zeros, +/-Inf, signaling/quiet NaNs, and finite overflow saturation:
    let neg_zero = (-0.0_f32).to_bits() as u64;
    assert_eq!(
        cast_raw_element(Dtype::F32, DecodeOutputSpec::new(Dtype::F16), NodataValue::None, neg_zero, 0).unwrap(),
        0x8000
    );
    let pos_ovf = 70_000.0_f32.to_bits() as u64;
    let neg_ovf = (-70_000.0_f32).to_bits() as u64;
    assert_eq!(
        cast_raw_element(Dtype::F32, DecodeOutputSpec::new(Dtype::F16), NodataValue::None, pos_ovf, 0).unwrap(),
        0x7C00 // +Inf without saturation
    );
    assert_eq!(
        cast_raw_element(
            Dtype::F32,
            DecodeOutputSpec::new(Dtype::F16).with_saturate_overflow(true),
            NodataValue::None,
            pos_ovf,
            0
        )
        .unwrap(),
        0x7BFF // +65504.0 with saturation!
    );
    assert_eq!(
        cast_raw_element(
            Dtype::F32,
            DecodeOutputSpec::new(Dtype::F16).with_saturate_overflow(true),
            NodataValue::None,
            neg_ovf,
            0
        )
        .unwrap(),
        0xFBFF // -65504.0 with saturation!
    );
    // True stored +/-Inf MUST remain +/-Inf even when saturate_overflow = true:
    let pos_inf = f32::INFINITY.to_bits() as u64;
    let neg_inf = f32::NEG_INFINITY.to_bits() as u64;
    assert_eq!(
        cast_raw_element(
            Dtype::F32,
            DecodeOutputSpec::new(Dtype::F16).with_saturate_overflow(true),
            NodataValue::None,
            pos_inf,
            0
        )
        .unwrap(),
        0x7C00
    );
    assert_eq!(
        cast_raw_element(
            Dtype::F32,
            DecodeOutputSpec::new(Dtype::F16).with_saturate_overflow(true),
            NodataValue::None,
            neg_inf,
            0
        )
        .unwrap(),
        0xFC00
    );
    // Signaling NaN -> canonical quiet NaN:
    let snan32 = 0x7F80_0001u64;
    assert_eq!(
        cast_raw_element(Dtype::F32, DecodeOutputSpec::new(Dtype::F16), NodataValue::None, snan32, 0).unwrap(),
        0x7E00
    );
    assert_eq!(
        cast_raw_element(Dtype::F32, DecodeOutputSpec::new(Dtype::BF16), NodataValue::None, snan32, 0).unwrap(),
        0x7FC0
    );

    // Unsupported Float -> Int returns UnsupportedDtype:
    assert_eq!(
        cast_raw_element(Dtype::F32, DecodeOutputSpec::new(Dtype::I16), NodataValue::None, 0, 0),
        Err(LpcodecError::UnsupportedDtype)
    );
}

#[test]
fn stochastic_rounding_unbiasedness_and_cross_thread_determinism() {
    // 1. Unbiasedness of F32 -> BF16 stochastic rounding on `x = 1.0 + 0.25 * ULP_bf16`:
    let ulp_bf16 = 2.0_f64.powi(-7);
    let x_true = 1.0_f64 + 0.25 * ulp_bf16;
    let n = 10_000usize;
    let mut f64_bytes = Vec::with_capacity(n * 8);
    for _ in 0..n {
        f64_bytes.extend_from_slice(&x_true.to_le_bytes());
    }
    let mut cfg = EncodeConfig::with_effort(Effort::Fast);
    cfg.subchunk_shape = Some(vec![640]); // 16 subchunks (including partial remainder)
    let (encoded, _) = encode_array(&f64_bytes, Dtype::F64, &[n], &cfg).unwrap();

    let spec = DecodeOutputSpec::new(Dtype::BF16)
        .with_rounding(RoundingMode::stochastic([0x1357_9BDF, 0x2468_ACE0, 0xCAFEF00D, 0x42]))
        .with_saturate_overflow(true);

    let dec_t1 = decode_array_as_with_threads(&encoded, n, 1, spec).unwrap();
    let dec_t2 = decode_array_as_with_threads(&encoded, n, 2, spec).unwrap();
    let dec_t4 = decode_array_as_with_threads(&encoded, n, 4, spec).unwrap();
    let dec_t0 = decode_array_as(&encoded, n, spec).unwrap();

    assert_eq!(dec_t1.dtype, Dtype::BF16);
    assert_eq!(dec_t1.data, dec_t2.data, "num_threads=1 vs 2 must be byte-identical");
    assert_eq!(dec_t1.data, dec_t4.data, "num_threads=1 vs 4 must be byte-identical");
    assert_eq!(dec_t1.data, dec_t0.data, "num_threads=1 vs auto must be byte-identical");

    let mut sum = 0.0_f64;
    for chunk in dec_t1.data.chunks_exact(2) {
        let raw = u16::from_le_bytes([chunk[0], chunk[1]]);
        assert!(raw == 0x3F80 || raw == 0x3F81, "unexpected rounded bf16 word {raw:#06x}");
        sum += bf16_bits_to_f64_ref(raw);
    }
    let mean = sum / (n as f64);
    let err = (mean - x_true).abs();
    assert!(
        err < 0.02 * ulp_bf16,
        "stochastic rounding biased: mean={mean}, x_true={x_true}, err={err}, ulp={ulp_bf16}"
    );
}

#[test]
fn partial_decode_as_and_single_tile_streaming_match_full_decode_as() {
    // 3D int16 chunk with nodata = -9999 decoded into F32 and F16 with nodata_to_nan = true!
    let shape = [7usize, 9, 11];
    let n = shape[0] * shape[1] * shape[2];
    let mut raw_bytes = Vec::with_capacity(n * 2);
    for i in 0..n {
        let v: i16 = if i % 13 == 0 {
            -9999
        } else {
            ((i as i32 * 37) % 4000 - 2000) as i16
        };
        raw_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut cfg = EncodeConfig::with_effort(Effort::Default);
    cfg.nodata = NodataValue::from_int(Dtype::I16, -9999);
    cfg.subchunk_shape = Some(vec![3, 4, 5]);
    let (encoded, stats) = encode_array(&raw_bytes, Dtype::I16, &shape, &cfg).unwrap();
    assert!(stats.num_subchunks > 1);

    let out_spec = DecodeOutputSpec::new(Dtype::F16)
        .with_rounding(RoundingMode::stochastic_u128(0xABCD_EF01_2345_6789))
        .with_saturate_overflow(true)
        .with_nodata_to_nan(true);

    let full_as = decode_array_as_with_threads(&encoded, n, 2, out_spec).unwrap();
    assert_eq!(full_as.dtype, Dtype::F16);
    assert_eq!(full_as.data.len(), n * 2);

    // Verify nodata (-9999) became quiet NaN (0x7E00) in F16:
    let w0 = u16::from_le_bytes([full_as.data[0], full_as.data[1]]);
    assert_eq!(w0, 0x7E00);

    // 1. Box partial decode with `out_spec` matches slicing `full_as`:
    let dir = parse_chunk_directory_prefix(&encoded, n).unwrap();
    let box_start = [1usize, 2, 3];
    let box_shape = [5usize, 6, 7];
    let bplan = plan_box_partial_decode(&dir, &box_start, &box_shape).unwrap();
    let fetched_box: Vec<&[u8]> = bplan
        .tile_byte_ranges()
        .iter()
        .map(|&(off, len_opt)| {
            let s = off as usize;
            match len_opt {
                Some(l) => &encoded[s..s + (l as usize)],
                None => &encoded[s..],
            }
        })
        .collect();
    let box_bytes =
        gather_box_partial_decode_as_with_threads(&dir, &bplan, &fetched_box, 2, out_spec).unwrap();

    let mut expected_box = Vec::new();
    for z in 0..box_shape[0] {
        for y in 0..box_shape[1] {
            for x in 0..box_shape[2] {
                let g = ((box_start[0] + z) * shape[1] + (box_start[1] + y)) * shape[2]
                    + (box_start[2] + x);
                expected_box.extend_from_slice(&full_as.data[g * 2..g * 2 + 2]);
            }
        }
    }
    assert_eq!(box_bytes, expected_box);

    // 2. Box slot overlap streaming (`decode_box_slot_overlap_as_le`) reconstructs `expected_box` tile-by-tile!
    let mut streamed_box = vec![0u8; expected_box.len()];
    for slot in 0..bplan.tile_ids().len() {
        let (ov, ov_bytes) = dir
            .decode_box_slot_overlap_as_le(&bplan, slot, fetched_box[slot], out_spec)
            .unwrap();
        let osh = &ov.overlap_shape;
        let blo = &ov.box_local_origin;
        let mut idx = 0usize;
        for z in 0..osh[0] {
            for y in 0..osh[1] {
                for x in 0..osh[2] {
                    let dst_flat =
                        ((blo[0] + z) * box_shape[1] + (blo[1] + y)) * box_shape[2] + (blo[2] + x);
                    streamed_box[dst_flat * 2..dst_flat * 2 + 2]
                        .copy_from_slice(&ov_bytes[idx * 2..idx * 2 + 2]);
                    idx += 1;
                }
            }
        }
    }
    assert_eq!(streamed_box, expected_box);

    // 3. Point partial decode with `out_spec` matches `full_as` at every coordinate:
    let coords = [
        0usize, 0, 0, // nodata
        1, 2, 3,      // valid
        6, 8, 10,     // corner
        4, 5, 6,      // interior
    ];
    let pplan = plan_partial_decode(&dir, 4, &coords).unwrap();
    let fetched_pts: Vec<&[u8]> = pplan
        .tile_byte_ranges()
        .iter()
        .map(|&(off, len_opt)| {
            let s = off as usize;
            match len_opt {
                Some(l) => &encoded[s..s + (l as usize)],
                None => &encoded[s..],
            }
        })
        .collect();
    let pt_bytes =
        gather_partial_decode_as_with_threads(&dir, &pplan, &fetched_pts, 2, out_spec).unwrap();
    for r in 0..4 {
        let g = (coords[r * 3] * shape[1] + coords[r * 3 + 1]) * shape[2] + coords[r * 3 + 2];
        assert_eq!(&pt_bytes[r * 2..r * 2 + 2], &full_as.data[g * 2..g * 2 + 2]);
    }

    // 4. Full-chunk `decode_tile_le` + `decode_tile_as_le` scatter matches `decode_array` & `full_as`:
    let full_dir = parse_chunk_directory(&encoded, n).unwrap();
    let full_orig = decode_array(&encoded, n).unwrap();
    let mut reassembled_orig = vec![0u8; n * 2];
    let mut reassembled_as = vec![0u8; n * 2];
    for tid in 0..full_dir.sc_lens().len() {
        let meta = full_dir.tile_meta(tid).unwrap();
        let tbytes = &encoded[meta.byte_offset..meta.byte_offset + meta.byte_len];
        let tle = full_dir.decode_tile_le(tbytes, tid).unwrap();
        let tas = full_dir.decode_tile_as_le(tbytes, tid, out_spec).unwrap();
        let mut idx = 0usize;
        for z in 0..meta.shape[0] {
            for y in 0..meta.shape[1] {
                for x in 0..meta.shape[2] {
                    let g = ((meta.origin[0] + z) * shape[1] + (meta.origin[1] + y)) * shape[2]
                        + (meta.origin[2] + x);
                    reassembled_orig[g * 2..g * 2 + 2].copy_from_slice(&tle[idx * 2..idx * 2 + 2]);
                    reassembled_as[g * 2..g * 2 + 2].copy_from_slice(&tas[idx * 2..idx * 2 + 2]);
                    idx += 1;
                }
            }
        }
    }
    assert_eq!(reassembled_orig, full_orig.data);
    assert_eq!(reassembled_as, full_as.data);
}

#[test]
fn redteam_unclipped_dither_rails_in_decode_as_and_partial_reads() {
    use lpcodec::{DitherMode, Tolerance, ValidRange};

    let n = 4096usize;
    let raw_zeros = vec![0u8; n];
    let mut cfg = EncodeConfig::with_effort(Effort::Default);
    cfg.tolerance = Tolerance::Absolute { max_error: 4.0 };
    cfg.dither = DitherMode::Seeded([0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00]);
    cfg.subchunk_shape = Some(vec![512]);
    let (encoded, _) = encode_array(&raw_zeros, Dtype::U8, &[n], &cfg).unwrap();

    // 1. Native U8 decode clips to [0, 255] (`>= 0`), whereas `decode_array_as(F32)` preserves
    //    unclipped negative dithered values (`< 0.0`) so rail expectations stay unbiased (`~0.0`)!
    let out_spec = DecodeOutputSpec::new(Dtype::F32);
    let dec_f32_1t = decode_array_as_with_threads(&encoded, n, 1, out_spec).unwrap();
    let dec_f32_4t = decode_array_as_with_threads(&encoded, n, 4, out_spec).unwrap();
    assert_eq!(dec_f32_1t.data, dec_f32_4t.data);

    let vals: Vec<f32> = dec_f32_1t
        .data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let min_v = vals.iter().copied().fold(f32::INFINITY, f32::min);
    let max_v = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mean_v: f64 = vals.iter().map(|&x| x as f64).sum::<f64>() / (n as f64);
    assert!(min_v <= -3.0, "expected unclipped negative dither values down to -4, got min={min_v}");
    assert!((-4.0..=4.0).contains(&min_v) && (-4.0..=4.0).contains(&max_v), "unexpected range [{min_v}, {max_v}]");
    assert!(
        mean_v.abs() < 0.12,
        "expected unbiased ~0.0 mean on zero rail, got mean={mean_v}"
    );

    // 2. Partial box, point, and single-tile `*_as` decodes match unclipped `dec_f32_1t` bit-for-bit:
    let dir = parse_chunk_directory(&encoded, n).unwrap();
    let bplan = plan_box_partial_decode(&dir, &[250], &[600]).unwrap();
    let fetched_box: Vec<&[u8]> = bplan
        .tile_byte_ranges()
        .iter()
        .map(|&(off, len_opt)| {
            let s = off as usize;
            &encoded[s..s + (len_opt.unwrap() as usize)]
        })
        .collect();
    let box_bytes =
        gather_box_partial_decode_as_with_threads(&dir, &bplan, &fetched_box, 2, out_spec).unwrap();
    assert_eq!(&box_bytes[..], &dec_f32_1t.data[250 * 4..850 * 4]);

    let pplan = plan_partial_decode(&dir, 3, &[0, 513, 4095]).unwrap();
    let fetched_pts: Vec<&[u8]> = pplan
        .tile_byte_ranges()
        .iter()
        .map(|&(off, len_opt)| {
            let s = off as usize;
            &encoded[s..s + (len_opt.unwrap() as usize)]
        })
        .collect();
    let pt_bytes =
        gather_partial_decode_as_with_threads(&dir, &pplan, &fetched_pts, 2, out_spec).unwrap();
    for (r, &g) in [0usize, 513, 4095].iter().enumerate() {
        assert_eq!(&pt_bytes[r * 4..r * 4 + 4], &dec_f32_1t.data[g * 4..g * 4 + 4]);
    }

    // 3. Explicit physical `ValidRange::NonNegative` DOES clamp `decode_array_as(F32)` to `>= 0.0`:
    let mut cfg_vr = cfg.clone();
    cfg_vr.valid_range = ValidRange::NonNegative;
    let (enc_vr, _) = encode_array(&raw_zeros, Dtype::U8, &[n], &cfg_vr).unwrap();
    let dec_vr = decode_array_as(&enc_vr, n, out_spec).unwrap();
    for b in dec_vr.data.chunks_exact(4) {
        let x = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        assert!(x >= 0.0 && !x.is_sign_negative(), "ValidRange::NonNegative violated: {x}");
    }
}

#[test]
fn redteam_valid_range_categorical_floatrel_nodata_mux_and_thread_cap() {
    use lpcodec::{
        DitherMode, Rev0Dtype, Tolerance, ValidRange, decode_array_with_threads,
        encode_array_heteroscedastic, encode_subchunk_frame_at_index, mux_subchunk_frames,
    };

    // 1. Out-of-range inputs or inverted bounds under `ValidRange` MUST return `Err(InvalidConfig)`,
    //    never silently falling back to an unclamped raw chunk!
    let neg_f32: Vec<u8> = [-50.0_f32, -10.0, 5.0, 12.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    for tol in [
        Tolerance::Lossless,
        Tolerance::LosslessUnsignedZero,
        Tolerance::Relative { keepbits: 8 },
        Tolerance::Absolute { max_error: 0.5 },
    ] {
        let mut cfg = EncodeConfig::with_effort(Effort::Default);
        cfg.tolerance = tol;
        cfg.valid_range = ValidRange::NonNegative;
        assert!(
            encode_array(&neg_f32, Dtype::F32, &[4], &cfg).is_err(),
            "expected Err on negative input with ValidRange::NonNegative under {tol:?}"
        );
    }

    let pos_f32: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut bad_bounds_cfg = EncodeConfig::with_effort(Effort::Fast);
    bad_bounds_cfg.valid_range = ValidRange::BoundsBits {
        min_f64_bits: Some(100.0_f64.to_bits()),
        max_f64_bits: Some((-100.0_f64).to_bits()),
    };
    assert!(encode_array(&pos_f32, Dtype::F32, &[4], &bad_bounds_cfg).is_err());

    // 2. `ValidRange::NonNegative` + `categorical_values` (`-9999.0`) preserves `-9999.0` bit-exact
    //    while clamping `-0.0 -> +0.0` and keeping continuous outputs >= +0.0:
    let cat_sentinel = (-9999.0_f32).to_bits() as u64;
    let mixed_f32: Vec<u8> = [-9999.0_f32, -0.0, 0.05, 1.25, -9999.0, 0.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    for tol in [
        Tolerance::Relative { keepbits: 6 },
        Tolerance::Absolute { max_error: 0.2 },
    ] {
        let mut cfg = EncodeConfig::with_effort(Effort::Default);
        cfg.tolerance = tol;
        cfg.valid_range = ValidRange::NonNegative;
        cfg.categorical_values = vec![cat_sentinel];
        cfg.dither = DitherMode::Seeded([7, 8, 9, 10]);
        let (enc, _) = encode_array(&mixed_f32, Dtype::F32, &[6], &cfg).unwrap();
        let dec = decode_array(&enc, 6).unwrap();
        let got: Vec<u32> = dec
            .data
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_eq!(got[0] as u64, cat_sentinel);
        assert_eq!(got[4] as u64, cat_sentinel);
        for & idx in &[1usize, 2, 3, 5] {
            let x = f32::from_bits(got[idx]);
            assert_ne!(got[idx] as u64, cat_sentinel);
            assert!(x.is_finite() && x >= 0.0 && !x.is_sign_negative());
        }
    }

    // 3. `FloatRel` with in-band finite `nodata = 2.0` on `[1.9999999, 2.0, 3.5]` never rounds
    //    valid `1.9999999` into false `nodata = 2.0`:
    let nd_bits = 2.0_f32.to_bits() as u64;
    let rel_in: Vec<u8> = [1.9999999_f32, 2.0_f32, 3.5_f32, 1.9999999_f32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    for dither in [DitherMode::None, DitherMode::Seeded([1, 2, 3, 4])] {
        let mut cfg = EncodeConfig::with_effort(Effort::Default);
        cfg.tolerance = Tolerance::Relative { keepbits: 4 };
        cfg.nodata = NodataValue::Bits(nd_bits);
        cfg.dither = dither;
        let (enc, _) = encode_array(&rel_in, Dtype::F32, &[4], &cfg).unwrap();
        let dec = decode_array(&enc, 4).unwrap();
        let w: Vec<u32> = dec
            .data
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_ne!(w[0] as u64, nd_bits, "valid 1.9999999 collided with nodata=2.0!");
        assert_eq!(w[1] as u64, nd_bits);
        assert_ne!(w[3] as u64, nd_bits);
    }

    // 4. Heteroscedastic subnormal `min_e` (`1e-320` alongside `0.0` exact slice) keeps `0.0` channel bit-exact:
    let het_vals = [1.234567_f32, 9.876543_f32, 2.345678_f32, -4.567891_f32];
    let het_bytes: Vec<u8> = het_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let err_map_le: Vec<u8> = [1e-320_f64, 0.0_f64]
        .iter()
        .flat_map(|e| e.to_bits().to_le_bytes())
        .collect();
    let het_cfg = EncodeConfig::with_effort(Effort::Default);
    let (het_enc, _) =
        encode_array_heteroscedastic(&het_bytes, Dtype::F32, &[2, 2], &het_cfg, &err_map_le, &[1, 2])
            .unwrap();
    let het_dec = decode_array(&het_enc, 4).unwrap();
    assert_eq!(&het_dec.data[4..8], &het_bytes[4..8]);
    assert_eq!(&het_dec.data[12..16], &het_bytes[12..16]);

    // 5. Zero-decode `mux_subchunk_frames` + `num_threads = 100_000` worker cap:
    let mut fcfg = EncodeConfig::with_effort(Effort::Fast);
    fcfg.num_threads = 100_000;
    let f0_raw: Vec<u8> = (0..32i16).flat_map(|v| v.to_le_bytes()).collect();
    let f1_raw: Vec<u8> = (32..64i16).flat_map(|v| v.to_le_bytes()).collect();
    let f0 = encode_subchunk_frame_at_index(&f0_raw, Rev0Dtype::I16, &[8, 4], 0, &fcfg).unwrap();
    let f1 = encode_subchunk_frame_at_index(&f1_raw, Rev0Dtype::I16, &[8, 4], 1, &fcfg).unwrap();
    let muxed = mux_subchunk_frames(&[f0.as_slice(), f1.as_slice()]).unwrap();
    let mdec = decode_array_with_threads(&muxed, 64, 100_000).unwrap();
    assert_eq!(mdec.shape, vec![2, 8, 4]);
    assert_eq!(&mdec.data[..64], &f0_raw[..]);
    assert_eq!(&mdec.data[64..], &f1_raw[..]);
}

#[test]
fn decode_as_bidirectional_nodata_preservation_across_rounding_underflow_and_dither_rails() {
    // 1. `I32 -> F16` under `Stochastic` rounding with inexact `nodata = 2049`:
    //    `2049` is halfway between `2048.0` and `2050.0` in `F16`; every `nodata` must map
    //    deterministically to `dst_nd = 2048.0`, and valid `2048` / `2050` must NEVER map to `2048.0`!
    let n = 64usize;
    let mut i32_bytes = Vec::with_capacity(n * 4);
    for i in 0..n {
        let v: i32 = match i % 4 {
            0 => 2049, // nodata
            1 => 2048, // collides with dst_nd=2048.0 before 1-ULP nudge
            2 => 2050, // could stochastically round down to 2048.0 if unprotected
            _ => 100,
        };
        i32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let nd_i32 = NodataValue::from_int(Dtype::I32, 2049);
    let (enc_i32, _) = encode_array(
        &i32_bytes,
        Dtype::I32,
        &[8, 8],
        &EncodeConfig {
            nodata: nd_i32,
            ..EncodeConfig::default()
        },
    )
    .unwrap();
    let spec_stoch_f16 = DecodeOutputSpec {
        out_dtype: Dtype::F16,
        rounding: RoundingMode::Stochastic {
            seed: [0xDEAD_BEEF, 1, 2, 3],
        },
        saturate_overflow: true,
        nodata_to_nan: false,
    };
    let dst_nd_f16 = cast_raw_element(Dtype::I32, spec_stoch_f16, nd_i32, 2049, 0xFFFF_FFFF).unwrap() as u16;
    let dec_f16 = decode_array_as(&enc_i32, n, spec_stoch_f16).unwrap();
    for i in 0..n {
        let out_u16 = u16::from_le_bytes(dec_f16.data[i * 2..i * 2 + 2].try_into().unwrap());
        if i % 4 == 0 {
            assert_eq!(out_u16, dst_nd_f16, "Stochastic rounding jittered nodata at i={i}");
        } else {
            assert_ne!(out_u16, dst_nd_f16, "non-nodata collided with dst_nd at i={i}");
        }
    }

    // 2. `F32 -> F16` underflow with `nodata = +0.0f32`: tiny valid `1e-12f32` must nudge to `+min_subnormal`, not `+0.0f16`!
    let f32_vals = [0.0f32, 1e-12f32, -1e-12f32, 1.5f32];
    let mut f32_bytes = Vec::new();
    for &v in &f32_vals {
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let nd_f32_zero = NodataValue::Bits(0.0f32.to_bits() as u64);
    let (enc_f32, _) = encode_array(
        &f32_bytes,
        Dtype::F32,
        &[4],
        &EncodeConfig {
            nodata: nd_f32_zero,
            ..EncodeConfig::default()
        },
    )
    .unwrap();
    let dec_uf = decode_array_as(&enc_f32, 4, DecodeOutputSpec::new(Dtype::F16)).unwrap();
    let u0 = u16::from_le_bytes([dec_uf.data[0], dec_uf.data[1]]);
    let u1 = u16::from_le_bytes([dec_uf.data[2], dec_uf.data[3]]);
    let u2 = u16::from_le_bytes([dec_uf.data[4], dec_uf.data[5]]);
    assert_eq!(u0, 0x0000);
    assert_eq!(u1, 0x0001); // +min_subnormal (non-zero, > 0)
    assert_eq!(u2, 0x8001); // -min_subnormal (non-zero, < 0; never `-0.0 == +0.0`!)

    // 3. Active integer dither wide-rail `I16 -> U8` with `nodata = -32768` (`dst_nd = 0u8`):
    //    valid near-zero / negative inputs must NEVER decode to `0u8`!
    let mut d_i16 = Vec::with_capacity(n * 2);
    for i in 0..n {
        let v: i16 = match i % 4 {
            0 => i16::MIN, // nodata = -32768 -> dst_nd = 0u8
            1 => -5,
            2 => 0,
            _ => 12,
        };
        d_i16.extend_from_slice(&v.to_le_bytes());
    }
    let nd_imin = NodataValue::from_int(Dtype::I16, i16::MIN as i64);
    let (enc_di16, _) = encode_array(
        &d_i16,
        Dtype::I16,
        &[8, 8],
        &EncodeConfig {
            nodata: nd_imin,
            tolerance: lpcodec::Tolerance::Absolute { max_error: 4.0 },
            dither: lpcodec::DitherMode::Seeded([1, 2, 3, 4]),
            ..EncodeConfig::default()
        },
    )
    .unwrap();
    let dec_u8 = decode_array_as(&enc_di16, n, DecodeOutputSpec::new(Dtype::U8)).unwrap();
    for i in 0..n {
        if i % 4 == 0 {
            assert_eq!(dec_u8.data[i], 0u8);
        } else {
            assert_ne!(dec_u8.data[i], 0u8, "active-dither wide rail collided with dst_nd=0 at i={i}");
        }
    }
}

#[test]
fn adversarial_option_data_combinations_roundtrip_and_rejections() {
    use lpcodec::{
        DitherMode, Rev0Dtype, Tolerance, ValidRange, decode_array_rev0,
        encode_packed_array_rev0, encode_subchunk_frame_at_index, mux_subchunk_frames,
        reencode_preserving_dither,
    };

    // 1. Packed `IntBits(4)` / `IntBits(6)` rejects float-only tolerances, enforces lossy bounds +
    //    `preserve_zero_in_lossy` + `ValidRange`, and supports `reencode_preserving_dither`!
    let packed_i4 = vec![0x10u8, 0x32, 0xFE, 0xDC]; // [0, 1, 2, 3, -2, -1, -4, -3]
    for bad_tol in [
        Tolerance::Relative { keepbits: 2 },
        Tolerance::RelativeUnsignedZero { keepbits: 2 },
        Tolerance::AbsAndRel {
            max_abs_error: 1.0,
            keepbits: 2,
        },
        Tolerance::LosslessUnsignedZero,
    ] {
        let mut bad_cfg = EncodeConfig::default();
        bad_cfg.tolerance = bad_tol;
        assert!(matches!(
            encode_packed_array_rev0(&packed_i4, Rev0Dtype::IntBits(4), &[2, 4], &bad_cfg),
            Err(LpcodecError::InvalidConfig(_))
        ));
    }

    let mut cfg_i4 = EncodeConfig::with_effort(Effort::Fast);
    cfg_i4.tolerance = Tolerance::Absolute { max_error: 2.0 };
    cfg_i4.dither = DitherMode::Seeded([9, 8, 7, 6]);
    cfg_i4.preserve_zero_in_lossy = true;
    cfg_i4.subchunk_shape = Some(vec![1, 4]);
    let (enc_i4, _) =
        encode_packed_array_rev0(&packed_i4, Rev0Dtype::IntBits(4), &[2, 4], &cfg_i4).unwrap();
    let dec_i4 = decode_array_rev0(&enc_i4, 8).unwrap();
    assert_eq!(dec_i4.data[0] & 0x0F, 0, "preserve_zero_in_lossy must keep nibble 0 exact");

    let mut retile_cfg = EncodeConfig::with_effort(Effort::Best);
    retile_cfg.subchunk_shape = Some(vec![2, 4]);
    let (re_i4, _) = reencode_preserving_dither(&enc_i4, 8, &retile_cfg).unwrap();
    let dec_re_i4 = decode_array_rev0(&re_i4, 8).unwrap();
    assert_eq!(dec_re_i4.data, dec_i4.data, "reencode on IntBits(4) must be zero-drift");

    // 2. `encode_subchunk_frame_at_index` rejects empty frames, enforces tight
    //    `SeededWithRelative` `1 / (2^(keepbits+1) + 1)` bound, and `mux_subchunk_frames` prevents
    //    origin-0 dither aliasing, out-of-order muxing, and standalone decode of non-zero dithered frames!
    assert!(matches!(
        encode_subchunk_frame_at_index(&[], Rev0Dtype::I16, &[0, 8], 0, &EncodeConfig::default()),
        Err(LpcodecError::InvalidConfig(_))
    ));

    let ones_f32: Vec<u8> = [1.0f32; 64].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut rel_frame_cfg = EncodeConfig::with_effort(Effort::Default);
    rel_frame_cfg.tolerance = Tolerance::Relative { keepbits: 2 }; // strict limit = 1 / 9
    rel_frame_cfg.dither = DitherMode::SeededWithRelative([123, 456, 789, 1011]);
    let sf0 = encode_subchunk_frame_at_index(&ones_f32, Rev0Dtype::F32, &[64], 0, &rel_frame_cfg)
        .unwrap();
    let sf1 = encode_subchunk_frame_at_index(&ones_f32, Rev0Dtype::F32, &[64], 1, &rel_frame_cfg)
        .unwrap();
    let sf2 = encode_subchunk_frame_at_index(&ones_f32, Rev0Dtype::F32, &[64], 2, &rel_frame_cfg)
        .unwrap();
    // Non-zero dithered streaming frame envelope cannot be decoded standalone as origin-0:
    assert!(decode_array(&sf1, 64).is_err());
    // Out-of-order or duplicate frame indices must be rejected by `mux_subchunk_frames`:
    assert!(mux_subchunk_frames(&[sf0.as_slice(), sf2.as_slice(), sf1.as_slice()]).is_err());
    assert!(mux_subchunk_frames(&[sf0.as_slice(), sf0.as_slice()]).is_err());
    // Standalone `encode_array` dithered frames (which all have origin 0) cannot be muxed at index >= 1:
    let (plain0, _) = encode_array(&ones_f32, Dtype::F32, &[1, 64], &rel_frame_cfg).unwrap();
    let (plain1, _) = encode_array(&ones_f32, Dtype::F32, &[1, 64], &rel_frame_cfg).unwrap();
    assert!(mux_subchunk_frames(&[plain0.as_slice(), plain1.as_slice()]).is_err());

    let mux_rel =
        mux_subchunk_frames(&[sf0.as_slice(), sf1.as_slice(), sf2.as_slice()]).unwrap();
    let dec_mux_rel = decode_array(&mux_rel, 192).unwrap();
    for b in dec_mux_rel.data.chunks_exact(4) {
        let y = f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64;
        assert!(
            (y - 1.0).abs() * 9.0 <= 1.0 + 1e-12,
            "SeededWithRelative frame exceeded 1/9 bound: y={y}"
        );
    }

    // 3. Float `preserve_zero_in_lossy = true` on 100%-zero arrays (preserving `-0.0` vs `+0.0`),
    //    categorical-majority arrays (`[999, 999, 999, 0.0]`), `+0.0` `nodata` alongside `-0.0`,
    //    and `reencode_preserving_dither` preserving sparse zeros without bloat:
    let all_signed_zeros: Vec<u8> = [0.0f32, -0.0f32, 0.0f32, -0.0f32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut pz_cfg = EncodeConfig::with_effort(Effort::Default);
    pz_cfg.tolerance = Tolerance::Absolute { max_error: 0.5 };
    pz_cfg.dither = DitherMode::Seeded([1, 2, 3, 4]);
    pz_cfg.preserve_zero_in_lossy = true;
    let (enc_pz, _) = encode_array(&all_signed_zeros, Dtype::F32, &[4], &pz_cfg).unwrap();
    let dec_pz = decode_array(&enc_pz, 4).unwrap();
    assert_eq!(dec_pz.data, all_signed_zeros, "preserve_zero_in_lossy + signed zero must keep +/-0.0 bit-exact");

    pz_cfg.preserve_signed_zero = Some(false);
    let (enc_pz_uz, _) = encode_array(&all_signed_zeros, Dtype::F32, &[4], &pz_cfg).unwrap();
    let dec_pz_uz = decode_array(&enc_pz_uz, 4).unwrap();
    assert_eq!(dec_pz_uz.data, vec![0u8; 16], "preserve_signed_zero=false must canonicalize -0.0 -> +0.0");

    // When `+0.0` IS `nodata = Bits(0)`, valid `-0.0` must NOT canonicalize into false `nodata = +0.0`!
    let mut uz_nd0 = EncodeConfig::default();
    uz_nd0.tolerance = Tolerance::LosslessUnsignedZero;
    uz_nd0.nodata = NodataValue::Bits(0);
    let (enc_nd0, _) = encode_array(&all_signed_zeros, Dtype::F32, &[4], &uz_nd0).unwrap();
    let dec_nd0 = decode_array(&enc_nd0, 4).unwrap();
    assert_eq!(dec_nd0.data, all_signed_zeros);

    let cat_maj: Vec<u8> = [999.0f32, 999.0f32, 999.0f32, 0.0f32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut cat_pz = EncodeConfig::with_effort(Effort::Default);
    cat_pz.tolerance = Tolerance::Absolute { max_error: 0.5 };
    cat_pz.dither = DitherMode::Seeded([5, 6, 7, 8]);
    cat_pz.preserve_zero_in_lossy = true;
    cat_pz.categorical_values = vec![999.0f32.to_bits() as u64];
    let (enc_cat_pz, _) = encode_array(&cat_maj, Dtype::F32, &[4], &cat_pz).unwrap();
    let dec_cat_pz = decode_array(&enc_cat_pz, 4).unwrap();
    assert_eq!(dec_cat_pz.data, cat_maj);

    // Sparse background zero MRI-like array: `reencode_preserving_dither` restores `preserve_zero_in_lossy`!
    let mut sparse_bg = Vec::with_capacity(1024 * 4);
    for i in 0..1024usize {
        let v: f32 = if i < 768 { 0.0 } else { 100.0 + (i as f32) * 0.25 };
        sparse_bg.extend_from_slice(&v.to_le_bytes());
    }
    let mut bg_cfg = EncodeConfig::with_effort(Effort::Fast);
    bg_cfg.tolerance = Tolerance::Absolute { max_error: 0.5 };
    bg_cfg.dither = DitherMode::Seeded([42, 0, 0, 0]);
    bg_cfg.preserve_zero_in_lossy = true;
    bg_cfg.subchunk_shape = Some(vec![256]);
    let (enc_bg, _) = encode_array(&sparse_bg, Dtype::F32, &[1024], &bg_cfg).unwrap();
    let mut re_bg_cfg = EncodeConfig::with_effort(Effort::Best);
    re_bg_cfg.subchunk_shape = Some(vec![512]); // Note: preserve_zero_in_lossy left false on re_bg_cfg!
    let (re_bg, _) = reencode_preserving_dither(&enc_bg, 1024, &re_bg_cfg).unwrap();
    assert_eq!(decode_array(&re_bg, 1024).unwrap().data, decode_array(&enc_bg, 1024).unwrap().data);
    assert!(
        re_bg.len() <= enc_bg.len() + 64,
        "reencode lost background zero mask and bloated: {} vs {} bytes",
        re_bg.len(),
        enc_bg.len()
    );

    // 4. `ValidRange` edge cases: `BoundsBits(None, None)`, `min = 2^63` on `i64::MAX`, `max = -0.0`, and `Lossless + NonNegative` on `[-0.0]`:
    let zero_f32 = 0.0f32.to_le_bytes();
    let mut bad_empty_bounds = EncodeConfig::default();
    bad_empty_bounds.valid_range = ValidRange::BoundsBits {
        min_f64_bits: None,
        max_f64_bits: None,
    };
    assert!(matches!(
        encode_array(&zero_f32, Dtype::F32, &[1], &bad_empty_bounds),
        Err(LpcodecError::InvalidConfig(_))
    ));

    let i64_max_bytes = i64::MAX.to_le_bytes();
    let mut vr_2p63 = EncodeConfig::default();
    vr_2p63.valid_range = ValidRange::at_least(9_223_372_036_854_775_808.0); // 2^63 > i64::MAX!
    assert!(matches!(
        encode_array(&i64_max_bytes, Dtype::I64, &[1], &vr_2p63),
        Err(LpcodecError::InvalidConfig(_))
    ));

    let mut vr_neg_zero_hi = EncodeConfig::default();
    vr_neg_zero_hi.tolerance = Tolerance::Absolute { max_error: 1.0 };
    vr_neg_zero_hi.dither = DitherMode::Seeded([1, 1, 1, 1]);
    vr_neg_zero_hi.valid_range = ValidRange::between(0.0, -0.0);
    let (enc_z0, _) = encode_array(&zero_f32, Dtype::F32, &[1], &vr_neg_zero_hi).unwrap();
    assert_eq!(decode_array(&enc_z0, 1).unwrap().data, zero_f32);

    let neg_zero_f32 = (-0.0f32).to_le_bytes();
    let mut ll_nn = EncodeConfig::default();
    ll_nn.valid_range = ValidRange::NonNegative;
    assert!(matches!(
        encode_array(&neg_zero_f32, Dtype::F32, &[1], &ll_nn),
        Err(LpcodecError::InvalidConfig(_))
    ));

    // 5. Out-of-width & float-NaN `categorical_values`, invalid `NodataValue`, wrong-rank `max_subchunk_shape`,
    //    `subchunk_target_elems == 0`, malformed `ValidRange` (even on empty arrays), contradictory
    //    `(Tolerance, preserve_signed_zero)`, lossy `config.tolerance` on heteroscedastic/sigma-map,
    //    and mismatched `subchunk_shape` on `encode_subchunk_frame_at_index`:
    let i16_sample = 42i16.to_le_bytes();
    let mut bad_cat_w = EncodeConfig::default();
    bad_cat_w.categorical_values = vec![0x1_0000];
    assert!(matches!(
        encode_array(&i16_sample, Dtype::I16, &[1], &bad_cat_w),
        Err(LpcodecError::InvalidConfig(_))
    ));

    let mut bad_cat_nan = EncodeConfig::default();
    bad_cat_nan.categorical_values = vec![f32::NAN.to_bits() as u64];
    assert!(matches!(
        encode_array(&zero_f32, Dtype::F32, &[1], &bad_cat_nan),
        Err(LpcodecError::InvalidConfig(_))
    ));

    // Out-of-width `NodataValue::Bits` and `NodataValue::FloatNaN` on integer dtypes MUST fail:
    let mut oow_nd = EncodeConfig::default();
    oow_nd.nodata = NodataValue::Bits(256); // > u8::MAX -> InvalidConfig!
    assert!(matches!(
        encode_array(&[0u8, 1, 2, 255], Dtype::U8, &[4], &oow_nd),
        Err(LpcodecError::InvalidConfig(_))
    ));
    let mut nan_on_int = EncodeConfig::default();
    nan_on_int.nodata = NodataValue::FloatNaN;
    assert!(matches!(
        encode_array(&i16_sample, Dtype::I16, &[1], &nan_on_int),
        Err(LpcodecError::InvalidConfig(_))
    ));
    assert!(matches!(
        encode_packed_array_rev0(&packed_i4, Rev0Dtype::IntBits(4), &[2, 4], &nan_on_int),
        Err(LpcodecError::InvalidConfig(_))
    ));
    let mut oow_nd_i4 = EncodeConfig::default();
    oow_nd_i4.nodata = NodataValue::Bits(0x10); // > 4-bit width mask 0xF
    assert!(matches!(
        encode_packed_array_rev0(&packed_i4, Rev0Dtype::IntBits(4), &[2, 4], &oow_nd_i4),
        Err(LpcodecError::InvalidConfig(_))
    ));

    // `subchunk_target_elems == 0` MUST fail across all encoders:
    let mut zero_target = EncodeConfig::default();
    zero_target.subchunk_target_elems = 0;
    assert!(matches!(
        encode_array(&[0u8; 4], Dtype::U8, &[4], &zero_target),
        Err(LpcodecError::InvalidConfig(_))
    ));
    assert!(matches!(
        encode_packed_array_rev0(&packed_i4, Rev0Dtype::IntBits(4), &[2, 4], &zero_target),
        Err(LpcodecError::InvalidConfig(_))
    ));

    // Malformed `ValidRange` MUST fail upfront even on empty (`shape = &[0]`) arrays:
    for bad_vr in [
        ValidRange::BoundsBits {
            min_f64_bits: None,
            max_f64_bits: None,
        },
        ValidRange::BoundsBits {
            min_f64_bits: Some(f64::NAN.to_bits()),
            max_f64_bits: None,
        },
        ValidRange::BoundsBits {
            min_f64_bits: Some(f64::NEG_INFINITY.to_bits()),
            max_f64_bits: Some(1.0f64.to_bits()),
        },
        ValidRange::between(10.0, 5.0),
        ValidRange::raw_bounds(None, None),
        ValidRange::raw_bounds(Some(0x1_0000_0000), None), // > f32 width
        ValidRange::raw_bounds(Some(f32::NAN.to_bits() as u64), None),
        ValidRange::raw_bounds(
            Some(5.0f32.to_bits() as u64),
            Some(1.0f32.to_bits() as u64),
        ),
    ] {
        let mut bad_vr_cfg = EncodeConfig::default();
        bad_vr_cfg.valid_range = bad_vr;
        assert!(
            matches!(
                encode_array(&[], Dtype::F32, &[0], &bad_vr_cfg),
                Err(LpcodecError::InvalidConfig(_))
            ),
            "expected InvalidConfig on empty F32 array for {bad_vr:?}"
        );
    }
    // `StrictlyPositive` on 1-bit signed `IntBits(1)` (`{-1, 0}`) has no representable value >= 1:
    let mut sp_i1 = EncodeConfig::default();
    sp_i1.valid_range = ValidRange::StrictlyPositive;
    assert!(matches!(
        encode_packed_array_rev0(&[], Rev0Dtype::IntBits(1), &[0], &sp_i1),
        Err(LpcodecError::InvalidConfig(_))
    ));

    // Contradictory `(Tolerance, preserve_signed_zero)` pairs MUST fail:
    for (tol, psz) in [
        (Tolerance::Lossless, Some(false)),
        (Tolerance::LosslessUnsignedZero, Some(true)),
        (Tolerance::Relative { keepbits: 4 }, Some(false)),
        (Tolerance::RelativeUnsignedZero { keepbits: 4 }, Some(true)),
    ] {
        let mut bad_sz = EncodeConfig::default();
        bad_sz.tolerance = tol;
        bad_sz.preserve_signed_zero = psz;
        assert!(
            matches!(
                encode_array(&zero_f32, Dtype::F32, &[1], &bad_sz),
                Err(LpcodecError::InvalidConfig(_))
            ),
            "expected InvalidConfig for ({tol:?}, {psz:?})"
        );
    }

    // Scalar lossy `config.tolerance` passed to heteroscedastic / sigma-map encoders MUST fail:
    let err_1 = 0.5f64.to_bits().to_le_bytes();
    for bad_het_tol in [
        Tolerance::Absolute { max_error: 0.1 },
        Tolerance::Relative { keepbits: 8 },
        Tolerance::RelativeUnsignedZero { keepbits: 8 },
        Tolerance::AbsAndRel {
            max_abs_error: 0.1,
            keepbits: 8,
        },
    ] {
        let mut bad_het_cfg = EncodeConfig::default();
        bad_het_cfg.tolerance = bad_het_tol;
        assert!(matches!(
            lpcodec::encode_array_heteroscedastic(&zero_f32, Dtype::F32, &[1], &bad_het_cfg, &err_1, &[1]),
            Err(LpcodecError::InvalidConfig(_))
        ));
        assert!(matches!(
            lpcodec::encode_array_noise_sigma_map(&zero_f32, Dtype::F32, &[1], &bad_het_cfg, &err_1, &[1], 1.0),
            Err(LpcodecError::InvalidConfig(_))
        ));
    }

    // `Tolerance::LosslessUnsignedZero` + `preserve_signed_zero == None` on heteroscedastic /
    // sigma-map encoders (including `0.0` lossless map + `categorical_values`) MUST succeed AND
    // canonicalize non-categorical `-0.0f32` -> `+0.0f32` without falling back to uncanonicalized raw:
    let nz_and_cat: Vec<u8> = [-0.0f32, 42.0f32, 1.5f32, -0.0f32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let zero_err_map = 0.0f64.to_bits().to_le_bytes();
    let mut het_luz = EncodeConfig::default();
    het_luz.tolerance = Tolerance::LosslessUnsignedZero;
    het_luz.preserve_signed_zero = None;
    het_luz.categorical_values = vec![42.0f32.to_bits() as u64];
    let (enc_het_luz, _) =
        lpcodec::encode_array_heteroscedastic(&nz_and_cat, Dtype::F32, &[4], &het_luz, &zero_err_map, &[1])
            .unwrap();
    let dec_het_luz = decode_array(&enc_het_luz, 4).unwrap();
    assert_eq!(
        u32::from_le_bytes(dec_het_luz.data[0..4].try_into().unwrap()),
        0u32
    );
    assert_eq!(
        u32::from_le_bytes(dec_het_luz.data[4..8].try_into().unwrap()),
        42.0f32.to_bits()
    );
    assert_eq!(
        u32::from_le_bytes(dec_het_luz.data[12..16].try_into().unwrap()),
        0u32
    );

    // Invalid `Absolute` / `AbsAndRel` `f64` bounds on empty packed arrays and `reencode_preserving_dither`
    // MUST fail upfront rather than vacuously succeeding on `shape = &[0]`:
    let (empty_u8_enc, _) = encode_array(&[], Dtype::U8, &[0], &EncodeConfig::default()).unwrap();
    for bad_abs in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad_abs_cfg = EncodeConfig::default();
        bad_abs_cfg.tolerance = Tolerance::Absolute { max_error: bad_abs };
        assert!(matches!(
            encode_packed_array_rev0(&[], Rev0Dtype::IntBits(4), &[0], &bad_abs_cfg),
            Err(LpcodecError::InvalidConfig(_))
        ));
        assert!(matches!(
            reencode_preserving_dither(&empty_u8_enc, 0, &bad_abs_cfg),
            Err(LpcodecError::InvalidConfig(_))
        ));
        let mut bad_ar_cfg = EncodeConfig::default();
        bad_ar_cfg.tolerance = Tolerance::AbsAndRel {
            max_abs_error: bad_abs,
            keepbits: 4,
        };
        assert!(matches!(
            encode_packed_array_rev0(&[], Rev0Dtype::F32, &[0], &bad_ar_cfg),
            Err(LpcodecError::InvalidConfig(_))
        ));
    }

    // Mismatched `subchunk_shape` on `encode_subchunk_frame_at_index` MUST fail:
    let mut bad_frame_sc = EncodeConfig::default();
    bad_frame_sc.subchunk_shape = Some(vec![1, 32]); // != [1, 64]
    assert!(matches!(
        encode_subchunk_frame_at_index(&ones_f32, Rev0Dtype::F32, &[64], 0, &bad_frame_sc),
        Err(LpcodecError::InvalidConfig(_))
    ));

    let mut bad_msc = EncodeConfig::default();
    bad_msc.max_subchunk_shape = Some(vec![4, 4, 4]); // rank 3 != shape rank 2!
    assert!(matches!(
        encode_array(&[0u8; 16], Dtype::U8, &[4, 4], &bad_msc),
        Err(LpcodecError::InvalidConfig(_))
    ));
}



