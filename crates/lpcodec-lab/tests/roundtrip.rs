use lpcodec_lab::bitstream::{BitReader, BitWriter};
use lpcodec_lab::subexp::{
    best_signed_subexp_k, read_signed_subexp, read_unsigned_subexp, sign_extend, signed_bit_depth,
    signed_subexp_len, write_signed_subexp, write_unsigned_subexp,
};
use lpcodec_lab::{
    ChannelMode, DeltaPolicy, DimPlan, Dtype, EncodeConfig, FloatMode, KalmanMaMode, LpcodecError,
    MaskCoding, NodataValue, OrderStrategy, ShadowMode, decode_array, encode_array,
};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

#[test]
fn subexp_signed_and_unsigned_all_widths() {
    let widths = [1u32, 2, 3, 5, 8, 12, 16, 24, 32, 48, 64];
    for &w in &widths {
        let lo = if w == 64 { i64::MIN } else { -(1i64 << (w - 1)) };
        let hi = if w == 64 { i64::MAX } else { (1i64 << (w - 1)) - 1 };
        let mut vals = vec![0i64, -1, lo, hi];
        if w >= 2 {
            vals.extend_from_slice(&[1, -2]);
        }
        if w >= 4 {
            vals.extend_from_slice(&[3, -4, 7, -8]);
        }
        let mut rng = Rng::new(0x1234_5678 ^ w as u64);
        for _ in 0..20 {
            vals.push(sign_extend(rng.next_u64(), w));
        }

        let ks: Vec<u32> = if w <= 16 {
            (0..w).collect()
        } else {
            vec![0, 1, 3, 7, w / 2, w - 2, w - 1]
        };
        for &k in &ks {
            let mut writer = BitWriter::new();
            let mut expected_bits = 0usize;
            for &v in &vals {
                let d = signed_bit_depth(v).min(w);
                expected_bits += signed_subexp_len(d, k, w) as usize;
                write_signed_subexp(&mut writer, v, k, w);
            }
            assert_eq!(writer.bit_len(), expected_bits, "w={w}, k={k}");
            let buf = writer.finish();
            let mut reader = BitReader::new(&buf);
            for &v in &vals {
                let dec = read_signed_subexp(&mut reader, k, w).expect("decode failed");
                assert_eq!(dec, v, "mismatch for w={w}, k={k}, v={v}");
            }
            assert_eq!(reader.bits_read(), expected_bits);
        }

        // Unsigned round-trip for widths >= 2.
        let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
        let uvals = [0u64, 1, 2, 3, 7 & mask, mask >> 1, mask];
        for &k in &ks {
            let mut writer = BitWriter::new();
            for &v in &uvals {
                write_unsigned_subexp(&mut writer, v & mask, k, w);
            }
            let buf = writer.finish();
            let mut reader = BitReader::new(&buf);
            for &v in &uvals {
                let dec = read_unsigned_subexp(&mut reader, k, w).expect("unsigned decode");
                assert_eq!(dec, v & mask, "unsigned mismatch w={w}, k={k}");
            }
        }
    }
}

#[test]
fn best_subexp_k_matches_bruteforce() {
    let mut rng = Rng::new(0xdead_beef_cafe);
    for &w in &[4u32, 8, 16, 32, 64] {
        for &k_min in &[0u32, 1, 3, w.saturating_sub(1)] {
            let mut counts = vec![0u64; (w + 1) as usize];
            for c in &mut counts {
                *c = rng.next_u64() % 50;
            }
            let (opt_k, opt_bits) = best_signed_subexp_k(&counts, w, k_min);
            let mut bf_bits = u64::MAX;
            for k in k_min..w {
                let bits: u64 = counts
                    .iter()
                    .enumerate()
                    .map(|(d, &c)| c * signed_subexp_len(d as u32, k, w) as u64)
                    .sum();
                bf_bits = bf_bits.min(bits);
            }
            assert_eq!(opt_bits, bf_bits, "w={w}, k_min={k_min}, opt_k={opt_k}");
            let check_opt: u64 = counts
                .iter()
                .enumerate()
                .map(|(d, &c)| c * signed_subexp_len(d as u32, opt_k, w) as u64)
                .sum();
            assert_eq!(check_opt, bf_bits);
        }
    }
}

#[test]
fn all_integer_dtypes_roundtrip_with_extremes_and_nodata() {
    let shape = [6, 5, 7];
    let n: usize = shape.iter().product();

    let cases: &[(Dtype, NodataValue)] = &[
        (Dtype::I8, NodataValue::from_int(Dtype::I8, -128)),
        (Dtype::U8, NodataValue::from_int(Dtype::U8, 255)),
        (Dtype::I16, NodataValue::from_int(Dtype::I16, -9999)),
        (Dtype::U16, NodataValue::from_int(Dtype::U16, 65535)),
        (Dtype::I32, NodataValue::from_int(Dtype::I32, i32::MAX as i64)),
        (Dtype::U32, NodataValue::None),
        (Dtype::I64, NodataValue::from_int(Dtype::I64, i64::MIN)),
        (Dtype::U64, NodataValue::None),
    ];

    for &(dtype, nodata) in cases {
        let bw = dtype.byte_width();
        let mut raw = vec![0u8; n * bw];
        let mut rng = Rng::new(0x1111_2222 ^ dtype.to_id() as u64);
        for i in 0..n {
            let v: u64 = if i % 7 == 0 {
                match nodata {
                    NodataValue::Bits(b) => b,
                    _ => rng.next_u64(),
                }
            } else if i == 1 {
                0
            } else if i == 2 {
                u64::MAX
            } else {
                // Smooth-ish signal with occasional wraparound jumps
                ((i as i64 * 17 - 100) + ((rng.next_u64() % 9) as i64 - 4)) as u64
            };
            let off = i * bw;
            let bytes = v.to_le_bytes();
            raw[off..off + bw].copy_from_slice(&bytes[..bw]);
        }

        for shadow in [
            ShadowMode::ZeroReset,
            ShadowMode::FreeRunDamped,
            ShadowMode::FreeRunKalman,
            ShadowMode::DeltaOnlyFreeRun,
            ShadowMode::ResidualOnlyFreeRun,
            ShadowMode::ResidualOnlyKalman,
            ShadowMode::ResidualOnlyHoldReentry,
            ShadowMode::ShortGapKalman,
        ] {
            for order in [
                OrderStrategy::Fixed(DimPlan::identity(3)),
                OrderStrategy::GreedyCorr,
                OrderStrategy::GreedyForward,
                OrderStrategy::Exhaustive,
            ] {
                let cfg = EncodeConfig {
                    nodata,
                    shadow_mode: shadow,
                    order_strategy: order,
                    subchunk_target_elems: 64,
                    ..EncodeConfig::default()
                };
                let (enc, _) = encode_array(&raw, dtype, &shape, &cfg).expect("encode");
                let dec = decode_array(&enc, n).expect("decode");
                assert_eq!(dec.dtype, dtype);
                assert_eq!(dec.shape, shape);
                assert_eq!(dec.data, raw, "roundtrip failed for {dtype:?} {shadow:?}");
            }
        }
    }
}

#[test]
fn float_bit_exact_special_values_and_noncanonical_nans() {
    let shape = [4, 6, 5];
    let n: usize = shape.iter().product();

    // f32 with +0.0, -0.0, subnormals, zero-crossings, +-Inf, canonical NaN, and non-canonical NaN payloads!
    let mut f32_bits = Vec::with_capacity(n);
    for i in 0..n {
        let b = match i % 15 {
            0 => 0.0f32.to_bits(),
            1 => (-0.0f32).to_bits(),
            2 => f32::NAN.to_bits(),        // canonical qNaN
            3 => 0x7fc0_1234u32,            // positive payload qNaN
            4 => 0xffc0_0001u32,            // negative payload qNaN
            5 => 0x7f80_0001u32,            // signaling NaN
            6 => f32::INFINITY.to_bits(),
            7 => f32::NEG_INFINITY.to_bits(),
            8 => 1u32,                      // smallest positive subnormal
            9 => 0x8000_0001u32,            // smallest negative subnormal
            _ => (((i as f32) - 40.0) * 0.0025).to_bits(),
        };
        f32_bits.push(b);
    }
    let raw_f32: Vec<u8> = f32_bits.iter().flat_map(|b| b.to_le_bytes()).collect();

    for mode in [
        FloatMode::TotalOrder,
        FloatMode::TotalOrderTz,
        FloatMode::TotalOrderTzSqueeze,
    ] {
        for nodata in [NodataValue::None, NodataValue::FloatNaN] {
            let cfg = EncodeConfig {
                nodata,
                float_mode: mode,
                subchunk_target_elems: 40,
                ..EncodeConfig::default()
            };
            let (enc, _) = encode_array(&raw_f32, Dtype::F32, &shape, &cfg).expect("encode f32");
            let dec = decode_array(&enc, n).expect("decode f32");
            assert_eq!(dec.data, raw_f32, "f32 bit-exact mismatch {mode:?} {nodata:?}");
        }
    }

    // f64 bit-exact including zero crossings without subnormals (exercises E_min squeeze).
    let mut f64_raw = Vec::with_capacity(n * 8);
    for i in 0..n {
        let v: f64 = if i % 9 == 0 {
            f64::NAN
        } else if i % 11 == 0 {
            -0.0
        } else {
            ((i as f64) - 60.0) * 0.125
        };
        f64_raw.extend_from_slice(&v.to_le_bytes());
    }
    let cfg = EncodeConfig {
        nodata: NodataValue::FloatNaN,
        float_mode: FloatMode::TotalOrderTzSqueeze,
        subchunk_target_elems: 64,
        ..EncodeConfig::default()
    };
    let (enc, _) = encode_array(&f64_raw, Dtype::F64, &shape, &cfg).expect("encode f64");
    let dec = decode_array(&enc, n).expect("decode f64");
    assert_eq!(dec.data, f64_raw, "f64 bit-exact mismatch");
}

#[test]
fn float_bounded_error_modes_respect_bounds() {
    let shape = [16, 16];
    let n = 256;
    let mut vals = Vec::with_capacity(n);
    for y in 0..16 {
        for x in 0..16 {
            if (x + y) % 13 == 0 {
                vals.push(f32::NAN);
            } else {
                vals.push(280.0 + (y as f32) * 0.37 + (x as f32) * 0.19 - 2.5);
            }
        }
    }
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Relative BitRound(keepbits = 10)
    let cfg_br = EncodeConfig {
        nodata: NodataValue::FloatNaN,
        float_mode: FloatMode::BitRound { keepbits: 10 },
        ..EncodeConfig::default()
    };
    let (enc_br, _) = encode_array(&raw, Dtype::F32, &shape, &cfg_br).unwrap();
    let dec_br = decode_array(&enc_br, n).unwrap();
    for i in 0..n {
        let orig = vals[i];
        let got = f32::from_le_bytes(dec_br.data[i * 4..i * 4 + 4].try_into().unwrap());
        if orig.is_nan() {
            assert!(got.is_nan());
        } else {
            let rel = (got - orig).abs() / orig.abs().max(1e-12);
            assert!(rel <= 2f32.powi(-10), "BitRound relative error too high: {rel}");
        }
    }

    // Uniform absolute quantization (step = 0.01)
    let step = 0.01;
    let cfg_q = EncodeConfig {
        nodata: NodataValue::FloatNaN,
        float_mode: FloatMode::UniformQuant { step },
        ..EncodeConfig::default()
    };
    let (enc_q, _) = encode_array(&raw, Dtype::F32, &shape, &cfg_q).unwrap();
    let dec_q = decode_array(&enc_q, n).unwrap();
    for i in 0..n {
        let orig = vals[i];
        let got = f32::from_le_bytes(dec_q.data[i * 4..i * 4 + 4].try_into().unwrap());
        if orig.is_nan() {
            assert!(got.is_nan());
        } else {
            let err = (got as f64 - orig as f64).abs();
            assert!(err <= step * 0.5 + 1e-4, "UniformQuant error too high: {err}");
        }
    }
}

#[test]
fn contiguous_flattenings_and_all_modes_roundtrip() {
    let shape = [3, 4, 5, 4];
    let n: usize = shape.iter().product();
    let mut raw = Vec::with_capacity(n * 2);
    for i in 0..n {
        let v: i16 = if i % 19 == 0 {
            -9999
        } else {
            ((i as i32 * 31) % 2000 - 1000) as i16
        };
        raw.extend_from_slice(&v.to_le_bytes());
    }

    for plan in DimPlan::contiguous_flattenings(4) {
        for delta in [DeltaPolicy::DeltaOnce, DeltaPolicy::NoDelta, DeltaPolicy::Auto] {
            for ch in [ChannelMode::Off, ChannelMode::Auto, ChannelMode::Force] {
                for mask_c in [
                    MaskCoding::RawBits,
                    MaskCoding::Rlc,
                    MaskCoding::XorRlc,
                    MaskCoding::Auto,
                ] {
                    let cfg = EncodeConfig {
                        nodata: NodataValue::from_int(Dtype::I16, -9999),
                        order_strategy: OrderStrategy::Fixed(plan.clone()),
                        delta_policy: delta,
                        channel_mode: ch,
                        mask_coding: mask_c,
                        coef_shift: 4,
                        k_min: 0,
                        subchunk_target_elems: 120,
                        ..EncodeConfig::default()
                    };
                    let (enc, _) = encode_array(&raw, Dtype::I16, &shape, &cfg).unwrap();
                    let dec = decode_array(&enc, n).unwrap();
                    assert_eq!(dec.data, raw, "failed plan={} delta={delta:?} ch={ch:?}", plan.label());
                }
            }
        }
    }
}

#[test]
fn edge_shapes_all_nodata_and_constant_subchunks() {
    // All-nodata
    let shape = [4, 4];
    let raw_nd: Vec<u8> = vec![-9999i16; 16]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let cfg = EncodeConfig {
        nodata: NodataValue::from_int(Dtype::I16, -9999),
        ..EncodeConfig::default()
    };
    let (enc, stats) = encode_array(&raw_nd, Dtype::I16, &shape, &cfg).unwrap();
    assert_eq!(stats.mode_all_nodata, 1);
    let dec = decode_array(&enc, 16).unwrap();
    assert_eq!(dec.data, raw_nd);

    // Constant with partial nodata
    let mut const_vals = vec![42i16; 16];
    const_vals[3] = -9999;
    const_vals[11] = -9999;
    let raw_c: Vec<u8> = const_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (enc_c, stats_c) = encode_array(&raw_c, Dtype::I16, &shape, &cfg).unwrap();
    assert_eq!(stats_c.mode_constant, 1);
    let dec_c = decode_array(&enc_c, 16).unwrap();
    assert_eq!(dec_c.data, raw_c);

    // Length-1 axes & empty dimension
    let raw_1: Vec<u8> = 123i16.to_le_bytes().to_vec();
    let (enc_1, _) = encode_array(&raw_1, Dtype::I16, &[1, 1, 1], &cfg).unwrap();
    assert_eq!(decode_array(&enc_1, 1).unwrap().data, raw_1);

    let (enc_0, _) = encode_array(&[], Dtype::I16, &[4, 0, 3], &cfg).unwrap();
    let dec_0 = decode_array(&enc_0, 0).unwrap();
    assert_eq!(dec_0.shape, vec![4, 0, 3]);
    assert!(dec_0.data.is_empty());
}

#[test]
fn untrusted_input_safety_no_panics_and_element_limit() {
    let shape = [8, 8];
    let raw: Vec<u8> = (0..64i16).flat_map(|v| v.to_le_bytes()).collect();
    let cfg = EncodeConfig::default();
    let (enc, _) = encode_array(&raw, Dtype::I16, &shape, &cfg).unwrap();

    // Respect max_elements limit before allocating.
    assert!(matches!(
        decode_array(&enc, 10),
        Err(LpcodecError::ElementLimitExceeded { .. })
    ));

    // Every truncated prefix must cleanly return Err (never panic!).
    for cut in 0..enc.len() {
        let _ = decode_array(&enc[..cut], 1024);
    }

    // Mutated random buffers must never panic.
    let mut rng = Rng::new(0xface_b00c);
    for _ in 0..200 {
        let mut bad = enc.clone();
        let idx = (rng.next_u64() as usize) % bad.len();
        bad[idx] ^= (rng.next_u64() as u8) | 1;
        let _ = decode_array(&bad, 4096);
    }
}

#[test]
fn smooth_quadratic_curve_with_jump_and_nodata() {
    // Mimics Jason-3 orbital altitude: large ramp + 2nd-order curvature + isolated jump + nodata.
    let n = 1024usize;
    let mut raw = Vec::with_capacity(n * 4);
    for i in 0..n {
        let v: i32 = if i >= 400 && i < 410 {
            i32::MAX
        } else {
            let t = i as i64;
            let jump = if i >= 512 { -5_000_000 } else { 0 };
            (400_000_000 + t * 5000 + (t * t) / 16 + jump) as i32
        };
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let cfg = EncodeConfig {
        nodata: NodataValue::from_int(Dtype::I32, i32::MAX as i64),
        ..EncodeConfig::default()
    };
    let (enc, _) = encode_array(&raw, Dtype::I32, &[n], &cfg).unwrap();
    let dec = decode_array(&enc, n).unwrap();
    assert_eq!(dec.data, raw);
    // Exact 2nd-order difference should achieve strong (>8x) compression on quadratic int32 data.
    assert!(
        raw.len() / enc.len() >= 8,
        "expected >= 8x on quadratic curve, got {:.2}x",
        raw.len() as f64 / enc.len() as f64
    );
}

#[test]
fn audit_regressions_zero_dim_overflow_tile_dos_and_bitround_max() {
    assert_eq!(&lpcodec_lab::MAGIC, b"LPCodecD");

    // 1. Zero-dimension with huge trailing dims must NOT overflow stride computation.
    let mut w = BitWriter::new();
    w.write_aligned_bytes(&lpcodec_lab::MAGIC);
    w.write_bits(Dtype::I16.to_id() as u64, 4);
    w.write_bits(4, 4); // ndim = 4
    w.write_bit(false); // chunk_is_raw = 0
    w.write_bits(0, 2); // nodata = None
    w.write_bits(5, 4); // coef_shift = 6
    w.write_bits(0, 6); // k_min = 0
    w.write_bits(0, 2); // shadow_mode
    w.write_bits(0, 2); // kalman_ma
    w.write_bit(false);
    w.write_bit(false);
    w.write_bit(false);
    w.write_bit(false); // allow_rice
    w.write_bit(false); // lossy_enabled
    w.write_bit(false); // has_dither_key
    // shape = [0, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff]
    w.write_bits(0, 32);
    w.write_bits(0xffff_ffff, 32);
    w.write_bits(0xffff_ffff, 32);
    w.write_bits(0xffff_ffff, 32);
    // sc_shape = [1, 1, 1, 1]
    for _ in 0..4 {
        w.write_bits(1, 32);
    }
    for d in 0..4 {
        w.write_bits(d, 4);
    }
    w.write_bits(4, 4);
    for _ in 0..4 {
        w.write_bits(1, 4);
    }
    let crafted_zero = w.finish();
    let dec = decode_array(&crafted_zero, 1024).expect("zero-elem array should decode safely");
    assert!(dec.data.is_empty());

    // 2. Crafted tile-bomb: shape = [100_000], sc_shape = [1], truncated payload -> immediate Err.
    let mut w2 = BitWriter::new();
    w2.write_aligned_bytes(&lpcodec_lab::MAGIC);
    w2.write_bits(Dtype::U8.to_id() as u64, 4);
    w2.write_bits(1, 4);
    w2.write_bit(false); // chunk_is_raw = 0
    w2.write_bits(0, 2);
    w2.write_bits(3, 4);
    w2.write_bits(0, 6);
    w2.write_bits(0, 2);
    w2.write_bits(0, 2);
    w2.write_bit(false);
    w2.write_bit(false);
    w2.write_bit(false);
    w2.write_bit(false); // allow_rice
    w2.write_bit(false); // lossy_enabled
    w2.write_bit(false); // has_dither_key
    w2.write_bits(100_000, 32);
    w2.write_bits(1, 32);
    w2.write_bits(0, 4);
    w2.write_bits(1, 4);
    w2.write_bits(1, 4);
    w2.write_bit(false); // dir_is_u32
    let crafted_bomb = w2.finish();
    assert!(matches!(
        decode_array(&crafted_bomb, 1_000_000),
        Err(LpcodecError::TruncatedInput)
    ));

    // 3. BitRound near f32::MAX / f64::MAX must stay finite (never overflow to +-Inf).
    let f32_max_vals = [f32::MAX, -f32::MAX, f32::MAX * 0.9999999, f32::INFINITY];
    let raw_f32: Vec<u8> = f32_max_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let cfg = EncodeConfig {
        float_mode: FloatMode::BitRound { keepbits: 8 },
        ..EncodeConfig::default()
    };
    let (enc, _) = encode_array(&raw_f32, Dtype::F32, &[4], &cfg).unwrap();
    let dec = decode_array(&enc, 4).unwrap();
    for i in 0..3 {
        let got = f32::from_le_bytes(dec.data[i * 4..i * 4 + 4].try_into().unwrap());
        assert!(got.is_finite(), "BitRound overflowed finite f32[{i}] to {got}");
    }
    let got_inf = f32::from_le_bytes(dec.data[12..16].try_into().unwrap());
    assert!(got_inf.is_infinite() && got_inf.is_sign_positive());

    // 4. Post-mapped constant BitRound block uses SC_MODE_CONSTANT.
    let near_const: Vec<u8> = (0..64)
        .map(|i| 100.0f32 + (i as f32) * 1e-6)
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let (enc_c, stats_c) = encode_array(&near_const, Dtype::F32, &[64], &cfg).unwrap();
    assert_eq!(stats_c.mode_constant, 1);
    let _ = decode_array(&enc_c, 64).unwrap();
}

#[test]
fn soft_ieee_mul_matches_hardware_and_decimal_float_bit_exact() {
    use lpcodec_lab::float_map::soft_ieee_mul_i64;

    // Verify FPU-free soft_ieee_mul_i64 matches hardware IEEE 754 bit-for-bit across scales & ints.
    for &scale in &[1e-1f64, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 5e-4, 2.5e-3] {
        let sbits64 = scale.to_bits();
        let sbits32 = (scale as f32).to_bits() as u64;
        for q in -2000i64..=2000 {
            let hw64 = ((q as f64) * scale).to_bits();
            let sw64 = soft_ieee_mul_i64(q, sbits64, Dtype::F64);
            assert_eq!(sw64, hw64, "f64 mismatch q={q} scale={scale}");

            let hw32 = ((q as f32) * (scale as f32)).to_bits() as u64;
            let sw32 = soft_ieee_mul_i64(q, sbits32, Dtype::F32);
            assert_eq!(sw32, hw32, "f32 mismatch q={q} scale={scale}");
        }
    }

    // Bit-exact roundtrip on decimal-scaled f64 with NaN, -0.0, +0.0, and 1-ULP perturbations!
    let shape = [8, 16];
    let n = 128usize;
    let mut raw = Vec::with_capacity(n * 8);
    for i in 0..n {
        let bits: u64 = if i % 17 == 0 {
            f64::NAN.to_bits()
        } else if i == 5 {
            (-0.0f64).to_bits()
        } else {
            let base = (((i as i64) * 3 - 150) as f64 * 1e-4).to_bits();
            if i == 11 { base.wrapping_add(1) } else { base }
        };
        raw.extend_from_slice(&bits.to_le_bytes());
    }
    let cfg = EncodeConfig {
        nodata: NodataValue::FloatNaN,
        float_mode: FloatMode::TotalOrderDecimal,
        ..EncodeConfig::default()
    };
    let (enc, _) = encode_array(&raw, Dtype::F64, &shape, &cfg).unwrap();
    let dec = decode_array(&enc, n).unwrap();
    assert_eq!(dec.data, raw, "TotalOrderDecimal bit-exact roundtrip mismatch");
}

#[test]
fn steady_state_kalman_arma_beats_ar2_on_noisy_random_walk() {
    // Classic Local-Level state-space process: x_t = x_{t-1} + w_t (std ~5), y_t = x_t + v_t (std ~60).
    // Steady-state Kalman filter (IMA(1,1)) significantly outperforms pure AR(2) on deltas.
    let n = 4096usize;
    let mut rng = Rng::new(0x55aa_1234_9988);
    let mut rand_tri = |scale: i64| -> i64 {
        let a = (rng.next_u64() % (2 * scale as u64 + 1)) as i64 - scale;
        let b = (rng.next_u64() % (2 * scale as u64 + 1)) as i64 - scale;
        (a + b) / 2
    };
    let mut x = 1000i64;
    let mut raw = Vec::with_capacity(n * 2);
    for _ in 0..n {
        x += rand_tri(8);
        let y = (x + rand_tri(120)).clamp(i16::MIN as i64, i16::MAX as i64) as i16;
        raw.extend_from_slice(&y.to_le_bytes());
    }

    let cfg_ar = EncodeConfig {
        kalman_ma: KalmanMaMode::Off,
        ..EncodeConfig::default()
    };
    let (enc_ar, _) = encode_array(&raw, Dtype::I16, &[n], &cfg_ar).unwrap();
    assert_eq!(decode_array(&enc_ar, n).unwrap().data, raw);

    for mode in [KalmanMaMode::Ma1, KalmanMaMode::Ma2] {
        let cfg_k = EncodeConfig {
            kalman_ma: mode,
            ..EncodeConfig::default()
        };
        let (enc_k, _) = encode_array(&raw, Dtype::I16, &[n], &cfg_k).unwrap();
        assert_eq!(
            decode_array(&enc_k, n).unwrap().data,
            raw,
            "Kalman {mode:?} roundtrip failed"
        );
        assert!(
            enc_k.len() < enc_ar.len(),
            "expected Kalman {mode:?} ({}) < AR(2) ({}) on noisy random walk",
            enc_k.len(),
            enc_ar.len()
        );
    }
}

#[test]
fn sign_split_centered_mag_and_rice_bit_exact_and_speckle_gain() {
    // 1. Edge-case bit-exactness: +0.0, -0.0, alternating +1.0/-1.0 (constant magnitude, non-constant sign!),
    //    subnormals, +-Inf, canonical & non-canonical NaNs, and >50% dominant_bg = +0.0.
    let shape = [6, 8, 2];
    let n: usize = shape.iter().product();
    let mut f32_raw = Vec::with_capacity(n * 4);
    for i in 0..n {
        let bits: u32 = match i % 16 {
            0..=8 => 0.0f32.to_bits(),        // >50% exact +0.0 triggers dominant_bg!
            9 => (-0.0f32).to_bits(),         // -0.0 must stay distinct from +0.0!
            10 => 1.0f32.to_bits(),
            11 => (-1.0f32).to_bits(),
            12 => 1u32,                       // smallest positive subnormal
            13 => 0x8000_0001u32,             // smallest negative subnormal
            14 => 0x7fc0_abcd_u32,            // non-canonical payload NaN
            _ => f32::NEG_INFINITY.to_bits(),
        };
        f32_raw.extend_from_slice(&bits.to_le_bytes());
    }

    // Also test a pure alternating +1.0 / -1.0 block to ensure CONSTANT mode never conflates signs.
    let alt_raw: Vec<u8> = (0..64)
        .map(|i| if i % 2 == 0 { 1.0f32 } else { -1.0f32 })
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();

    for mode in [
        FloatMode::SignSplitCenteredMag,
        FloatMode::AdaptiveSignMag,
        FloatMode::AdaptiveSignMagFast,
    ] {
        for enable_rice in [false, true] {
            for nodata in [NodataValue::None, NodataValue::FloatNaN] {
                let cfg = EncodeConfig {
                    nodata,
                    float_mode: mode,
                    enable_rice,
                    mag_corr_probe: true,
                    subchunk_target_elems: 32,
                    ..EncodeConfig::default()
                };
                let (enc, _) = encode_array(&f32_raw, Dtype::F32, &shape, &cfg).unwrap();
                let dec = decode_array(&enc, n).unwrap();
                assert_eq!(dec.data, f32_raw, "f32 edge mismatch {mode:?} rice={enable_rice}");

                let (enc_alt, st_alt) = encode_array(&alt_raw, Dtype::F32, &[32, 2], &cfg).unwrap();
                assert_eq!(st_alt.mode_constant, 0, "+1/-1 must not use constant mode");
                let dec_alt = decode_array(&enc_alt, 64).unwrap();
                assert_eq!(dec_alt.data, alt_raw, "+1/-1 roundtrip mismatch {mode:?}");
            }
        }
    }

    // 2. Zero-mean complex Gaussian speckle (f32 and f64): SignSplitCenteredMag must beat
    //    TotalOrderTzSqueeze substantially (> 6% fewer bytes) while remaining 100% bit-exact.
    let mut rng = Rng::new(0x9e37_79b9_7f4a_7c15);
    let sp_shape = [64, 64, 2];
    let sp_n = 64 * 64 * 2;
    let mut sp_f32 = Vec::with_capacity(sp_n * 4);
    let mut sp_f64 = Vec::with_capacity(sp_n * 8);
    for _ in 0..sp_n {
        // Sum of 4 uniform [-1, 1) draws -> smooth zero-mean bell curve with occasional near-zero values.
        let mut g = 0.0f64;
        for _ in 0..4 {
            let u = (rng.next_u64() as f64) / (u64::MAX as f64) * 2.0 - 1.0;
            g += u;
        }
        let val = g * 0.0123456789;
        sp_f32.extend_from_slice(&(val as f32).to_bits().to_le_bytes());
        sp_f64.extend_from_slice(&val.to_bits().to_le_bytes());
    }

    let cfg_base = EncodeConfig {
        nodata: NodataValue::FloatNaN,
        float_mode: FloatMode::TotalOrderDecimal,
        enable_rice: true,
        subchunk_target_elems: 4096,
        ..EncodeConfig::default()
    };
    let cfg_sm = EncodeConfig {
        float_mode: FloatMode::AdaptiveSignMagFast,
        mag_corr_probe: true,
        ..cfg_base.clone()
    };

    let (b_f32_base, _) = encode_array(&sp_f32, Dtype::F32, &sp_shape, &cfg_base).unwrap();
    let (b_f32_sm, st_f32_sm) = encode_array(&sp_f32, Dtype::F32, &sp_shape, &cfg_sm).unwrap();
    assert_eq!(decode_array(&b_f32_sm, sp_n).unwrap().data, sp_f32);
    assert!(st_f32_sm.mode_sign_mag > 0);
    assert!(
        (b_f32_sm.len() as f64) < (b_f32_base.len() as f64) * 0.94,
        "expected >6% savings on f32 speckle: sm={} vs base={}",
        b_f32_sm.len(),
        b_f32_base.len()
    );

    let (b_f64_base, _) = encode_array(&sp_f64, Dtype::F64, &sp_shape, &cfg_base).unwrap();
    let (b_f64_sm, st_f64_sm) = encode_array(&sp_f64, Dtype::F64, &sp_shape, &cfg_sm).unwrap();
    assert_eq!(decode_array(&b_f64_sm, sp_n).unwrap().data, sp_f64);
    assert!(st_f64_sm.mode_sign_mag > 0);
    assert!(
        (b_f64_sm.len() as f64) < (b_f64_base.len() as f64) * 0.97,
        "expected >3% savings on f64 speckle: sm={} vs base={}",
        b_f64_sm.len(),
        b_f64_base.len()
    );
}

#[test]
fn lp2_startup_luts_margin_shortgap_and_palette_roundtrip() {
    use lpcodec_lab::StartupMode;

    // 1. Smooth 3D field with short leading axis `3`, isolated 1-voxel gaps, and coastal block gaps.
    let shape = [3, 16, 20];
    let n: usize = shape.iter().product();
    let mut raw = Vec::with_capacity(n * 2);
    for z in 0..shape[0] {
        for y in 0..shape[1] {
            for x in 0..shape[2] {
                let idx = (z * shape[1] + y) * shape[2] + x;
                let v: i16 = if x >= 17 || idx % 29 == 0 {
                    -9999
                } else {
                    (500 + (z as i32) * 40 + (y as i32) * 18 - (x as i32) * 11
                        + ((x * y) as i32) / 3) as i16
                };
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
    }

    for startup_mode in [
        StartupMode::RawC1,
        StartupMode::StepDownStart,
        StartupMode::StepDownAll1Lag,
        StartupMode::Explicit1Lag,
        StartupMode::StepDownLut31B,
        StartupMode::StepDownLut16B,
        StartupMode::StepDownReg8B,
        StartupMode::StepDown2dQ3_128B,
        StartupMode::StepDownDcClamp,
    ] {
        for warmup_margin_k in [false, true] {
            for adaptive_short_gap in [false, true] {
                let cfg = EncodeConfig {
                    nodata: NodataValue::from_int(Dtype::I16, -9999),
                    enable_rice: true,
                    startup_mode,
                    short_axis_ar1: true,
                    robust_ols: true,
                    warmup_margin_k,
                    adaptive_short_gap,
                    subchunk_target_elems: 240,
                    ..EncodeConfig::default()
                };
                let (enc, _) = encode_array(&raw, Dtype::I16, &shape, &cfg).unwrap();
                let dec = decode_array(&enc, n).unwrap();
                assert_eq!(
                    dec.data, raw,
                    "roundtrip mismatch startup={startup_mode:?} margin={warmup_margin_k} asg={adaptive_short_gap}"
                );
            }
        }
    }

    // 2. Nominal 6-class categorical raster with nodata: palette + Gray bitplane RLC beats LP.
    let cat_shape = [16, 32];
    let cat_n = 512usize;
    let classes: [u8; 6] = [0, 2, 4, 8, 16, 64];
    let mut cat_raw = Vec::with_capacity(cat_n);
    for y in 0..16 {
        for x in 0..32 {
            let v = if x >= 28 {
                255u8
            } else {
                classes[((y / 4) * 2 + (x / 6)) % 6]
            };
            cat_raw.push(v);
        }
    }
    let cfg_lp = EncodeConfig {
        nodata: NodataValue::from_int(Dtype::U8, 255),
        enable_rice: true,
        ..EncodeConfig::default()
    };
    let cfg_pal = EncodeConfig {
        palette_subchunk: true,
        ..cfg_lp.clone()
    };
    let (enc_lp, _) = encode_array(&cat_raw, Dtype::U8, &cat_shape, &cfg_lp).unwrap();
    let (enc_pal, _) = encode_array(&cat_raw, Dtype::U8, &cat_shape, &cfg_pal).unwrap();
    assert_eq!(decode_array(&enc_pal, cat_n).unwrap().data, cat_raw);
    assert!(
        enc_pal.len() < enc_lp.len(),
        "expected palette ({}) < LP ({}) on categorical raster",
        enc_pal.len(),
        enc_lp.len()
    );
}

#[test]
fn phase1a_f16_bf16_exhaustive_and_chunk_raw_expansion_bound() {
    use lpcodec_lab::{Tolerance, f64_to_raw_float_rne, raw_float_is_finite, raw_float_to_f64};

    // 1. Exhaustive all-65,536 bit patterns on F16 and BF16 (subnormals, +-0.0, +-Inf, payload NaNs).
    let mut all_bits = Vec::with_capacity(65536 * 2);
    for b in 0u32..=65535 {
        all_bits.extend_from_slice(&(b as u16).to_le_bytes());
    }
    for dt in [Dtype::F16, Dtype::BF16] {
        for nd in [NodataValue::None, NodataValue::FloatNaN] {
            let cfg = EncodeConfig {
                nodata: nd,
                subchunk_target_elems: 4096,
                ..EncodeConfig::lpcodecd_default()
            };
            let (enc, _) = encode_array(&all_bits, dt, &[256, 256], &cfg).unwrap();
            let dec = decode_array(&enc, 65536).unwrap();
            assert_eq!(dec.data, all_bits, "exhaustive {dt:?} nodata={nd:?} failed");
        }

        // Lossy Absolute + ShotNoise on smooth F16/BF16 grid.
        let mut smooth = Vec::with_capacity(1024 * 2);
        for i in 0..1024 {
            let v = ((i as f64) * 0.05).sin() * 12.0;
            let rb = f64_to_raw_float_rne(dt, v) as u16;
            smooth.extend_from_slice(&rb.to_le_bytes());
        }
        for seed_i in 0u32..32 {
            for tol in [
                Tolerance::Absolute { max_error: 0.25 },
                Tolerance::shot_noise(0.2, 0.05, 1.0),
                Tolerance::Relative { keepbits: 4 },
            ] {
                let cfg_l = EncodeConfig {
                    tolerance: tol,
                    dither_mode: lpcodec_lab::DitherMode::SeededWithRelative([
                        seed_i,
                        seed_i.wrapping_mul(7),
                        0x1234,
                        0x5678,
                    ]),
                    ..EncodeConfig::lpcodecd_default()
                };
                let (enc_l, _) = encode_array(&smooth, dt, &[32, 32], &cfg_l).unwrap();
                let dec_l = decode_array(&enc_l, 1024).unwrap();
                for i in 0..1024 {
                    let r0 = u16::from_le_bytes([smooth[2 * i], smooth[2 * i + 1]]) as u64;
                    let r1 = u16::from_le_bytes([dec_l.data[2 * i], dec_l.data[2 * i + 1]]) as u64;
                    assert!(raw_float_is_finite(dt, r1));
                    let x0 = raw_float_to_f64(dt, r0);
                    let x1 = raw_float_to_f64(dt, r1);
                    let bound = match tol {
                        Tolerance::Absolute { max_error } => max_error,
                        Tolerance::AbsAndRel {
                            max_abs_error,
                            keepbits,
                        } => max_abs_error.max(2.0_f64.powi(-((keepbits as i32) + 1)) * x0.abs()),
                        Tolerance::Relative { keepbits } => {
                            2.0_f64.powi(-((keepbits as i32) + 1)) * x0.abs()
                        }
                        _ => 0.0,
                    };
                    assert!(
                        (x1 - x0).abs() <= bound * (1.0 + 1e-5) + 1e-12,
                        "{dt:?} {tol:?} seed={seed_i} idx={i}: |{x1} - {x0}| > {bound}"
                    );
                }
            }
        }
    }

    // 2. `CHUNK_MODE_RAW` worst-case expansion bound (`<= 9 + 4*ndim + data.len()` even with 256 tiny tiles).
    let mut rng = Rng::new(0xdead_beef_cafe_f00d);
    let shape = [16, 16, 16];
    let n = 4096usize;
    let mut noise = Vec::with_capacity(n * 4);
    for _ in 0..n {
        noise.extend_from_slice(&(rng.next_u64() as u32).to_le_bytes());
    }
    let cfg_tiny_tiles = EncodeConfig {
        subchunk_shape: Some(vec![2, 4, 2]), // 256 tiny 16-element tiles!
        ..EncodeConfig::lpcodecd_default()
    };
    let (enc_raw, st_raw) = encode_array(&noise, Dtype::U32, &shape, &cfg_tiny_tiles).unwrap();
    assert!(st_raw.chunk_raw_bypass);
    assert_eq!(enc_raw.len(), 10 + 4 * shape.len() + noise.len());
    assert_eq!(decode_array(&enc_raw, n).unwrap().data, noise);
}

#[test]
fn phase1a_chunk_global_dither_retiling_cond_pred_and_sigma_outliers() {
    use lpcodec_lab::{
        DitherMode, InvalidMapEntryPolicy, OrderStrategy, Tolerance, decode_array_with_threads,
        decode_subchunks_box, encode_array_noise_sigma_map_with_policy, inspect_chunk_dither_key,
        reencode_preserving_dither,
    };

    // 1. 3D smooth field: verify white dither error, closed-loop dither-conditioning savings,
    //    multithreaded byte-identity, partial box decode, AND zero-additional-error `reencode`
    //    across completely different `subchunk_shape` AND `OrderStrategy`!
    let shape = [12, 24, 32];
    let n: usize = shape.iter().product();
    let mut orig_f32 = Vec::with_capacity(n);
    let mut raw_bytes = Vec::with_capacity(n * 4);
    for z in 0..shape[0] {
        for y in 0..shape[1] {
            for x in 0..shape[2] {
                let v = 10.0 + 0.17 * (x as f32) + 0.23 * (y as f32) - 0.11 * (z as f32);
                orig_f32.push(v);
                raw_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
    }

    let seed = [0x1234_5678, 0x9abc_def0, 0x1357_9bdf, 0x2468_ace0];
    let cfg_open = EncodeConfig {
        tolerance: Tolerance::Absolute { max_error: 0.5 },
        dither_mode: DitherMode::Seeded(seed),
        dither_cond: false,
        subchunk_shape: Some(vec![5, 9, 13]), // deliberately unaligned with 2-elem & 6-elem edge remainders!
        order_strategy: OrderStrategy::Fixed(DimPlan::identity(3)),
        ..EncodeConfig::lpcodecd_default()
    };
    let cfg_closed = EncodeConfig {
        dither_cond: true,
        ..cfg_open.clone()
    };

    let (enc_open, _) = encode_array(&raw_bytes, Dtype::F32, &shape, &cfg_open).unwrap();
    let (enc_closed, _) = encode_array(&raw_bytes, Dtype::F32, &shape, &cfg_closed).unwrap();
    assert!(
        enc_closed.len() < enc_open.len(),
        "expected closed-loop dither conditioning ({}) < open-loop ({})",
        enc_closed.len(),
        enc_open.len()
    );
    assert_eq!(inspect_chunk_dither_key(&enc_closed).unwrap(), Some(seed));

    let dec1 = decode_array(&enc_closed, n).unwrap();
    let dec_open = decode_array(&enc_open, n).unwrap();
    // Closed-loop dither conditioning changes ONLY bitrate, NEVER reconstructed values!
    assert_eq!(dec1.data, dec_open.data);

    // Multi-threaded encode & decode must be 100% byte-for-byte identical to 1-thread.
    let cfg_mt = EncodeConfig {
        num_threads: 4,
        ..cfg_closed.clone()
    };
    let (enc_mt, _) = encode_array(&raw_bytes, Dtype::F32, &shape, &cfg_mt).unwrap();
    assert_eq!(enc_mt, enc_closed);
    let dec_mt = decode_array_with_threads(&enc_mt, n, 4).unwrap();
    assert_eq!(dec_mt.data, dec1.data);

    // Verify pointwise bound <= 0.5, zero mean bias, and near-zero lag-1 error autocorrelation (`|AC1| < 0.08`).
    let mut errs = Vec::with_capacity(n);
    for i in 0..n {
        let v_hat = f32::from_le_bytes(dec1.data[4 * i..4 * i + 4].try_into().unwrap()) as f64;
        let e = v_hat - (orig_f32[i] as f64);
        assert!(e.abs() <= 0.5, "error {e} exceeded 0.5 at {i}");
        errs.push(e);
    }
    let mean_e = errs.iter().sum::<f64>() / (n as f64);
    assert!(mean_e.abs() < 0.02, "mean bias too large: {mean_e}");
    let var_e: f64 = errs.iter().map(|&e| (e - mean_e).powi(2)).sum::<f64>();
    let cov1: f64 = errs
        .windows(2)
        .map(|w| (w[0] - mean_e) * (w[1] - mean_e))
        .sum::<f64>();
    let ac1 = cov1 / var_e;
    assert!(ac1.abs() < 0.08, "ramp error autocorrelation not white: ac1={ac1}");

    // Partial box decode across multiple unaligned tiles must match slicing `dec1` bit-for-bit.
    let box_dec = decode_subchunks_box(&enc_closed, &[3, 7, 11], &[11, 21, 29], n).unwrap();
    assert_eq!(box_dec.shape, vec![8, 14, 18]);
    let mut bi = 0usize;
    for z in 3..11 {
        for y in 7..21 {
            for x in 11..29 {
                let gi = (z * 24 + y) * 32 + x;
                assert_eq!(&box_dec.data[4 * bi..4 * bi + 4], &dec1.data[4 * gi..4 * gi + 4]);
                bi += 1;
            }
        }
    }

    // Re-encode with DIFFERENT `subchunk_shape` AND REVERSED `OrderStrategy`: zero additional error!
    let cfg_retiled = EncodeConfig {
        tolerance: Tolerance::Absolute { max_error: 0.5 },
        subchunk_shape: Some(vec![4, 6, 8]),
        order_strategy: OrderStrategy::Fixed(DimPlan::new(vec![2, 1, 0], vec![1, 1, 1]).unwrap()),
        ..EncodeConfig::lpcodecd_default()
    };
    let (enc2, _) = reencode_preserving_dither(&enc_closed, &cfg_retiled, n).unwrap();
    let dec2 = decode_array(&enc2, n).unwrap();
    assert_eq!(
        dec2.data, dec1.data,
        "reencode_preserving_dither across new subchunk_shape + dim_order added error!"
    );

    // 2. Decoupled `NaN` payloads + `preserve_zero_in_lossy` (`+0.0f`) + isolated `sigma == 0` outliers + per-band sigma!
    let h_shape = [4, 16, 16]; // 4 bands x 16 x 16
    let hn = 1024usize;
    let mut h_raw = Vec::with_capacity(hn * 4);
    let mut sig_le = Vec::with_capacity(hn * 8);
    let custom_nan = 0x7fc0_1234u32;
    for b in 0..4 {
        let base_sig = if b == 0 { 0.02f64 } else { 0.40f64 };
        for i in 0..256 {
            let idx = b * 256 + i;
            let (bits, sig) = if idx % 37 == 0 {
                (custom_nan, f64::NAN)
            } else if idx % 11 == 0 {
                (0.0f32.to_bits(), base_sig)
            } else if idx == 500 {
                // Isolated lossless pixel inside noisy Band 1 (`sigma = 0.0` under Policy::Lossless)!
                (3.1415927f32.to_bits(), 0.0)
            } else if idx == 700 {
                (f32::INFINITY.to_bits(), base_sig)
            } else {
                (((i as f32) * 0.03 + (b as f32)).to_bits(), base_sig)
            };
            h_raw.extend_from_slice(&bits.to_le_bytes());
            sig_le.extend_from_slice(&sig.to_le_bytes());
        }
    }
    let cfg_h = EncodeConfig {
        nodata: NodataValue::FloatNaN,
        preserve_zero_in_lossy: true,
        subchunk_shape: Some(vec![4, 16, 16]),
        ..EncodeConfig::lpcodecd_default()
    };
    let (enc_h, st_h) = encode_array_noise_sigma_map_with_policy(
        &h_raw,
        Dtype::F32,
        &h_shape,
        &cfg_h,
        &sig_le,
        &h_shape,
        0.5, // +-0.25 sigma
        InvalidMapEntryPolicy::Lossless,
    )
    .unwrap();
    assert_eq!(st_h.mode_lossy, 1, "isolated sigma=0 pixel must NOT force subchunk lossless");
    let dec_h = decode_array(&enc_h, hn).unwrap();
    for idx in 0..hn {
        let r0 = u32::from_le_bytes(h_raw[4 * idx..4 * idx + 4].try_into().unwrap());
        let r1 = u32::from_le_bytes(dec_h.data[4 * idx..4 * idx + 4].try_into().unwrap());
        let sig = f64::from_le_bytes(sig_le[8 * idx..8 * idx + 8].try_into().unwrap());
        if idx % 37 == 0 || idx % 11 == 0 || idx == 500 || idx == 700 {
            assert_eq!(r1, r0, "special/zero/outlier mismatch at {idx}");
        } else {
            let v0 = f32::from_bits(r0) as f64;
            let v1 = f32::from_bits(r1) as f64;
            assert!((v1 - v0).abs() <= 0.25 * sig * (1.0 + 1e-12));
        }
    }

    // 3. `IntMult` Stein binary-GCD scaling on millisecond-in-nanosecond `int64` timestamps.
    let ts_n = 2048usize;
    let mut ts_bytes = Vec::with_capacity(ts_n * 8);
    let mut t_cur: i64 = 1_700_000_000_000_000_000;
    for i in 0..ts_n {
        t_cur += ((1000 + (i % 3) * 5) as i64) * 1_000_000;
        ts_bytes.extend_from_slice(&t_cur.to_le_bytes());
    }
    let cfg_no_gcd = EncodeConfig {
        int_gcd_scale: false,
        ..EncodeConfig::lpcodecd_default()
    };
    let cfg_gcd = EncodeConfig::lpcodecd_default();
    let (enc_ng, _) = encode_array(&ts_bytes, Dtype::I64, &[ts_n], &cfg_no_gcd).unwrap();
    let (enc_g, _) = encode_array(&ts_bytes, Dtype::I64, &[ts_n], &cfg_gcd).unwrap();
    assert_eq!(decode_array(&enc_g, ts_n).unwrap().data, ts_bytes);
    assert!(
        enc_g.len() * 2 < enc_ng.len(),
        "expected >2x IntMult GCD savings on ms-in-ns timestamps: gcd={} vs plain={}",
        enc_g.len(),
        enc_ng.len()
    );
}

#[test]
fn matryoshka_multiband_subchunk_sigma_map_roundtrip() {
    // 4D `[year=2, band=128, y=16, x=16]` with 5-shell Matryoshka-graded `(128, 1, 1)` sigma map
    // encoded using multi-band sub-chunks `[1, 32, 16, 16]` (exercising per-slice DC + mode-3 `k[c]`).
    let shape = [2usize, 128, 16, 16];
    let n: usize = shape.iter().product();
    let tier_sigma_f32 = |b: usize| -> f64 {
        if b < 4 {
            0.0266
        } else if b < 16 {
            0.0404
        } else if b < 32 {
            0.0499
        } else if b < 64 {
            0.0661
        } else {
            0.1161
        }
    };

    let mut sig_f32_le = Vec::with_capacity(128 * 8);
    let mut sig_i8_le = Vec::with_capacity(128 * 8);
    for b in 0..128 {
        let sf = tier_sigma_f32(b);
        sig_f32_le.extend_from_slice(&sf.to_le_bytes());
        sig_i8_le.extend_from_slice(&(sf / 0.0316).to_le_bytes());
    }

    let mut f32_bytes = Vec::with_capacity(n * 4);
    let mut i8_bytes = Vec::with_capacity(n);
    for t in 0..shape[0] {
        for b in 0..shape[1] {
            let bias = ((b as f32) * 0.137).sin() * 1.1;
            for y in 0..shape[2] {
                for x in 0..shape[3] {
                    if y < 2 && x < 2 {
                        f32_bytes.extend_from_slice(&f32::NAN.to_bits().to_le_bytes());
                        i8_bytes.push(0u8);
                    } else {
                        let smooth = ((y as f32) * 0.21 + (x as f32) * 0.17 + (t as f32) * 0.1).cos()
                            * if b < 16 { 0.65 } else { 0.28 };
                        let val = bias + smooth;
                        f32_bytes.extend_from_slice(&val.to_le_bytes());
                        let qi = (val / 0.0316).round().clamp(-127.0, 127.0) as i8;
                        i8_bytes.push(qi as u8);
                    }
                }
            }
        }
    }

    let mut cfg_f32 = EncodeConfig::lpcodecd_default();
    cfg_f32.nodata = NodataValue::FloatNaN;
    cfg_f32.subchunk_shape = Some(vec![1, 32, 16, 16]);

    let (enc_f32, _) = lpcodec_lab::encode_array_noise_sigma_map_with_policy(
        &f32_bytes,
        Dtype::F32,
        &shape,
        &cfg_f32,
        &sig_f32_le,
        &[128, 1, 1],
        1.0, // +-0.50 sigma_Matryoshka
        lpcodec_lab::InvalidMapEntryPolicy::Lossless,
    )
    .unwrap();
    let dec_f32 = decode_array(&enc_f32, n).unwrap();
    for i in 0..n {
        let b = (i / (16 * 16)) % 128;
        let x0 = f32::from_le_bytes(f32_bytes[4 * i..4 * i + 4].try_into().unwrap());
        let x1 = f32::from_le_bytes(dec_f32.data[4 * i..4 * i + 4].try_into().unwrap());
        if x0.is_nan() {
            assert!(x1.is_nan());
        } else {
            let bound = 0.5 * tier_sigma_f32(b);
            assert!(
                ((x1 - x0) as f64).abs() <= bound * (1.0 + 1e-6),
                "f32 band={} err={} > {}",
                b,
                (x1 - x0).abs(),
                bound
            );
        }
    }

    // Verify `K = 16` Matryoshka prefix partial box read matches full decode bit-for-bit!
    let k16_box = lpcodec_lab::decode_subchunks_box(
        &enc_f32,
        &[0, 0, 0, 0],
        &[1, 16, 16, 16],
        16 * 16 * 16,
    )
    .unwrap();
    assert_eq!(k16_box.data, &dec_f32.data[..16 * 16 * 16 * 4]);

    // Mixed lossless (`band < 4`, `0.84 < 1.0`) + graded lossy (`band >= 4`) `int8` sub-chunks:
    let mut cfg_i8 = EncodeConfig::lpcodecd_default();
    cfg_i8.subchunk_shape = Some(vec![1, 32, 16, 16]);
    let (enc_i8, _) = lpcodec_lab::encode_array_noise_sigma_map_with_policy(
        &i8_bytes,
        Dtype::I8,
        &shape,
        &cfg_i8,
        &sig_i8_le,
        &[128, 1, 1],
        2.0, // +-1.00 sigma_Matryoshka: band[0:4] exact lossless, outer shells step 3/5/7!
        lpcodec_lab::InvalidMapEntryPolicy::Lossless,
    )
    .unwrap();
    let dec_i8 = decode_array(&enc_i8, n).unwrap();
    for i in 0..n {
        let b = (i / (16 * 16)) % 128;
        let v0 = i8_bytes[i] as i8 as i32;
        let v1 = dec_i8.data[i] as i8 as i32;
        let bound = tier_sigma_f32(b) / 0.0316;
        if b < 4 {
            assert_eq!(v1, v0, "d4 prefix band={} must remain lossless at +-1.00s", b);
        } else {
            assert!(
                (v1 - v0).abs() as f64 <= bound * (1.0 + 1e-9),
                "i8 band={} err={} > {}",
                b,
                (v1 - v0).abs(),
                bound
            );
        }
    }
}

#[test]
fn arbitrary_bitwidth_integers_int1_to_int64_lossless_and_packed_raw() {
    use lpcodec_lab::{
        DitherMode, Tolerance, decode_array_with_threads, decode_subchunks_box, pack_int_elements,
        unpack_int_elements,
    };

    // 1. Sweep narrow ML widths (`1..=7`) and non-byte scientific widths (`9, 10, 12, 14, 24, 37, 63`)
    //    on an odd-sized 2D grid (`13 x 17 = 221` elements) so `(N * W) % 8 != 0` padding is exercised.
    let shape = [13usize, 17usize];
    let n = shape[0] * shape[1];
    for w in [1u8, 2, 3, 4, 5, 6, 7, 9, 10, 12, 14, 24, 37, 63] {
        let dt_s = Dtype::int_bits(w).unwrap();
        let dt_u = Dtype::uint_bits(w).unwrap();
        assert_eq!(Dtype::from_numpy_name(dt_s.name()), Some(dt_s));
        assert_eq!(Dtype::from_numpy_name(dt_u.name()), Some(dt_u));

        let min_s = -(1i64 << (w - 1));
        let max_s = (1i64 << (w - 1)) - 1;
        let max_u = ((1u64 << w) - 1) as i64;

        let mut s_vals = Vec::with_capacity(n);
        let mut u_vals = Vec::with_capacity(n);
        for r in 0..shape[0] {
            for c in 0..shape[1] {
                let idx = r * shape[1] + c;
                if idx == 0 {
                    s_vals.push(min_s);
                    u_vals.push(0);
                } else if idx == 1 {
                    s_vals.push(max_s);
                    u_vals.push(max_u);
                } else if w == 1 {
                    let b = (((r + c) % 3) == 0) as i64;
                    s_vals.push(-b);
                    u_vals.push(b);
                } else {
                    let span_s = (max_s as i128) - (min_s as i128) + 1;
                    let wave = ((r * 3 + c * 2) as i128) % span_s;
                    s_vals.push((min_s as i128 + wave) as i64);
                    u_vals.push(wave as i64);
                }
            }
        }

        let s_packed = pack_int_elements(&s_vals, dt_s).unwrap();
        let u_packed = pack_int_elements(&u_vals, dt_u).unwrap();
        assert_eq!(s_packed.len(), (n * (w as usize)).div_ceil(8));
        assert_eq!(u_packed.len(), (n * (w as usize)).div_ceil(8));

        let mut cfg = EncodeConfig::lpcodecd_default();
        cfg.subchunk_shape = Some(vec![5, 7]);
        cfg.nodata = NodataValue::from_int(dt_s, min_s);
        let (enc_s1, _) = encode_array(&s_packed, dt_s, &shape, &cfg).unwrap();
        cfg.num_threads = 4;
        let (enc_s4, _) = encode_array(&s_packed, dt_s, &shape, &cfg).unwrap();
        assert_eq!(enc_s1, enc_s4, "multithreaded byte identity failed for {}", dt_s.name());

        let dec_s = decode_array_with_threads(&enc_s1, n, 4).unwrap();
        assert_eq!(dec_s.dtype, dt_s);
        assert_eq!(dec_s.data, s_packed, "bit-exact roundtrip failed for {}", dt_s.name());
        assert_eq!(unpack_int_elements(&dec_s.data, dt_s, n).unwrap(), s_vals);

        // Partial N-D bounding-box decode across sub-byte boundaries (`[2..11, 3..14]`).
        let box_dec = decode_subchunks_box(&enc_s1, &[2, 3], &[11, 14], n).unwrap();
        let box_vals = unpack_int_elements(&box_dec.data, dt_s, 9 * 11).unwrap();
        for br in 0..9 {
            for bc in 0..11 {
                assert_eq!(
                    box_vals[br * 11 + bc],
                    s_vals[(br + 2) * shape[1] + (bc + 3)],
                    "sub-byte box decode mismatch for {}",
                    dt_s.name()
                );
            }
        }

        let mut cfg_u = EncodeConfig::lpcodecd_default();
        cfg_u.subchunk_shape = Some(vec![6, 6]);
        cfg_u.nodata = NodataValue::from_int(dt_u, max_u);
        let (enc_u, _) = encode_array(&u_packed, dt_u, &shape, &cfg_u).unwrap();
        let dec_u = decode_array(&enc_u, n).unwrap();
        assert_eq!(dec_u.dtype, dt_u);
        assert_eq!(dec_u.data, u_packed, "bit-exact roundtrip failed for {}", dt_u.name());
        assert_eq!(unpack_int_elements(&dec_u.data, dt_u, n).unwrap(), u_vals);
    }

    // 2. ML `int4` correlated embedding tensor (`[4, 32, 32] = 4096` elems = `2048` packed bytes)
    //    compresses well below packed 4-bit raw size, while incompressible `int4` random nibbles
    //    stay strictly within `<= 10 + 4*ndim + packed_bytes` (`CHUNK_MODE_RAW` bound!).
    let emb_shape = [4usize, 32, 32];
    let n_emb = 4 * 32 * 32;
    let mut emb_i4 = Vec::with_capacity(n_emb);
    for ch in 0..4 {
        for y in 0..32 {
            for x in 0..32 {
                let smooth = (((y as i64) + (x as i64)) / 6 + (ch as i64) - 5).clamp(-8, 7);
                emb_i4.push(smooth);
            }
        }
    }
    let emb_packed = pack_int_elements(&emb_i4, Dtype::I4).unwrap();
    assert_eq!(emb_packed.len(), 2048);
    let cfg_emb = EncodeConfig::lpcodecd_default();
    let (enc_emb, _) = encode_array(&emb_packed, Dtype::I4, &emb_shape, &cfg_emb).unwrap();
    assert!(
        enc_emb.len() < 700,
        "smooth int4 embedding should compress far below 2048 B, got {} B",
        enc_emb.len()
    );
    assert_eq!(decode_array(&enc_emb, n_emb).unwrap().data, emb_packed);

    // Random incompressible `int4` tensor with odd element count (`333` elements = `167` packed bytes):
    let mut rng_state = 0x9E37_79B9_7F4A_7C15u64;
    let mut rand_i4 = Vec::with_capacity(333);
    for _ in 0..333 {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        rand_i4.push(((rng_state & 0xF) as i64) - 8);
    }
    let rand_packed = pack_int_elements(&rand_i4, Dtype::I4).unwrap();
    assert_eq!(rand_packed.len(), 167);
    let (enc_rand, stats_rand) =
        encode_array(&rand_packed, Dtype::I4, &[333], &cfg_emb).unwrap();
    assert!(
        enc_rand.len() <= 10 + 4 + rand_packed.len(),
        "incompressible int4 exceeded packed raw bound: {} > {}",
        enc_rand.len(),
        14 + rand_packed.len()
    );
    assert!(stats_rand.chunk_raw_bypass);
    assert_eq!(decode_array(&enc_rand, 333).unwrap().data, rand_packed);

    // Corrupting the unused high nibble in a `CHUNK_MODE_RAW` odd-count `int4` stream is rejected!
    let mut bad_raw_pad = enc_rand.clone();
    *bad_raw_pad.last_mut().unwrap() |= 0x80;
    assert!(decode_array(&bad_raw_pad, 333).is_err());

    // Dithered lossy `int4` (`step = 3`, `max_error = 1.0`) respects `[-8, +7]` rails and `|x_hat - x| <= 1`!
    let mut cfg_lossy_i4 = EncodeConfig::lpcodecd_default();
    cfg_lossy_i4.tolerance = Tolerance::Absolute { max_error: 1.0 };
    cfg_lossy_i4.dither_mode = DitherMode::Seeded([11, 22, 33, 44]);
    let (enc_li4, _) = encode_array(&emb_packed, Dtype::I4, &emb_shape, &cfg_lossy_i4).unwrap();
    let dec_li4 = unpack_int_elements(&decode_array(&enc_li4, n_emb).unwrap().data, Dtype::I4, n_emb).unwrap();
    for (&v0, &v1) in emb_i4.iter().zip(dec_li4.iter()) {
        assert!((-8..=7).contains(&v1));
        assert!((v1 - v0).abs() <= 1, "int4 lossy error {} vs {}", v0, v1);
    }
}

#[test]
fn valid_range_dithered_float_nonnegative_strictly_positive_and_unit_interval() {
    use lpcodec_lab::{
        DitherMode, InvalidMapEntryPolicy, Tolerance, ValidRange,
        encode_array_noise_sigma_map_with_policy, f64_to_raw_float_rne, inspect_chunk_valid_range,
        pack_raw_elements, raw_float_to_f64, unpack_raw_elements,
    };

    // 1. Non-negative `F32` field with dense near-zero background (`0 <= x_i <= 0.002`), `-0.0`,
    //    `NaN` nodata with custom payload, `+Inf` outlier, and bright interior (`0.2..2.0`).
    let shape = [64usize, 64usize];
    let n = shape[0] * shape[1];
    let custom_nan = 0x7FC0_1234u32;
    let mut f32_vals = vec![0.0f32; n];
    let mut f32_bytes = Vec::with_capacity(n * 4);
    for r in 0..shape[0] {
        for c in 0..shape[1] {
            let i = r * shape[1] + c;
            let bits = if i == 5 {
                custom_nan
            } else if i == 6 {
                f32::INFINITY.to_bits()
            } else if i == 7 {
                (-0.0f32).to_bits()
            } else if r < 32 {
                // Dense near-zero background (`0.0001 .. 0.0020`, well within `max_error = 0.02` of `0.0`).
                let v = 0.0001f32 * (((r * 7 + c * 3) % 20) as f32);
                f32_vals[i] = v;
                v.to_bits()
            } else {
                // Interior smooth positive signal (`0.2 .. 1.8`, well away from `0.0`).
                let v = 0.2f32 + 0.02f32 * ((r - 32) as f32) + 0.015f32 * (c as f32);
                f32_vals[i] = v;
                v.to_bits()
            };
            f32_bytes.extend_from_slice(&bits.to_le_bytes());
        }
    }

    let max_err = 0.02f64;
    let mut cfg_unclamped = EncodeConfig::lpcodecd_default();
    cfg_unclamped.subchunk_shape = Some(vec![32, 32]);
    cfg_unclamped.nodata = NodataValue::FloatNaN;
    cfg_unclamped.tolerance = Tolerance::Absolute { max_error: max_err };
    cfg_unclamped.dither_mode = DitherMode::Seeded([0xA1, 0xB2, 0xC3, 0xD4]);

    // Sanity check: WITHOUT `ValidRange::NonNegative`, subtractive dither produces negative values on `r < 32`!
    let (enc_unclamped, _) = encode_array(&f32_bytes, Dtype::F32, &shape, &cfg_unclamped).unwrap();
    let dec_unclamped = decode_array(&enc_unclamped, n).unwrap();
    let neg_count_unclamped = (0..n)
        .filter(|&i| {
            i != 5
                && i != 6
                && f32::from_le_bytes(dec_unclamped.data[4 * i..4 * i + 4].try_into().unwrap()) < 0.0
        })
        .count();
    assert!(
        neg_count_unclamped > 200,
        "expected abundant negative dither excursions without ValidRange, got {}",
        neg_count_unclamped
    );

    // WITH `ValidRange::NonNegative`: zero negative values, zero `-0.0`, custom NaN & +Inf preserved,
    // no outlier explosion (compact bitstream), and interior (`r >= 32`) remains unbiased white error!
    let mut cfg_nn = cfg_unclamped.clone();
    cfg_nn.valid_range = ValidRange::NonNegative;
    let (enc_nn, _) = encode_array(&f32_bytes, Dtype::F32, &shape, &cfg_nn).unwrap();
    assert_eq!(
        inspect_chunk_valid_range(&enc_nn).unwrap(),
        ValidRange::Raw {
            min_raw: Some(0),
            max_raw: None
        }
    );
    assert!(
        enc_nn.len() <= enc_unclamped.len() + 32,
        "ValidRange::NonNegative should not bloat near-zero tiles with raw outliers ({} vs {})",
        enc_nn.len(),
        enc_unclamped.len()
    );
    let dec_nn = decode_array(&enc_nn, n).unwrap();
    let mut interior_errs = Vec::new();
    for i in 0..n {
        let out_bits = u32::from_le_bytes(dec_nn.data[4 * i..4 * i + 4].try_into().unwrap());
        if i == 5 {
            assert_eq!(out_bits, custom_nan, "custom NaN nodata payload must be preserved");
            continue;
        }
        if i == 6 {
            assert_eq!(out_bits, f32::INFINITY.to_bits(), "+Inf outlier must not be clamped");
            continue;
        }
        let x_hat = f32::from_bits(out_bits);
        assert!(x_hat >= 0.0 && !x_hat.is_sign_negative(), "got negative or -0.0 at {}: {:08x}", i, out_bits);
        let x_orig = if i == 7 { 0.0 } else { f32_vals[i] as f64 };
        let err = (x_hat as f64) - x_orig;
        assert!(err.abs() <= max_err, "error {} > {} at {}", err, max_err, i);
        if i / shape[1] >= 32 {
            interior_errs.push(err);
        }
    }
    let mean_int_err = interior_errs.iter().sum::<f64>() / (interior_errs.len() as f64);
    assert!(
        mean_int_err.abs() < 0.06 * max_err,
        "interior dithered error must stay zero-mean white, got mean={}",
        mean_int_err
    );

    // 2. Strictly positive (`> 0`) on `F16` (`ValidRange::StrictlyPositive`) and `F64` (`ValidRange::at_least(1e-4)`).
    let n16 = 256usize;
    let mut f16_raw = Vec::with_capacity(n16);
    for i in 0..n16 {
        let v = 1e-5 + 0.001 * ((i % 16) as f64);
        f16_raw.push(f64_to_raw_float_rne(Dtype::F16, v));
    }
    let f16_bytes = pack_raw_elements(&f16_raw, Dtype::F16).unwrap();
    let mut cfg_pos16 = EncodeConfig::lpcodecd_default();
    cfg_pos16.tolerance = Tolerance::Absolute { max_error: 0.01 };
    cfg_pos16.dither_mode = DitherMode::Seeded([1, 2, 3, 4]);
    cfg_pos16.valid_range = ValidRange::StrictlyPositive;
    let (enc_p16, _) = encode_array(&f16_bytes, Dtype::F16, &[16, 16], &cfg_pos16).unwrap();
    let dec_p16 = unpack_raw_elements(&decode_array(&enc_p16, n16).unwrap().data, Dtype::F16, n16).unwrap();
    for (&r0, &r1) in f16_raw.iter().zip(dec_p16.iter()) {
        let v0 = raw_float_to_f64(Dtype::F16, r0);
        let v1 = raw_float_to_f64(Dtype::F16, r1);
        assert!(v1 > 0.0, "StrictlyPositive F16 decoded <= 0: {}", v1);
        assert!((v1 - v0).abs() <= 0.01);
    }

    // 3. Closed unit interval `[0.0, 1.0]` (`ValidRange::between(0.0, 1.0)`) across `AbsAndRel`,
    //    `Relative` (dithered + undithered), and per-band `sigma` map on `F64`.
    let n64 = 4 * 16 * 16;
    let mut f64_bytes = Vec::with_capacity(n64 * 8);
    let mut f64_vals = Vec::with_capacity(n64);
    for b in 0..4 {
        for i in 0..256 {
            let v = match i % 8 {
                0 => 0.0,
                1 => 0.0005,
                6 => 0.9995,
                7 => 1.0,
                _ => ((b * 50 + i) as f64 / 1100.0).clamp(0.0, 1.0),
            };
            f64_vals.push(v);
            f64_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    for (tol, dmode) in [
        (
            Tolerance::AbsAndRel {
                max_abs_error: 0.02,
                keepbits: 6,
            },
            DitherMode::SeededWithRelative([9, 8, 7, 6]),
        ),
        (Tolerance::Relative { keepbits: 4 }, DitherMode::None),
        (
            Tolerance::Relative { keepbits: 4 },
            DitherMode::SeededWithRelative([5, 6, 7, 8]),
        ),
    ] {
        let mut cfg_u = EncodeConfig::lpcodecd_default();
        cfg_u.tolerance = tol;
        cfg_u.dither_mode = dmode;
        cfg_u.valid_range = ValidRange::between(0.0, 0.9998);
        // Clamp input `1.0` down to `0.9998` for `[0.0, 0.9998]` test:
        let clamped_in: Vec<u8> = f64_vals
            .iter()
            .flat_map(|&v| v.min(0.9998).to_le_bytes())
            .collect();
        let (enc_u, _) = encode_array(&clamped_in, Dtype::F64, &[4, 16, 16], &cfg_u).unwrap();
        let dec_u = decode_array(&enc_u, n64).unwrap();
        for i in 0..n64 {
            let x1 = f64::from_le_bytes(dec_u.data[8 * i..8 * i + 8].try_into().unwrap());
            assert!(
                (0.0..=0.9998).contains(&x1) && !x1.is_sign_negative(),
                "F64 unit-interval bound violated: {}",
                x1
            );
        }
    }

    // Per-band sigma map with `[0.0, 1.0]` clamp:
    let mut sig_le = Vec::new();
    for &s in &[0.01f64, 0.02, 0.04, 0.08] {
        sig_le.extend_from_slice(&s.to_le_bytes());
    }
    let mut cfg_sig = EncodeConfig::lpcodecd_default();
    cfg_sig.dither_mode = DitherMode::Seeded([3, 1, 4, 1]);
    cfg_sig.valid_range = ValidRange::between(0.0, 1.0);
    let (enc_sig, _) = encode_array_noise_sigma_map_with_policy(
        &f64_bytes,
        Dtype::F64,
        &[4, 16, 16],
        &cfg_sig,
        &sig_le,
        &[4, 1, 1],
        1.0,
        InvalidMapEntryPolicy::Error,
    )
    .unwrap();
    let dec_sig = decode_array(&enc_sig, n64).unwrap();
    for i in 0..n64 {
        let b = i / 256;
        let bound = 0.5 * [0.01, 0.02, 0.04, 0.08][b];
        let x0 = f64_vals[i];
        let x1 = f64::from_le_bytes(dec_sig.data[8 * i..8 * i + 8].try_into().unwrap());
        assert!((0.0..=1.0).contains(&x1) && !x1.is_sign_negative());
        assert!((x1 - x0).abs() <= bound);
    }
}

#[test]
fn valid_range_integers_reencode_zero_additional_error_and_rejections() {
    use lpcodec_lab::{
        DimPlan, DitherMode, OrderStrategy, Tolerance, ValidRange, pack_int_elements,
        reencode_preserving_dither, unpack_int_elements,
    };

    // 1. `reencode_preserving_dither` across changed `subchunk_shape` and `order_strategy` produces
    //    ZERO additional error (`bit-for-bit identical` decoded values) even on clamped boundary pixels!
    let shape = [48usize, 48usize];
    let n = shape[0] * shape[1];
    let mut f32_bytes = Vec::with_capacity(n * 4);
    for r in 0..shape[0] {
        for c in 0..shape[1] {
            let v = match (r + c) % 6 {
                0 => 0.0f32,
                1 => 0.002f32,
                4 => 0.998f32,
                5 => 1.0f32,
                _ => ((r * shape[1] + c) as f32) / (n as f32),
            };
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let mut cfg1 = EncodeConfig::lpcodecd_default();
    cfg1.subchunk_shape = Some(vec![16, 16]);
    cfg1.order_strategy = OrderStrategy::Fixed(DimPlan::new(vec![0, 1], vec![1, 1]).unwrap());
    cfg1.tolerance = Tolerance::Absolute { max_error: 0.025 };
    cfg1.dither_mode = DitherMode::Seeded([0x1234, 0x5678, 0x9ABC, 0xDEF0]);
    cfg1.valid_range = ValidRange::between(0.0, 1.0);

    let (enc1, _) = encode_array(&f32_bytes, Dtype::F32, &shape, &cfg1).unwrap();
    let dec1 = decode_array(&enc1, n).unwrap();

    // Re-encode with completely different tile shape (`24x12`), transposed axis order (`[1, 0]`),
    // and `valid_range = ValidRange::None` (automatically inherited from `enc1`'s chunk header!).
    let mut cfg2 = EncodeConfig::lpcodecd_default();
    cfg2.subchunk_shape = Some(vec![24, 12]);
    cfg2.order_strategy = OrderStrategy::Fixed(DimPlan::new(vec![1, 0], vec![1, 1]).unwrap());
    cfg2.tolerance = Tolerance::Absolute { max_error: 0.025 };
    let (enc2, _) = reencode_preserving_dither(&enc1, &cfg2, n).unwrap();
    let dec2 = decode_array(&enc2, n).unwrap();
    assert_eq!(
        dec1.data, dec2.data,
        "reencode_preserving_dither must introduce zero additional error even on clamped [0, 1] rails"
    );

    // 2. Integer `ValidRange` on `I16` (`[0, 500]`) and ML `I4` (`[0, 7]`) with `nodata = -1` / `-8`.
    let mut i4_vals = Vec::with_capacity(256);
    for i in 0..256 {
        if i == 13 {
            i4_vals.push(-8); // nodata sentinel outside `[0, 7]`!
        } else {
            i4_vals.push((i % 8) as i64);
        }
    }
    let i4_packed = pack_int_elements(&i4_vals, Dtype::I4).unwrap();
    let mut cfg_i4 = EncodeConfig::lpcodecd_default();
    cfg_i4.nodata = NodataValue::from_int(Dtype::I4, -8);
    cfg_i4.tolerance = Tolerance::Absolute { max_error: 2.0 };
    cfg_i4.dither_mode = DitherMode::Seeded([7, 7, 7, 7]);
    cfg_i4.valid_range = ValidRange::int_bounds(Some(0), Some(7), Dtype::I4).unwrap();
    let (enc_i4, _) = encode_array(&i4_packed, Dtype::I4, &[16, 16], &cfg_i4).unwrap();
    let dec_i4 = unpack_int_elements(&decode_array(&enc_i4, 256).unwrap().data, Dtype::I4, 256).unwrap();
    for (i, (&v0, &v1)) in i4_vals.iter().zip(dec_i4.iter()).enumerate() {
        if i == 13 {
            assert_eq!(v1, -8, "nodata sentinel -8 must bypass [0, 7] clamp");
        } else {
            assert!((0..=7).contains(&v1), "int4 ValidRange [0, 7] violated: {}", v1);
            assert!((v1 - v0).abs() <= 2);
        }
    }
    let mut cfg_i4_re = cfg_i4.clone();
    cfg_i4_re.subchunk_shape = Some(vec![8, 8]);
    let (enc_i4_re, _) = reencode_preserving_dither(&enc_i4, &cfg_i4_re, 256).unwrap();
    assert_eq!(
        decode_array(&enc_i4_re, 256).unwrap().data,
        decode_array(&enc_i4, 256).unwrap().data
    );

    // 3. Rejections: out-of-range finite input, inverted bounds, and `StrictlyPositive` on `int1`.
    let bad_in = pack_int_elements(&[-1, 0, 1, 2], Dtype::I8).unwrap();
    let mut cfg_bad = EncodeConfig::lpcodecd_default();
    cfg_bad.tolerance = Tolerance::Absolute { max_error: 1.0 };
    cfg_bad.valid_range = ValidRange::NonNegative;
    assert!(encode_array(&bad_in, Dtype::I8, &[4], &cfg_bad).is_err());

    cfg_bad.valid_range = ValidRange::between(5.0, 2.0);
    assert!(encode_array(&[0, 1, 2, 3], Dtype::U8, &[4], &cfg_bad).is_err());

    let i1_in = pack_int_elements(&[0, -1, 0, 0], Dtype::I1).unwrap();
    cfg_bad.valid_range = ValidRange::StrictlyPositive;
    assert!(encode_array(&i1_in, Dtype::I1, &[4], &cfg_bad).is_err());

    // 4. Crafted adversarial wire headers: reject non-canonical `IntBits(8)` (`tag 12, w-1 = 7`)
    //    and non-canonical `valid_range` (`mask == 0` or `min > max` or `NaN` float rail).
    let mut noncanon_i8 = BitWriter::new();
    noncanon_i8.write_aligned_bytes(&lpcodec_lab::MAGIC);
    noncanon_i8.write_bits(12, 4); // IntBits escape tag
    noncanon_i8.write_bits(7, 6); // w = 8 (must use canonical tag 0 = Dtype::I8!)
    noncanon_i8.write_bits(1, 4); // ndim = 1
    noncanon_i8.write_bit(true); // chunk_is_raw = 1
    noncanon_i8.write_bits(1, 32); // shape = [1]
    noncanon_i8.write_aligned_bytes(&[0u8]);
    assert!(decode_array(&noncanon_i8.finish(), 16).is_err());
}

#[test]
fn phase1b_pipe_ema_microblock_channelref_and_stat_gates() {
    use lpcodec_lab::{
        ChannelMode, DimPlan, DitherMode, InvalidMapEntryPolicy, OrderStrategy, Tolerance,
        decode_array_with_threads, decode_subchunks_box, encode_array_noise_sigma_map_with_policy,
        reencode_preserving_dither,
    };

    // 1. Hard statistical error gates (`|AC1| ≈ 0`, `|corr(x, e)| ≈ 0`, `1/sqrt(M)` parcel
    //    averaging, seam `BGER ≈ 1.00`, and `reencode_preserving_dither` byte identity) across
    //    `16,384`, `2,048`, and `512`-element sub-chunks on a gentle 2D smooth field at coarse step
    //    (exercising Track B `EMA` + Stage-2 polish and Track C `PIPE` `< 1 bit/elem` coding!).
    let h = 128usize;
    let w = 128usize;
    let n = h * w;
    let mut ramp_vals = vec![0.0f32; n];
    let mut ramp_bytes = Vec::with_capacity(n * 4);
    for y in 0..h {
        for x in 0..w {
            let v = 10.0f32
                + 0.015f32 * (y as f32)
                + 0.011f32 * (x as f32)
                + 0.35f32 * (((y as f32) * 0.07).sin() * ((x as f32) * 0.05).cos());
            ramp_vals[y * w + x] = v;
            ramp_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }

    let max_err = 0.25f64; // Delta = 0.50 >> local innovation -> PIPE breaks well below 1 bit/elem!
    for sc_target in [16384usize, 2048, 512] {
        let mut cfg = EncodeConfig::lpcodecd_default();
        cfg.subchunk_target_elems = sc_target;
        cfg.tolerance = Tolerance::Absolute { max_error: max_err };
        cfg.dither_mode = DitherMode::Seeded([0xCAFE_BABE, 0x1234_5678, 0x90AB_CDEF, 0x55AA_55AA]);

        let (enc1, stats1) = encode_array(&ramp_bytes, Dtype::F32, &[h, w], &cfg).unwrap();
        cfg.num_threads = 4;
        let (enc4, _) = encode_array(&ramp_bytes, Dtype::F32, &[h, w], &cfg).unwrap();
        assert_eq!(enc1, enc4, "multithreaded byte identity failed at sc={}", sc_target);

        if sc_target == 16384 {
            let bits_per_elem = (enc1.len() as f64 * 8.0) / (n as f64);
            assert!(
                bits_per_elem < 0.75,
                "PIPE conditional dither coder should break well below 1 bit/elem, got {:.3} b/el",
                bits_per_elem
            );
        }

        let dec = decode_array_with_threads(&enc1, n, 4).unwrap();
        let mut errs = vec![0.0f64; n];
        for i in 0..n {
            let x_hat = f32::from_le_bytes(dec.data[4 * i..4 * i + 4].try_into().unwrap()) as f64;
            let e = x_hat - (ramp_vals[i] as f64);
            assert!(e.abs() <= max_err, "bound violated at sc={} idx={}: {}", sc_target, i, e);
            errs[i] = e;
        }

        // Statistical Gate A: Zero bias & expected uniform variance `Delta^2 / 12`
        let mean_e = errs.iter().sum::<f64>() / (n as f64);
        let var_e = errs.iter().map(|&e| (e - mean_e).powi(2)).sum::<f64>() / (n as f64);
        let expected_var = (2.0 * max_err).powi(2) / 12.0;
        assert!(mean_e.abs() < 0.025 * max_err, "bias too large: {}", mean_e);
        assert!(
            (var_e - expected_var).abs() < 0.08 * expected_var,
            "variance {} drifted from Uniform Delta^2/12 = {}",
            var_e,
            expected_var
        );

        // Statistical Gate B: Zero source-error correlation `|corr(X, E)| < 0.03`
        let mean_x = ramp_vals.iter().map(|&v| v as f64).sum::<f64>() / (n as f64);
        let var_x = ramp_vals
            .iter()
            .map(|&v| (v as f64 - mean_x).powi(2))
            .sum::<f64>()
            / (n as f64);
        let cov_xe = ramp_vals
            .iter()
            .zip(errs.iter())
            .map(|(&x, &e)| (x as f64 - mean_x) * (e - mean_e))
            .sum::<f64>()
            / (n as f64);
        let corr_xe = cov_xe / (var_x.sqrt() * var_e.sqrt());
        assert!(corr_xe.abs() < 0.03, "source-error correlation too high: {}", corr_xe);

        // Statistical Gate C: Zero spatial lag-1 autocorrelation `|AC1| < 0.03` & `1/sqrt(M)` scaling
        let mut ac_x = 0.0f64;
        let mut ac_cnt = 0usize;
        for y in 0..h {
            for x in 1..w {
                ac_x += (errs[y * w + x] - mean_e) * (errs[y * w + x - 1] - mean_e);
                ac_cnt += 1;
            }
        }
        let ac1 = (ac_x / (ac_cnt as f64)) / var_e;
        assert!(ac1.abs() < 0.035, "spatial lag-1 autocorrelation too high: {}", ac1);

        // `8x8` (`M = 64`) parcel average RMS must shrink by `~1/sqrt(64) = 1/8`:
        let mut parcel_sq = 0.0f64;
        let mut n_parcels = 0usize;
        for py in (0..h).step_by(8) {
            for px in (0..w).step_by(8) {
                let mut s = 0.0f64;
                for dy in 0..8 {
                    for dx in 0..8 {
                        s += errs[(py + dy) * w + (px + dx)];
                    }
                }
                let p_mean = s / 64.0;
                parcel_sq += p_mean * p_mean;
                n_parcels += 1;
            }
        }
        let parcel_rms = (parcel_sq / (n_parcels as f64)).sqrt();
        let point_rms = var_e.sqrt();
        assert!(
            parcel_rms < 0.20 * point_rms,
            "64-pixel parcel RMS {} failed 1/sqrt(M) scaling vs point RMS {}",
            parcel_rms,
            point_rms
        );

        // Statistical Gate D: Tile-boundary seam ratio `BGER ≈ 1.00` when tiled (`sc < 16384`)
        if stats1.subchunk_shape[1] < w {
            let sc_x = stats1.subchunk_shape[1];
            let mut bnd_sq = 0.0f64;
            let mut bnd_n = 0usize;
            let mut int_sq = 0.0f64;
            let mut int_n = 0usize;
            for y in 0..h {
                for x in 1..w {
                    let ge = errs[y * w + x] - errs[y * w + x - 1];
                    if x % sc_x == 0 {
                        bnd_sq += ge * ge;
                        bnd_n += 1;
                    } else {
                        int_sq += ge * ge;
                        int_n += 1;
                    }
                }
            }
            let bger = (bnd_sq / (bnd_n as f64)).sqrt() / (int_sq / (int_n as f64)).sqrt();
            assert!(
                (0.88..=1.12).contains(&bger),
                "tile boundary seam BGER={} out of [0.88, 1.12] at sc={}",
                bger,
                sc_target
            );
        }

        // Re-encode with transposed order & different sub-chunk shape -> zero additional error!
        let mut cfg_re = EncodeConfig::lpcodecd_default();
        cfg_re.subchunk_shape = Some(vec![24, 24]);
        cfg_re.order_strategy = OrderStrategy::Fixed(DimPlan::new(vec![1, 0], vec![1, 1]).unwrap());
        cfg_re.tolerance = Tolerance::Absolute { max_error: max_err };
        let (enc_re, _) = reencode_preserving_dither(&enc1, &cfg_re, n).unwrap();
        assert_eq!(decode_array(&enc_re, n).unwrap().data, dec.data);
    }

    // 2. Track A Micro-Block (`FloatAbs` half-octave & `Int` mixed lossless+dyadic) round-trip + box decode:
    let shape3 = [8usize, 32, 32];
    let n3 = 8 * 32 * 32;
    let mut f_het = Vec::with_capacity(n3 * 4);
    let mut i_het = Vec::with_capacity(n3 * 2);
    let mut sig_f_le = Vec::with_capacity(n3 * 8);
    let mut sig_i_le = Vec::with_capacity(n3 * 8);
    for z in 0..8 {
        for y in 0..32 {
            for x in 0..32 {
                let v_f = 50.0f32 + 0.3f32 * (y as f32) + 0.2f32 * (x as f32) + (z as f32);
                let v_i = (500 + 4 * (y as i16) + 3 * (x as i16) + 10 * (z as i16)) as i16;
                f_het.extend_from_slice(&v_f.to_le_bytes());
                i_het.extend_from_slice(&v_i.to_le_bytes());
                // Spatially + temporally varying sigma (1.0x .. 18.0x across quadrants & epochs):
                let sf = 0.02 * (1.0 + 1.5 * ((y / 8) as f64) + 2.5 * ((z / 2) as f64));
                let si = if z == 0 && y < 8 {
                    0.8 // `< 1.0` -> forces `step = 1` lossless micro-block!
                } else {
                    2.0 * (1.0 + 2.0 * ((y / 8) as f64) + 4.0 * ((z / 2) as f64))
                };
                sig_f_le.extend_from_slice(&sf.to_le_bytes());
                sig_i_le.extend_from_slice(&si.to_le_bytes());
            }
        }
    }
    let mut cfg_mb = EncodeConfig::lpcodecd_default();
    cfg_mb.subchunk_shape = Some(vec![4, 32, 32]);
    cfg_mb.dither_mode = DitherMode::Seeded([10, 20, 30, 40]);
    let (enc_fmb, _) = encode_array_noise_sigma_map_with_policy(
        &f_het,
        Dtype::F32,
        &shape3,
        &cfg_mb,
        &sig_f_le,
        &shape3,
        2.0,
        InvalidMapEntryPolicy::Lossless,
    )
    .unwrap();
    let dec_fmb = decode_array(&enc_fmb, n3).unwrap();
    let box_fmb = decode_subchunks_box(&enc_fmb, &[2, 4, 4], &[6, 20, 20], n3).unwrap();
    assert_eq!(box_fmb.shape, vec![4, 16, 16]);

    let (enc_imb, _) = encode_array_noise_sigma_map_with_policy(
        &i_het,
        Dtype::I16,
        &shape3,
        &cfg_mb,
        &sig_i_le,
        &shape3,
        2.0,
        InvalidMapEntryPolicy::Lossless,
    )
    .unwrap();
    let dec_imb = decode_array(&enc_imb, n3).unwrap();
    for idx in 0..n3 {
        let sf = f64::from_le_bytes(sig_f_le[8 * idx..8 * idx + 8].try_into().unwrap());
        let x0 = f32::from_le_bytes(f_het[4 * idx..4 * idx + 4].try_into().unwrap()) as f64;
        let x1 = f32::from_le_bytes(dec_fmb.data[4 * idx..4 * idx + 4].try_into().unwrap()) as f64;
        assert!((x1 - x0).abs() <= sf * (1.0 + 1e-6));

        let si = f64::from_le_bytes(sig_i_le[8 * idx..8 * idx + 8].try_into().unwrap());
        let i0 = i16::from_le_bytes(i_het[2 * idx..2 * idx + 2].try_into().unwrap()) as i64;
        let i1 = i16::from_le_bytes(dec_imb.data[2 * idx..2 * idx + 2].try_into().unwrap()) as i64;
        if si < 1.0 {
            assert_eq!(i1, i0, "sub-1.0 sigma integer micro-block must be exact lossless");
        } else {
            assert!(((i1 - i0).abs() as f64) <= si);
        }
    }

    // 3. Track D `ChannelRef` (`0 <= ref_c < c` where band 3 copies band 0 while bands 1 & 2 are uncorrelated):
    let ch_shape = [32usize, 32, 4];
    let n_ch = 32 * 32 * 4;
    let mut ch_bytes = Vec::with_capacity(n_ch * 2);
    for y in 0..32 {
        for x in 0..32 {
            let b0 = (200 + 7 * (y as i16) + 5 * (x as i16) + (((y * 13 + x * 7) % 19) as i16)) as i16;
            let b1 = ((((y * 97 + x * 31) % 251) as i16) - 125) * 4;
            let b2 = ((((y * 53 + x * 89) % 241) as i16) - 120) * 4;
            let b3 = b0 + (((y + x) % 3) as i16 - 1); // strongly correlated with band `0` (`ref_c = 0 != c - 1`)!
            for b in [b0, b1, b2, b3] {
                ch_bytes.extend_from_slice(&b.to_le_bytes());
            }
        }
    }
    let mut cfg_ch = EncodeConfig::lpcodecd_default();
    cfg_ch.order_strategy = OrderStrategy::Fixed(DimPlan::new(vec![0, 1, 2], vec![1, 1, 1]).unwrap());
    cfg_ch.channel_mode = ChannelMode::Force;
    let (enc_ch, _) = encode_array(&ch_bytes, Dtype::I16, &ch_shape, &cfg_ch).unwrap();
    let mut cfg_noch = cfg_ch.clone();
    cfg_noch.channel_mode = ChannelMode::Off;
    let (enc_noch, _) = encode_array(&ch_bytes, Dtype::I16, &ch_shape, &cfg_noch).unwrap();
    assert!(
        enc_ch.len() + 200 < enc_noch.len(),
        "ChannelRef (b3 <- b0) should beat ChannelMode::Off ({} vs {})",
        enc_ch.len(),
        enc_noch.len()
    );
    assert_eq!(decode_array(&enc_ch, n_ch).unwrap().data, ch_bytes);
}

#[test]
fn phase1c_effort_presets_mt_byte_identity_and_partial_box_equivalence() {
    use lpcodec_lab::{
        DitherMode, Effort, InvalidMapEntryPolicy, ValidRange, decode_array_with_threads,
        decode_subchunks_box,
    };

    let shape = [6usize, 48, 48];
    let n = 6 * 48 * 48;
    let mut raw_f32 = Vec::with_capacity(n * 4);
    let mut sigma_le = Vec::with_capacity(n * 8);
    for t in 0..6 {
        for y in 0..48 {
            for x in 0..48 {
                let is_land = y < 8 && x < 10; // continental mask (`gap >= 3`)
                let is_speckle = y == 25 && (x == 17 || x == 18); // 2-pixel isolated speckle (`gap == 2`)
                let val = if is_land || is_speckle {
                    f32::NAN
                } else {
                    10.0 + 0.25 * (y as f32) + 0.15 * (x as f32) + 0.4 * ((t + y) as f32).sin()
                };
                raw_f32.extend_from_slice(&val.to_le_bytes());
                let sig = if y < 24 { 0.05f64 } else { 0.40f64 };
                sigma_le.extend_from_slice(&sig.to_le_bytes());
            }
        }
    }

    for effort in [Effort::Fast, Effort::Default, Effort::Best] {
        // 1. Lossless 1T == 4T byte identity & round-trip:
        let mut cfg_1t = EncodeConfig::lpcodecd_default().with_effort(effort);
        cfg_1t.nodata = NodataValue::FloatNaN;
        cfg_1t.subchunk_target_elems = 1024;
        let mut cfg_4t = cfg_1t.clone();
        cfg_4t.num_threads = 4;

        let (enc_1t, _) = encode_array(&raw_f32, Dtype::F32, &shape, &cfg_1t).unwrap();
        let (enc_4t, _) = encode_array(&raw_f32, Dtype::F32, &shape, &cfg_4t).unwrap();
        assert_eq!(enc_1t, enc_4t, "lossless 1T != 4T under {effort:?}");
        let dec_1t = decode_array(&enc_1t, n).unwrap();
        let dec_4t = decode_array_with_threads(&enc_1t, n, 4).unwrap();
        assert_eq!(dec_1t.data, raw_f32);
        assert_eq!(dec_4t.data, raw_f32);

        // Partial N-D bounding-box decode matches full decode:
        let box_start = [1usize, 10, 12];
        let box_end = [4usize, 30, 30];
        let box_shape = [3usize, 20, 18];
        let sub = decode_subchunks_box(&enc_1t, &box_start, &box_end, n).unwrap();
        for bt in 0..box_shape[0] {
            for by in 0..box_shape[1] {
                for bx in 0..box_shape[2] {
                    let gi = ((box_start[0] + bt) * 48 + (box_start[1] + by)) * 48 + (box_start[2] + bx);
                    let bi = (bt * box_shape[1] + by) * box_shape[2] + bx;
                    assert_eq!(&sub.data[4 * bi..4 * bi + 4], &dec_1t.data[4 * gi..4 * gi + 4]);
                }
            }
        }

        // 2. Heteroscedastic lossy (`FloatMicroblock` + `ValidRange::NonNegative`) 1T == 4T byte identity:
        let mut lcfg_1t = cfg_1t.clone();
        lcfg_1t.valid_range = ValidRange::NonNegative;
        lcfg_1t.dither_mode = DitherMode::Seeded([0x1122_3344, 0x5566_7788, 99, 0]);
        let mut lcfg_4t = lcfg_1t.clone();
        lcfg_4t.num_threads = 4;

        let (lenc_1t, _) = lpcodec_lab::encode_array_noise_sigma_map_with_policy(
            &raw_f32,
            Dtype::F32,
            &shape,
            &lcfg_1t,
            &sigma_le,
            &shape,
            1.0,
            InvalidMapEntryPolicy::Lossless,
        )
        .unwrap();
        let (lenc_4t, _) = lpcodec_lab::encode_array_noise_sigma_map_with_policy(
            &raw_f32,
            Dtype::F32,
            &shape,
            &lcfg_4t,
            &sigma_le,
            &shape,
            1.0,
            InvalidMapEntryPolicy::Lossless,
        )
        .unwrap();
        assert_eq!(lenc_1t, lenc_4t, "lossy 1T != 4T under {effort:?}");
        let ldec_1t = decode_array(&lenc_1t, n).unwrap();
        let ldec_4t = decode_array_with_threads(&lenc_1t, n, 4).unwrap();
        assert_eq!(ldec_1t.data, ldec_4t.data);
        for i in 0..n {
            let x0 = f32::from_le_bytes(raw_f32[4 * i..4 * i + 4].try_into().unwrap());
            let x1 = f32::from_le_bytes(ldec_1t.data[4 * i..4 * i + 4].try_into().unwrap());
            if x0.is_nan() {
                assert!(x1.is_nan());
            } else {
                let bound = 0.5 * f64::from_le_bytes(sigma_le[8 * i..8 * i + 8].try_into().unwrap());
                assert!(x1 >= 0.0 && ((x1 - x0).abs() as f64) <= bound + 1e-6);
            }
        }
    }
}

#[test]
fn main_parity_hardening_cast_prefix_and_zero_transcode_mux() {
    use lpcodec_lab::{
        DecodeOutputSpec, DitherMode, LpcodecError, RoundingMode, Tolerance, decode_array_as,
        decode_array_as_with_threads, derive_chunk_key, encode_subchunk_frame_at_index,
        gather_box_partial_decode_as_with_threads, mux_subchunk_frames, pack_int_elements,
        parse_chunk_directory, parse_chunk_directory_prefix, plan_box_partial_decode,
        reencode_preserving_dither,
    };

    // 1. Reciprocal Zarr `scale_offset` vs CF `scale_factor` downward rounding & invalid-input errors:
    let tol_cf = Tolerance::from_cf_physical_error(0.1, 0.3);
    let Tolerance::Absolute { max_error: cf_m } = tol_cf else {
        panic!("expected Absolute");
    };
    assert_eq!(cf_m.to_bits(), (0.1_f64 / 0.3_f64).to_bits() - 1);
    assert_eq!(Tolerance::from_cf_physical_error(0.1, -0.3), tol_cf);

    let so_a = f64::from_bits(0x3FF0_0000_0000_0001);
    let so_b = f64::from_bits(0x3FF8_0000_0000_0001);
    let tol_so = Tolerance::from_scale_offset_error(so_a, so_b);
    let Tolerance::Absolute { max_error: so_m } = tol_so else {
        panic!("expected Absolute");
    };
    assert_eq!(so_m.to_bits(), (so_a * so_b).to_bits() - 1);
    assert_eq!(Tolerance::from_scale_offset_error(so_a, -so_b), tol_so);

    for bad_tol in [
        Tolerance::from_cf_physical_error(0.1, 0.0),
        Tolerance::from_cf_physical_error(0.1, f64::NAN),
        Tolerance::from_cf_physical_error(-0.1, 0.3),
        Tolerance::from_scale_offset_error(0.1, 0.0),
        Tolerance::from_scale_offset_error(0.1, f64::INFINITY),
        Tolerance::from_scale_offset_error(-0.1, 10.0),
        Tolerance::from_noise_sigma(-1.0, -1.0),
        Tolerance::from_noise_sigma(-1.0, 0.5),
        Tolerance::from_noise_sigma(1.0, f64::NAN),
    ] {
        let mut bad_cfg = EncodeConfig::lpcodecd_default();
        bad_cfg.tolerance = bad_tol;
        assert!(
            encode_array(&0.0f32.to_le_bytes(), Dtype::F32, &[1], &bad_cfg).is_err(),
            "expected invalid tolerance {bad_tol:?} to fail encode_array"
        );
    }

    // `NodataValue::from_f64` single-step BF16 RNE & `U64 >= 2^63`:
    let double_round_f64 =
        f64::from_bits((1023u64 << 52) | (1u64 << 45) | (((1u64 << 15) - 1) << 29) | (1u64 << 28));
    assert_eq!(
        NodataValue::from_f64(Dtype::BF16, double_round_f64),
        NodataValue::Bits((127u64 << 7) | 1)
    );
    assert_eq!(
        NodataValue::from_f64(Dtype::U64, 10_000_000_000_000_000_000.0),
        NodataValue::Bits(10_000_000_000_000_000_000u64)
    );

    // 2. `exact_special_bits`, `preserve_signed_zero`, and `max_subchunk_shape`:
    let mut i16_spec = Vec::with_capacity(256 * 2);
    for i in 0..256usize {
        let v: i16 = if i == 13 {
            -9999
        } else if i == 77 || i == 199 {
            -32768
        } else {
            (i as i16) * 5 - 500
        };
        i16_spec.extend_from_slice(&v.to_le_bytes());
    }
    let mut cfg_sp = EncodeConfig::lpcodecd_default();
    cfg_sp.nodata = NodataValue::Bits((-9999i16 as u16) as u64);
    cfg_sp.tolerance = Tolerance::Absolute { max_error: 6.0 };
    cfg_sp.dither_mode = DitherMode::Seeded([9, 8, 7, 6]);
    cfg_sp.exact_special_bits = Some((-32768i16 as u16) as u64);
    cfg_sp.max_subchunk_shape = Some(vec![8, 8]);
    let (enc_sp, st_sp) = encode_array(&i16_spec, Dtype::I16, &[16, 16], &cfg_sp).unwrap();
    assert!(st_sp.subchunk_shape[0] <= 8 && st_sp.subchunk_shape[1] <= 8);
    let dec_sp = decode_array(&enc_sp, 256).unwrap();
    assert_eq!(
        i16::from_le_bytes(dec_sp.data[13 * 2..13 * 2 + 2].try_into().unwrap()),
        -9999
    );
    assert_eq!(
        i16::from_le_bytes(dec_sp.data[77 * 2..77 * 2 + 2].try_into().unwrap()),
        -32768
    );
    assert_eq!(
        i16::from_le_bytes(dec_sp.data[199 * 2..199 * 2 + 2].try_into().unwrap()),
        -32768
    );

    // `preserve_signed_zero = Some(true)` vs `Some(false)` in dithered `Absolute` mode:
    let f32_sz = [0.0f32, -0.0, 1.25, -2.5, f32::NAN, -0.0, 0.5, -0.5];
    let raw_sz: Vec<u8> = f32_sz.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
    for keep_sz in [true, false] {
        let mut cfg_sz = EncodeConfig::lpcodecd_default();
        cfg_sz.nodata = NodataValue::FloatNaN;
        cfg_sz.tolerance = Tolerance::Absolute { max_error: 0.05 };
        cfg_sz.dither_mode = DitherMode::Seeded([1, 2, 3, 4]);
        cfg_sz.preserve_zero_in_lossy = true;
        cfg_sz.preserve_signed_zero = Some(keep_sz);
        let (enc_sz, _) = encode_array(&raw_sz, Dtype::F32, &[2, 4], &cfg_sz).unwrap();
        let dec_sz = decode_array(&enc_sz, 8).unwrap();
        let got_neg0 = u32::from_le_bytes(dec_sz.data[4..8].try_into().unwrap());
        if keep_sz {
            assert_eq!(got_neg0, (-0.0f32).to_bits());
        } else {
            assert_eq!(got_neg0, 0u32);
        }
    }

    // 3. Two-phase prefix directory (`DirectoryPrefixTooShort` retry), O(intersecting tiles) above 65,536 tiles,
    //    reader-side `out_dtype` (`Stochastic` 1T == 4T == partial == single-tile), and `int4 -> bf16/int8`:
    let shape_cast = [4usize, 32, 32];
    let n_cast = 4 * 32 * 32;
    let mut f32_cast = Vec::with_capacity(n_cast * 4);
    for i in 0..n_cast {
        let v = if i % 97 == 0 {
            -999.0f32
        } else {
            ((i as f32) * 0.137 - 200.0) * (if i % 53 == 0 { 500.0 } else { 1.0 })
        };
        f32_cast.extend_from_slice(&v.to_le_bytes());
    }
    let mut cfg_c = EncodeConfig::lpcodecd_default();
    cfg_c.nodata = NodataValue::Bits((-999.0f32).to_bits() as u64);
    cfg_c.subchunk_target_elems = 256;
    let (enc_c, _) = encode_array(&f32_cast, Dtype::F32, &shape_cast, &cfg_c).unwrap();

    // Two-phase HTTP prefix fetch simulation (`26` B -> header window -> exact directory `needed_bytes`!):
    let mut cur_need = 26usize;
    let dir = loop {
        match parse_chunk_directory_prefix(&enc_c[..cur_need], Some(enc_c.len()), n_cast) {
            Ok(d) => break d,
            Err(LpcodecError::DirectoryPrefixTooShort { needed_bytes }) => {
                assert!(needed_bytes > cur_need);
                cur_need = needed_bytes;
            }
            Err(e) => panic!("unexpected prefix error: {e:?}"),
        }
    };
    assert!(dir.num_tiles() >= 8);

    let spec = DecodeOutputSpec::new(Dtype::F16)
        .with_rounding(RoundingMode::stochastic_u128(0xABCD_EF01_2345_6789))
        .with_saturate_overflow(true)
        .with_nodata_to_nan(true);
    let full_1t = decode_array_as(&enc_c, spec, n_cast).unwrap();
    let full_4t = decode_array_as_with_threads(&enc_c, spec, n_cast, 4).unwrap();
    assert_eq!(full_1t.data, full_4t.data, "Stochastic out_dtype 1T != 4T");

    let b_start = [1usize, 5, 7];
    let b_end = [3usize, 25, 29];
    let plan = plan_box_partial_decode(&dir, &b_start, &b_end, n_cast).unwrap();
    assert!(plan.total_bytes < enc_c.len());
    let fetched: Vec<&[u8]> = plan
        .byte_ranges
        .iter()
        .map(|&(off, len)| &enc_c[off..off + len])
        .collect();
    let box_dec = gather_box_partial_decode_as_with_threads(&dir, &plan, &fetched, spec, 4).unwrap();
    for bt in 0..2 {
        for by in 0..20 {
            for bx in 0..22 {
                let gi = ((1 + bt) * 32 + (5 + by)) * 32 + (7 + bx);
                let bi = (bt * 20 + by) * 22 + bx;
                assert_eq!(&box_dec.data[2 * bi..2 * bi + 2], &full_1t.data[2 * gi..2 * gi + 2]);
            }
        }
    }
    // Single-tile streaming matches full decode on tile 0:
    let tm0 = dir.tile_meta(0).unwrap();
    let t0_dec = dir
        .decode_tile_as(0, &enc_c[tm0.byte_offset..tm0.byte_offset + tm0.byte_len], spec)
        .unwrap();
    assert_eq!(t0_dec.shape, tm0.shape);

    // `int4` (`IntBits(4)`) -> `int8` & `bf16` reader-side widening:
    let i4_vals: Vec<i64> = (0..128).map(|i| ((i % 16) as i64) - 8).collect();
    let i4_packed = pack_int_elements(&i4_vals, Dtype::IntBits(4)).unwrap();
    let (enc_i4, _) =
        encode_array(&i4_packed, Dtype::IntBits(4), &[16, 8], &EncodeConfig::lpcodecd_default())
            .unwrap();
    let dec_i8 = decode_array_as(&enc_i4, DecodeOutputSpec::new(Dtype::I8), 128).unwrap();
    for (i, &b) in dec_i8.data.iter().enumerate() {
        assert_eq!(b as i8 as i64, i4_vals[i]);
    }
    let dec_bf16 = decode_array_as(&enc_i4, DecodeOutputSpec::new(Dtype::BF16), 128).unwrap();
    for i in 0..128 {
        let u = u16::from_le_bytes([dec_bf16.data[2 * i], dec_bf16.data[2 * i + 1]]);
        let f = f32::from_bits((u as u32) << 16);
        assert_eq!(f as i64, i4_vals[i]);
    }

    // Fast `O(intersecting tiles)` planning above 65,536 tiles (`70,000` 4-element `u16` tiles):
    let big_n = 280_000usize;
    let big_u16 = vec![42u8; big_n * 2];
    let mut cfg_big = EncodeConfig::lpcodecd_fast();
    cfg_big.subchunk_shape = Some(vec![4]);
    let (enc_big, _) = encode_array(&big_u16, Dtype::U16, &[big_n], &cfg_big).unwrap();
    let dir_big = parse_chunk_directory(&enc_big, big_n).unwrap();
    assert_eq!(dir_big.num_tiles(), 70_000);
    let plan_big = plan_box_partial_decode(&dir_big, &[200_000], &[200_040], 64).unwrap();
    assert_eq!(plan_big.tiles.len(), 10);

    // 4. Zero-transcode C-order dithered frame muxing (`encode_subchunk_frame_at_index` + `mux_subchunk_frames`):
    let k_frames = 4usize;
    let fh = 16usize;
    let fw = 16usize;
    let shared_ck = derive_chunk_key(0x2026_1219_CAFE_BABE, &[0, 0, 0]);
    let mut fcfg = EncodeConfig::lpcodecd_default();
    fcfg.tolerance = Tolerance::Absolute { max_error: 3.0 }; // odd step = 7
    fcfg.dither_mode = DitherMode::seeded_u128(shared_ck);

    let mut all_orig = Vec::with_capacity(k_frames * fh * fw * 2);
    let mut frame_pkts = Vec::with_capacity(k_frames);
    for t in 0..k_frames {
        let mut fbytes = Vec::with_capacity(fh * fw * 2);
        for y in 0..fh {
            for x in 0..fw {
                let v = (100 + 4 * (t as i16) + 3 * (y as i16) + 2 * (x as i16)) as i16;
                fbytes.extend_from_slice(&v.to_le_bytes());
                all_orig.extend_from_slice(&v.to_le_bytes());
            }
        }
        frame_pkts.push(
            encode_subchunk_frame_at_index(&fbytes, Dtype::I16, &[fh, fw], t, &fcfg).unwrap(),
        );
    }
    let frame_refs: Vec<&[u8]> = frame_pkts.iter().map(|v| v.as_slice()).collect();
    let muxed = mux_subchunk_frames(&frame_refs).unwrap();
    let dec_mux = decode_array(&muxed, k_frames * fh * fw).unwrap();
    assert_eq!(dec_mux.shape, vec![k_frames, fh, fw]);
    for i in 0..(k_frames * fh * fw) {
        let v0 = i16::from_le_bytes([all_orig[2 * i], all_orig[2 * i + 1]]);
        let v1 = i16::from_le_bytes([dec_mux.data[2 * i], dec_mux.data[2 * i + 1]]);
        assert!((v1 - v0).abs() <= 3, "muxed dithered frame bound violated: {v0} vs {v1}");
    }
    // Re-tiling the muxed `[1, 16, 16]` chunk into `[4, 8, 8]` adds ZERO quantization error!
    let mut retile_cfg = fcfg.clone();
    retile_cfg.subchunk_shape = Some(vec![4, 8, 8]);
    let (retiled, _) = reencode_preserving_dither(&muxed, &retile_cfg, k_frames * fh * fw).unwrap();
    let dec_retiled = decode_array(&retiled, k_frames * fh * fw).unwrap();
    assert_eq!(
        dec_retiled.data, dec_mux.data,
        "re-tiling zero-transcode muxed chunk must add ZERO quantization error!"
    );

    // 5. In-band scalar `nodata = -1024` adjacent to valid `-1023` lung-air voxels + polar `0` re-tiling:
    //    Valid `-1023` must NEVER dither onto `nodata = -1024`, and `reencode_preserving_dither` across
    //    tiles where `0` is >50% vs <50% must stay 100% bit-for-bit drift-free!
    let mut ct_bytes = Vec::with_capacity(64 * 64 * 2);
    for y in 0..64usize {
        for x in 0..64usize {
            let v: i16 = if y < 8 {
                -1024 // nodata air outside gantry
            } else if y < 24 {
                -1023 + ((x % 3) as i16) // valid lung air right next to -1024!
            } else if y < 48 {
                0 // polar 0.00 °C plateau (>50% in [16, 16] tiles, <50% in [64, 64] tile!)
            } else {
                -180 + (x as i16) // sub-zero polar water (`has_neg = true`)
            };
            ct_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let mut cfg_ct1 = EncodeConfig::lpcodecd_default();
    cfg_ct1.nodata = NodataValue::Bits((-1024i16 as u16) as u64);
    cfg_ct1.tolerance = Tolerance::Absolute { max_error: 4.0 };
    cfg_ct1.dither_mode = DitherMode::Seeded([0xC7_1024, 1, 2, 3]);
    cfg_ct1.subchunk_shape = Some(vec![16, 16]);
    let (enc_ct1, _) = encode_array(&ct_bytes, Dtype::I16, &[64, 64], &cfg_ct1).unwrap();
    let dec_ct1 = decode_array(&enc_ct1, 4096).unwrap();
    for i in 0..4096 {
        let orig_v = i16::from_le_bytes([ct_bytes[2 * i], ct_bytes[2 * i + 1]]);
        let got_v = i16::from_le_bytes([dec_ct1.data[2 * i], dec_ct1.data[2 * i + 1]]);
        if orig_v == -1024 {
            assert_eq!(got_v, -1024);
        } else {
            assert_ne!(got_v, -1024, "valid voxel {orig_v} collided with nodata -1024 at {i}!");
            assert!((got_v - orig_v).abs() <= 4);
        }
    }
    let mut cfg_ct2 = cfg_ct1.clone();
    cfg_ct2.subchunk_shape = Some(vec![64, 64]);
    let (enc_ct2, _) = reencode_preserving_dither(&enc_ct1, &cfg_ct2, 4096).unwrap();
    let dec_ct2 = decode_array(&enc_ct2, 4096).unwrap();
    assert_eq!(
        dec_ct2.data, dec_ct1.data,
        "re-tiling across nodata-adjacent & 0-plateau tiles drifted!"
    );
}

#[test]
fn track_a_closure_smooth_knot_compand_wide_rail_and_hetero_retile() {
    use lpcodec_lab::{
        DecodeOutputSpec, DimPlan, DitherMode, InvalidMapEntryPolicy, LpcodecError, OrderStrategy,
        Tolerance, ValidRange, decode_array_as_with_threads,
        encode_array_noise_sigma_map_with_policy, gather_box_partial_decode_as_with_threads,
        pack_int_elements, parse_chunk_directory_prefix, plan_box_partial_decode,
        reencode_preserving_dither,
    };

    // 1. Smooth 2D spatial `sigma_map` (`SmoothKnotFloat`) + isolated `sigma == 0` lossless pixels + `NaN`:
    //    Verify bounds, two-step HTTP prefix directory parsing over `SmoothKnot`, partial-box equivalence,
    //    AND 10-generation decode-blind arbitrary-shape `reencode_preserving_dither` (without passing
    //    `sigma_map` or `tolerance`!).
    let sh = [96usize, 96usize];
    let n = sh[0] * sh[1];
    let mut f32_bytes = Vec::with_capacity(n * 4);
    let mut sig_bytes = Vec::with_capacity(n * 8);
    let mut sig_vals = Vec::with_capacity(n);
    for y in 0..sh[0] {
        for x in 0..sh[1] {
            let idx = y * sh[1] + x;
            let v = if idx == 77 {
                f32::NAN
            } else {
                3.0 * ((y as f32) * 0.06).sin() + 2.0 * ((x as f32) * 0.05).cos()
            };
            let s = if idx == 205 || idx == 4001 {
                0.0f64 // exact lossless ROI pixels!
            } else {
                0.004 * 32.0_f64.powf(((x + y) as f64) / ((sh[0] + sh[1] - 2) as f64))
            };
            f32_bytes.extend_from_slice(&v.to_le_bytes());
            sig_bytes.extend_from_slice(&s.to_le_bytes());
            sig_vals.push(s);
        }
    }

    let mut cfg1 = EncodeConfig::lpcodecd_default();
    cfg1.nodata = NodataValue::FloatNaN;
    cfg1.subchunk_shape = Some(vec![32, 32]);
    cfg1.dither_mode = DitherMode::Seeded([0x11, 0x22, 0x33, 0x44]);
    let (enc1, _) = encode_array_noise_sigma_map_with_policy(
        &f32_bytes,
        Dtype::F32,
        &sh,
        &cfg1,
        &sig_bytes,
        &sh,
        1.0, // max_error_i = 0.5 * sigma_i
        InvalidMapEntryPolicy::Lossless,
    )
    .unwrap();
    let dec1 = decode_array(&enc1, n).unwrap();

    for i in 0..n {
        let b0 = &f32_bytes[4 * i..4 * i + 4];
        let b1 = &dec1.data[4 * i..4 * i + 4];
        let x0 = f32::from_le_bytes(b0.try_into().unwrap());
        let x1 = f32::from_le_bytes(b1.try_into().unwrap());
        if i == 77 {
            assert!(x1.is_nan());
        } else if sig_vals[i] == 0.0 {
            assert_eq!(b0, b1, "sigma==0 pixel {i} must be preserved bit-for-bit!");
        } else {
            assert!(
                ((x1 as f64) - (x0 as f64)).abs() <= 0.5 * sig_vals[i] + 1e-7,
                "SmoothKnot bound violated at {i}: {x0} vs {x1} (bound {})",
                0.5 * sig_vals[i]
            );
        }
    }

    // Two-step prefix parse starting from 24 bytes (covers `SmoothKnot` packet + directory cleanly):
    let mut need = 24usize;
    let dir = loop {
        match parse_chunk_directory_prefix(&enc1[..need], Some(enc1.len()), n) {
            Ok(d) => break d,
            Err(LpcodecError::DirectoryPrefixTooShort { needed_bytes }) => {
                assert!(needed_bytes > need);
                need = needed_bytes;
            }
            Err(e) => panic!("unexpected SmoothKnot prefix error: {e:?}"),
        }
    };
    let box_plan = plan_box_partial_decode(&dir, &[10, 15], &[70, 80], n).unwrap();
    let slices: Vec<&[u8]> = box_plan
        .byte_ranges
        .iter()
        .map(|&(o, l)| &enc1[o..o + l])
        .collect();
    let f16_spec = DecodeOutputSpec::new(Dtype::F16);
    let full_f16 = decode_array_as_with_threads(&enc1, f16_spec, n, 4).unwrap();
    let part_f16 =
        gather_box_partial_decode_as_with_threads(&dir, &box_plan, &slices, f16_spec, 4).unwrap();
    for ry in 0..60 {
        for rx in 0..65 {
            let gi = (10 + ry) * 96 + (15 + rx);
            let pi = ry * 65 + rx;
            assert_eq!(&part_f16.data[2 * pi..2 * pi + 2], &full_f16.data[2 * gi..2 * gi + 2]);
        }
    }

    // 10-generation decode-blind arbitrary-shape & axis-permutation re-tiling (NO `sigma_map`, NO `tolerance`!):
    let mut cur_enc = enc1.clone();
    let schedules = [
        (vec![48, 24], vec![1, 0]),
        (vec![16, 48], vec![0, 1]),
        (vec![24, 24], vec![1, 0]),
        (vec![96, 16], vec![0, 1]),
        (vec![12, 12], vec![1, 0]),
    ];
    for g in 0..10 {
        let (ref sc_g, ref pm_g) = schedules[g % schedules.len()];
        let mut rcfg = EncodeConfig::lpcodecd_default(); // Tolerance::Lossless! Inherited from header!
        rcfg.subchunk_shape = Some(sc_g.clone());
        rcfg.order_strategy = OrderStrategy::Fixed(DimPlan::new(pm_g.clone(), vec![1, 1]).unwrap());
        rcfg.num_threads = 4;
        let (next_enc, _) = reencode_preserving_dither(&cur_enc, &rcfg, n).unwrap();
        let next_dec = decode_array(&next_enc, n).unwrap();
        assert_eq!(
            next_dec.data, dec1.data,
            "SmoothKnot drifted on decode-blind re-tile generation {}!",
            g + 2
        );
        cur_enc = next_enc;
    }

    // 2. $C^0$ Piecewise-Dyadic Read-Plus-Shot-Noise Companding (`Tolerance::AbsAndRel`):
    //    Spans 6 orders of magnitude (`0.0` background up to `±50_000.0`), zero `shot_words`, zero drift!
    let sh_shot = [4usize, 32, 32];
    let n_shot = 4 * 32 * 32;
    let mut shot_bytes = Vec::with_capacity(n_shot * 4);
    for i in 0..n_shot {
        let sign = if (i % 7) == 0 { -1.0f32 } else { 1.0f32 };
        let mag = if i % 5 == 0 {
            0.0f32
        } else {
            1e-3f32 * 10.0f32.powf(((i % 64) as f32) / 8.0)
        };
        shot_bytes.extend_from_slice(&(sign * mag).to_le_bytes());
    }
    let abs_e = 0.002f64;
    let kb = 7u32;
    let rel_e = 1.0 / (2.0_f64.powi((kb as i32) + 1) + 1.0);
    let mut cfg_shot = EncodeConfig::lpcodecd_default();
    cfg_shot.tolerance = Tolerance::AbsAndRel {
        max_abs_error: abs_e,
        keepbits: kb,
    };
    cfg_shot.dither_mode = DitherMode::Seeded([0x55, 0x66, 0x77, 0x88]);
    cfg_shot.subchunk_shape = Some(vec![2, 16, 16]);
    let (enc_shot, _) = encode_array(&shot_bytes, Dtype::F32, &sh_shot, &cfg_shot).unwrap();
    let dec_shot = decode_array(&enc_shot, n_shot).unwrap();
    for i in 0..n_shot {
        let x0 = f32::from_le_bytes(shot_bytes[4 * i..4 * i + 4].try_into().unwrap()) as f64;
        let x1 = f32::from_le_bytes(dec_shot.data[4 * i..4 * i + 4].try_into().unwrap()) as f64;
        let bnd = abs_e.max(rel_e * x0.abs());
        assert!(
            (x1 - x0).abs() <= bnd + 1e-6 * bnd.max(1.0),
            "AbsAndRel compand bound violated at {i}: {x0} -> {x1} (bound {bnd})"
        );
    }
    let mut rcfg_shot = EncodeConfig::lpcodecd_default();
    rcfg_shot.subchunk_shape = Some(vec![4, 8, 32]);
    rcfg_shot.order_strategy = OrderStrategy::Fixed(DimPlan::new(vec![2, 0, 1], vec![1, 1, 1]).unwrap());
    let (enc_shot2, _) = reencode_preserving_dither(&enc_shot, &rcfg_shot, n_shot).unwrap();
    assert_eq!(decode_array(&enc_shot2, n_shot).unwrap().data, dec_shot.data);

    // 3. Unclipped Boundary Rail Widening (`decode_array_as` `u8 -> f32` and `int4 -> bf16`):
    //    Verify `E_U[x_hat | x = 0] ≈ 0.0` (`|bias| < 0.15` vs native-clamped `+1.87`) and
    //    partial-vs-full bit-for-bit identity!
    let n_rail = 4096usize;
    let zeros_u8 = vec![0u8; n_rail];
    let mut cfg_u8 = EncodeConfig::lpcodecd_default();
    cfg_u8.tolerance = Tolerance::Absolute { max_error: 7.0 }; // step = 15 -> d in [-7, +7]
    cfg_u8.dither_mode = DitherMode::Seeded([0x99, 0xAA, 0xBB, 0xCC]);
    cfg_u8.subchunk_shape = Some(vec![16, 16]);
    let (enc_u8, _) = encode_array(&zeros_u8, Dtype::U8, &[64, 64], &cfg_u8).unwrap();

    let dec_native_u8 = decode_array(&enc_u8, n_rail).unwrap();
    let mean_native: f64 =
        dec_native_u8.data.iter().map(|&b| b as f64).sum::<f64>() / (n_rail as f64);
    assert!(mean_native > 1.5, "native u8 [0,255] clamp must be positive at x=0");

    let f32_out_spec = DecodeOutputSpec::new(Dtype::F32);
    let dec_wide_f32 = decode_array_as_with_threads(&enc_u8, f32_out_spec, n_rail, 4).unwrap();
    let mut sum_wide = 0.0f64;
    let mut saw_neg = false;
    for i in 0..n_rail {
        let fv = f32::from_le_bytes(dec_wide_f32.data[4 * i..4 * i + 4].try_into().unwrap()) as f64;
        if fv < 0.0 {
            saw_neg = true;
        }
        assert!(fv.abs() <= 7.0);
        sum_wide += fv;
    }
    assert!(saw_neg, "wide decode_array_as(F32) must emit unclipped negative rail offsets");
    assert!(
        (sum_wide / (n_rail as f64)).abs() < 0.15,
        "wide decode_array_as(F32) rail bias too large: {}",
        sum_wide / (n_rail as f64)
    );

    // Partial box wide `decode_array_as` matches full wide `decode_array_as` bit-for-bit:
    let dir_u8 = parse_chunk_directory_prefix(&enc_u8, Some(enc_u8.len()), n_rail).unwrap();
    let bp_u8 = plan_box_partial_decode(&dir_u8, &[8, 8], &[40, 48], n_rail).unwrap();
    let sl_u8: Vec<&[u8]> = bp_u8
        .byte_ranges
        .iter()
        .map(|&(o, l)| &enc_u8[o..o + l])
        .collect();
    let box_wide =
        gather_box_partial_decode_as_with_threads(&dir_u8, &bp_u8, &sl_u8, f32_out_spec, 4)
            .unwrap();
    for ry in 0..32 {
        for rx in 0..40 {
            let gi = (8 + ry) * 64 + (8 + rx);
            let bi = ry * 40 + rx;
            assert_eq!(
                &box_wide.data[4 * bi..4 * bi + 4],
                &dec_wide_f32.data[4 * gi..4 * gi + 4]
            );
        }
    }

    // When `ValidRange::NonNegative` is explicitly configured on `int4`, wide `decode_array_as` respects `>= 0`:
    let i4_z = vec![0i64; 256];
    let i4_pk = pack_int_elements(&i4_z, Dtype::IntBits(4)).unwrap();
    let mut cfg_i4 = EncodeConfig::lpcodecd_default();
    cfg_i4.tolerance = Tolerance::Absolute { max_error: 2.0 };
    cfg_i4.valid_range = ValidRange::NonNegative;
    cfg_i4.dither_mode = DitherMode::Seeded([1, 3, 5, 7]);
    let (enc_i4_nn, _) = encode_array(&i4_pk, Dtype::IntBits(4), &[16, 16], &cfg_i4).unwrap();
    let dec_i4_bf =
        decode_array_as_with_threads(&enc_i4_nn, DecodeOutputSpec::new(Dtype::BF16), 256, 2)
            .unwrap();
    for i in 0..256 {
        let u = u16::from_le_bytes([dec_i4_bf.data[2 * i], dec_i4_bf.data[2 * i + 1]]);
        let fv = f32::from_bits((u as u32) << 16);
        assert!(fv >= 0.0, "ValidRange::NonNegative violated under wide decode_array_as: {fv}");
    }
}

#[test]
fn unified_categorical_values_segmentation_lossy_collisions_partial_and_retile() {
    use lpcodec_lab::{
        DitherMode, Tolerance, ValidRange, decode_array_with_threads,
        encode_subchunk_frame_at_index, gather_box_partial_decode, parse_chunk_directory_prefix,
        plan_box_partial_decode, reencode_preserving_dither,
    };
    // 1. High-cardinality 3D `U32` ontology segmentation (`120` arbitrary 32-bit region IDs > old `K=32` limit):
    let shape_seg = [16usize, 32, 32];
    let n_seg = shape_seg[0] * shape_seg[1] * shape_seg[2];
    let mut seg_bytes = vec![0u8; n_seg * 4];
    for z in 0..shape_seg[0] {
        for y in 0..shape_seg[1] {
            for x in 0..shape_seg[2] {
                // 3D 2x4x4 blocks -> 16 * 8 * 8? Use `(z / 2) * 15 + (y / 4) * 3 + (x / 8)` in `0..120`,
                // mapped to arbitrary non-consecutive 32-bit Allen-style ontology IDs!
                let cls = ((z / 2) * 15 + (y / 4) * 2 + (x / 8)) % 110;
                let ont_id: u32 = if cls == 0 {
                    0
                } else {
                    (cls as u32).wrapping_mul(5_432_107) ^ 0x1234_5600
                };
                let idx = (z * shape_seg[1] + y) * shape_seg[2] + x;
                seg_bytes[4 * idx..4 * idx + 4].copy_from_slice(&ont_id.to_le_bytes());
            }
        }
    }
    let mut cfg_seg1 = EncodeConfig::lpcodecd_default();
    cfg_seg1.subchunk_shape = Some(vec![8, 16, 16]);
    cfg_seg1.num_threads = 1;
    let (enc_seg1, st_seg1) = encode_array(&seg_bytes, Dtype::U32, &shape_seg, &cfg_seg1).unwrap();
    let mut cfg_seg4 = cfg_seg1.clone();
    cfg_seg4.num_threads = 4;
    let (enc_seg4, _) = encode_array(&seg_bytes, Dtype::U32, &shape_seg, &cfg_seg4).unwrap();
    assert_eq!(enc_seg1, enc_seg4, "1T == 4T byte identity on 110-class U32 segmentation");
    assert!(
        st_seg1.mode_palette > 0,
        "110-class U32 segmentation must use Categorical Palette mode"
    );
    assert!(
        lpcodec_lab::inspect_chunk_categorical_dict(&enc_seg1)
            .unwrap()
            .is_some_and(|d| !d.is_semantic_protected && d.len() >= 60),
        "auto-discovered ChunkCategoricalDict expected on U32 segmentation"
    );
    let dec_seg = decode_array_with_threads(&enc_seg1, n_seg, 4).unwrap();
    assert_eq!(dec_seg.data, seg_bytes);

    // Partial box read across `Palette` sub-chunks:
    let dir_seg = parse_chunk_directory_prefix(&enc_seg1, Some(enc_seg1.len()), n_seg).unwrap();
    let bp_seg = plan_box_partial_decode(&dir_seg, &[3, 5, 7], &[13, 25, 29], n_seg).unwrap();
    let sl_seg: Vec<&[u8]> = bp_seg
        .byte_ranges
        .iter()
        .map(|&(o, l)| &enc_seg1[o..o + l])
        .collect();
    let box_seg = gather_box_partial_decode(&dir_seg, &bp_seg, &sl_seg).unwrap();
    for z in 3..13 {
        for y in 5..25 {
            for x in 7..29 {
                let gi = (z * 32 + y) * 32 + x;
                let bi = ((z - 3) * 20 + (y - 5)) * 22 + (x - 7);
                assert_eq!(
                    &box_seg.data[4 * bi..4 * bi + 4],
                    &seg_bytes[4 * gi..4 * gi + 4]
                );
            }
        }
    }

    // 2. Mixed continuous + multiple `categorical_values` (`I16` with `nodata = -9999` and
    // `categorical_values = [0, -180, 32761, 32762, 32765]`, including continuous values `1` and `-179`
    // right next to `0` and `-180` to stress bidirectional lossy collision avoidance!):
    let shape_m = [8usize, 32, 32];
    let n_m = shape_m[0] * shape_m[1] * shape_m[2];
    let cats_i16: [i64; 5] = [0, -180, 32761, 32762, 32765];
    let mut mix_i16 = Vec::with_capacity(n_m);
    for z in 0..shape_m[0] {
        for y in 0..shape_m[1] {
            for x in 0..shape_m[2] {
                let v: i16 = if y < 4 && x < 4 {
                    -9999 // primary nodata
                } else if y < 10 && x < 12 {
                    0 // exact dry / zero category
                } else if y >= 26 {
                    -180 // sea-ice cap category
                } else if (z + y) % 11 == 0 && x >= 24 {
                    32761 // water QA category
                } else if (z + x) % 13 == 0 && y >= 18 {
                    32765 // cloud QA category
                } else if x == 12 {
                    1 // continuous value 1 count away from categorical `0`!
                } else if y == 25 {
                    -179 // continuous value 1 count away from categorical `-180`!
                } else {
                    (200 + (z as i16) * 7 + (y as i16) * 5 + (x as i16) * 3).clamp(-500, 5000)
                };
                mix_i16.push(v);
            }
        }
    }
    let mut mix_bytes = Vec::with_capacity(n_m * 2);
    for &v in &mix_i16 {
        mix_bytes.extend_from_slice(&v.to_le_bytes());
    }

    // 2a. Lossless with `categorical_values`:
    let mut cfg_ml = EncodeConfig::lpcodecd_default().with_categorical_ints(Dtype::I16, &cats_i16);
    cfg_ml.nodata = NodataValue::Bits((-9999i16 as u16) as u64);
    cfg_ml.subchunk_shape = Some(vec![4, 16, 16]);
    let (enc_ml, _) = encode_array(&mix_bytes, Dtype::I16, &shape_m, &cfg_ml).unwrap();
    let dec_ml = decode_array(&enc_ml, n_m).unwrap();
    assert_eq!(dec_ml.data, mix_bytes);

    // 2b. Dithered lossy (`max_error = 7.0`, `step = 15`) + 10-gen decode-blind re-tiling:
    let mut cfg_lossy = cfg_ml.clone();
    cfg_lossy.tolerance = Tolerance::Absolute { max_error: 7.0 };
    cfg_lossy.dither_mode = DitherMode::Seeded([0xCA70_1111, 2, 3, 4]);
    let (enc_g1, _) = encode_array(&mix_bytes, Dtype::I16, &shape_m, &cfg_lossy).unwrap();
    let dec_g1 = decode_array(&enc_g1, n_m).unwrap();

    let is_cat_or_nd = |v: i16| -> bool {
        v == -9999 || cats_i16.contains(&(v as i64))
    };
    for (i, &vin) in mix_i16.iter().enumerate() {
        let vout = i16::from_le_bytes([dec_g1.data[2 * i], dec_g1.data[2 * i + 1]]);
        if is_cat_or_nd(vin) {
            assert_eq!(vout, vin, "categorical/nodata corrupted at index {i}");
        } else {
            assert!(
                !is_cat_or_nd(vout),
                "continuous pixel {vin} at index {i} falsely collided with categorical/nodata {vout}!"
            );
            assert!(
                (vout as i32 - vin as i32).abs() <= 7,
                "continuous pixel error exceeded 7 at {i}: in={vin}, out={vout}"
            );
        }
    }

    // 10-generation decode-blind `reencode_preserving_dither` WITHOUT passing `categorical_values`:
    let mut cur_pkt = enc_g1.clone();
    let tile_shapes: &[&[usize]] = &[&[2, 16, 32], &[8, 8, 16], &[4, 32, 8], &[1, 32, 32]];
    let perms: &[&[usize]] = &[&[2, 1, 0], &[1, 0, 2], &[0, 2, 1], &[0, 1, 2]];
    for g in 2..=10usize {
        let mut rcfg = EncodeConfig::lpcodecd_fast();
        rcfg.subchunk_shape = Some(tile_shapes[(g - 2) % tile_shapes.len()].to_vec());
        rcfg.order_strategy =
            OrderStrategy::Fixed(DimPlan::from_perm(perms[(g - 2) % perms.len()].to_vec()).unwrap());
        cur_pkt = reencode_preserving_dither(&cur_pkt, &rcfg, n_m).unwrap().0;
    }
    let dec_g10 = decode_array(&cur_pkt, n_m).unwrap();
    assert_eq!(
        dec_g10.data, dec_g1.data,
        "10-gen decode-blind re-tiling drifted on mixed categorical+continuous chunk!"
    );

    // 3. Float32 with `ValidRange::StrictlyPositive` on continuous data PLUS out-of-range categorical
    // sentinels `[+0.0f32, -999.0f32]` + zero-transcode `mux_subchunk_frames`!
    let f_cats = [0.0f32.to_bits() as u64, (-999.0f32).to_bits() as u64];
    let mut f_frames = Vec::new();
    let mut f_orig_all = Vec::new();
    for fi in 0..3usize {
        let mut f_bytes = Vec::with_capacity(16 * 16 * 4);
        for p in 0..256usize {
            let fv: f32 = if p < 40 {
                0.0 // exact dry sentinel (outside StrictlyPositive!)
            } else if p >= 240 {
                -999.0 // out-of-band sensor flag (outside StrictlyPositive!)
            } else {
                0.005 + (fi as f32) * 0.02 + (p as f32) * 0.01
            };
            f_bytes.extend_from_slice(&fv.to_le_bytes());
        }
        f_orig_all.extend_from_slice(&f_bytes);
        let mut fcfg = EncodeConfig::lpcodecd_default().with_categorical_raw_bits(&f_cats);
        fcfg.nodata = NodataValue::FloatNaN;
        fcfg.tolerance = Tolerance::Absolute { max_error: 0.02 };
        fcfg.valid_range = ValidRange::StrictlyPositive;
        fcfg.dither_mode = DitherMode::Seeded([0xF10A_7CA7, 10, 20, 30]);
        let pkt = encode_subchunk_frame_at_index(&f_bytes, Dtype::F32, &[16, 16], fi, &fcfg).unwrap();
        f_frames.push(pkt);
    }
    let f_refs: Vec<&[u8]> = f_frames.iter().map(Vec::as_slice).collect();
    let muxed = lpcodec_lab::mux_subchunk_frames(&f_refs).unwrap();
    let dec_mux = decode_array(&muxed, 3 * 256).unwrap();
    for i in 0..(3 * 256) {
        let u_in = u32::from_le_bytes(f_orig_all[4 * i..4 * i + 4].try_into().unwrap());
        let u_out = u32::from_le_bytes(dec_mux.data[4 * i..4 * i + 4].try_into().unwrap());
        if f_cats.contains(&(u_in as u64)) {
            assert_eq!(u_out, u_in, "float categorical sentinel altered at {i}");
        } else {
            assert!(!f_cats.contains(&(u_out as u64)));
            let v_in = f32::from_bits(u_in);
            let v_out = f32::from_bits(u_out);
            assert!(v_out > 0.0, "StrictlyPositive violated on continuous float: {v_out}");
            assert!((v_out - v_in).abs() <= 0.02 + 1e-6);
        }
    }
}

#[test]
fn relative_dither_binade_boundary_strict_rne_bound_and_retile() {
    use lpcodec_lab::{DitherMode, Tolerance, reencode_preserving_dither};
    // Adversarial binade-boundary floats (`2^e`, `2^e * (1 + 2^{-23})`, `2^e * (1 - 2^{-23})`, negative, 0.0, NaN)
    // across `keepbits in [0, 1, 3, 4, 5, 8, 12]` under `DitherMode::SeededWithRelative`!
    let shape = [16usize, 32];
    let n = 512usize;
    let mut f32_bytes = Vec::with_capacity(n * 4);
    let mut vals = Vec::with_capacity(n);
    for i in 0..n {
        let e = -12 + ((i % 25) as i32);
        let base = 2.0_f32.powi(e);
        let v = match i % 7 {
            0 => base,
            1 => f32::from_bits(base.to_bits() + 1),
            2 => f32::from_bits(base.to_bits() - 1),
            3 => -base,
            4 => base * (1.0 + 0.5_f32.powi(6)),
            5 => 0.0,
            _ => f32::NAN,
        };
        vals.push(v);
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }

    for kb in [0u32, 1, 3, 4, 5, 8, 12] {
        let tol = Tolerance::Relative { keepbits: kb };
        let inv_rel = ((1u64 << (kb + 1)) + 1) as f64;
        let mut cfg = EncodeConfig::lpcodecd_default();
        cfg.nodata = NodataValue::FloatNaN;
        cfg.tolerance = tol;
        cfg.dither_mode = DitherMode::SeededWithRelative([0xB14A_DE01, kb, 77, 99]);
        cfg.subchunk_shape = Some(vec![8, 16]);

        let (enc, _) = encode_array(&f32_bytes, Dtype::F32, &shape, &cfg).unwrap();
        let dec = decode_array(&enc, n).unwrap();
        for i in 0..n {
            let v0 = vals[i];
            let v1 = f32::from_le_bytes(dec.data[4 * i..4 * i + 4].try_into().unwrap());
            if v0.is_nan() {
                assert!(v1.is_nan());
            } else if v0 == 0.0 {
                assert_eq!(v1.to_bits(), v0.to_bits());
            } else {
                let d = ((v1 as f64) - (v0 as f64)).abs();
                assert!(
                    d * inv_rel <= (v0 as f64).abs(),
                    "kb={kb} idx={i} v0={v0:e} v1={v1:e}: |e|/|x|={} > 1/{inv_rel}",
                    d / (v0 as f64).abs()
                );
            }
        }

        // Verify zero-drift decode-blind `reencode_preserving_dither` across tile shape change:
        let mut rcfg = EncodeConfig::lpcodecd_fast();
        rcfg.subchunk_shape = Some(vec![4, 32]);
        let (re_pkt, _) = reencode_preserving_dither(&enc, &rcfg, n).unwrap();
        let dec_re = decode_array(&re_pkt, n).unwrap();
        assert_eq!(
            dec_re.data, dec.data,
            "Relative dither re-tiling drifted at keepbits={kb}"
        );
    }
}










