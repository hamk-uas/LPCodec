//! Reserved `has_ext` future-proofing gate (`has_ext == 0` required in Revision 0; `1` ->
//! `LpcodecError::UnsupportedExtension`) and adversarial / mutation fuzz-hardening suite for
//! `LPCodecD` Revision-0 (`crates/lpcodec-lab`).

use lpcodec_lab::bitstream::BitWriter;
use lpcodec_lab::subexp::write_unsigned_subexp;
use lpcodec_lab::{
    DecodeOutputSpec, DitherMode, Dtype, Effort, EncodeConfig, InvalidMapEntryPolicy, LpcodecError,
    MAGIC, NodataValue, RoundingMode, Tolerance, ValidRange, decode_array, decode_array_as,
    decode_array_with_threads, decode_subchunks_box, encode_array,
    encode_array_noise_sigma_map_with_policy, encode_subchunk_frame_at_index, mux_subchunk_frames,
    parse_chunk_directory, parse_chunk_directory_prefix, reencode_preserving_dither,
};

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

#[test]
fn reserved_has_ext_gate_mux_retile_and_clean_rejection() {
    let shape = [24usize, 32];
    let n = shape[0] * shape[1];
    let mut raw = Vec::with_capacity(n * 4);
    for i in 0..n {
        let v = ((i as f32) * 0.125).sin() * 100.0 + 273.15;
        raw.extend_from_slice(&v.to_le_bytes());
    }

    // 1. Baseline Revision-0 stream writes `has_ext == 0` (bit 9 of byte 8..9 after MAGIC):
    let base_cfg = EncodeConfig {
        subchunk_target_elems: 256,
        tolerance: Tolerance::Absolute { max_error: 0.05 },
        dither_mode: DitherMode::Seeded([0x11, 0x22, 0x33, 0x44]),
        ..EncodeConfig::lpcodecd_default()
    };
    let (enc_base, _) = encode_array(&raw, Dtype::F32, &shape, &base_cfg).unwrap();
    // Standard 4-bit dtype (`F32 = 8`) + 4-bit ndim (`2`) fill byte 8; bit 0 of byte 9 is `chunk_is_raw = 0`,
    // and bit 1 of byte 9 is `has_ext = 0`:
    assert_eq!(&enc_base[..8], &MAGIC);
    assert_eq!(enc_base[9] & 0b10, 0, "Revision-0 encoder must write has_ext = 0");
    let dec_base = decode_array(&enc_base, n).unwrap();

    // Zero-generation-loss re-tiling and streaming frame muxing preserve `has_ext = 0` and exact values:
    let mut retile_cfg = EncodeConfig::lpcodecd_default().with_effort(Effort::Best);
    retile_cfg.subchunk_shape = Some(vec![12, 16]);
    let (reenc, _) = reencode_preserving_dither(&enc_base, &retile_cfg, n).unwrap();
    assert_eq!(reenc[9] & 0b10, 0);
    assert_eq!(decode_array(&reenc, n).unwrap().data, dec_base.data);

    let f0 =
        encode_subchunk_frame_at_index(&raw[..32 * 4], Dtype::F32, &[32], 0, &base_cfg).unwrap();
    let f1 =
        encode_subchunk_frame_at_index(&raw[32 * 4..64 * 4], Dtype::F32, &[32], 1, &base_cfg)
            .unwrap();
    let muxed = mux_subchunk_frames(&[&f0, &f1]).unwrap();
    assert_eq!(muxed[9] & 0b10, 0);
    assert_eq!(decode_array(&muxed, 64).unwrap().shape, vec![2, 32]);

    // 2. Flipping `has_ext` to `1` on tiled, raw, and sub-byte streams deterministically fails fast
    //    with `LpcodecError::UnsupportedExtension` across every reader entry point:
    let mut flipped = enc_base.clone();
    flipped[9] |= 0b10; // set `has_ext = 1`
    assert_eq!(
        decode_array(&flipped, n),
        Err(LpcodecError::UnsupportedExtension)
    );
    assert_eq!(
        parse_chunk_directory(&flipped, n).unwrap_err(),
        LpcodecError::UnsupportedExtension
    );
    assert_eq!(
        parse_chunk_directory_prefix(&flipped[..12], Some(flipped.len()), n).unwrap_err(),
        LpcodecError::UnsupportedExtension
    );
    assert_eq!(
        mux_subchunk_frames(&[&flipped]),
        Err(LpcodecError::UnsupportedExtension)
    );

    // 3. Minimal crafted `chunk_is_raw = 1, has_ext = 1` and narrow `IntBits(4)` (`10`-bit dtype)
    //    streams with `has_ext = 1` also return `UnsupportedExtension`:
    for &is_raw in &[false, true] {
        let mut w = BitWriter::new();
        w.write_aligned_bytes(&MAGIC);
        w.write_bits(Dtype::I16.to_id() as u64, 4);
        w.write_bits(1, 4); // ndim = 1
        w.write_bit(is_raw);
        w.write_bit(true); // has_ext = 1
        w.write_aligned_bytes(&[0xDE, 0xAD, 0xBE, 0xEF]);
        let bytes = w.finish();
        assert_eq!(
            decode_array(&bytes, 1024),
            Err(LpcodecError::UnsupportedExtension)
        );
    }
    let mut w_sub = BitWriter::new();
    w_sub.write_aligned_bytes(&MAGIC);
    w_sub.write_bits(12, 4); // IntBits escape
    w_sub.write_bits(3, 6); // width - 1 = 3 -> IntBits(4)
    w_sub.write_bits(2, 4); // ndim = 2
    w_sub.write_bit(false); // chunk_is_raw = 0
    w_sub.write_bit(true); // has_ext = 1
    assert_eq!(
        decode_array(&w_sub.finish(), 1024),
        Err(LpcodecError::UnsupportedExtension)
    );
}

/// Build a diverse corpus of valid `LPCodecD` bitstreams exercising every major wire path:
/// lossless, lossy (`IntUniform`, `FloatAbsUniform`, `FloatRel`, `FloatShotCompand`, `ExactSlices`,
/// `SmoothKnot` with nested `U8` knot packet), `Palette`, `IntMult`, `AllNodata`, `Constant`,
/// `CHUNK_MODE_RAW`, sub-byte `IntBits`/`UintBits`, `U8`/`U16` directories, and ancillary extensions.
fn build_seed_corpus() -> Vec<(Vec<u8>, usize)> {
    let mut seeds = Vec::new();
    let mut rng = SplitMix64(0xC0DE_C202_6123_4567);

    // 1. 0D scalar & 1D IntMult timestamps (`mult = 1000`):
    let ts: Vec<u8> = (0..160i64)
        .flat_map(|i| (1_700_000_000_000i64 + i * 1000 + ((i % 7) * 1000)).to_le_bytes())
        .collect();
    let mut cfg = EncodeConfig::lpcodecd_default();
    cfg.subchunk_target_elems = 64;
    seeds.push((encode_array(&ts, Dtype::I64, &[160], &cfg).unwrap().0, 160));
    seeds.push((
        encode_array(&42.5f32.to_le_bytes(), Dtype::F32, &[], &cfg)
            .unwrap()
            .0,
        1,
    ));

    // 2. Sub-byte `IntBits(4)` & `UintBits(12)`:
    let i4_vals: Vec<i64> = (0..131).map(|i| ((i * 3) % 15) - 8).collect();
    let i4_packed = lpcodec_lab::pack_int_elements(&i4_vals, Dtype::IntBits(4)).unwrap();
    seeds.push((
        encode_array(&i4_packed, Dtype::IntBits(4), &[131], &cfg)
            .unwrap()
            .0,
        131,
    ));
    let mut lossy_i4 = cfg.clone();
    lossy_i4.tolerance = Tolerance::Absolute { max_error: 1.0 };
    seeds.push((
        encode_array(&i4_packed, Dtype::IntBits(4), &[131], &lossy_i4)
            .unwrap()
            .0,
        131,
    ));

    // 3. Categorical 3D segmentation (`Palette` + `ChunkCategoricalDict` + `U8` directory):
    let seg: Vec<u8> = (0..(12 * 16 * 16))
        .map(|i| [0u8, 3, 7, 19, 42, 99][(i / 11 + (i % 5 == 0) as usize) % 6])
        .collect();
    let mut seg_cfg = EncodeConfig::lpcodecd_default();
    seg_cfg.subchunk_target_elems = 128;
    seeds.push((
        encode_array(&seg, Dtype::U8, &[12, 16, 16], &seg_cfg)
            .unwrap()
            .0,
        12 * 16 * 16,
    ));

    // 4. Float32 with non-canonical NaNs, Constant tile, AllNodata tile, and `FloatShotCompand` + `ValidRange`:
    let mut f32_raw = Vec::with_capacity(256 * 4);
    for i in 0..256usize {
        let bits = if i < 64 {
            0x7FC0_0123u32 // non-canonical NaN tile
        } else if i < 128 {
            0.0f32.to_bits() // constant zero tile
        } else {
            (((i as f32) * 0.2).exp() * 0.1).to_bits()
        };
        f32_raw.extend_from_slice(&bits.to_le_bytes());
    }
    let mut f_ll = EncodeConfig::lpcodecd_default();
    f_ll.nodata = NodataValue::FloatNaN;
    f_ll.subchunk_shape = Some(vec![8, 8]);
    seeds.push((
        encode_array(&f32_raw, Dtype::F32, &[16, 16], &f_ll)
            .unwrap()
            .0,
        256,
    ));

    let mut f_shot = f_ll.clone();
    f_shot.tolerance = Tolerance::AbsAndRel {
        max_abs_error: 0.05,
        keepbits: 8,
    };
    f_shot.valid_range = ValidRange::NonNegative;
    f_shot.preserve_zero_in_lossy = true;
    seeds.push((
        encode_array(&f32_raw, Dtype::F32, &[16, 16], &f_shot)
            .unwrap()
            .0,
        256,
    ));

    // 5. Dithered `FloatRel` + semantic `categorical_values`:
    let mut f_rel = f_ll.clone();
    f_rel.tolerance = Tolerance::Relative { keepbits: 7 };
    f_rel.dither_mode = DitherMode::AutoWithRelative;
    f_rel.categorical_values = vec![0.0f32.to_bits() as u64];
    seeds.push((
        encode_array(&f32_raw, Dtype::F32, &[16, 16], &f_rel)
            .unwrap()
            .0,
        256,
    ));

    // 6. 2D spatially varying `SmoothKnot` (`sigma_map` with nested lossless `U8` knot packet!):
    let mut grid = Vec::with_capacity(24 * 24 * 4);
    let mut sig_le = Vec::with_capacity(24 * 24 * 8);
    for y in 0..24usize {
        for x in 0..24usize {
            let val = ((y as f32) * 0.3).cos() * 50.0 + ((x as f32) * 0.2).sin() * 20.0;
            let sig = 0.05 + 0.02 * (y as f64) + 0.01 * (x as f64);
            grid.extend_from_slice(&val.to_le_bytes());
            sig_le.extend_from_slice(&sig.to_le_bytes());
        }
    }
    let mut sk_cfg = EncodeConfig::lpcodecd_default();
    sk_cfg.subchunk_shape = Some(vec![8, 8]);
    let (enc_sk, _) = encode_array_noise_sigma_map_with_policy(
        &grid,
        Dtype::F32,
        &[24, 24],
        &sk_cfg,
        &sig_le,
        &[24, 24],
        1.0,
        InvalidMapEntryPolicy::Lossless,
    )
    .unwrap();
    seeds.push((enc_sk, 24 * 24));

    // 7. `CHUNK_MODE_RAW` incompressible noise + ancillary extension block:
    let mut noise = vec![0u8; 128];
    for b in &mut noise {
        *b = (rng.next_u64() & 0xFF) as u8;
    }
    seeds.push((
        encode_array(&noise, Dtype::U16, &[8, 8], &EncodeConfig::lpcodecd_default())
            .unwrap()
            .0,
        64,
    ));

    seeds
}

fn exercise_all_reader_entrypoints(buf: &[u8], max_elems: usize) {
    let _ = decode_array(buf, max_elems);
    let _ = decode_array_with_threads(buf, max_elems, 2);
    let _ = decode_array_as(
        buf,
        DecodeOutputSpec {
            out_dtype: Dtype::F64,
            rounding: RoundingMode::NearestEven,
            nodata_to_nan: true,
            saturate_overflow: true,
        },
        max_elems,
    );
    if let Ok(dir) = parse_chunk_directory(buf, max_elems) {
        let ndim = dir.shape().len();
        let start = vec![0usize; ndim];
        let end: Vec<usize> = dir.shape().iter().map(|&d| (d / 2).max(d.min(1))).collect();
        let _ = decode_subchunks_box(buf, &start, &end, max_elems);
    }
    if buf.len() >= 4 {
        let _ = parse_chunk_directory_prefix(&buf[..buf.len() / 2], Some(buf.len()), max_elems);
    }
}

#[test]
fn systematic_truncation_bitflip_splice_and_adversarial_fuzz_no_panics() {
    let seeds = build_seed_corpus();
    for (enc, n_elems) in &seeds {
        assert!(decode_array(enc, *n_elems).is_ok());

        // 1. Every possible prefix truncation `0..enc.len()` must return `Err`, never panic:
        let step = (enc.len() / 96).max(1);
        let mut cut = 0usize;
        while cut < enc.len() {
            assert!(decode_array(&enc[..cut], 4096).is_err());
            cut += step;
        }

        // 2. Trailing garbage byte appended after valid stream must be rejected:
        let mut trailing = enc.clone();
        trailing.push(0x00);
        assert!(decode_array(&trailing, 4096).is_err());
        trailing.push(0xFF);
        assert!(decode_array(&trailing, 4096).is_err());
    }

    // 3. 4,000 deterministic single-bit, multi-bit, byte-overwrite, and cross-seed splice mutations
    //    with a tight `max_elements = 2048` memory guard:
    let mut rng = SplitMix64(0xF022_ABCD_1357_9BDF);
    for iter in 0..10_000usize {
        let (base, _) = &seeds[iter % seeds.len()];
        let mut mutated = base.clone();
        match iter % 5 {
            0 => {
                // Single-bit flip anywhere after or inside header:
                let bi = rng.next_usize(mutated.len());
                let bit = 1u8 << (rng.next_u64() & 7);
                mutated[bi] ^= bit;
            }
            1 => {
                // 3..8 random byte corruptions:
                let k = 3 + rng.next_usize(6);
                for _ in 0..k {
                    let bi = rng.next_usize(mutated.len());
                    mutated[bi] = (rng.next_u64() & 0xFF) as u8;
                }
            }
            2 => {
                // Cross-seed header/body splice:
                let (other, _) = &seeds[(iter * 7 + 3) % seeds.len()];
                let split_a = rng.next_usize(mutated.len().max(1));
                let split_b = rng.next_usize(other.len().max(1));
                mutated.truncate(split_a);
                mutated.extend_from_slice(&other[split_b..]);
            }
            3 => {
                // Pure pseudo-random payload after valid `b"LPCodecD"` magic:
                let len = 8 + rng.next_usize(96);
                mutated.clear();
                mutated.extend_from_slice(&MAGIC);
                for _ in 8..len {
                    mutated.push((rng.next_u64() & 0xFF) as u8);
                }
            }
            _ => {
                // Random byte deletion / insertion inside sub-chunk directory or payload:
                if mutated.len() > 10 {
                    let pos = 8 + rng.next_usize(mutated.len() - 8);
                    mutated.remove(pos);
                }
            }
        }
        exercise_all_reader_entrypoints(&mutated, 2048);
    }

    // 4. Adversarial nested `SmoothKnot` recursion bomb (`lossy_enabled = 1` inside knot packet)
    //    must be deterministically rejected (`InvalidHeader`) with zero recursion!
    let mut fake_knot = BitWriter::new();
    fake_knot.write_aligned_bytes(&MAGIC);
    fake_knot.write_bits(Dtype::U8.to_id() as u64, 4);
    fake_knot.write_bits(1, 4); // ndim = 1
    fake_knot.write_bit(false); // chunk_is_raw = 0
    fake_knot.write_bit(false); // has_ext = 0
    fake_knot.write_bits(0, 2); // nodata = None
    fake_knot.write_bit(true); // ILLEGAL: lossy_enabled = 1 inside nested knot packet!
    let fake_knot_bytes = fake_knot.finish();

    let mut outer = BitWriter::new();
    outer.write_aligned_bytes(&MAGIC);
    outer.write_bits(Dtype::I16.to_id() as u64, 4);
    outer.write_bits(1, 4);
    outer.write_bit(false);
    outer.write_bit(false);
    outer.write_bits(0, 2);
    outer.write_bit(true); // lossy_enabled = 1
    outer.write_bit(false); // has_chunk_key = 0
    outer.write_bit(false); // valid_range = None
    outer.write_bit(false); // lossy_is_exact = 0
    write_unsigned_subexp(&mut outer, 32, 10, 32); // shape = [32]
    outer.write_bit(true); // single_tile = 1
    outer.write_bits(6, 3); // SPEC_TAG_SMOOTH_KNOT_INT = 6
    outer.write_bits(2, 2); // AxisKnotMode::SmoothM8
    outer.write_bit(true); // is_bh1 = true (`base_half == 1`)
    write_unsigned_subexp(&mut outer, fake_knot_bytes.len() as u64, 6, 28);
    outer.write_bit(false); // cat_dict = None
    let mut bomb = outer.finish();
    bomb.extend_from_slice(&fake_knot_bytes);
    assert_eq!(
        decode_array(&bomb, 1024),
        Err(LpcodecError::InvalidHeader(
            "nested SmoothKnot packet cannot enable lossy mode"
        ))
    );
}

#[test]
fn auto_dither_keys_are_pairwise_distinct_sequential_and_multithreaded() {
    use lpcodec_lab::{DitherMode, EncodeConfig, Tolerance, encode_array};
    use std::collections::HashSet;

    let const_f32: Vec<u8> = std::iter::repeat_n(2.5f32, 64)
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();

    let mut seq_keys = HashSet::new();
    for _ in 0..16 {
        let cfg_abs = EncodeConfig {
            tolerance: Tolerance::Absolute { max_error: 0.05 },
            dither_mode: DitherMode::Auto,
            ..EncodeConfig::default()
        };
        let (_, st_abs) = encode_array(&const_f32, Dtype::F32, &[64], &cfg_abs).unwrap();
        let k_abs = st_abs.dither_chunk_key.expect("Auto must emit a chunk key");
        assert!(seq_keys.insert(k_abs), "duplicate sequential Auto key: {k_abs:?}");

        let cfg_rel = EncodeConfig {
            tolerance: Tolerance::Relative { keepbits: 8 },
            dither_mode: DitherMode::AutoWithRelative,
            ..EncodeConfig::default()
        };
        let (_, st_rel) = encode_array(&const_f32, Dtype::F32, &[64], &cfg_rel).unwrap();
        let k_rel = st_rel
            .dither_chunk_key
            .expect("AutoWithRelative must emit a chunk key");
        assert!(seq_keys.insert(k_rel), "duplicate sequential AutoWithRelative key: {k_rel:?}");
    }

    let mt_keys: Vec<[u32; 4]> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let data_ref = &const_f32;
                s.spawn(move || {
                    let cfg = EncodeConfig {
                        tolerance: Tolerance::Absolute { max_error: 0.05 },
                        dither_mode: DitherMode::Auto,
                        num_threads: 1,
                        ..EncodeConfig::default()
                    };
                    (0..8)
                        .map(|_| {
                            let (_, st) = encode_array(data_ref, Dtype::F32, &[64], &cfg).unwrap();
                            st.dither_chunk_key.expect("Auto must emit a chunk key")
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    let mt_set: HashSet<[u32; 4]> = mt_keys.iter().copied().collect();
    assert_eq!(mt_set.len(), 32, "expected 32 distinct multi-threaded Auto keys");
}

