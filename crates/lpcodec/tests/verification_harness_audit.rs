//! Regression and TCB audit suite for `"LPCodec2"` verification and wire compatibility.
//!
//! When held fixed alongside `crates/lpcodec/src/theorem_audit.rs` and `scripts/verify_verus_report.py`,
//! this test suite checks three specific regression classes:
//! 1. **Wire-format drift against pinned `"LPCodec2"` fixtures (`lpcodecd_rev0_golden_wire_compatibility`)**:
//!    Relational round-trip proofs (`decode(encode(x))`) cannot detect simultaneous changes to
//!    `spec_decode` and `encode`. Pinned byte streams verify exact backward decoding across
//!    `U8` `ChunkIntMult`, multi-subchunk `ALL_NODATA`/`CONSTANT`/`LP` directory framing,
//!    `F32` `TzSqueeze` + non-canonical `NaN` payload, `F64` `DecimalScale` (`scale_bits = 1e-4`,
//!    `all_ulp_zero = 0`) with signed ULP residuals, `IntUniform` + `PIPE` closed-loop dither,
//!    `FloatRel` `Threefry-4x32-12` dither across octave boundaries, `IntBits(6)` LSB-packed
//!    sensor frames, and `SC_MODE_RAW` (plus clean rejection of `b"LPCodec1"` and reserved future magics).
//! 2. **Static TCB, attribute, and contract checks on `crates/lpcodec/src/` (`tcb_and_verification_loophole_audit`
//!    & `loophole_scanner_catches_adversarial_bypasses`)**:
//!    Scans comment/string/char-stripped Rust source in `crates/lpcodec/src/` to check:
//!    - Zero `assume`, `admit`, `assume_specification`, `external_fn_specification`,
//!      `external_trait_specification`, `external_derive`, `exec_allows_no_decreases_clause`,
//!      `inline_air_stmt`, `unsafe`, `uninterp`, `axiom`, `verus_keep_ghost`, `cfg!(...)`, or
//!      `AllocationFailed`, and zero `external` or unauthorized `cfg(...)` / `not(verus_only)`
//!      attributes (including `#[cfg_attr(verus_only, verifier::external)]` and `#[verifier(external)]`).
//!    - `external_type_specification` restricted strictly to `ExTolerance` and `ExDitherMode`, and
//!      `external_body` restricted to the 11 postcondition-free (`!ensures && !returns`) encoder
//!      heuristic / thread-count hints plus `f64_to_bits_exec`, `f64_from_bits_exec`, and safe-Rust
//!      `par::run` (`std::thread::scope`) with their exact signatures, contracts, and bodies pinned.
//!    - Zero `pub mod` in `lib.rs`, unattributed `pub(crate) mod theorem_audit;`, **100% of `pub fn`
//!      and `pub const fn` items across all files in `src/` strictly inside `verus! { ... }`**, zero
//!      `requires` on any public API function/method, and all 10 independent `audit_*` sentinels in
//!      `theorem_audit.rs` verified free of shared crate spec predicates and outer `#[` attributes.
//!    - Pure-integer `U256`/`U512` alternating-Taylor certificate (`rel_db_ceil_table_exact_rational_certificate`)
//!      verifying all 53 entries of `rel_db_ceil_f64_bits(0..=52)` to exact 1-ULP IEEE-754 ceilings.
//! 3. **Corrupt / arbitrary input runtime fuzzing (`corrupt_and_adversarial_inputs_never_panic`)**:
//!    Complements the deductive zero-`requires` proof (`audit_corrupt_input_decoder_no_panic`) by
//!    exercising `decode_array`, `parse_chunk_directory`, `parse_chunk_directory_prefix`, and
//!    `decode_one_subchunk` on truncated, bit-flipped, magic-prefixed, and random byte slices.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use lpcodec::{
    DecodeOutputSpec, DimPlan, Dtype, MAGIC, MAX_PARTIAL_DECODE_REQS, NodataValue, RoundingMode,
    decode_array, decode_array_as, decode_one_subchunk, gather_partial_decode,
    gather_partial_decode_as, parse_chunk_directory, parse_chunk_directory_prefix,
    plan_partial_decode, rel_db_ceil_f64_bits,
};

/// Strip `//` line comments, `/* ... */` block comments (including nested), raw/cooked string
/// literals, and char literals (replacing their contents with spaces while preserving newlines)
/// so token and delimiter scanning never false-positives on literals/comments and cannot be
/// tricked by comments inside attributes or bracket chars in char literals.
fn strip_comments_and_strings(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let mut depth = 1usize;
            i += 2;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
        } else if b == b'r' && i + 1 < bytes.len() && (bytes[i + 1] == b'"' || bytes[i + 1] == b'#') {
            let prev_word = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let mut hashes = 0usize;
            let mut j = i + 1;
            while j < bytes.len() && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if !prev_word && j < bytes.len() && bytes[j] == b'"' {
                out.push('"');
                i = j + 1;
                while i < bytes.len() {
                    if bytes[i] == b'"'
                        && i + hashes < bytes.len()
                        && bytes[i + 1..i + 1 + hashes].iter().all(|&c| c == b'#')
                    {
                        out.push('"');
                        i += 1 + hashes;
                        break;
                    }
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    } else {
                        out.push(' ');
                    }
                    i += 1;
                }
            } else {
                out.push(b as char);
                i += 1;
            }
        } else if b == b'"' {
            out.push('"');
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                } else if bytes[i] == b'"' {
                    out.push('"');
                    i += 1;
                    break;
                } else {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    } else {
                        out.push(' ');
                    }
                    i += 1;
                }
            }
        } else if b == b'\'' {
            if i + 2 < bytes.len() && bytes[i + 1] != b'\\' && bytes[i + 1] != b'\'' && bytes[i + 2] == b'\'' {
                out.push_str("' '");
                i += 3;
            } else if i + 3 < bytes.len() && bytes[i + 1] == b'\\' {
                let mut j = i + 2;
                while j < bytes.len() && bytes[j] != b'\n' && bytes[j] != b'\'' && j - i <= 12 {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'\'' {
                    out.push_str("' '");
                    i = j + 1;
                } else {
                    out.push(b as char);
                    i += 1;
                }
            } else {
                out.push(b as char);
                i += 1;
            }
        } else {
            out.push(b as char);
            i += 1;
        }
    }
    out
}

fn normalize_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn contains_ident(haystack: &str, ident: &str) -> bool {
    let hb = haystack.as_bytes();
    let ib = ident.as_bytes();
    if ib.is_empty() || hb.len() < ib.len() {
        return false;
    }
    let is_word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut pos = 0;
    while let Some(rel) = haystack[pos..].find(ident) {
        let idx = pos + rel;
        let prev_ok = idx == 0 || !is_word(hb[idx - 1]);
        let end = idx + ib.len();
        let next_ok = end == hb.len() || !is_word(hb[end]);
        if prev_ok && next_ok {
            return true;
        }
        pos = idx + 1;
    }
    false
}

/// Given `s` starting immediately after `fn ` (at the function name), split into
/// `(sig_including_verus_clauses, body_inside_outer_braces)` by tracking balanced `()` and `{}`
/// so `{ ... }` inside `requires`/`ensures` (`match`, struct literals, `({ ... })`) is never
/// mistaken for the function body `{ ... }`.
fn split_fn_sig_and_body(after_fn: &str) -> (&str, &str) {
    let bytes = after_fn.as_bytes();
    let mut paren_depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => {
                paren_depth += 1;
                i += 1;
            }
            b')' => {
                paren_depth = paren_depth.saturating_sub(1);
                i += 1;
            }
            b'{' if paren_depth == 0 => {
                let brace_start = i;
                let mut brace_depth = 1usize;
                i += 1;
                while i < bytes.len() && brace_depth > 0 {
                    if bytes[i] == b'{' {
                        brace_depth += 1;
                    } else if bytes[i] == b'}' {
                        brace_depth -= 1;
                    }
                    i += 1;
                }
                assert_eq!(brace_depth, 0, "unclosed `{{` in function parsing");
                let brace_end = i - 1;
                let rest = after_fn[i..].trim_start();
                let continues_spec = rest.starts_with(',')
                    || rest.starts_with('{')
                    || rest.starts_with("&&")
                    || rest.starts_with("||")
                    || rest.starts_with("==>")
                    || rest.starts_with("<==>")
                    || rest.starts_with("==")
                    || rest.starts_with("!=")
                    || rest.starts_with("<=")
                    || rest.starts_with(">=")
                    || rest.starts_with('.')
                    || rest.starts_with('+')
                    || rest.starts_with('-')
                    || rest.starts_with('*')
                    || rest.starts_with('/')
                    || rest.starts_with("ensures")
                    || rest.starts_with("requires")
                    || rest.starts_with("recommends")
                    || rest.starts_with("decreases")
                    || rest.starts_with("returns");
                if !continues_spec {
                    return (&after_fn[..brace_start], &after_fn[brace_start + 1..brace_end]);
                }
            }
            _ => {
                i += 1;
            }
        }
    }
    panic!("failed to locate function body in `{}`", &after_fn[..after_fn.len().min(120)]);
}

#[test]
fn lpcodec2_rev0_golden_wire_compatibility() {
    use lpcodec::{Rev0Dtype, decode_array_rev0};
    assert_eq!(MAGIC, *b"LPCodec2");

    // 1. Pinned U8 `[0, 3, 6, 9, 12, 15, 18, 21]` lossless chunk (`ChunkIntMult = 3`, 17 B):
    const GOLDEN_U8_LOSSLESS: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 50, 17, 160, 128, 64, 24, 62, 32, 112, 3,
    ];
    let dec_u8 = decode_array(GOLDEN_U8_LOSSLESS, 8).expect("golden U8 decode failed");
    assert_eq!(dec_u8.dtype, Dtype::U8);
    assert_eq!(dec_u8.shape, &[8]);
    assert_eq!(dec_u8.data, &[0u8, 3, 6, 9, 12, 15, 18, 21]);

    // Verify retired `LPCodec1`, pre-freeze `LPCodecD`, and future magic bytes are rejected cleanly with actionable messages:
    for (bad_suffix, expected_substr) in [
        (b'1', "LPCodec1 bitstream is retired"),
        (b'D', "pre-freeze LPCodecD bitstream is retired"),
        (b'3', "unsupported LPCodec format generation"),
    ] {
        let mut wrong_magic = GOLDEN_U8_LOSSLESS.to_vec();
        wrong_magic[7] = bad_suffix;
        match decode_array(&wrong_magic, 8) {
            Err(lpcodec::LpcodecError::InvalidHeader(msg)) => {
                assert!(
                    msg.contains(expected_substr),
                    "expected {expected_substr:?} in {msg:?}"
                );
            }
            other => panic!("expected InvalidHeader for suffix {bad_suffix}, got {other:?}"),
        }
    }

    // 2. Multi-subchunk 2D I16 chunk (`[3, 8]`, `sc = [1, 8]`) exercising U8 directory + `ALL_NODATA` + `CONSTANT` + `LP` (32 B):
    const GOLDEN_MULTI_MODES: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 50, 34, 4, 0, 136, 1, 32, 0, 128, 131, 2, 0, 2, 6, 3, 73,
        24, 0, 48, 124, 244, 1, 192, 199, 0,
    ];
    let expected_multi: Vec<u8> = (0..24)
        .map(|i| {
            if i < 8 {
                -32768i16
            } else if i < 16 {
                777i16
            } else {
                1000 + (i as i16 - 16) * 12
            }
        })
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let dec_multi = decode_array(GOLDEN_MULTI_MODES, 24).expect("golden multi decode failed");
    assert_eq!(dec_multi.dtype, Dtype::I16);
    assert_eq!(dec_multi.shape, &[3, 8]);
    assert_eq!(dec_multi.data, expected_multi);

    // 3. F32 `TzSqueeze` + non-canonical `NaN` payload (`0x7fc0_0abc`) + `-0.0` + `+Inf` (42 B):
    const GOLDEN_F32_TZSQUEEZE_NAN: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 50, 40, 128, 0, 8, 24, 24, 30, 2, 76, 1, 48, 18, 0, 36, 1,
        80, 242, 255, 255, 255, 193, 10, 64, 252, 255, 2, 0, 0, 94, 0, 152, 4, 192, 9,
    ];
    let expected_f32: Vec<u8> = [
        (273.5f32).to_bits(),
        (274.0f32).to_bits(),
        (274.5f32).to_bits(),
        (-0.0f32).to_bits(),
        0x7fc0_0abc,
        f32::INFINITY.to_bits(),
        (275.0f32).to_bits(),
        (275.5f32).to_bits(),
    ]
    .iter()
    .flat_map(|b| b.to_le_bytes())
    .collect();
    let dec_f32 = decode_array(GOLDEN_F32_TZSQUEEZE_NAN, 8).expect("golden F32 decode failed");
    assert_eq!(dec_f32.dtype, Dtype::F32);
    assert_eq!(dec_f32.shape, &[2, 4]);
    assert_eq!(dec_f32.data, expected_f32);

    // 4. F64 `DecimalScale` (`scale = 1e-4`) + `-0.0f64` + `+1` ULP residual (48 B):
    const GOLDEN_F64_DECIMAL_ULP: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 50, 41, 0, 1, 16, 40, 64, 34, 0, 172, 101, 136, 99, 93, 220,
        70, 227, 231, 0, 0, 64, 22, 0, 192, 240, 101, 58, 65, 120, 152, 144, 35, 34, 122, 227, 199,
        189, 17, 13, 135, 195,
    ];
    let mut expected_f64_dec_raw = Vec::with_capacity(32 * 8);
    let mut expected_f64_dec_u64 = Vec::with_capacity(32);
    for i in 0..32usize {
        let bits: u64 = if i == 3 {
            (-0.0f64).to_bits()
        } else {
            let base = (((i as i64) * 3 - 45) as f64 * 1e-4).to_bits();
            if i == 19 { base + 1 } else { base }
        };
        expected_f64_dec_u64.push(bits);
        expected_f64_dec_raw.extend_from_slice(&bits.to_le_bytes());
    }
    let dir_f64_dec = parse_chunk_directory(GOLDEN_F64_DECIMAL_ULP, 32).unwrap();
    let sc_f64_dec = &GOLDEN_F64_DECIMAL_ULP[dir_f64_dec.data_offset()..];
    let dec_f64_dec =
        decode_array(GOLDEN_F64_DECIMAL_ULP, 32).expect("golden F64 DecimalScale+ULP decode failed");
    assert_eq!(dec_f64_dec.dtype, Dtype::F64);
    assert_eq!(dec_f64_dec.shape, &[4, 8]);
    assert_eq!(dec_f64_dec.data, expected_f64_dec_raw);
    let sc_f64_elems = decode_one_subchunk(
        sc_f64_dec,
        &[4, 8],
        dir_f64_dec.plan(),
        dir_f64_dec.dtype(),
        dir_f64_dec.nodata(),
    )
    .unwrap();
    assert_eq!(sc_f64_elems, expected_f64_dec_u64);

    // 5. Raw sub-chunk mode (`0x07` = LSB-first `111` when `nodata == None` + LE payload) via `decode_one_subchunk`:
    let raw_sc = [0x07u8, 0x34, 0x12, 0x78, 0x56];
    let dec_raw_sc = decode_one_subchunk(
        &raw_sc,
        &[2],
        &DimPlan::identity(1),
        Dtype::U16,
        NodataValue::None,
    )
    .unwrap();
    assert_eq!(dec_raw_sc, &[0x1234u64, 0x5678u64]);

    // 6. Pinned `ChunkLossySpec::IntUniform { step: 5 }` + `PIPE` closed-loop dither on `[64]` `I16` (36 B):
    const GOLDEN_DITHER_INT_ABS: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 50, 18, 48, 209, 140, 72, 4, 226, 157, 89, 21, 243, 174,
        106, 38, 192, 191, 123, 55, 0, 17, 2, 48, 134, 15, 80, 0, 191, 14,
    ];
    const GOLDEN_DITHER_INT_ABS_DEC: [i16; 64] = [
        1, 5, 11, 15, 22, 27, 32, 33, 40, 47, 51, 57, 62, 66, 70, 75, 82, 87, 91, 94, 101, 104,
        108, 114, 122, 127, 129, 135, 140, 146, 149, 153, 160, 163, 171, 174, 178, 187, 190, 196,
        198, 205, 210, 214, 218, 225, 228, 234, 239, 244, 250, 254, 260, 267, 272, 273, 281, 286,
        290, 297, 298, 306, 310, 313,
    ];
    let expected_d6_bytes: Vec<u8> = GOLDEN_DITHER_INT_ABS_DEC
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let dec_d6 = decode_array(GOLDEN_DITHER_INT_ABS, 64).expect("golden dither IntUniform decode failed");
    assert_eq!(dec_d6.dtype, Dtype::I16);
    assert_eq!(dec_d6.shape, &[64]);
    assert_eq!(dec_d6.data, expected_d6_bytes);

    // 7. Pinned `ChunkLossySpec::FloatRel` (`keepbits = 10` -> `k_wire = 11`, `drop_dith = 12`)
    //    crossing `16.0` octave boundary on `[4, 8]` `F32` (59 B):
    const GOLDEN_DITHER_FLOAT_REL: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 50, 40, 48, 209, 140, 72, 4, 226, 157, 89, 21, 243, 174,
        106, 38, 192, 191, 123, 55, 16, 0, 129, 2, 36, 66, 11, 12, 223, 35, 0, 145, 32, 8, 127,
        223, 191, 233, 109, 204, 90, 81, 91, 103, 104, 38, 54, 20, 42, 128, 131, 23, 96,
    ];
    const GOLDEN_DITHER_FLOAT_REL_DEC_U32: [u32; 32] = [
        0x4121_fac8, 0x4127_f21a, 0x412d_fce1, 0x4133_ff40, 0x4139_f20f, 0x413f_fd11, 0x4145_f030,
        0x414b_f68c, 0x4151_fb3b, 0x4157_f708, 0x415d_efd5, 0x4163_f481, 0x4169_fecd, 0x416f_f7e9,
        0x4175_fa5c, 0x417b_f433, 0x4181_0076, 0x4183_fd72, 0x4187_00af, 0x4189_f5b1, 0x418c_f444,
        0x4190_0068, 0x4193_00ae, 0x4195_fe3a, 0x4198_fb74, 0x419b_f56d, 0x419e_f923, 0x41a1_ff7d,
        0x41a4_ff5b, 0x41a8_018d, 0x41ab_00e7, 0x41ae_0220,
    ];
    let expected_d7_bytes: Vec<u8> = GOLDEN_DITHER_FLOAT_REL_DEC_U32
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let dec_d7 =
        decode_array(GOLDEN_DITHER_FLOAT_REL, 32).expect("golden dither FloatRel decode failed");
    assert_eq!(dec_d7.dtype, Dtype::F32);
    assert_eq!(dec_d7.shape, &[4, 8]);
    assert_eq!(dec_d7.data, expected_d7_bytes);

    // 8. Pinned `Rev0Dtype::IntBits(6)` LSB-packed `[4, 4]` sensor array via `decode_array_rev0` (25 B):
    const GOLDEN_INT6_PACKED: &[u8] = &[
        76, 80, 67, 111, 100, 101, 99, 50, 92, 72, 8, 64, 0, 232, 234, 198, 244, 173, 247, 192,
        96, 36, 204, 35, 85,
    ];
    const GOLDEN_INT6_EXPECTED: &[u8] = &[232, 234, 198, 244, 173, 247, 192, 96, 36, 204, 35, 85];
    let dec_i6 = decode_array_rev0(GOLDEN_INT6_PACKED, 16).expect("golden IntBits(6) decode failed");
    assert_eq!(dec_i6.dtype, Rev0Dtype::IntBits(6));
    assert_eq!(dec_i6.shape, &[4, 4]);
    assert_eq!(dec_i6.data, GOLDEN_INT6_EXPECTED);
}

/// Extract every `#[...]` / `#![...]` attribute `(is_inner, inner_text, end_byte_idx)` from stripped Rust source.
fn extract_all_attributes(code: &str) -> Result<Vec<(bool, &str, usize)>, String> {
    let bytes = code.as_bytes();
    let mut attrs = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'#' {
            let (is_inner, br_open) = if i + 1 < bytes.len() && bytes[i + 1] == b'[' {
                (false, Some(i + 1))
            } else if i + 2 < bytes.len() && bytes[i + 1] == b'!' && bytes[i + 2] == b'[' {
                (true, Some(i + 2))
            } else {
                (false, None)
            };
            if let Some(open_idx) = br_open {
                let mut depth = 1usize;
                let mut j = open_idx + 1;
                while j < bytes.len() && depth > 0 {
                    if bytes[j] == b'[' {
                        depth += 1;
                    } else if bytes[j] == b']' {
                        depth -= 1;
                    }
                    j += 1;
                }
                if depth != 0 {
                    return Err("unclosed attribute `[` in source".into());
                }
                attrs.push((is_inner, &code[open_idx + 1..j - 1], j));
                i = j;
                continue;
            }
        }
        i += 1;
    }
    Ok(attrs)
}

/// Parse the exact Rust item keyword + identifier immediately governed by an outer attribute ending
/// at `attr_end_idx`, skipping whitespace and any stacked `#[...]` outer attributes, and allowing
/// only canonical visibility/qualifier tokens (`pub`, `pub(...)`, `const`, `async`, `extern`).
fn parse_governed_item_after_attr(
    code: &str,
    attr_end_idx: usize,
) -> Result<(&str, &str, usize), String> {
    let bytes = code.as_bytes();
    let mut i = attr_end_idx;
    loop {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i + 1 < bytes.len() && bytes[i] == b'#' && bytes[i + 1] == b'[' {
            let mut depth = 1usize;
            i += 2;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'[' {
                    depth += 1;
                } else if bytes[i] == b']' {
                    depth -= 1;
                }
                i += 1;
            }
            if depth != 0 {
                return Err("unclosed stacked attribute `[`".into());
            }
            continue;
        }
        break;
    }
    loop {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            return Err("unexpected EOF after attribute".into());
        }
        if bytes[i] == b'"' {
            i += 1;
            while i < bytes.len() && bytes[i] != b'"' {
                i += 1;
            }
            if i < bytes.len() {
                i += 1;
            }
            continue;
        }
        if !(bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
            return Err(format!(
                "unexpected non-identifier token `{}` after attribute",
                &code[i..code.len().min(i + 32)]
            ));
        }
        let s = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let kw = &code[s..i];
        if kw == "pub" {
            let mut p = i;
            while p < bytes.len() && bytes[p].is_ascii_whitespace() {
                p += 1;
            }
            if p < bytes.len() && bytes[p] == b'(' {
                let mut depth = 1usize;
                p += 1;
                while p < bytes.len() && depth > 0 {
                    if bytes[p] == b'(' {
                        depth += 1;
                    } else if bytes[p] == b')' {
                        depth -= 1;
                    }
                    p += 1;
                }
                if depth != 0 {
                    return Err("unclosed `pub(...)` visibility".into());
                }
                i = p;
            }
            continue;
        }
        if matches!(kw, "const" | "async" | "extern") {
            continue;
        }
        // `kw` is the governed item keyword (`fn`, `struct`, `enum`, `impl`, `mod`, etc.)!
        let after_kw = i;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || !(bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
            return Err(format!("missing item identifier after `{kw}`"));
        }
        let ns = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        return Ok((kw, &code[ns..i], after_kw));
    }
}

/// Extract the `(start, end)` byte intervals inside every `verus! { ... }` macro invocation.
fn extract_verus_block_spans(code: &str) -> Vec<(usize, usize)> {
    let bytes = code.as_bytes();
    let mut spans = Vec::new();
    let mut search_pos = 0usize;
    while let Some(rel) = code[search_pos..].find("verus!") {
        let idx = search_pos + rel;
        let prev_ok = idx == 0 || !(bytes[idx - 1].is_ascii_alphanumeric() || bytes[idx - 1] == b'_');
        if prev_ok {
            let mut j = idx + "verus!".len();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'{' {
                let body_start = j + 1;
                let mut depth = 1usize;
                j += 1;
                while j < bytes.len() && depth > 0 {
                    if bytes[j] == b'{' {
                        depth += 1;
                    } else if bytes[j] == b'}' {
                        depth -= 1;
                    }
                    j += 1;
                }
                assert_eq!(depth, 0, "unclosed `verus! {{` block");
                spans.push((body_start, j - 1));
                search_pos = j;
                continue;
            }
        }
        search_pos = idx + "verus!".len();
    }
    spans
}

fn audit_single_source_file(
    file_name: &str,
    raw: &str,
    expected_external_body: &BTreeSet<(&'static str, &'static str)>,
    expected_external_types: &BTreeSet<(&'static str, &'static str)>,
    public_api_files: &BTreeSet<&'static str>,
    found_external_body: &mut Vec<(String, String)>,
    found_external_types: &mut Vec<(String, String)>,
) -> Result<(), String> {
    let code = strip_comments_and_strings(raw);
    if code.contains("r#") {
        return Err(format!(
            "FORBIDDEN raw identifier `r#...` found in {file_name}!"
        ));
    }

    // 1. Zero forbidden bypass primitives, file-inclusion macros, or conditional-compilation ghost macros anywhere in `src/`.
    for forbidden_ident in [
        "assume",
        "admit",
        "assume_specification",
        "external_fn_specification",
        "external_trait_specification",
        "external_derive",
        "exec_allows_no_decreases_clause",
        "inline_air_stmt",
        "unsafe",
        "uninterp",
        "axiom",
        "verus_keep_ghost",
        "AllocationFailed",
        "include",
        "include_str",
        "include_bytes",
        "env",
        "option_env",
    ] {
        if contains_ident(&code, forbidden_ident) {
            return Err(format!(
                "FORBIDDEN TCB BYPASS `{forbidden_ident}` found in {file_name}!"
            ));
        }
    }
    if code.contains("cfg!") {
        return Err(format!("FORBIDDEN `cfg!(...)` macro found in {file_name}!"));
    }

    // 2–4. Audit every `#[...]` / `#![...]` attribute with exact governed-item token parsing
    //      and zero-deduplication multiset tracking:
    //    - Ban ALL syntactic forms of `external` (`#[verifier::external]`, `#[verifier(external)]`,
    //      `#[cfg_attr(verus_only, verifier::external)]`, `#[cfg_attr(verus_only, verifier(external))]`).
    //    - Ban ALL `cfg(...)` / `not(verus_only)` gating except `cfg(verus_only)` and the two
    //      exact `lib.rs` lines (`allow(...)` lint suppression and `unit_tests` test module).
    //    - Enforce exact `external_type_specification` (`struct` only) and `external_body` (`fn` only)
    //      allowlists without whitespace assumptions or `BTreeSet` duplicate masking!
    let all_attrs = extract_all_attributes(&code)?;
    for &(is_inner, attr, attr_end) in &all_attrs {
        let norm = normalize_ws(attr);
        if contains_ident(&norm, "external") {
            return Err(format!(
                "FORBIDDEN `external` attribute `#[{norm}]` found in {file_name}!"
            ));
        }
        let has_not_verus = contains_ident(&norm, "not") && contains_ident(&norm, "verus_only");
        if has_not_verus {
            let allowed_lib_lint = file_name == "lib.rs"
                && is_inner
                && norm == "cfg_attr(not(verus_only), allow(unused_variables, unused_imports, unused_assignments, dead_code))";
            let allowed_lib_test =
                file_name == "lib.rs" && !is_inner && norm == "cfg(all(test, not(verus_only)))";
            if !allowed_lib_lint && !allowed_lib_test {
                return Err(format!(
                    "FORBIDDEN `not(verus_only)` attribute `#[{norm}]` found in {file_name}!"
                ));
            }
        }
        if contains_ident(&norm, "cfg") {
            let allowed_verus_only = !is_inner && norm == "cfg(verus_only)";
            let allowed_lib_test =
                file_name == "lib.rs" && !is_inner && norm == "cfg(all(test, not(verus_only)))";
            if !allowed_verus_only && !allowed_lib_test {
                return Err(format!(
                    "FORBIDDEN `#[cfg(...)]` gating `#[{norm}]` found in {file_name}!"
                ));
            }
        }
        if contains_ident(&norm, "external_type_specification") {
            if is_inner {
                return Err(format!(
                    "FORBIDDEN inner `#![...external_type_specification...]` in {file_name}!"
                ));
            }
            let (kw, item_name, after_kw) = parse_governed_item_after_attr(&code, attr_end)?;
            if kw != "struct" {
                return Err(format!(
                    "`external_type_specification` in {file_name} must govern `struct`, found `{kw} {item_name}`!"
                ));
            }
            let between = &code[attr_end..after_kw];
            if contains_ident(between, "external_body") || contains_ident(&norm, "external_body") {
                return Err(format!(
                    "`external_type_specification` in {file_name} must not combine with `external_body`!"
                ));
            }
            if !expected_external_types.contains(&(file_name, item_name)) {
                return Err(format!(
                    "UNAPPROVED `external_type_specification` `{file_name}::{item_name}`!"
                ));
            }
            if found_external_types
                .iter()
                .any(|(f, n)| f == file_name && n == item_name)
            {
                return Err(format!(
                    "DUPLICATE `external_type_specification` `{file_name}::{item_name}`!"
                ));
            }
            found_external_types.push((file_name.to_string(), item_name.to_string()));
        }
        if contains_ident(&norm, "external_body") {
            if is_inner {
                return Err(format!(
                    "FORBIDDEN inner `#![...external_body...]` in {file_name}!"
                ));
            }
            let (kw, fn_name, after_kw) = parse_governed_item_after_attr(&code, attr_end)?;
            if kw != "fn" {
                return Err(format!(
                    "`external_body` in {file_name} must govern `fn`, found `{kw} {fn_name}`!"
                ));
            }
            let mut after_fn = &code[after_kw..];
            after_fn = after_fn.trim_start();
            let (sig_and_head, body) = split_fn_sig_and_body(after_fn);

            if !expected_external_body.contains(&(file_name, fn_name)) {
                return Err(format!(
                    "UNAPPROVED `external_body` function `{file_name}::{fn_name}`!"
                ));
            }
            if found_external_body
                .iter()
                .any(|(f, n)| f == file_name && n == fn_name)
            {
                return Err(format!(
                    "DUPLICATE `external_body` function `{file_name}::{fn_name}`!"
                ));
            }

            if fn_name == "f64_to_bits_exec" {
                if normalize_ws(sig_and_head)
                    != "f64_to_bits_exec(x: f64) -> (bits: u64) ensures bits == vstd::float::FloatBitsProperties::to_bits_spec(&x),"
                {
                    return Err("`f64_to_bits_exec` signature or trusted `ensures` contract changed!".into());
                }
                if normalize_ws(body) != "x.to_bits()" {
                    return Err("`f64_to_bits_exec` body must remain exact `x.to_bits()`".into());
                }
            } else if fn_name == "f64_from_bits_exec" {
                if normalize_ws(sig_and_head)
                    != "f64_from_bits_exec(bits: u64) -> (x: f64) requires (bits & 0x7FFF_FFFF_FFFF_FFFFu64) <= 0x7FF0_0000_0000_0000u64 || bits == 0x7FF8_0000_0000_0000u64, ensures vstd::float::FloatBitsProperties::to_bits_spec(&x) == bits,"
                {
                    return Err("`f64_from_bits_exec` signature or trusted `requires`/`ensures` contract changed!".into());
                }
                if normalize_ws(body) != "f64::from_bits(bits)" {
                    return Err("`f64_from_bits_exec` body must remain exact `f64::from_bits(bits)`".into());
                }
            } else if file_name == "par.rs" && fn_name == "run" {
                let expected_sig = "run<T: Send, F: Fn(usize) -> T + Sync>( n: usize, threads: usize, f: &F, ) -> (out: Vec<Option<T>>) requires forall|i: usize| i < n ==> #[trigger] f.requires((i,)), ensures out@.len() == n, forall|i: int| 0 <= i < n ==> match #[trigger] out@[i] { Some(v) => f.ensures((i as usize,), v), None => true, },";
                let expected_body = "if n == 0 { return Vec::new(); } let nw = threads.min(n); if nw <= 1 { let mut out = Vec::with_capacity(n); let mut i = 0; while i < n { out.push(Some(f(i))); i += 1; } return out; } let mut out: Vec<Option<T>> = Vec::with_capacity(n); let mut zi = 0usize; while zi < n { out.push(None); zi += 1; } let next = std::sync::atomic::AtomicUsize::new(0); let parts: Vec<Vec<(usize, T)>> = std::thread::scope(|s| { let mut handles = Vec::with_capacity(nw); let mut wi = 0usize; while wi < nw { let next_ref = &next; if let Ok(h) = std::thread::Builder::new().spawn_scoped(s, move || { let mut local = Vec::new(); loop { if next_ref.load(std::sync::atomic::Ordering::Relaxed) >= n { break; } let i = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed); if i >= n { break; } local.push((i, f(i))); } local }) { handles.push(h); } wi += 1; } let mut collected = Vec::with_capacity(handles.len()); let mut iter = handles.into_iter(); while let Some(h) = iter.next() { if let Ok(local) = h.join() { collected.push(local); } } collected }); let mut p_iter = parts.into_iter(); while let Some(part) = p_iter.next() { let mut item_iter = part.into_iter(); while let Some((i, val)) = item_iter.next() { if i < n { out[i] = Some(val); } } } out";
                if normalize_ws(sig_and_head) != normalize_ws(expected_sig) {
                    return Err(format!(
                        "`par::run` signature or trusted `requires`/`ensures` contract changed!\nGot:      {}\nExpected: {}",
                        normalize_ws(sig_and_head),
                        normalize_ws(expected_sig),
                    ));
                }
                if normalize_ws(body) != normalize_ws(expected_body) {
                    return Err(format!(
                        "`par::run` safe-Rust body changed!\nGot:      {}\nExpected: {}",
                        normalize_ws(body),
                        normalize_ws(expected_body),
                    ));
                }
            } else if contains_ident(sig_and_head, "ensures") || contains_ident(sig_and_head, "returns")
            {
                return Err(format!(
                    "Untrusted hint `{file_name}::{fn_name}` MUST NOT carry an `ensures` or `returns` postcondition!"
                ));
            }

            found_external_body.push((file_name.to_string(), fn_name.to_string()));
        }
    }
    if contains_ident(&code, "external_body") && all_attrs.iter().filter(|a| contains_ident(a.1, "external_body")).count() != code.matches("external_body").count() {
        return Err(format!("stray `external_body` token outside `#[...]` in {file_name}!"));
    }
    if contains_ident(&code, "external_type_specification") && all_attrs.iter().filter(|a| contains_ident(a.1, "external_type_specification")).count() != code.matches("external_type_specification").count() {
        return Err(format!("stray `external_type_specification` token outside `#[...]` in {file_name}!"));
    }

    // 5. In `lib.rs`, all internal modules MUST be `pub(crate) mod` (never `pub mod`),
    //    `pub(crate) mod theorem_audit;` must have zero preceding `#[...]` attributes,
    //    and every `pub use [crate::]<mod>::...` must come from `public_api_files`.
    if file_name == "lib.rs" {
        let mut prev_nonempty = String::new();
        let mut saw_unattributed_theorem_audit = false;
        for stmt in code.split(';') {
            let norm_stmt = normalize_ws(stmt);
            if norm_stmt.is_empty() {
                continue;
            }
            if contains_ident(&norm_stmt, "pub") && norm_stmt.contains("pub mod ") {
                return Err(format!("`lib.rs` must not expose `pub mod`: found `{norm_stmt}`"));
            }
            if let Some(idx_use) = norm_stmt.find("pub use ") {
                let mut rest_use = &norm_stmt[idx_use + "pub use ".len()..];
                if let Some(stripped) = rest_use.strip_prefix("crate::") {
                    rest_use = stripped;
                }
                let mod_name: String = rest_use
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                let mod_file = format!("{mod_name}.rs");
                if !public_api_files.contains(mod_file.as_str()) {
                    return Err(format!(
                        "`lib.rs` re-exports from `{mod_file}`, which is not in `public_api_files`!"
                    ));
                }
            }
            if norm_stmt.ends_with("pub(crate) mod theorem_audit") {
                let prefix = norm_stmt.trim_end_matches("pub(crate) mod theorem_audit").trim();
                if prefix.contains("#[") || prev_nonempty.ends_with(']') {
                    return Err(format!(
                        "`pub(crate) mod theorem_audit;` in `lib.rs` must not carry attributes: `{norm_stmt}` / `{prev_nonempty}`"
                    ));
                }
                saw_unattributed_theorem_audit = true;
            }
            prev_nonempty = norm_stmt;
        }
        if !saw_unattributed_theorem_audit {
            return Err("`lib.rs` must include unattributed `pub(crate) mod theorem_audit;`!".into());
        }
    }

    // 6. EVERY non-restricted `pub ... fn` (arbitrary whitespace/tabs/newlines, `const`, `async`, `extern`)
    //    across ALL files in `src/` MUST sit strictly inside a `verus! { ... }` block, AND in
    //    `public_api_files` MUST have ZERO erased `requires` preconditions (unless `spec`/`proof`)!
    let verus_spans = extract_verus_block_spans(&code);
    let bytes = code.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let is_id_start = bytes[i].is_ascii_alphabetic() || bytes[i] == b'_';
        if !is_id_start {
            i += 1;
            continue;
        }
        let id_start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        if &code[id_start..i] != "pub" {
            continue;
        }
        let mut p = i;
        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        // Skip restricted visibilities like `pub(crate)`, `pub(super)`, `pub(in ...)`.
        if p < bytes.len() && bytes[p] == b'(' {
            continue;
        }
        // Scan subsequent qualifiers up to `;`, `{`, or `fn`.
        let mut is_spec_or_proof = false;
        let mut fn_after: Option<usize> = None;
        let mut q = p;
        while q < bytes.len() {
            if bytes[q].is_ascii_whitespace() {
                q += 1;
                continue;
            }
            if bytes[q] == b'"' {
                // Skip `extern "C"` ABI string (already blanked by `strip_comments_and_strings`).
                q += 1;
                while q < bytes.len() && bytes[q] != b'"' {
                    q += 1;
                }
                if q < bytes.len() {
                    q += 1;
                }
                continue;
            }
            if !(bytes[q].is_ascii_alphabetic() || bytes[q] == b'_') {
                break;
            }
            let kw_s = q;
            while q < bytes.len() && (bytes[q].is_ascii_alphanumeric() || bytes[q] == b'_') {
                q += 1;
            }
            let kw = &code[kw_s..q];
            if matches!(kw, "spec" | "proof" | "open" | "closed" | "broadcast") {
                is_spec_or_proof = true;
            } else if kw == "fn" {
                fn_after = Some(q);
                break;
            } else if matches!(kw, "const" | "async" | "extern") {
                continue;
            } else {
                break;
            }
        }
        if let Some(after_fn_idx) = fn_after {
            let after_fn = &code[after_fn_idx..];
            let (sig, _body) = split_fn_sig_and_body(after_fn);
            let inside_verus = verus_spans.iter().any(|&(s, e)| s <= id_start && id_start < e);
            if !inside_verus {
                return Err(format!(
                    "`pub fn` in `{file_name}` sits OUTSIDE `verus! {{ ... }}` (silently unverified!):\n{sig}"
                ));
            }
            if !is_spec_or_proof && public_api_files.contains(file_name) && contains_ident(sig, "requires") {
                return Err(format!(
                    "Public exec function in `{file_name}` has an erased Verus `requires` precondition:\n{sig}"
                ));
            }
        }
    }

    Ok(())
}

#[test]
fn tcb_and_verification_loophole_audit() {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let expected_external_body: BTreeSet<(&'static str, &'static str)> = [
        ("quant.rs", "f64_to_bits_exec"),
        ("quant.rs", "f64_from_bits_exec"),
        ("mask.rs", "choose_mask_strategy_hint"),
        ("rev0_encode.rs", "encode_chunk_rev0_hint"),
        ("rev0_encode.rs", "encode_hetero_rev0_hint"),
        ("rev0_encode.rs", "reencode_rev0_hint"),
        ("rev0_encode.rs", "mux_subchunk_frames_hint"),
        ("rev0_encode.rs", "encode_subchunk_frame_rev0_hint"),
        ("rev0_encode.rs", "dither_witness_block_hint"),
        ("rev0_lossless_enc.rs", "plan_lossless_chunk_rev0_hint"),
        ("rev0_lossless_enc.rs", "choose_lossless_tile_hint"),
        ("rev0_lossless_enc.rs", "write_lossless_header_rev0_hint"),
        ("dither.rs", "auto_dither_key_hint"),
        ("par.rs", "effective_threads"),
        ("par.rs", "run"),
    ]
    .into_iter()
    .collect();

    let expected_external_types: BTreeSet<(&'static str, &'static str)> = [
        ("quant.rs", "ExTolerance"),
        ("dither.rs", "ExDitherMode"),
    ]
    .into_iter()
    .collect();

    let public_api_files: BTreeSet<&'static str> = [
        "lib.rs",
        "decoder.rs",
        "dither.rs",
        "dtype.rs",
        "error.rs",
        "nd.rs",
        "order.rs",
        "quant.rs",
        "rev0_decoder.rs",
        "rev0_prim.rs",
    ]
    .into_iter()
    .collect();

    let mut found_external_body_list: Vec<(String, String)> = Vec::new();
    let mut found_external_types_list: Vec<(String, String)> = Vec::new();
    let mut entries = Vec::new();
    for dir_ent in fs::read_dir(&src_dir).expect("read src dir") {
        let p = dir_ent.unwrap().path();
        assert!(
            p.is_file() && p.extension().is_some_and(|ext| ext == "rs"),
            "Unexpected subdirectory or non-.rs file in `crates/lpcodec/src`: {}",
            p.display()
        );
        entries.push(p);
    }
    entries.sort();
    assert!(!entries.is_empty());

    for path in entries {
        let file_name = path.file_name().unwrap().to_str().unwrap().to_string();
        let raw = fs::read_to_string(&path).unwrap();
        if let Err(msg) = audit_single_source_file(
            &file_name,
            &raw,
            &expected_external_body,
            &expected_external_types,
            &public_api_files,
            &mut found_external_body_list,
            &mut found_external_types_list,
        ) {
            panic!("{msg}");
        }
    }

    let found_external_body: BTreeSet<(String, String)> =
        found_external_body_list.iter().cloned().collect();
    assert_eq!(
        found_external_body.len(),
        found_external_body_list.len(),
        "duplicate `external_body` items detected"
    );
    let expected_owned: BTreeSet<(String, String)> = expected_external_body
        .iter()
        .map(|(f, n)| ((*f).to_string(), (*n).to_string()))
        .collect();
    assert_eq!(
        found_external_body, expected_owned,
        "`external_body` set diverged from allowlist"
    );

    let found_external_types: BTreeSet<(String, String)> =
        found_external_types_list.iter().cloned().collect();
    assert_eq!(
        found_external_types.len(),
        found_external_types_list.len(),
        "duplicate `external_type_specification` items detected"
    );
    let expected_types_owned: BTreeSet<(String, String)> = expected_external_types
        .iter()
        .map(|(f, n)| ((*f).to_string(), (*n).to_string()))
        .collect();
    assert_eq!(
        found_external_types, expected_types_owned,
        "`external_type_specification` set diverged from allowlist"
    );

    // 7. Audit `theorem_audit.rs`:
    //    - Zero outer `#[` attributes anywhere in the file (no `#[cfg(...)]`, `#[verifier::...]`).
    //    - All 10 sentinels present and verified free of shared crate spec predicates and `Err`/`Option`.
    let audit_src = strip_comments_and_strings(
        &fs::read_to_string(src_dir.join("theorem_audit.rs")).expect("read theorem_audit.rs"),
    );
    assert!(
        !audit_src.contains("#["),
        "`theorem_audit.rs` must not contain any outer `#[...]` attributes (prevents `#[cfg(...)]` or `#[verifier::...]` gating)!"
    );

    let shared_spec_idents = [
        "valid_encode_input",
        "valid_encode_input_shape_spec",
        "valid_lossless_encode_input",
        "valid_heteroscedastic_encode_input",
        "valid_noise_sigma_map_encode_input",
        "float_rel_elem_ok",
        "bitround_rel_bound_ok",
        "float_abs_elem_ok",
        "int_abs_elem_ok",
        "float_hetero_elem_ok",
        "int_hetero_elem_ok",
        "hetero_abs_elem_ok",
        "f64_bits_nonneg_finite_spec",
        "raw_elem_needs_abs_tol_spec",
        "float_scaled_int_spec",
        "int_raw_math_val_spec",
        "abs_tol_is_valid_f64_spec",
        "pos_finite_f64_spec",
        "cf_scale_is_valid_f64_spec",
        "rel_db_ceil_f64_bits_spec",
        "canonicalize_float_zero_raw_spec",
        "cat_and_valid_range_elem_ok",
        "cat_and_valid_range_rev0_elem_ok",
        "elem_in_valid_range_output_spec",
        "elem_in_valid_range_output_rev0_spec",
        "categorical_values_wf_spec",
        "nodata_wf_rev0_spec",
        "valid_range_wf_rev0_spec",
        "signed_zero_config_wf_rev0_spec",
        "hetero_tolerance_wf_spec",
        "hetero_effective_psz_spec",
        "tolerance_scalar_wf_rev0_spec",
        "zero_and_sign_elem_ok",
        "rev0_elem_contract_ok",
        "rev0_int_abs_elem_ok",
        "seq_contains_u64_spec",
        "shape_prod_spec",
        "le_bytes_to_u64_spec",
    ];
    let audit_verus_spans = extract_verus_block_spans(&audit_src);
    assert_eq!(
        audit_verus_spans.len(),
        1,
        "`theorem_audit.rs` must have exactly 1 `verus! {{ ... }}` block!"
    );

    for sentinel in [
        "audit_e2e_lossless",
        "audit_e2e_lossless_unsigned_zero",
        "audit_e2e_relative",
        "audit_e2e_relative_unsigned_zero",
        "audit_e2e_int_absolute",
        "audit_e2e_float_absolute",
        "audit_e2e_relative_max_error_and_db",
        "audit_e2e_cf_physical_and_noise_sigma",
        "audit_e2e_scale_offset",
        "audit_e2e_heteroscedastic_and_sigma_map",
        "audit_corrupt_input_decoder_no_panic",
        "audit_e2e_partial_decode",
        "audit_e2e_box_partial_decode",
        "audit_e2e_reencode_zero_additional_error",
        "audit_e2e_decode_as_and_tile_decode",
        "audit_e2e_dither_no_undithered_fallback",
        "audit_e2e_valid_range_and_categorical",
        "audit_e2e_abs_and_rel_shot_compand",
        "audit_e2e_option_combination_rejections",
    ] {
        let marker = format!("fn {sentinel}(");
        let idx = audit_src
            .find(&marker)
            .unwrap_or_else(|| panic!("Missing sentinel `{sentinel}` in `theorem_audit.rs`!"));
        assert!(
            audit_verus_spans[0].0 <= idx && idx < audit_verus_spans[0].1,
            "Sentinel `{sentinel}` must reside inside `verus! {{ ... }}`!"
        );
        assert_eq!(
            audit_src.matches(&marker).count(),
            1,
            "Sentinel `{sentinel}` must appear once in `theorem_audit.rs`!"
        );
        let after_fn = &audit_src[idx + "fn ".len()..];
        let (sig, body) = split_fn_sig_and_body(after_fn);

        for shared in shared_spec_idents {
            assert!(
                !contains_ident(sig, shared),
                "Sentinel `{sentinel}` signature must not depend on shared crate predicate `{shared}`:\n{sig}"
            );
        }

        if sentinel == "audit_corrupt_input_decoder_no_panic" {
            assert!(
                !contains_ident(sig, "requires"),
                "`audit_corrupt_input_decoder_no_panic` must have ZERO `requires` preconditions:\n{sig}"
            );
            for dec_fn in [
                "decode_array",
                "decode_array_with_threads",
                "decode_array_as",
                "decode_array_as_with_threads",
                "parse_chunk_directory",
                "parse_chunk_directory_prefix",
                "decode_one_subchunk",
                "plan_partial_decode",
                "gather_partial_decode",
                "gather_partial_decode_with_threads",
                "gather_partial_decode_as",
                "gather_partial_decode_as_with_threads",
                "plan_box_partial_decode",
                "gather_box_partial_decode",
                "gather_box_partial_decode_with_threads",
                "gather_box_partial_decode_as",
                "gather_box_partial_decode_as_with_threads",
                "tile_meta",
                "decode_tile_le",
                "decode_tile_as_le",
                "decode_box_slot_overlap_as_le",
                "tile_overlap",
                "cast_raw_element",
            ] {
                assert!(
                    contains_ident(body, dec_fn),
                    "`audit_corrupt_input_decoder_no_panic` must exercise `{dec_fn}`!"
                );
            }
        } else if sentinel == "audit_e2e_option_combination_rejections" {
            assert!(
                !contains_ident(sig, "requires"),
                "`audit_e2e_option_combination_rejections` must have ZERO `requires` preconditions:\n{sig}"
            );
            for enc_fn in [
                "encode_array",
                "encode_array_heteroscedastic_with_policy",
                "encode_array_noise_sigma_map_with_policy",
                "encode_packed_array_rev0",
                "encode_subchunk_frame_at_index",
            ] {
                assert!(
                    contains_ident(body, enc_fn),
                    "`audit_e2e_option_combination_rejections` must exercise `{enc_fn}`!"
                );
            }
        } else if sentinel == "audit_e2e_reencode_zero_additional_error" {
            assert!(
                body.matches(".unwrap()").count() >= 4,
                "Sentinel `{sentinel}` must have >= 4 `.unwrap()` calls!"
            );
        } else {
            assert!(
                !contains_ident(body, "Err") && !contains_ident(sig, "Option"),
                "Sentinel `{sentinel}` must unwrap unconditionally without `Err` or `Option` escape hatches!"
            );
            let min_unwraps = if matches!(
                sentinel,
                "audit_e2e_partial_decode"
                    | "audit_e2e_box_partial_decode"
                    | "audit_e2e_relative_max_error_and_db"
                    | "audit_e2e_cf_physical_and_noise_sigma"
                    | "audit_e2e_heteroscedastic_and_sigma_map"
                    | "audit_e2e_decode_as_and_tile_decode"
                    | "audit_e2e_dither_no_undithered_fallback"
            ) {
                4
            } else {
                2
            };
            assert!(
                body.matches(".unwrap()").count() >= min_unwraps,
                "Sentinel `{sentinel}` must have >= {min_unwraps} `.unwrap()` calls!"
            );
        }
    }
}

#[test]
fn loophole_scanner_catches_adversarial_bypasses() {
    let empty_eb: BTreeSet<(&'static str, &'static str)> = BTreeSet::new();
    let empty_et: BTreeSet<(&'static str, &'static str)> = BTreeSet::new();

    let adversarial_snippets: &[(&str, &str)] = &[
        (
            "cfg_attr verifier::external",
            "verus! { #[cfg_attr(verus_only, verifier::external)] pub fn sneak(x: u8) -> u8 { x + 255 } }",
        ),
        (
            "legacy verifier(external)",
            "verus! { #[verifier(external)] pub fn sneak(x: u8) -> u8 { x + 255 } }",
        ),
        (
            "direct verifier::external",
            "verus! { #[verifier::external] pub fn sneak(x: u8) -> u8 { x + 255 } }",
        ),
        (
            "cfg(not(verus_only))",
            "#[cfg(not(verus_only))] fn hidden_from_verus() {}",
        ),
        (
            "cfg_attr(not(verus_only))",
            "#[cfg_attr(not(verus_only), inline)] fn diff_build() {}",
        ),
        (
            "cfg(not(verus_keep_ghost))",
            "#[cfg(not(verus_keep_ghost))] fn hidden_ghost() {}",
        ),
        (
            "cfg! macro",
            "verus! { fn branch() -> bool { cfg!(verus_only) } }",
        ),
        (
            "unapproved external_type_specification",
            "verus! { #[cfg_attr(verus_only, verifier::external_type_specification)] pub struct ExSneak(u8); }",
        ),
        (
            "pub fn outside verus!",
            "pub fn unverified_public_fn(x: u8) -> u8 { x }",
        ),
        (
            "pub const fn outside verus!",
            "pub const fn unverified_const_fn(x: u8) -> u8 { x }",
        ),
        (
            "pub fn with erased requires",
            "verus! { pub fn bad_pub(x: u8) requires x > 0 {} }",
        ),
        (
            "tab-indented multi-space pub fn outside verus!",
            "\tpub   fn sneaky_tab(x: u8) -> u8 { x }",
        ),
        (
            "multiline pub fn with erased requires",
            "verus! {\npub\nfn sneaky_nl(x: u8) requires x > 0 {}\n}",
        ),
        (
            "broadcast axiom",
            "verus! { pub broadcast axiom fn fake_axiom() ensures false; }",
        ),
        (
            "external_body newline-split fn above allowlisted fn",
            "verus! {\n#[verifier::external_body]\nfn\nsneak() ensures false {}\n#[verifier::external_body]\nfn f64_to_bits_exec(x: f64) -> (bits: u64) ensures bits == vstd::float::FloatBitsProperties::to_bits_spec(&x), { x.to_bits() }\n}",
        ),
        (
            "external_body on struct",
            "verus! { #[verifier::external_body] pub struct Sneak(u8); }",
        ),
        (
            "include! macro bypass",
            "include!(\"unscanned.inc\");",
        ),
        (
            "raw identifier r#unsafe bypass",
            "fn sneak() { r#unsafe {} }",
        ),
    ];

    let quant_allow: BTreeSet<(&'static str, &'static str)> =
        [("quant.rs", "f64_to_bits_exec")].into_iter().collect();
    for &(label, snippet) in adversarial_snippets {
        let mut feb = Vec::new();
        let mut fet = Vec::new();
        let res = audit_single_source_file(
            "quant.rs",
            snippet,
            &quant_allow,
            &empty_et,
            &["quant.rs", "decoder.rs"].into_iter().collect(),
            &mut feb,
            &mut fet,
        );
        assert!(
            res.is_err(),
            "Loophole scanner FAILED to reject adversarial snippet ({label}):\n{snippet}"
        );
    }

    // Also verify `lib.rs` multiline `pub\nmod` and unapproved `pub\nuse` rejection:
    for bad_lib in [
        "pub\nmod\nrev0_enc_engine;\npub(crate) mod theorem_audit;",
        "pub\nuse\nrev0_enc_engine::foo;\npub(crate) mod theorem_audit;",
    ] {
        let mut feb = Vec::new();
        let mut fet = Vec::new();
        let res = audit_single_source_file(
            "lib.rs",
            bad_lib,
            &empty_eb,
            &empty_et,
            &["decoder.rs"].into_iter().collect(),
            &mut feb,
            &mut fet,
        );
        assert!(res.is_err(), "Loophole scanner failed to reject bad lib.rs:\n{bad_lib}");
    }
}

/// Pure-integer (`U256` / `U512`, zero `f64`, zero `libm`) alternating-Taylor certificate
/// proving that every single entry of `rel_db_ceil_f64_bits(0..=52)` is the **exact 1-ULP
/// IEEE-754 ceiling** of `10 * ln(1 + 2^(-p - 1)) / ln(10)`:
/// `val(bits[p] - 1) < 10 * ln(1 + 2^(-p - 1)) / ln(10) < val(bits[p])`.
#[test]
fn rel_db_ceil_table_exact_rational_certificate() {
    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
    struct U256([u64; 4]); // big-endian limbs `[w3, w2, w1, w0]` for lexicographic `Ord`

    impl U256 {
        const ZERO: Self = Self([0, 0, 0, 0]);

        fn one_q192() -> Self {
            Self([1, 0, 0, 0]) // 2^192
        }

        fn add(self, rhs: Self) -> Self {
            let mut out = [0u64; 4];
            let mut carry = 0u128;
            for idx in (0..4).rev() {
                let s = (self.0[idx] as u128) + (rhs.0[idx] as u128) + carry;
                out[idx] = s as u64;
                carry = s >> 64;
            }
            assert_eq!(carry, 0, "U256::add overflow");
            Self(out)
        }

        fn sub(self, rhs: Self) -> Self {
            assert!(self >= rhs, "U256::sub underflow");
            let mut out = [0u64; 4];
            let mut borrow = 0i128;
            for idx in (0..4).rev() {
                let d = (self.0[idx] as i128) - (rhs.0[idx] as i128) - borrow;
                if d < 0 {
                    out[idx] = (d + (1i128 << 64)) as u64;
                    borrow = 1;
                } else {
                    out[idx] = d as u64;
                    borrow = 0;
                }
            }
            Self(out)
        }

        fn mul_u64(self, m: u64) -> Self {
            let mut out = [0u64; 4];
            let mut carry = 0u128;
            for idx in (0..4).rev() {
                let p = (self.0[idx] as u128) * (m as u128) + carry;
                out[idx] = p as u64;
                carry = p >> 64;
            }
            assert_eq!(carry, 0, "U256::mul_u64 overflow");
            Self(out)
        }

        fn div_floor_u64(self, d: u64) -> Self {
            let mut out = [0u64; 4];
            let mut rem = 0u128;
            for idx in 0..4 {
                let cur = (rem << 64) | (self.0[idx] as u128);
                out[idx] = (cur / (d as u128)) as u64;
                rem = cur % (d as u128);
            }
            Self(out)
        }

        fn div_ceil_u64(self, d: u64) -> Self {
            let mut out = [0u64; 4];
            let mut rem = 0u128;
            for idx in 0..4 {
                let cur = (rem << 64) | (self.0[idx] as u128);
                out[idx] = (cur / (d as u128)) as u64;
                rem = cur % (d as u128);
            }
            if rem != 0 {
                Self(out).add(Self([0, 0, 0, 1]))
            } else {
                Self(out)
            }
        }

        /// Exact `Q192` (`val * 2^192`) integer value of a normal `f64` with `exp in 883..=1085`.
        fn from_f64_bits_exact_q192(bits: u64) -> Self {
            assert_eq!(bits >> 63, 0);
            let exp = ((bits >> 52) & 0x7FF) as u32;
            let mant = bits & 0x000F_FFFF_FFFF_FFFFu64;
            assert!((883..=1085).contains(&exp));
            let sig = (1u64 << 52) | mant;
            let sh = exp - 883; // `val * 2^192 = sig * 2^(exp - 1075 + 192) = sig << (exp - 883)`
            let mut limbs_le = [0u64; 4];
            let word = (sh / 64) as usize;
            let bit = sh % 64;
            limbs_le[word] = sig << bit;
            if bit > 0 && word + 1 < 4 {
                limbs_le[word + 1] = sig >> (64 - bit);
            }
            Self([limbs_le[3], limbs_le[2], limbs_le[1], limbs_le[0]])
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
    struct U512([u64; 8]); // big-endian limbs

    fn mul_u256(a: U256, b: U256) -> U512 {
        let al = [a.0[3], a.0[2], a.0[1], a.0[0]];
        let bl = [b.0[3], b.0[2], b.0[1], b.0[0]];
        let mut rl = [0u64; 8];
        for i in 0..4 {
            let mut carry = 0u128;
            for j in 0..4 {
                let acc = (rl[i + j] as u128) + (al[i] as u128) * (bl[j] as u128) + carry;
                rl[i + j] = acc as u64;
                carry = acc >> 64;
            }
            rl[i + 4] += carry as u64;
        }
        U512([rl[7], rl[6], rl[5], rl[4], rl[3], rl[2], rl[1], rl[0]])
    }

    fn shl_192(x: U256) -> U512 {
        U512([0, x.0[0], x.0[1], x.0[2], x.0[3], 0, 0, 0])
    }

    // Sound `[lo, hi]` Q192 enclosure of `ln(1 + 1/q)` for integer `q >= 2` using 200 alternating terms.
    fn ln1p_inv_q192(q: u64) -> (U256, U256) {
        assert!(q >= 2);
        let mut pow_lo = U256::one_q192();
        let mut pow_hi = U256::one_q192();
        let mut sum_lo = U256::ZERO;
        let mut sum_hi = U256::ZERO;
        for k in 1u64..=200 {
            pow_lo = pow_lo.div_floor_u64(q);
            pow_hi = pow_hi.div_ceil_u64(q);
            let term_lo = pow_lo.div_floor_u64(k);
            let term_hi = pow_hi.div_ceil_u64(k);
            if k % 2 == 1 {
                sum_lo = sum_lo.add(term_lo);
                sum_hi = sum_hi.add(term_hi);
            } else {
                sum_lo = sum_lo.sub(term_hi);
                sum_hi = sum_hi.sub(term_lo);
            }
        }
        // Alternating remainder after k = 200 (even) is strictly in `(0, u^201 / 201)`.
        let rem_hi = pow_hi.div_ceil_u64(q).div_ceil_u64(201);
        (sum_lo, sum_hi.add(rem_hi))
    }

    // Sound `[lo, hi]` Q192 enclosure of `ln(1 + 2^(-s))` for `s in 1..=53`.
    fn ln1p_pow2_neg_q192(s: u32) -> (U256, U256) {
        let mut pow_lo = U256::one_q192();
        let mut pow_hi = U256::one_q192();
        let mut sum_lo = U256::ZERO;
        let mut sum_hi = U256::ZERO;
        let step_div = if s <= 32 { 1u64 << s } else { 0 };
        for k in 1u64..=200 {
            if step_div != 0 {
                pow_lo = pow_lo.div_floor_u64(step_div);
                pow_hi = pow_hi.div_ceil_u64(step_div);
            } else {
                let d1 = 1u64 << 32;
                let d2 = 1u64 << (s - 32);
                pow_lo = pow_lo.div_floor_u64(d1).div_floor_u64(d2);
                pow_hi = pow_hi.div_ceil_u64(d1).div_ceil_u64(d2);
            }
            let term_lo = pow_lo.div_floor_u64(k);
            let term_hi = pow_hi.div_ceil_u64(k);
            if k % 2 == 1 {
                sum_lo = sum_lo.add(term_lo);
                sum_hi = sum_hi.add(term_hi);
            } else {
                sum_lo = sum_lo.sub(term_hi);
                sum_hi = sum_hi.sub(term_lo);
            }
        }
        let rem_hi = pow_hi.div_ceil_u64(2).div_ceil_u64(201);
        (sum_lo, sum_hi.add(rem_hi))
    }

    // Exact algebraic identity: `10 = (5/4) * (4/3)^3 * (3/2)^3`, so
    // `ln(10) = ln(1 + 1/4) + 3 * ln(1 + 1/3) + 3 * ln(1 + 1/2)`.
    let (l14_lo, l14_hi) = ln1p_inv_q192(4);
    let (l13_lo, l13_hi) = ln1p_inv_q192(3);
    let (l12_lo, l12_hi) = ln1p_inv_q192(2);
    let ln10_lo = l14_lo.add(l13_lo.mul_u64(3)).add(l12_lo.mul_u64(3));
    let ln10_hi = l14_hi.add(l13_hi.mul_u64(3)).add(l12_hi.mul_u64(3));
    assert!(ln10_lo < ln10_hi);

    for p in 0u32..=52 {
        let b = rel_db_ceil_f64_bits(p);
        let (u_lo, u_hi) = ln1p_pow2_neg_q192(p + 1);
        let num_lo = shl_192(u_lo.mul_u64(10));
        let num_hi = shl_192(u_hi.mul_u64(10));

        let val_b = U256::from_f64_bits_exact_q192(b);
        let val_bm1 = U256::from_f64_bits_exact_q192(b - 1);

        // 1. Upper soundness: `10 * ln(1 + 2^(-p-1)) / ln(10) <= val(b)`
        //    `<== 10 * u_hi * 2^192 <= val_q192(b) * ln10_lo`.
        assert!(
            num_hi <= mul_u256(val_b, ln10_lo),
            "rel_db_ceil_f64_bits({p}) = {b:#018x} is NOT >= true 10*log10(1 + 2^-{})!",
            p + 1
        );
        // 2. 1-ULP tightness: `val(b - 1) < 10 * ln(1 + 2^(-p-1)) / ln(10)`
        //    `<== val_q192(b - 1) * ln10_hi < 10 * u_lo * 2^192`.
        assert!(
            mul_u256(val_bm1, ln10_hi) < num_lo,
            "rel_db_ceil_f64_bits({p}) = {b:#018x} is loose by >= 1 ULP!"
        );
    }
}

#[test]
fn corrupt_and_adversarial_inputs_never_panic() {
    struct XorShift64(u64);
    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn fill_bytes(&mut self, buf: &mut [u8]) {
            for chunk in buf.chunks_mut(8) {
                let w = self.next_u64().to_le_bytes();
                chunk.copy_from_slice(&w[..chunk.len()]);
            }
        }
    }

    let all_dtypes = [
        Dtype::I8,
        Dtype::U8,
        Dtype::I16,
        Dtype::U16,
        Dtype::I32,
        Dtype::U32,
        Dtype::I64,
        Dtype::U64,
        Dtype::F16,
        Dtype::BF16,
        Dtype::F32,
        Dtype::F64,
    ];
    let budgets = [0usize, 1, 8, 64, 4096];

    // 1. Degenerate constant-byte buffers (`[]`, all `0x00`, all `0xFF`, all `0xAA`).
    for &fill in &[0x00u8, 0xFF, 0xAA, 0x55] {
        for len in [0usize, 1, 2, 7, 8, 9, 16, 33, 128] {
            let mut buf = vec![fill; len];
            for &b in &budgets {
                let _ = decode_array(&buf, b);
                let _ = parse_chunk_directory(&buf, b);
                let _ = parse_chunk_directory_prefix(&buf, b);
            }
            if len >= 8 {
                buf[..8].copy_from_slice(&MAGIC);
                for &b in &budgets {
                    let _ = decode_array(&buf, b);
                    let _ = parse_chunk_directory(&buf, b);
                    let _ = parse_chunk_directory_prefix(&buf, b);
                }
            }
        }
    }

    // 2. Pseudo-random arbitrary and `MAGIC`-prefixed corrupt chunks (exercising header,
    //    directory, mask, subexp/Rice, cascade, DecimalScale/TzSqueeze, and int_step decoders),
    //    plus `decode_one_subchunk` with valid and adversarial shapes/plans/nodata.
    let mut rng = XorShift64(0xc0de_c5af_e123_4567);
    let plans = [
        DimPlan::identity(0),
        DimPlan::identity(1),
        DimPlan::identity(2),
        DimPlan::from_perm(vec![1, 0]).unwrap(),
        DimPlan::flattened_1d(3),
    ];
    let shapes: &[&[usize]] = &[
        &[],
        &[0],
        &[1],
        &[7],
        &[3, 4],
        &[2, 0, 5],
        &[2, 3, 2],
        &[usize::MAX, 2],
        // Exceeds `(isize::MAX as usize) / 8` (`~1.15e18` on 64-bit) without overflowing `usize::MAX`,
        // exercising `decode_one_subchunk`'s pre-allocation layout-limit rejection.
        &[2_000_000_000, 1_000_000_000],
    ];

    for iter in 0..600usize {
        let len = (rng.next_u64() as usize) % 192;
        let mut buf = vec![0u8; len];
        rng.fill_bytes(&mut buf);
        if iter % 2 == 0 && len >= 8 {
            buf[..8].copy_from_slice(&MAGIC);
            // Bias `ndim` small (`0..=4`) half the time so header checks succeed frequently
            // and fuzz deep subchunk modes (`ALL_NODATA`, `CONSTANT`, `RAW`, `LP`).
            if iter % 4 == 0 && len >= 9 {
                let dtype_id = (rng.next_u64() as u8) % 12;
                let ndim = ((rng.next_u64() as u8) % 4) << 4;
                buf[8] = dtype_id | ndim;
                for b in buf.iter_mut().skip(9).take(24) {
                    *b &= 0x07;
                }
            }
        }
        let max_elems = budgets[iter % budgets.len()];
        let dt = all_dtypes[iter % all_dtypes.len()];
        let out_spec = DecodeOutputSpec::new(dt)
            .with_rounding(RoundingMode::stochastic_u128(0xDEAD_BEEF_CAFE_BABEu128))
            .with_saturate_overflow(iter % 2 == 0)
            .with_nodata_to_nan(iter % 3 == 0);
        if let Ok(arr) = decode_array(&buf, max_elems) {
            assert!(arr.data.len() <= max_elems.saturating_mul(arr.dtype.byte_width()));
        }
        if let Ok(arr_as) = decode_array_as(&buf, max_elems, out_spec) {
            assert_eq!(arr_as.dtype, dt);
            assert!(arr_as.data.len() <= max_elems.saturating_mul(dt.byte_width()));
        }
        let _ = parse_chunk_directory(&buf, max_elems);
        if let Ok(pdir) = parse_chunk_directory_prefix(&buf, max_elems) {
            let _ = pdir.tile_meta(0);
            let _ = pdir.decode_tile_le(&buf, 0);
            let _ = pdir.decode_tile_as_le(&buf, 0, out_spec);
            for reqs in [
                0usize,
                1,
                MAX_PARTIAL_DECODE_REQS + 1,
                (isize::MAX as usize) / core::mem::size_of::<usize>() + 1,
                usize::MAX,
            ] {
                if let Ok(plan) = plan_partial_decode(&pdir, reqs, &[]) {
                    let _ = gather_partial_decode(&pdir, &plan, &[]);
                    let _ = gather_partial_decode_as(&pdir, &plan, &[], out_spec);
                }
            }
        }
        let sh = shapes[iter % shapes.len()];
        let pl = &plans[iter % plans.len()];
        let nd = match iter % 4 {
            0 => NodataValue::None,
            1 => NodataValue::FloatNaN,
            2 => NodataValue::Bits(0xFFFF_FFFF_FFFF_FFFF),
            _ => NodataValue::Bits(rng.next_u64() & dt.width_mask()),
        };
        let _ = decode_one_subchunk(&buf, sh, pl, dt, nd);
    }
}
