//! Single-binary Rust cross-generation transcoder (`LPCodec1` `v0.5.0` -> current `LPCodecD`)
//! using Cargo's native `package = "lpcodec"` dependency aliasing without renaming crates on crates.io.
//!
//! Run the built-in self-test demo:
//!   cargo run -p lpcodec-bench --example transcode_v1_to_dev -- --demo
//!
//! Or transcode a `.lpc` chunk file directly:
//!   cargo run --release -p lpcodec-bench --example transcode_v1_to_dev -- old_v1.lpc new_dev.lpc

use std::env;
use std::fs;
use std::process::ExitCode;

fn map_v1_dtype(dt: lpcodec_v1::Dtype) -> lpcodec::Dtype {
    match dt {
        lpcodec_v1::Dtype::I8 => lpcodec::Dtype::I8,
        lpcodec_v1::Dtype::U8 => lpcodec::Dtype::U8,
        lpcodec_v1::Dtype::I16 => lpcodec::Dtype::I16,
        lpcodec_v1::Dtype::U16 => lpcodec::Dtype::U16,
        lpcodec_v1::Dtype::I32 => lpcodec::Dtype::I32,
        lpcodec_v1::Dtype::U32 => lpcodec::Dtype::U32,
        lpcodec_v1::Dtype::I64 => lpcodec::Dtype::I64,
        lpcodec_v1::Dtype::U64 => lpcodec::Dtype::U64,
        lpcodec_v1::Dtype::F16 => lpcodec::Dtype::F16,
        lpcodec_v1::Dtype::BF16 => lpcodec::Dtype::BF16,
        lpcodec_v1::Dtype::F32 => lpcodec::Dtype::F32,
        lpcodec_v1::Dtype::F64 => lpcodec::Dtype::F64,
    }
}

fn map_v1_nodata(nd: lpcodec_v1::NodataValue) -> lpcodec::NodataValue {
    match nd {
        lpcodec_v1::NodataValue::None => lpcodec::NodataValue::None,
        lpcodec_v1::NodataValue::Bits(b) => lpcodec::NodataValue::Bits(b),
        lpcodec_v1::NodataValue::FloatNaN => lpcodec::NodataValue::FloatNaN,
    }
}

/// Transcode a single `b"LPCodec1"` (`v0.5.0`) chunk into current `lpcodec` (`b"LPCodecD"`).
pub fn transcode_v1_chunk(
    v1_bytes: &[u8],
    max_elements: usize,
    mut new_cfg: lpcodec::EncodeConfig,
    allow_redither: bool,
) -> Result<(Vec<u8>, lpcodec::EncodeStats), String> {
    let v1_dir = lpcodec_v1::parse_chunk_directory(v1_bytes, max_elements)
        .map_err(|e| format!("failed to parse LPCodec1 header: {e}"))?;
    let v1_keys = v1_dir
        .subchunk_dither_keys(v1_bytes)
        .map_err(|e| format!("failed to inspect LPCodec1 subchunk dither keys: {e}"))?;
    let had_v1_dither = v1_keys.iter().any(Option::is_some);

    let is_lossy = !matches!(
        new_cfg.tolerance,
        lpcodec::Tolerance::Lossless | lpcodec::Tolerance::LosslessUnsignedZero
    );
    let wants_dither = !matches!(new_cfg.dither, lpcodec::DitherMode::None);
    if had_v1_dither && is_lossy && wants_dither && !allow_redither {
        return Err(
            "LPCodec1 chunk used per-subchunk 0xA6 subtractive dithering; re-encoding with a fresh \
             lossy dither seed would double MSE (+3 dB). Pass Tolerance::Lossless, DitherMode::None, \
             or allow_redither=true."
                .into(),
        );
    }

    let v1_dec = lpcodec_v1::decode_array(v1_bytes, max_elements)
        .map_err(|e| format!("LPCodec1 decode failed: {e}"))?;
    new_cfg.nodata = map_v1_nodata(v1_dir.nodata());
    lpcodec::encode_array(
        &v1_dec.data,
        map_v1_dtype(v1_dec.dtype),
        &v1_dec.shape,
        &new_cfg,
    )
    .map_err(|e| format!("new LPCodec encode failed: {e}"))
}

fn run_demo() -> Result<(), String> {
    let shape = [4usize, 16, 16];
    let n = shape[0] * shape[1] * shape[2];
    let mut raw = Vec::with_capacity(n * 4);
    for i in 0..n {
        let v: f32 = if i % 29 == 0 {
            f32::NAN
        } else {
            280.0 + (i as f32) * 0.03125
        };
        raw.extend_from_slice(&v.to_le_bytes());
    }

    // 1. Encode with legacy `lpcodec = 0.5.0` (`b"LPCodec1"`):
    let mut v1_cfg = lpcodec_v1::EncodeConfig::default();
    v1_cfg.nodata = lpcodec_v1::NodataValue::FloatNaN;
    let (v1_bytes, _) = lpcodec_v1::encode_array(&raw, lpcodec_v1::Dtype::F32, &shape, &v1_cfg)
        .map_err(|e| e.to_string())?;
    assert_eq!(&v1_bytes[..8], b"LPCodec1");

    // 2. Verify current `lpcodec` rejects raw `b"LPCodec1"` with an actionable migration message:
    let err_msg = lpcodec::decode_array(&v1_bytes, n)
        .expect_err("expected LPCodec1 stream to be rejected")
        .to_string();
    assert!(
        err_msg.contains("LPCodec1 bitstream is retired") && err_msg.contains("0.5.0"),
        "unexpected error message: {err_msg}"
    );

    // 3. Transcode `b"LPCodec1"` -> `b"LPCodecD"` in memory in the same binary:
    let (new_bytes, stats) = transcode_v1_chunk(
        &v1_bytes,
        n,
        lpcodec::EncodeConfig::with_effort(lpcodec::Effort::Default),
        false,
    )?;
    assert_eq!(&new_bytes[..8], &lpcodec::MAGIC);
    let restored = lpcodec::decode_array(&new_bytes, n).map_err(|e| e.to_string())?;
    assert_eq!(restored.data, raw);

    println!(
        "Demo OK: transcoded LPCodec1 ({} B) -> {} ({} B, {} tile(s)) with bit-exact round-trip.",
        v1_bytes.len(),
        String::from_utf8_lossy(&lpcodec::MAGIC),
        new_bytes.len(),
        stats.num_subchunks
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() == 1 && args[0] == "--demo" {
        return match run_demo() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        };
    }
    if args.len() != 2 {
        eprintln!(
            "Usage:\n  transcode_v1_to_dev --demo\n  transcode_v1_to_dev <INPUT_V1.lpc> <OUTPUT_NEW.lpc>"
        );
        return ExitCode::from(2);
    }
    let v1_bytes = match fs::read(&args[0]) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("failed to read {}: {e}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    match transcode_v1_chunk(
        &v1_bytes,
        usize::MAX / 8,
        lpcodec::EncodeConfig::with_effort(lpcodec::Effort::Default),
        false,
    ) {
        Ok((out_bytes, _)) => {
            if let Err(e) = fs::write(&args[1], &out_bytes) {
                eprintln!("failed to write {}: {e}", args[1]);
                return ExitCode::FAILURE;
            }
            println!(
                "Transcoded {} ({} B) -> {} ({} B)",
                args[0],
                v1_bytes.len(),
                args[1],
                out_bytes.len()
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
