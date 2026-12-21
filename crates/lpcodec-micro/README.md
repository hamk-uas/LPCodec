# `lpcodec-micro` — ESP32-C6 (`RV32IMAC`) & Sensor-Node `"LPCodecD"` Encoder

`lpcodec-micro` is a `#![no_std]`, `#![forbid(unsafe_code)]`, zero-heap, **integer-only** encoder (with a companion single-header C99 implementation in [`include/lpcodec_micro.h`](include/lpcodec_micro.h) for ESP-IDF / Arduino) that emits **100% standard `"LPCodecD"` Revision-0 sub-chunks and chunks** across arbitrary `1`–`64`-bit integer sensors (`IntBits(1..=63)`, `UintBits(1..=63)`, `I8`–`U64`, e.g., 6-bit, 10-bit, 12-bit, 14-bit, and 24-bit analog-to-digital converters) as well as `F16`/`BF16`/`F32`/`F64`.

> **Development Format Notice (`"LPCodecD"`):** On the `lpcodec2` branch, bitstreams carry the 8-byte development magic `b"LPCodecD"`. For an evaluation-only `LPCodec1` implementation, see commit [`7d9fe95fb8fd2be2cdaf255e55f33503fce1348f`](https://github.com/OlliNiemitalo/LPCodec/commit/7d9fe95fb8fd2be2cdaf255e55f33503fce1348f).

## Target Hardware & Properties

- **Designed for 32-bit RISC-V microcontrollers without floating-point hardware** (such as **Espressif ESP32-C6**, `riscv32imac-unknown-none-elf`, including its 20 MHz low-power RISC-V core with 16 KB SRAM):
  - **Zero floating-point operations** (`0` software-float symbols in `.text`).
  - **Zero 64-bit or 128-bit software division helpers** (`0` `__divdi3` / `__udivdi3` calls).
  - **Zero heap allocation**: uses `< 256 bytes` of stack above the caller's working slice.
  - **Arbitrary `1`–`64`-bit sensor bit depths**: native LSB-packed `IntBits(W)` / `UintBits(W)` (`W = 1..=63`) and 8/16/32/64-bit standard integers, with automatic `SC_MODE_RAW` / `CHUNK_MODE_RAW` expansion bounds.
- **Zero-Transcode Cloud Zarr v3 Ingestion**:
  - Each compressed radio packet emitted by `encode_subchunk` is already a canonical byte-aligned `"LPCodecD"` sub-chunk.
  - An edge gateway or cloud ingester calls `mux_subchunks_to_chunk` (or `lpcodec::mux_subchunk_frames`) to prepend the `"LPCodecD"` chunk header and `u8`/`u16`/`u24`/`u32` byte-length directory to $K$ packets **without decompressing or re-encoding**, producing a random-access Zarr v3 chunk verified by `lpcodec::decode_array` / `lpcodec::decode_array_rev0`.

## Lossy Mode (`int_step`) & Gateway Re-Encoding

- `lpcodec-micro` supports odd-step uniform integer quantization (`MicroConfig::int_step = 2 * max_err + 1`, guaranteeing `|x_hat - x| <= max_err`) while keeping the `RV32IMAC` binary in `~4.9–12.7 KiB`.
- **Avoiding incremental gateway error:**
  - **Zero-transcode muxing (`mux_subchunks_to_chunk` / `lpcodec::mux_subchunk_frames`):** `0` incremental error, `0` transcode CPU.
  - **Re-chunking into larger 3D/4D Zarr sub-chunks (`lpcodec::reencode_preserving_dither`):** Automatically preserves undithered MCU levels (`DitherMode::None`) and merges sub-chunks freely with **`0` incremental error**.

