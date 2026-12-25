# LPCodec2 Optimization Research & Implementation Plan

This document tracks the systematic, measurement-driven optimization of the formally verified `"LPCodec2"` Revision-0 production core (`crates/lpcodec`), prioritizing **peak memory reduction**, **pass fusion / in-place processing**, **tile-boundary strided gather/scatter**, and **verified throughput** without altering the frozen `"LPCodec2"` wire format (`b"LPCodec2"`), compression ratios, or `0 unsafe` / `0 assume` / `0 admit` Verus proof guarantees.

---

## Ground Rules & Invariants

1. **Frozen wire format & bit-exact determinism:** Every optimization must preserve bit-for-bit identical output across `1`-thread and multi-thread runs (`1T == MT`) and exact compatibility with `"LPCodec2"` Revision-0 bitstreams.
2. **Proof-gated changes (`0 unsafe`, `0 external_body` in decoder):** Any edit inside `crates/lpcodec` must pass `cargo verus verify` (via `scripts/verify_verus_report.py`) and `cargo test --workspace --locked`. Do not add `unsafe` SIMD intrinsics to the verified decoder unless profiling proves auto-vectorization leaves major performance on the table *and* the TCB tradeoff is explicitly accepted.
3. **Measure before and after every stage:** Use Valgrind/Callgrind (`Ir`, per-function breakdown), `/usr/bin/time -v` / Valgrind Massif (peak RSS & heap allocations), `objdump -d --demangle` (SIMD auto-vectorization check), and wall-clock `MB/s` (`1T` and `MT`) on an idle machine.

---

## Stage 0 — Baseline Profiling & Assembly Audit (Research)

**Objective:** Measure the exact CPU cycle/instruction split and peak memory footprint of the current verified `crates/lpcodec` core before changing any code.

- **0.1 Callgrind instruction breakdown (`--mode profile` and `--mode profile-lossy`):**
  - Target representative subset: `sentinel2_l2a_4d`, `noaa_oisst_3d`, `wb2_ifs_ens_5d` (`1` thread).
  - Record total `Ir` and `%` breakdown across:
    - `Threefry` dither generation (`dither_u64_x16`, `dither_u64_strided_x8`, `fill_subchunk_global_r64_perm_rev0`)
    - Prediction (`DitherWavefront`, `apply_ar2_rev0_*`, `peel_rev0_undiff_*`)
    - Quantization, reconstruction, and output assembly (`assemble_lossy_output_rev0`, `float_inverse_seq_rev0_exec`, `invert_int_gcd_scale_rev0`)
    - Entropy coding (`BitReader`/`BitWriter`, `subexp`, `PIPE`)
    - Axis permutation & scatter (`permute_tile_u64_rev0`, `unpermute_tile_u64_rev0`, `pack_u64_to_le_bytes`, `scatter_subchunk_raw`)
    - Lossy post-hoc translation validation (`check_cand_common`, `decode_array_with_threads`, `dither_witness_block_hint`)
- **0.2 Peak memory & allocation audit:**
  - Measure peak RSS and heap bytes (`valgrind --tool=massif` / `/usr/bin/time -v`) for lossless encode, lossless decode, lossy encode, and lossy decode (both `1T` and `MT`).
- **0.3 Assembly audit (`objdump -d --demangle`):**
  - Verify whether LLVM already auto-vectorizes `dither_u64_x16`, `dither_u64_strided_x8`, and `DitherWavefront` row loops on the host architecture (`x86_64` SSE2/AVX2).

---

## Stage 1 — Zero-Risk In-Place Processing (Per-Tile Memory & Pass Reduction)

**Objective:** Eliminate redundant `128 KiB` (`16K × 8 B`) per-tile `Vec<u64>` / `Vec<i64>` allocations with minimal Verus proof diffs and zero algorithmic changes.

- **1.1 In-place `invert_int_gcd_scale_rev0` (`rev0_lp_cascade.rs`):**
  - Mutate `recon_vals: &mut Vec<i64>` in place instead of allocating a new `Vec<i64>` (`-128 KiB/tile`).
- **1.2 In-place `assemble_lossless_float_out_exec` (`rev0_subchunk.rs`):**
  - Mutate `fg_raw: &mut Vec<u64>` in place, with a zero-work fast path when `!has_nodata && !has_any_cat && bg_raw.is_none()` (`-128 KiB/tile` + removes 1 full pass on dense float tiles).
- **1.3 In-place `assemble_lossy_output_rev0` (`rev0_subchunk.rs`):**
  - Mutate `fg_recon_raw: &mut Vec<u64>` in place, with a zero-work fast path when no `nodata`/`bg`/`pt`/`cat`/`valid_range` overrides apply (`-128 KiB/tile` + removes 1 full pass on dense lossy tiles).
- **1.4 Reuse `r64_perm: Vec<u64>` in place for `fg_recon_raw` (`rev0_subchunk.rs`):**
  - Across `FloatAbsUniform`, `IntUniform`, `ExactSlices*`, `SmoothKnot*`, and `FloatShotCompand`, overwrite `r64_perm[i]` in place with the reconstructed foreground `u64` instead of allocating a separate `fg_recon_raw: Vec<u64>` (`-128 KiB/tile`).
- **1.5 Remove redundant `nodata_valid` → `cont_valid` clone (`rev0_subchunk.rs`):**
  - Avoid cloning `nodata_valid: Vec<bool>` in `decode_lossless_lp_subchunk_rev0` when `cat_overlay_opt.is_none()`.

**Expected impact:** Cuts live per-tile heap footprint on lossy decode by `256 KiB/tile` (`~4.5 MiB` across 18 threads) and removes 1–2 memory passes on dense tiles.

---

## Stage 2 — Lossy Decode Pass Fusion (L1/L2-Resident Tiles)

**Objective:** Collapse the remaining per-tile lossy decode buffers (`r64_perm`, `d_vec`, `u_q8_perm`, `q_perm`) and passes so each 16K tile stays inside L1/L2 cache.

- **2.1 Eliminate `u_q8_perm: Vec<i64>` (`-128 KiB/tile`):**
  - Compute `u_q8` on-the-fly from `r64_perm[i]` (`FloatAbsUniform`) or `d_vec[i]` (`IntUniform` via `step_inv40` `mulhi`) inside `decode_q_adaptive_rev0` / `DitherWavefront` (or narrow to `Vec<i16>` if needed as an intermediate step).
- **2.2 Row-fused `Threefry` + `DitherWavefront` + reconstruction:**
  - Generate `r64` one row at a time into a small stack/L1 buffer, advance `DitherWavefront` for that row, and immediately write reconstructed foreground `u64`s (eliminating tile-wide `r64_perm`, `d_vec`, and `q_perm` buffers).
- **2.3 Strided `SmoothKnot` evaluation (`eval_subchunk_knot_levels_perm_rev0`):**
  - Evaluate knot levels directly in permuted order into `Vec<u8>`, removing both `128 KiB` `Vec<u64>` intermediates (`256 KiB` → `16 KiB`).

**Expected impact:** Reduces per-tile lossy decode working set from `~800 KiB` to `~32–128 KiB` per worker thread.

---

## Stage 3 — Chunk-Level Peak Memory Reduction (Lossy Encode & Parallel Decode)

**Objective:** Eliminate `2×` chunk-size peak memory spikes in both lossy encoding and parallel decoding.

- **3.1 Strip-mined per-tile lossy translation validation (`rev0_encode.rs`):**
  - Replace full-chunk `decode_array_with_threads` (`dec.data: 1× data.len()` + up to `16 MiB` of `packed_tiles`) + separate `dither_witness_block_hint` pass with a single `par::run` over tiles that decodes each tile and validates error bounds + dither witnesses directly against `data`.
  - **Savings:** Removes `1× data.len()` peak allocation, removes serial scatter, and fuses decode + validation into one L2-hot per-tile pass.
- **3.2 Lower/replace `packed_tiles` in parallel decode (`decoder.rs`):**
  - Benchmark reducing `MAX_PAR_DECODE_BATCH_BYTES` from `16 MiB` to `2–4 MiB`.
  - Prototype safe-Rust (`0 unsafe`) parallel direct-to-`out` scatter by splitting `&mut out` along contiguous outermost tile slabs (`split_at_mut`), dropping decode peak memory from `2×` to `~1×` chunk size and parallelizing scatter.
- **3.3 Per-worker reusable scratch buffers (`par.rs`):**
  - Add `par::run_with_scratch` (zero `unsafe`, same TCB contract) so each worker thread reuses tile scratch buffers across tiles instead of calling `malloc`/`free` per tile.

---

## Stage 4 — Tile-Boundary Strided Gather & Fused Unpermute-Pack

**Objective:** Eliminate axis-reordering copies (`128 KiB/tile`) when `dim_order` (`perm`) is non-identity without sacrificing unit-stride inner-axis prediction.

- **4.1 Strided gather in lossless encode (`rev0_lossless_enc.rs`):**
  - Gather directly from `data` into `raw_perm` using permuted full strides (`full_strides[perm[d]]`), eliminating `raw_orig` → `permute_tile_u64_rev0` (`-128 KiB/tile` + 1 pass).
- **4.2 Fused `unpermute + pack_u64_to_le_bytes` on decode (`rev0_subchunk.rs` / `decoder.rs`):**
  - Fuse `unpermute_tile_u64_rev0` and `pack_u64_to_le_bytes` into one pass directly into `packed: Vec<u8>` (preserving `memcpy`-vectorizable row scatter into `out` and avoiding TLB thrashing on large non-contiguous strides).

---

## Stage 5 — Targeted Microarchitecture & Encoder Heuristics (Profile-Gated)

Only pursue items justified by Stage 0–4 profiling results:

- **5.1 Constructive verified lossy chunk encoder:** Mirror `rev0_lossless_enc.rs` for lossy modes if translation validation remains the dominant lossy encode cost after Stage 3.1.
- **5.2 Safe-Rust multi-row predictor & entropy short-code LUT:** If `DitherWavefront` / `apply_ar2_rev0` or `subexp` dominates post-fusion decode `Ir`, test 4-row safe-Rust array kernels and a verified small short-code peek table (`0 unsafe`).
- **5.3 Encoder search early-rejection & neighbor-tile hint reuse (`rev0_enc_engine.rs`):** Experiment on untrusted encoder heuristics (noting that any change altering compressed bytes requires the full benchmark/appendix refresh checklist).
- **5.4 PGO for release builds:** Benchmark profile-guided optimization on `lpcodec-cli` / `lpcodec-py` wheels.

---

## Progress Log

| Stage | Status | Notes / Measurements |
| --- | --- | --- |
| Stage 0 — Baseline Profiling & Asm Audit | Done | **Lossless (`24.88B Ir`):** `18.1 enc / 147.2 dec MB/s` (`110.4 MB` RSS 1T); `128.4 enc / 847.8 dec MB/s` (`145.6 MB` RSS MT). `__memcpy` (`2.99%`) + `__memset` (`2.58%`) = `5.57%`. **Lossy (`87.76B Ir`):** `5.1 enc / 45.4 dec MB/s` (`168.8 MB` RSS 1T); `34.2 enc / 333.1 dec MB/s` (`191.6 MB` RSS MT). Top decode/validation hotspots: `decode_lossy_exact_slices_int_fg_ext_exec` (`2.38%`), `dither_witness_block_outside` (`2.22%`), `encode_array_hetero_rev0::{closure#1}` (`2.19%`), `DitherWavefront::eval_outer_row_exec` (`1.83%`), `decode_dither_cond_rev0` (`1.79%`), `fill_subchunk_global_r64_perm_rev0` (`1.54%`), `decode_lossy_lp_subchunk_ext_rev0` (`1.40%`), `DitherStream16::get` (`1.07%`); `__memset` (`2.24%`) + `__memcpy` (`1.97%`) = `4.21%`. **Asm (`objdump`):** `dither_u64_x16` / `dither_u64_strided_x8` compile to scalar code with stack spills on default `x86-64`. |
| Stage 1 — Zero-Risk In-Place Processing | Done (1.1–1.4) | Converted [invert_int_gcd_scale_rev0](../crates/lpcodec/src/rev0_lp_cascade.rs), `assemble_lossless_float_out_exec`, `assemble_lossy_output_rev0`, and all 8 lossy foreground decoders (`r64_perm -> fg_recon_raw`) to in-place `Vec` reuse (`-256 KiB/tile` on lossy decode, `-128 KiB/tile` on lossless float/GCD tiles). Verified with `cargo verus focus` (`0 errors`) and `cargo test --workspace --locked` (all tests green). Peak RSS barely moved (`168.8 -> 168.6 MB` 1T lossy) because chunk-level buffers (`dec.data` in lossy translation validation + `packed_tiles`) dominate peak RSS — confirming **Stage 3.1** and **Stage 2** as the highest-impact next steps. |
| Stage 2 — Lossy Decode Pass Fusion | Done (2.1, 2.3, lazy masks, in-place non-PIPE) | **Lazy `Rev0LossyMasks` + dense-tile `assemble_lossy_output_rev0` fast path (Done):** Made `nodata_valid`, `cat_overlay` (`256 KiB`!), `fg_non_bg`, and `outlier_mask` optional `Option<Vec<...>>` (`320 KiB -> 16 KiB` per dense tile) and added a branchless dense-tile fast path in `assemble_lossy_output_rev0` (`1T` lossy decode `45.4 -> 50.2 MB/s`, `+10.6%`; `sentinel2_l2a_4d` `+20.0%`). **In-place non-PIPE dither reconstruction (Done):** Converted `reconstruct_dither_nonpipe_uniform_row_exec` and `reconstruct_dither_nonpipe_rev0_exec` (`rev0_dither_cond.rs`) to mutate `res_vec: Vec<i64>` in place (`-128 KiB/tile` allocation + `-128 KiB` `__memset`). **Stage 2.1 `u_q8_perm: Vec<i16>` (Done):** Narrowed `u_q8_perm` from `Vec<i64>` (`128 KiB`) to `Vec<i16>` (`32 KiB`, L1-resident) across all 7 lossy foreground decoders (`rev0_subchunk.rs`) and all 7 dither-conditioned decoders (`rev0_dither_cond.rs`), proving exact `[-128, +128]` bounds (`576 verified, 0 errors`). **Stage 2.3 `SmoothKnot` `Vec<u8>` (Done):** Generalized `permute_u64_checked` to `permute_copy_checked<T: Copy>` + zero-alloc identity-perm `permute_u8_owned_checked` (`order.rs`), and evaluated `eval_orig_knot_levels_loop_exec` directly into `Vec<u8>` (`272 KiB -> 16-32 KiB/tile`). |
| Stage 3 — Chunk-Level Peak Memory Reduction | Done (3.1 + encoder fixes) | **Encoder peak-heap fixes (Done, 100% bit-identical):** (1) Removed unused `raw_payload_bytes + 32` `BitWriter` pre-allocation in `encode_one_subchunk_inner`, fixed `write_chunk_header_and_knot` header capacity (`32 -> 128`), and freed `encoded_tiles` payloads before the lossless fallback check (`28.62 -> 25.46 MB` Massif peak on `8.39 MB` `wb2_ifs_ens_5d`). (2) Added exact early-abort byte budget (`encode_array_inner_budgeted`) to the recursive lossless fallback check — dropping `wb2_ifs_ens_5d` Massif peak heap to `21.93 MB` (`-23.4%`) and lifting lossy encode from `5.1 -> 6.0 MB/s` (`+17.6%` 1T, `+24.3%` on `wb2_ifs_ens_5d`) and `34.2 -> 37.8 MB/s` (`+10.5%` MT). (3) **Stage 3.1 Strip-mined per-tile lossy translation validation (Done, all 5 modes):** Added `compute_tile_row_starts_verified` (`tile_proof.rs`), `dither_witness_tile_outside` (`rev0_enc_engine.rs`), and concrete `LossyTileCheck` + `validate_cand_tiles_strip_mined` (`rev0_encode.rs`, `193 verified, 0 errors`), replacing `dither_witness_block_hint` with `dither_witness_tile_hint` (zero net TCB change). Eliminated the full-chunk `dec.data` (`1× data.len()`) and `packed_tiles` allocations during lossy encode: `wb2_ifs_ens_5d` Massif peak heap dropped from **`28.62 -> 19.80 MB` (`-30.8%`)**, with **encode itself peaking at `~11.5 MB` (`1.37×` input size vs `3.41×`, a `2.5×` reduction)**; 3-dataset MT lossy peak RSS dropped **`191.6 -> 177.9 MB` (`-13.7 MB`)**; total lossy Callgrind instructions dropped **`87.76B -> 76.99B Ir` (`-12.3%`)**. (4) **Tested & reverted** `MAX_PAR_DECODE_BATCH_BYTES = 4 MiB`: saved `11–14 MB` MT RSS but hurt `8 MiB` MT decode by `~20%` due to double `std::thread::scope` spawns; reverted to `16 MiB`. |
| Stage 4 — Strided Gather & Fused Unpermute-Pack | Done (4.2) | **Stage 4.2 Fused `unpermute + pack_u64_to_le_bytes` on decode (Done):** Added `unpermute_and_pack_u64_checked` (`order.rs`, using `write_contiguous_row` when `inner_stride == 1` and dtype-hoisted `write_strided_row_le` when `inner_stride > 1`) + `decode_one_subchunk_packed_rev0` / `decode_dir_tile_packed_rev0` (`rev0_subchunk.rs`) + `decode_dir_tile_packed_fast_exec` (`decoder.rs`) across serial 1T, single-batch MT, and multi-batch MT decode (`-128 KiB/tile` allocation & `__memset` on all non-identity `dim_order` tiles). Final speeds: `sentinel2_l2a_4d` MT lossy decode **`411.7 MB/s`** (`+15.8%`), `wb2_ifs_ens_5d` MT lossy decode **`363.8 MB/s`** (`+8.4%`) / encode **`59.5 MB/s`** (`+25.3%`), `noaa_oisst_3d` MT lossy decode **`341.4 MB/s`** (`+7.9%`). (Stage 4.1 deferred: `choose_lossless_tile_hint` expects `raw_orig` in original order.) |
| Stage 5 — Profile-Gated Follow-ups | Optional / Deferred | Ready for full crate `cargo verus verify`, badge/benchmark/paper refresh, and merge to `main` whenever requested. |
