# `LPCodec2` Throughput Architecture: Unavoidable Costs vs. Ground-Up Rewrite Plan

This document analyzes the compression and decompression speed differences between **`LPCodec1` (`v0.5.0`)** and **`LPCodec2` (`v2.0.2`)**, separates the **small mathematical costs that are genuinely inherent** to the frozen `"LPCodec2"` (`b"LPCodec2"` Revision-0) wire format from the **large engineering overheads that are completely removable**, and lays out a **clean, ground-up, multi-phase architectural rewrite** of [crates/lpcodec](../crates/lpcodec) that preserves:

- **100% wire compatibility** with frozen `"LPCodec2"` Revision-0 ([format_spec.md](./format_spec.md))—and, by default, **byte-identical compressed output** across `Effort::{Fast, Default, Best}` and `1T == MT`;
- **100% deductive Verus verification** ([verification.md](./verification.md)) with zero `unsafe`, `assume`, or `admit`, `spec_decode_array` / `spec_decode_array_rev0` as sole format authority (`Ok <=> Some`), all 19 end-to-end sentinels in [theorem_audit.rs](../crates/lpcodec/src/theorem_audit.rs), and empty preconditions (`requires: true`) on all 143 public entry points.

---

## 1. Baseline Throughput Context (`v0.5.0` vs. `v2.0.2`)

On the reference workstation (`Intel Core Ultra 5 125H`, 18 logical CPUs, portable `x86-64` release build; see [dev_speed_pareto.json](./experiments/dev_speed_pareto.json)):

| Workload & Mode | Version | `1T` Encode (`MB/s`) | `1T` Decode (`MB/s`) | `MT` Encode (`MB/s`) | `MT` Decode (`MB/s`) | Primary Structural Difference Today |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Lossless (`Default`)** | `v0.5.0` *(36-array scalar)* | `40.2` | `179.3` | `225.7` | `1004.9` | Direct verified 1-pass sub-chunk encode; Subexp-only entropy |
| **Lossless (`Default`)** | `v2.0.2` *(77-array corpus)* | `22.5` | `159.2` | `113.4` | `883.5` | Full-chunk post-encode decode + `memcmp`; uncached sample tiles; serial order search |
| **Lossless (`Fast`)** | `v2.0.2` *(77-array corpus)* | `29.1` | `164.4` | `164.0` | `897.5` | Same post-encode full-chunk decode overhead (~15–18% of `1T` encode time) |
| **Lossy `±0.25σ` Undithered (`Fast` / `Default`)** | `v2.0.2` *(77-array corpus)* | `12.3` / `7.4` | `89.3` / `66.0` | `73.3` / `44.5` | `579.6` / `443.4` | Multi-stage `n × m` buffer (`512 KiB`/tile) + per-sample N-D coordinate stepping + post-encode decode |
| **Lossy `±0.25σ` Dithered (`Fast` / `Default`)** | `v2.0.2` *(77-array corpus)* | `10.2` / `6.8` | `45.2` / `52.9` | `63.3` / `41.8` | `318.7` / `364.5` | Above + >`1.1 MiB`/tile heap buffers + per-element scalar `Threefry` witness inversion on encode |

The central finding of the code audit is that **nearly all of the throughput gap between `v0.5.0` and `v2.0.2` comes from how `v2.0.2` was staged for initial formal verification—not from the `"LPCodec2"` wire format itself**. Specifically, [crates/lpcodec](../crates/lpcodec) (`154,868` lines) currently embeds a `32,260`-line unverified copy of the prototype encoder ([rev0_enc_engine.rs](../crates/lpcodec/src/rev0_enc_engine.rs)) and proves encoder correctness by **re-decoding the entire compressed chunk from scratch and inverting per-element dither witnesses**, while the verified lossy sub-chunk decoder ([rev0_subchunk.rs](../crates/lpcodec/src/rev0_subchunk.rs), [rev0_dither_cond.rs](../crates/lpcodec/src/rev0_dither_cond.rs)) materializes seven full-tile heap vectors per `16,384`-element tile because recursive functional specs were easiest to prove over whole `Seq<T>` buffers.

---

## 2. Classification: Genuinely Unavoidable vs. Addressable by Ground-Up Redesign

### 2.1 Genuinely Unavoidable Differences in `"LPCodec2"` (Fundamental Algorithmic Floors)

Only **three** costs are intrinsic to the frozen `"LPCodec2"` Revision-0 format, and each applies **only when a specific v2 capability is active**:

1. **Causal sample-by-sample feedback on closed-loop dither-conditioned lossy tiles (`PIPE` / `dither_cond`):**
   - *Plain-language reason:* In `LPCodec1` (`v0.5.0`), subtractive dithering rounded every sample first and predicted from noisy rounded integers (*open-loop* coding), which wasted bits at coarse error tolerances (`±0.5σ` to `±1.0σ` and ~`1 bit/value`) because neighbor prediction amplified dither noise and ignored how close `prediction + dither` landed to a rounding boundary. In `"LPCodec2"`, **closed-loop dither-conditioned prediction** subtracts known past dither offsets before predicting the next sample in fixed-point `Q8` arithmetic (integers implicitly divided by $`2^8 = 256`$), measures the distance $`d_b`$ from `prediction + dither` to the nearest rounding boundary, uses $`d_b`$ to select one of three probability-band substreams (*probability-interval partitioning entropy*, or `PIPE`, with zero-run coding), reconstructs the quantized integer $`q_i = \hat{q}_i + r_i`$, and updates the predictor state **before** sample $`i + 1`$ can be predicted.
   - *What is genuinely unavoidable:* Along the innermost axis of a dither-conditioned lossy tile whose innermost predictor weight is non-zero, sample $`i + 1`$ depends on sample $`i`$'s decoded residual $`r_i`$. Therefore, horizontal intra-row vectorization (*single instruction, multiple data*, or `SIMD`) across adjacent samples of a single row is mathematically impossible on those tiles.
   - *What is NOT unavoidable:* Multi-core tile parallelism (`par::run`), row-level outer-axis precomputation, keeping innermost predictor state in CPU registers instead of a `512 KiB` `stages[n * m]` array, and lossless / constant / palette / raw tiles (which never enter this path).

2. **Non-unit-stride `Threefry-4x32-12` counter setup when axis permutation moves the innermost chunk axis:**
   - *Plain-language reason:* `LPCodec1` generated random dither offsets from tile-local indices `0..n`, which inserted a 36-byte header per tile and broke zero-additional-error re-tiling whenever tile shapes or axis orders changed. `"LPCodec2"` stores one 128-bit `chunk_key` in the chunk header and indexes the counter-based `Threefry-4x32-12` random generator by each element's **chunk-global flat raster index** $`I_{\text{global}}`$.
   - *What is genuinely unavoidable:* When an encoder permutes axes so the chunk's contiguous innermost axis is **not** the tile's innermost axis (`perm[ndim - 1] != ndim - 1`), adjacent elements in the permuted tile lie `stride > 1` apart in chunk-global memory and cannot share consecutive `(even, odd)` outputs of a single `Threefry` block.
   - *What is NOT unavoidable:* On every chunk where `perm` keeps the innermost axis last (the common case for 1D, 2D, and spatial-trailing 3D/4D arrays), rows remain unit-stride in $`I_{\text{global}}`$ and run at full 16-output `SIMD` speed (`dither_u64_x16`) in a tiny stack buffer—needing **zero** heap allocations or whole-tile transposes. Even when `perm` moves the innermost axis, generating dither directly in permuted order eliminates the second `128 KiB` buffer and transpose pass, or `8`-lane strided `Threefry` (`dither_u64_strided_x8`) can vectorize across 8 strided counters at once.

3. **Slightly wider per-tile feature evaluation when richer v2 coding modes are active:**
   - *Plain-language reason:* `"LPCodec2"` adds escape-bounded Golomb–Rice coding (`Rice(k)+Esc16`) alongside Howard–Vitter subexponential coding (`Subexp(k)`), cross-band reference scaling (`ChannelRef`), exponential moving average (`EMA`) innovation feedback, $`C^0`$ continuous `SmoothKnot` step maps, read-plus-shot-noise companding (`FloatShotCompand`), and unified categorical dictionaries (`ChunkCategoricalDict`).
   - *What is genuinely unavoidable:* Accumulating the 128-bin `(bit_depth, 3-bit_mantissa)` dual histogram (`DualEntropyHist`) instead of a 65-bin bit-depth histogram and pricing `PIPE` / `EMA` candidates on lossy tiles adds a modest ~`5%–12%` arithmetic floor relative to a `Subexp`-only codec—while delivering the compression gains documented across the 77-array corpus.

---

### 2.2 Completely Addressable Differences (Removable via Ground-Up Architectural Redesign)

Every other speed difference identified between `v0.5.0` and `v2.0.2` is an artifact of the current implementation and proof layout, **not** the format:

| # | Current `v2.0.2` Bottleneck | Where It Lives Today | Why It Exists Today | Ground-Up Architectural Replacement | Expected Gain |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **A1** | **Full-chunk translation validation on every encode** (`encode + full decode + alloc + scan`) | [rev0_encode.rs](../crates/lpcodec/src/rev0_encode.rs), [rev0_enc_engine.rs](../crates/lpcodec/src/rev0_enc_engine.rs) | Allowed shipping verified `"LPCodec2"` without porting `32K` lines of `lpcodec-lab` encoder code into `verus!` | **Oracle-parameter + constructively verified Revision-0 sub-chunk writer**: untrusted `f64` oracle proposes sanitized integer parameters; verified single-pass sub-chunk writer emits bits and proves `spec_decode_one_subchunk_rev0` directly | **+20% to +45% encode `MB/s`**; deletes `32,260`-line `rev0_enc_engine.rs` |
| **A2** | **Scalar per-element `Threefry` + `div`/`mod` + quantization search in lossy validation** | `dither_witness_for_elem_outside` in [rev0_enc_engine.rs](../crates/lpcodec/src/rev0_enc_engine.rs) | Post-hoc checker only sees `(raw, recon, global_idx)` and re-derives `(r64, coord, step, q)` one element at a time | Eliminated completely by **A1** (verified quantizer computes `dither_u64_x16` **once** during forward quantization and proves the error/dither witness inline) | **+35% to +70% dithered lossy encode `MB/s`** |
| **A3** | **>1.1 MiB per-tile heap traffic in dithered lossy decode** (`r64_orig`, `r64_perm`, `u_q8_perm`, `q_vals`, `stages[n*m]`, `perm_raw`, `out_orig`) | [rev0_subchunk.rs](../crates/lpcodec/src/rev0_subchunk.rs), [rev0_dither_cond.rs](../crates/lpcodec/src/rev0_dither_cond.rs) | Functional `Seq`-based Verus specs were mirrored 1-to-1 as separate `Vec` allocations | **Thread-local `DecodeWorkspace` + rolling wavefront delay lines (`O(sum of strides)`) + fused `r64 -> u_q8 -> PIPE/recon -> chunk scatter`** | **+50% to +100% lossy decode `MB/s`** (fits inside L1d/L2 cache; zero per-tile `malloc`/`free`) |
| **A4** | **Dynamic `0..m` axis dispatch & coordinate increment per sample in `PIPE` / `non-PIPE` loops** | `eval_dither_stage_preds_exec` & `advance_dither_coord_exec` in [rev0_dither_cond.rs](../crates/lpcodec/src/rev0_dither_cond.rs) | Flat `idx = 0..n` loop matched flat recursive `decode_dither_pipe_loop_spec` | **Row-structured kernel (`outer_rows × row_len`)** with scalar-register innermost `(s_m1, s_m2)` state and specialized `Uniform + all_valid` fast paths | **+25% to +45% lossy encode & decode `MB/s`** |
| **A5** | **Discarded sample tiles & single-threaded axis-order search** | `select_order_greedy_forward` in [rev0_enc_engine.rs](../crates/lpcodec/src/rev0_enc_engine.rs) | `v0.5.0`'s `select_plan_and_cached_tiles_lossless` and `eval_plans_bytes_batch` were not carried into `lpcodec-lab` | **Parallel `(plan, sample_tile)` evaluation via `par::run` + winning-plan sample-tile byte cache** reused during chunk assembly | **+15% to +40% `Default`/`Best` encode `MB/s`** (up to `2×` on 1–8 tile chunks) |
| **A6** | **Single-candidate memory passes during `AR(2)` / `Delta` fitting** | `score_ar2_forward_layer_fused` in [rev0_enc_engine.rs](../crates/lpcodec/src/rev0_enc_engine.rs) | Each `(c1, c2)` candidate re-reads `layer.vals` & `layer.valid` from memory | **Multi-candidate 8-wide `i32` / 4-wide `i64` fused scorer** accumulating `K <= 4` stack `DualEntropyHist` (`[u32; 128]`) histograms in one pass | **+15% to +25% lossless & undithered encode `MB/s`** |
| **A7** | **Per-symbol `BitReader` / `BitWriter` call & branch overhead on dense residuals** | [layer_entropy.rs](../crates/lpcodec/src/layer_entropy.rs), [subexp.rs](../crates/lpcodec/src/subexp.rs) | Each symbol checks `ensure_refill_min` and unpacks `Result<i64, LpcodecError>` | **Verified 4-symbol register-buffered block kernel** when `bits_remaining >= 256` and `k <= 12`, with exact scalar fallback on escapes/tails | **+15% to +25% lossless & lossy decode `MB/s`** |
| **A8** | **Chunk-wide `flat_raw: Vec<u64>` intermediate in `decode_array_rev0`** | [rev0_decoder.rs](../crates/lpcodec/src/rev0_decoder.rs), [decoder.rs](../crates/lpcodec/src/decoder.rs) | Two parallel chunk decoders (`decoder.rs` for `Dtype`, `rev0_decoder.rs` for `Rev0Dtype`) | **Single unified verified chunk decoder** scattering byte-multiple types (`8..=64`-bit) directly into `out: Vec<u8>` and bit-packing narrow `1..=63`-bit types per tile/row | **Eliminates `8 × num_elems` alloc + 2nd full-chunk pass** on packed types; cuts ~`6K` lines of duplicate proof code |

---

## 3. Target Ground-Up Module Architecture for `crates/lpcodec`

Rather than patching the current `154,868`-line hybrid crate (which mixes `v0.5.0` leftovers, `rev0_*` decoders, and the `32,260`-line unverified `rev0_enc_engine.rs` copy), the rewrite reorganizes [crates/lpcodec/src/](../crates/lpcodec/src) into four clean, non-overlapping layers (~`70,000–80,000` lines total, **deleting ~`75,000` lines of duplicate and retired code**):

```text
crates/lpcodec/src/
├── Layer 0: Pure Specifications & Shared Primitives (100% Verus, FPU-free)
│   ├── error.rs, par.rs, bitstream.rs, subexp.rs      (existing + 4-symbol block bit I/O)
│   ├── prim.rs                                        (unified Dtype + Rev0Dtype + bit/byte packing specs)
│   ├── predictor.rs, mask.rs, float_map.rs            (Q4/Q8 predictors, masks, integer float pre-transforms)
│   ├── dither.rs, quant.rs, step_map.rs, categorical.rs (Threefry x16 + strided x8, error specs, SmoothKnot, dicts)
│   └── spec_wire.rs                                   (canonical spec_decode_array_rev0 & spec_decode_array)
│
├── Layer 1: L1-Resident Verified Sub-Chunk & Chunk Decoder (100% Verus, FPU-free)
│   ├── workspace.rs                                   (reusable DecodeWorkspace: rolling delay lines, scratch slices)
│   ├── entropy_block.rs                               (dense 4-symbol Subexp/Rice block reader & writer + proofs)
│   ├── cascade_nd.rs                                  (lossless & undithered row-SIMD forward/inverse cascades)
│   ├── dither_cond_nd.rs                              (row-structured rolling-horizon PIPE & non-PIPE encode/decode)
│   ├── subchunk_dec.rs                                (fused dither -> recon -> unpermute/scatter tile decoder)
│   └── chunk_dec.rs                                   (unified Dtype + Rev0Dtype full, partial, box & cast decoder)
│
├── Layer 2: Untrusted Fast Heuristic Oracles (stateless #[verifier::external_body], SIMD f64/i32)
│   ├── oracle_plan.rs                                 (sub-chunk correlation sizing, parallel order search + tile cache)
│   ├── oracle_lossless.rs                             (float map hint, multi-candidate 8-wide i32 AR(2)/ChannelRef/DualHist)
│   └── oracle_lossy.rs                                (SmoothKnot fit, noisy-y_tilde OLS, EMA, PIPE threshold pricing)
│
└── Layer 3: Constructively Verified Single-Pass Encoders & Sentinels (100% Verus, FPU-free)
    ├── subchunk_enc_lossless.rs                       (sanitizes oracle_lossless -> writes bits -> proves spec_decode == tile)
    ├── subchunk_enc_lossy.rs                          (sanitizes oracle_lossy -> quantizes once via x16 -> proves error + dither)
    ├── chunk_enc.rs                                   (parallel tile encode reusing cached sample tiles + CHUNK_MODE_RAW guard)
    └── theorem_audit.rs                               (all 19 independent end-to-end sentinels, unchanged contracts)
```

### Core Architectural Invariants of the Rewrite

1. **Specifications stay flat and canonical; fast executives refine them via small bridge lemmas:**
   Never complicate `spec_decode_array_rev0` in `spec_wire.rs` with rolling buffers or 4-symbol unrolling! Keep the mathematical wire specification pure, flat, and 1-to-1 with [format_spec.md](./format_spec.md). Prove each optimized executive loop equivalent to the flat specification through a local refinement invariant (for example, `rolling_stage[a][idx % (2 * stride[a])] == flat_stages[idx * m + a]`).
2. **Untrusted oracles return *decisions*, never *unverified bitstreams*:**
   In `v2.0.2`, the hint boundary sits at the top of the whole chunk (`encode_chunk_rev0_outside -> Vec<u8>`), which forced `rev0_encode.rs` to re-decode the entire chunk to trust it. Moving the hint boundary down to **parameter decisions** (`SubchunkLosslessHint`, `SubchunkLossyHint`, `ChunkPlanHint`) lets the verified integer encoder emit each sub-chunk once while proving round-trip and error bounds constructively—just like `v0.5.0`, extended cleanly to `"LPCodec2"` Revision-0.
3. **Zero per-tile heap churn in steady state:**
   Both `par::run` worker threads and single-threaded loops allocate **one** `DecodeWorkspace` / `EncodeWorkspace` per active worker batch (bounded by `MAX_PAR_DECODE_BATCH_BYTES = 16 MiB`), reusing slice capacity across all tiles in the chunk.
4. **Strict `1T == MT` and golden-byte preservation:**
   Every phase up to optional heuristic tuning must produce **bit-for-bit identical output bytes** across `num_threads = 1, 2, 0` and match pinned golden wire fixtures (`lpcodec2_rev0_golden_wire_compatibility`).

---

## 4. Step-by-Step Ground-Up Rewrite Plan

Every phase below is self-contained, leaves the workspace compiling and passing `cargo verus verify` + `cargo test --workspace --locked`, and is gated by Callgrind instruction counts and idle-machine `MB/s` measurements before advancing.

---

### Phase 0 — Reproducible Profiling Harness & Equivalence Baseline

**Goal:** Lock down exact byte-identity, Verus, and Callgrind baselines before writing new modules so every phase is measured against an objective bar.

1. **Record idle-machine speed & Callgrind baselines:**
   - Build profiling binaries with `RUSTFLAGS="-C debuginfo=1" cargo build --release -p lpcodec-bench --target-dir target/prof`.
   - Record baseline instruction counts (`Ir`), L1d/LL cache misses (`--cache-sim=yes`), and top functions via Valgrind/Callgrind on both `--mode profile --threads 1 --only sentinel2_l2a_4d,noaa_oisst_3d,wb2_ifs_ens_5d` (lossless) and `--mode profile-lossy --threads 1 --only sentinel2_l2a_4d,noaa_oisst_3d,wb2_ifs_ens_5d` (lossy dithered + undithered).
   - Pin current `comp_bytes` across all 77 development arrays for `Lossless`, `±0.25σ` (dithered & undithered), `±0.50σ`, `±1.00σ`, and `VQ-Xovr` across `Effort::{Fast, Default, Best}` so Phases 1–4 can assert **zero byte drift** (`0` bytes changed).
2. **Freeze canonical `spec_wire` tests:**
   - Keep all 19 end-to-end sentinels in [theorem_audit.rs](../crates/lpcodec/src/theorem_audit.rs), [verification_harness_audit.rs](../crates/lpcodec/tests/verification_harness_audit.rs), and `lpcodec2_rev0_golden_wire_compatibility` active throughout every step.

---

### Phase 1 — Ground-Up Register-Buffered Multi-Symbol Bitstream & Entropy Engine (`entropy_block.rs`)

**Goal:** Remove per-symbol function-call, refill-check, and `Result` branching overhead from both decompression and compression across lossless LP layers, categorical rank streams, and lossy `PIPE` / non-`PIPE` residuals (**Addresses A7**).

1. **Verified 64-bit lookahead refill & 4-symbol block reader (`BitReader` + `entropy_block.rs`):**
   - Add a verified `BitReader::refill_56(&mut self)` fast path when `self.byte_pos + 8 <= self.data.len()`: performs one unaligned little-endian `u64` load (`u64::from_le_bytes`), shifting by `self.nacc` so `56 <= self.nacc <= 64` holds unconditionally without byte-by-byte loops.
   - Implement `read_subexp_dense_slice_exec` and `read_rice16_dense_slice_exec` over contiguous valid spans (`&mut [i64]`):
     - **Fast interior loop (`byte_pos + 32 <= data.len()` and `k <= 12`):** Keeps `(acc, nacc, byte_pos)` in local stack variables, refills once per 4 symbols (since 4 non-escaped symbols with unary prefix `< 4` and `k <= 12` consume at most `4 * 16 = 64` bits, or 2 symbols per `refill_56` up to `28` bits each), decodes unary run length via `acc.trailing_ones()`, extracts suffixes with shifts/masks, and writes directly into `dst[i..i+2]` / `dst[i..i+4]` without constructing `Result` per element.
     - **Verified fallback:** Whenever `acc.trailing_ones() >= fast_cap` (a rare large residual spike) or within the final 32 bytes of the slice, flush `(acc, nacc, byte_pos)` back to `BitReader` and delegate cleanly to existing verified `read_signed_subexp` / `read_rice_esc`.
   - **Verus proof strategy:** Prove a 2-symbol / 4-symbol step lemma showing that two/four sequential applications of `decode_signed_subexp_spec` (or `decode_rice_esc_spec`) equal the register-unrolled bit expressions `by (bit_vector)` when `u0, u1 < fast_cap`, leaving `decode_layer_residuals_spec` completely unchanged.
2. **Verified batch `BitWriter` encoder (`write_subexp_dense_slice_exec`, `write_rice16_dense_slice_exec`):**
   - Pack pairs of small codewords `(code0, len0)` + `(code1, len1)` (`len0 + len1 <= 64`) in registers before flushing full `u64` words via `extend_from_slice(&word.to_le_bytes())`.
3. **Gate & validation:**
   - Verify `0` errors in `cargo verus verify`; measure Callgrind `Ir` reduction in `layer_entropy` and `PipeBandDecoderRev0::next_residual`.

---

### Phase 2 — Ground-Up L1-Resident Lossy Sub-Chunk & Unified Chunk Decoder (`workspace.rs`, `dither_cond_nd.rs`, `subchunk_dec.rs`, `chunk_dec.rs`)

**Goal:** Eliminate the `>1.1 MiB`/tile heap-allocation storm and dynamic per-sample axis/coordinate overhead in lossy decompression, and unify `Dtype` + `Rev0Dtype` chunk decoding onto direct output scatter (**Addresses A3, A4, A8**).

1. **Reusable thread-local `DecodeWorkspace` (`workspace.rs`):**
   - Define a safe, `verus!`-verified struct holding reusable `Vec` buffers (`r64_buf`, `wavefront_stages`, `res_buf`, `perm_buf`, `mask_buf`) sized once per worker thread to the chunk's maximum sub-chunk size (`sc_elems <= 65,536`).
   - Pass `&mut DecodeWorkspace` through `par::run` worker chunks so decoding a 1,000-tile chunk performs **at most `num_threads` allocations total** instead of `7,000+` allocations/deallocations.
2. **Rolling wavefront predictor state (`O(sum of outer strides)` instead of `O(n * m)`):**
   - Replace `stages: Vec<i64>` of length `n * m` (`512 KiB` on 4D `16K` tiles) in `dither_cond_nd.rs`:
     - **Innermost axis (`a = m - 1`, `stride = 1`):** Maintain `(s_m1, s_m2)` (for `Ar2` or `Ema`) purely in **2 scalar CPU registers** across each row `j = 0..row_len`, resetting at `j = 0`—**zero array loads or stores** for the innermost axis!
     - **Active outer axes (`0 <= a < m - 1` with `preds[a] != Zero` and `eff_shape[a] >= 2`):** Allocate circular ring slices of length `2 * stride[a]` (for `Ar2`) or `1 * stride[a]` (for `Ema`); axes with `preds[a] == Zero` or `eff_shape[a] == 1` allocate **0 bytes** and execute **0 instructions**.
     - On a typical 4D `1 × 4 × 64 × 64` tile, active predictor state drops from **`512 KiB` (`65,536` `i64`s) to `65 KiB` (`8,320` `i64`s)**—and on 2D `128 × 128` tiles, from **`256 KiB` to `2 KiB` (`256` `i64`s)**, fitting completely inside L1d cache!
   - **Verus proof strategy:** Define a pure indexing spec `wavefront_slot_spec(a, idx)` and prove the loop invariant that for every active axis `a` and valid lag `L in {1, 2}`, the circular buffer holds `flat_stages[(idx - L * stride[a]) * m + a]`.
3. **Row-structured `PIPE` & `non-PIPE` kernels (`outer_rows × row_len`):**
   - Replace the flat `idx = 0..n` loop (which runs `advance_dither_coord_exec` and `match preds[a]` on all `m` axes at every sample) with a two-level loop (`for row in 0..outer_rows { ... for j in 0..row_len { ... } }`):
     - Compute outer-axis coordinates and outer-axis ring pointers **once per row** (`outer_rows` times instead of `n` times).
     - Provide dedicated verified fast paths for the overwhelmingly common configuration (`Rev0DitherScale::Uniform` + `all_valid` + `1..=3` active axes), keeping `d0, d1, d2` `PIPE` band state and innermost `(s_m1, s_m2)` in local registers.
4. **Fused chunk-global dither generation + inline reconstruction + direct scatter (`subchunk_dec.rs`, `chunk_dec.rs`):**
   - **Eliminate `r64_orig` + `r64_perm` double buffering:**
     - *Case 1 (`perm` preserves innermost axis: `perm[ndim - 1] == ndim - 1`, covering `Identity` and outer-axis permutations):* Each tile row of length `row_len` is contiguous in chunk-global raster memory (`g_idx, g_idx + 1, ...`). Generate `dither_u64_x16` in a **128-byte stack array `[u64; 16]`** on the fly—**zero `128 KiB` `r64` buffers**!
     - *Case 2 (`perm` moves innermost axis: `perm[ndim - 1] != ndim - 1`):* Add a verified **8-lane strided `Threefry-4x32-12` kernel (`dither_u64_strided_x8`)** that evaluates 8 arbitrary chunk-global counters `[g_base + k * stride]` in parallel `u32x8` SIMD lanes directly into `ws.r64_buf` in permuted order—eliminating both scalar `Threefry` calls and the whole-tile `permute_tile_u64_rev0` copy!
   - **Inline `dc` + final `dtype` reconstruction + direct output scatter:**
     - For `Uniform` scale, fold `scalar_dc` / `dc_slices[c]` and `int_dither_recon` / `float_abs_dither_recon` directly into the `qi` emission pass (or immediately per row while in L1 cache) and scatter straight into the destination chunk byte slice at its unpermuted global coordinates when `!want_wide` and `valid_range.is_none()`.
   - **Unify `decoder.rs` and `rev0_decoder.rs` (`chunk_dec.rs`):**
     - Route all byte-multiple `Rev0Dtype` widths (`8, 16, 24, 32, 40, 48, 56, 64` bits) through direct `Vec<u8>` tile scatter (matching `decoder.rs`), and pack sub-byte/non-byte `1..=63`-bit tiles directly when tile row bit offsets are byte-aligned (with disjoint bit-range scatter or compact tile-local packing otherwise), removing the chunk-wide `8 * num_elems` `flat_raw: Vec<u64>` allocation in `decode_array_rev0`.
5. **Gate & validation:**
   - Verify `0` errors in `cargo verus verify`, confirm `L1d` miss rate and `malloc`/`free` calls collapse under Callgrind (`--cache-sim=yes`), and benchmark `1T`/`MT` decompression across `Lossless`, `±0.25σ` (dithered & undithered), and packed bit-width tests.

---

### Phase 3 — Ground-Up Fast Heuristic Oracles (`oracle_plan.rs`, `oracle_lossless.rs`, `oracle_lossy.rs`)

**Goal:** Rewrite the encoder's untrusted search heuristics cleanly inside `crates/lpcodec` (replacing `rev0_enc_engine.rs`'s search paths) with multi-candidate SIMD scoring, parallel order evaluation, and sample-tile caching (**Addresses A5, A6**).

1. **Multi-candidate 8-wide `i32` / 4-wide `i64` pass scorer (`oracle_lossless.rs`):**
   - Generalize `v0.5.0`'s single-pass multi-candidate `AR(2)` / `Delta` scorer to `"LPCodec2"`'s `DualEntropyHist`:
     - Score all `K <= 4` candidate coefficient pairs `[(c1_0, c2_0), ..., (c1_{K-1}, c2_{K-1})]` (e.g., OLS `Ar2`, `1`-lag `Ar1`, `(16, 0)` difference, `(0, 0)` identity) in **a single memory pass** over `layer.vals`!
     - When `eff_width <= 30` (covering all `8`/`16`-bit integer types, `f16`/`bf16`, quantized lossy grids, and squeezed `f32` mantissas), execute 8-wide `i32` vector blocks (`[i32; 8]`), computing `zigzag_u32` and `(bit_depth, top_3_mantissa)` bin indices (`0..128`) branchlessly via `leading_zeros` and accumulating into compact stack `[u32; 128]` arrays (`512 bytes` per candidate = `2 KiB` total for 4 candidates in L1d cache!).
     - Solve optimal `(Subexp(k), Rice16(k))` for all `K` candidates in `O(K * eff_width)` integer operations at the end of the single pass.
2. **Parallel axis-order search + sample-tile caching (`oracle_plan.rs`):**
   - During `OrderStrategy::Auto` (`Effort::Default` greedy forward search and `Effort::Best` exhaustive search):
     - Extract and pre-map the `S` sampled sub-chunks once (`S <= 8`).
     - Evaluate `(candidate_plan, sample_idx)` pairs concurrently across worker threads via `par::run` (deterministic reduction order guarantees `1T == MT` byte-exactness!).
     - **Sample-tile bitstream cache:** Retain the exact encoded sub-chunk frames produced for the winning `DimPlan` on the `S` sampled tile indices! When `chunk_enc.rs` encodes the full chunk of `T` tiles, only the remaining `T - S` unsampled tiles are encoded (`0` tiles re-encoded when `T <= S`, cutting small/medium-chunk `Default`/`Best` encode work nearly in half).
3. **Vectorized lossy `PIPE` / `OLS` pricing (`oracle_lossy.rs`):**
   - Reuse the rolling-wavefront row kernel from Phase 2 for closed-loop forward `PIPE` encoding (eliminating `forward_dither_cond_ws`'s `n * m` staging traffic on the encoder side as well) and use 16-lane `dither_u64_x16` / 8-lane `dither_u64_strided_x8` once per tile to produce both quantized integers `q_perm` and exact `u_q8_perm` offsets.
4. **Gate & validation:**
   - Assert exact byte-count parity (or documented `0.00%` regression) on all 77 development arrays and verify `1T == MT` byte-exact determinism across `Effort::{Fast, Default, Best}` (`--mode efforts-d` / `--mode prod`).

---

### Phase 4 — Ground-Up Constructively Verified Single-Pass Revision-0 Encoder (`subchunk_enc_lossless.rs`, `subchunk_enc_lossy.rs`, `chunk_enc.rs`)

**Goal:** Eliminate full-chunk post-encode translation validation (`check_cand_common`) and per-element scalar dither witness inversion (`dither_witness_for_elem_outside`), and delete the `32,260`-line duplicated `rev0_enc_engine.rs` (**Addresses A1, A2**).

1. **Constructively verified lossless sub-chunk encoder (`subchunk_enc_lossless.rs`):**
   - Takes tile input words + `SubchunkLosslessHint` from `oracle_lossless.rs`.
   - Sanitizes all hint parameters in integer arithmetic inside `verus!` (`sanitize_ar2`, `sanitize_channel_refs`, `sanitize_tz_squeeze`, `ChunkCategoricalDict` membership, `k < eff_width`).
   - Runs the verified forward pre-transform (`IntMult`, `TzSqueeze`, `DecimalScale`, `SignSplitCenteredMag`, or `Palette`) and forward N-D cascade (`cascade_nd.rs`), proving via the shared modular wrap identity `(u.wrapping_sub(pred)).wrapping_add(pred) == u` and Phase 1's `BitWriter` lemmas that `spec_decode_one_subchunk_rev0` recovers the exact input tile words (`Ok(bytes)` with `spec_decode == Some(tile_raw)`).
   - If the emitted sub-chunk exceeds raw packed tile size (or any optional pre-transform guard declines), falls back cleanly at the tile or chunk level (`CHUNK_MODE_RAW`).
2. **Constructively verified lossy sub-chunk encoder (`subchunk_enc_lossy.rs`):**
   - Takes tile input words + chunk `Rev0LossySpec` + `SubchunkLossyHint` from `oracle_lossy.rs`.
   - **Single-pass verified quantization + inline witness proof:**
     - Computes `Threefry-4x32-12` dither **once** via verified `dither_u64_x16` (contiguous rows) or `dither_u64_strided_x8` (permuted rows).
     - Quantizes each valid non-categorical finite sample `(raw_i, r64_i) -> (q_i, recon_i)` in verified integer/dyadic arithmetic (`quant.rs`, `dither.rs`), checking the exact per-sample tolerance inequality (`int_abs_elem_ok`, `float_abs_elem_ok`, `float_rel_elem_ok`, `abs_and_rel_elem_ok`, `hetero_elem_ok`), `categorical_values` collision guard (`recon_i !in C`), `nodata` collision guard (`recon_i != nodata`), and `preserve_zero_in_lossy` **inline**—automatically routing any rare binade-edge or collision sample to `pt_words` (`0`-error passthrough) on the spot!
     - Because `(q_i, r64_i) -> recon_i` is constructed directly from `int_dither_recon` / `float_abs_dither_recon` / `compand_dither_recon` / `float_rel_dither_recon`, the dither-integrity existential witness (`exists q ... recon == *_dither_recon(q, r64_i)`) is **already known at quantization time (`witness = q_i`)**—**zero post-hoc search, zero scalar `Threefry` recomputation, and zero `global_idx_to_coord` divisions**!
   - Runs the verified forward `PIPE` / non-`PIPE` / open-loop LP encoder on `q_perm` and proves directly that `spec_decode_one_subchunk_rev0` reconstructs `recon_orig`!
3. **Constructively verified parallel chunk assembler (`chunk_enc.rs`) & crate cleanup:**
   - Encodes non-cached tiles in parallel via `par::run`, merges cached sample tiles from Phase 3 (checking `cached_tile_postcondition` in `O(1)` via their already-proved `VerifiedTileFrame` wrapper!), checks total size against `CHUNK_MODE_RAW` (`<= 11 + 7 * ndim + data.len()`), and assembles the chunk header + `u8`/`u16`/`u32` directory with constructive proof of `spec_decode_array` / `spec_decode_array_rev0`.
   - **Delete `crates/lpcodec/src/rev0_enc_engine.rs` (`32,260` lines)** and retire superseded `v0.5.0` encoder/decoder proof scaffolding in `nd.rs`, `order.rs`, `decoder.rs`, and `tile_proof.rs`.
   - Update [verification_harness_audit.rs](../crates/lpcodec/tests/verification_harness_audit.rs) (`external_body` allowlist shrinks to the stateless parameter-oracle functions, `f64_to_bits_exec`, `f64_from_bits_exec`, and `par::run`).

---

### Phase 5 — Full Verification, Benchmark & Manuscript Sync Checklist

Once Phases 1–4 are complete, run the repository's mandatory post-optimization verification and artifact sync protocol on an idle machine:

1. **Formal verification & TCB gates:**
   - Run full `cargo verus verify` across `crates/lpcodec` and `python3 scripts/verify_verus_report.py`.
   - Update `EXPECTED_VERIFIED_COUNT` and sync the verified item badge across `README.md`, `AGENTS.md`, [verification.md](./verification.md), [lpcodec2_guidance.md](./lpcodec2_guidance.md), `crates/lpcodec/README.md`, `crates/lpcodec-py/README.md`, `scripts/build_pages_docs.py`, `paper/main.tex`, and `paper/metadata.json`; run `python3 scripts/check_release_versions.py`.
   - Run `cargo test --workspace --locked` (including all 19 `theorem_audit` sentinels, `verification_harness_audit`, golden wire fixtures, C99 smoke tests, and `LPCodec-Micro` interop).
2. **Cross-language Zarr v3 & Python/WASM interop:**
   - Rebuild `lpcodec-py` in `tmp/ec_venv` (`maturin develop --release --locked --manifest-path crates/lpcodec-py/Cargo.toml`) and run the `pytest` + `zarrs` + `zarrita` 3-way interop suites.
3. **Throughput Pareto & paper refresh:**
   - On an uncontended machine, run `python3 scripts/bench_dev_speed_pareto.py --skip-ec-refresh` to refresh [dev_speed_pareto.json](./experiments/dev_speed_pareto.json) and `python3 scripts/render_speed_pareto.py` to regenerate `docs/images/speed_pareto_*.png` (visually inspecting every chart for label placement).
   - *(Only if any optional Phase 3 heuristic change alters compressed byte counts—not expected under strict byte-preserving Phases 1–4):* refresh `corpus_tolerance_results.json`, `render_global_vol_summary.py`, affected Appendix A R–D curves (`refresh_appendix_rd_lpcodec.py --from-git-diff` + `render_paper_appendix.py`), and `lpcodec_heldout_v2` (`earthcompress` Part A + `bench_heldout_v2_nonearth.py` + `render_heldout_v2_report.py`).
   - Sync throughput tables and prose in `README.md` and `paper/main.tex`, run `python3 scripts/check_numbers.py --write-manifest`, rebuild `./scripts/build-paper`, and confirm `python3 scripts/check-paper` passes cleanly.

---

## 5. Summary of Expected Impact

| Dimension | Current `v2.0.2` | After Ground-Up Phases 1–4 | Wire / Proof Impact |
| :--- | :--- | :--- | :--- |
| **Lossless Encode (`1T` / `MT`)** | `22.5` / `113.4 MB/s` (`Default`) | ~`38–48` / `210–280 MB/s` (matching `v0.5.0` speed at `v2.0.2` ratio) | **0 wire changes**; constructive sub-chunk proof replaces post-hoc decode |
| **Lossless Decode (`1T` / `MT`)** | `159.2` / `883.5 MB/s` (`Default`) | ~`195–230` / `1,050–1,250 MB/s` | **0 wire changes**; 4-symbol register-buffered entropy loop |
| **Dithered Lossy Encode (`±0.25σ`)** | `6.8–10.2` (`1T`) / `41.8–63.3 MB/s` (`MT`) | ~`15–24` (`1T`) / `95–150 MB/s` (`MT`) | **0 wire changes**; eliminates post-hoc lossy decode + scalar `Threefry` witness inversion |
| **Dithered Lossy Decode (`±0.25σ`)** | `45.2–52.9` (`1T`) / `318.7–364.5 MB/s` (`MT`) | ~`85–115` (`1T`) / `550–750 MB/s` (`MT`) | **0 wire changes**; L1-resident rolling delay lines + row `PIPE` kernel + zero tile allocs |
| **Packed `1..=63`-Bit Decode** | Allocates `8 × num_elems` `Vec<u64>` + 2nd pass | Direct byte/tile scatter (`0` chunk-wide `u64` buffer) | **0 wire changes**; unified `Dtype` + `Rev0Dtype` chunk decoder |
| **Crate Footprint (`crates/lpcodec`)** | `154,868` lines (`32,260` unverified encoder duplicate) | ~`75,000` lines (`0` encoder duplication; narrow parameter oracles) | Smaller TCB surface, faster `cargo verus verify` & `rustc` builds |
