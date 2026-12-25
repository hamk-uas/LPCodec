# Formal Verification & Trust Model (`"LPCodec2"`)

> **Frozen Format Notice (`"LPCodec2"`):** On `main`, the core Rust crate ([crates/lpcodec](../crates/lpcodec)) implements and deductively verifies the frozen **`"LPCodec2"` (`b"LPCodec2"`)** multi-dimensional array codec (`"lpcodec"` in Zarr v3 / Python). Users needing an evaluation-only `LPCodec1` (`v0.5.0`) implementation should use reference commit [`7d9fe95fb8fd2be2cdaf255e55f33503fce1348f`](https://github.com/OlliNiemitalo/LPCodec/commit/7d9fe95fb8fd2be2cdaf255e55f33503fce1348f) on `lpcodec1` or migrate via [`scripts/transcode_archive.py`](../scripts/transcode_archive.py).

Conventional software tests check only a finite list of example arrays and corrupted files. For a scientific storage format—where an archive may hold petabytes of observations across decades, be read over untrusted network links, or be relied upon for quantitative error bars—testing alone cannot rule out rare corner-case bugs such as integer overflows on extreme sensor spikes, crashes on truncated files, or subtle rounding mistakes that push a reconstructed sample slightly past its promised maximum error.

To close that gap, LPCodec's core Rust crate ([crates/lpcodec](../crates/lpcodec)) is mathematically proved correct for **all possible inputs** using [Verus](https://github.com/verus-lang/verus), a deductive verification tool that translates Rust code and mathematical specifications into logical formulas checked by the Z3 automated theorem prover (*satisfiability modulo theories*, or SMT). All proof annotations are checked at verification time and erase completely during normal compilation, so the compiled library has **zero runtime dependencies** and **zero proof overhead**.

Current verification baseline on `main`:

- **`4,591` verified items, `0` errors** across the entire `crates/lpcodec` crate (`is-verifying-entire-crate: true`);
- **Zero `unsafe` Rust blocks**, zero unproven assumptions (`assume` / `admit` / `axiom`), and zero unverified functions inside the decoder;
- **100% of exported public functions (`143` public entry points) inside `verus!`** with **empty caller preconditions (`requires: true`)**, meaning no safe Rust, Python, C, CLI, or WebAssembly caller can trigger a panic, out-of-bounds memory access, division by zero, invalid bit shift, or arithmetic overflow.

---

## 1. What Is Mathematically Proved vs. Empirically Tested

No verification tool proves everything about a physical software system. The two tables below state plainly which guarantees are proved deductively for every possible input and which properties sit outside formal proof and are checked analytically or empirically.

### 1.1 Properties Proved for All Possible Inputs (`crates/lpcodec`)

| Guarantee | What Verus + Z3 Checks | Plain-Language Meaning | Key Sentinel / Entry Point |
| :--- | :--- | :--- | :--- |
| **Crash-free & terminating decoding on arbitrary bytes** | Total, panic-free, overflow-free, loop-terminating execution (`requires: true`, zero `unsafe`) across all `143` public functions | Feeding any random, truncated, or maliciously crafted byte slice to any decoder, header inspector, or partial-read function always finishes and returns either a valid array or a clean error—never crashing, hanging, or reading out of bounds. Forward-incompatible future extensions (`has_ext = 1`) fail cleanly with `UnsupportedExtension`. | `audit_corrupt_input_decoder_no_panic`, `decode_array_rev0` |
| **Memory-exhaustion ("zip-bomb") guards** | Upfront `max_elements` and `isize::MAX` byte-size checks before allocating output or scratch memory | A tiny crafted header claiming billions of missing-data or constant values is rejected immediately before allocating memory. | `decode_array*`, `parse_chunk_directory*` |
| **Integer-only, exact wire specification (`Ok <=> Some`)** | Pure integer specification `spec_decode_array` (`spec_decode_array_rev0`) with biconditional soundness and completeness (`Ok(arr) <=> spec == Some(arr)`) | Because hardware floating-point instructions can round slightly differently across CPUs, operating systems, or thread settings—and small microcontrollers often lack floating-point hardware—the wire format and decoder use **only exact integer arithmetic**, guaranteeing bit-for-bit identical output everywhere and rejecting any non-zero padding or trailing bytes. | `decode_array`, `decode_array_with_threads`, [docs/format_spec.md](./format_spec.md) |
| **Sub-chunk-independent worst-case size bound** | `encoded.len() <= 11 + 7 * ndim + data.len()` across all 0D–15D shapes and `1`–`64`-bit types (`CHUNK_MODE_RAW` bypass) | Even on pure incompressible random noise divided into thousands of tiny tiles, the 1-bit raw-chunk bypass omits per-tile directories and guarantees the compressed chunk adds at most `11 + 7 * ndim` header bytes (`10 + 4 * ndim` bytes on standard chunk dimensions). | `encode_array`, `encode_packed_array_rev0`, `audit_e2e_lossless` |
| **Bit-for-bit lossless round-trip** | `decode_array(encode_array(x)) == Ok(x)` across `1`–`64`-bit integers (`I8`–`U64`, `IntBits(1..=63)`, `UintBits(1..=63)`) and `16`/`32`/`64`-bit IEEE 754 floats | Lossless compression recovers every bit of the input—including `-0.0` vs. `+0.0`, subnormal numbers, `±Inf`, and custom IEEE 754 `NaN` bit patterns (`LosslessUnsignedZero` canonicalizes only `-0.0 -> +0.0`). | `audit_e2e_lossless`, `audit_e2e_lossless_unsigned_zero` |
| **Guaranteed per-sample error bounds & special-value preservation** | Exact rational/integer error inequalities checked on every valid finite sample; bit-exact preservation of `nodata`, `NaN`, `±Inf`, `preserve_zero_in_lossy` / `preserve_signed_zero`, and `categorical_values` across `1..=64`-bit integers and floats; optional `[min, max]` `ValidRange` clamping | Every valid finite sample obeys `abs(x_hat - x) <= max_error`, `2 * abs(x_hat_i - x_i) <= sigma_i * step_over_sigma` (including continuous $C^0$ `SmoothKnot` error maps and pointwise `InvalidMapEntryPolicy::Lossless` protection), `abs(x_hat - x) * (2^(keepbits + 1) + 1) <= abs(x)`, combined read-plus-shot-noise `max(max_abs_error, abs(x) / (2^(keepbits + 1) + 1))` (`AbsAndRel`), or the exact physical-unit bound (`from_cf_physical_error`, `from_scale_offset_error`, `relative_db`)—verified in integer arithmetic without trusting floating-point encoder estimates. | `audit_e2e_int_absolute`, `audit_e2e_float_absolute`, `audit_e2e_relative*`, `audit_e2e_abs_and_rel_shot_compand`, `audit_e2e_cf_physical_and_noise_sigma`, `audit_e2e_scale_offset`, `audit_e2e_heteroscedastic_and_sigma_map` |
| **Chunk-global subtractive-dither integrity & four algebraic quality proxies** | Active `DitherMode` uses chunk-global `(chunk_key, global_idx)` `Threefry-4x32-12` offsets (or exact `0`-error passthrough) plus four probability-free algebraic checks | Prevents silent fallback to undithered rounding (which causes stair-step *terracing* and biased regional averages), guarantees at least two distinct output levels with `<= 2/4` multiplicity per 4-phase orbit across normal float octaves, proves single-sample purity on relative dither, proves exact `+d / -d` symmetry under bitwise negation `r64 <-> !r64`, and proves `Threefry-4x32-12` invertibility. | `audit_e2e_dither_no_undithered_fallback` |
| **Zero-additional-error re-compression & arbitrary re-tiling** | `spec_decode_array(reencode_preserving_dither(enc)) == spec_decode_array(enc)` across Effort, axis-order, and `subchunk_shape` changes, plus verified zero-transcode `mux_subchunk_frames` | Because `"LPCodec2"` stores one 128-bit `chunk_key` in the chunk header and indexes random dither offsets by chunk-global element position, re-encoding a chunk—even with a **completely different tile shape (`subchunk_shape`) or axis permutation**, or without supplying the original uncertainty map—adds **zero** extra rounding or dither drift. | `audit_e2e_reencode_zero_additional_error`, `mux_subchunk_frames` |
| **Partial-read & on-the-fly number-format conversion equivalence** | Point/box partial reads and `decode_array_as` conversions match slicing a full-chunk decode bit-for-bit across any CPU thread count | Reading only the tiles overlapping a query—including integer-only `NearestEven`, `Truncate`, and `Threefry` `Stochastic` rounding into `float16`/`bfloat16`/`float32`, overflow saturation, and `nodata -> NaN` mapping—returns the exact same bytes regardless of thread count. | `audit_e2e_partial_decode`, `audit_e2e_box_partial_decode`, `audit_e2e_decode_as_and_tile_decode` |

### 1.2 Outside Deductive Proof Scope (Handled by Analytical Theory & Automated Tests)

| Aspect | Why It Sits Outside Verus | How LPCodec Validates It |
| :--- | :--- | :--- |
| **Compression ratio & heuristic search quality** | Fast floating-point least-squares fitting, correlation probing, and mode selection run as untrusted hints (`ensures: true`); Verus proves every emitted stream is valid and accurate, not that it is the smallest possible encoding. | Benchmarked across the 77-array (`636.6 MB`, 10-domain, 13-stratum `GLOBAL-VOL`) open development corpus and theoretical Shannon / Zamir–Feder rate–distortion bounds (`lpcodec-bench`). |
| **Continuous-probability white-noise moments** | SMT solvers reason over deterministic bit-vectors rather than continuous probability distributions (such as lag-1 autocorrelation $\mathrm{AC}_1 \approx 0$ or $1/\sqrt{M}$ spatial-mean variance scaling). | Grounded mathematically by Schuchman's subtractive-dither theorem over counter-based `Threefry-4x32-12` (chosen strictly independently of input data) and audited empirically across corpus statistical-integrity gates (`roundtrip.rs`, `--mode regimes`). |
| **Language bindings, Zarr plugins & microcontroller encoders** | `lpcodec-zarrs`, `lpcodec-py`, `lpcodec-wasm`, `lpcodec-cli`, `lpcodec-capi` (`unsafe extern "C"` boundary), and standalone 32-bit `#![no_std]` / C99 `LPCodec-Micro` encoders sit outside Verus. | Host bindings delegate all bitstream work to verified `crates/lpcodec`; CI runs 3-way Zarr v3 interop (`zarrs` $\leftrightarrow$ `zarr-python` $\leftrightarrow$ `zarrita`), C99 `-Wall -Werror` tests, and `LPCodec-Micro` differential tests decoded by verified `lpcodec`. |
| **Operating-system out-of-memory handling & hardware/compiler soundness** | `vstd` models standard Rust `Vec` allocation (which aborts cleanly on OS physical memory exhaustion), and proofs trust `rustc`/LLVM, Verus/Z3, `vstd`, two 1-line `f64` bit-casts, and the 25-line scoped-thread helper `par::run`. | Bounded streaming scratch (`MAX_PAR_DECODE_BATCH_BYTES = 16 MiB`), pinned Verus/Rust toolchains in CI, static source scanning (`verification_harness_audit.rs`), and pinned golden wire byte streams (`lpcodecd_rev0_golden_wire_compatibility`). |

---

## 2. Architecture of the Proofs

Five design choices keep the ~135,000-line Verus proof (`~170,000` total lines in `crates/lpcodec/src/`, including `~35,000` lines of untrusted encoder heuristics in `rev0_enc_engine.rs`) modular, fast to check (`~3m 35s` for the entire crate), and independent of hardware floating-point quirks:

1. **Decompressor-defined specification (`spec_decode_array` & `spec_decode_array_rev0` as sole format authority):**
   Rather than specifying both an encoder and a decoder and trying to prove two complex state machines inverse to each other, `"LPCodec2"` specifies **only decoding** as pure, total, integer-only mathematical functions over byte sequences (`Seq<u8>`), matching [docs/format_spec.md](./format_spec.md) bit-for-bit. The executable decoder is proved both *sound* (`Ok` implies `spec == Some`) and *complete* (`Err` implies `spec == None`), and the encoder proves that `spec_decode_array(encoded)` recovers the input (lossless) or satisfies the exact error and dither-integrity predicates (lossy), backed by a constructive `CHUNK_MODE_RAW` / `float_rel_dither_elem_exec` total fallback so encoding can never fail on valid inputs.
2. **Untrusted floating-point hints + verified integer checkers:**
   Workstation and cloud encoders use fast hardware `f64` arithmetic inside postcondition-free `external_body` hints (`rev0_encode.rs` / `rev0_lossless_enc.rs` / `rev0_enc_engine.rs`, `12` hint functions total across the entire crate) to propose tile shapes, axis orders, linear-predictor weights, $C^0$ `SmoothKnot` grids, and quantized residuals. Standard lossless chunks are encoded **constructively** inside `verus!` (`rev0_lossless_enc.rs`, zero post-hoc full-chunk decode), while lossy, categorical/valid-range, and re-encode candidate bitstreams are checked inside `verus!` by the verified integer decoder and pure-integer dyadic error/dither witness checkers (`quant.rs`, `dither.rs`).
3. **Shared integer predictor & modular wrap-around identity:**
   Both encoder and decoder step through multi-dimensional cascades using the exact same `Q4` fixed-point predictor `(c1 * x1 + c2 * x2 + 8) >> 4` (with division-free 1-sample row-start step-down) and wrapping two's-complement addition/subtraction. The bit-vector identity `(u.wrapping_sub(pred)).wrapping_add(pred) == u` guarantees zero drift between encoder and decoder states across arbitrary dimension permutations, missing-data masks, and closed-loop `Q8` dither-conditioned `PIPE` layers.
4. **Abstract bit-sequence writer (`Ghost<Seq<nat>>`) & 64-bit LSB-first I/O:**
   Variable-length codes (Howard–Vitter subexponential codes `Subexp(k)` and escape-bounded Golomb–Rice codes `Rice(k)+Esc16`) prove prefix-freeness on abstract bit sequences first, connecting to packed bytes once at zero-padded byte boundaries (`BitWriter` / `BitReader`).
5. **Four decidable algebraic proxies for dither quality (`dither.rs`):**
   Because theorem provers reason about deterministic integers rather than random variables, `dither.rs` and `audit_e2e_dither_no_undithered_fallback` prove four deterministic algebraic properties—Klein 4-group orbit multiplicity $\le 2/4$ ($H_\infty \ge 1$ bit), single-element purity on `FloatRel`, antithetic `r64 <-> !r64` zero-sum symmetry, and `Threefry-4x32-12` round bijectivity + sub-chunk key injectivity—that rule out rail-clamping, silent undithered fallbacks, neighbor contagion, and asymmetric rounding bias.

---

## 3. Trusted Computing Base & Continuous Regression Audits

In formal verification, the **trusted computing base** (*TCB*) is the small set of components whose correctness is assumed rather than proved. In `crates/lpcodec`, the trusted computing base consists only of:

- Verus / Z3, `vstd`, and `rustc` / LLVM;
- Two 1-line bit-reinterpretation wrappers `f64_to_bits_exec` (`x.to_bits()`) and `f64_from_bits_exec` (`f64::from_bits(b)`) plus `ExTolerance` / `ExDitherMode` type specifications;
- The 25-line safe-Rust (`zero unsafe`) `std::thread::scope` parallel map `par::run` (using non-panicking `Builder::new().spawn_scoped` and returning `Vec<Option<T>>` with verified serial fallback on `None`, guaranteeing byte-identical output across thread counts; its exact signature, contract, and body are pinned verbatim in `verification_harness_audit.rs`);
- The pure mathematical specifications `spec_decode_array` and `spec_decode_array_rev0` (audited 1-to-1 against [docs/format_spec.md](./format_spec.md)).

### 3.1 Verified Core vs. Ecosystem Bindings & Microcontroller Encoders

Only `crates/lpcodec` is deductively verified in Verus; surrounding language bindings, Zarr plugins, CLI/FFI wrappers, and standalone microcontroller encoders sit outside the Verus proof boundary and are validated through automated cross-language interoperability suites:

| Component | Verification Status | Inside vs. Outside Verus | Automated CI Validation |
| :--- | :--- | :--- | :--- |
| **[crates/lpcodec](../crates/lpcodec)** | **Deductively verified in Verus (`4,591 verified, 0 errors`)** | **100% verified:** `"LPCodec2"` chunk & sub-chunk decoder (`1`–`64`-bit integers + floats + `ChunkCategoricalDict` + $C^0$ `SmoothKnot` + `FloatShotCompand` + `PIPE` dither conditioning), reader-side `out_dtype` rounding (including unclipped `i128` integer-dither widening), encoder, partial-decode planners & gatherers, `reencode_preserving_dither`, and `mux_subchunk_frames` (`zero unsafe`). | Verus SMT gate (`verify_verus_report.py`), 19 `theorem_audit` sentinels, static TCB scanner, `U256` rational dB certificate, pinned `"LPCodec2"` golden wire fixtures. |
| **[crates/lpcodec-zarrs](../crates/lpcodec-zarrs)** | Safe Rust (`zero unsafe`) | Delegates all bitstream & partial-decode work to `lpcodec`; Zarr v3 `"lpcodec"` JSON config, endianness, and `complex64`/`128` `(..., 2)` reshaping sit outside Verus. | `zarrs_roundtrip.rs` (`13` tests) + bidirectional Zarr v3 store interop with Python `zarr` (`test_zarrs_interop.py`). |
| **[crates/lpcodec-py](../crates/lpcodec-py)** | Safe Rust (`PyO3`, `zero unsafe`) + Python | Delegates all bitstream & partial-decode work to `lpcodec`; NumPy striding/endianness, `numcodecs`, and `zarr-python` v3 `"lpcodec"` glue sit outside Verus. | `pytest` suite (`64` tests) + bidirectional Zarr v3 interop with both Rust `zarrs` and WebAssembly `zarrita`, plus CLI `.lpc` interop. |
| **[crates/lpcodec-wasm](../crates/lpcodec-wasm)** | WASM ABI + JavaScript | Compiles verified `lpcodec` to `wasm32-unknown-unknown`; JS TypedArray packing, HTTP range reader, and `zarrita` `"lpcodec"` plugin sit outside Verus. | Node + `zarrita` Zarr v3 full/range-box tests + bidirectional Zarr v3 store interop with Python `zarr` (`test_wasm_zarrita.mjs`). |
| **[crates/lpcodec-cli](../crates/lpcodec-cli)** | Safe Rust (`zero unsafe`) | Delegates encode, decode, `--box` slice, `mux`, `inspect`, and `verify` to `lpcodec`; `.npy` I/O and CLI parsing sit outside Verus. | `cli_integration.rs` + cross-tool `.lpc` verification against Python `lpcodec`. |
| **[crates/lpcodec-capi](../crates/lpcodec-capi)** | `extern "C"` FFI (`catch_unwind`) | Delegates to `lpcodec`; raw C pointer/length checks and `lpcodec_buffer_t` lifecycle sit at an `unsafe extern "C"` boundary. | Unit null/bounds tests + `gcc -std=c99 -Wall -Wextra -Wpedantic -Werror` integration (`c_smoke.rs`). |
| **[crates/lpcodec-micro](../crates/lpcodec-micro)** & **[lpcodec_micro.h](../crates/lpcodec-micro/include/lpcodec_micro.h)** | Independent 32-bit encoders (`#![no_std]` Rust & C99) | Standalone `RV32IMAC` encoders (`1`–`32`-bit integers) written without Verus; emitted `"LPCodec2"` streams are decoded in the cloud by verified `lpcodec`. | Rust & `gcc -std=c99 -fsanitize=undefined` differential matrix decoded by verified `lpcodec` (`interop_and_riscv.rs`). |

### 3.2 Continuous Regression Layers in CI

CI ([.github/workflows/ci.yml](../.github/workflows/ci.yml)) enforces three automated audit layers on every commit:

1. **Independent Theorem Sentinels & SMT Report Gate**:
    - [crates/lpcodec/src/theorem_audit.rs](../crates/lpcodec/src/theorem_audit.rs) proves 19 standalone end-to-end sentinels (including zero-precondition option-combination rejection sentinel `audit_e2e_option_combination_rejections`) using self-contained `audit_*` definitions that never depend on internal encoder helper specs.
    - [scripts/verify_verus_report.py](../scripts/verify_verus_report.py) inspects Verus's `--time --output-json` report to check the exact verified item count (`4,591`), zero errors, and SMT success of all 19 sentinels and all 143 public entry points.
2. **Static Source Scanner (`verification_harness_audit.rs`)**:
    - [crates/lpcodec/tests/verification_harness_audit.rs](../crates/lpcodec/tests/verification_harness_audit.rs) strips comments and string literals across `crates/lpcodec/src/` and checks: zero `unsafe` / `assume` / `admit` / `axiom` / `uninterp` / `cfg!(...)`, zero unauthorized `external` or `#[cfg(...)]` attributes, exact allowlists for `external_type_specification` (`ExTolerance`, `ExDitherMode`) and `external_body` (`12` postcondition-free hints + `f64_to_bits_exec`, `f64_from_bits_exec`, and `par::run`), zero `pub fn` / `pub const fn` outside `verus!`, zero `requires` on public APIs, and an exact `U256`/`U512` rational certificate for all 53 `rel_db_ceil_f64_bits` entries.
3. **Pinned `"LPCodec2"` Golden Wire Fixtures (`lpcodec2_rev0_golden_wire_compatibility`)**:
    - Pins exact `"LPCodec2"` byte streams across `ChunkIntMult`, multi-subchunk `ALL_NODATA`/`CONSTANT`/`LP` directories, `F32` `TzSqueeze` + non-canonical `NaN`, `F64` `DecimalScale` + signed ULP residuals, `SC_MODE_RAW`, `IntUniform` + `PIPE` closed-loop dither, `FloatRel` octave-crossing dither, and `IntBits(6)` LSB-packed sensor frames (plus clean rejection of retired `LPCodec1`, pre-freeze `LPCodecD`, and unknown future magics).

---

## 4. Reproducing Verification Locally

```sh
# 1. Run deductive Verus verification and SMT sentinel report check (requires cargo-verus in PATH)
cargo verus verify --manifest-path crates/lpcodec/Cargo.toml \
  -- --triggers-mode silent --time --output-json > /tmp/verus-report.json
python3 scripts/verify_verus_report.py /tmp/verus-report.json

# 2. Run static TCB loophole audit, U256 certificate, golden wire fixtures, and fuzz tests
cargo test -p lpcodec --test verification_harness_audit
```
