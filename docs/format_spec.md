# `LPCodec2` Bitstream Wire Specification (Frozen Format)

> **Frozen format identifier (`"LPCodec2"`):** All encoded chunks carry the 8-byte ASCII magic header **`"LPCodec2"`** (`[0x4C, 0x50, 0x43, 0x6F, 0x64, 0x65, 0x63, 0x32]`) and register in Zarr v3 / `numcodecs` under `"lpcodec"` (URI alias `"https://github.com/hamk-uas/LPCodec#lpcodec-v2"`). Every future software release permanently maintains backward compatibility for decoding frozen `LPCodec2` bitstreams. Evaluators needing historical `LPCodec1` (`v0.5.0`) should use the `lpcodec1` branch at commit [`7d9fe95fb8fd2be2cdaf255e55f33503fce1348f`](https://github.com/OlliNiemitalo/LPCodec/commit/7d9fe95fb8fd2be2cdaf255e55f33503fce1348f) or migrate stores via [`scripts/transcode_archive.py`](../scripts/transcode_archive.py).

---

## 1. Purpose, Authority & Compatibility Contract

### 1.1 Decoder-Defined Authority
Just like modern video and image standards, **`LPCodec2` defines the compressed format entirely through its decoder**:

- Any sequence of bytes that a conforming decoder accepts (without exceeding the caller's memory limit `max_elements`) represents one exact multi-dimensional array of numbers.
- **Integer-only decoding:** Decoding uses only exact integer arithmetic (shifts, additions, multiplications, integer divisions on chunk-header constants, and small lookup tables). A conforming decoder never executes hardware floating-point instructions (`float` or `double`), so the decoded bytes are **100% bit-for-bit identical** across x86-64 servers, ARM laptops, WebAssembly browsers, and 32-bit `RV32IMAC` microcontrollers without floating-point units—even if the host application changes CPU floating-point rounding flags.
- Encoders (from the full multi-threaded Rust workstation engine down to the `4–11 KiB` zero-heap C99/Rust [`LPCodec-Micro`](../crates/lpcodec-micro/src/lib.rs) microcontroller encoder) are free to choose faster or more thorough search heuristics (`Effort::Fast`, `Default`, `Best`) as long as they emit valid `LPCodec2` bitstreams satisfying the requested error bound.

### 1.2 Archival Backward Compatibility & Future-Proofing (`1`-bit `has_ext` Gate)
Once frozen as `"LPCodec2"`, the format carries a two-part evolution guarantee:

1. **Permanent reader backward compatibility:** Every future software release of `lpcodec` will permanently decode every valid `LPCodec2` bitstream ever written in this baseline format (referred to below as baseline revision `0`, identified by `has_ext = 0`; `LPCodec1` was evaluation-only and carries zero legacy baggage into `LPCodec2`). No baseline field or meaning is ever retired or reinterpreted.
2. **Future-proofing escape hatch (`has_ext` = `1` bit):** Every chunk header carries a single **`has_ext` bit** right after `chunk_is_raw`:
    - **Normative baseline rule:** Baseline (`has_ext = 0`) encoders MUST write `has_ext = 0` (`1` bit total), and baseline decoders MUST reject `has_ext = 1` immediately with `UnsupportedExtension` (never attempting to guess or misdecode future bytes). Leaving the `has_ext = 1` interior unencumbered keeps the formally verified decoder (`spec_decode_array`) to a single 1-line check and preserves 100% design freedom if a future format extension is ever needed.
    - **Zero-generation-loss migration (`reencode_preserving_dither`):** Because subtractive dithering is driven by a chunk-global counter-based random number generator (`Threefry-4x32-12`) whose 128-bit `chunk_key` is stored in the chunk header, re-encoding a chunk across different tile shapes, axis orders, or future revisions adds **zero additional rounding error (`0.000000` drift)**.
    - **Non-normative design note (how a future extension could structure `has_ext = 1` if ever needed):** If a future `LPCodec2` release eventually introduces opt-in extensions under `has_ext = 1`, one clean layout is a monotonic `min_reader_rev` (`unsigned_subexp(k = 2, W = 16)`) followed by length-prefixed tag-length-value (`TLV`) blocks carrying a 1-bit `must_understand` flag (`0` = optional metadata skippable by readers supporting that revision; `1` = critical capability rejected when unrecognized), while all chunks not using new features continue setting `has_ext = 0` so existing readers decode them without upgrading.

### 1.3 Cross-Generation Migration Without Renaming Packages (`lpcodec` Stays `lpcodec`)
Publishing separate package names (`lpcodec2`, `lpcodec3`, ...) on PyPI, crates.io, or npm is avoided: all releases publish under `lpcodec` (and `lpcodec-wasm` on npm) while tagging the wire format explicitly in both the 8-byte chunk header (`b"LPCodec1"`, `b"LPCodec2"`, etc.) and the Zarr / `numcodecs` JSON configuration (`"format": "LPCodec2"`).

When migrating chunks or Zarr archives from a retired major format (`LPCodec1`, or any future sunset generation):

1. **Python & Zarr v2/v3 stores ([scripts/transcode_archive.py](../scripts/transcode_archive.py)):** Because Python virtual environments and CPython's C-extension loader (`PyInit__lpcodec`) cannot load two versions of `lpcodec` in a single process, `transcode_archive.py` runs in the target environment and spawns a persistent binary-pipe worker in an isolated legacy environment (`--old-version 0.5.0` via `uv run --isolated` / temporary `venv`, or `--old-python /path/to/venv/bin/python`), transcoding `.lpc` files and unsharded or `sharding_indexed` Zarr stores in memory without temporary chunk files.
2. **Native Rust pipelines ([crates/lpcodec-bench/examples/transcode_v1_to_dev.rs](../crates/lpcodec-bench/examples/transcode_v1_to_dev.rs)):** Cargo's `package = "lpcodec"` aliasing (`lpcodec_old = { package = "lpcodec", version = "=0.5.0" }`) links two `crates.io` versions of `lpcodec` into a single executable with zero symbol collisions and zero legacy code inside `crates/lpcodec`.
3. **Standalone CLI pipe:** `lpcodec-old decode old.lpc -o - --format npy | lpcodec encode - -o new.lpc` streams a self-describing `.npy` header + payload over standard output/input.
4. **Lossy subtractive-dither migration rule:** Lossless and undithered lossy (`DitherMode::None`) chunks transcode with zero additional error. On subtractively dithered chunks that record a chunk-global 128-bit `dither_chunk_key` in the chunk header (`LPCodec2` and future generations), re-encoding at the same tolerance while replaying `DitherMode::Seeded(chunk_key)` re-adds the exact $+U_i$ offset before rounding so quantization error is not compounded; by contrast, legacy per-subchunk `LPCodec1` dithered chunks must not be re-encoded with a fresh random dither seed at the same tolerance (which would double mean-squared error by $+3\text{ dB}$ and worst-case error to $2 e_{\max}$).

---

## 2. Bit Ordering & Self-Delimiting Integer Primitives

### 2.1 Least-Significant-Bit-First (`LSB-first`) Bitstream
Bits within each byte are packed **least-significant-bit first**: the first bit written into byte `0` occupies `bit 0` (`mask 0x01`), the second occupies `bit 1` (`mask 0x02`), and so on up to `bit 7` (`mask 0x80`). Multi-bit unsigned fields `write_bits(v, n)` place bit `0` of `v` first.

Whenever the specification says **byte-align (zero-padded)**, the writer pads the remaining `0..=7` bits of the current partial byte with `0` bits, and a conforming decoder **must reject** any stream where any of those padding bits is `1`.

### 2.2 Unsigned & Signed Howard–Vitter Subexponential Prefix Codes (`Subexp`)
After linear prediction, most integers written to the bitstream (prediction residuals, small dimensions, step deltas) are clustered near `0` with occasional large values. For table-free **entropy coding**, LPCodec uses instantaneous **prefix codes** (where no codeword is a prefix of another): a **Howard–Vitter subexponential code** (`k`, `W`) encodes integers in `0 .. 2^W` (unsigned) or `-2^{W-1} .. 2^{W-1}-1` (signed) with `0` lookup tables:

1. **Bit depth `d`:**
    - For unsigned $n \in [0, 2^W - 1]$: $d = 0$ if $n = 0$, else $d = \lfloor \log_2 n \rfloor + 1 \in [1, W]$.
    - For signed two's-complement $x \in [-2^{W-1}, 2^{W-1} - 1]$: $d = 0$ if $x = 0$, $d = 1$ if $x = -1$, else the smallest width $d \in [2, W]$ able to represent $x$ in signed two's complement (`bit_{d-1}(x) != bit_{d-2}(x)`).
2. **Codeword structure (`0 <= k < W`):**
    - **Small values ($d \le k$):** Write a single `0` stop bit followed by the low $k$ bits of the number ($k + 1$ bits total).
    - **Medium values ($k < d < W$):** Write $u = d - k$ consecutive `1` bits, a `0` stop bit, and the low $d - 1$ bits of the number ($2d - k$ bits total). Note that for signed integers with $d \ge 2$, bit $d - 1$ (the sign bit) is always the logical NOT of bit $d - 2$, so no extra sign bit or zig-zag XOR is needed!
    - **Full-width values ($d = W$):** Write $W - k$ consecutive `1` bits (omitting the `0` stop bit because width cannot exceed $W$) followed by the low $W - 1$ bits. At $k = W - 1$, every symbol uses exactly $W$ bits (matching raw uncompressed width).

### 2.3 Escape-Bounded Golomb–Rice Code (`Rice(k)+Esc16`)
On smooth Gaussian or Laplace sensor noise, dividing unsigned zig-zag magnitude $z = (x \ll 1) \oplus (x \gg 63)$ by $2^k$ saves `1.5%–2.9%` over `Subexp`:

- Let quotient $q = z \gg k$ and remainder $r = z \bmod 2^k$.
- If $q < 16$: write $q$ `1` bits, a `0` stop bit, and the $k$-bit remainder $r$.
- If $q \ge 16$ (outlier spike): write sixteen `1` bits followed by the remaining high bits using `unsigned_subexp(q - 16, k = 0, W_q)` and the $k$-bit remainder $r$, preventing unary length blowup on sharp physical edges.

### 2.4 Multi-Dimensional Binary Mask Coding (`decode_mask`)
Boolean masks (missing-data `nodata_valid`, background `dominant_bg`, `sparse_zero`, lossy `outlier_mask`, Gray bit-planes, and categorical `same_left` runs) share one `2`-bit mode prefix for a mask of $n$ elements with effective shape `eff_shape`:

- `0` (`Raw`): $n$ raw 1-bit flags in flat row-major order.
- `1` (`RLC`): `1`-bit `first_bit`, `5`-bit scale $`k \in [0, 31]`$, followed by alternating run lengths summing to $n$, each written as `unsigned_subexp(run - 1, k, W = 32)`.
- `2` (`Stride-XOR + RLC`): `3`-bit stride index selecting one of up to `8` candidate suffix strides (collected right-to-left over `eff_shape` axes with `dim > 1` and `suffix > 1`), followed by an `RLC` payload (`mode = 1` body) that is unfiltered causally via $`\text{out}[i] = \text{bits}[i] \oplus \text{out}[i - \text{stride}]`$ for $i \ge \text{stride}$ (`out[i] = bits[i]` for $i < \text{stride}$), collapsing 2D/3D mask interiors to long zero runs.
- `3`: reserved (rejected).

---

## 3. Chunk Container Layout

An `LPCodec2` chunk represents one $m$-dimensional array (`0 <= m <= 15`) of elements with shape $[D_0, D_1, \dots, D_{m-1}]$ stored in standard row-major (C-contiguous, last axis fastest-varying) element order. Complex arrays (`complex64`, `complex128`) are represented as real arrays with a trailing length-`2` `[Re, Im]` axis (`float32` or `float64`).

```text
+-------------------------------------------------------------------------+
| 8-byte ASCII Magic: "LPCodec2"                                          |
+-------------------------------------------------------------------------+
| Bit-packed Chunk Header (dtype, ndim, is_raw, has_ext, nodata,          |
| lossy/dither/valid_range or int_mult hint, compact shape & sc_shape,    |
| axis plan, optional ChunkLossySpec, optional ChunkCategoricalDict,      |
| optional dir_width) -> zero-padded to byte boundary                     |
+-------------------------------------------------------------------------+
| Optional SmoothKnot U8 packet (present iff ChunkLossySpec = SmoothKnot) |
+-------------------------------------------------------------------------+
| Tile Byte-Length Directory (present iff num_tiles >= 2):                |
|   num_tiles entries of 1 byte (U8: len-1), 2 bytes (U16 LE), or 4B (U32)|
+-------------------------------------------------------------------------+
| Byte-aligned Tile 0 | Tile 1 | ... | Tile (num_tiles - 1)               |
+-------------------------------------------------------------------------+
```

### 3.1 Data Type Header (`dtype`)
After the 8-byte magic `"LPCodec2"`, `dtype` is encoded as:

- `0..=11` (`4` bits): standard power-of-two types:
  `0 = int8`, `1 = uint8`, `2 = int16`, `3 = uint16`, `4 = int32`, `5 = uint32`, `6 = int64`, `7 = uint64`, `8 = float32`, `9 = float64`, `10 = float16` (IEEE 754 binary16), `11 = bfloat16`.
- `12` (`4` bits) + `6`-bit `w - 1`: signed narrow integer `IntBits(w)` (`w in 1..=63`, e.g., `int4`, `int12`, `int24`; canonicalized to `int8/16/32` if `w in {8, 16, 32}`).
- `13` (`4` bits) + `6`-bit `w - 1`: unsigned narrow integer `UintBits(w)` (`w in 1..=63`, e.g., `uint1`, `uint4`, `uint12`).
- `14..=15`: reserved (`UnsupportedDtype`).

### 3.2 `ndim`, Raw Chunk Bypass & Forward-Extendability Envelope
1. **`ndim` (`4` bits):** Number of array dimensions $`m \in \{0, \dots, 15\}`$.
2. **`chunk_is_raw` (`1` bit):**
    - When `1` (**raw chunk bypass**, guaranteeing worst-case incompressible output stays within a tiny header of raw input size):
        - Read `extension_envelope` (§3.2.3),
        - Read $m$ dimensions `shape[0..m]` via `unsigned_subexp(D_d, k = 10, W = 32)`,
        - Zero-pad to byte boundary, followed by `ceil(num_elems * bit_width / 8)` LSB-packed raw element bytes (with unused high bits in the final byte of sub-byte arrays required to be `0`).
3. **`has_ext` (`1` bit, reserved future-proofing gate):**
    - `0`: Standard Revision-`0` chunk (**1 bit total**).
    - `1`: Reserved for future revisions. A Revision-`0` decoder MUST immediately reject the chunk with `UnsupportedExtension` (see §1.2 for a non-normative note on how future revisions could structure `has_ext = 1` if ever needed).

### 3.3 Missing Data (`nodata`), Lossy/Dither Header, Shapes & Directory
When `chunk_is_raw == 0`:

1. **`nodata` (`2` bits):**
    - `0`: No missing-data sentinel (`nodata = None`).
    - `1`: Exact bit-pattern sentinel `Bits(raw)` (`bit_width` bits follow).
    - `2`: All IEEE 754 `NaN` values are missing data (`FloatNaN`, valid on float types; non-canonical `NaN` payloads are still preserved bit-exact in lossless mode).
2. **`lossy_enabled` (`1` bit):**
    - If `lossy_enabled == 1`:
        - `has_chunk_key` (`1` bit): if `1`, read four 32-bit little-endian words `chunk_key[0..4]` (`128` bits for `Threefry-4x32-12` subtractive dithering) followed by `1`-bit `allow_lossy_bg` (`1` only when exact-zero background preservation is enabled alongside dithering; when `has_chunk_key == 0`, `allow_lossy_bg` is implicitly `true`).
        - `valid_range`: `0` (`1` bit) if unbounded, else `1` + `2`-bit `(has_min, has_max)` mask (`1..=3`) + `min_raw` / `max_raw` (`bit_width` bits each), clamping every reconstructed finite non-categorical sample into `[min, max]` using integer comparisons.
        - `lossy_is_exact` (`1` bit):
            - `0`: Standard lossy chunk — §3.3.4 reads `ChunkLossySpec` after `plan`.
            - `1`: **Exact lossless payload inside the lossy envelope** (`lossy_spec = None`, emitted automatically whenever lossless tile coding uses fewer bytes than the lossy candidate while preserving `chunk_key` and `valid_range` in the chunk header). If `dtype` is an integer type, also read `1`-bit `has_chunk_int_mult` (plus `chunk_int_mult = unsigned_subexp(k = 4, W = 64) + 2` if `1`), matching `lossy_enabled == 0`.
    - If `lossy_enabled == 0` and `dtype` is an integer type:
        - `has_chunk_int_mult` (`1` bit): if `1`, read `chunk_int_mult = unsigned_subexp(k = 4, W = 64) + 2`, an optional chunk-wide greatest-common-divisor factor (such as `1,000` or `1,000,000` on nanosecond timestamps) that tiles can reference in `1` bit instead of repeating a 36-bit factor header.
3. **Compact `shape`, `sc_shape`, and Axis Plan (`plan`):**
    - `shape[0..m]`: each $D_d$ encoded via `unsigned_subexp(D_d, k = 10, W = 32)` (`11` bits for dimensions `< 1,024`, `17` bits for `< 32,768`).
    - `single_tile` (`1` bit): if `1`, `sc_shape = shape` (`1` tile covers the entire chunk, spending **0 bits** on `sc_shape`). If `0`, read `sc_shape[0..m]` via `unsigned_subexp(S_d - 1, k = 8, W = 32)`.
    - `plan`: if $m \le 1$, the axis plan is implicitly identity (`0` bits). If $m \ge 2$, read `1`-bit `is_canonical_plan`: `1` means identity axis order `[0, 1, ..., m-1]` with unflattened groups `[1, ..., 1]`; `0` reads `perm[0..m]` (`4` bits each), `num_groups` (`4` bits), and `groups[0..num_groups]` (`4` bits each, summing to $m$).
4. **`ChunkLossySpec` (present iff `lossy_enabled == 1` and `lossy_is_exact == 0`, `3`-bit tag):**
    - `0` (`IntUniform`): uniform odd integer step `step = 2 * (unsigned_subexp(k = 2, W = 63) + 1) + 1` (`|x̂ - x| <= (step - 1)/2`).
    - `1` (`FloatAbsUniform`): dyadic float sub-step `scale_sub_bits` (`bit_width` bits) + `4`-bit `b_bits - 1` (`step = 2^{b_bits + 1} * scale_sub`).
    - `2` (`FloatRel`): `6`-bit `keepbits` + `1`-bit `unsigned_zero` ($`|\hat{x} - x| \le |x| / (2^{\text{keepbits} + 1} + 1)`$). By default, `DitherMode::Auto` writes `has_chunk_key = 0` on `FloatRel` (clean trailing mantissa zeros, coded via lossless `Lp` on pre-rounded floats); `DitherMode::AutoWithRelative` / `SeededWithRelative` sets `has_chunk_key = 1` and applies pure-integer significand subtractive dither (`drop = m - keepbits` low bits + 1-bit random tie-breaker $`\text{tie}_b = (r_{64} \gg 56) \mathbin{\&} 1`$, carrying/borrowing across power-of-two exponent binades and bypassing subnormal/overflow-adjacent exponents `exp < 2` or `exp >= exp_mask - 1`, with rare binade-edge bound violations routed through `pt_words`).
    - `3` (`FloatShotCompand`): continuous $C^0$ read-plus-shot-noise companding (`scale_sub_bits`, `b_bits`, `keepbits`, `q_knee`). With $`u_{\text{odd}} = 2(r_{64} \gg (64 - b)) + 1 - 2^b`$ (`0` if undithered), $`\text{num} = (q \ll (b + 1)) - u_{\text{odd}}`$, $`\text{knee\_num} = q_{\text{knee}} \ll (b + 1)`$, and $`x_{\text{knee\_raw}} = \text{soft\_ieee\_mul\_i64}(\text{knee\_num}, \text{scale\_sub\_bits}) \mathbin{\&} \text{mag\_mask}`$:
        - Inside the uniform read-noise region ($`|\text{num}| \le \text{knee\_num}`$): reconstruct via `soft_ieee_mul_i64(num, scale_sub_bits)`.
        - Above the knee ($`|\text{num}| > \text{knee\_num}`$, logarithmic shot-noise region): shift $`\text{excess} = |\text{num}| - \text{knee\_num}`$ by $`\text{drop} - (b + 1)`$ (`drop = m - keepbits`, left if positive, right if negative), add directly onto the IEEE 754 unsigned magnitude bits `x_knee_raw` (clamping at `max_finite_mag`), and restore the sign of `num`.
    - `4` / `5` (`ExactSlicesInt` / `ExactSlicesFloat`): exact per-band/per-channel 1D step table along one axis (such as multi-band instruments or `TESSERA v2` Matryoshka prefixes).
    - `6` / `7` (`SmoothKnotInt` / `SmoothKnotFloat`): continuous $C^0$ multilinear `1/16`-octave (`Q4`) knot grid whose `uint8` knot levels are stored in a nested lossless `uint8` `LPCodec2` packet (`knot_pkt`, forbidden from setting `lossy_enabled = 1` so nesting depth is at most `1`) immediately after the aligned chunk header. Each axis selects a `2`-bit `AxisKnotMode` (`0` = `Broadcast` (`1` knot), `1` = `ExactSlice` (`D_d` knots), `2` = `SmoothM8` (knot every `8` samples), `3` = `SmoothM16` (knot every `16` samples)), evaluating local level $`L(\mathbf{i}) = \lfloor (\sum \text{weighted corner knots}) / 2^{\text{total\_shift}} \rfloor`$. Integer steps map $L$ monotonically via piecewise `int_q4_step` (`1` at $L = 0$, linear odd steps below $L = 32$ when `base_half <= 1`, and `1/16`-octave scaling above); floating-point sub-steps map $L$ with zero floating-point ops via IEEE 754 bit addition:

      $`\displaystyle \text{float\_q4\_sbits}(\text{base\_sbits}, L) = \min\!\left(\text{base\_sbits} + (L \ll (m - 4)),\; \text{max\_normal}\right).`$
5. **`ChunkCategoricalDict` (`1` bit):**
    - `0`: None.
    - `1`: `is_semantic_protected` (`1` bit) + `dict_len = unsigned_subexp(k = 4, W = 12) + 1` (`1..=4,096`) + `dict_len` strictly ascending raw values, allowing multi-tile segmentation maps (such as the 671-region Allen Mouse Brain atlas) to store unordered ontology IDs once per chunk and protecting categorical codes from lossy rounding collisions.
6. **Tile Byte-Length Directory (`num_tiles >= 2`):**
    - Prefix code selects entry width: `0` (`1` bit) = `U16` (`2` bytes/tile LE), `10` (`2` bits) = `U8` (`1` byte/tile storing `byte_len - 1` for `1..=256` bytes), `11` (`2` bits) = `U32` (`4` bytes/tile LE).
    - Zero-pad chunk header to a byte boundary, append optional `knot_pkt`, append `num_tiles` directory entries (omitted when `num_tiles <= 1`), and append each byte-aligned tile. Because every tile's byte offset is known upfront from the directory, readers can decode any 2D/3D/4D bounding box via HTTP `Range` requests or across $T$ CPU threads with bit-identical results.

---

## 4. Sub-Chunk (Tile) Modes & Payload Grammar

For tile $t$, its clipped shape is `clipped[d] = min(sc_shape[d], shape[d] - origin[d])` with $n = \prod_d \text{clipped}[d]$ elements, reordered by `plan` into effective shape `eff_shape`.

### 4.1 Conditional Sub-Chunk Mode Prefix (`sc_mode`)
Because impossible modes (`AllNodata` on a chunk with `nodata = None`) should never consume code space, `sc_mode` uses a prefix tree conditioned on `chunk_has_nodata = (nodata != None)`:

| Mode | Prefix (`nodata = None`) | Prefix (`nodata != None`) | Meaning |
|---|---|---|---|
| `Lp` | `0` (`1` bit) | `0` (`1` bit) | Multi-dimensional prediction (lossless cascade or lossy lattice) |
| `Constant` | `10` (`2` bits) | `10` (`2` bits) | All valid elements in tile share one raw bit pattern |
| `AllNodata` | *(impossible)* | `110` (`3` bits) | Every element in tile is missing (`nodata`) |
| `Palette` | `110` (`3` bits) | `1110` (`4` bits) | Categorical lookup table (`2..=256` symbols) + Gray or 3D neighbor-match indices |
| `Raw` | `111` (`3` bits, `0x07`) | `1111` (`4` bits) | Zero-padded to byte boundary + `ceil(n * bit_width / 8)` raw packed bytes |

Whenever `chunk_has_nodata` is `false`, per-tile `has_nodata` flags inside `Constant`, `Palette`, and `Lp` are **omitted (`0` bits)**.

### 4.1.1 `Palette` Sub-Chunk & Ordered Dictionary Subset Coding (`rev0_categorical`)
A `Palette` tile encodes $`K \in \{2, \dots, 256\}`$ unordered active symbols:

1. **Optional `nodata_valid` mask** (iff `chunk_has_nodata`, via §2.4).
2. **Active symbol table:** Either $K$ inline raw values (when no `ChunkCategoricalDict` is present) or an ordered subset of `ChunkCategoricalDict` (`decode_ordered_dict_subset`):
    - For $K = 1$: one truncated-binary index in `0..dict_len`.
    - For $K \ge 2$: first index + $K - 1$ strictly ascending gap deltas (`unsigned_subexp`), followed by `1`-bit `is_identity_order` (`1` = keep sorted dictionary order; `0` = decode a **Lehmer-code permutation** via `truncated_binary` picks from the shrinking sorted pool to restore frequency-sorted rank order).
3. **N-D index grid (`decode_nd_index_grid`):**
    - When $`K \le 32`$, a `1`-bit flag selects between **Gray-coded bit-planes** (`0`) and **3D causal neighbor-match coding** (`1`); for $K > 32$, 3D neighbor-match is implicit (`0` bits).
    - **Gray bit-plane mode:** Reads $`\lceil \log_2 K \rceil`$ boolean planes via §2.4 (`decode_mask`, letting stride-XOR + RLC exploit spatial runs) and un-Grays each valid element via $`g \oplus (g \gg 1) \oplus (g \gg 2) \oplus (g \gg 3) \oplus (g \gg 4)`$.
    - **3D causal neighbor-match mode:** Reads a horizontal `same_left` run mask via §2.4 (carrying runs across row starts and missing-data holes). At every valid element not copied from `left`, emits `1`-bit match flags against distinct causal `above` and `prev_slice` neighbors when present; on a mismatch, excludes the `1`–`3` distinct causal neighbor symbols from the remaining alphabet $`\text{rem\_alpha} = K - n_{\text{excl}}`$ (`0` bits when `rem_alpha == 1`), coding the residual rank in `0..rem_alpha` via either `truncated_binary` or frequency-sorted `Dual(Subexp | UnsignedRice+Esc16)`.

### 4.2 Lossless `Lp` Sub-Chunk (`decode_subchunk_lp_body`)
1. Optional `has_nodata` + 2D/N-D run-length/XOR validity mask (`nodata_valid`, iff `chunk_has_nodata`), plus optional semantic categorical overlay mask/indices (iff `cat_dict` has `is_semantic_protected = true`).
2. `has_bg` (`1` bit): if `1`, reads a dominant or exact-zero background raw value (`bit_width` bits) and foreground mask.
3. Pre-transform:
    - **Floating-point types (`FloatTransformMeta`):**
        - `0` (`1` bit): order-preserving sign-magnitude map with `1`-bit `has_tz` (trailing-zero strip count `tz - 1` if `1`) and `1`-bit `has_emin` (minimum nonzero exponent squeeze if `1`) — **`3` bits total** on standard floats!
        - `10` (`2` bits): sign-split median-centered magnitude (`SignSplitCenteredMag`) for speckle/bipolar fields.
        - `110` (`3` bits): integer-emulated decimal scaling (`DecimalScale`, reading `scale_bits`, `eff_width`, `all_ulp_zero`, and reconstructing each sample via `soft_ieee_mul_i64(q, scale_bits)` — exact 128-bit integer significand multiplication with IEEE 754 round-ties-to-even — plus a signed ULP-difference residual stream when `all_ulp_zero == 0`).
    - **Integer types (`IntMult`):** `has_gcd` (`1` bit): if `1`, reads `base = vals[first_valid]` (`eff_width` bits), `q_width - 2 = unsigned_subexp(k = 3, W = 6)`, and either `1`-bit `use_chunk_mult = 1` (when `chunk_int_mult` is present and matches) or `mult - 2 = unsigned_subexp(k = 4, W = 64)`. When `eff_valid[0]` is `true`, `q[0] == 0` identically so the `0D` corner anchor is omitted (`0` bits).
4. Optional `1`-bit `ShortGapKalman` flag (present iff the tile contains missing/categorical holes; `0` = `ZeroReset` resets predictor lag history to `0` at physical boundaries such as coastlines and swaths, `1` = `ShortGapKalman` bridges isolated `1`–`2`-sample detector dropouts without running an online covariance matrix):
    - **During a short gap ($`G \in \{1, 2\}`$ missing samples):** Both differenced (`DeltaAr2Rev0State`) and non-differenced (`Ar2Rev0State`) passes coast forward open-loop using a truncating-toward-zero `Q4` prediction (damping the unit root `(16, 0)` to $`c_{1,\text{eff}} = 15`$):

      $`\displaystyle \hat{v}_{\text{trunc}} = \mathrm{sat}_W\!\left(\mathrm{trunc}\!\left(\frac{c_{1,\text{eff}} v_1 + c_2 v_2}{16}\right)\right)`$

      (skipped when $`v_1 = v_2 = 0`$). Differenced passes save `pre_gap_level` on entering a gap, advance $`\text{level} \leftarrow \mathrm{sat}_W(\text{level} + \hat{d}_{\text{trunc}})`$, and shift $`(d_1, d_2) \leftarrow (\hat{d}_{\text{trunc}}, d_1)`$; non-differenced passes shift $`(x_1, x_2) \leftarrow (\hat{x}_{\text{trunc}}, x_1)`$. As soon as $`G \ge 3`$, state snaps back to `ZeroReset` ($`\text{level} = \text{pre\_gap\_level}`$, lags = `(0, 0)`, lag count = `0`).
    - **Re-entry at the first valid sample after $`G \in \{1, 2\}`$:**
        - **Non-differenced (`Ar2Rev0State`):** Sets $`(x_1, x_2) \leftarrow (\text{sample},\, \tilde{x}_1)`$ where for $`G = 1`$, $`\tilde{x}_1`$ applies the exact closed-form 1-step Kalman back-smoothing update from the re-entry innovation $`v_t = \text{residual}`$ (for an `AR(2)` process with one missing sample, the unknown noise variance cancels out):

          $`\displaystyle \tilde{x}_1 = \mathrm{sat}_W\!\left(x_1 + \mathrm{trunc}\!\left(\frac{16 c_1\, v_t}{256 + c_1^2}\right)\right)`$

          and for $`G = 2`$, $`\tilde{x}_1`$ uses the stationary lag-1 conditional expectation $`\tilde{x}_1 = \mathrm{sat}_W(\mathrm{trunc}(c_1 \cdot \text{sample} / \max(16 - c_2, 1)))`$.
        - **Differenced (`DeltaAr2Rev0State`):** Distributes the accumulated innovation evenly across the $`G + 1`$ steps: $`d_1 \leftarrow \mathrm{sat}_W(\hat{d} + \mathrm{trunc}(v_t / (G + 1)))`$, $`d_2 \leftarrow \text{old } d_1`$, $`\text{level} \leftarrow \text{sample}`$.
5. **Multi-dimensional single-difference cascade (`Pass 0 .. m-1`):**
    - **Single-difference rule:** First-order wrapping differences ($1 - z^{-1}$) are taken **at most once** along each axis path (`undiff` anchor peel), while already-differentiated interior layers use pure non-differenced `Q4` 2-step linear prediction (`AR(2)`) or trailing-axis cross-channel reference scaling (`ChannelRef`, `slice[c] - ((g * slice[ref_c] + 8) >> 4)` for `0 <= ref_c < c`).
    - **Schur–Cohn `c2`-first `Q4` `(c1, c2)` coding:** `0` (`1` bit) if `(c1, c2) == (0, 0)`, else `1` + `signed_subexp(c2, k = 3, W = 5)` (`c2 in -15..=15`); if `c2 == 15`, `c1 = 0` (`0` bits), else `w1 = clamp(33 - clz32(15 - c2), 2, 6)` and `signed_subexp(c1 - 1, k = min(w1 - 1, 4), W = w1)`, bijectively covering the discrete stability triangle (`|c1| <= 15 - c2` plus `(16, 0)`).
    - **Division-free 1-sample row startup (`STEPDOWN_RECIP_31B`):** On the first 1-lag step of each fiber (row index `1` or immediately after a missing-data gap), the 2-step predictor steps down to `a1 = round(c1 * STEPDOWN_RECIP_31B[c2 + 15] / 32)` using a 31-byte lookup table and `0` header bits.
    - **Layer entropy coding:** `1`-bit `is_sparse` (`11` = `2`-bit all-zero layer; `10` = sparse mask + shifted nonzeros; `0` = dense), followed by `slice_mode` (`Single`, `LastAxis`, or `FirstAxis` per-slice `k[c]` with `1`-bit `dk == 0` delta shortcut), `1`-bit `use_rice` (`Subexp(k)` vs. `Rice(k)+Esc16`), and the coded residuals.

### 4.3 Lossy `Lp` Sub-Chunk & Closed-Loop `Threefry-4x32-12` Dither Conditioning
Whether an `Lp` tile inside a lossy chunk uses the lossy lattice decoder is **100% determined by the chunk header** (`0` per-tile mode bits: `true` for all `ChunkLossySpec` modes except undithered `FloatRel` bit-rounding, which uses lossless `Lp` on pre-rounded floats):

1. Optional `has_nodata` (iff `chunk_has_nodata`), optional `has_bg` (iff `allow_lossy_bg` in chunk header — **`0` bits on standard dithered chunks**), and `1`-bit `has_outliers` (mask + raw `pt_words` for `±Inf`, out-of-range spikes, or collisions with `nodata`/categorical codes).
2. **`Threefry-4x32-12` chunk-global subtractive dither:** For each element with chunk-global flat index $I_{\text{global}}$, counter block `(I_global >> 1)` generates two 64-bit random words `r64` via 12 rounds of `Threefry-4x32` keyed by `chunk_key`:
    - **Odd-step integer dither (`IntUniform` / `ExactSlicesInt` / `SmoothKnotInt`, step $`s = 2k + 1 \ge 3`$):** Division-free `mulhi64` mapping $`d = \lfloor (r_{64} \cdot s) / 2^{64} \rfloor - k \in [-k, +k]`$, giving exact discrete uniform zero-bias dither on the integer grid.
    - **Dyadic float dither (`FloatAbsUniform` / `FloatShotCompand` / `ExactSlicesFloat` / `SmoothKnotFloat`):** Uses odd numerators $`u_{\text{odd}} = 2 d + 1 - 2^b \in [-(2^b - 1),\, +(2^b - 1)]`$ (`1 <= b <= 16`) so complementing all random bits ($`r_{64} \leftrightarrow \lnot r_{64}`$) negates $U_i$ identically (**exact antithetic symmetry** and exact zero mean).
3. **`is_dither_cond` (`1` bit):**
    - `0`: `6`-bit `q_width - 2` + integer LP cascade (§4.2.5) on quantized indices $q$.
    - `1`: **Closed-loop `Q8` N-D dither-conditioned predictor (`decode_dither_cond_payload`):**
        - **DC offset:** `dc_is_perslice` (`1` bit, omitted on `1D`/tiny tiles) + `scalar_dc` (`0` = `1` bit when `dc == 0`, else `1` + `signed_subexp(shifted_dc, k = 4, W = 64)`).
        - **Per-axis product predictor (`Q8` = $1/256$-step precision, single final rounding):** `1`-bit `has_any_ext` + per-axis `Zero` (`0`), `Q4 AR(2)` (`c2`-first Schur–Cohn including `(32, -16)`), or `EMA(m)` ($`m \in \{1, 2, 3\}`$: fixed-gain steady-state 1D local-level Kalman smoother $`s_t = s_{t-1} + \lfloor(\tilde{y}_t - s_{t-1} + 2^{m-1}) / 2^m\rfloor`$, saturating in 64-bit integers) evaluated on dither-subtracted reconstructions $`\tilde{y}_{<i} = 256 q_{<i} - u_{Q8,<i}`$. On variable-step `Q4` float chunks (`ExactSlicesFloat` / `SmoothKnotFloat`), prediction runs in a shared fine base-step coordinate frame and converts back to each element's local step $`(k, r) = (u \gg 4,\; u \mathbin{\&} 15)`$ without integer division via a 16-entry `Q24` reciprocal table (`inv_16_plus_r_q24[r] = round(2^{24} / (16 + r))`) and arithmetic right shift by `24 + k`.
        - **Conditional `r_mode` prefix (before `eff_w`):**
            - `0` (`1` bit): `Dense` (`1`-bit `use_rice` + `unsigned_subexp(eff_w - 2, k = 2, W = 6)` + `k_dense` + residuals).
            - `10` (`2` bits): **`PIPE` 3-band dither-distance conditional coder** (`unsigned_subexp(pipe_eff_w - 2, 2, 6)`, `1`-bit `tau == 128` or `1 + 7`-bit `tau`, three `1`-bit-empty-gated band bit lengths with adaptive `k_len`, and three boundary-distance bands `d_bound in [0..8]`, `[9..32]`, `[33..128]` with nearest-boundary sign orientation).
            - `110` (`PerSliceK` on multi-slice tiles, or `SparseMask` on `1D` tiles), `1110` (`SparseMask`), and `1111`/`111` (`AllZero` — **`0` `eff_w` bits**).
4. **Foreground range clamping, 1-unit undithered `nodata` / `categorical_values` non-collision nudge, and reader-side `out_dtype` `nodata` preservation:**
    - Every decoded foreground sample (`!outlier_mask[i]`) is clamped into `valid_range` using integer comparisons (`clamp_raw_to_valid_range`).
    - When `has_chunk_key == 0` (undithered lossy mode, where unshifted lattice points such as `q = 0` can coincide with an in-band scalar `nodata` or semantic-protected `categorical_values` code), if the clamped foreground value collides with `nodata` or a semantic-protected `categorical_values` entry, the decoder deterministically nudges it to the nearest non-colliding representable value inside `valid_range` (`+1` / `+1 ULP` first, then `-1` / `-1 ULP`, stepping past any adjacent protected categorical codes, never emitting `-0.0`). On the encoder side, `choose_int_lattice_q` and `choose_float_lattice_q` evaluate the exact post-nudge reconstruction against `max_error`, routing any rare boundary sample where the nudged level would exceed `max_error` via `pt_words` so strict `|x_hat - x| <= max_error`, bidirectional `nodata`/`categorical_values` isolation, and `0.000000`-drift `reencode_preserving_dither` all hold simultaneously with zero step-shrinking or `pt_words` dead-zone overhead.
    - When converting to a caller-requested `out_dtype` on the fly (`decode_array_as`, `cast_raw_element`), if `nodata = Bits(nd_raw)` and `!(nodata_to_nan && out_dtype.is_float())` with `src_dtype != out_dtype`, `nodata` maps deterministically to `dst_nd` (using `Truncate` when `rounding == Truncate` and `NearestEven` otherwise, so `RoundingMode::Stochastic` never jitters missing-data masks), while any finite non-`nodata` element whose converted value collides with non-`NaN` `dst_nd` (including `-0.0` vs. `+0.0` when `dst_nd == +0.0`) steps 1 LSB / 1 ULP away (`nodata -> dst_nd` and `other -> != dst_nd`). When `RoundingMode::Stochastic { seed }` is used, each tile derives its deterministic `Threefry-4x32-12` key via `derive_subchunk_key(seed, tile_id)` (with domain separator `0x4C50_4431` `"LPD1"`) and tile-local element index — guaranteeing bit-for-bit identity between full-chunk and partial box reads on a fixed chunk tiling (note that unlike write-time chunk-global dither, re-tiling a chunk changes `tile_id` and therefore the reader-side stochastic rounding stream).

---

## 5. Minimal `LPCodec-Micro` Packet Example (`RV32IMAC` / C99, `1..=32`-Bit Sensors)

A microcontroller sensor node without floating-point hardware or heap memory ([`crates/lpcodec-micro`](../crates/lpcodec-micro/src/lib.rs) and [`lpcodec_micro.h`](../crates/lpcodec-micro/include/lpcodec_micro.h), `4,946`–`12,685` bytes of `RV32IMAC` machine code) emits valid `LPCodec2` sub-chunks and chunks directly across **any `1..=32`-bit signed or unsigned sensor bit depth** (`I8/U8/I16/U16/I32/U32` plus `IntBits(W)` / `UintBits(W)`, e.g., `6`-bit vision/comparator sensors, `10`/`12`/`14`-bit SAR ADCs, and `24`-bit `I2S` acoustic streams, from either LSB-packed bytes or unpacked `i32` ADC buffers via `encode_chunk_i32` / `lpc_micro_encode_chunk_i32`):

- **Constant packet (`all samples == v`):** `2`-bit `10` (`ScMode::Constant`) + `W`-bit `v`, zero-padded (`2`–`5` bytes total).
- **Incompressible packet:** `1` byte `0x07` (`ScMode::Raw` `111` zero-padded) + `ceil(N * W / 8)` LSB-packed raw bytes (`25%` smaller worst case for `6`-bit vs. `8`-bit or `12`-bit vs. `16`-bit).
- **Predicted `Lp` packet (`step == 1`):** `0` (`ScMode::Lp`) + `00` (`has_bg = 0, has_int_gcd = 0`) + Pass-0 `use_delta = 1` + `(c1, c2)` + corner `x[0]` (`W` bits) + `is_sparse = 0` + `use_rice = 0` + `k` (`ceil(log2 W)` bits) + `Subexp(k)` $W$-bit residuals.
- **Cloud gateway ingest (`mux_subchunks_to_chunk`):** Concatenates $K$ radio packets behind one `12`–`15`-byte `b"LPCodec2"` chunk header and a 1-byte-per-packet `U8` directory (`len <= 256` B) with **zero decompression or re-encoding**.
