# lpcodec-wasm

Zero-dependency WebAssembly (`wasm32-unknown-unknown`) package and [`zarrita`](https://github.com/manzt/zarrita.js) Zarr v3 plugin for **`"LPCodec2"`** (`"lpcodec"`) — enabling browser-based scientific Zarr v3 viewers, Web Workers, and Node/Deno/Bun apps to decode (including HTTP range-request sub-chunk partial reads) and encode `"LPCodec2"` chunks.

> **Format Status (`"LPCodec2"` / `"lpcodec"`):** Bitstreams carry the frozen 8-byte magic `b"LPCodec2"` and register in Zarr v3 under `"lpcodec"` (`https://github.com/hamk-uas/LPCodec#lpcodec-v2`). For an evaluation-only `LPCodec1` (`v0.5.0`) implementation, see commit [`7d9fe95fb8fd2be2cdaf255e55f33503fce1348f`](https://github.com/OlliNiemitalo/LPCodec/commit/7d9fe95fb8fd2be2cdaf255e55f33503fce1348f) on `lpcodec1`.

## Quick Start with `zarrita` (Browser / Vite / Next.js / Node)

```sh
npm install lpcodec-wasm zarrita
```

```ts
import * as zarr from "zarrita";
import { registerLpcodec, get, getSubchunkBox, slice } from "lpcodec-wasm/zarrita";

// 1. Register "lpcodec" in zarrita's Zarr v3 codec registry (WASM loads lazily on first read)
registerLpcodec(zarr.registry);

const store = new zarr.FetchStore("https://example.org/tropomi_ch4.zarr");
const arr = await zarr.open(store, { kind: "array" });

// 2. Drop-in array-level `get(arr, selection, options)` — automatically splits selections across
//    chunks / `sharding_indexed` outer shards, uses sub-chunk HTTP Range reads (plus a 64 KiB
//    single-RTT fast path on small sharded inner chunks), squeezes integer-indexed axes, and
//    delegates non-"lpcodec" coordinate arrays transparently to `zarrita.get`:
const dayPatch = await get(arr, [120, slice(64, 128), slice(128, 256)]);

// 3. Lower-level single-chunk / single-shard sub-chunk box read (e.g. on `[16, 600, 900]` outer shards,
//    global day 120 = 7 * 16 + 8 lies in shard `[7, 0, 0]` at local offset `[8, 64, 128]`):
const box = await getSubchunkBox(arr, [7, 0, 0], [8, 64, 128], [1, 64, 128], {
  outDtype: "float16",
  saturateOverflow: true,
});
console.log(box.shape, box.tilesFetched, box.totalBytes, box.data);

// 4. Bounded-memory tile streaming (reuses a single WASM tile buffer across callbacks, e.g. for WebGPU/WebGL2):
import { iterSubchunkBox } from "lpcodec-wasm/zarrita";
await iterSubchunkBox(arr, [0, 0, 0], [0, 0, 0], [4, 128, 128], (sc) => {
  // sc.data is a TypedArray view of shape sc.shape at sc.boxOffset
}, { outDtype: "float32", nodataToNan: true });
```

Custom CSP / explicit WASM asset URLs are exported cleanly via `"lpcodec-wasm/lpcodec_wasm.wasm"` and `"lpcodec-wasm/lpcodec_wasm_decode.wasm"` (e.g. `import decodeWasmUrl from "lpcodec-wasm/lpcodec_wasm_decode.wasm?url"; registerLpcodecDecode(zarr.registry, { wasmInput: decodeWasmUrl });`), with zero Node.js built-ins imported in browser or Web Worker bundles. Use `inspectZarrCodec(arr)` to read back the full `"lpcodec"` compression options stored in `zarr.json` (unsharded or `sharding_indexed`).

## Minimal Bundle Size & Decode-Only Subpaths (`~154 KiB` gzipped)

`lpcodec-wasm` ships two stripped, LTO-compacted WebAssembly binaries (with `0 B` of GPU code):

- **`lpcodec_wasm_decode.wasm` (`430.9 KiB` raw / `154.1 KiB` gzipped):** Full Revision-`0` decoder, `outDtype` conversion, and HTTP `Range` sub-chunk partial-box reader.
- **`lpcodec_wasm.wasm` (`1,584.5 KiB` raw / `549.6 KiB` gzipped):** Full workstation encoder + decoder + zero-transcode muxer + zero-drift re-encoder.

Even when importing `"lpcodec-wasm"` or `"lpcodec-wasm/zarrita"`, read operations (`decode`, `readSubchunkBox`, `get`, `getSubchunkBox`, `LpcodecZarritaCodec.decode`) **lazily fetch only `lpcodec_wasm_decode.wasm` over HTTP** and upgrade to `lpcodec_wasm.wasm` only if an `encode` API is called. Read-only browser viewers that want bundlers (Vite, Rollup, Webpack, esbuild) to omit encoder JS and `lpcodec_wasm.wasm` from `dist/` altogether can import the dedicated decode-only entry points:

```ts
import * as zarr from "zarrita";
import { registerLpcodecDecode, get, slice } from "lpcodec-wasm/zarrita-decode";
// Or direct chunk / HTTP Range decoding without zarrita:
import { decode, readSubchunkBox } from "lpcodec-wasm/decode";

registerLpcodecDecode(zarr.registry);
const arr = await zarr.open(new zarr.FetchStore("https://example.org/cube.zarr"), { kind: "array" });
const patch = await get(arr, [0, slice(0, 128), slice(0, 128)]);
```

## Direct Buffer API

```ts
import { decode, encode } from "lpcodec-wasm";

const samples = new Float32Array(64 * 64);
samples.fill(Number.NaN, 0, 64);

const encoded = await encode(samples, "float32", [64, 64], {
  nodata: "nan",
  tolerance: { mode: "noise_sigma", noise_sigma: 0.8, step_over_sigma: 1.0 },
  subchunkShape: [16, 16],
});

const decoded = await decode(encoded);
// decoded.data -> Float32Array(4096), decoded.shape -> [64, 64]

// Pointwise relative error (e.g. 10 mantissa keepbits = float16 precision without 5-bit exponent overflow,
// or `{ mode: "relative_max_error", max_rel_error: 1e-3 }` / `{ mode: "relative_db", max_error_db: 0.05 }`):
const relEncoded = await encode(samples, "float32", [64, 64], {
  nodata: "nan",
  tolerance: { mode: "relative_keepbits", keepbits: 10 },
  dither: "auto_with_relative",
});
```

## Choosing `outDtype`, Rounding & Tile Streaming in Browsers

- **`outDtype` (`decode`, `readSubchunkBox`, `getSubchunkBox`):** Converts chunks inside WASM sub-chunk scratch without allocating full-chunk `float64`/`float32` buffers (`bfloat16` returns a `Uint16Array` of raw `BF16` bit patterns; `float16` returns `Float16Array` where supported or `Uint16Array`).
    - `rounding: "nearest_even"` *(default)* minimizes MSE; `rounding: { mode: "stochastic", seed }` (or `"stochastic"`) avoids rounding bias before spatial averaging; `saturateOverflow: true` clamps finite overflow to `±MAX_FINITE` (preserving stored `±Inf` sentinels); and `nodataToNan: true` maps integer sentinels directly to `NaN`.
- **`decodeSubchunks` / `iterSubchunkBox`:** Reuses a **single WASM tile buffer** across callbacks — use for WebGPU `writeBuffer`, WebGL2 `texSubImage2D`, or custom client-side reductions/search without hitting browser TypedArray/WASM heap limits.

## Building from Source

```sh
python3 scripts/build_wasm.py
```

This builds and strips both `crates/lpcodec-wasm/pkg/lpcodec_wasm_decode.wasm` (`--no-default-features`) and `crates/lpcodec-wasm/pkg/lpcodec_wasm.wasm` using the workspace `wasm-release` profile (`opt-level = "s"`, `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`).

Prebuilt packages are published to npm (`npm install lpcodec-wasm`). For `lpcodec-wasm-<version>.tgz` tarballs, see [HAMK's releases](https://github.com/hamk-uas/LPCodec/releases) for follow-up releases or the [original LPCodec1 v0.5.0 release](https://github.com/OlliNiemitalo/LPCodec/releases/tag/v0.5.0) for legacy packages.

### Publishing to npm (maintainers)

The [tagged release workflow](../../.github/workflows/release.yml) can publish `lpcodec-wasm` without a stored token. Configure [npm Trusted Publishing](https://docs.npmjs.com/trusted-publishers/) for `hamk-uas/LPCodec`, workflow `release.yml`, with no environment and `npm publish` allowed. Set the GitHub Actions repository variable `ENABLE_NPM_PUBLISH` to `true` and leave `NPM_TOKEN` unset.

If the GitHub release already exists but its npm publish failed, go to **Actions → Release → Run workflow**, select `main`, and enter the existing version tag (for example, `v2.0.1`) in `npm_release_tag`. This verifies the release tarball against `SHA256SUMS.txt` and publishes it using Trusted Publishing without rebuilding or rerunning the other registry jobs. The recovery run does not attach build provenance because it did not build the tarball.

## License

Licensed under the [Apache License, Version 2.0](https://github.com/hamk-uas/LPCodec/blob/main/LICENSE).
