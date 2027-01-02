import type { WasmInitInput } from "./index.js";
import type {
  LpcodecGetResult,
  LpcodecZarrCodecInfo,
  LpcodecZarritaGetOptions,
  RangeReadableStore,
  ZarritaLikeChunk,
  ZarritaLikeChunkMeta,
  ZarritaSlice,
} from "./zarrita.js";

export type {
  LpcodecGetResult,
  LpcodecZarrCodecInfo,
  LpcodecZarritaGetOptions,
  RangeReadableStore,
  ZarritaLikeChunk,
  ZarritaLikeChunkMeta,
  ZarritaSlice,
};

/** Decode-only Zarr v3 `array_to_bytes` codec adapter for `zarrita.js` (~154 KiB gzipped WASM, zero encoder bundle). */
export declare class LpcodecZarritaDecodeCodec {
  readonly kind = "array_to_bytes";
  constructor(
    configuration?: Record<string, unknown>,
    meta?: ZarritaLikeChunkMeta,
    wasmOpts?: { wasmInput?: WasmInitInput; decodeWasmInput?: WasmInitInput }
  );
  static fromConfig(
    configuration: Record<string, unknown> | undefined,
    meta: ZarritaLikeChunkMeta
  ): LpcodecZarritaDecodeCodec;
  decode(bytes: Uint8Array): Promise<ZarritaLikeChunk>;
  encode(chunk?: ZarritaLikeChunk): Promise<never>;
}

/** Register decode-only `"lpcodec"` in `zarrita`'s `registry` map (zero encoder JS or WASM bundled). */
export declare function registerLpcodecDecode<R extends Map<string, () => unknown>>(
  registry: R,
  options?: { wasmInput?: WasmInitInput; decodeWasmInput?: WasmInitInput }
): R;

export {
  get,
  getSubchunkBox,
  inspectZarrCodec,
  iterSubchunkBox,
  iterSubchunkBoxFromStore,
  lpcodecCodecConfig,
  readSubchunkBoxFromStore,
  slice,
} from "./zarrita.js";
