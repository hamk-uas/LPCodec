import type {
  ChunkMetadata,
  DecodeOptions,
  DecodedChunk,
  DecodedPackedChunk,
  DecodedSubchunkTile,
  LpcodecDtype,
  LpcodecTypedArray,
  NodataSpec,
  WasmInitInput,
} from "./index.js";

export type {
  ChunkMetadata,
  DecodeOptions,
  DecodedChunk,
  DecodedPackedChunk,
  DecodedSubchunkTile,
  LpcodecDtype,
  LpcodecTypedArray,
  NodataSpec,
  WasmInitInput,
};

/** Canonical Zarr v3 codec identifier (`"lpcodec"`). */
export declare const LPCODEC_V3_NAME: "lpcodec";
/** Canonical Zarr v3 extension URI (`"https://github.com/hamk-uas/LPCodec#lpcodec-v2"`). */
export declare const LPCODEC_V3_URI: "https://github.com/hamk-uas/LPCodec#lpcodec-v2";
/** 8-byte wire magic prefix (`"LPCodec2"`). */
export declare const MAGIC: "LPCodec2";
/** Default anti-zip-bomb element cap. */
export declare const DEFAULT_MAX_ELEMENTS: number;

/** Thrown by `inspectChunkPrefix*` when a byte prefix is shorter than the chunk header + sub-chunk directory. */
export declare class TruncatedInputError extends Error {
  constructor(message?: string);
}

/** Configure default `wasmInput` and/or `decodeWasmInput` sources for lazy WASM initialization. */
export declare function configureLpcodec(options?: {
  wasmInput?: WasmInitInput;
  decodeWasmInput?: WasmInitInput;
}): void;

/** Initialize the lightweight decode-only `lpcodec_wasm_decode.wasm` (~154 KiB gzipped) module. */
export declare function initLpcodecDecode(wasmInput?: WasmInitInput): Promise<void>;

export declare function getCStrides(shape: readonly number[]): number[];
export declare function getTypedArrayConstructor(
  dtype: LpcodecDtype
): new (buffer: ArrayBufferLike, byteOffset?: number, length?: number) => LpcodecTypedArray;
export declare function leBytesToTypedArray(leBytes: Uint8Array, dtype: LpcodecDtype): LpcodecTypedArray;

export declare function castScalarSync(
  srcDtype: LpcodecDtype,
  fillValue: number | bigint | null | undefined,
  nodataSpec?: NodataSpec | null,
  options?: DecodeOptions
): { dtype: LpcodecDtype; bytes: Uint8Array; data: LpcodecTypedArray };

/** Synchronously decode a full `LPCodec2` chunk (requires prior `await initLpcodecDecode()` or `initLpcodec()`). */
export declare function decodeSync(encoded: ArrayBufferView | ArrayBuffer, options?: DecodeOptions): DecodedChunk;
/** Asynchronously decode a full `LPCodec2` chunk using the lightweight decode-only WASM module (~154 KiB gzipped). */
export declare function decode(encoded: ArrayBufferView | ArrayBuffer, options?: DecodeOptions): Promise<DecodedChunk>;

export declare function inspectChunkSync(
  encoded: ArrayBufferView | ArrayBuffer,
  options?: { maxElements?: number }
): ChunkMetadata;
export declare function inspectChunk(
  encoded: ArrayBufferView | ArrayBuffer,
  options?: { maxElements?: number; wasmInput?: WasmInitInput }
): Promise<ChunkMetadata>;
export declare function inspectChunkPrefixSync(
  prefix: ArrayBufferView | ArrayBuffer,
  options?: { maxElements?: number }
): ChunkMetadata;
export declare function inspectChunkPrefix(
  prefix: ArrayBufferView | ArrayBuffer,
  options?: { maxElements?: number; wasmInput?: WasmInitInput }
): Promise<ChunkMetadata>;

/** Read and decode only the sub-chunks intersecting `[boxStart .. boxStart + boxShape)` via byte-range callback `getRange`. */
export declare function readSubchunkBox(
  getRange: (offset: number, length?: number) => Promise<Uint8Array | undefined> | Uint8Array | undefined,
  boxStart: readonly number[],
  boxShape: readonly number[],
  options?: DecodeOptions & {
    initialPrefixBytes?: number;
    maxPrefixBytes?: number;
    fetchConcurrency?: number;
  }
): Promise<DecodedChunk | undefined>;

export declare function decodeSubchunksSync(
  encoded: ArrayBufferView | ArrayBuffer,
  onSubchunk: (sc: DecodedSubchunkTile) => boolean | void,
  options?: DecodeOptions & { copySubchunkData?: boolean }
): ChunkMetadata & { tilesVisited?: number };
export declare function decodeSubchunks(
  encoded: ArrayBufferView | ArrayBuffer,
  onSubchunk: (sc: DecodedSubchunkTile) => boolean | void | Promise<boolean | void>,
  options?: DecodeOptions & { copySubchunkData?: boolean }
): Promise<ChunkMetadata & { tilesVisited: number }>;

export declare function iterSubchunkBoxByRange(
  getRange: (offset: number, length?: number) => Promise<Uint8Array | undefined> | Uint8Array | undefined,
  boxStart: readonly number[],
  boxShape: readonly number[],
  onSubchunk: (sc: DecodedSubchunkTile) => boolean | void | Promise<boolean | void>,
  options?: DecodeOptions & {
    initialPrefixBytes?: number;
    maxPrefixBytes?: number;
    fetchConcurrency?: number;
    copySubchunkData?: boolean;
  }
): Promise<{ dtype: LpcodecDtype; tilesFetched: number; tilesVisited: number } | undefined>;

export declare function unpackIntBitsSync(
  packedBytes: ArrayBufferView | ArrayBuffer,
  numElems: number,
  bitWidth: number,
  signed?: boolean
): LpcodecTypedArray;
export declare function unpackIntBits(
  packedBytes: ArrayBufferView | ArrayBuffer,
  numElems: number,
  bitWidth: number,
  signed?: boolean,
  options?: { wasmInput?: WasmInitInput }
): Promise<LpcodecTypedArray>;

export declare function decodePackedSync(
  encoded: ArrayBufferView | ArrayBuffer,
  options?: { maxElements?: number }
): DecodedPackedChunk;
export declare function decodePacked(
  encoded: ArrayBufferView | ArrayBuffer,
  options?: { maxElements?: number; wasmInput?: WasmInitInput }
): Promise<DecodedPackedChunk>;

export declare function deriveChunkKeySync(
  datasetSeed: bigint | number | Uint32Array | readonly number[],
  chunkCoords: readonly (number | bigint)[]
): Uint32Array;
export declare function deriveChunkKey(
  datasetSeed: bigint | number | Uint32Array | readonly number[],
  chunkCoords: readonly (number | bigint)[],
  options?: { wasmInput?: WasmInitInput }
): Promise<Uint32Array>;
