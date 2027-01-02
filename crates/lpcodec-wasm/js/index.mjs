/**
 * Zero-dependency WebAssembly bindings for the Verus-verified `LPCodec2` N-D array codec.
 * Works in modern browsers, Web Workers, Vite/Rollup/Webpack, Node.js (>=20), Deno, and Bun.
 *
 * Read/decode functions lazily load the ~154 KiB gzipped `lpcodec_wasm_decode.wasm` module;
 * write/encode functions load `lpcodec_wasm.wasm` on demand.
 */

import {
  DEFAULT_MAX_ELEMENTS,
  LPCODEC_V3_NAME,
  LPCODEC_V3_URI,
  TruncatedInputError,
  _DTYPE_BYTE_WIDTH as DTYPE_BYTE_WIDTH,
  _DTYPE_TO_ID as DTYPE_TO_ID,
  _HOST_IS_LE as HOST_IS_LE,
  _LPW_OK as LPW_OK,
  _byteswapCopy as byteswapCopy,
  _ensureUint8Array as ensureUint8Array,
  _getConfiguredFullWasmInput,
  _loadSharedWasm,
  _randomKey4 as randomKey4,
  _readLastError as readLastError,
  _readLastOut as readLastOut,
  _requireWasm,
  _scalarToNodata as scalarToNodata,
  _u128BigIntToKey4 as u128BigIntToKey4,
  _withWasmBytes as withWasmBytes,
  _withWasmConcatBytes as withWasmConcatBytes,
  _withWasmU32 as withWasmU32,
  castScalarSync,
  configureLpcodec,
  decode,
  decodePacked,
  decodePackedSync,
  decodeSubchunks,
  decodeSubchunksSync,
  decodeSync,
  deriveChunkKey,
  deriveChunkKeySync,
  getCStrides,
  getTypedArrayConstructor,
  initLpcodecDecode,
  inspectChunk,
  inspectChunkPrefix,
  inspectChunkPrefixSync,
  inspectChunkSync,
  iterSubchunkBoxByRange,
  leBytesToTypedArray,
  readSubchunkBox,
  unpackIntBits,
  unpackIntBitsSync,
} from "./decode.mjs";

export {
  DEFAULT_MAX_ELEMENTS,
  LPCODEC_V3_NAME,
  LPCODEC_V3_URI,
  TruncatedInputError,
  castScalarSync,
  configureLpcodec,
  decode,
  decodePacked,
  decodePackedSync,
  decodeSubchunks,
  decodeSubchunksSync,
  decodeSync,
  deriveChunkKey,
  deriveChunkKeySync,
  getCStrides,
  getTypedArrayConstructor,
  initLpcodecDecode,
  inspectChunk,
  inspectChunkPrefix,
  inspectChunkPrefixSync,
  inspectChunkSync,
  iterSubchunkBoxByRange,
  leBytesToTypedArray,
  readSubchunkBox,
  unpackIntBits,
  unpackIntBitsSync,
};

export const MAGIC = "LPCodec2";

const DEFAULT_FULL_WASM_URL = new URL("../pkg/lpcodec_wasm.wasm", import.meta.url);

/**
 * Initialize the full encode + decode `LPCodec2` WebAssembly module (`lpcodec_wasm.wasm`).
 * Automatically upgrades if only `lpcodec_wasm_decode.wasm` was previously loaded.
 */
export async function initLpcodec(wasmInput) {
  const explicit = wasmInput !== undefined ? wasmInput : _getConfiguredFullWasmInput();
  const target = explicit !== undefined ? explicit : DEFAULT_FULL_WASM_URL;
  await _loadSharedWasm(target, explicit === undefined);
}

function requireWasm() {
  const w = _requireWasm();
  if (typeof w.lpw_encode !== "function") {
    throw new Error(
      "LPCodec encoder WASM is not initialized (decode-only module is active); await initLpcodec() or use async encode()."
    );
  }
  return w;
}

function inferTypedArrayDtype(view) {
  if (view instanceof Float32Array) return "float32";
  if (view instanceof Float64Array) return "float64";
  if (view instanceof Int8Array) return "int8";
  if (view instanceof Uint8Array) return "uint8";
  if (view instanceof Int16Array) return "int16";
  if (view instanceof Uint16Array) return "uint16";
  if (view instanceof Int32Array) return "int32";
  if (view instanceof Uint32Array) return "uint32";
  if (view instanceof BigInt64Array) return "int64";
  if (view instanceof BigUint64Array) return "uint64";
  if (globalThis.Float16Array && view instanceof globalThis.Float16Array) return "float16";
  return null;
}

function normalizePreserveSignedZero(val) {
  if (val === undefined || val === null) {
    return { flag: -1, effective: true };
  }
  if (typeof val !== "boolean") {
    throw new TypeError(`preserveSignedZero must be a boolean or undefined, got ${typeof val}`);
  }
  return { flag: val ? 1 : 0, effective: val };
}

function normalizeTolerance(tol, preserveSignedZero, isFloat, hasHeteroMap = false) {
  if (!tol || tol.mode === "lossless") {
    return { mode: !preserveSignedZero && isFloat ? 1 : 0, a: 0, b: 0, kb: 0, perAxis: null };
  }
  switch (tol.mode) {
    case "lossless_unsigned_zero":
      return { mode: 1, a: 0, b: 0, kb: 0, perAxis: null };
    case "absolute":
      return { mode: 2, a: Number(tol.max_error ?? tol.maxError), b: 0, kb: 0, perAxis: null };
    case "heteroscedastic_noise_sigma":
    case "heteroscedastic_max_error": {
      if (!hasHeteroMap) {
        throw new Error(
          `${tol.mode} tolerance requires supplying noiseSigmaMap or maxErrorMap when encoding`
        );
      }
      return {
        mode: !preserveSignedZero && isFloat ? 1 : 0,
        a: Number(tol.step_over_sigma ?? tol.stepOverSigma ?? tol.factor ?? 1.0),
        b: 0,
        kb: 0,
        perAxis: null,
      };
    }
    case "per_axis_absolute": {
      const axis = Number(tol.axis);
      const errs = tol.max_errors ?? tol.maxErrors;
      if (!Number.isInteger(axis) || axis < 0 || !errs || errs.length === 0) {
        throw new Error("per_axis_absolute requires non-negative integer axis and non-empty max_errors");
      }
      return {
        mode: !preserveSignedZero && isFloat ? 1 : 0,
        a: 0,
        b: 0,
        kb: 0,
        perAxis: { axis, maxErrors: Float64Array.from(errs) },
      };
    }
    case "relative_keepbits":
      return {
        mode: !preserveSignedZero && isFloat ? 4 : 3,
        a: 0,
        b: 0,
        kb: Number(tol.keepbits) >>> 0,
        perAxis: null,
      };
    case "relative_unsigned_zero":
    case "relative_keepbits_unsigned_zero":
      return {
        mode: 4,
        a: 0,
        b: 0,
        kb: Number(tol.keepbits) >>> 0,
        perAxis: null,
      };
    case "relative_max_error":
      return { mode: 5, a: Number(tol.max_rel_error ?? tol.maxRelError), b: 0, kb: 0, perAxis: null };
    case "relative_db":
      return { mode: 6, a: Number(tol.max_error_db ?? tol.maxErrorDb), b: 0, kb: 0, perAxis: null };
    case "cf_physical_error":
      return {
        mode: 7,
        a: Number(tol.phys_max_error ?? tol.physMaxError),
        b: Number(tol.scale_factor ?? tol.scaleFactor),
        kb: 0,
        perAxis: null,
      };
    case "noise_sigma":
      return {
        mode: 8,
        a: Number(tol.noise_sigma ?? tol.noiseSigma),
        b: Number(tol.step_over_sigma ?? tol.stepOverSigma ?? tol.factor),
        kb: 0,
        perAxis: null,
      };
    case "scale_offset_error":
      return {
        mode: 9,
        a: Number(tol.phys_max_error ?? tol.physMaxError),
        b: Number(tol.scale),
        kb: 0,
        perAxis: null,
      };
    case "abs_and_rel_keepbits":
      return {
        mode: 10,
        a: Number(tol.max_abs_error ?? tol.maxAbsError),
        b: 0,
        kb: Number(tol.keepbits) >>> 0,
        perAxis: null,
      };
    case "abs_and_rel_max_error":
      return {
        mode: 11,
        a: Number(tol.max_abs_error ?? tol.maxAbsError),
        b: Number(tol.max_rel_error ?? tol.maxRelError),
        kb: 0,
        perAxis: null,
      };
    case "abs_and_rel_db":
      return {
        mode: 12,
        a: Number(tol.max_abs_error ?? tol.maxAbsError),
        b: Number(tol.max_error_db ?? tol.maxErrorDb),
        kb: 0,
        perAxis: null,
      };
    default:
      throw new Error(`Unsupported LPCodec tolerance mode: ${tol.mode}`);
  }
}

function normalizeDither(dither) {
  if (dither === undefined || dither === null || dither === "auto" || dither === true) {
    return { mode: 3, key: randomKey4() };
  }
  if (dither === false || dither === "none") {
    return { mode: 0, key: new Uint32Array(4) };
  }
  if (dither === "auto_with_relative") {
    return { mode: 4, key: randomKey4() };
  }
  if (typeof dither === "bigint" || typeof dither === "number") {
    return { mode: 3, key: u128BigIntToKey4(dither) };
  }
  if (typeof dither === "object") {
    const m = dither.mode;
    if (m === "none") return { mode: 0, key: new Uint32Array(4) };
    if (m === "auto") return { mode: 3, key: randomKey4() };
    if (m === "auto_with_relative") return { mode: 4, key: randomKey4() };
    if (m === "seeded" || m === "seeded_with_relative") {
      const k = Array.isArray(dither.key) || dither.key instanceof Uint32Array
        ? Uint32Array.from(dither.key)
        : u128BigIntToKey4(dither.key);
      if (k.length !== 4) throw new Error("seeded dither key must have 4 uint32 words");
      return { mode: m === "seeded" ? 3 : 4, key: k };
    }
    if (m === "dataset_seeded" || m === "dataset_seeded_with_relative") {
      throw new Error(
        `${m} dither requires deriving per-chunk keys via deriveChunkKey(seed, chunkCoords)`
      );
    }
  }
  throw new Error(`Invalid dither option: ${JSON.stringify(dither)}`);
}

function normalizeBroadcastMap(mapInput, explicitShape, targetShape, numElems, label) {
  let rawArr = mapInput;
  let mShape = explicitShape ?? null;
  if (
    typeof mapInput === "object" &&
    mapInput !== null &&
    !ArrayBuffer.isView(mapInput) &&
    !Array.isArray(mapInput) &&
    "data" in mapInput
  ) {
    rawArr = mapInput.data;
    mShape = mapInput.shape ?? mShape;
  }
  const f64 = rawArr instanceof Float64Array ? rawArr : Float64Array.from(rawArr);
  if (mShape === null || mShape === undefined) {
    mShape = f64.length === numElems ? Array.from(targetShape) : [f64.length];
  } else {
    mShape = Array.from(mShape, (d) => Number(d));
  }
  const expectedMapElems = mShape.reduce((a, b) => a * b, 1);
  if (f64.length !== expectedMapElems) {
    throw new Error(
      `${label} length (${f64.length}) != mapShape [${mShape}] element count (${expectedMapElems})`
    );
  }
  if (mShape.length > targetShape.length) {
    throw new Error(`${label} shape [${mShape}] has more axes than shape [${targetShape}]`);
  }
  const pad = targetShape.length - mShape.length;
  for (let d = 0; d < targetShape.length; d++) {
    const ms = d < pad ? 1 : mShape[d - pad];
    if (ms !== targetShape[d] && ms !== 1) {
      throw new Error(
        `${label} shape [${mShape}] is not broadcast-compatible with shape [${targetShape}]`
      );
    }
  }
  const raw = new Uint8Array(f64.buffer, f64.byteOffset, f64.byteLength);
  return {
    bytes: HOST_IS_LE ? raw : byteswapCopy(raw, 8),
    shape: mShape,
  };
}

function resolveEncodeArgs(data, dtypeOrShapeOrOpts, shapeOrOpts, maybeOpts) {
  let dtype = dtypeOrShapeOrOpts;
  let shape = shapeOrOpts;
  let options = maybeOpts;
  if (typeof dtypeOrShapeOrOpts !== "string") {
    const inferred = inferTypedArrayDtype(data);
    if (!inferred) {
      throw new Error(
        "dtype must be specified when encoding raw ArrayBuffer/DataView buffers"
      );
    }
    dtype = inferred;
    if (Array.isArray(dtypeOrShapeOrOpts) || ArrayBuffer.isView(dtypeOrShapeOrOpts)) {
      shape = dtypeOrShapeOrOpts;
      options = shapeOrOpts ?? {};
    } else {
      shape = [data.length];
      options = dtypeOrShapeOrOpts ?? {};
    }
  } else if (shape === undefined || shape === null) {
    if (typeof data?.length === "number" && !(data instanceof DataView)) {
      const bw = DTYPE_BYTE_WIDTH[DTYPE_TO_ID.get(dtype) ?? -1] ?? 1;
      shape = data instanceof Uint8Array && bw > 1 ? [data.byteLength / bw] : [data.length];
    } else {
      throw new Error("shape is required when encoding an ArrayBuffer or DataView");
    }
    options = options ?? {};
  } else if (!Array.isArray(shape) && !ArrayBuffer.isView(shape)) {
    throw new TypeError("shape must be an array of dimension extents");
  } else {
    options = options ?? {};
  }
  return { dtype, shape, options };
}

/**
 * Synchronously encode a TypedArray or little-endian byte buffer into an `LPCodec2` `Uint8Array`.
 * Supports both explicit `encodeSync(data, dtype, shape, options)` and shorthand
 * `encodeSync(typedArray, options)` / `encodeSync(typedArray, shape, options)`.
 */
export function encodeSync(data, dtype, shape, options = {}) {
  const resolved = resolveEncodeArgs(data, dtype, shape, options);
  dtype = resolved.dtype;
  shape = resolved.shape;
  options = resolved.options;
  const w = requireWasm();
  const dtypeId = DTYPE_TO_ID.get(dtype);
  if (dtypeId === undefined) throw new Error(`Unsupported LPCodec dtype: ${dtype}`);
  const bw = DTYPE_BYTE_WIDTH[dtypeId];
  const isFloat = dtypeId >= 8;

  let rawBytes = ensureUint8Array(data);
  if (!HOST_IS_LE && !(data instanceof Uint8Array)) {
    rawBytes = byteswapCopy(rawBytes, bw);
  }

  const numElems = shape.reduce((a, b) => a * b, 1);
  const effortMap = { fast: 0, default: 1, best: 2 };
  const effortId = effortMap[options.effort ?? "default"];
  if (effortId === undefined) throw new Error(`Invalid effort: ${options.effort}`);

  const psz = normalizePreserveSignedZero(options.preserveSignedZero);
  const preserveZeroInLossy = options.preserveZeroInLossy ?? false;
  const hasHeteroMap = options.maxErrorMap !== undefined || options.noiseSigmaMap !== undefined;
  const tol = normalizeTolerance(options.tolerance, psz.effective, isFloat, hasHeteroMap);
  const nd = scalarToNodata(dtype, options.nodata);
  const dither = normalizeDither(options.dither);
  const subchunkTargetElems = options.subchunkTargetElems ?? 16_384;
  const scShape = options.subchunkShape ?? null;
  const rawMaxSc = options.maxSubchunkShape ?? options.max_subchunk_shape ?? null;
  let maxScU32 = null;
  if (rawMaxSc !== null && rawMaxSc !== undefined) {
    if (!Array.isArray(rawMaxSc) && !ArrayBuffer.isView(rawMaxSc)) {
      throw new TypeError("maxSubchunkShape must be an array of integers/nulls or null");
    }
    const arrM = Array.from(rawMaxSc, (v) => {
      if (v === null || v === undefined || v === 0) return 0;
      const n = Number(v);
      if (!Number.isInteger(n) || n < 1) {
        throw new Error(`maxSubchunkShape entries must be >= 1 or null, got ${v}`);
      }
      return n >>> 0;
    });
    if (arrM.length !== shape.length) {
      throw new Error(
        `maxSubchunkShape length (${arrM.length}) != shape length (${shape.length})`
      );
    }
    maxScU32 = Uint32Array.from(arrM);
  }
  const rawMapPolicy = options.nanSigmaPolicy ?? options.nan_sigma_policy ?? "error";
  if (rawMapPolicy !== "error" && rawMapPolicy !== "lossless") {
    throw new Error(`Invalid nanSigmaPolicy: ${rawMapPolicy} (expected 'error' or 'lossless')`);
  }
  const mapPolicyId = rawMapPolicy === "lossless" ? 1 : 0;
  const dimOrder = options.dimOrder ?? null;

  let mapKind = 0;
  let mapBytes = new Uint8Array(0);
  let mapShape = [];
  let paramA = tol.a;
  if (options.maxErrorMap !== undefined && options.noiseSigmaMap !== undefined) {
    throw new Error("Specify at most one of maxErrorMap or noiseSigmaMap");
  }
  if (options.maxErrorMap !== undefined) {
    if (
      options.tolerance &&
      options.tolerance.mode !== "heteroscedastic_max_error" &&
      options.tolerance.mode !== "heteroscedastic_noise_sigma"
    ) {
      throw new Error("Cannot combine scalar tolerance with maxErrorMap");
    }
    mapKind = 1;
    const norm = normalizeBroadcastMap(
      options.maxErrorMap,
      options.maxErrorMapShape,
      shape,
      numElems,
      "maxErrorMap"
    );
    mapBytes = norm.bytes;
    mapShape = norm.shape;
  } else if (options.noiseSigmaMap !== undefined) {
    if (
      options.tolerance &&
      options.tolerance.mode !== "heteroscedastic_noise_sigma" &&
      options.tolerance.mode !== "heteroscedastic_max_error"
    ) {
      throw new Error("Cannot combine scalar tolerance with noiseSigmaMap");
    }
    mapKind = 2;
    paramA = Number(
      options.stepOverSigma ??
        (options.tolerance?.mode === "heteroscedastic_noise_sigma" ? tol.a : 1.0)
    );
    const norm = normalizeBroadcastMap(
      options.noiseSigmaMap,
      options.noiseSigmaMapShape,
      shape,
      numElems,
      "noiseSigmaMap"
    );
    mapBytes = norm.bytes;
    mapShape = norm.shape;
  } else if (tol.perAxis !== null) {
    const { axis, maxErrors } = tol.perAxis;
    if (axis >= shape.length) {
      throw new Error(`per_axis_absolute axis ${axis} out of bounds for shape [${shape}]`);
    }
    if (shape[axis] !== maxErrors.length) {
      throw new Error(
        `per_axis_absolute max_errors length ${maxErrors.length} != extent ${shape[axis]} on axis ${axis}`
      );
    }
    mapKind = 1;
    const raw = new Uint8Array(maxErrors.buffer, maxErrors.byteOffset, maxErrors.byteLength);
    mapBytes = HOST_IS_LE ? raw : byteswapCopy(raw, 8);
    mapShape = new Array(shape.length - axis).fill(1);
    mapShape[0] = maxErrors.length;
  }

  if (maxScU32 !== null) {
    const mrc = withWasmU32(w, maxScU32, (mPtr, mNdim) =>
      w.lpw_set_encode_max_sc_shape(mPtr, mNdim) >>> 0
    );
    if (mrc !== LPW_OK) throw readLastError(w, mrc);
  } else {
    w.lpw_set_encode_max_sc_shape(0, 0);
  }
  w.lpw_set_encode_map_policy(mapPolicyId);
  applyPendingValidRangeAndCategorical(w, dtype, options);

  const rc = withWasmBytes(w, rawBytes, (dataPtr, dataLen) =>
    withWasmU32(w, shape, (shPtr, ndim) =>
      withWasmU32(w, scShape ?? [], (scPtr, scNdim) =>
        withWasmU32(w, dimOrder ?? [], (ordPtr, ordNdim) =>
          withWasmU32(w, dither.key, (dkPtr) =>
            withWasmBytes(w, mapBytes, (mPtr, mLen) =>
              withWasmU32(w, mapShape, (msPtr, msNdim) =>
                w.lpw_encode(
                  dataPtr,
                  dataLen,
                  dtypeId,
                  shPtr,
                  ndim,
                  effortId,
                  tol.mode,
                  paramA,
                  tol.b,
                  tol.kb,
                  nd.kind,
                  Number(nd.bits & 0xffff_ffffn),
                  Number((nd.bits >> 32n) & 0xffff_ffffn),
                  subchunkTargetElems,
                  scNdim > 0 ? scPtr : 0,
                  scNdim,
                  ordNdim > 0 ? ordPtr : 0,
                  ordNdim,
                  dither.mode,
                  dkPtr,
                  psz.flag,
                  preserveZeroInLossy ? 1 : 0,
                  mapKind,
                  mPtr,
                  mLen,
                  msNdim > 0 ? msPtr : 0,
                  msNdim
                ) >>> 0
              )
            )
          )
        )
      )
    )
  );
  if (rc !== LPW_OK) throw readLastError(w, rc);
  return readLastOut(w);
}

function normalizeValidRange(vr) {
  if (vr === undefined || vr === null || vr === "none") {
    return { mode: 0, hasMin: 0, min: 0, hasMax: 0, max: 0 };
  }
  if (vr === "non_negative" || vr === "non-negative") {
    return { mode: 1, hasMin: 0, min: 0, hasMax: 0, max: 0 };
  }
  if (vr === "strictly_positive" || vr === "strictly-positive") {
    return { mode: 2, hasMin: 0, min: 0, hasMax: 0, max: 0 };
  }
  if (Array.isArray(vr)) {
    if (vr.length !== 2) throw new Error("validRange tuple must be [min, max]");
    const lo = vr[0] === null || vr[0] === undefined ? null : Number(vr[0]);
    const hi = vr[1] === null || vr[1] === undefined ? null : Number(vr[1]);
    return { mode: 3, hasMin: lo !== null ? 1 : 0, min: lo ?? 0, hasMax: hi !== null ? 1 : 0, max: hi ?? 0 };
  }
  if (typeof vr === "object") {
    const m = vr.mode ?? "bounds";
    if (m === "none") return { mode: 0, hasMin: 0, min: 0, hasMax: 0, max: 0 };
    if (m === "non_negative" || m === "non-negative") {
      return { mode: 1, hasMin: 0, min: 0, hasMax: 0, max: 0 };
    }
    if (m === "strictly_positive" || m === "strictly-positive") {
      return { mode: 2, hasMin: 0, min: 0, hasMax: 0, max: 0 };
    }
    if (m === "bounds") {
      const lo = vr.min === null || vr.min === undefined ? null : Number(vr.min);
      const hi = vr.max === null || vr.max === undefined ? null : Number(vr.max);
      return { mode: 3, hasMin: lo !== null ? 1 : 0, min: lo ?? 0, hasMax: hi !== null ? 1 : 0, max: hi ?? 0 };
    }
  }
  throw new Error(`Invalid validRange specification: ${JSON.stringify(vr)}`);
}

function parseRawBitWordU64(b) {
  if (typeof b === "bigint") {
    if (b < 0n || b > 0xffff_ffff_ffff_ffffn) {
      throw new Error(`categoricalBits entry out of u64 range: ${b}`);
    }
    return b;
  }
  if (typeof b === "number") {
    if (!Number.isInteger(b) || b < 0 || !Number.isSafeInteger(b)) {
      throw new Error(
        `categoricalBits number ${b} is negative or exceeds Number.MAX_SAFE_INTEGER (2^53 - 1); pass a BigInt or "0x..." hex string`
      );
    }
    return BigInt(b);
  }
  if (typeof b === "string") {
    const t = b.trim();
    if (t.length === 0) throw new Error("Empty categoricalBits string");
    const val = BigInt(t);
    if (val < 0n || val > 0xffff_ffff_ffff_ffffn) {
      throw new Error(`categoricalBits string out of u64 range: ${b}`);
    }
    return val;
  }
  throw new Error(`Invalid categoricalBits entry: ${String(b)}`);
}

function normalizePackedWord(val, bitWidth, signed, label) {
  const bw = BigInt(bitWidth);
  const wmask = bw >= 64n ? 0xffff_ffff_ffff_ffffn : (1n << bw) - 1n;
  if (typeof val === "object" && val !== null && "bits" in val) {
    const raw = parseRawBitWordU64(val.bits);
    if ((raw & wmask) !== raw) {
      throw new RangeError(`${label} bits 0x${raw.toString(16)} exceed ${bitWidth}-bit width`);
    }
    return raw;
  }
  let v;
  if (typeof val === "bigint") {
    v = val;
  } else if (typeof val === "number") {
    if (!Number.isInteger(val) || !Number.isSafeInteger(val)) {
      throw new RangeError(
        `${label} number ${val} is not a safe integer; pass a BigInt or "0x..." hex string`
      );
    }
    v = BigInt(val);
  } else if (typeof val === "string") {
    v = BigInt(val.trim());
  } else {
    throw new TypeError(`Invalid ${label} value: ${String(val)}`);
  }
  if (signed) {
    const half = 1n << (bw - 1n);
    if (v < -half || v >= half) {
      if (v >= 0n && v <= wmask) {
        return v;
      }
      throw new RangeError(
        `${label} value ${v} out of signed ${bitWidth}-bit range [${-half}, ${half - 1n}]`
      );
    }
    return v & wmask;
  }
  if (v < 0n || v > wmask) {
    throw new RangeError(`${label} value ${v} out of unsigned ${bitWidth}-bit range [0, ${wmask}]`);
  }
  return v;
}

function applyPendingValidRangeAndCategorical(w, dtypeOrNull, options, packedSpec = null) {
  const vr = normalizeValidRange(options.validRange ?? options.valid_range);
  const vrc = w.lpw_set_encode_valid_range(vr.mode, vr.hasMin, vr.min, vr.hasMax, vr.max) >>> 0;
  if (vrc !== LPW_OK) throw readLastError(w, vrc);

  const rawCatVals = options.categoricalValues ?? null;
  const rawCatBits = options.categoricalBits ?? options.categorical_values ?? null;
  if (rawCatVals !== null && rawCatBits !== null) {
    throw new Error("Specify at most one of categoricalValues or categoricalBits");
  }
  let bitsList = null;
  if (rawCatBits !== null && rawCatBits !== undefined) {
    bitsList = Array.from(rawCatBits, parseRawBitWordU64);
  } else if (rawCatVals !== null && rawCatVals !== undefined) {
    if (packedSpec) {
      bitsList = Array.from(rawCatVals, (v) =>
        normalizePackedWord(v, packedSpec.bitWidth, packedSpec.signed, "categoricalValues")
      );
    } else if (dtypeOrNull) {
      bitsList = Array.from(rawCatVals, (v) => scalarToNodata(dtypeOrNull, v).bits);
    } else {
      throw new Error("categoricalValues requires a scalar dtype or bitWidth");
    }
  }
  if (bitsList && bitsList.length > 0) {
    const pairs = new Uint32Array(bitsList.length * 2);
    for (let i = 0; i < bitsList.length; i++) {
      const b = bitsList[i];
      pairs[i * 2] = Number(b & 0xffff_ffffn);
      pairs[i * 2 + 1] = Number((b >> 32n) & 0xffff_ffffn);
    }
    const crc = withWasmU32(w, pairs, (pPtr) =>
      w.lpw_set_encode_categorical_u64_pairs(pPtr, bitsList.length) >>> 0
    );
    if (crc !== LPW_OK) throw readLastError(w, crc);
  } else {
    w.lpw_set_encode_categorical_u64_pairs(0, 0);
  }
}

/**
 * Encode a TypedArray or little-endian byte buffer into an `LPCodec2` `Uint8Array`.
 * Supports both explicit `encode(data, dtype, shape, options)` and shorthand
 * `encode(typedArray, options)` / `encode(typedArray, shape, options)`.
 */
export async function encode(data, dtype, shape, options = {}) {
  const resolved = resolveEncodeArgs(data, dtype, shape, options);
  await initLpcodec(resolved.options?.wasmInput);
  return encodeSync(data, resolved.dtype, resolved.shape, resolved.options);
}

/**
 * Synchronously re-encode an `LPCodec2` chunk while preserving chunk-global subtractive dither keys.
 */
export function reencodeSync(encoded, options = {}) {
  const w = requireWasm();
  const u8 = ensureUint8Array(encoded);
  const maxElements = options.maxElements ?? DEFAULT_MAX_ELEMENTS;
  const effortMap = { fast: 0, default: 1, best: 2 };
  const effortId = effortMap[options.effort ?? "best"];
  if (effortId === undefined) throw new Error(`Invalid effort: ${options.effort}`);
  const subchunkTargetElems = options.subchunkTargetElems ?? 16_384;
  const scShape = options.subchunkShape ?? null;
  const dimOrder = options.dimOrder ?? null;
  const rawMaxSc = options.maxSubchunkShape ?? options.max_subchunk_shape ?? null;
  if (rawMaxSc !== null && rawMaxSc !== undefined) {
    const arrM = Uint32Array.from(rawMaxSc, (v) => (v === null || v === undefined ? 0 : Number(v) >>> 0));
    const mrc = withWasmU32(w, arrM, (mPtr, mNdim) => w.lpw_set_encode_max_sc_shape(mPtr, mNdim) >>> 0);
    if (mrc !== LPW_OK) throw readLastError(w, mrc);
  } else {
    w.lpw_set_encode_max_sc_shape(0, 0);
  }
  const rc = withWasmBytes(w, u8, (ePtr, eLen) =>
    withWasmU32(w, scShape ?? [], (scPtr, scNdim) =>
      withWasmU32(w, dimOrder ?? [], (ordPtr, ordNdim) =>
        w.lpw_reencode(
          ePtr,
          eLen,
          maxElements,
          effortId,
          subchunkTargetElems,
          scNdim > 0 ? scPtr : 0,
          scNdim,
          ordNdim > 0 ? ordPtr : 0,
          ordNdim
        ) >>> 0
      )
    )
  );
  if (rc !== LPW_OK) throw readLastError(w, rc);
  return readLastOut(w);
}

/**
 * Asynchronously re-encode an `LPCodec2` chunk while preserving chunk-global subtractive dither keys.
 */
export async function reencode(encoded, options = {}) {
  await initLpcodec(options?.wasmInput);
  return reencodeSync(encoded, options);
}

/**
 * Synchronously concatenate `frames` (`[1, D_1, ...]` `LPCodec2` packets) into `[K, D_1, ...]` without re-encoding.
 */
export function muxSubchunkFramesSync(frames) {
  const w = requireWasm();
  if (!frames || frames.length === 0) {
    throw new Error("muxSubchunkFrames requires at least 1 frame");
  }
  const arrs = Array.from(frames, ensureUint8Array);
  const lens = new Uint32Array(arrs.length);
  for (let i = 0; i < arrs.length; i++) {
    lens[i] = arrs[i].byteLength;
  }
  const rc = withWasmConcatBytes(w, arrs, (cPtr, cLen) =>
    withWasmU32(w, lens, (lPtr, lNum) => w.lpw_mux_subchunk_frames(cPtr, cLen, lPtr, lNum) >>> 0)
  );
  if (rc !== LPW_OK) throw readLastError(w, rc);
  return readLastOut(w);
}

/**
 * Asynchronously concatenate `frames` (`[1, D_1, ...]` `LPCodec2` packets) into `[K, D_1, ...]` without re-encoding.
 */
export async function muxSubchunkFrames(frames, options = {}) {
  await initLpcodec(options?.wasmInput);
  return muxSubchunkFramesSync(frames);
}

/**
 * Synchronously encode a single streaming `[1, ...frameTailShape]` frame at `frameIndex` for `muxSubchunkFrames`.
 */
export function encodeSubchunkFrameAtIndexSync(data, dtype, frameTailShape, frameIndex, options = {}) {
  const w = requireWasm();
  const dtypeId = DTYPE_TO_ID.get(dtype);
  if (dtypeId === undefined) throw new Error(`Unsupported LPCodec dtype: ${dtype}`);
  const bw = DTYPE_BYTE_WIDTH[dtypeId];
  const isFloat = dtypeId >= 8;
  let rawBytes = ensureUint8Array(data);
  if (!HOST_IS_LE && !(data instanceof Uint8Array)) {
    rawBytes = byteswapCopy(rawBytes, bw);
  }
  const effortMap = { fast: 0, default: 1, best: 2 };
  const effortId = effortMap[options.effort ?? "default"];
  if (effortId === undefined) throw new Error(`Invalid effort: ${options.effort}`);
  const psz = normalizePreserveSignedZero(options.preserveSignedZero);
  const preserveZeroInLossy = options.preserveZeroInLossy ?? false;
  const tol = normalizeTolerance(options.tolerance, psz.effective, isFloat, false);
  const nd = scalarToNodata(dtype, options.nodata);
  const dither = normalizeDither(options.dither ?? "none");
  const dimOrder = options.dimOrder ?? null;
  applyPendingValidRangeAndCategorical(w, dtype, options);
  const rc = withWasmBytes(w, rawBytes, (dPtr, dLen) =>
    withWasmU32(w, frameTailShape, (tsPtr, tsNdim) =>
      withWasmU32(w, dimOrder ?? [], (ordPtr, ordNdim) =>
        withWasmU32(w, dither.key, (dkPtr) =>
          w.lpw_encode_frame_at_index(
            dPtr,
            dLen,
            dtypeId,
            tsPtr,
            tsNdim,
            Number(frameIndex) >>> 0,
            effortId,
            tol.mode,
            tol.a,
            tol.b,
            tol.kb,
            nd.kind,
            Number(nd.bits & 0xffff_ffffn),
            Number((nd.bits >> 32n) & 0xffff_ffffn),
            ordNdim > 0 ? ordPtr : 0,
            ordNdim,
            dither.mode,
            dkPtr,
            psz.flag,
            preserveZeroInLossy ? 1 : 0
          ) >>> 0
        )
      )
    )
  );
  if (rc !== LPW_OK) throw readLastError(w, rc);
  return readLastOut(w);
}

/**
 * Asynchronously encode a single streaming `[1, ...frameTailShape]` frame at `frameIndex` for `muxSubchunkFrames`.
 */
export async function encodeSubchunkFrameAtIndex(data, dtype, frameTailShape, frameIndex, options = {}) {
  await initLpcodec(options?.wasmInput);
  return encodeSubchunkFrameAtIndexSync(data, dtype, frameTailShape, frameIndex, options);
}

function getIntTypedArraySpec(values, bitWidth, signed) {
  if (values instanceof Int8Array) return { view: values, cbw: 1, srcSigned: 1 };
  if (values instanceof Uint8Array) return { view: values, cbw: 1, srcSigned: 0 };
  if (values instanceof Int16Array) return { view: values, cbw: 2, srcSigned: 1 };
  if (values instanceof Uint16Array) return { view: values, cbw: 2, srcSigned: 0 };
  if (values instanceof Int32Array) return { view: values, cbw: 4, srcSigned: 1 };
  if (values instanceof Uint32Array) return { view: values, cbw: 4, srcSigned: 0 };
  if (values instanceof BigInt64Array) return { view: values, cbw: 8, srcSigned: 1 };
  if (values instanceof BigUint64Array) return { view: values, cbw: 8, srcSigned: 0 };
  if (Array.isArray(values)) {
    if (bitWidth > 32 || values.some((v) => typeof v === "bigint")) {
      const arr = signed
        ? BigInt64Array.from(values, (v) => BigInt(v))
        : BigUint64Array.from(values, (v) => BigInt(v));
      return { view: arr, cbw: 8, srcSigned: signed ? 1 : 0 };
    }
    const arr = signed ? Int32Array.from(values) : Uint32Array.from(values);
    return { view: arr, cbw: 4, srcSigned: signed ? 1 : 0 };
  }
  throw new TypeError(
    "Expected an integer TypedArray (Int8Array..BigUint64Array) or Array of integers"
  );
}

/**
 * Synchronously pack an integer TypedArray or Array into LSB-first `ceil(N * bitWidth / 8)` bytes.
 */
export function packIntBitsSync(values, bitWidth, signed = true) {
  const w = requireWasm();
  const bw = Number(bitWidth);
  if (!Number.isInteger(bw) || bw < 1 || bw > 64) {
    throw new RangeError(`bitWidth must be an integer in 1..=64, got ${bitWidth}`);
  }
  const { view, cbw, srcSigned } = getIntTypedArraySpec(values, bw, Boolean(signed));
  let srcBytes = new Uint8Array(view.buffer, view.byteOffset, view.byteLength);
  if (!HOST_IS_LE && cbw > 1) {
    srcBytes = byteswapCopy(srcBytes, cbw);
  }
  const rc = withWasmBytes(w, srcBytes, (sPtr, sLen) =>
    w.lpw_pack_int_lsb(
      sPtr,
      sLen,
      cbw,
      srcSigned,
      view.length,
      bw,
      signed ? 1 : 0
    ) >>> 0
  );
  if (rc !== LPW_OK) throw readLastError(w, rc);
  return readLastOut(w);
}

/**
 * Asynchronously pack an integer TypedArray or Array into LSB-first `ceil(N * bitWidth / 8)` bytes.
 */
export async function packIntBits(values, bitWidth, signed = true, options = {}) {
  await initLpcodec(options?.wasmInput);
  return packIntBitsSync(values, bitWidth, signed);
}

function isUnpackedIntInput(data, options) {
  if (options?.unpacked === true) return true;
  if (options?.unpacked === false) return false;
  if (Array.isArray(data)) return true;
  return (
    data instanceof Int8Array ||
    data instanceof Int16Array ||
    data instanceof Uint16Array ||
    data instanceof Int32Array ||
    data instanceof Uint32Array ||
    data instanceof BigInt64Array ||
    data instanceof BigUint64Array
  );
}

/**
 * Synchronously encode an arbitrary `1..=64`-bit integer array into an `LPCodec2` `Uint8Array`.
 * `data` may be pre-packed LSB-first `Uint8Array`/`ArrayBuffer` bytes OR an unpacked integer
 * TypedArray (`Int8Array`..`BigUint64Array`) / JS `Array` (or `Uint8Array` with `{ unpacked: true }`),
 * inferring 1D `[data.length]` when `shape` is omitted/null.
 */
export function encodePackedSync(data, bitWidth, signed, shape, options = {}) {
  if (
    shape !== undefined &&
    shape !== null &&
    !Array.isArray(shape) &&
    !ArrayBuffer.isView(shape) &&
    typeof shape === "object"
  ) {
    options = shape;
    shape = null;
  }
  const w = requireWasm();
  const bw = Number(bitWidth);
  if (!Number.isInteger(bw) || bw < 1 || bw > 64) {
    throw new RangeError(`bitWidth must be an integer in 1..=64, got ${bitWidth}`);
  }
  const isSig = Boolean(signed);
  let rawBytes;
  if (isUnpackedIntInput(data, options)) {
    if (shape === undefined || shape === null) {
      shape = [data.length];
    }
    rawBytes = packIntBitsSync(data, bw, isSig);
  } else {
    if (shape === undefined || shape === null) {
      throw new Error("shape is required when encoding pre-packed byte buffers");
    }
    rawBytes = ensureUint8Array(data);
  }
  const effortMap = { fast: 0, default: 1, best: 2 };
  const effortId = effortMap[options.effort ?? "default"];
  if (effortId === undefined) throw new Error(`Invalid effort: ${options.effort}`);
  const tol = normalizeTolerance(options.tolerance, true, false, false);
  const hasNodata =
    options.nodata !== undefined &&
    options.nodata !== null &&
    !(typeof options.nodata === "object" && options.nodata.kind === "none");
  const ndBits = hasNodata
    ? normalizePackedWord(options.nodata, bw, isSig, "nodata")
    : 0n;
  const dither = normalizeDither(options.dither);
  const subchunkTargetElems = options.subchunkTargetElems ?? 16_384;
  const scShape = options.subchunkShape ?? null;
  const dimOrder = options.dimOrder ?? null;
  const preserveZeroInLossy = options.preserveZeroInLossy ?? false;
  const rawMaxSc = options.maxSubchunkShape ?? options.max_subchunk_shape ?? null;
  if (rawMaxSc !== null && rawMaxSc !== undefined) {
    const arrM = Uint32Array.from(rawMaxSc, (v) => (v === null || v === undefined ? 0 : Number(v) >>> 0));
    const mrc = withWasmU32(w, arrM, (mPtr, mNdim) => w.lpw_set_encode_max_sc_shape(mPtr, mNdim) >>> 0);
    if (mrc !== LPW_OK) throw readLastError(w, mrc);
  } else {
    w.lpw_set_encode_max_sc_shape(0, 0);
  }
  applyPendingValidRangeAndCategorical(w, null, options, { bitWidth: bw, signed: isSig });
  const rc = withWasmBytes(w, rawBytes, (dPtr, dLen) =>
    withWasmU32(w, shape, (shPtr, ndim) =>
      withWasmU32(w, scShape ?? [], (scPtr, scNdim) =>
        withWasmU32(w, dimOrder ?? [], (ordPtr, ordNdim) =>
          withWasmU32(w, dither.key, (dkPtr) =>
            w.lpw_encode_packed(
              dPtr,
              dLen,
              bw >>> 0,
              isSig ? 1 : 0,
              shPtr,
              ndim,
              effortId,
              tol.mode,
              tol.a,
              tol.b,
              hasNodata ? 1 : 0,
              Number(ndBits & 0xffff_ffffn),
              Number((ndBits >> 32n) & 0xffff_ffffn),
              subchunkTargetElems,
              scNdim > 0 ? scPtr : 0,
              scNdim,
              ordNdim > 0 ? ordPtr : 0,
              ordNdim,
              dither.mode,
              dkPtr,
              preserveZeroInLossy ? 1 : 0
            ) >>> 0
          )
        )
      )
    )
  );
  if (rc !== LPW_OK) throw readLastError(w, rc);
  return readLastOut(w);
}

/**
 * Asynchronously encode an arbitrary `1..=64`-bit integer array (pre-packed bytes or unpacked integer
 * TypedArray / Array) into an `LPCodec2` `Uint8Array`.
 */
export async function encodePacked(data, bitWidth, signed, shape, options = {}) {
  const opts =
    shape !== undefined &&
    shape !== null &&
    !Array.isArray(shape) &&
    !ArrayBuffer.isView(shape) &&
    typeof shape === "object"
      ? shape
      : options;
  await initLpcodec(opts?.wasmInput);
  return encodePackedSync(data, bitWidth, signed, shape, options);
}

