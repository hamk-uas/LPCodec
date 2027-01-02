/**
 * `zarrita` Zarr v3 `array_to_bytes` codec plugin and HTTP range-request sub-chunk box reader
 * for the Verus-verified `LPCodec2` codec (`"lpcodec"`).
 *
 * Reads (`decode`, `get`, `getSubchunkBox`, `iterSubchunkBox`) lazily load only the ~154 KiB
 * gzipped `lpcodec_wasm_decode.wasm` module; `lpcodec_wasm.wasm` is fetched only if `encode()` is called.
 */

import {
  LPCODEC_V3_NAME,
  LPCODEC_V3_URI,
  configureLpcodec,
  encodeSync,
  initLpcodec,
} from "./index.mjs";
import {
  LpcodecZarritaDecodeCodec,
  _LEGACY_LPCODEC_V3_URI,
  _mapZarritaFillValueToNodata,
  _packContiguousChunkData,
  get,
  getSubchunkBox,
  inspectZarrCodec,
  iterSubchunkBox,
  iterSubchunkBoxFromStore,
  lpcodecCodecConfig,
  readSubchunkBoxFromStore,
  registerLpcodecDecode,
  slice,
} from "./zarrita_decode.mjs";

export {
  LpcodecZarritaDecodeCodec,
  get,
  getSubchunkBox,
  inspectZarrCodec,
  iterSubchunkBox,
  iterSubchunkBoxFromStore,
  lpcodecCodecConfig,
  readSubchunkBoxFromStore,
  registerLpcodecDecode,
  slice,
};

/**
 * `zarrita` Zarr v3 `array_to_bytes` codec matching `lpcodec-zarrs` and `lpcodec.LpcodecCodec` 1-to-1.
 */
export class LpcodecZarritaCodec extends LpcodecZarritaDecodeCodec {
  static fromConfig(configuration, meta) {
    return new LpcodecZarritaCodec(configuration, meta);
  }

  async encode(chunk) {
    await initLpcodec(this._wasmInput);
    const cfg = this._cfg;
    const dtype = this._meta.dataType;
    const isComplex = dtype === "complex64" || dtype === "complex128";
    if (isComplex && cfg.categorical_values?.length) {
      throw new Error("categorical_values is not supported on complex64/complex128 arrays");
    }
    const wireDtype = isComplex ? (dtype === "complex64" ? "float32" : "float64") : dtype;
    const wireShape = isComplex ? [...chunk.shape, 2] : chunk.shape;
    const rawBytes = isComplex
      ? new Uint8Array(
          chunk.data.buffer,
          chunk.data.byteOffset,
          wireShape.reduce((a, b) => a * b, 1) * chunk.data.BYTES_PER_ELEMENT
        )
      : _packContiguousChunkData(chunk);
    const nodata = _mapZarritaFillValueToNodata(
      dtype,
      this._meta.fillValue,
      cfg.nodata_mode ?? "fill_value"
    );
    const sc =
      isComplex && Array.isArray(cfg.subchunk_shape) && cfg.subchunk_shape.length === chunk.shape.length
        ? [...cfg.subchunk_shape, 2]
        : (cfg.subchunk_shape ?? null);
    const msc =
      isComplex && Array.isArray(cfg.max_subchunk_shape) && cfg.max_subchunk_shape.length === chunk.shape.length
        ? [...cfg.max_subchunk_shape, 2]
        : (cfg.max_subchunk_shape ?? null);
    const order =
      isComplex && Array.isArray(cfg.dim_order) && cfg.dim_order.length === chunk.shape.length
        ? [...cfg.dim_order, chunk.shape.length]
        : (cfg.dim_order ?? null);
    const tol =
      isComplex && cfg.tolerance?.mode === "per_axis_absolute"
        ? cfg.tolerance
        : cfg.tolerance;
    return encodeSync(rawBytes, wireDtype, wireShape, {
      effort: cfg.effort ?? "default",
      tolerance: tol,
      nodata,
      subchunkTargetElems: (cfg.subchunk_target_elems ?? 16_384) * (isComplex ? 2 : 1),
      subchunkShape: sc,
      maxSubchunkShape: msc,
      dimOrder: order,
      dither: cfg.dither ?? "auto",
      preserveSignedZero: cfg.preserve_signed_zero ?? true,
      preserveZeroInLossy: cfg.preserve_zero_in_lossy ?? false,
      validRange: cfg.valid_range ?? null,
      categoricalBits: cfg.categorical_values ?? null,
    });
  }
}

/**
 * Register `"lpcodec"` (plus its Zarr v3 URI alias and `"numcodecs.lpcodec"`) in `zarrita.registry`.
 */
export function registerLpcodec(registry, options = {}) {
  if (options?.wasmInput !== undefined) {
    configureLpcodec({ wasmInput: options.wasmInput });
  }
  if (options?.decodeWasmInput !== undefined) {
    configureLpcodec({ decodeWasmInput: options.decodeWasmInput });
  }
  const regWasmInput = options?.wasmInput;
  const regDecodeWasmInput = options?.decodeWasmInput ?? regWasmInput;
  const CodecClass =
    regWasmInput === undefined && regDecodeWasmInput === undefined
      ? LpcodecZarritaCodec
      : class ConfiguredLpcodecZarritaCodec extends LpcodecZarritaCodec {
          constructor(configuration = {}, meta) {
            super(configuration, meta, {
              wasmInput: regWasmInput,
              decodeWasmInput: regDecodeWasmInput,
            });
          }
          static fromConfig(configuration, meta) {
            return new ConfiguredLpcodecZarritaCodec(configuration, meta);
          }
        };
  const loader = async () => CodecClass;
  registry.set(LPCODEC_V3_NAME, loader);
  registry.set(LPCODEC_V3_URI, loader);
  registry.set(_LEGACY_LPCODEC_V3_URI, loader);
  registry.set("numcodecs.lpcodec", loader);
  return registry;
}
