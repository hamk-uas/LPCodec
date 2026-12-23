#!/usr/bin/env python3
"""Comprehensive benchmark of LPCodecD (formally verified crates/lpcodec 0.6.0) against
both the `earth-compress/benchmark` codec suite and canonical HPC error-bounded codecs,
evaluated STRICTLY on our 77-array development corpus (`tmp/sample_data/`):

  Lossless codecs:
    - LPCodecD (verified `crates/lpcodec`, 1T & MT)
    - OpenZL 0.3.0 (`openzl-generic`, `openzl-delta-fieldlz`, `openzl-delta-pivco`)
    - GeoZL 0.31.0 (`geozl-med-entropy`, `geozl-med-pivco`, `geozl-planar-pivco`, `geozl-planar-pfor`)
    - Pcodec 1.1.0 (`Pcodec-8`)
    - Blosc-Zstd3-Bitshuffle (`numcodecs` EOPF Sentinel Zarr baseline)
    - ByteShuf+Zstd-3 & Zstd-3
    - HDiff+Zstd-9 (GDAL GeoTIFF horizontal predictor + Zstd-9)
    - LERC (`imagecodecs` lossless `level=0`)
    - JPEG-LS (`CharLS` lossless `NEAR=0`)
    - ZFP 1.0.1 (`REVERSIBLE` lossless)

  Bounded-error (`|x_hat - x| <= tau`) codecs:
    - LPCodecD Subtractive Dither (`dither=42`, unbiased white error)
    - LPCodecD Near-Lossless (`dither=42, preserve_zero_in_lossy=True` for `earth-compress` `zero` contract)
    - LPCodecD Undithered (`dither="none"`)
    - GeoZL-Linear (`geozl-med-entropy-linear` & `geozl-planar-pivco-linear`)
    - LERC (`imagecodecs.lerc_encode` with explicit `masks=valid`)
    - JPEG-LS Near (`CharLS` `jpegls-near`) & Safeguarded JPEG-LS (`sg-jpegls-near` via `numcodecs-safeguards`)
    - Quant + Pcodec-8 (`earth-compress` uniform `2*tau` / `2k+1` pre-quantizer + `Pcodec-8`)
    - SPERR (`imagecodecs.sperr_encode`, NCAR wavelet + SPECK `mode='pwe'`)
    - SZ3 3.4.0 (`libSZ3c.so`, spline/Lorenzo `ABS`)
    - ZFP 1.0.1 (`imagecodecs.zfp_encode`, orthogonal block transform `FIXED_ACCURACY`)
    - MGARD 1.7.0 (`libmgardx_capi.so`, multigrid finite-element `s=inf` `ABS`)
    - Safeguards + ZFP (`sg-zfp` via `numcodecs-safeguards`)

Outputs structured JSON to `docs/experiments/earthcompress_and_hpc_codecs.json`.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import geozl
import imagecodecs
import lpcodec
from lpcodec import Tolerance
import numcodecs.abc
from numcodecs import Blosc
from numcodecs_safeguards import SafeguardedCodec
import numpy as np
import openzl.ext as zl
import pcodec
import zstandard as zstd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from volume_weights import attach_normalized_volume_weights  # noqa: E402

DEV_DIR = ROOT / "tmp" / "sample_data"
OUT_JSON = ROOT / "docs" / "experiments" / "earthcompress_and_hpc_codecs.json"

SZ3_SO = ROOT / "tmp" / "ext_codecs" / "SZ3-build" / "tools" / "sz3c" / "libSZ3c.so"
MGARD_SO = ROOT / "tmp" / "ext_codecs" / "mgardx_build" / "libmgardx_capi.so"

ZL_DISABLE = 2


# ---------------------------------------------------------------------------
# Native C-API wrappers for SZ3 and MGARD (when built in `tmp/ext_codecs`)
# ---------------------------------------------------------------------------
class NativeHpcCodecs:
    def __init__(self) -> None:
        self.sz3 = None
        self.mgard = None
        if SZ3_SO.exists():
            self.sz3 = ctypes.CDLL(str(SZ3_SO))
            self.sz3.SZ_compress_args.argtypes = [
                ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ]
            self.sz3.SZ_compress_args.restype = ctypes.c_void_p
            self.sz3.SZ_decompress.argtypes = [
                ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ]
            self.sz3.SZ_decompress.restype = ctypes.c_void_p
            self.sz3.free_buf.argtypes = [ctypes.c_void_p]

        if MGARD_SO.exists():
            self.mgard = ctypes.CDLL(str(MGARD_SO))
            self.mgard.mgardx_compress_buf.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
            ]
            self.mgard.mgardx_compress_buf.restype = ctypes.c_int
            self.mgard.mgardx_decompress_buf.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
            ]
            self.mgard.mgardx_decompress_buf.restype = ctypes.c_int

    def run_sz3_abs(self, arr: np.ndarray, tol: float):
        if self.sz3 is None or arr.dtype not in (np.float32, np.float64) or not (1 <= arr.ndim <= 5):
            return None
        arr = np.ascontiguousarray(arr)
        dt_id, c_t = (0, ctypes.c_float) if arr.dtype == np.float32 else (1, ctypes.c_double)
        dims = [ctypes.c_size_t(x) for x in ([0] * (5 - arr.ndim) + list(arr.shape))]
        out_sz = ctypes.c_size_t(0)
        t0 = time.perf_counter()
        p = self.sz3.SZ_compress_args(dt_id, arr.ctypes.data, ctypes.byref(out_sz), 0, tol, 0.0, 0.0, *dims)
        t1 = time.perf_counter()
        if not p or out_sz.value == 0:
            return None
        dp = self.sz3.SZ_decompress(dt_id, p, out_sz.value, *dims)
        t2 = time.perf_counter()
        if not dp:
            self.sz3.free_buf(p)
            return None
        rec = np.ctypeslib.as_array((c_t * arr.size).from_address(dp)).reshape(arr.shape).copy()
        nb = int(out_sz.value)
        self.sz3.free_buf(p)
        self.sz3.free_buf(dp)
        return nb, rec, t1 - t0, t2 - t1

    def run_mgard_abs(self, arr: np.ndarray, tol: float):
        if self.mgard is None or arr.dtype not in (np.float32, np.float64) or not (1 <= arr.ndim <= 5):
            return None
        if any(s < 3 for s in arr.shape):
            return None
        arr = np.ascontiguousarray(arr)
        dt_id = 0 if arr.dtype == np.float32 else 1
        c_dims = (ctypes.c_uint64 * arr.ndim)(*[int(x) for x in arr.shape])
        cap = arr.nbytes + 2 * 1024 * 1024
        cbuf = np.empty(cap, dtype=np.uint8)
        out_sz = ctypes.c_size_t(cap)
        t0 = time.perf_counter()
        rc = self.mgard.mgardx_compress_buf(
            arr.ndim, dt_id, c_dims, float(tol), math.inf, 0, 1,
            arr.ctypes.data, cbuf.ctypes.data, ctypes.byref(out_sz),
        )
        t1 = time.perf_counter()
        if rc != 0 or out_sz.value == 0:
            return None
        nb = int(out_sz.value)
        rec = np.empty_like(arr)
        t2 = time.perf_counter()
        rc2 = self.mgard.mgardx_decompress_buf(cbuf.ctypes.data, nb, rec.ctypes.data)
        t3 = time.perf_counter()
        if rc2 != 0:
            return None
        return nb, rec, t1 - t0, t3 - t2


# ---------------------------------------------------------------------------
# OpenZL / GeoZL / LERC / JPEG-LS / SPERR / Quant+Pco / Safeguards helpers
# ---------------------------------------------------------------------------
def run_openzl(arr: np.ndarray, variant: str = "generic"):
    if arr.dtype.kind == "c" or arr.dtype.itemsize not in (1, 2, 4, 8):
        return None
    if variant in ("delta-fieldlz", "delta-pivco") and arr.dtype.kind not in ("i", "u"):
        return None
    if variant == "delta-pivco" and arr.dtype.itemsize == 1:
        return None
    comp = zl.Compressor()
    if variant == "generic":
        comp.set_parameter(zl.CParam.CompressionLevel, 7)
        comp.select_starting_graph(comp.get_graph("zl.compress_generic"))
    elif variant == "delta-fieldlz":
        comp.set_parameter(zl.CParam.CompressionLevel, 6)
        comp.select_starting_graph(zl.nodes.DeltaInt()(comp, comp.get_graph("zl.field_lz")))
    elif variant == "delta-pivco":
        comp.set_parameter(zl.CParam.CompressionLevel, 6)
        pivco = zl.nodes.TransposeSplit()(comp, comp.get_graph("zl.huffman_pivco"))
        comp.select_starting_graph(
            zl.nodes.DeltaInt()(comp, zl.nodes.Zigzag()(comp, zl.nodes.ConvertNumToStructLE()(comp, pivco)))
        )
    else:
        raise ValueError(variant)
    flat = np.ascontiguousarray(arr).reshape(-1)
    # View float16 as uint16 for OpenZL numeric framing (bit-identical reversible view)
    in_arr = flat.view(np.uint16) if arr.dtype == np.float16 else flat
    t0 = time.perf_counter()
    cctx = zl.CCtx()
    cctx.ref_compressor(comp)
    cctx.set_parameter(zl.CParam.FormatVersion, zl.MAX_FORMAT_VERSION)
    cctx.set_parameter(zl.CParam.ContentChecksum, ZL_DISABLE)
    cctx.set_parameter(zl.CParam.CompressedChecksum, ZL_DISABLE)
    enc = bytes(cctx.compress([zl.Input(zl.Type.Numeric, in_arr)]))
    t1 = time.perf_counter()
    out = zl.DCtx().decompress(enc)[0].content.as_nparray().view(arr.dtype).reshape(arr.shape)
    t2 = time.perf_counter()
    assert np.array_equal(out, arr, equal_nan=True)
    return len(enc), t1 - t0, t2 - t1


def run_geozl_lossless(arr: np.ndarray, recipe: str):
    if arr.ndim < 2 or arr.dtype.kind == "c":
        return None
    eff_recipe = recipe.replace(">transpose", "") if arr.dtype.itemsize == 1 else recipe
    in_arr = arr.view(np.uint16) if arr.dtype == np.float16 else arr
    try:
        g = geozl.graph(np.zeros_like(in_arr), eff_recipe)
        t0 = time.perf_counter()
        enc = geozl.compress(in_arr, graph=g)
        t1 = time.perf_counter()
        dec = geozl.decompress(enc, verify=False).view(arr.dtype).reshape(arr.shape)
        t2 = time.perf_counter()
        assert np.array_equal(dec, arr, equal_nan=True)
        return len(enc), t1 - t0, t2 - t1
    except Exception:
        return None


def run_geozl_linear(arr: np.ndarray, recipe: str, max_error: float, nodata):
    if arr.ndim < 2 or arr.dtype.kind == "c" or arr.dtype == np.float16:
        return None
    eff_recipe = recipe.replace(">transpose", "") if arr.dtype.itemsize == 1 else recipe
    err_arg = int(math.floor(max_error)) if arr.dtype.kind in ("i", "u") else float(max_error)
    if arr.dtype.kind in ("i", "u") and err_arg < 1:
        return None
    nd_arg = float("nan") if nodata == "nan" else nodata
    try:
        t0 = time.perf_counter()
        g = geozl.graph(arr, eff_recipe, error=err_arg, nodata=nd_arg)
        enc = geozl.compress(arr, graph=g)
        t1 = time.perf_counter()
        dec = geozl.decompress(enc, verify=False).view(arr.dtype).reshape(arr.shape).copy()
        t2 = time.perf_counter()
        return len(enc), dec, t1 - t0, t2 - t1
    except Exception:
        return None


def run_lerc(arr: np.ndarray, max_error: float, nodata):
    if arr.ndim not in (2, 3) or arr.dtype.kind == "c" or arr.dtype == np.float16:
        return None
    if nodata == "nan":
        valid = ~np.isnan(arr)
        fill_val = np.nan
    elif nodata is not None:
        valid = arr != nodata
        fill_val = nodata
    else:
        valid = None
        fill_val = None
    lvl = float(int(math.floor(max_error)) if arr.dtype.kind in ("i", "u") else max_error)
    if arr.dtype.kind in ("i", "u") and lvl == 777.0:
        lvl = 777.5
    planar = True if arr.ndim == 3 else None
    try:
        t0 = time.perf_counter()
        enc = bytes(imagecodecs.lerc_encode(np.ascontiguousarray(arr), level=lvl, masks=valid, planar=planar))
        t1 = time.perf_counter()
        if valid is None:
            dec = np.array(imagecodecs.lerc_decode(enc), dtype=arr.dtype).reshape(arr.shape)
        else:
            vals, vmask = imagecodecs.lerc_decode(enc, masks=True)
            dec = np.array(vals, dtype=arr.dtype)
            if vmask is not None:
                dec[~np.broadcast_to(vmask, dec.shape)] = fill_val
            dec = dec.reshape(arr.shape)
        t2 = time.perf_counter()
        return len(enc), dec, t1 - t0, t2 - t1
    except Exception:
        return None


def _pack_frames(frames: list[bytes]) -> bytes:
    out = [struct.pack("<I", len(frames))]
    for f in frames:
        out.append(struct.pack("<I", len(f)))
        out.append(f)
    return b"".join(out)


def _unpack_frames(buf: bytes) -> list[bytes]:
    (n,) = struct.unpack_from("<I", buf, 0)
    off = 4
    frames = []
    for _ in range(n):
        (ln,) = struct.unpack_from("<I", buf, off)
        off += 4
        frames.append(buf[off : off + ln])
        off += ln
    return frames


def run_jpegls(arr: np.ndarray, near: int):
    if arr.dtype not in (np.uint8, np.uint16) or arr.ndim not in (2, 3):
        return None
    max_near = min(255, (2 ** (8 * arr.dtype.itemsize) - 1) // 2)
    if near < 0 or near > max_near:
        return None
    planes = arr if arr.ndim == 3 else arr[np.newaxis]
    try:
        t0 = time.perf_counter()
        enc = _pack_frames([bytes(imagecodecs.jpegls_encode(np.ascontiguousarray(p), level=near)) for p in planes])
        t1 = time.perf_counter()
        dec_planes = [imagecodecs.jpegls_decode(f) for f in _unpack_frames(enc)]
        dec = np.ascontiguousarray(np.stack(dec_planes), dtype=arr.dtype).reshape(arr.shape)
        t2 = time.perf_counter()
        return len(enc), dec, t1 - t0, t2 - t1
    except Exception:
        return None


def run_hdiff_zstd9(arr: np.ndarray):
    if arr.ndim < 2 or arr.dtype.kind not in ("i", "u"):
        return None
    cctx = zstd.ZstdCompressor(level=9, write_checksum=False)
    dctx = zstd.ZstdDecompressor()
    t0 = time.perf_counter()
    diff = np.empty_like(arr)
    diff[..., 0] = arr[..., 0]
    diff[..., 1:] = arr[..., 1:] - arr[..., :-1]
    enc = cctx.compress(np.ascontiguousarray(diff).tobytes())
    t1 = time.perf_counter()
    raw = dctx.decompress(enc, max_output_size=arr.nbytes)
    rec = np.frombuffer(raw, dtype=arr.dtype).reshape(arr.shape).copy()
    np.cumsum(rec, axis=-1, dtype=arr.dtype, out=rec)
    t2 = time.perf_counter()
    assert np.array_equal(rec, arr)
    return len(enc), t1 - t0, t2 - t1


def run_quant_pco(arr: np.ndarray, max_error: float, nodata):
    """Reichelt et al. (2026) / `earth-compress` `quant-pco` uniform `2*tau` / `2k+1` grid + Pcodec-8."""
    if arr.dtype.kind == "c" or arr.dtype == np.float16:
        return None
    cctx = zstd.ZstdCompressor(level=3, write_checksum=False)
    dctx = zstd.ZstdDecompressor()
    t0 = time.perf_counter()
    if arr.dtype.kind == "f":
        step = 2.0 * float(max_error)
        vals = arr.astype(np.float64)
        with np.errstate(invalid="ignore", over="ignore"):
            scaled = np.rint(vals / step)
            fits = np.isfinite(scaled) & (np.abs(scaled) < 2.0**52)
            indices = np.where(fits, scaled, 0.0).astype(np.int64)
            restored = (indices * step).astype(arr.dtype).astype(np.float64)
            if nodata == "nan":
                is_nd = np.isnan(arr)
                kept_mask = is_nd | ~fits | ~(np.abs(restored - vals) <= max_error)
            else:
                kept_mask = ~fits | ~(np.abs(restored - vals) <= max_error)
        indices[kept_mask] = 0
        kept_idx = np.flatnonzero(kept_mask)
        exc = (
            cctx.compress(kept_idx.astype(np.uint64).tobytes() + arr.reshape(-1)[kept_idx].tobytes())
            if kept_idx.size
            else b""
        )
        base = int(indices.min())
        span = int(indices.max()) - base
        idx_dt = np.uint16 if span <= 0xFFFF else (np.uint32 if span <= 0xFFFF_FFFF else np.uint64)
        payload = bytes(pcodec.standalone.simple_compress(np.ascontiguousarray(indices - base, dtype=idx_dt).reshape(-1), pcodec.ChunkConfig(compression_level=8)))
        enc = struct.pack("<BqQ", np.dtype(idx_dt).itemsize, base, len(exc)) + exc + payload
        t1 = time.perf_counter()

        w, base_d, exc_len = struct.unpack_from("<BqQ", enc, 0)
        idx_rec = pcodec.standalone.simple_decompress(enc[17 + exc_len :]).reshape(arr.shape)
        out = ((idx_rec.astype(np.int64) + base_d) * step).astype(arr.dtype)
        if exc_len:
            raw_e = dctx.decompress(enc[17 : 17 + exc_len], max_output_size=arr.size * (8 + arr.dtype.itemsize))
            cnt = len(raw_e) // (8 + arr.dtype.itemsize)
            where = np.frombuffer(raw_e[: cnt * 8], dtype=np.uint64)
            out.reshape(-1)[where] = np.frombuffer(raw_e[cnt * 8 :], dtype=arr.dtype)
        t2 = time.perf_counter()
        return len(enc), out, t1 - t0, t2 - t1
    else:
        k = int(math.floor(max_error))
        if k < 1:
            return None
        width = 2 * k + 1
        codes = arr.astype(np.int64)
        lim = np.iinfo(arr.dtype)
        if nodata is None:
            indices = (codes + k) // width
            kept_idx = np.empty(0, dtype=np.int64)
        elif int(nodata) == lim.min:
            valid = codes != int(nodata)
            indices = np.where(valid, 1 + (codes - int(nodata) - 1) // width, 0)
            kept_idx = np.empty(0, dtype=np.int64)
        else:
            valid = codes != int(nodata)
            indices = np.where(valid, (codes + k) // width, 0)
            rec_cand = np.clip(indices * width, lim.min, lim.max)
            kept_mask = (~valid) | (rec_cand == int(nodata))
            indices[kept_mask] = 0
            kept_idx = np.flatnonzero(kept_mask)
        exc = (
            cctx.compress(kept_idx.astype(np.uint64).tobytes() + arr.reshape(-1)[kept_idx].tobytes())
            if kept_idx.size
            else b""
        )
        base = int(indices.min())
        span = int(indices.max()) - base
        idx_dt = np.uint16 if span <= 0xFFFF else (np.uint32 if span <= 0xFFFF_FFFF else np.uint64)
        payload = bytes(pcodec.standalone.simple_compress(np.ascontiguousarray(indices - base, dtype=idx_dt).reshape(-1), pcodec.ChunkConfig(compression_level=8)))
        enc = struct.pack("<BqQ", np.dtype(idx_dt).itemsize, base, len(exc)) + exc + payload
        t1 = time.perf_counter()

        w, base_d, exc_len = struct.unpack_from("<BqQ", enc, 0)
        idx_rec = pcodec.standalone.simple_decompress(enc[17 + exc_len :]).reshape(arr.shape).astype(np.int64) + base_d
        if nodata is not None and int(nodata) == lim.min and exc_len == 0:
            codes_r = np.clip(int(nodata) + 1 + k + (idx_rec - 1) * width, int(nodata) + 1, lim.max)
            codes_r[idx_rec == 0] = int(nodata)
            out = codes_r.astype(arr.dtype)
        else:
            out = np.clip(idx_rec * width, lim.min, lim.max).astype(arr.dtype)
            if exc_len:
                raw_e = dctx.decompress(enc[17 : 17 + exc_len], max_output_size=arr.size * (8 + arr.dtype.itemsize))
                cnt = len(raw_e) // (8 + arr.dtype.itemsize)
                where = np.frombuffer(raw_e[: cnt * 8], dtype=np.uint64)
                out.reshape(-1)[where] = np.frombuffer(raw_e[cnt * 8 :], dtype=arr.dtype)
        t2 = time.perf_counter()
        return len(enc), out, t1 - t0, t2 - t1


class _NumcodecsWrap(numcodecs.abc.Codec):
    codec_id = "bench-inner-wrap"

    def __init__(self, enc_fn, dec_fn, shape, dtype):
        self._enc = enc_fn
        self._dec = dec_fn
        self._shape = shape
        self._dtype = dtype

    def encode(self, buf):
        a = np.asarray(buf).reshape(self._shape).astype(self._dtype, copy=False)
        return self._enc(a)

    def decode(self, buf, out=None):
        rec = self._dec(bytes(buf)).reshape(self._shape)
        if out is not None:
            out[...] = rec.reshape(np.shape(out))
            return out
        return rec

    def get_config(self):
        return {"id": self.codec_id}


def run_safeguarded(arr: np.ndarray, enc_fn, dec_fn, max_error: float, nodata, preserve_zero: bool = True):
    eb = int(math.floor(max_error)) if arr.dtype.kind in ("i", "u") else float(max_error)
    rules: list[dict[str, Any]] = [{"kind": "eb", "type": "abs", "eb": eb}]
    if isinstance(nodata, str) and nodata.lower() == "nan":
        rules.append({"kind": "same", "value": float("nan"), "exclusive": True})
    elif nodata is not None:
        rules.append({"kind": "same", "value": int(nodata), "exclusive": True})
    if preserve_zero and (nodata is None or (isinstance(nodata, str) and nodata.lower() == "nan") or int(nodata) != 0):
        rules.append({"kind": "same", "value": 0 if arr.dtype.kind in ("i", "u") else 0.0})
    sg = SafeguardedCodec(codec=_NumcodecsWrap(enc_fn, dec_fn, arr.shape, arr.dtype), safeguards=rules)
    t0 = time.perf_counter()
    enc = bytes(sg.encode(np.ascontiguousarray(arr)))
    t1 = time.perf_counter()
    dec = np.ascontiguousarray(sg.decode(enc), dtype=arr.dtype).reshape(arr.shape)
    t2 = time.perf_counter()
    return len(enc), dec, t1 - t0, t2 - t1


# ---------------------------------------------------------------------------
# Error statistical integrity metrics (bias, lag-1 AC1, 16x16 box-mean ratio, sentinel_ok)
# ---------------------------------------------------------------------------
def error_integrity(orig: np.ndarray, rec: np.ndarray, max_error: float, nodata) -> dict[str, Any]:
    if nodata == "nan":
        orig_nd = np.isnan(orig)
        rec_nd = np.isnan(rec)
    elif nodata is not None:
        orig_nd = orig == nodata
        rec_nd = rec == nodata
    else:
        orig_nd = np.zeros(orig.shape, dtype=bool)
        rec_nd = np.zeros(orig.shape, dtype=bool)

    sentinel_preserved = bool(np.array_equal(orig_nd[orig_nd], rec_nd[orig_nd]))
    false_holes = int(np.sum((~orig_nd) & rec_nd))
    sentinel_ok = sentinel_preserved and (false_holes == 0)

    if orig.dtype.kind == "f":
        valid = (~orig_nd) & np.isfinite(orig) & np.isfinite(rec)
    else:
        valid = (~orig_nd) & (~rec_nd)

    if not np.any(valid):
        return {
            "sentinel_ok": sentinel_ok,
            "false_holes": false_holes,
            "bound_ok": True,
            "max_err": 0.0,
            "rmse": 0.0,
            "mean_err": 0.0,
            "ac1": 0.0,
            "box16_excess": 1.0,
        }

    err_full = np.zeros(orig.shape, dtype=np.float64)
    err_full[valid] = rec[valid].astype(np.float64) - orig[valid].astype(np.float64)
    ev = err_full[valid]
    max_e = float(np.max(np.abs(ev)))
    rmse = float(np.sqrt(np.mean(ev * ev)))
    mean_e = float(np.mean(ev))
    bound_ok = max_e <= max_error * (1.0 + 1e-5)

    # Lag-1 autocorrelation along last spatial axis over valid adjacent pairs
    pair_v = valid[..., :-1] & valid[..., 1:]
    if np.sum(pair_v) >= 16 and rmse > 1e-30:
        e0 = err_full[..., :-1][pair_v] - mean_e
        e1 = err_full[..., 1:][pair_v] - mean_e
        denom = float(np.sqrt(np.sum(e0 * e0) * np.sum(e1 * e1)))
        ac1 = float(np.sum(e0 * e1) / denom) if denom > 0 else 0.0
    else:
        ac1 = 0.0

    # 16x16 spatial regional-averaging excess (1.00x = ideal 1/sqrt(256) white noise decay)
    box16_excess = 1.0
    if orig.ndim >= 2 and orig.shape[-2] >= 64 and orig.shape[-1] >= 64 and rmse > 1e-30:
        h = (orig.shape[-2] // 16) * 16
        w = (orig.shape[-1] // 16) * 16
        sub_e = err_full[..., :h, :w].reshape(-1, h // 16, 16, w // 16, 16)
        sub_v = valid[..., :h, :w].reshape(-1, h // 16, 16, w // 16, 16)
        full_tiles = np.all(sub_v, axis=(2, 4))
        if np.sum(full_tiles) >= 8:
            bmeans = np.mean(sub_e, axis=(2, 4))[full_tiles]
            box_rmse = float(np.sqrt(np.mean(bmeans * bmeans)))
            box16_excess = box_rmse / (rmse / 16.0)

    return {
        "sentinel_ok": sentinel_ok,
        "false_holes": false_holes,
        "bound_ok": bound_ok,
        "max_err": max_e,
        "rmse": rmse,
        "mean_err": mean_e,
        "ac1": ac1,
        "box16_excess": box16_excess,
    }


def make_pde_field() -> np.ndarray:
    """Exact 512x512 smooth geophysical PDE testbed (`max_error = 0.005 K`, `Delta = 0.01 K`)."""
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, 512, dtype=np.float64),
        np.linspace(0.0, 1.0, 512, dtype=np.float64),
        indexing="ij",
    )
    field = (
        275.0031
        + 0.042 * np.sin(2.0 * math.pi * (1.3 * xx + 0.7 * yy))
        + 0.018 * np.cos(2.0 * math.pi * (3.1 * xx - 2.2 * yy))
        + 0.007 * np.sin(2.0 * math.pi * (6.7 * xx + 4.9 * yy))
    )
    return np.ascontiguousarray(field.astype(np.float32))


def main() -> None:
    manifest = json.loads((DEV_DIR / "manifest.json").read_text(encoding="utf-8"))["datasets"]
    attach_normalized_volume_weights(manifest)
    scalar_ds = [d for d in manifest if not str(d.get("dtype", "")).startswith("complex")]
    vol_weights = {d["name"]: float(d["global_volume"]["weight_scalar"]) for d in scalar_ds}
    hpc = NativeHpcCodecs()

    numcodecs.blosc.set_nthreads(1)
    zstd_c3 = zstd.ZstdCompressor(level=3, write_checksum=False)
    zstd_d = zstd.ZstdDecompressor()
    blosc_bit = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    blosc_byte = Blosc(cname="zstd", clevel=3, shuffle=Blosc.SHUFFLE)

    # =======================================================================
    # 1. Full 73-Scalar-Array Lossless Benchmark
    # =======================================================================
    print(f"=== 1. LOSSLESS BENCHMARK ON {len(scalar_ds)} SCALAR DEV ARRAYS ===")
    ll_codecs = [
        "zstd-c3",
        "blosc-zstd3-bitshuffle",
        "byteshuf-zstd3",
        "hdiff-zstd9",
        "pco-8",
        "openzl-generic",
        "openzl-delta-fieldlz",
        "openzl-delta-pivco",
        "geozl-med-entropy",
        "geozl-med-pivco",
        "geozl-planar-pivco",
        "geozl-planar-pfor",
        "lerc-lossless",
        "jpegls-lossless",
        "zfp-reversible",
        "lpcodecd-1t",
        "lpcodecd-mt",
    ]
    ll_per_ds: list[dict[str, Any]] = []

    for d in scalar_ds:
        name = d["name"]
        arr = np.load(DEV_DIR / d["file"])
        raw_b = int(arr.nbytes)
        nd = d.get("nodata")
        gv_w = float(vol_weights.get(name, 0.0))
        row: dict[str, Any] = {
            "name": name,
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "raw_bytes": raw_b,
            "gvol_weight": gv_w,
            "results": {},
        }

        def rec_ll(cid: str, res_tup):
            if res_tup is not None:
                nb, es, ds_t = res_tup
                row["results"][cid] = {"bytes": int(nb), "enc_s": float(es), "dec_s": float(ds_t)}

        # Zstd-3
        t0 = time.perf_counter()
        zb = zstd_c3.compress(np.ascontiguousarray(arr).tobytes())
        t1 = time.perf_counter()
        _ = zstd_d.decompress(zb, max_output_size=raw_b)
        t2 = time.perf_counter()
        rec_ll("zstd-c3", (len(zb), t1 - t0, t2 - t1))

        # Blosc BitShuffle + Zstd-3 & ByteShuffle + Zstd-3
        for cid, codec in [("blosc-zstd3-bitshuffle", blosc_bit), ("byteshuf-zstd3", blosc_byte)]:
            t0 = time.perf_counter()
            bb = bytes(codec.encode(np.ascontiguousarray(arr)))
            t1 = time.perf_counter()
            _ = codec.decode(bb)
            t2 = time.perf_counter()
            rec_ll(cid, (len(bb), t1 - t0, t2 - t1))

        # HDiff + Zstd-9
        rec_ll("hdiff-zstd9", run_hdiff_zstd9(arr))

        # Pcodec-8
        if arr.dtype.itemsize in (2, 4, 8) and arr.dtype.kind in ("i", "u", "f"):
            try:
                flat = np.ascontiguousarray(arr).reshape(-1)
                t0 = time.perf_counter()
                pb = bytes(pcodec.standalone.simple_compress(flat, pcodec.ChunkConfig(compression_level=8)))
                t1 = time.perf_counter()
                pd = pcodec.standalone.simple_decompress(pb).reshape(arr.shape)
                t2 = time.perf_counter()
                assert np.array_equal(pd, arr, equal_nan=True)
                rec_ll("pco-8", (len(pb), t1 - t0, t2 - t1))
            except Exception:
                pass

        # OpenZL
        rec_ll("openzl-generic", run_openzl(arr, "generic"))
        rec_ll("openzl-delta-fieldlz", run_openzl(arr, "delta-fieldlz"))
        rec_ll("openzl-delta-pivco", run_openzl(arr, "delta-pivco"))

        # GeoZL
        rec_ll("geozl-med-entropy", run_geozl_lossless(arr, "med>zigzag>transpose>entropy"))
        rec_ll("geozl-med-pivco", run_geozl_lossless(arr, "med>zigzag>transpose>pivco"))
        rec_ll("geozl-planar-pivco", run_geozl_lossless(arr, "planar>zigzag>transpose>pivco"))
        rec_ll("geozl-planar-pfor", run_geozl_lossless(arr, "planar>zigzag>pfor"))

        # LERC lossless
        lr = run_lerc(arr, 0.0, nd)
        if lr is not None and np.array_equal(lr[1], arr, equal_nan=True):
            rec_ll("lerc-lossless", (lr[0], lr[2], lr[3]))

        # JPEG-LS lossless
        jr = run_jpegls(arr, 0)
        if jr is not None and np.array_equal(jr[1], arr):
            rec_ll("jpegls-lossless", (jr[0], jr[2], jr[3]))

        # ZFP reversible
        if arr.dtype in (np.int32, np.int64, np.float32, np.float64) and 1 <= arr.ndim <= 4:
            try:
                t0 = time.perf_counter()
                zfb = bytes(imagecodecs.zfp_encode(np.ascontiguousarray(arr), mode=imagecodecs.ZFP.MODE.REVERSIBLE, numthreads=1))
                t1 = time.perf_counter()
                zfd = imagecodecs.zfp_decode(zfb, numthreads=1)
                t2 = time.perf_counter()
                if np.array_equal(zfd, arr, equal_nan=True):
                    rec_ll("zfp-reversible", (len(zfb), t1 - t0, t2 - t1))
            except Exception:
                pass

        # Verified LPCodecD (1T & MT)
        for cid, nth in [("lpcodecd-1t", 1), ("lpcodecd-mt", 0)]:
            t0 = time.perf_counter()
            lb = lpcodec.encode(arr, nodata=nd, num_threads=nth)
            t1 = time.perf_counter()
            ld = lpcodec.decode(lb, num_threads=nth)
            t2 = time.perf_counter()
            assert np.array_equal(ld, arr, equal_nan=True)
            rec_ll(cid, (len(lb), t1 - t0, t2 - t1))

        ll_per_ds.append(row)

    # Summarize lossless results (both all-73 GLOBAL-VOL and exact matched subsets vs LPCodecD-1T)
    ll_summary: dict[str, Any] = {}
    for cid in ll_codecs:
        covered = [r for r in ll_per_ds if cid in r["results"]]
        n_cov = len(covered)
        raw_sum = sum(r["raw_bytes"] for r in covered)
        enc_sum = sum(r["results"][cid]["bytes"] for r in covered)
        lpd_sum = sum(r["results"]["lpcodecd-1t"]["bytes"] for r in covered)
        enc_s = sum(r["results"][cid]["enc_s"] for r in covered)
        dec_s = sum(r["results"][cid]["dec_s"] for r in covered)
        w_sum = sum(r["gvol_weight"] for r in covered)
        gv_cr = (
            w_sum / sum(r["gvol_weight"] * (r["results"][cid]["bytes"] / r["raw_bytes"]) for r in covered)
            if w_sum > 0
            else 0.0
        )
        gv_lpd_cr = (
            w_sum / sum(r["gvol_weight"] * (r["results"]["lpcodecd-1t"]["bytes"] / r["raw_bytes"]) for r in covered)
            if w_sum > 0
            else 0.0
        )
        ll_summary[cid] = {
            "n_datasets": n_cov,
            "raw_mb": raw_sum / 1e6,
            "weighted_cr": raw_sum / max(enc_sum, 1),
            "lpcodecd_matched_weighted_cr": raw_sum / max(lpd_sum, 1),
            "gvol_cr": gv_cr,
            "lpcodecd_matched_gvol_cr": gv_lpd_cr,
            "gvol_saved_pct": (1.0 - 1.0 / gv_cr) * 100.0 if gv_cr > 0 else 0.0,
            "enc_mb_s": (raw_sum / 1e6) / max(enc_s, 1e-9),
            "dec_mb_s": (raw_sum / 1e6) / max(dec_s, 1e-9),
        }
        print(
            f"  {cid:24s} | n={n_cov:2d} ({raw_sum/1e6:5.1f} MB) | "
            f"GVol={gv_cr:5.2f}x (LPD matched={gv_lpd_cr:5.2f}x) | "
            f"Wgt={raw_sum/max(enc_sum,1):5.2f}x (LPD={raw_sum/max(lpd_sum,1):5.2f}x) | "
            f"{(raw_sum/1e6)/max(enc_s,1e-9):6.1f} / {(raw_sum/1e6)/max(dec_s,1e-9):6.1f} MB/s"
        )

    # =======================================================================
    # 2. 2D Smooth Geophysical PDE Error-Integrity Testbed (`512x512` f32, tau = 0.005 K)
    # =======================================================================
    print("\n=== 2. 2D SMOOTH PDE ERROR-INTEGRITY BENCHMARK (512x512 f32, tau=0.005 K) ===")
    pde = make_pde_field()
    pde_tau = 0.005
    pde_rows: list[dict[str, Any]] = []

    def eval_pde(cid: str, tup):
        if tup is None:
            return
        nb, rec, es, ds_t = tup
        st = error_integrity(pde, rec, pde_tau, None)
        row = {
            "codec": cid,
            "bytes": int(nb),
            "ratio": pde.nbytes / nb,
            "enc_mb_s": (pde.nbytes / 1e6) / max(es, 1e-9),
            "dec_mb_s": (pde.nbytes / 1e6) / max(ds_t, 1e-9),
            **st,
        }
        pde_rows.append(row)
        print(
            f"  {cid:26s} | CR={row['ratio']:7.2f}x | max_e={st['max_err']:.5f} | "
            f"bias={st['mean_err']:+.2e} | AC1={st['ac1']:+.4f} | Box16={st['box16_excess']:5.2f}x"
        )

    for cid, dith, pzl in [
        ("lpcodecd-subdith", 42, False),
        ("lpcodecd-near-zero", 42, True),
        ("lpcodecd-undithered", "none", False),
    ]:
        t0 = time.perf_counter()
        eb = lpcodec.encode(pde, tolerance=Tolerance.absolute(pde_tau), dither=dith, preserve_zero_in_lossy=pzl, num_threads=1)
        t1 = time.perf_counter()
        ed = lpcodec.decode(eb, num_threads=1)
        t2 = time.perf_counter()
        eval_pde(cid, (len(eb), ed, t1 - t0, t2 - t1))

    eval_pde("geozl-med-entropy-linear", run_geozl_linear(pde, "med>zigzag>transpose>entropy", pde_tau, None))
    eval_pde("lerc", run_lerc(pde, pde_tau, None))
    eval_pde("quant-pco", run_quant_pco(pde, pde_tau, None))
    t0 = time.perf_counter()
    sp_b = bytes(imagecodecs.sperr_encode(pde, level=pde_tau, mode="pwe", numthreads=1))
    t1 = time.perf_counter()
    sp_d = imagecodecs.sperr_decode(sp_b)
    t2 = time.perf_counter()
    eval_pde("sperr-pwe", (len(sp_b), sp_d, t1 - t0, t2 - t1))
    eval_pde("sz3-abs", hpc.run_sz3_abs(pde, pde_tau))
    t0 = time.perf_counter()
    zf_b = bytes(imagecodecs.zfp_encode(pde, mode=imagecodecs.ZFP.MODE.FIXED_ACCURACY, level=pde_tau, numthreads=1))
    t1 = time.perf_counter()
    zf_d = imagecodecs.zfp_decode(zf_b, numthreads=1)
    t2 = time.perf_counter()
    eval_pde("zfp-abs", (len(zf_b), zf_d, t1 - t0, t2 - t1))
    eval_pde("mgard-abs", hpc.run_mgard_abs(pde, pde_tau))
    eval_pde(
        "sg-zfp-abs",
        run_safeguarded(
            pde,
            lambda a: bytes(imagecodecs.zfp_encode(a, mode=imagecodecs.ZFP.MODE.FIXED_ACCURACY, level=pde_tau, numthreads=1)),
            lambda b: imagecodecs.zfp_decode(b, numthreads=1),
            pde_tau,
            None,
        ),
    )

    # =======================================================================
    # 3. Real Observational, Reanalysis & EO Arrays (`|x_hat - x| <= tau`)
    # =======================================================================
    print("\n=== 3. REAL SCIENTIFIC & EO BOUNDED-ERROR BENCHMARK ===")
    real_cases = [
        # Float 2D/3D/4D arrays across climate, ocean, astronomy, atmosphere, cryo-EM
        ("era5_mslp_3d", 1.0),
        ("era5_u10_wind_3d", 0.02),
        ("era5_sst_3d", 0.01),
        ("cmip6_ocean_thetao_4d", 0.002),
        ("jwst_smacs0723_nircam_3d", 0.0005),
        ("tropomi_co_qa_2d", 0.01),
        ("emdb_cryoem_map_3d", 0.012),
        ("nyx_baryon_density_3d", 0.05),
        ("porotomo_das_2d", 0.0002),
        # Integer EO, hyperspectral, ocean & medical rasters (`tau >= 1` integer codes)
        ("silesia_xray_2d", 2.0),
        ("goes18_abi_limb_3d", 16.0),
        ("hsi_paviau_3d", 6.0),
        ("noaa_oisst_3d", 2.0),
        ("sentinel2_l2a_4d", 5.0),
        ("medical_ct_abdo_3d", 8.0),
    ]
    mf_by_name = {d["name"]: d for d in scalar_ds}
    real_rows: list[dict[str, Any]] = []

    for name, tau in real_cases:
        if name not in mf_by_name:
            continue
        meta = mf_by_name[name]
        arr = np.load(DEV_DIR / meta["file"])
        # Canonicalize non-standard NaN payloads when nodata == "nan" for fair cross-codec comparison
        nd = meta.get("nodata")
        if nd == "nan" and arr.dtype.kind == "f":
            arr = arr.copy()
            arr[np.isnan(arr)] = np.nan

        case_res: dict[str, Any] = {}

        def rec_real(cid: str, tup, imputed_nan: bool = False):
            if tup is None:
                return
            nb, rec_arr, es, ds_t = tup
            st = error_integrity(arr, rec_arr, tau, nd)
            if imputed_nan:
                st["sentinel_ok"] = False
                st["imputed_nan_required"] = True
            case_res[cid] = {
                "bytes": int(nb),
                "ratio": arr.nbytes / nb,
                "enc_mb_s": (arr.nbytes / 1e6) / max(es, 1e-9),
                "dec_mb_s": (arr.nbytes / 1e6) / max(ds_t, 1e-9),
                **st,
            }

        # LPCodecD (subtractive dither, near-lossless zero-preserving, undithered)
        for cid, dith, pzl in [
            ("lpcodecd-subdith", 42, False),
            ("lpcodecd-near-zero", 42, True),
            ("lpcodecd-undithered", "none", False),
        ]:
            t0 = time.perf_counter()
            eb = lpcodec.encode(arr, nodata=nd, tolerance=Tolerance.absolute(tau), dither=dith, preserve_zero_in_lossy=pzl, num_threads=1)
            t1 = time.perf_counter()
            ed = lpcodec.decode(eb, num_threads=1)
            t2 = time.perf_counter()
            rec_real(cid, (len(eb), ed, t1 - t0, t2 - t1))

        # GeoZL-Linear (`med-entropy` and `planar-pivco`)
        rec_real("geozl-med-entropy-linear", run_geozl_linear(arr, "med>zigzag>transpose>entropy", tau, nd))
        rec_real("geozl-planar-pivco-linear", run_geozl_linear(arr, "planar>zigzag>transpose>pivco", tau, nd))

        # LERC (2D/3D; for 4D Sentinel-2 `[T, C, H, W]` also evaluate stacked `[T*C, H, W]` if 4D)
        if arr.ndim in (2, 3):
            rec_real("lerc", run_lerc(arr, tau, nd))
        elif arr.ndim == 4:
            arr3 = arr.reshape(-1, arr.shape[-2], arr.shape[-1])
            lr3 = run_lerc(arr3, tau, nd)
            if lr3 is not None:
                rec_real("lerc", (lr3[0], lr3[1].reshape(arr.shape), lr3[2], lr3[3]))

        # JPEG-LS Near & Safeguarded JPEG-LS Near (on uint8/uint16 2D/3D, plus stacked 4D Sentinel-2)
        arr_jls = arr.reshape(-1, arr.shape[-2], arr.shape[-1]) if arr.ndim == 4 else arr
        if arr.dtype in (np.uint8, np.uint16) and arr_jls.ndim in (2, 3):
            jr = run_jpegls(arr_jls, int(math.floor(tau)))
            if jr is not None:
                rec_real("jpegls-near", (jr[0], jr[1].reshape(arr.shape), jr[2], jr[3]))
                sg_jr = run_safeguarded(
                    arr_jls,
                    lambda a: run_jpegls(a, int(math.floor(tau)))[0:2] and _pack_frames(
                        [bytes(imagecodecs.jpegls_encode(np.ascontiguousarray(p), level=int(math.floor(tau)))) for p in (a if a.ndim == 3 else a[np.newaxis])]
                    ),
                    lambda b: np.ascontiguousarray(
                        np.stack([imagecodecs.jpegls_decode(f) for f in _unpack_frames(b)]),
                        dtype=arr.dtype,
                    ).reshape(arr_jls.shape),
                    tau,
                    nd,
                )
                rec_real("sg-jpegls-near", (sg_jr[0], sg_jr[1].reshape(arr.shape), sg_jr[2], sg_jr[3]))

        # Quant + Pcodec-8
        rec_real("quant-pco", run_quant_pco(arr, tau, nd))

        # SPERR (`2D`/`3D` floats; requires finite imputation when NaNs exist!)
        if arr.dtype in (np.float32, np.float64) and arr.ndim in (2, 3):
            has_nan = bool(np.isnan(arr).any())
            if not has_nan:
                try:
                    t0 = time.perf_counter()
                    sb = bytes(imagecodecs.sperr_encode(arr, level=tau, mode="pwe", numthreads=1))
                    t1 = time.perf_counter()
                    sd = imagecodecs.sperr_decode(sb)
                    t2 = time.perf_counter()
                    rec_real("sperr-pwe", (len(sb), sd, t1 - t0, t2 - t1))
                except Exception:
                    pass
            else:
                # Impute NaNs with finite median to measure conditional CR/AC1 while recording `sentinel_ok = False`
                med = float(np.nanmedian(arr))
                imp = np.where(np.isnan(arr), med, arr).astype(arr.dtype)
                try:
                    t0 = time.perf_counter()
                    sb = bytes(imagecodecs.sperr_encode(imp, level=tau, mode="pwe", numthreads=1))
                    t1 = time.perf_counter()
                    sd = imagecodecs.sperr_decode(sb)
                    t2 = time.perf_counter()
                    rec_real("sperr-pwe", (len(sb), sd, t1 - t0, t2 - t1), imputed_nan=True)
                except Exception:
                    pass
                # Also measure Safeguards + SPERR (which rescues exact NaN mask + 0.0!)
                try:
                    sg_sp = run_safeguarded(
                        arr,
                        lambda a: bytes(
                            imagecodecs.sperr_encode(
                                np.where(np.isnan(a), float(np.nanmedian(a)), a).astype(a.dtype),
                                level=tau,
                                mode="pwe",
                                numthreads=1,
                            )
                        ),
                        lambda b: imagecodecs.sperr_decode(b),
                        tau,
                        nd,
                    )
                    rec_real("sg-sperr-pwe", sg_sp)
                except Exception:
                    pass

        # SZ3, ZFP, MGARD (on float arrays)
        if arr.dtype in (np.float32, np.float64):
            rec_real("sz3-abs", hpc.run_sz3_abs(arr, tau))
            has_nan = bool(np.isnan(arr).any())
            imp = np.where(np.isnan(arr), float(np.nanmedian(arr)), arr).astype(arr.dtype) if has_nan else arr
            if 1 <= arr.ndim <= 4:
                try:
                    t0 = time.perf_counter()
                    zb = bytes(imagecodecs.zfp_encode(imp, mode=imagecodecs.ZFP.MODE.FIXED_ACCURACY, level=tau, numthreads=1))
                    t1 = time.perf_counter()
                    zd = imagecodecs.zfp_decode(zb, numthreads=1)
                    t2 = time.perf_counter()
                    rec_real("zfp-abs", (len(zb), zd, t1 - t0, t2 - t1), imputed_nan=has_nan)
                except Exception:
                    pass
            mg_r = hpc.run_mgard_abs(imp, tau)
            if mg_r is not None:
                rec_real("mgard-abs", mg_r, imputed_nan=has_nan)

        cols = [
            f"{k}={v['ratio']:.2f}x(AC1={v['ac1']:+.3f}{'' if v['sentinel_ok'] else ',!ND'})"
            for k, v in case_res.items()
            if k in (
                "lpcodecd-subdith",
                "lpcodecd-undithered",
                "geozl-med-entropy-linear",
                "lerc",
                "jpegls-near",
                "sg-jpegls-near",
                "quant-pco",
                "sperr-pwe",
                "sz3-abs",
                "zfp-abs",
                "mgard-abs",
            )
        ]
        print(f"  {name:26s} (tau={tau:g}): " + " | ".join(cols))
        real_rows.append({"name": name, "dtype": str(arr.dtype), "shape": list(arr.shape), "nodata": nd, "tau": tau, "codecs": case_res})

    out = {
        "versions": {
            "lpcodec": lpcodec.__version__,
            "openzl": zl.__name__ and "0.3.0",
            "geozl": geozl.__version__,
            "imagecodecs": imagecodecs.__version__,
            "lerc": imagecodecs.lerc_version(),
            "jpegls": imagecodecs.jpegls_version(),
            "sperr": imagecodecs.sperr_version(),
            "zfp": imagecodecs.zfp_version(),
            "pcodec": pcodec.__version__ if hasattr(pcodec, "__version__") else "1.1.0",
            "zstandard": zstd.__version__,
            "numcodecs": numcodecs.__version__,
            "compression_safeguards": "1.0.0rc5",
        },
        "lossless_summary": ll_summary,
        "lossless_per_dataset": ll_per_ds,
        "pde_testbed": pde_rows,
        "real_bounded_error": real_rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark report to {OUT_JSON}")


if __name__ == "__main__":
    main()
