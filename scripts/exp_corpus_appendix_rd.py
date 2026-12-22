#!/usr/bin/env python3
"""Augment `tmp/lpcodec_appendix_rd_rust.json` (77-array LPCodecD + LPCodec1 v0.5.0 Rate-RMSE)
with external lossless & lossy codecs on the exact same 77 arrays and `taus` budgets:
  - `openzl` (`openzl-generic`, level 7)
  - `geozl` (`geozl-med-entropy` lossless & `geozl-med-entropy-linear` lossy)
  - `pco` (`Pcodec-8` lossless & `quant-pco` lossy)
  - `bshuf_zstd3` (`Blosc-BitShuffle-Zstd3` lossless)
  - `lerc` (`imagecodecs` lossless & bounded-error)
  - `sperr` (`imagecodecs` `mode='pwe'` on 2D/3D finite float arrays)
  - `zfp` (`imagecodecs` `REVERSIBLE` & `FIXED_ACCURACY`)
  - `jpegls` (`CharLS` lossless & `NEAR` on 2D/3D uint8/uint16)

Writes complete unified archive to `docs/experiments/corpus_appendix_rd.json`.
"""

from __future__ import annotations

import ctypes
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import faiss
import imagecodecs
import lpcodec
from lpcodec import Tolerance
import numcodecs
from numcodecs import Blosc
import numpy as np
import pcodec
import zstandard as zstd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from exp_earthcompress_and_hpc_codecs import (  # noqa: E402
    run_geozl_linear,
    run_geozl_lossless,
    run_jpegls,
    run_lerc,
    run_openzl,
    run_quant_pco,
)

FLAC_SO = Path("/usr/lib/x86_64-linux-gnu/libFLAC.so.14")
_FLAC_LIB = None
_FLAC_WRITE_CB = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_void_p,
)
if FLAC_SO.exists():
    _FLAC_LIB = ctypes.CDLL(str(FLAC_SO))
    _FLAC_LIB.FLAC__stream_encoder_new.restype = ctypes.c_void_p
    _FLAC_LIB.FLAC__stream_encoder_delete.argtypes = [ctypes.c_void_p]
    _FLAC_LIB.FLAC__stream_encoder_set_channels.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _FLAC_LIB.FLAC__stream_encoder_set_bits_per_sample.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _FLAC_LIB.FLAC__stream_encoder_set_sample_rate.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _FLAC_LIB.FLAC__stream_encoder_set_compression_level.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _FLAC_LIB.FLAC__stream_encoder_set_streamable_subset.argtypes = [ctypes.c_void_p, ctypes.c_int]
    _FLAC_LIB.FLAC__stream_encoder_init_stream.argtypes = [
        ctypes.c_void_p, _FLAC_WRITE_CB, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    _FLAC_LIB.FLAC__stream_encoder_process_interleaved.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
    ]
    _FLAC_LIB.FLAC__stream_encoder_finish.argtypes = [ctypes.c_void_p]

AUDIO_DATASETS_SR: dict[str, int] = {
    "pam_audiomoth_bird_1d": 48000,
    "pam_bat_ultrasound_1d": 375000,
    "xiph_ed_audio_mono_1d": 48000,
    "xiph_ed_audio_stereo_2d": 48000,
    "mbari_hydrophone_1d": 256000,
}


def run_flac8(arr: np.ndarray, sample_rate: int) -> int | None:
    if _FLAC_LIB is None or arr.dtype not in (np.int16, np.int32):
        return None
    if arr.ndim == 1:
        channels, frames = 1, arr.shape[0]
    elif arr.ndim == 2 and arr.shape[1] <= 8:
        frames, channels = arr.shape
    else:
        return None
    if arr.dtype == np.int16:
        bps = 16
    else:
        mx = int(max(abs(int(arr.min())), abs(int(arr.max()))))
        bps = 24 if mx < (1 << 23) else 32
    pcm32 = np.ascontiguousarray(arr, dtype=np.int32)
    chunks: list[bytes] = []

    @_FLAC_WRITE_CB
    def _write(_enc, buf, nbytes, _samples, _frame, _client):
        chunks.append(ctypes.string_at(buf, nbytes))
        return 0

    enc = _FLAC_LIB.FLAC__stream_encoder_new()
    try:
        _FLAC_LIB.FLAC__stream_encoder_set_streamable_subset(enc, 0)
        _FLAC_LIB.FLAC__stream_encoder_set_channels(enc, channels)
        _FLAC_LIB.FLAC__stream_encoder_set_bits_per_sample(enc, bps)
        _FLAC_LIB.FLAC__stream_encoder_set_sample_rate(enc, sample_rate)
        _FLAC_LIB.FLAC__stream_encoder_set_compression_level(enc, 8)
        if _FLAC_LIB.FLAC__stream_encoder_init_stream(enc, _write, None, None, None, None) != 0:
            return None
        if _FLAC_LIB.FLAC__stream_encoder_process_interleaved(
            enc, pcm32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), frames
        ) != 1:
            return None
        if _FLAC_LIB.FLAC__stream_encoder_finish(enc) != 1:
            return None
    finally:
        _FLAC_LIB.FLAC__stream_encoder_delete(enc)
    return sum(len(c) for c in chunks)


def run_jpeg2k(arr: np.ndarray, tau: float) -> tuple[int, np.ndarray] | None:
    if arr.dtype not in (np.uint8, np.uint16, np.int16) or arr.ndim not in (2, 3, 4):
        return None
    h, w = arr.shape[-2], arr.shape[-1]
    if h < 32 or w < 32:
        return None
    planes = arr.reshape(-1, h, w) if arr.ndim >= 3 else arr[np.newaxis]
    if planes.shape[0] > 256:
        return None
    if tau <= 0.0:
        lvl = 0
    else:
        peak = 65535.0 if arr.dtype.itemsize == 2 else 255.0
        lvl = max(1, min(999, int(round(20.0 * math.log10(peak / max(tau / math.sqrt(3.0), 1e-6))))))
    try:
        enc_frames = [
            bytes(imagecodecs.jpeg2k_encode(np.ascontiguousarray(p), level=lvl, codecformat="J2K", numthreads=4))
            for p in planes
        ]
        nb = sum(len(f) for f in enc_frames) + 4 + 4 * len(enc_frames)
        if tau <= 0.0:
            return nb, arr
        dec = np.stack([imagecodecs.jpeg2k_decode(f, numthreads=4) for f in enc_frames]).reshape(arr.shape)
        return nb, dec
    except Exception:
        return None


def run_png_lossless(arr: np.ndarray) -> int | None:
    if arr.dtype not in (np.uint8, np.uint16) or arr.ndim not in (2, 3):
        return None
    planes = arr if arr.ndim == 3 else arr[np.newaxis]
    if planes.shape[0] > 256:
        return None
    try:
        return sum(len(imagecodecs.png_encode(np.ascontiguousarray(p), level=9)) for p in planes) + 4 * len(planes)
    except Exception:
        return None


# High-dimensional per-pixel vector datasets (`N_px >= 16,384`, `D >= 103`) ->
# `(vector_axis, rq_stages, pq_subspaces, is_tessera)`
VQ_VECTOR_DATASETS: dict[str, tuple[int, tuple[int, ...], tuple[int, ...], bool]] = {
    "tessera_embeddings_4d": (3, (1, 2, 4, 8, 12, 16), (2, 4, 8, 16, 32, 64), True),
    "tessera_v2_matryoshka_4d": (1, (1, 2, 4, 8, 12), (2, 4, 8, 16, 32, 64), True),
    "tessera_v2_matryoshka_int8_4d": (1, (1, 2, 4, 8, 12), (2, 4, 8, 16, 32, 64), True),
    "aviris_cuprite_3d": (2, (1, 2, 4, 8, 12), (2, 4, 8, 16, 28, 56), False),
    "hsi_indian_pines_3d": (0, (1, 2, 4, 8, 12), (2, 4, 8, 10, 20, 40), False),
    "hsi_paviau_3d": (0, (1, 2, 4, 8, 14), (2, 4, 8, 13, 26, 52), False),
    "hsi_salinas_3d": (0, (1, 2, 4, 8, 14), (2, 4, 6, 12, 17, 34), False),
}


def _prepare_vq_vectors(
    arr: np.ndarray,
    vec_axis: int,
    nodata,
    sigma_bcast: np.ndarray | None,
) -> tuple[np.ndarray, tuple[int, ...], np.ndarray, np.ndarray, np.ndarray]:
    moved = np.moveaxis(arr, vec_axis, -1)
    sp_shape = moved.shape[:-1]
    d = moved.shape[-1]
    flat = moved.reshape(-1, d)
    if nodata == "nan":
        valid_px = np.all(np.isfinite(flat), axis=1)
    elif nodata is not None:
        valid_px = np.all(flat != nodata, axis=1)
    else:
        valid_px = (
            np.all(np.isfinite(flat), axis=1)
            if arr.dtype.kind == "f"
            else np.ones(flat.shape[0], dtype=bool)
        )
    x_val = np.ascontiguousarray(flat[valid_px], dtype=np.float32)
    ch_scale = np.ones(d, dtype=np.float32)
    if sigma_bcast is not None and x_val.shape[0] > 0:
        sig_moved = np.moveaxis(sigma_bcast, vec_axis, -1).reshape(-1, d)[valid_px]
        med_c = np.nanmedian(np.where(sig_moved > 0, sig_moved, np.nan), axis=0)
        if np.all(np.isfinite(med_c)) and np.all(med_c > 0):
            ch_scale = (med_c / np.median(med_c)).astype(np.float32)
    return flat, sp_shape, valid_px, x_val, ch_scale


def run_faiss_vq_curves(
    arr: np.ndarray,
    vec_axis: int,
    rq_stages: tuple[int, ...],
    pq_subspaces: tuple[int, ...],
    nodata,
    is_mult: bool,
    sigma_bcast: np.ndarray | None,
    bpe_denom: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Self-contained per-chunk Vector Quantization using Meta AI's `faiss` library
    (Douze et al., 2025): `faiss.ResidualQuantizer` (Babenko & Lempitsky, CVPR 2014) and
    `faiss.ProductQuantizer` (Jégou, Douze & Schmid, IEEE TPAMI 2011), storing trained
    codebooks + uint8 index streams inside each Zstd-3-compressed chunk."""
    flat, sp_shape, valid_px, x_val, ch_scale = _prepare_vq_vectors(
        arr, vec_axis, nodata, sigma_bcast
    )
    n_val, d = x_val.shape
    if n_val < 256:
        return [], []

    x_norm = np.ascontiguousarray(x_val / ch_scale[None, :], dtype=np.float32)
    rng_sub = np.random.default_rng(20261221)
    x_train = np.ascontiguousarray(
        x_norm[rng_sub.choice(n_val, size=min(n_val, 16384), replace=False)],
        dtype=np.float32,
    )
    cctx = zstd.ZstdCompressor(level=3, write_checksum=False)
    mask_bytes = cctx.compress(np.packbits(~valid_px).tobytes()) if not np.all(valid_px) else b""
    moved_shape = (*sp_shape, d)

    def _pack_subbyte_codes(arr_u8: np.ndarray, nbits: int) -> bytes:
        flat_c = arr_u8.ravel()
        if nbits >= 8:
            return flat_c.tobytes()
        if nbits == 4:
            if flat_c.size % 2 == 1:
                flat_c = np.append(flat_c, np.uint8(0))
            return ((flat_c[0::2] & 0x0F) | ((flat_c[1::2] & 0x0F) << 4)).astype(np.uint8).tobytes()
        if nbits == 2:
            rem_n = (-flat_c.size) % 4
            if rem_n:
                flat_c = np.pad(flat_c, (0, rem_n))
            return (
                (flat_c[0::4] & 0x03)
                | ((flat_c[1::4] & 0x03) << 2)
                | ((flat_c[2::4] & 0x03) << 4)
                | ((flat_c[3::4] & 0x03) << 6)
            ).astype(np.uint8).tobytes()
        # General bit-packed stream for nbits in {1, 3, 5, 6, 7}
        n_bits_tot = flat_c.size * nbits
        n_bytes = (n_bits_tot + 7) // 8
        bits = np.unpackbits(flat_c[:, None], axis=1, bitorder="little")[:, :nbits].ravel()
        return np.packbits(bits, bitorder="little")[:n_bytes].tobytes()

    def _eval_recon(
        rec_norm: np.ndarray,
        cb_f32: np.ndarray,
        codes_bytes_raw: bytes,
    ) -> tuple[int, float, float, float | None, float | None]:
        # Store float16-quantized codebooks + channel scales + code planes compressed in-chunk with Zstd-3
        payload = (
            cb_f32.astype(np.float16).tobytes()
            + ch_scale.astype(np.float16).tobytes()
            + codes_bytes_raw
        )
        tot_bytes = 16 + len(mask_bytes) + len(cctx.compress(payload))
        ch_q = ch_scale.astype(np.float16).astype(np.float32)
        rec_phys = rec_norm * ch_q[None, :]
        rec_flat = flat.copy()
        if arr.dtype.kind in ("i", "u"):
            info = np.iinfo(arr.dtype)
            rec_flat[valid_px] = np.clip(np.rint(rec_phys), info.min, info.max).astype(arr.dtype)
        else:
            rec_flat[valid_px] = rec_phys.astype(arr.dtype)
        rec_arr = np.moveaxis(rec_flat.reshape(moved_shape), -1, vec_axis)
        rm, mx, zm, zmx = compute_empirical_distortion(arr, rec_arr, nodata, is_mult, sigma_bcast)
        return tot_bytes, rm, mx, zm, zmx

    def _eval_patch_vq(patch_hw: int, nbits: int) -> tuple[int, float, float, float | None, float | None] | None:
        if len(sp_shape) < 2:
            return None
        lead_sh = sp_shape[:-2]
        hh, ww = sp_shape[-2], sp_shape[-1]
        lead_n = int(np.prod(lead_sh)) if lead_sh else 1
        grid_x = np.zeros((*sp_shape, d), dtype=np.float32)
        grid_v = valid_px.reshape(sp_shape)
        grid_x[grid_v] = x_norm
        grid_x = grid_x.reshape(lead_n, hh, ww, d)
        grid_v = grid_v.reshape(lead_n, hh, ww)
        bh = (hh + patch_hw - 1) // patch_hw
        bw = (ww + patch_hw - 1) // patch_hw
        blk_vecs = []
        blk_coords = []
        for li in range(lead_n):
            for br in range(bh):
                r0, r1 = br * patch_hw, min(hh, (br + 1) * patch_hw)
                for bc in range(bw):
                    c0, c1 = bc * patch_hw, min(ww, (bc + 1) * patch_hw)
                    vm = grid_v[li, r0:r1, c0:c1]
                    if np.any(vm):
                        blk_vecs.append(grid_x[li, r0:r1, c0:c1][vm].mean(axis=0))
                        blk_coords.append((li, r0, r1, c0, c1))
        if len(blk_vecs) < (1 << nbits):
            return None
        xb = np.ascontiguousarray(np.stack(blk_vecs, axis=0), dtype=np.float32)
        xt_b = xb if xb.shape[0] <= 16384 else np.ascontiguousarray(
            xb[rng_sub.choice(xb.shape[0], size=16384, replace=False)], dtype=np.float32
        )
        pq_b = faiss.ProductQuantizer(d, 1, nbits)
        pq_b.train(xt_b)
        cb_q = faiss.vector_to_array(pq_b.centroids).reshape(1 << nbits, d).astype(np.float16)
        cb_f = cb_q.astype(np.float32)
        # Exact nearest-centroid assignment against quantized float16 centroids
        dists = np.sum((xb[:, None, :] - cb_f[None, :, :]) ** 2, axis=-1)
        idx_b = np.argmin(dists, axis=1).astype(np.uint8)
        idx_grid = np.zeros((lead_n, bh, bw), dtype=np.uint8)
        rec_grid = np.zeros((lead_n, hh, ww, d), dtype=np.float32)
        for bi, (li, r0, r1, c0, c1) in enumerate(blk_coords):
            code = idx_b[bi]
            idx_grid[li, br if False else (r0 // patch_hw), c0 // patch_hw] = code
            rec_grid[li, r0:r1, c0:c1] = cb_f[code]
        rec_norm = rec_grid.reshape(-1, d)[valid_px]
        codes_raw = _pack_subbyte_codes(idx_grid, nbits)
        return _eval_recon(rec_norm, cb_q, codes_raw)

    def _pareto_monotone(pts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        pts_s = sorted(pts, key=lambda p: float(p["bpe"]), reverse=True)
        out_p: list[dict[str, Any]] = []
        for p in pts_s:
            if not out_p or float(p["rmse"]) >= float(out_p[-1]["rmse"]) * 0.998:
                out_p.append(p)
        return out_p

    # 1. FAISS ResidualQuantizer (train once at max(rq_stages) with beam encoding, slice prefixes + sub-byte VQ down near 0 b/el!)
    rq_pts: list[dict[str, Any]] = []
    max_rq = max(rq_stages)
    rq = faiss.ResidualQuantizer(d, max_rq, 8)
    rq.max_beam_size = 4
    rq.train(x_train)
    rq_codes_all = rq.compute_codes(x_norm)
    rq_cb_f16 = faiss.vector_to_array(rq.codebooks).reshape(max_rq, 256, d).astype(np.float16)
    rq_cb_f32 = rq_cb_f16.astype(np.float32)
    for m_st in sorted(rq_stages, reverse=True):
        codes_m = np.ascontiguousarray(rq_codes_all[:, :m_st])
        rec_m = np.zeros((n_val, d), dtype=np.float32)
        for s_i in range(m_st):
            rec_m += rq_cb_f32[s_i][codes_m[:, s_i]]
        full_codes = np.zeros((flat.shape[0], m_st), dtype=np.uint8)
        full_codes[valid_px] = codes_m
        plane_bytes = np.moveaxis(full_codes.reshape((*sp_shape, m_st)), -1, 0).tobytes()
        tb, rm, mx, zm, zmx = _eval_recon(rec_m, rq_cb_f16[:m_st], plane_bytes)
        rq_pts.append({
            "stages": m_st,
            "bytes": int(tb),
            "bpe": (tb * 8.0) / bpe_denom,
            "rmse": rm,
            "max_err": mx,
            "z_rmse": zm,
            "z_max_err": zmx,
        })
    for nb_low in (6, 4, 2):
        if n_val < (1 << nb_low):
            continue
        rq_low = faiss.ProductQuantizer(d, 1, nb_low)
        rq_low.train(x_train)
        cb_low = faiss.vector_to_array(rq_low.centroids).reshape(1 << nb_low, d).astype(np.float16)
        cb_low_f = cb_low.astype(np.float32)
        dists_l = np.sum((x_norm[:, None, :] - cb_low_f[None, :, :]) ** 2, axis=-1)
        idx_l = np.argmin(dists_l, axis=1).astype(np.uint8)
        full_l = np.zeros(flat.shape[0], dtype=np.uint8)
        full_l[valid_px] = idx_l
        tb, rm, mx, zm, zmx = _eval_recon(cb_low_f[idx_l], cb_low, _pack_subbyte_codes(full_l, nb_low))
        rq_pts.append({
            "stages": f"1x{nb_low}b",
            "bytes": int(tb),
            "bpe": (tb * 8.0) / bpe_denom,
            "rmse": rm,
            "max_err": mx,
            "z_rmse": zm,
            "z_max_err": zmx,
        })
    for phw, nb_p in ((2, 4), (4, 3)):
        pr = _eval_patch_vq(phw, nb_p)
        if pr is not None:
            tb, rm, mx, zm, zmx = pr
            rq_pts.append({
                "stages": f"patch{phw}x{phw}_{nb_p}b",
                "bytes": int(tb),
                "bpe": (tb * 8.0) / bpe_denom,
                "rmse": rm,
                "max_err": mx,
                "z_rmse": zm,
                "z_max_err": zmx,
            })

    # 2. FAISS ProductQuantizer across subspace counts M (extending down to M=1 sub-byte & spatial patch VQ near 0 b/el!)
    pq_pts: list[dict[str, Any]] = []
    for m_sub in sorted(pq_subspaces, reverse=True):
        rem = d % m_sub
        d_pad = d if rem == 0 else d + (m_sub - rem)
        if d_pad == d:
            xt_p, xv_p = x_train, x_norm
        else:
            xt_p = np.ascontiguousarray(np.pad(x_train, ((0, 0), (0, d_pad - d))), dtype=np.float32)
            xv_p = np.ascontiguousarray(np.pad(x_norm, ((0, 0), (0, d_pad - d))), dtype=np.float32)
        pq = faiss.ProductQuantizer(d_pad, m_sub, 8)
        pq.train(xt_p)
        codes_p = pq.compute_codes(xv_p)
        cb_p_f16 = faiss.vector_to_array(pq.centroids).astype(np.float16)
        faiss.copy_array_to_vector(cb_p_f16.astype(np.float32).ravel(), pq.centroids)
        rec_p = pq.decode(codes_p)[:, :d]
        full_p = np.zeros((flat.shape[0], m_sub), dtype=np.uint8)
        full_p[valid_px] = codes_p
        plane_p = np.moveaxis(full_p.reshape((*sp_shape, m_sub)), -1, 0).tobytes()
        tb, rm, mx, zm, zmx = _eval_recon(rec_p, cb_p_f16, plane_p)
        pq_pts.append({
            "subspaces": m_sub,
            "bytes": int(tb),
            "bpe": (tb * 8.0) / bpe_denom,
            "rmse": rm,
            "max_err": mx,
            "z_rmse": zm,
            "z_max_err": zmx,
        })
    for nb_m1 in (8, 6, 4, 2):
        if n_val < (1 << nb_m1):
            continue
        pq1 = faiss.ProductQuantizer(d, 1, nb_m1)
        pq1.train(x_train)
        cb1_f16 = faiss.vector_to_array(pq1.centroids).reshape(1 << nb_m1, d).astype(np.float16)
        cb1_f = cb1_f16.astype(np.float32)
        dists_1 = np.sum((x_norm[:, None, :] - cb1_f[None, :, :]) ** 2, axis=-1)
        idx_1 = np.argmin(dists_1, axis=1).astype(np.uint8)
        full_1 = np.zeros(flat.shape[0], dtype=np.uint8)
        full_1[valid_px] = idx_1
        tb, rm, mx, zm, zmx = _eval_recon(cb1_f[idx_1], cb1_f16, _pack_subbyte_codes(full_1, nb_m1))
        pq_pts.append({
            "subspaces": f"1x{nb_m1}b",
            "bytes": int(tb),
            "bpe": (tb * 8.0) / bpe_denom,
            "rmse": rm,
            "max_err": mx,
            "z_rmse": zm,
            "z_max_err": zmx,
        })
    for phw, nb_p in ((2, 4), (4, 3)):
        pr = _eval_patch_vq(phw, nb_p)
        if pr is not None:
            tb, rm, mx, zm, zmx = pr
            pq_pts.append({
                "subspaces": f"patch{phw}x{phw}_{nb_p}b",
                "bytes": int(tb),
                "bpe": (tb * 8.0) / bpe_denom,
                "rmse": rm,
                "max_err": mx,
                "z_rmse": zm,
                "z_max_err": zmx,
            })

    return _pareto_monotone(rq_pts), _pareto_monotone(pq_pts)


def run_tessera_vq_official(
    arr: np.ndarray,
    vec_axis: int,
    nodata,
    is_mult: bool,
    sigma_bcast: np.ndarray | None,
    bpe_denom: int,
) -> list[dict[str, Any]]:
    """Upstream `sk818/tessera-vq` + `sk818/blockwise-kmeans` (Keshav, 2026) two-stage
    and stage-1 coarse RVQ (`uint8`-quantized codebooks + compressed archive) extended
    across tile sizes `p in (32, 64, 128)`, full-chunk codebook sharing, stage-1-only
    preview (`k1 in (20, 4)`), and spatial `2x2`/`4x4` patch pooling down near `0` b/el."""
    bkm_dir = ROOT / "tmp" / "blockwise_kmeans" / "src"
    tvq_cb = ROOT / "tmp" / "tessera_vq" / "tessera_vq" / "codebook_codec.py"
    if not bkm_dir.is_dir() or not tvq_cb.is_file():
        return []
    if str(bkm_dir) not in sys.path:
        sys.path.insert(0, str(bkm_dir))
    from blockwise_kmeans import assign_blocked, kmeans_fit  # type: ignore

    spec = importlib.util.spec_from_file_location("tvq_cb", str(tvq_cb))
    assert spec is not None and spec.loader is not None
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)

    # Orient array to `[T, H, W, D]`
    moved = np.moveaxis(arr, vec_axis, -1)
    assert moved.ndim == 4, moved.shape
    t_len, h_len, w_len, d = moved.shape
    ch_scale = np.ones(d, dtype=np.float32)
    if sigma_bcast is not None:
        sm = np.moveaxis(sigma_bcast, vec_axis, -1).reshape(-1, d)
        med_c = np.nanmedian(np.where(sm > 0, sm, np.nan), axis=0)
        if np.all(np.isfinite(med_c)) and np.all(med_c > 0):
            ch_scale = (med_c / np.median(med_c)).astype(np.float32)

    pts: list[dict[str, Any]] = []
    seen_p: set[tuple[int, int]] = set()
    for p_req in (32, 64, 128):
        ph, pw = min(p_req, h_len), min(p_req, w_len)
        if (ph, pw) in seen_p:
            continue
        seen_p.add((ph, pw))
        tot_b = 0
        rec_4d = moved.copy()
        for t in range(t_len):
            for r0 in range(0, h_len, ph):
                for c0 in range(0, w_len, pw):
                    tile = moved[t, r0 : r0 + ph, c0 : c0 + pw]
                    th, tw, _ = tile.shape
                    if nodata == "nan":
                        vmask = np.all(np.isfinite(tile), axis=-1)
                    elif nodata is not None:
                        vmask = np.all(tile != nodata, axis=-1)
                    else:
                        vmask = np.ones((th, tw), dtype=bool)
                    if not np.any(vmask):
                        continue
                    xv = tile[vmask].astype(np.float32) / ch_scale[None, :]
                    cb1 = kmeans_fit(xv, min(20, xv.shape[0]), seed=42, n_iter=25)
                    i1_v = assign_blocked(xv, cb1)
                    res_v = (xv - cb1[i1_v]).astype(np.float32)
                    cb2 = kmeans_fit(res_v, min(256, xv.shape[0]), seed=43, n_iter=25)
                    i2_v = assign_blocked(res_v, cb2)

                    idx1 = np.zeros((th, tw), dtype=np.uint8)
                    idx2 = np.zeros((th, tw), dtype=np.uint8)
                    idx1[vmask] = i1_v.astype(np.uint8)
                    idx2[vmask] = i2_v.astype(np.uint8)
                    q1, lo1, hi1 = cc.quantize_codebook_uint8(cb1[None])
                    q2, lo2, hi2 = cc.quantize_codebook_uint8(cb2[None])
                    cb1_r = cc.dequantize_codebook_uint8(q1, lo1, hi1)[0]
                    cb2_r = cc.dequantize_codebook_uint8(q2, lo2, hi2)[0]
                    rt = ((cb1_r[idx1] + cb2_r[idx2]) * ch_scale[None, None, :]).astype(np.float32)
                    if arr.dtype.kind in ("i", "u"):
                        info = np.iinfo(arr.dtype)
                        rt_cast = np.clip(np.rint(rt), info.min, info.max).astype(arr.dtype)
                    else:
                        rt_cast = rt.astype(arr.dtype)
                    out_tile = tile.copy()
                    out_tile[vmask] = rt_cast[vmask]
                    rec_4d[t, r0 : r0 + ph, c0 : c0 + pw] = out_tile

                    buf = io.BytesIO()
                    kw: dict[str, Any] = {
                        "c1": q1, "l1": lo1, "h1": hi1, "i1": idx1,
                        "c2": q2, "l2": lo2, "h2": hi2, "i2": idx2,
                    }
                    if not np.all(vmask):
                        kw["vm"] = np.packbits(vmask.ravel())
                    np.savez_compressed(buf, **kw)
                    tot_b += len(buf.getvalue())
        rec_orig_ax = np.moveaxis(rec_4d, -1, vec_axis)
        rm, mx, zm, zmx = compute_empirical_distortion(arr, rec_orig_ax, nodata, is_mult, sigma_bcast)
        pts.append({
            "tile_p": p_req,
            "bytes": int(tot_b),
            "bpe": (tot_b * 8.0) / bpe_denom,
            "rmse": rm,
            "max_err": mx,
            "z_rmse": zm,
            "z_max_err": zmx,
        })

    # Chunk-pooled 2-stage & coarse Stage-1-only (`k1 in (20, 4)`) + spatial patch-pooled `Tessera-VQ`
    if nodata == "nan":
        vm_all = np.all(np.isfinite(moved), axis=-1)
    elif nodata is not None:
        vm_all = np.all(moved != nodata, axis=-1)
    else:
        vm_all = np.ones((t_len, h_len, w_len), dtype=bool)
    if np.any(vm_all):
        cctx = zstd.ZstdCompressor(level=3, write_checksum=False)
        mask_b = cctx.compress(np.packbits(~vm_all.ravel()).tobytes()) if not np.all(vm_all) else b""
        xv_all = moved[vm_all].astype(np.float32) / ch_scale[None, :]

        # (a) Shared-codebook 2-stage across all `T` frames in the chunk
        if t_len > 1 and xv_all.shape[0] >= 256:
            cb1_c = kmeans_fit(xv_all, min(20, xv_all.shape[0]), seed=42, n_iter=25)
            i1_c = assign_blocked(xv_all, cb1_c)
            res_c = (xv_all - cb1_c[i1_c]).astype(np.float32)
            cb2_c = kmeans_fit(res_c, min(256, xv_all.shape[0]), seed=43, n_iter=25)
            i2_c = assign_blocked(res_c, cb2_c)
            q1, lo1, hi1 = cc.quantize_codebook_uint8(cb1_c[None])
            q2, lo2, hi2 = cc.quantize_codebook_uint8(cb2_c[None])
            cb1_r = cc.dequantize_codebook_uint8(q1, lo1, hi1)[0]
            cb2_r = cc.dequantize_codebook_uint8(q2, lo2, hi2)[0]
            idx1_g = np.zeros((t_len, h_len, w_len), dtype=np.uint8)
            idx2_g = np.zeros((t_len, h_len, w_len), dtype=np.uint8)
            idx1_g[vm_all] = i1_c.astype(np.uint8)
            idx2_g[vm_all] = i2_c.astype(np.uint8)
            rec_c = moved.copy()
            rt_c = ((cb1_r[i1_c] + cb2_r[i2_c]) * ch_scale[None, :]).astype(np.float32)
            if arr.dtype.kind in ("i", "u"):
                info = np.iinfo(arr.dtype)
                rec_c[vm_all] = np.clip(np.rint(rt_c), info.min, info.max).astype(arr.dtype)
            else:
                rec_c[vm_all] = rt_c.astype(arr.dtype)
            raw_p = q1.tobytes() + lo1.astype(np.float16).tobytes() + hi1.astype(np.float16).tobytes() + q2.tobytes() + lo2.astype(np.float16).tobytes() + hi2.astype(np.float16).tobytes() + idx1_g.tobytes() + idx2_g.tobytes()
            tb_c = 16 + len(mask_b) + len(cctx.compress(raw_p))
            rm, mx, zm, zmx = compute_empirical_distortion(arr, np.moveaxis(rec_c, -1, vec_axis), nodata, is_mult, sigma_bcast)
            pts.append({"tile_p": "chunk_2stage", "bytes": int(tb_c), "bpe": (tb_c * 8.0) / bpe_denom, "rmse": rm, "max_err": mx, "z_rmse": zm, "z_max_err": zmx})

        # (b) Stage-1-only (`k1 in (20, 4)`)
        for k1_only in (20, 4):
            if xv_all.shape[0] < k1_only:
                continue
            cb1_s = kmeans_fit(xv_all, k1_only, seed=42, n_iter=25)
            q1, lo1, hi1 = cc.quantize_codebook_uint8(cb1_s[None])
            cb1_r = cc.dequantize_codebook_uint8(q1, lo1, hi1)[0]
            i1_s = assign_blocked(xv_all, cb1_r)
            idx1_g = np.zeros((t_len, h_len, w_len), dtype=np.uint8)
            idx1_g[vm_all] = i1_s.astype(np.uint8)
            rec_s = moved.copy()
            rt_s = (cb1_r[i1_s] * ch_scale[None, :]).astype(np.float32)
            if arr.dtype.kind in ("i", "u"):
                info = np.iinfo(arr.dtype)
                rec_s[vm_all] = np.clip(np.rint(rt_s), info.min, info.max).astype(arr.dtype)
            else:
                rec_s[vm_all] = rt_s.astype(arr.dtype)
            if k1_only <= 4:
                fc = idx1_g.ravel()
                rem_n = (-fc.size) % 4
                if rem_n:
                    fc = np.pad(fc, (0, rem_n))
                idx_bytes = ((fc[0::4] & 3) | ((fc[1::4] & 3) << 2) | ((fc[2::4] & 3) << 4) | ((fc[3::4] & 3) << 6)).astype(np.uint8).tobytes()
            else:
                idx_bytes = idx1_g.tobytes()
            raw_p = q1.tobytes() + lo1.astype(np.float16).tobytes() + hi1.astype(np.float16).tobytes() + idx_bytes
            tb_s = 16 + len(mask_b) + len(cctx.compress(raw_p))
            rm, mx, zm, zmx = compute_empirical_distortion(arr, np.moveaxis(rec_s, -1, vec_axis), nodata, is_mult, sigma_bcast)
            pts.append({"tile_p": f"stage1_k{k1_only}", "bytes": int(tb_s), "bpe": (tb_s * 8.0) / bpe_denom, "rmse": rm, "max_err": mx, "z_rmse": zm, "z_max_err": zmx})

        # (c) Spatial patch-pooled Stage-1 `Tessera-VQ` (`2x2 k=16` and `4x4 k=8`)
        for phw, kp in ((2, 16), (4, 8)):
            bh, bw = (h_len + phw - 1) // phw, (w_len + phw - 1) // phw
            bvecs = []
            bcoords = []
            for ti in range(t_len):
                for br in range(bh):
                    r0, r1 = br * phw, min(h_len, (br + 1) * phw)
                    for bc in range(bw):
                        c0, c1 = bc * phw, min(w_len, (bc + 1) * phw)
                        vm = vm_all[ti, r0:r1, c0:c1]
                        if np.any(vm):
                            bvecs.append((moved[ti, r0:r1, c0:c1][vm].astype(np.float32) / ch_scale[None, :]).mean(axis=0))
                            bcoords.append((ti, r0, r1, c0, c1))
            if len(bvecs) >= kp:
                xb = np.ascontiguousarray(np.stack(bvecs, axis=0), dtype=np.float32)
                cbp = kmeans_fit(xb, kp, seed=42, n_iter=25)
                q1, lo1, hi1 = cc.quantize_codebook_uint8(cbp[None])
                cbp_r = cc.dequantize_codebook_uint8(q1, lo1, hi1)[0]
                ib = assign_blocked(xb, cbp_r).astype(np.uint8)
                igrid = np.zeros((t_len, bh, bw), dtype=np.uint8)
                rec_p = moved.copy()
                for bi, (ti, r0, r1, c0, c1) in enumerate(bcoords):
                    igrid[ti, r0 // phw, c0 // phw] = ib[bi]
                    rt_b = (cbp_r[ib[bi]] * ch_scale).astype(np.float32)
                    blk_out = rec_p[ti, r0:r1, c0:c1]
                    vm = vm_all[ti, r0:r1, c0:c1]
                    if arr.dtype.kind in ("i", "u"):
                        info = np.iinfo(arr.dtype)
                        blk_out[vm] = np.clip(np.rint(rt_b), info.min, info.max).astype(arr.dtype)
                    else:
                        blk_out[vm] = rt_b.astype(arr.dtype)
                fc = igrid.ravel()
                if kp <= 16:
                    if fc.size % 2 == 1:
                        fc = np.append(fc, np.uint8(0))
                    ibytes = ((fc[0::2] & 0x0F) | ((fc[1::2] & 0x0F) << 4)).astype(np.uint8).tobytes()
                else:
                    ibytes = fc.tobytes()
                raw_p = q1.tobytes() + lo1.astype(np.float16).tobytes() + hi1.astype(np.float16).tobytes() + ibytes
                tb_p = 16 + len(mask_b) + len(cctx.compress(raw_p))
                rm, mx, zm, zmx = compute_empirical_distortion(arr, np.moveaxis(rec_p, -1, vec_axis), nodata, is_mult, sigma_bcast)
                pts.append({"tile_p": f"patch{phw}x{phw}_k{kp}", "bytes": int(tb_p), "bpe": (tb_p * 8.0) / bpe_denom, "rmse": rm, "max_err": mx, "z_rmse": zm, "z_max_err": zmx})

    pts.sort(key=lambda p: float(p["bpe"]), reverse=True)
    out_tvq: list[dict[str, Any]] = []
    for p in pts:
        if not out_tvq or float(p["rmse"]) >= float(out_tvq[-1]["rmse"]) * 0.998:
            out_tvq.append(p)
    return out_tvq

DEV_DIR = ROOT / "tmp" / "sample_data"
RUST_RD_JSON = ROOT / "tmp" / "lpcodec_appendix_rd_rust.json"
TOL_JSON = ROOT / "docs" / "experiments" / "corpus_tolerance_results.json"
OUT_JSON = ROOT / "docs" / "experiments" / "corpus_appendix_rd.json"


def compute_empirical_distortion(
    orig: np.ndarray,
    rec: np.ndarray,
    nodata,
    is_mult: bool,
    sigma_bcast: np.ndarray | None = None,
) -> tuple[float, float, float | None, float | None]:
    if orig.dtype.kind == "c":
        orig_r = orig.view(np.float32 if orig.dtype == np.complex64 else np.float64).reshape((*orig.shape, 2))
        rec_r = rec.view(np.float32 if rec.dtype == np.complex64 else np.float64).reshape((*rec.shape, 2))
        return compute_empirical_distortion(orig_r, rec_r, nodata, is_mult, sigma_bcast)

    if nodata == "nan":
        valid = (~np.isnan(orig)) & (~np.isnan(rec)) & np.isfinite(orig) & np.isfinite(rec)
    elif nodata is not None:
        if orig.dtype.kind == "f":
            valid = (orig != nodata) & (rec != nodata) & np.isfinite(orig) & np.isfinite(rec)
        else:
            valid = (orig != nodata) & (rec != nodata)
    else:
        valid = np.isfinite(orig) & np.isfinite(rec) if orig.dtype.kind == "f" else np.ones(orig.shape, dtype=bool)

    if not np.any(valid):
        z0 = 0.0 if sigma_bcast is not None else None
        return 0.0, 0.0, z0, z0
    v0 = orig[valid].astype(np.float64)
    v1 = rec[valid].astype(np.float64)
    if is_mult:
        nz = np.abs(v0) > 1e-30
        if np.any(nz):
            rel = np.abs(v1[nz] - v0[nz]) / np.abs(v0[nz])
            rmse = float(np.sqrt(np.mean(rel * rel)))
            max_err = float(np.max(rel))
        else:
            rmse, max_err = 0.0, 0.0
    else:
        diff = v1 - v0
        rmse = float(np.sqrt(np.mean(diff * diff)))
        max_err = float(np.max(np.abs(diff)))

    z_rmse: float | None = None
    z_max_err: float | None = None
    if sigma_bcast is not None:
        sv = sigma_bcast[valid]
        ok_s = np.isfinite(sv) & (sv > 0.0)
        if np.any(ok_s):
            zd = np.abs(v1[ok_s] - v0[ok_s]) / sv[ok_s]
            z_rmse = float(np.sqrt(np.mean(zd * zd)))
            z_max_err = float(np.max(zd))
        else:
            z_rmse, z_max_err = 0.0, 0.0
    return rmse, max_err, z_rmse, z_max_err


def main() -> None:
    numcodecs.blosc.set_nthreads(1)
    blosc_bit = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)

    manifest = {d["name"]: d for d in json.loads((DEV_DIR / "manifest.json").read_text(encoding="utf-8"))["datasets"]}
    rust_rd = json.loads(RUST_RD_JSON.read_text(encoding="utf-8"))
    tol_by_name = {
        d["name"]: d
        for d in json.loads(TOL_JSON.read_text(encoding="utf-8"))["datasets"]
    }

    only_names: set[str] | None = None
    if "--only" in sys.argv:
        oi = sys.argv.index("--only")
        only_names = {s.strip() for s in sys.argv[oi + 1].split(",") if s.strip()}
    existing_by_name: dict[str, dict[str, Any]] = {}
    if only_names and OUT_JSON.is_file():
        existing_by_name = {
            d["name"]: d for d in json.loads(OUT_JSON.read_text(encoding="utf-8")).get("datasets", [])
        }

    out_datasets: list[dict[str, Any]] = []
    for rds in rust_rd["datasets"]:
        name = rds["name"]
        if only_names and name not in only_names and name in existing_by_name:
            out_datasets.append(existing_by_name[name])
            continue
        meta = manifest[name]
        arr = np.load(DEV_DIR / meta["file"])
        is_complex = bool(rds["is_complex"])
        # For external codecs, represent complex `[..., 2]` as real-component trailing axis of float32/float64
        work_arr = (
            arr.view(np.float32 if arr.dtype == np.complex64 else np.float64).reshape((*arr.shape, 2))
            if is_complex
            else arr
        )
        nd = meta.get("nodata")
        if is_complex and nd == "nan":
            nd_work: Any = "nan"
        else:
            nd_work = nd
        logical_el = int(rds["logical_elements"])
        bpe_denom = max(logical_el, 1)
        is_mult = bool(rds["is_multiplicative"])
        taus: list[float] = list(rds["taus"])

        se_meta = meta.get("standard_error") or {}
        sig_file = se_meta.get("sigma_file")
        sigma_bcast: np.ndarray | None = None
        if sig_file and (DEV_DIR / sig_file).is_file():
            raw_sig = np.load(DEV_DIR / sig_file).astype(np.float64)
            if is_complex:
                raw_sig = raw_sig[..., np.newaxis]
            sigma_bcast = np.broadcast_to(raw_sig, work_arr.shape)

        ll_map: dict[str, Any] = {k: v for k, v in rds["lossless"].items() if k != "lpcodec1"}

        # Blosc-BitShuffle-Zstd3
        bb = bytes(blosc_bit.encode(np.ascontiguousarray(work_arr)))
        ll_map["bshuf_zstd3"] = {"bytes": len(bb), "bpe": (len(bb) * 8.0) / bpe_denom}

        # OpenZL-Generic
        oz = run_openzl(work_arr, "generic")
        if oz is not None:
            ll_map["openzl"] = {"bytes": oz[0], "bpe": (oz[0] * 8.0) / bpe_denom}

        # GeoZL lossless
        gz = run_geozl_lossless(work_arr, "med>zigzag>transpose>entropy")
        if gz is not None:
            ll_map["geozl"] = {"bytes": gz[0], "bpe": (gz[0] * 8.0) / bpe_denom}

        # Pcodec-8 lossless
        if work_arr.dtype.itemsize in (2, 4, 8) and work_arr.dtype.kind in ("i", "u", "f"):
            try:
                pb = bytes(
                    pcodec.standalone.simple_compress(
                        np.ascontiguousarray(work_arr).reshape(-1),
                        pcodec.ChunkConfig(compression_level=8),
                    )
                )
                ll_map["pco8"] = {"bytes": len(pb), "bpe": (len(pb) * 8.0) / bpe_denom}
            except Exception:
                pass

        # LERC lossless (2D/3D)
        lr0 = run_lerc(work_arr, 0.0, nd_work)
        if lr0 is not None:
            ll_map["lerc"] = {"bytes": lr0[0], "bpe": (lr0[0] * 8.0) / bpe_denom}

        # JPEG-LS lossless (2D/3D u8/u16)
        wj0 = work_arr.reshape(-1, work_arr.shape[-2], work_arr.shape[-1]) if work_arr.ndim == 4 else work_arr
        if wj0.ndim in (2, 3) and wj0.shape[0] <= 256:
            jr0 = run_jpegls(wj0, 0)
            if jr0 is not None:
                ll_map["jpegls"] = {"bytes": jr0[0], "bpe": (jr0[0] * 8.0) / bpe_denom}

        # JPEG 2000 lossless (OpenJPEG 5/3 reversible on 2D-4D u8/u16/i16)
        j2k0 = run_jpeg2k(work_arr, 0.0)
        if j2k0 is not None:
            ll_map["jpeg2k"] = {"bytes": j2k0[0], "bpe": (j2k0[0] * 8.0) / bpe_denom}

        # PNG lossless (2D/3D u8/u16 classification/segmentation & radiographs)
        png0 = run_png_lossless(work_arr)
        if png0 is not None:
            ll_map["png"] = {"bytes": png0, "bpe": (png0 * 8.0) / bpe_denom}

        # FLAC-8 lossless (domain-specific audio / bioacoustics / ocean hydrophone codec)
        if name in AUDIO_DATASETS_SR:
            fl_b = run_flac8(work_arr, AUDIO_DATASETS_SR[name])
            if fl_b is not None:
                ll_map["flac"] = {"bytes": fl_b, "bpe": (fl_b * 8.0) / bpe_denom}

        # ZFP reversible (1D-4D i32/i64/f32/f64)
        if work_arr.dtype in (np.int32, np.int64, np.float32, np.float64) and 1 <= work_arr.ndim <= 4:
            try:
                zfb = bytes(
                    imagecodecs.zfp_encode(
                        np.ascontiguousarray(work_arr),
                        mode=imagecodecs.ZFP.MODE.REVERSIBLE,
                        numthreads=1,
                    )
                )
                ll_map["zfp"] = {"bytes": len(zfb), "bpe": (len(zfb) * 8.0) / bpe_denom}
            except Exception:
                pass

        # Lossy Rate-RMSE curves across external codecs (additive RMSE, or relative RMSE on log-scale fields)
        ext_rd: dict[str, list[dict[str, Any]]] = {}
        ext_taus = taus
        if is_mult and taus:
            finite_pos = np.abs(work_arr[np.isfinite(work_arr) & (work_arr != 0)])
            ref_scale = float(np.percentile(finite_pos, 25)) if finite_pos.size > 0 else 1.0
            ext_taus = [ref_scale * rt for rt in taus]
        if ext_taus:
            for cid in ("geozl_linear", "quant_pco", "lerc", "sperr", "zfp", "jpegls", "jpeg2k"):
                pts: list[dict[str, Any]] = []
                seen_int_param: set[int] = set()
                for tau in ext_taus:
                    res = None
                    if cid == "geozl_linear":
                        if work_arr.dtype.kind in ("i", "u"):
                            ki = int(math.floor(tau))
                            if ki < 1 or ki in seen_int_param:
                                continue
                            seen_int_param.add(ki)
                        r = run_geozl_linear(work_arr, "med>zigzag>transpose>entropy", tau, nd_work)
                        if r is not None:
                            res = (r[0], r[1])
                    elif cid == "quant_pco":
                        if work_arr.dtype.kind in ("i", "u"):
                            ki = int(math.floor(tau))
                            if ki < 1 or ki in seen_int_param:
                                continue
                            seen_int_param.add(ki)
                        r = run_quant_pco(work_arr, tau, nd_work)
                        if r is not None:
                            res = (r[0], r[1])
                    elif cid == "lerc":
                        if work_arr.dtype.kind in ("i", "u"):
                            ki = int(math.floor(tau))
                            if ki < 1 or ki in seen_int_param:
                                continue
                            seen_int_param.add(ki)
                        if work_arr.ndim in (2, 3):
                            r = run_lerc(work_arr, tau, nd_work)
                            if r is not None:
                                res = (r[0], r[1])
                        elif work_arr.ndim == 4:
                            w3 = work_arr.reshape(-1, work_arr.shape[-2], work_arr.shape[-1])
                            r = run_lerc(w3, tau, nd_work)
                            if r is not None:
                                res = (r[0], r[1].reshape(work_arr.shape))
                    elif cid == "sperr":
                        if (
                            work_arr.dtype in (np.float32, np.float64)
                            and work_arr.ndim in (2, 3)
                            and not np.isnan(work_arr).any()
                        ):
                            try:
                                sb = bytes(imagecodecs.sperr_encode(work_arr, level=tau, mode="pwe", numthreads=1))
                                sd = imagecodecs.sperr_decode(sb)
                                res = (len(sb), sd)
                            except Exception:
                                pass
                    elif cid == "zfp":
                        if (
                            work_arr.dtype in (np.float32, np.float64)
                            and 1 <= work_arr.ndim <= 4
                            and not np.isnan(work_arr).any()
                        ):
                            try:
                                zb = bytes(
                                    imagecodecs.zfp_encode(
                                        work_arr,
                                        mode=imagecodecs.ZFP.MODE.FIXED_ACCURACY,
                                        level=tau,
                                        numthreads=1,
                                    )
                                )
                                zd = imagecodecs.zfp_decode(zb, numthreads=1)
                                res = (len(zb), zd)
                            except Exception:
                                pass
                    elif cid == "jpegls":
                        wj = work_arr.reshape(-1, work_arr.shape[-2], work_arr.shape[-1]) if work_arr.ndim == 4 else work_arr
                        near = int(math.floor(tau))
                        if (
                            wj.dtype in (np.uint8, np.uint16)
                            and wj.ndim in (2, 3)
                            and wj.shape[0] <= 256
                            and nd_work is None
                            and near >= 1
                            and near not in seen_int_param
                        ):
                            seen_int_param.add(near)
                            r = run_jpegls(wj, near)
                            if r is not None:
                                res = (r[0], r[1].reshape(work_arr.shape))
                    elif cid == "jpeg2k":
                        if nd_work != "nan" and tau >= 1.0 and work_arr.dtype in (np.uint8, np.uint16, np.int16):
                            peak = 65535.0 if work_arr.dtype.itemsize == 2 else 255.0
                            psnr_i = max(1, min(999, int(round(20.0 * math.log10(peak / max(tau / math.sqrt(3.0), 1e-6))))))
                            if psnr_i not in seen_int_param:
                                seen_int_param.add(psnr_i)
                                r = run_jpeg2k(work_arr, tau)
                                if r is not None:
                                    res = r

                    if res is not None:
                        nb, rec_a = res
                        rmse_val, max_val, z_rmse_val, z_max_val = compute_empirical_distortion(
                            work_arr, rec_a, nd_work, is_mult, sigma_bcast
                        )
                        if rmse_val > 0.0:
                            pts.append({
                                "tau": tau,
                                "bytes": int(nb),
                                "bpe": (nb * 8.0) / bpe_denom,
                                "rmse": rmse_val,
                                "max_err": max_val,
                                "z_rmse": z_rmse_val,
                                "z_max_err": z_max_val,
                            })
                if pts:
                    ext_rd[cid] = pts

        # Citable off-the-shelf Vector Quantization (`FAISS ResidualQuantizer`, `FAISS ProductQuantizer`,
        # and `Tessera-VQ` on TESSERA cubes) + ultra-coarse LPCodecD points on high-D vector cubes
        lp_d_list = list(rds["lpcodecd_rd"])
        lp_du_list = list(rds.get("lpcodecd_undith_rd", []))
        lp_sm_list = list(rds["lpcodecd_sigmap_rd"])
        lp_smu_list = list(rds.get("lpcodecd_sigmap_undith_rd", []))
        if name in VQ_VECTOR_DATASETS and not is_complex:
            vec_ax, rq_stages, pq_subs, is_tess = VQ_VECTOR_DATASETS[name]
            rq_pts, pq_pts = run_faiss_vq_curves(
                work_arr, vec_ax, rq_stages, pq_subs, nd_work, is_mult, sigma_bcast, bpe_denom
            )
            if rq_pts:
                ext_rd["faiss_rq"] = rq_pts
            if pq_pts:
                ext_rd["faiss_pq"] = pq_pts
            if is_tess:
                tvq_pts = run_tessera_vq_official(
                    work_arr, vec_ax, nd_work, is_mult, sigma_bcast, bpe_denom
                )
                if tvq_pts:
                    ext_rd["tessera_vq"] = tvq_pts

            # Extend LPCodecD dithered & undithered (and sigma-map) into the sub-1-b/el VQ crossover zone (`2x`, `4x`, `8x` vq_emax)
            vq_e0 = float(rds["vq_crossover_max_error"])
            if vq_e0 > 0.0:
                nd_arg = "nan" if nd_work == "nan" else nd_work
                for mult_c in (2.0, 4.0, 8.0):
                    tau_c = vq_e0 * mult_c
                    if work_arr.dtype.kind in ("i", "u"):
                        tau_c = math.floor(tau_c)
                    if any(abs(tau_c - float(p["tau"])) <= 0.18 * max(abs(tau_c), abs(float(p["tau"])), 1e-300) for p in lp_d_list):
                        continue
                    eb_c = lpcodec.encode(
                        work_arr,
                        nodata=nd_arg,
                        tolerance=Tolerance.absolute(tau_c),
                        dither=42,
                        num_threads=0,
                    )
                    dec_c = lpcodec.decode(eb_c, num_threads=0)
                    rm_c, mx_c, zm_c, zmx_c = compute_empirical_distortion(
                        work_arr, dec_c, nd_work, is_mult, sigma_bcast
                    )
                    if rm_c > 0.0:
                        lp_d_list.append({
                            "tau": tau_c,
                            "bytes": len(eb_c),
                            "bpe": (len(eb_c) * 8.0) / bpe_denom,
                            "rmse": rm_c,
                            "max_err": mx_c,
                            "z_rmse": zm_c,
                            "z_max_err": zmx_c,
                        })

                    ebu_c = lpcodec.encode(
                        work_arr,
                        nodata=nd_arg,
                        tolerance=Tolerance.absolute(tau_c),
                        dither="none",
                        num_threads=0,
                    )
                    decu_c = lpcodec.decode(ebu_c, num_threads=0)
                    rmu_c, mxu_c, zmu_c, zmxu_c = compute_empirical_distortion(
                        work_arr, decu_c, nd_work, is_mult, sigma_bcast
                    )
                    if rmu_c > 0.0:
                        lp_du_list.append({
                            "tau": tau_c,
                            "bytes": len(ebu_c),
                            "bpe": (len(ebu_c) * 8.0) / bpe_denom,
                            "rmse": rmu_c,
                            "max_err": mxu_c,
                            "z_rmse": zmu_c,
                            "z_max_err": zmxu_c,
                        })
                lp_d_list.sort(key=lambda p: float(p["tau"]))
                lp_du_list.sort(key=lambda p: float(p["tau"]))
                if sig_file and (DEV_DIR / sig_file).is_file():
                    sig_arr = np.load(DEV_DIR / sig_file)
                    vq_m0 = float(se_meta.get("vq_crossover_sigma_mult") or 4.0)
                    for mult_c in (2.0, 4.0, 8.0):
                        mc = vq_m0 * mult_c
                        if any(abs(mc - float(p["sigma_mult"])) <= 0.18 * max(abs(mc), abs(float(p["sigma_mult"])), 1e-300) for p in lp_sm_list):
                            continue
                        eb_m = lpcodec.encode(
                            work_arr,
                            nodata=nd_arg,
                            noise_sigma_map=sig_arr,
                            step_over_sigma=2.0 * mc,
                            nan_sigma_policy="lossless",
                            dither=42,
                            num_threads=0,
                        )
                        dec_m = lpcodec.decode(eb_m, num_threads=0)
                        rm_m, mx_m, zm_m, zmx_m = compute_empirical_distortion(
                            work_arr, dec_m, nd_work, is_mult, sigma_bcast
                        )
                        if rm_m > 0.0:
                            lp_sm_list.append({
                                "sigma_mult": mc,
                                "bytes": len(eb_m),
                                "bpe": (len(eb_m) * 8.0) / bpe_denom,
                                "rmse": rm_m,
                                "max_err": mx_m,
                                "z_rmse": zm_m,
                                "z_max_err": zmx_m,
                            })

                        ebu_m = lpcodec.encode(
                            work_arr,
                            nodata=nd_arg,
                            noise_sigma_map=sig_arr,
                            step_over_sigma=2.0 * mc,
                            nan_sigma_policy="lossless",
                            dither="none",
                            num_threads=0,
                        )
                        decu_m = lpcodec.decode(ebu_m, num_threads=0)
                        rmu_m, mxu_m, zmu_m, zmxu_m = compute_empirical_distortion(
                            work_arr, decu_m, nd_work, is_mult, sigma_bcast
                        )
                        if rmu_m > 0.0:
                            lp_smu_list.append({
                                "sigma_mult": mc,
                                "bytes": len(ebu_m),
                                "bpe": (len(ebu_m) * 8.0) / bpe_denom,
                                "rmse": rmu_m,
                                "max_err": mxu_m,
                                "z_rmse": zmu_m,
                                "z_max_err": zmxu_m,
                            })
                    lp_sm_list.sort(key=lambda p: float(p["sigma_mult"]))
                    lp_smu_list.sort(key=lambda p: float(p["sigma_mult"]))

        # Prepend exact lossless (tau=0, rmse=0, max_err=0, z_rmse=0, z_max_err=0) point onto every applicable dual lossy+lossless RD curve!
        raw_rd: dict[str, list[dict[str, Any]]] = {
            "lpcodecd": lp_d_list,
            "lpcodecd_undith": lp_du_list,
            "lpcodecd_sigmap": lp_sm_list,
            "lpcodecd_sigmap_undith": lp_smu_list,
            **ext_rd,
        }
        ll_pairing = {
            "lpcodecd": "lpcodecd",
            "lpcodecd_undith": "lpcodecd",
            "lpcodecd_sigmap": "lpcodecd",
            "lpcodecd_sigmap_undith": "lpcodecd",
            "geozl_linear": "geozl",
            "quant_pco": "pco8",
            "lerc": "lerc",
            "zfp": "zfp",
            "jpegls": "jpegls",
            "jpeg2k": "jpeg2k",
        }
        rd_with_ll: dict[str, list[dict[str, Any]]] = {}
        for rkey, pts in raw_rd.items():
            if not pts:
                rd_with_ll[rkey] = []
                continue
            ll_key = ll_pairing.get(rkey)
            if ll_key and ll_key in ll_map:
                ll_entry = ll_map[ll_key]
                rd_with_ll[rkey] = [
                    {
                        "tau": 0.0,
                        "bytes": int(ll_entry["bytes"]),
                        "bpe": float(ll_entry["bpe"]),
                        "rmse": 0.0,
                        "max_err": 0.0,
                        "z_rmse": (0.0 if sigma_bcast is not None else None),
                        "z_max_err": (0.0 if sigma_bcast is not None else None),
                    },
                    *pts,
                ]
            else:
                rd_with_ll[rkey] = pts

        sigma_is_varying = False
        if sigma_bcast is not None:
            pos_s = sigma_bcast[np.isfinite(sigma_bcast) & (sigma_bcast > 0.0)]
            if pos_s.size > 0 and float(np.percentile(pos_s, 99)) > float(np.percentile(pos_s, 1)) * 1.001:
                sigma_is_varying = True

        tol_entry = tol_by_name.get(name, {})
        out_datasets.append({
            "name": name,
            "domain": meta["domain"],
            "group": meta.get("group", name),
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "axes": meta.get("axes", []),
            "nodata": nd,
            "is_complex": is_complex,
            "logical_elements": logical_el,
            "raw_bytes": int(rds["raw_bytes"]),
            "raw_bpe": float(rds["raw_bpe"]),
            "is_multiplicative": is_mult,
            "has_lossy": bool(rds["has_lossy"]),
            "sigma_scalar": float(rds["sigma_scalar"]),
            "sigma_is_varying": sigma_is_varying,
            "vq_crossover_max_error": float(rds["vq_crossover_max_error"]),
            "standard_error": meta.get("standard_error"),
            "source_name": meta.get("source_name", meta.get("source", "")),
            "license": meta.get("license_or_origin", meta.get("license", "")),
            "tolerance_tiers": {
                "lpcodecd_ratios": tol_entry.get("lpcodecd_ratios", []),
                "lpcodecd_undith_ratios": tol_entry.get("lpcodecd_undith_ratios", []),
                "vq_xovr_bits_per_el": tol_entry.get("vq_xovr_bits_per_el", 0.0),
                "vq_xovr_undith_bits_per_el": tol_entry.get("vq_xovr_undith_bits_per_el", 0.0),
            },
            "lossless": ll_map,
            "rd_curves": rd_with_ll,
        })
        print(f"  merged {name:32s} | LL codecs={len(ll_map)} | RD families={2 + len(ext_rd) if rds['lpcodecd_rd'] else 0}")

    tol_full = json.loads(TOL_JSON.read_text(encoding="utf-8"))
    out = {
        "host": rust_rd["host"],
        "num_datasets": len(out_datasets),
        "global_vol_lpcodecd_ratios": tol_full.get("global_vol_storage_lpcodecd_ratios", []),
        "global_vol_lpcodecd_undith_ratios": tol_full.get("global_vol_storage_lpcodecd_undith_ratios", []),
        "global_vol_lpcodec1_ratios": tol_full.get("global_vol_storage_lpcodec1_ratios", []),
        "datasets": out_datasets,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote complete 77-dataset multi-codec Rate-RMSE archive to {OUT_JSON}")


if __name__ == "__main__":
    main()
