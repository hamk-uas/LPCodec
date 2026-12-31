#!/usr/bin/env python3
"""Render visual lossy reconstruction & `2 x 2` chunk-boundary comparison across shared
average bits per element (`0.50`, `1.00`, `2.00`, `3.50` b/el out of `16.0` b/el) on
true-color aerial/satellite RGB imagery (`hsi_paviau_3d` 1.3 m urban RGB & `sentinel2_l2a_4d`
10 m satellite RGB).

Each `2H x 2W` scene is partitioned into a `2 x 2` grid of FOUR independent `[3, H, W]` chunks,
compressed and decompressed independently (just as in a chunked Zarr v3 store) with each codec's
control parameter binary-searched so all codecs match the target average bits/element across
the 4 chunks.

Outputs:
  - `paper/fig_visual_2x2_chunks.pdf`
  - `docs/images/visual_2x2_chunks.png`
  - `docs/experiments/visual_2x2_chunks.json`
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import geozl
import imagecodecs
import lpcodec
from lpcodec import Tolerance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEV_DIR = ROOT / "tmp" / "sample_data"
OUT_PDF = ROOT / "paper" / "fig_visual_2x2_chunks.pdf"
OUT_PNG = ROOT / "docs" / "images" / "visual_2x2_chunks.png"
OUT_JSON = ROOT / "docs" / "experiments" / "visual_2x2_chunks.json"


def load_pavia_2x2_rgb() -> tuple[np.ndarray, float, float]:
    """Extract `[3, 256, 256]` uint16 true-color RGB (`R=640nm, G=550nm, B=470nm`) from `hsi_paviau_3d`
    centered on buildings, red roofs, trees, cars, and smooth paved roads/shadows (`2 x 2` chunks of `128x128`)."""
    cube = np.load(DEV_DIR / "hsi_paviau_3d.npy")  # (103, 610, 340) uint16
    # Bands 56 (~640 nm Red), 31 (~550 nm Green), 10 (~470 nm Blue)
    y0, x0 = 180, 42
    rgb = np.ascontiguousarray(cube[[56, 31, 10], y0 : y0 + 256, x0 : x0 + 256])
    lo = float(np.percentile(rgb, 1.0))
    hi = float(np.percentile(rgb, 99.2))
    return rgb, lo, hi


def to_display_srgb(rgb_chw: np.ndarray, lo: float, hi: float) -> np.ndarray:
    hwc = np.moveaxis(rgb_chw.astype(np.float64), 0, -1)
    norm = np.clip((hwc - lo) / max(hi - lo, 1.0), 0.0, 1.0)
    # Mild 1/1.35 tone curve for natural daylight aerial contrast
    return np.power(norm, 1.0 / 1.35)


def encode_decode_2x2_chunks(
    rgb: np.ndarray,
    chunk_fn: Callable[[np.ndarray, int, int], tuple[bytes, np.ndarray]],
) -> tuple[int, np.ndarray]:
    """Split `[C, 2H, 2W]` into 4 independent `[C, H, W]` chunks, encode/decode each independently, and stitch."""
    c, h2, w2 = rgb.shape
    h, w = h2 // 2, w2 // 2
    out = np.empty_like(rgb)
    tot_bytes = 0
    for cy in range(2):
        for cx in range(2):
            sub = np.ascontiguousarray(rgb[:, cy * h : (cy + 1) * h, cx * w : (cx + 1) * w])
            enc_b, dec_sub = chunk_fn(sub, cy, cx)
            tot_bytes += len(enc_b)
            out[:, cy * h : (cy + 1) * h, cx * w : (cx + 1) * w] = dec_sub
    return tot_bytes, out


def search_param_for_target_bpe(
    rgb: np.ndarray,
    target_bpe: float,
    lo_p: float,
    hi_p: float,
    higher_param_means_lower_bpe: bool,
    eval_param: Callable[[float], tuple[int, np.ndarray]],
    iters: int = 22,
) -> tuple[float, float, np.ndarray]:
    n_el = rgb.size
    best_diff = 1e18
    best_res: tuple[float, float, np.ndarray] | None = None
    a, b = lo_p, hi_p
    for _ in range(iters):
        mid = 0.5 * (a + b)
        nb, rec = eval_param(mid)
        bpe = (nb * 8.0) / n_el
        diff = abs(bpe - target_bpe)
        if diff < best_diff:
            best_diff = diff
            best_res = (mid, bpe, rec)
        if higher_param_means_lower_bpe:
            if bpe > target_bpe:
                a = mid
            else:
                b = mid
        else:
            if bpe > target_bpe:
                b = mid
            else:
                a = mid
    assert best_res is not None
    return best_res


def main() -> None:
    rgb, disp_lo, disp_hi = load_pavia_2x2_rgb()
    c, h2, w2 = rgb.shape  # [3, 256, 256] -> four [3, 128, 128] chunks meeting at (128, 128)
    peak_val = float(rgb.max())
    targets_bpe = [0.70, 1.00, 2.00, 3.50]

    # Central 128x128 zoom straddling the 2x2 chunk intersection at (y=128, x=128) -> (64, 64) in zoom!
    zy0, zx0, zsz = 64, 64, 128

    def codec_lpcodecd(param: float):
        def one(sub: np.ndarray, cy: int, cx: int):
            # Independent deterministic chunk key derived from `(dataset_seed=42, chunk_coords=(cy, cx))`
            ck = lpcodec.derive_chunk_key(42, [cy, cx])
            eb = lpcodec.encode(
                sub,
                tolerance=Tolerance.absolute(param),
                dither=lpcodec.Dither.seeded(ck),
                num_threads=1,
            )
            return eb, lpcodec.decode(eb, num_threads=1)
        return encode_decode_2x2_chunks(rgb, one)

    def codec_lpcodecd_undith(param: float):
        def one(sub: np.ndarray, _cy: int, _cx: int):
            eb = lpcodec.encode(
                sub,
                tolerance=Tolerance.absolute(param),
                dither="none",
                num_threads=1,
            )
            return eb, lpcodec.decode(eb, num_threads=1)
        return encode_decode_2x2_chunks(rgb, one)

    # Orthonormal 3x3 luminance-aligned color basis + 8x8 DCT-II (5D `[c_yc, u, v, by, bx]` Zarr ArrayToArray pre/post transform)
    u_idx = np.arange(8)[:, None]
    x_idx = np.arange(8)[None, :]
    d8_mat = np.sqrt(np.where(u_idx == 0, 1.0 / 8.0, 2.0 / 8.0)) * np.cos(
        np.pi * (2 * x_idx + 1) * u_idx / 16.0
    )
    v0 = np.array([0.299, 0.587, 0.114], dtype=np.float64)
    v0 /= np.linalg.norm(v0)
    v1 = np.array([0.7, -0.5, -0.2], dtype=np.float64)
    v1 -= np.dot(v1, v0) * v0
    v1 /= np.linalg.norm(v1)
    v2 = np.cross(v0, v1)
    q_col = np.stack([v0, v1, v2], axis=0)

    uu, vv = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    freq_uv = np.sqrt(uu**2 + vv**2)
    # Analytical 1/f natural-image spectral envelope + human contrast-sensitivity weights along (c_yc, u, v)
    sig_luma = 16000.0 / ((1.0 + 1.5 * freq_uv) ** 1.35)
    sig_chroma = 3600.0 / ((1.0 + 1.6 * freq_uv) ** 1.45)
    sig_5d = np.stack([sig_luma, sig_chroma, sig_chroma], axis=0)[:, :, :, None, None]
    r2_uv = (uu**2 + vv**2) / 98.0
    p_5d = np.stack(
        [1.0 / (1.0 + 2.5 * r2_uv), 0.35 / (1.0 + 3.0 * r2_uv), 0.35 / (1.0 + 3.0 * r2_uv)],
        axis=0,
    )[:, :, :, None, None]

    def make_dct_err_map_5d(log10_lam: float) -> np.ndarray:
        lam = 10.0 ** log10_lam
        eff = lam / p_5d
        v = 0.5 * (-(sig_5d**2) + np.sqrt((sig_5d**4) + 4.0 * eff * (sig_5d**2)))
        return np.sqrt(3.0 * np.maximum(v, 1e-6)).astype(np.float64)

    def dct5d_fwd(sub_u16: np.ndarray) -> np.ndarray:
        yc = np.einsum("cd,dhw->chw", q_col, sub_u16.astype(np.float64))
        return np.einsum("uy,vx,cbykx->cuvbk", d8_mat, d8_mat, yc.reshape(3, 16, 8, 16, 8)).astype(np.float32)

    def dct5d_inv(cf_5d: np.ndarray) -> np.ndarray:
        bl = np.einsum("uy,vx,cuvbk->cbykx", d8_mat, d8_mat, cf_5d.astype(np.float64)).reshape(3, 128, 128)
        rgb_f = np.einsum("cd,chw->dhw", q_col, bl)
        return np.clip(np.rint(rgb_f), 0, 65535).astype(np.uint16)

    w_csf = 1.0 / np.sqrt(p_5d)
    srgb_scale = 8000.0

    def srgb_fwd_f64(u16: np.ndarray) -> np.ndarray:
        x = u16.astype(np.float64) / srgb_scale
        return (
            np.where(
                x <= 0.0031308,
                12.92 * x,
                1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055,
            )
            * srgb_scale
        )

    def srgb_inv_u16(y: np.ndarray) -> np.ndarray:
        v = np.maximum(y / srgb_scale, 0.0)
        x = np.where(v <= 0.0031308 * 12.92, v / 12.92, np.power((v + 0.055) / 1.055, 2.4))
        return np.clip(np.rint(x * srgb_scale), 0, 65535).astype(np.uint16)

    dct_diag_stats: list[dict[str, float]] = []

    def codec_dct5d_lpcodecd(log10_lam: float):
        emap = make_dct_err_map_5d(log10_lam)
        def one(sub: np.ndarray, cy: int, cx: int):
            cf = dct5d_fwd(sub)
            ck = lpcodec.derive_chunk_key(42, [cy, cx])
            eb = lpcodec.encode(cf, max_error_map=emap, dither=lpcodec.Dither.seeded(ck), num_threads=1)
            cf_hat = lpcodec.decode(eb, num_threads=1)
            return eb, dct5d_inv(cf_hat)
        return encode_decode_2x2_chunks(rgb, one)

    def codec_dct5d_undith(log10_tau: float):
        emap = (10.0**log10_tau) * w_csf
        def one(sub: np.ndarray, _cy: int, _cx: int):
            cf = dct5d_fwd(sub)
            eb = lpcodec.encode(cf, max_error_map=emap, dither="none", num_threads=1)
            cf_hat = lpcodec.decode(eb, num_threads=1)
            return eb, dct5d_inv(cf_hat)
        return encode_decode_2x2_chunks(rgb, one)

    def codec_geozl_linear(param: float):
        err_i = max(1, int(round(param)))
        def one(sub: np.ndarray, _cy: int, _cx: int):
            g = geozl.graph(sub, "med>zigzag>transpose>entropy", error=err_i)
            eb = geozl.compress(sub, graph=g)
            dec = geozl.decompress(eb, verify=False).view(sub.dtype).reshape(sub.shape).copy()
            return eb, dec
        return encode_decode_2x2_chunks(rgb, one)

    def codec_sperr(param: float):
        def one(sub: np.ndarray, _cy: int, _cx: int):
            fsub = sub.astype(np.float32)
            # SPERR mode='bpp' directly targets bits-per-element (`level = bpp`)!
            eb = bytes(imagecodecs.sperr_encode(fsub, level=param, mode="bpp", numthreads=1))
            dec = np.clip(np.rint(imagecodecs.sperr_decode(eb)), 0, 65535).astype(np.uint16)
            return eb, dec
        return encode_decode_2x2_chunks(rgb, one)

    def codec_zfp(param: float):
        def one(sub: np.ndarray, _cy: int, _cx: int):
            fsub = sub.astype(np.float32)
            eb = bytes(imagecodecs.zfp_encode(fsub, mode=imagecodecs.ZFP.MODE.FIXED_RATE, level=param, numthreads=1))
            dec = np.clip(np.rint(imagecodecs.zfp_decode(eb, numthreads=1)), 0, 65535).astype(np.uint16)
            return eb, dec
        return encode_decode_2x2_chunks(rgb, one)

    def codec_jpegxl(param: float):
        # JPEG XL encodes HxWx3 RGB (`distance` in [0.01, 25.0]); scale uint16 [0..8000] reversibly to 16-bit full range
        scale_u16 = 8
        def one(sub: np.ndarray, _cy: int, _cx: int):
            hwc = np.ascontiguousarray(np.moveaxis(sub, 0, -1) * scale_u16, dtype=np.uint16)
            eb = bytes(imagecodecs.jpegxl_encode(hwc, distance=param, effort=7, numthreads=1))
            dec_hwc = imagecodecs.jpegxl_decode(eb, numthreads=1)
            dec = np.moveaxis((dec_hwc.astype(np.uint32) + scale_u16 // 2) // scale_u16, -1, 0).astype(np.uint16)
            return eb, dec
        return encode_decode_2x2_chunks(rgb, one)

    def _run_chunk_pca(tau: float, *, dither_on: bool):
        def one(sub: np.ndarray, cy: int, cx: int):
            flat = np.moveaxis(sub, 0, -1).reshape(-1, 3).astype(np.float64)
            mu = flat.mean(axis=0).astype(np.float32)
            mu_b = lpcodec.encode(mu, num_threads=1)
            mu_dec = lpcodec.decode(mu_b, num_threads=1).astype(np.float64)
            _, _, vt = np.linalg.svd(flat - mu_dec, full_matrices=False)
            vt_f32 = vt.astype(np.float32)
            b_bytes = lpcodec.encode(
                vt_f32, tolerance=Tolerance.absolute(1e-4), dither="none", preserve_zero_in_lossy=True, num_threads=1
            )
            b_dec = lpcodec.decode(b_bytes, num_threads=1).astype(np.float64)
            b_pinv = np.linalg.pinv(b_dec, rcond=1e-4)
            proj = (flat - mu_dec) @ b_pinv
            r_act = 3
            if not dither_on:
                nz = np.where(np.max(np.abs(proj), axis=0) >= tau)[0]
                r_act = int(nz[-1] + 1) if len(nz) > 0 else 1
                if r_act < 3:
                    vt_p = vt_f32.copy()
                    vt_p[r_act:, :] = 0.0
                    b_bytes = lpcodec.encode(
                        vt_p, tolerance=Tolerance.absolute(1e-4), dither="none", preserve_zero_in_lossy=True, num_threads=1
                    )
                    b_dec = lpcodec.decode(b_bytes, num_threads=1)[:r_act].astype(np.float64)
                    b_pinv = np.linalg.pinv(b_dec, rcond=1e-4)
                    proj = (flat - mu_dec) @ b_pinv
            scores = proj[:, :r_act].T.reshape(r_act, 128, 128).astype(np.float32)
            if dither_on:
                ck = lpcodec.derive_chunk_key(42, [cy, cx])
                sc_b = lpcodec.encode(
                    scores, tolerance=Tolerance.absolute(tau), dither=lpcodec.Dither.seeded(ck), num_threads=1
                )
            else:
                sc_b = lpcodec.encode(scores, tolerance=Tolerance.absolute(tau), dither="none", num_threads=1)
            sc_dec = lpcodec.decode(sc_b, num_threads=1).reshape(r_act, -1).T.astype(np.float64)
            rec = np.clip(
                np.rint(np.moveaxis((sc_dec @ b_dec[:r_act] + mu_dec).reshape(128, 128, 3), -1, 0)),
                0,
                65535,
            ).astype(np.uint16)
            return mu_b + b_bytes + sc_b, rec
        return encode_decode_2x2_chunks(rgb, one)

    def codec_chunk_pca_dith(tau: float):
        return _run_chunk_pca(tau, dither_on=True)

    def codec_chunk_pca_undith(tau: float):
        return _run_chunk_pca(tau, dither_on=False)

    codec_specs = [
        ("LPCodec2\n(Pixel Dithered)", "lpcodecd", 1.0, 6500.0, True, codec_lpcodecd),
        ("LPCodec2\n(Pixel Undithered)", "lpcodecd_undith", 1.0, 6500.0, True, codec_lpcodecd_undith),
        ("[Expl.] Chunk-PCA\n+ LPCodec2 (Dith)", "chunk_pca_dith", 1.0, 9000.0, True, codec_chunk_pca_dith),
        ("[Expl.] Chunk-PCA\n+ LPCodec2 (Undith)", "chunk_pca_undith", 1.0, 9000.0, True, codec_chunk_pca_undith),
        ("[Expl.] DCT + LP2\n(5D Dithered)", "dct5d_lpcodecd", 1.2, 7.0, True, codec_dct5d_lpcodecd),
        ("[Expl.] DCT + LP2\n(5D Undithered)", "dct5d_undith", 0.2, 4.2, True, codec_dct5d_undith),
        ("GeoZL-Linear", "geozl_linear", 1.0, 4500.0, True, codec_geozl_linear),
        ("SPERR 3D\n(Wavelet)", "sperr", 0.08, 6.0, False, codec_sperr),
        ("ZFP 3D\n(4x4x4 Transform)", "zfp", 0.20, 3.50, False, codec_zfp),
        ("JPEG XL\n(Perceptual DCT)", "jpegxl", 0.05, 25.0, True, codec_jpegxl),
    ]

    grid_results: dict[str, list[dict[str, Any]]] = {}
    grid_images: dict[tuple[str, int], tuple[np.ndarray, float, float, float]] = {}

    for lbl, cid, lo_p, hi_p, higher_is_lower_bpe, fn in codec_specs:
        grid_results[cid] = []
        for ti, tbpe in enumerate(targets_bpe):
            iters = 22 if cid != "geozl_linear" else 20
            param, got_bpe, rec = search_param_for_target_bpe(
                rgb, tbpe, lo_p, hi_p, higher_is_lower_bpe, fn, iters=iters
            )
            diff = rec.astype(np.float64) - rgb.astype(np.float64)
            rmse = float(np.sqrt(np.mean(diff * diff)))
            psnr = 20.0 * math.log10(peak_val / max(rmse, 1e-9))
            # Measure chunk-boundary gradient jump ratio across x=128 and y=128 vs interior!
            seam_x = np.mean(np.abs((rec[:, :, 128].astype(np.float64) - rec[:, :, 127].astype(np.float64)) - (rgb[:, :, 128].astype(np.float64) - rgb[:, :, 127].astype(np.float64))))
            int_x = np.mean(np.abs((rec[:, :, 126].astype(np.float64) - rec[:, :, 125].astype(np.float64)) - (rgb[:, :, 126].astype(np.float64) - rgb[:, :, 125].astype(np.float64))))
            seam_ratio = float(seam_x / max(int_x, 1e-9))
            px_ac1 = float(np.corrcoef(diff[:, :, :-1].ravel(), diff[:, :, 1:].ravel())[0, 1])
            srgb_diff = (srgb_fwd_f64(rec) - srgb_fwd_f64(rgb)) / srgb_scale * 255.0
            srgb_rmse = float(np.sqrt(np.mean(srgb_diff * srgb_diff)))
            entry: dict[str, Any] = {
                "target_bpe": tbpe,
                "achieved_bpe": round(got_bpe, 3),
                "compression_ratio": round(16.0 / got_bpe, 2),
                "param": round(param, 4),
                "rmse": round(rmse, 2),
                "srgb_rmse_255": round(srgb_rmse, 2),
                "psnr_db": round(psnr, 2),
                "chunk_seam_jump_ratio": round(seam_ratio, 3),
                "pixel_ac1": round(px_ac1, 4),
            }
            if cid == "dct5d_lpcodecd":
                emap = make_dct_err_map_5d(param)
                dct_rel_errs = []
                for cy in range(2):
                    for cx in range(2):
                        sub = rgb[:, cy * 128 : (cy + 1) * 128, cx * 128 : (cx + 1) * 128]
                        cf = dct5d_fwd(sub)
                        ck = lpcodec.derive_chunk_key(42, [cy, cx])
                        eb = lpcodec.encode(cf, max_error_map=emap, dither=lpcodec.Dither.seeded(ck), num_threads=1)
                        cf_hat = lpcodec.decode(eb, num_threads=1)
                        dct_rel_errs.append(((cf_hat.astype(np.float64) - cf.astype(np.float64)) / emap).ravel())
                de = np.concatenate(dct_rel_errs)
                entry["dct_max_rel_bound"] = round(float(np.max(np.abs(de))), 5)
                entry["dct_mean_rel_bias"] = round(float(np.mean(de)), 5)
                entry["dct_ac1"] = round(float(np.corrcoef(de[:-1], de[1:])[0, 1]), 5)
                dct_diag_stats.append(entry)
            grid_results[cid].append(entry)
            grid_images[(cid, ti)] = (rec, got_bpe, rmse, seam_ratio)
            print(
                f"  {cid:14s} target={tbpe:.2f} -> got={got_bpe:.2f} b/el ({16.0/got_bpe:5.1f}x) | "
                f"RMSE={rmse:6.1f} DN (PSNR={psnr:5.1f} dB) | SeamRatio={seam_ratio:.2f}x | px_AC1={px_ac1:+.3f}"
            )

    # Render figure as two stacked 4-row x 6-column blocks (`fig_w ~ 9.0 in, fig_h ~ 11.9 in`,
    # aspect ~0.75 matching a full portrait A4 page) so every 128x128 thumbnail is >3x larger
    # in area and every metric label stays >= 6.2 pt when printed without zooming.
    orig_zoom = to_display_srgb(rgb[:, zy0 : zy0 + zsz, zx0 : zx0 + zsz], disp_lo, disp_hi)
    full_srgb = to_display_srgb(rgb, disp_lo, disp_hi)
    seam_pos = 128 - zy0  # = 64 (exact center of the 128x128 zoom!)

    half = len(codec_specs) // 2  # 5 codecs in top block, 5 codecs in bottom block
    blocks = [codec_specs[:half], codec_specs[half:]]
    ncols = 1 + half  # Reference + 5 codecs
    nrows_blk = len(targets_bpe)  # 4 bitrates

    cell_in = 1.24
    gap_x = 0.14
    gap_y = 0.22
    mid_gap_in = 0.72
    left_in, right_in = 0.90, 0.10
    bottom_in, top_in = 0.10, 1.38
    fig_w = left_in + ncols * cell_in + (ncols - 1) * gap_x + right_in
    blk_h = nrows_blk * cell_in + (nrows_blk - 1) * gap_y
    fig_h = bottom_in + 2 * blk_h + mid_gap_in + top_in

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220)
    fig.suptitle(
        "Visual Reconstruction Across a 2×2 Independent Chunk Grid at Shared Average Bits / Element\n"
        "(1.3 m Aerial RGB from hsi_paviau_3d; Red Ticks = 4-Chunk Seam;\n"
        "[Expl.] = Exploratory External Transform + LPCodec2)",
        fontsize=9.6,
        fontweight="bold",
        y=0.992,
    )

    for bi, blk_codecs in enumerate(blocks):
        if bi == 0:
            y_top_blk = fig_h - top_in
        else:
            y_top_blk = fig_h - top_in - blk_h - mid_gap_in
        for ri, tbpe in enumerate(targets_bpe):
            y0_in = y_top_blk - (ri + 1) * cell_in - ri * gap_y
            for ci_tot in range(ncols):
                x0_in = left_in + ci_tot * (cell_in + gap_x)
                ax = fig.add_axes([x0_in / fig_w, y0_in / fig_h, cell_in / fig_w, cell_in / fig_h])
                if ci_tot == 0:
                    if bi == 0 and ri == 0:
                        ax.imshow(full_srgb, interpolation="nearest")
                        ax.axvline(127.5, color="#facc15", linestyle="--", linewidth=0.9, alpha=0.85)
                        ax.axhline(127.5, color="#facc15", linestyle="--", linewidth=0.9, alpha=0.85)
                        rect = plt.Rectangle((zx0 - 0.5, zy0 - 0.5), zsz, zsz, fill=False, edgecolor="#ef4444", linewidth=1.3)
                        ax.add_patch(rect)
                        ax.set_title("Full 256×256 · Zoom", fontsize=7.6, fontweight="normal", pad=2.5)
                        ax.set_xticks([127.5])
                        ax.set_yticks([127.5])
                    else:
                        ax.imshow(orig_zoom, interpolation="nearest")
                        ax.set_title("16.00b · RMSE 0", fontsize=7.6, fontweight="normal", pad=2.5)
                        ax.set_xticks([seam_pos - 0.5])
                        ax.set_yticks([seam_pos - 0.5])
                    ax.set_xticklabels([])
                    ax.set_yticklabels([])
                    ax.tick_params(axis="both", which="both", length=2.8, width=1.0, color="#dc2626", top=True, right=True)
                    if ri == 0:
                        ax.text(
                            0.5,
                            1.16,
                            "Reference\n(Original)" if bi == 1 else "Reference Scene\n(2×2 / Original)",
                            transform=ax.transAxes,
                            ha="center",
                            va="bottom",
                            fontsize=8.4,
                            fontweight="bold",
                        )
                    ax.set_ylabel(
                        f"~{tbpe:.2f} b/el\n(~{16.0/tbpe:.1f}×)",
                        fontsize=8.4,
                        fontweight="bold",
                        labelpad=5,
                    )
                else:
                    lbl, cid, *_rest = blk_codecs[ci_tot - 1]
                    rec, got_bpe, rmse, seam_r = grid_images[(cid, ri)]
                    zoom_srgb = to_display_srgb(rec[:, zy0 : zy0 + zsz, zx0 : zx0 + zsz], disp_lo, disp_hi)
                    ax.imshow(zoom_srgb, interpolation="nearest")
                    ax.set_xticks([seam_pos - 0.5])
                    ax.set_yticks([seam_pos - 0.5])
                    ax.set_xticklabels([])
                    ax.set_yticklabels([])
                    ax.tick_params(axis="both", which="both", length=2.8, width=1.0, color="#dc2626", top=True, right=True)
                    if ri == 0:
                        ax.text(
                            0.5,
                            1.16,
                            lbl,
                            transform=ax.transAxes,
                            ha="center",
                            va="bottom",
                            fontsize=8.4,
                            fontweight="bold",
                        )
                    ax.set_title(
                        f"{got_bpe:.2f}b · R{rmse:.0f} · S{seam_r:.2f}×",
                        fontsize=7.3,
                        fontweight="normal",
                        pad=2.5,
                    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=240)
    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    OUT_JSON.write_text(json.dumps({"scene": "hsi_paviau_3d_rgb_2x2_128x128", "results": grid_results}, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PDF}, {OUT_PNG}, and {OUT_JSON}")


if __name__ == "__main__":
    main()
