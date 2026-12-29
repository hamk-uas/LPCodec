#!/usr/bin/env python3
"""Compute and render standalone Additional TESSERA v1.1 Experiments (Section 4.5, Figures 5a-c):
  - Experiment 1: Self-contained `1x128x128` `Chunk-DCT 128² + PCA + LPCodec2` (rate-optimized)
    and single-archive `28`-packet BFOS progressive `(DCT ⊗ PCA) 128² + Chunk-PCA + LPCodec2`.
  - Experiment 2: `LPCodec2`-coded `GeoRVQ` — both (2a) bit-exact lossless wire replacement of
    `GeoRVQ`'s `bitpack + Zstd-19` (`RotatedChannel` `u16` + 1D-TSP `UintBits`) and (2b) a
    single-archive progressively readable `LPCodec2`-Mean `GeoRVQ` (`2`-pass `LPCodec2` window
    mean + `GeoRVQ` tokens + progressive Modified-Gram-Schmidt `Chunk-PCA 128² + LPCodec2`
    residual from `0.012` to `71.5 B/px`), plotted alongside reference `GeoRVQ` and
    rate-extended `[Hybrid] GeoRVQ 1.25 B + Chunk-PCA + LPCodec2`.

Outputs (light & GitHub dark PNG + SVG):
  - `docs/images/tessera_v11_add_exp_a_rell2.{png,svg,-dark.png,-dark.svg}`
  - `docs/images/tessera_v11_add_exp_b_recall.{png,svg,-dark.png,-dark.svg}`
  - `docs/images/tessera_v11_add_exp_rgb_wi.{png,svg,-dark.png,-dark.svg}`
  - Updates `lpcodecd_v11.wi_additional_experiments` in `docs/experiments/tessera_v2_case_study.json`
"""

from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import lpcodec
from lpcodec import Tolerance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tmp" / "georvq"))
import bench_tessera_v2_case_study as bt  # noqa: E402
import exp_tessera_pca_locality_search as loc  # noqa: E402
import render_tessera_rgb_table as rt  # noqa: E402
import render_tessera_v11_comparison as rv11  # noqa: E402
import render_tessera_v11_rgb_table as rv11_rgb  # noqa: E402
from svg_theme import save_light_and_dark_png  # noqa: E402

CACHE_DIR = ROOT / "tmp" / "tessera_case_study"
JSON_PATH = ROOT / "docs" / "experiments" / "tessera_v2_case_study.json"
OUT_DIR = ROOT / "docs" / "images"
GEORVQ_REPO = "https://github.com/earth-compress/georvq.git"
GEORVQ_COMMIT = "3f026af45414805fcdcf54d6e6a5601eb9f5d55b"
GEORVQ_RELEASE_URI = "hf://earth-compress/georvq-tessera-v1.1"
GEORVQ_BITSTREAM_ID = "74feb29cecbc2ba7"
GEORVQ_DECODER_ID = "09bba7c1316e71ea"
BUNDLE_DIR = ROOT / "tmp" / "georvq_cache" / "bundles" / GEORVQ_BITSTREAM_ID


def ensure_v11_georvq_artifacts() -> Path:
    """Self-bootstrap `earth-compress/georvq` (`@ 3f026af4`), `hf://earth-compress/georvq-tessera-v1.1`
    (`bitstream_id = 74feb29cecbc2ba7`), `wi_driftless_v11_2019_2021.npz` (from Source Cooperative
    `v1.1-dclimate`), and all intermediate `GeoRVQ` / `LPCodec2-GeoRVQ` cache files using pure
    `numpy + onnxruntime` (`OnnxStatsCodec`) whenever missing on a clean clone."""
    import subprocess

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    georvq_dir = ROOT / "tmp" / "georvq"
    if not (georvq_dir / "georvq").exists():
        print(f"Cloning {GEORVQ_REPO} @ {GEORVQ_COMMIT[:8]} into {georvq_dir}...", flush=True)
        subprocess.run(["git", "clone", GEORVQ_REPO, str(georvq_dir)], check=True)
        subprocess.run(["git", "-C", str(georvq_dir), "checkout", GEORVQ_COMMIT], check=True)

    georvq_cache = ROOT / "tmp" / "georvq_cache"
    os.environ.setdefault("GEORVQ_CACHE", str(georvq_cache.resolve()))
    bdir = BUNDLE_DIR
    if not (bdir / "onnx" / "decoder.onnx").exists():
        from georvq.inference.bundle_resolve import download_bundle
        from georvq.tessera import v1_1
        print(f"Downloading & SHA-256 verifying {GEORVQ_RELEASE_URI} ({GEORVQ_BITSTREAM_ID})...", flush=True)
        bdir = Path(download_bundle(GEORVQ_RELEASE_URI, None, GEORVQ_BITSTREAM_ID, v1_1.TESSERA_V1_1, cache_dir=str(georvq_cache), full=True))

    wi_npz = CACHE_DIR / "wi_driftless_v11_2019_2021.npz"
    if not wi_npz.exists():
        from georvq.tessera import tiles
        print("Downloading WI Driftless TESSERA v1.1 (2019-2021) from Source Cooperative...", flush=True)
        g = tiles.open_store()
        zg = tiles.zone_grid(g, 15)
        xmin, ymin, xmax, ymax = (670000.0, 4824000.0, 675120.0, 4829120.0)
        c0 = int(round((xmin - zg["west"]) / zg["px"]))
        r0 = int(round((zg["top"] - ymax) / zg["px"]))
        qs, ss = [], []
        for yr in (2019, 2020, 2021):
            ti = zg["years"].index(yr)
            ss.append(np.asarray(zg["scales"][ti, r0 : r0 + 512, c0 : c0 + 512], dtype=np.float32))
            qs.append(np.asarray(zg["emb"][ti, :, r0 : r0 + 512, c0 : c0 + 512], dtype=np.int8))
        np.savez(wi_npz, q=np.stack(qs, 0), s=np.stack(ss, 0), r0=r0, c0=c0, west=zg["west"], top=zg["top"], px=zg["px"], epsg=zg["epsg"])

    raw_p = CACHE_DIR / "wi_v11_lpc_georvq_raw.npz"
    means_p = CACHE_DIR / "wi_v11_lpc_georvq_means.npz"
    dec_p = CACHE_DIR / "wi_v11_lpc_georvq_decoded.npz"
    g_full_p = CACHE_DIR / "wi_driftless_v11_georvq_20_13_12.npy"
    g_rungs20_p = CACHE_DIR / "wi_driftless_v11_2020_georvq_rungs.npz"

    if all(p.exists() for p in (raw_p, means_p, dec_p, g_full_p, g_rungs20_p)):
        return bdir

    print("Generating intermediate GeoRVQ / LPCodec2-GeoRVQ caches via ONNX runtime...", flush=True)
    from georvq.inference.mean_codec import load_channel
    from georvq.inference.onnx_stats import OnnxStatsCodec
    from georvq.tessera import tiles, v1_1

    ort_codec = OnnxStatsCodec(str(bdir / "onnx"), device="cpu")
    chan = load_channel(str(bdir / "mean_channel.npz"))
    v11_z = np.load(wi_npz)
    q_all, s_all = v11_z["q"], v11_z["s"]

    def _prep_np(q_yr: np.ndarray, s_yr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        qc, sc = tiles.clean_nodata(q_yr.copy(), s_yr.copy())
        val = v1_1.raw_valid(qc, sc)
        x = np.where(val[None], qc.astype(np.float32) * sc[None] / v1_1.XNORM, 0.0).astype(np.float32)
        xw = x.reshape(128, 8, 64, 8, 64).transpose(1, 3, 0, 2, 4).reshape(64, 128, 64, 64)
        vw = val.reshape(8, 64, 8, 64).transpose(0, 2, 1, 3).reshape(64, 64, 64)
        mu = np.zeros((64, 128), dtype=np.float32)
        for i in range(64):
            if vw[i].any():
                mu[i] = xw[i][:, vw[i]].mean(axis=1)
        return xw, vw, mu

    if not raw_p.exists():
        out_raw: dict[str, Any] = {"mean_widths": chan.field_widths().astype(np.int32)}
        rec_rc_full = np.empty((3, 512, 512, 128), dtype=np.float32)
        rungs_2020: dict[str, np.ndarray] = {}
        for ti, yr in enumerate((2019, 2020, 2021)):
            xw, vw, mu_fl = _prep_np(q_all[ti], s_all[ti])
            fields = chan.encode(mu_fl)
            mu_rc = chan.decode(fields)
            idx_list = ort_codec.encode(xw, mu_rc, vw)
            coarse = idx_list[0].transpose(0, 2, 1).reshape(64, 20)
            out_raw[f"y{yr}_base"] = np.concatenate([fields, coarse], axis=1).reshape(8, 8, 148)
            out_raw[f"y{yr}_mid"] = idx_list[1].transpose(0, 2, 1).reshape(8, 8, 13, 4, 4)
            out_raw[f"y{yr}_fine"] = idx_list[2].transpose(0, 2, 1).reshape(8, 8, 12, 16, 16)
            out_raw[f"y{yr}_mu_float"] = mu_fl.reshape(8, 8, 128)
            out_12 = v1_1.postprocess_np(ort_codec.decode(idx_list, (20, 13, 12), mu_rc, vw), vw)
            rec_rc_full[ti] = out_12.reshape(8, 8, 128, 64, 64).transpose(0, 3, 1, 4, 2).reshape(512, 512, 128)
            if yr == 2020:
                for rg_t in ((20, 2, 0), (20, 13, 1), (20, 13, 9), (20, 13, 12)):
                    o_r = v1_1.postprocess_np(ort_codec.decode(idx_list, rg_t, mu_rc, vw), vw)
                    rungs_2020["-".join(map(str, rg_t))] = o_r.reshape(8, 8, 128, 64, 64).transpose(0, 3, 1, 4, 2).reshape(512, 512, 128)
        np.savez(raw_p, **out_raw)
        if not g_full_p.exists():
            np.save(g_full_p, rec_rc_full)
        if not g_rungs20_p.exists():
            np.savez(g_rungs20_p, **rungs_2020)

    raw_z = np.load(raw_p)
    if not means_p.exists():
        m_out: dict[str, Any] = {}
        p0_b, p1_b = 0, 0
        for yr in (2019, 2020, 2021):
            base = raw_z[f"y{yr}_base"]
            mu_fl = raw_z[f"y{yr}_mu_float"]
            rc_rmse = float(np.sqrt(np.mean((chan.decode(base[:, :, :128].reshape(-1, 128)).reshape(8, 8, 128) - mu_fl) ** 2)))
            y_rot = np.ascontiguousarray(chan.rotate(mu_fl.reshape(-1, 128)).reshape(8, 8, 128).transpose(2, 0, 1).astype(np.float32))
            eb0 = lpcodec.encode(y_rot, tolerance=Tolerance.absolute(0.0018), dither="none", preserve_zero_in_lossy=True, max_subchunk_shape=[8, 8, 8], num_threads=1)
            y0 = lpcodec.decode(eb0, num_threads=1)
            eb1 = lpcodec.encode(np.ascontiguousarray(y_rot - y0), tolerance=Tolerance.absolute(rc_rmse * 1.45), dither="none", max_subchunk_shape=[4, 8, 8], num_threads=1)
            y1 = y0 + lpcodec.decode(eb1, num_threads=1)
            m_out[f"y{yr}_mu0"] = (chan.mu0 + y0.transpose(1, 2, 0) @ chan.V.T).astype(np.float32)
            m_out[f"y{yr}_mu1"] = (chan.mu0 + y1.transpose(1, 2, 0) @ chan.V.T).astype(np.float32)
            p0_b += len(eb0)
            p1_b += len(eb1)
        m_out["mean_p0_b"] = np.int64(p0_b)
        m_out["mean_p1_b"] = np.int64(p1_b)
        np.savez(means_p, **m_out)

    if not dec_p.exists():
        means_z = np.load(means_p)
        idx_yr = {}
        vw_yr = {}
        for ti, yr in enumerate((2019, 2020, 2021)):
            xw, vw, _ = _prep_np(q_all[ti], s_all[ti])
            mu1_w = means_z[f"y{yr}_mu1"].reshape(64, 128)
            idx_yr[yr] = ort_codec.encode(xw, mu1_w, vw)
            vw_yr[yr] = vw
        dec_out: dict[str, Any] = {
            "rec3d_0_0_0_p0": np.stack([np.repeat(np.repeat(means_z[f"y{yr}_mu0"] * v1_1.XNORM, 64, axis=0), 64, axis=1) for yr in (2019, 2020, 2021)], 0)
        }
        for c_l, m_l, f_l, mtag in [
            (4, 0, 0, "p0"), (20, 0, 0, "p0"), (20, 2, 0, "p0"), (20, 4, 0, "p0"),
            (20, 5, 0, "p1"), (20, 6, 0, "p1"), (20, 13, 0, "p1"), (20, 13, 1, "p1"),
            (20, 13, 3, "p1"), (20, 13, 6, "p1"), (20, 13, 9, "p1"), (20, 13, 10, "p1"), (20, 13, 12, "p1"),
        ]:
            rec_3yr = np.empty((3, 512, 512, 128), dtype=np.float32)
            for ti, yr in enumerate((2019, 2020, 2021)):
                mu_w = means_z[f"y{yr}_{'mu0' if mtag == 'p0' else 'mu1'}"].reshape(64, 128)
                o_f = v1_1.postprocess_np(ort_codec.decode(idx_yr[yr], (c_l, m_l, f_l), mu_w, vw_yr[yr]), vw_yr[yr])
                rec_3yr[ti] = o_f.reshape(8, 8, 128, 64, 64).transpose(0, 3, 1, 4, 2).reshape(512, 512, 128)
            dec_out[f"rec3d_{c_l}_{m_l}_{f_l}_{mtag}"] = rec_3yr
        np.savez(dec_p, **dec_out)

    return bdir


def _build_cb_perm(cb_npz: Any, tier_idx: int, lvl: int) -> np.ndarray:
    q = cb_npz[f"rvqs.{tier_idx}.levels.{lvl}.q"].astype(np.float32)
    sc = cb_npz[f"rvqs.{tier_idx}.levels.{lvl}.scale"].astype(np.float32)
    vecs = q * sc[:, None]
    vc = vecs - vecs.mean(0)
    _, _, vt = np.linalg.svd(vc, full_matrices=False)
    pc1 = vc @ vt[0]
    k_sz = len(vecs)
    visited = np.zeros(k_sz, dtype=bool)
    cur = int(np.argmin(pc1))
    order = [cur]
    visited[cur] = True
    norms2 = np.sum(vecs ** 2, axis=1)
    for _ in range(k_sz - 1):
        d2 = norms2 + norms2[cur] - 2.0 * (vecs @ vecs[cur])
        d2[visited] = 1e30
        cur = int(np.argmin(d2))
        visited[cur] = True
        order.append(cur)
    inv_perm = np.empty(k_sz, dtype=np.int32)
    for rank, orig_idx in enumerate(order):
        inv_perm[orig_idx] = rank
    return inv_perm


def compute_progressive_mgs_pca_residual(
    emb_v11: np.ndarray,
    rec_base_4d: np.ndarray,
    pre: dict[str, Any],
    base_tot_bytes: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Encode `emb_v11 - rec_base_4d` into ONE single-archive progressive Modified-Gram-Schmidt
    `Chunk-PCA 128² + LPCodec2` shard stream (`R = 2 -> 128` + Pass-2 score refinement), so every
    rate from `0.012 B/px` (`GeoRVQ 0-0-0`) up to `~71 B/px` is progressively readable from one file."""
    res_4d = (emb_v11 - rec_base_4d).astype(np.float32)
    r_blocks = [(0, 2), (2, 4), (4, 8), (8, 12), (12, 16), (16, 24), (24, 32), (32, 48), (48, 96), (96, 128)]
    tau_by_block = [0.55, 0.42, 0.30, 0.24, 0.20, 0.16, 0.13, 0.10, 0.075, 0.055]
    btau_by_block = [4e-3, 4e-3, 3e-3, 1.5e-3, 1.2e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3]

    def _enc_res_chunk(sub_hwc: np.ndarray) -> dict[str, Any]:
        fv = sub_hwc.reshape(-1, 128).astype(np.float64)
        mu = fv.mean(axis=0).astype(np.float32)
        mu_eb = lpcodec.encode(mu, num_threads=1)
        mu_d = lpcodec.decode(mu_eb, num_threads=1).astype(np.float64)
        centered = fv - mu_d
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        b_dec = np.zeros((128, 128), dtype=np.float64)
        b_bytes = []
        s_bytes = []
        s_rec = np.zeros((128, 128, 128), dtype=np.float32)
        no = 0
        for (r0, r1), btau, stau in zip(r_blocks, btau_by_block, tau_by_block):
            eb_b = lpcodec.encode(
                np.ascontiguousarray(vt[r0:r1].astype(np.float32)),
                tolerance=Tolerance.absolute(btau),
                dither="none",
                preserve_zero_in_lossy=True,
                num_threads=1,
            )
            b_bytes.append(len(eb_b))
            qd = lpcodec.decode(eb_b, num_threads=1).astype(np.float64)
            for i in range(r1 - r0):
                v = qd[i].copy()
                if no > 0:
                    v = v - b_dec[:no].T @ (b_dec[:no] @ v)
                b_dec[no] = v / float(np.linalg.norm(v))
                no += 1
            sc_blk = (centered @ b_dec[r0:r1].T).T.reshape(r1 - r0, 128, 128).astype(np.float32)
            eb_s = lpcodec.encode(
                np.ascontiguousarray(sc_blk),
                tolerance=Tolerance.absolute(stau),
                subchunk_shape=[1, 64, 64],
                dither="none",
                preserve_zero_in_lossy=False,
                num_threads=1,
            )
            s_bytes.append(len(eb_s))
            s_rec[r0:r1] = lpcodec.decode(eb_s, num_threads=1)

        # Progressive refinement passes in the already-transmitted orthonormal B_dec basis (`0` extra basis bytes!)
        sc_true = (centered @ b_dec.T).T.reshape(128, 128, 128).astype(np.float32)
        ref_bytes = []
        ref_recs = []
        cur_s = s_rec.copy()
        for rtau in (0.030, 0.017, 0.010):
            s_diff = (sc_true - cur_s).astype(np.float32)
            tb_ref = 0
            sh_ref = np.zeros_like(s_diff)
            for b0 in range(0, 128, 16):
                eb_r = lpcodec.encode(
                    np.ascontiguousarray(s_diff[b0 : b0 + 16]),
                    tolerance=Tolerance.absolute(rtau),
                    subchunk_shape=[1, 64, 64],
                    dither="none",
                    preserve_zero_in_lossy=False,
                    num_threads=1,
                )
                tb_ref += len(eb_r)
                sh_ref[b0 : b0 + 16] = lpcodec.decode(eb_r, num_threads=1)
            cur_s = (cur_s + sh_ref).astype(np.float32)
            ref_bytes.append(tb_ref)
            ref_recs.append(cur_s.copy())
        return {
            "hb": len(mu_eb),
            "mu_d": mu_d,
            "b_dec": b_dec,
            "bb": b_bytes,
            "sb": s_bytes,
            "s_rec": s_rec,
            "ref_b": ref_bytes,
            "ref_s": ref_recs,
        }

    T_y, H_y, W_y, _ = res_4d.shape
    subs = [res_4d[t, r0 : r0 + 128, c0 : c0 + 128] for t in range(T_y) for r0 in range(0, H_y, 128) for c0 in range(0, W_y, 128)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        chks = list(pool.map(_enc_res_chunk, subs))

    prog_pts: list[dict[str, Any]] = []
    for bi in range(len(r_blocks)):
        r_end = r_blocks[bi][1]
        rec4 = np.empty_like(res_4d)
        tb = base_tot_bytes
        idx = 0
        for t in range(T_y):
            for r0 in range(0, H_y, 128):
                for c0 in range(0, W_y, 128):
                    cd = chks[idx]
                    idx += 1
                    tb += cd["hb"] + sum(cd["bb"][: bi + 1]) + sum(cd["sb"][: bi + 1])
                    rec4[t, r0 : r0 + 128, c0 : c0 + 128] = (
                        cd["s_rec"][:r_end].reshape(r_end, -1).T.astype(np.float64) @ cd["b_dec"][:r_end] + cd["mu_d"]
                    ).reshape(128, 128, 128).astype(np.float32)
        pt = rv11.score_v11(emb_v11, rec_base_4d + rec4, pre, tb)
        pt.update({"stage": "prog_mgs_pca_residual", "R": r_end})
        prog_pts.append(pt)
        print(
            f"  [LPC-GeoRVQ + ProgPCA R={r_end:3d}] {pt['land_bytes_per_px']:6.3f} B/px | "
            f"relL2={pt['rel_l2']:.4f} | R@10={pt['recall_k128']:.4f}",
            flush=True,
        )

    cum_full_pca = sum(cd["hb"] + sum(cd["bb"]) + sum(cd["sb"]) for cd in chks)
    cum_ref = 0
    for ri, rtau in enumerate((0.030, 0.017, 0.010)):
        cum_ref += sum(cd["ref_b"][ri] for cd in chks)
        rec4 = np.empty_like(res_4d)
        idx = 0
        for t in range(T_y):
            for r0 in range(0, H_y, 128):
                for c0 in range(0, W_y, 128):
                    cd = chks[idx]
                    idx += 1
                    rec4[t, r0 : r0 + 128, c0 : c0 + 128] = (
                        cd["ref_s"][ri].reshape(128, -1).T.astype(np.float64) @ cd["b_dec"] + cd["mu_d"]
                    ).reshape(128, 128, 128).astype(np.float32)
        pt = rv11.score_v11(emb_v11, rec_base_4d + rec4, pre, base_tot_bytes + cum_full_pca + cum_ref)
        pt.update({"stage": "prog_mgs_pca_refinement", "R": 128, "e_max": rtau})
        prog_pts.append(pt)
        print(
            f"  [LPC-GeoRVQ + ProgRef τ={rtau:.3f}] {pt['land_bytes_per_px']:6.3f} B/px | "
            f"relL2={pt['rel_l2']:.4f} | R@10={pt['recall_k128']:.4f}",
            flush=True,
        )
    return prog_pts, chks


def compute_lpc_georvq_curves(data: dict[str, Any]) -> dict[str, Any]:
    """Compute both (2a) lossless-wire LPCodec2-coded GeoRVQ and (2b) single-archive progressive
    LPCodec2-Mean GeoRVQ + progressive Modified-Gram-Schmidt Chunk-PCA + LPCodec2 on WI v1.1."""
    bdir = ensure_v11_georvq_artifacts()
    emb_v11, cdl_3d, pre, _ = rv11.load_wi_v11()
    tot_px = int(np.sum(pre["valid_4d"]))

    raw = np.load(CACHE_DIR / "wi_v11_lpc_georvq_raw.npz")
    means = np.load(CACHE_DIR / "wi_v11_lpc_georvq_means.npz")
    dec = np.load(CACHE_DIR / "wi_v11_lpc_georvq_decoded.npz")
    cb_npz = np.load(bdir / "codebooks.npz")
    perms_coarse = [_build_cb_perm(cb_npz, 0, l) for l in range(20)]
    perms_mid = [_build_cb_perm(cb_npz, 1, l) for l in range(13)]

    mean_exact_b = 0
    coarse_grp_b = [0] * 5
    mid_lvl_b = [0] * 13
    fine_lvl_b = [0] * 12
    for yr in (2019, 2020, 2021):
        base = raw[f"y{yr}_base"]
        mid = raw[f"y{yr}_mid"]
        fine = raw[f"y{yr}_fine"]
        mc_u16 = np.ascontiguousarray(base[:, :, :128].transpose(2, 0, 1).astype(np.uint16))
        mean_exact_b += len(lpcodec.encode(mc_u16, effort="best", num_threads=1))
        c_tsp = np.stack([perms_coarse[l][base[:, :, 128 + l]].astype(np.uint8) for l in range(20)], 0)
        for g in range(5):
            coarse_grp_b[g] += len(lpcodec.encode(np.ascontiguousarray(c_tsp[g * 4 : (g + 1) * 4]), effort="best", num_threads=1))
        for l in range(13):
            gm = perms_mid[l][mid[:, :, l].transpose(0, 2, 1, 3).reshape(32, 32)].astype(np.uint16)
            mid_lvl_b[l] += len(lpcodec.encode_packed(gm, bit_width=11, signed=False, effort="best", num_threads=1))
        for l in range(12):
            gf = np.ascontiguousarray(fine[:, :, l].transpose(0, 2, 1, 3).reshape(128, 128).astype(np.uint16))
            fine_lvl_b[l] += len(lpcodec.encode_packed(gf, bit_width=12, signed=False, effort="best", num_threads=1))

    def _shard_idx_bytes(ng: int, m_l: int, f_l: int) -> int:
        return (
            (3 * (16 * 5 + 4) if ng > 0 else 0)
            + (3 * (16 * 13 + 4) if m_l > 0 else 0)
            + (3 * (16 * 12 + 4) if f_l > 0 else 0)
        )

    # (2a) Bit-exact lossless LPCodec2 wire replacement on all 10 GeoRVQ rungs
    lossless_wire_rungs: list[dict[str, Any]] = []
    for r in data["georvq_benchmark"]["wi_driftless_v11"]["georvq_rungs"]:
        rg_s = r["label"].split("(")[1].rstrip(")")
        c_l, m_l, f_l = [int(x) for x in rg_s.split("-")]
        ng = (c_l + 3) // 4
        b_tot = mean_exact_b + sum(coarse_grp_b[:ng]) + sum(mid_lvl_b[:m_l]) + sum(fine_lvl_b[:f_l]) + _shard_idx_bytes(ng, m_l, f_l)
        entry = dict(r)
        entry["orig_zstd19_bytes_per_px"] = r["payload_bytes_per_px"]
        entry["land_bytes_per_px"] = round(b_tot / tot_px, 4)
        entry["pct_vs_zstd19"] = round((b_tot / tot_px / r["payload_bytes_per_px"] - 1.0) * 100.0, 2)
        lossless_wire_rungs.append(entry)

    # (2b) Single-archive progressive LPCodec2-Mean GeoRVQ (0-0-0 -> 20-13-12) + progressive MGS Chunk-PCA residual
    p0_b = int(means["mean_p0_b"])
    p1_b = int(means["mean_p1_b"])
    prog_rungs_spec = [
        (0, 0, 0, "p0"),
        (4, 0, 0, "p0"),
        (20, 0, 0, "p0"),
        (20, 2, 0, "p0"),
        (20, 4, 0, "p0"),
        (20, 5, 0, "p1"),
        (20, 6, 0, "p1"),
        (20, 13, 0, "p1"),
        (20, 13, 1, "p1"),
        (20, 13, 3, "p1"),
        (20, 13, 6, "p1"),
        (20, 13, 9, "p1"),
        (20, 13, 10, "p1"),
        (20, 13, 12, "p1"),
    ]
    prog_hybrid_curve: list[dict[str, Any]] = []
    key_lpc_pts: dict[str, Any] = {}
    tb_20_13_12 = 0
    rec_20_13_12 = None
    for c_l, m_l, f_l, mtag in prog_rungs_spec:
        ng = (c_l + 3) // 4
        mb = p0_b + (p1_b if mtag == "p1" else 0) + 3 * (16 * 2 + 4)
        tb = mb + sum(coarse_grp_b[:ng]) + sum(mid_lvl_b[:m_l]) + sum(fine_lvl_b[:f_l]) + _shard_idx_bytes(ng, m_l, f_l)
        rec_3d = dec[f"rec3d_{c_l}_{m_l}_{f_l}_{mtag}"].astype(np.float32)
        pt = rv11.score_v11(emb_v11, rec_3d, pre, tb)
        pt.update({"stage": f"lpc_georvq_{c_l}_{m_l}_{f_l}_{mtag}", "rung": f"{c_l}-{m_l}-{f_l}", "mean_pass": mtag})
        prog_hybrid_curve.append(pt)
        print(
            f"  [LPC-GeoRVQ {c_l:2d}-{m_l:2d}-{f_l:2d} ({mtag})] {pt['land_bytes_per_px']:6.4f} B/px | "
            f"relL2={pt['rel_l2']:.4f} | R@10={pt['recall_k128']:.4f}",
            flush=True,
        )
        if (c_l, m_l, f_l) in ((20, 0, 0), (20, 2, 0), (20, 5, 0), (20, 13, 12)):
            key_lpc_pts[f"lpc_georvq_{c_l}_{m_l}_{f_l}"] = rv11.eval_full_tasks_v11(
                emb_v11, rec_3d, cdl_3d, pre, tb, {"rung": f"{c_l}-{m_l}-{f_l}", "mean_pass": mtag}
            )
        if (c_l, m_l, f_l) == (20, 13, 12):
            tb_20_13_12 = tb
            rec_20_13_12 = rec_3d

    assert rec_20_13_12 is not None
    # Rate-extend past 20-13-12 (1.233 B/px) using the exact same Chunk-PCA 128² + LPCodec2
    # residual schedule as `[Reference Hybrid] GeoRVQ + Chunk-PCA` for 100% apples-to-apples fairness!
    res_4d = (emb_v11 - rec_20_13_12).astype(np.float32)
    hyb_pca_schedule = [
        (2, 5e-3, 1.0),
        (4, 5e-3, 0.70),
        (8, 3e-3, 0.45),
        (12, 1e-3, 0.30),
        (16, 1e-3, 0.22),
        (24, 1e-3, 0.18),
        (32, 1e-3, 0.14),
        (48, 1e-3, 0.10),
        (96, 1e-3, 0.075),
        (128, 1e-3, 0.055),
        (128, 1e-3, 0.032),
        (128, 1e-3, 0.018),
        (128, 2e-4, 0.010),
    ]
    for r_c, btau, tau in hyb_pca_schedule:
        tb_r, rec_r, _ = rv11.up.eval_store_pca_lpcodecd(
            res_4d, e_max=tau, dither="none", matryoshka_blocks=False, r_comp=r_c, basis_emax=btau
        )
        pt_s = rv11.score_v11(emb_v11, rec_20_13_12 + rec_r, pre, tb_20_13_12 + tb_r)
        pt_s.update({"stage": "chunk_pca_lpcodec2_residual", "R": r_c, "e_max": tau})
        prog_hybrid_curve.append(pt_s)
        print(
            f"  [LPC-GeoRVQ + Chunk-PCA R={r_c:3d} τ={tau:.3f}] {pt_s['land_bytes_per_px']:6.3f} B/px | "
            f"relL2={pt_s['rel_l2']:.4f} | R@10={pt_s['recall_k128']:.4f}",
            flush=True,
        )
    return {
        "lpc_georvq_lossless_wire": lossless_wire_rungs,
        "lpc_georvq_prog_hybrid": sorted(prog_hybrid_curve, key=lambda p: p["land_bytes_per_px"]),
        "lpc_georvq_key_points": key_lpc_pts,
    }


def render_add_exp_curves(data: dict[str, Any]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.6,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.4,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.0,
    })

    g_wi = data["georvq_benchmark"]["wi_driftless_v11"]
    rungs = g_wi["georvq_rungs"]
    curves = data["lpcodecd_v11"]["wi_curves"]
    hyb = data["lpcodecd_v11"]["wi_hybrid_curves"]["georvq_plus_pca_r3"]
    add = data["lpcodecd_v11"]["wi_additional_experiments"]
    ll_bpx = data["lpcodecd_v11"]["wi_driftless"]["lossless_int8_scale_bpx"]

    series = [
        (rungs, "payload_bytes_per_px", "[Reference] GeoRVQ (bitpack + Zstd-19, 0.051–1.25 B/px)", "#f59e0b", "--", "D", 1.95, False, 0.92),
        (hyb, "land_bytes_per_px", "[Reference Hybrid] GeoRVQ 1.25 B + Chunk-PCA + LPCodec2", "#14b8a6", "--", "v", 1.9, False, 0.85),
        (curves["pca_r3_dist_opt"], "land_bytes_per_px", "[Pixel Baseline] Chunk-PCA 128² + LPCodec2 (R3: R=1..128, τ)", "#10b981", ":", "s", 1.65, False, 0.85),
        (add["chunk_dct_128_r3"], "land_bytes_per_px", "[Exp. 1a: Dist.-Opt] Chunk-DCT 128² + PCA + LPCodec2 (0 MB weights)", "#c026d3", "-", "p", 2.1, True, 0.96),
        (add["prog_interleaved_128"]["progressive_curve"], "land_bytes_per_px", "[Exp. 1b: Progressive] Interleaved (DCT ⊗ PCA) 128² + Chunk-PCA", "#a855f7", "-", ">", 1.85, True, 0.62),
        (add["lpc_georvq_lossless_wire"], "land_bytes_per_px", "[Exp. 2a: Lossless Wire] LPCodec2-Coded GeoRVQ (bit-exact rungs)", "#ea580c", "-", "o", 1.95, True, 0.92),
        (add["lpc_georvq_prog_hybrid"], "land_bytes_per_px", "[Exp. 2b: Progressive] LPCodec2-Mean GeoRVQ + Chunk-PCA + LPCodec2", "#2563eb", "-", "*", 2.15, True, 0.95),
    ]

    for stem, metric in [
        ("tessera_v11_add_exp_a_rell2.png", "rel_l2"),
        ("tessera_v11_add_exp_b_recall.png", "recall_k128"),
    ]:
        fig, ax = plt.subplots(figsize=(9.4, 5.8), dpi=180)
        for pts, xk, lbl, col, ls, mk, lw, filled, alp in series:
            s_pts = sorted(pts, key=lambda p: p[xk])
            xs = [p[xk] for p in s_pts]
            ys = [p[metric] for p in s_pts]
            ms = 6.2 if mk == "*" else 4.7
            ax.plot(xs, ys, ls=ls, marker=mk, ms=ms, mfc=(col if filled else "white"), color=col, lw=lw, alpha=alp, label=lbl)

        ax.axvline(0.0507, color="#f59e0b", ls=":", lw=0.95, alpha=0.75)
        ax.axvline(1.251, color="#d97706", ls=":", lw=1.1, alpha=0.8)

        ax.set_xscale("log")
        ax.set_xlim(0.010, 120.0)
        ax.set_xticks([0.015, 0.03, 0.06, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64])
        ax.set_xticklabels(["0.015", "0.03", "0.06", "0.125", "0.25", "0.5", "1", "2", "4", "8", "16", "32", "64 B/px"])
        ax.set_xlabel("Storage bytes / valid land pixel (log scale — lower is better; 16 B/px = 1 bit/element)")
        ax.grid(True, which="both", ls=":", lw=0.55, alpha=0.45, color="#94a3b8")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if metric == "rel_l2":
            ax.set_yscale("log")
            ax.set_ylim(0.0035, 1.15)
            ax.text(0.054, 0.76, "Zstd-19 GeoRVQ\nbase floor (0.051 B)", fontsize=7.2, color="#b45309")
            ax.text(1.33, 0.68, "GeoRVQ token\nceiling (1.25 B)", fontsize=7.4, color="#b45309", fontweight="bold")
            ax.axvline(ll_bpx, color="#7c3aed", ls=":", lw=1.0, alpha=0.75)
            ax.text(ll_bpx * 1.05, 0.008, f"Lossless\nLPCodec2\n({ll_bpx:.1f} B)", fontsize=7.2, color="#6d28d9")
            ax.set_ylabel("Mean relative L₂ error ||x̂ − x||₂ / ||x||₂ (log scale — lower is better)")
            ax.set_title(
                "Additional TESSERA v1.1 Experiments: Chunk-DCT + PCA & LPCodec2-Coded GeoRVQ (Relative L₂)",
                fontweight="bold",
            )
            ax.legend(loc="lower left", framealpha=0.93)
        else:
            ax.set_ylim(0.0, 1.04)
            ax.scatter([ll_bpx], [1.0], color="#7c3aed", marker="*", s=110, zorder=6, label=f"Lossless Int8+Scale + LPCodec2 ({ll_bpx:.1f} B/px)")
            ax.text(0.054, 0.24, "Zstd-19 GeoRVQ\nfloor (0.051 B)", fontsize=7.2, color="#b45309")
            ax.text(1.18, 0.465, "GeoRVQ ceiling\n(1.25 B/px)", fontsize=7.4, color="#b45309", fontweight="bold", ha="right")
            ax.set_ylabel("Non-local cosine similarity search Recall@10 (K=128 — higher is better)")
            ax.set_title(
                "Additional TESSERA v1.1 Experiments: Chunk-DCT + PCA & LPCodec2-Coded GeoRVQ (Recall@10)",
                fontweight="bold",
            )
            ax.legend(loc="upper left", framealpha=0.93)

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        save_light_and_dark_png(fig, OUT_DIR / stem)
        plt.close(fig)
        print(f"Saved {stem} (light & dark PNG+SVG)", flush=True)


ADD_RGB_COLUMNS: list[tuple[str, str, str]] = [
    ("georvq_hybrid", "[Ref.] GeoRVQ (Zstd-19)\n+ Chunk-PCA res.", "#f59e0b"),
    ("lpc_georvq_hybrid", "[Exp. 2] LPCodec2-GeoRVQ\n+ Prog. Chunk-PCA", "#2563eb"),
    ("chunk_dct_128", "[Exp. 1a] Chunk-DCT 128²\n+ PCA + LPCodec2", "#c026d3"),
    ("prog_dct_pca_128", "[Exp. 1b] Prog. (DCT ⊗ PCA)\n+ Chunk-PCA+LPCodec2", "#a855f7"),
    ("pca_undith", "[Baseline] Chunk-PCA 128²\n+ LPCodec2 (R3: R,τ)", "#10b981"),
]

ADD_TARGET_ROWS_BPX: list[tuple[float, str]] = [
    (0.03125, "~0.03 B/px\n(~0.002 b/el)\n(~4224×*)"),
    (0.0625, "~0.06 B/px\n(~0.004 b/el)\n(~2112×*)"),
    (0.25, "~0.25 B/px\n(~0.016 b/el)\n(~528×*)"),
    (1.0, "~1 B/px\n(~0.06 b/el)\n(~132×*)"),
    (4.0, "~4 B/px\n(~0.25 b/el)\n(~33×*)"),
    (16.0, "~16 B/px\n(~1.00 b/el)\n(~8.3×*)"),
    (32.0, "~32 B/px\n(~2.00 b/el)\n(~4.1×*)"),
]


def render_add_exp_rgb_table(data: dict[str, Any], *, render_only: bool = False) -> None:
    t0 = time.perf_counter()
    if not render_only:
        ensure_v11_georvq_artifacts()
    v11 = np.load(CACHE_DIR / "wi_driftless_v11_2019_2021.npz")
    emb20 = (v11["q"][1].astype(np.float32) * v11["s"][1][None, :, :]).transpose(1, 2, 0)
    r0, c0 = 160, 32
    bounds = rt.compute_locked_rgb_bounds(emb20)
    add_cache_pkl = CACHE_DIR / "wi_v11_add_exp_rgb_cache.pkl"

    if render_only and add_cache_pkl.exists():
        cell_data = pickle.loads(add_cache_pkl.read_bytes())
        print(f"Loaded cached additional-experiments RGB cells from {add_cache_pkl}", flush=True)
    else:
        prep = loc.prepare_nonlocal_recall_queries(emb20, n_queries=500, seed=20261226)
        src_norms = np.maximum(np.linalg.norm(emb20.reshape(-1, 128).astype(np.float64), axis=-1), 1e-6)
        cell_data: dict[tuple[int, int], Any] = {}

        # Reuse 0.0625..32.0 cells from wi_v11_rgb_table_cache.pkl if present
        old_pkl = CACHE_DIR / "wi_v11_rgb_table_cache.pkl"
        if old_pkl.exists():
            old_c = pickle.loads(old_pkl.read_bytes())
            max_oci = max(ci for _, ci in old_c.keys())
            if max_oci == 7:
                # old: 0=georvq, 1=chunk_dct, 2=prog_dct, 4=pca_undith
                col_map = {0: 0, 1: 2, 2: 3, 4: 4}
                for (ori, oci), val in old_c.items():
                    if oci in col_map:
                        cell_data[(ori + 1, col_map[oci])] = val

        def _score(ri: int, ci: int, bpx: float, rec: np.ndarray, tag: str) -> None:
            diff = (rec - emb20).reshape(-1, 128).astype(np.float64)
            rel_l2 = float(np.mean(np.linalg.norm(diff, axis=-1) / src_norms))
            r10 = float(loc.eval_nonlocal_recall10(rec, prep))
            terr = rt.terracing_pct(rec, emb20)
            cell_data[(ri, ci)] = (bpx, rel_l2, r10, terr, rec[r0 : r0 + 128, c0 : c0 + 128, :3].copy(), tag)
            print(
                f"  [AddExp RGB] row={ADD_TARGET_ROWS_BPX[ri][0]:7.5f} col={ci}: "
                f"{bpx:6.3f} B/px | relL2={rel_l2:.3f} | R@10={r10:.2f} | Terr={terr:5.2f}% {tag}",
                flush=True,
            )

        # Row 0 (0.03125 B/px): Reference GeoRVQ hits its 0.051 B/px base-chunk floor, while
        # 128x128 methods with lossless float32 pca_mean (~0.028 B/px) sit near their ~0.041 B/px floor;
        # quantizing 128x128 pca_mean at tau_mu=0.06 reaches ~0.031 B/px cleanly!
        cell_data[(0, 0)] = ("FLOOR", 0.0507)

        chunks20, freq20 = rv11.precompute_chunk_pca_128_4d(emb20[None, ...])
        chunks20_qmu = []
        for cd in chunks20:
            eb_m = lpcodec.encode(cd["mu_d"].astype(np.float32), tolerance=Tolerance.absolute(0.06), dither="none", num_threads=1)
            cd_q = dict(cd)
            cd_q["mu_len"] = len(eb_m)
            cd_q["mu_d"] = lpcodec.decode(eb_m, num_threads=1).astype(np.float64)
            chunks20_qmu.append(cd_q)
        land_px = int(np.isfinite(emb20[..., 0]).sum())
        best_d03 = None
        for nk in (120, 220, 340, 480, 650, 900):
            tb, rec4, _ = rv11.encode_chunk_dct_pca_128_4d((1, 512, 512, 128), chunks20_qmu, freq20, 4, 2.0e-2, nk)
            bpx = tb / land_px
            if best_d03 is None or abs(bpx - 0.03125) < abs(best_d03[0] - 0.03125):
                best_d03 = (bpx, rec4[0], nk)
        assert best_d03 is not None
        _score(0, 2, best_d03[0], best_d03[1], f"R=4,N={best_d03[2]}")

        need_prog_rows = [ADD_TARGET_ROWS_BPX[ri][0] for ri in range(len(ADD_TARGET_ROWS_BPX)) if (ri, 3) not in cell_data]
        if need_prog_rows:
            prog_res = rv11_rgb.eval_prog_dct_pca_targets_2020(emb20, [t for t, _ in ADD_TARGET_ROWS_BPX])
            for ri, (tbpx, _) in enumerate(ADD_TARGET_ROWS_BPX):
                if (ri, 3) not in cell_data:
                    bpx_p, rec_p, tag_p = prog_res[tbpx]
                    if tbpx < 0.04 and bpx_p > tbpx * 1.25:
                        cell_data[(ri, 3)] = ("FLOOR", bpx_p)
                    else:
                        _score(ri, 3, bpx_p, rec_p, tag_p)

        pca_blocks = rt.precompute_pca_blocks(emb20)
        tau_p03, got_p03, rec_p03 = rt.search_tau_for_target_bpx(
            0.03125, 0.2, 16.0, lambda t: rt.eval_pca_2020(emb20, pca_blocks, 1, t, "none", 8e-3)
        )
        if tau_p03 is None or got_p03 > 0.03125 * 1.25:
            cell_data[(0, 4)] = ("FLOOR", got_p03)
        else:
            assert rec_p03 is not None
            _score(0, 4, got_p03, rec_p03, "R=1")

        # Column 1 (`lpc_georvq_hybrid`) across all 7 rows (0.03125 .. 32.0 B/px)!
        dec_npz = np.load(CACHE_DIR / "wi_v11_lpc_georvq_decoded.npz")
        add_c = data["lpcodecd_v11"]["wi_additional_experiments"]["lpc_georvq_prog_hybrid"]
        bpx_by_stage = {p["stage"]: p["land_bytes_per_px"] for p in add_c}
        # Map <= 1.0 B/px rows to exact progressive rungs in the single-archive LPCodec2-GeoRVQ store:
        lpc_g_low = {
            0.03125: ("lpc_georvq_20_2_0_p0", "rec3d_20_2_0_p0", "20-2-0 (P0)"),
            0.0625: ("lpc_georvq_20_5_0_p1", "rec3d_20_5_0_p1", "20-5-0"),
            0.25: ("lpc_georvq_20_13_1_p1", "rec3d_20_13_1_p1", "20-13-1"),
            1.0: ("lpc_georvq_20_13_10_p1", "rec3d_20_13_10_p1", "20-13-10"),
        }
        rec20_base = dec_npz["rec3d_20_13_12_p1"][1].astype(np.float32)
        bpx_base_12 = bpx_by_stage["lpc_georvq_20_13_12_p1"]
        res20_lpc = (emb20 - rec20_base).astype(np.float32)
        res20_blocks = rt.precompute_pca_blocks(res20_lpc)
        hyb_r_by_t = {4.0: (12, 1e-3), 16.0: (48, 1e-3), 32.0: (128, 1e-3)}
        for ri, (tbpx, _) in enumerate(ADD_TARGET_ROWS_BPX):
            if tbpx in lpc_g_low:
                stg, k_arr, tag_g = lpc_g_low[tbpx]
                _score(ri, 1, bpx_by_stage[stg], dec_npz[k_arr][1].astype(np.float32), tag_g)
            else:
                r_c, btau = hyb_r_by_t[tbpx]
                tau_r, got_r, rec_r = rt.search_tau_for_target_bpx(
                    tbpx - bpx_base_12,
                    0.005,
                    3.0,
                    lambda t, rc=r_c, bt_=btau: rt.eval_pca_2020(res20_lpc, res20_blocks, rc, t, "none", bt_),
                )
                assert tau_r is not None and rec_r is not None
                _score(ri, 1, bpx_base_12 + got_r, rec20_base + rec_r, "+PCA res")

        add_cache_pkl.write_bytes(pickle.dumps(cell_data))
        print(f"Saved additional-experiments RGB cache to {add_cache_pkl}", flush=True)

    ncols = 1 + len(ADD_RGB_COLUMNS)
    nrows = len(ADD_TARGET_ROWS_BPX)
    cell_in = 2.02
    gap_in = 0.35
    left_in, right_in = 1.14, 0.16
    bottom_in, top_in = 0.14, 1.42
    fig_w = left_in + ncols * cell_in + (ncols - 1) * gap_in + right_in
    fig_h = bottom_in + nrows * cell_in + (nrows - 1) * gap_in + top_in

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.0})
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(fig_w, fig_h), dpi=165,
        gridspec_kw={
            "left": left_in / fig_w,
            "right": 1.0 - right_in / fig_w,
            "bottom": bottom_in / fig_h,
            "top": 1.0 - top_in / fig_h,
            "wspace": gap_in / cell_in,
            "hspace": gap_in / cell_in,
        },
    )
    fig.suptitle(
        "Additional TESSERA v1.1 Experiments — RGB ([ch0, ch1, ch2]) Visual Comparison: WI Driftless (2020, 100% Land)\n"
        "(* Compression ratio vs. published 132 B/px v1.1 int8+scale · 4× larger vs. 512 B/px FP32 · Outer red ticks = 128×128 chunk borders)",
        fontsize=10.3,
        fontweight="bold",
        y=0.989,
    )

    full_rgb = rt.apply_locked_rgb(emb20[:, :, :3], bounds)
    orig_zoom = rt.apply_locked_rgb(emb20[r0 : r0 + 128, c0 : c0 + 128, :3], bounds)
    yt_seam = [g - r0 - 0.5 for g in (128, 256, 384) if r0 < g < r0 + 128]
    xt_seam = [g - c0 - 0.5 for g in (128, 256, 384) if c0 < g < c0 + 128]

    for ri, (_tbpx, row_lbl) in enumerate(ADD_TARGET_ROWS_BPX):
        ax0 = axes[ri, 0]
        if ri == 0:
            ax0.imshow(full_rgb, interpolation="nearest")
            for g in (128, 256, 384):
                ax0.axhline(g - 0.5, color="#facc15", ls="--", lw=0.75, alpha=0.80)
                ax0.axvline(g - 0.5, color="#facc15", ls="--", lw=0.75, alpha=0.80)
            ax0.add_patch(plt.Rectangle((c0 - 0.5, r0 - 0.5), 128, 128, fill=False, edgecolor="#ef4444", linewidth=1.4))
            ax0.text(
                0.5, 1.20, "Reference Scene\n(v1.1 Int8+Scale)",
                transform=ax0.transAxes, ha="center", va="bottom", fontsize=8.7, fontweight="bold",
            )
            ax0.set_title("Full 512×512 · Red = Zoom\n132 B/px (8.25 b/el)", fontsize=6.9, pad=3.2, linespacing=1.18)
            ax0.set_xticks([])
            ax0.set_yticks([])
        else:
            ax0.imshow(orig_zoom, interpolation="nearest")
            ax0.set_title("132 B/px (8.25 b/el)\nRelL₂ 0 · R@10 1.00 · Exact", fontsize=6.9, pad=3.2, linespacing=1.18)
            ax0.set_xticks(xt_seam)
            ax0.set_yticks(yt_seam)
            ax0.set_xticklabels([])
            ax0.set_yticklabels([])
            ax0.tick_params(axis="both", which="both", length=3.2, width=1.1, color="#dc2626", top=True, right=True)
        for sp in ax0.spines.values():
            sp.set_edgecolor("#94a3b8")
            sp.set_linewidth(0.8)
        ax0.set_ylabel(row_lbl, fontsize=8.4, fontweight="bold", labelpad=6)

        for ci, (kind, col_lbl, col_hex) in enumerate(ADD_RGB_COLUMNS):
            ax = axes[ri, 1 + ci]
            if ri == 0:
                if kind == "georvq_hybrid":
                    ax.text(
                        0.5, 1.29, "[Ref.] GeoRVQ (Zstd-19)",
                        transform=ax.transAxes, ha="center", va="bottom", fontsize=8.4, fontweight="bold",
                        color="#f59e0b",
                    )
                    ax.text(
                        0.5, 1.20, "+ Chunk-PCA+LPCodec2",
                        transform=ax.transAxes, ha="center", va="bottom", fontsize=8.0, fontweight="bold",
                        color="#14b8a6",
                    )
                else:
                    ax.text(
                        0.5, 1.20, col_lbl,
                        transform=ax.transAxes, ha="center", va="bottom", fontsize=8.3, fontweight="bold",
                        color=col_hex,
                    )
            entry = cell_data[(ri, ci)]
            if isinstance(entry, tuple) and entry[0] == "FLOOR":
                fl = float(entry[1])
                ax.set_facecolor("#f1f5f9")
                ax.text(
                    0.5, 0.5,
                    f"—\nBase chunk floor\n({fl:.3f} B/px)",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=8.2, color="#64748b", linespacing=1.35,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(" ", fontsize=6.9, pad=3.2)
                for sp in ax.spines.values():
                    sp.set_edgecolor("#cbd5e1")
                    sp.set_linewidth(0.75)
                    sp.set_linestyle("--")
            else:
                bpx, rel_l2, r10, terr, crop_rec, tag = entry
                ax.imshow(rt.apply_locked_rgb(crop_rec, bounds), interpolation="nearest")
                ax.set_xticks(xt_seam)
                ax.set_yticks(yt_seam)
                ax.set_xticklabels([])
                ax.set_yticklabels([])
                ax.tick_params(axis="both", which="both", length=3.2, width=1.1, color="#dc2626", top=True, right=True)
                bpe = bpx / 16.0
                bpx_s = f"{bpx:.3f}" if bpx < 0.2 else (f"{bpx:.2f}" if bpx < 10.0 else f"{bpx:.1f}")
                bpe_s = f"{bpe:.3f}" if bpe < 0.05 else f"{bpe:.2f}"
                t_s = f"{terr:.2f}%" if terr < 1.0 else f"{terr:.1f}%"
                rl2_s = f"{rel_l2:.2f}" if rel_l2 >= 1.0 else f"{rel_l2:.3f}"
                tag_short = tag.replace("GeoRVQ ", "")
                if kind == "georvq_hybrid":
                    prefix = "[Hybrid] " if tag == "+PCA res" else f"[{tag_short}] "
                    border_col = "#14b8a6" if tag == "+PCA res" else "#f59e0b"
                    title_col = "#0f766e" if tag == "+PCA res" else "#b45309"
                elif kind == "lpc_georvq_hybrid":
                    prefix = "[Hybrid] " if tag == "+PCA res" else f"[{tag_short}] "
                    border_col = col_hex
                    title_col = col_hex
                elif kind in ("chunk_dct_128", "prog_dct_pca_128"):
                    prefix = "[Hybrid] " if tag == "+PCA res" else ""
                    border_col = col_hex
                    title_col = col_hex
                else:
                    prefix = ""
                    border_col = "#94a3b8"
                    title_col = col_hex
                ax.set_title(
                    f"{prefix}{bpx_s} B/px ({bpe_s} b/el)\nRelL₂ {rl2_s} · R@10 {r10:.2f} · T {t_s}",
                    fontsize=6.6,
                    pad=3.2,
                    linespacing=1.18,
                    color=title_col,
                )
                for sp in ax.spines.values():
                    sp.set_edgecolor(border_col)
                    sp.set_linewidth(1.2 if kind != "pca_undith" else 0.8)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_light_and_dark_png(fig, OUT_DIR / "tessera_v11_add_exp_rgb_wi.png")
    plt.close(fig)
    print(f"Saved tessera_v11_add_exp_rgb_wi (light & dark PNG+SVG) in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    data = json.loads(JSON_PATH.read_text())
    render_only = "--render-only" in sys.argv
    if not render_only:
        existing_dct = data["lpcodecd_v11"].pop("wi_dct_pca_curves", None)
        if existing_dct is None and "wi_additional_experiments" in data["lpcodecd_v11"]:
            prev = data["lpcodecd_v11"]["wi_additional_experiments"]
            existing_dct = {
                "chunk_dct_128_r3": prev["chunk_dct_128_r3"],
                "prog_interleaved_128": prev["prog_interleaved_128"],
                "key_operating_points": prev["key_operating_points"],
            }
        if existing_dct is None or "--recompute-dct" in sys.argv:
            existing_dct = rv11.compute_v11_dct_pca_curves()
        lpc_g = compute_lpc_georvq_curves(data)
        add_exp = dict(existing_dct)
        add_exp.update(lpc_g)
        data["lpcodecd_v11"]["wi_additional_experiments"] = add_exp
        JSON_PATH.write_text(json.dumps(data, indent=2) + "\n")
        print(f"Updated wi_additional_experiments in {JSON_PATH}", flush=True)

    render_add_exp_curves(data)
    render_add_exp_rgb_table(data, render_only=render_only)


if __name__ == "__main__":
    main()
