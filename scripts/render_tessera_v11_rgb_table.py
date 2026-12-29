#!/usr/bin/env python3
"""Render a full `B/px (b/el)` vs. compression-method RGB (`[ch0, ch1, ch2]`) visual
comparison table for `TESSERA v1.1` on `WI Driftless` (2020, 100% land), spanning
`~0.0625 B/px` (`~0.004 b/el`) up to `~32 B/px` (`~2.00 b/el`), with `GeoRVQ`
(`<= 1.25 B/px`) and its `GeoRVQ 1.25 B + Chunk-PCA + LPCodec2` hybrid extension
(`>= 4 B/px`) in the same column.

Outputs (light & GitHub dark PNG + SVG):
  - `docs/images/tessera_v11_rgb_comparison_wi.{png,svg}` & `-dark.{png,svg}`
"""

from __future__ import annotations

import io
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import bench_tessera_v2_case_study as bt  # noqa: E402
import exp_tessera_pca_locality_search as loc  # noqa: E402
import render_tessera_rgb_table as rt  # noqa: E402
import render_tessera_v11_comparison as rv11  # noqa: E402
from svg_theme import save_light_and_dark_png  # noqa: E402

CACHE_DIR = ROOT / "tmp" / "tessera_case_study"
JSON_PATH = ROOT / "docs" / "experiments" / "tessera_v2_case_study.json"
OUT_DIR = ROOT / "docs" / "images"

GEORVQ_BASE_BPX = 1.251

METHOD_COLUMNS: list[tuple[str, str, str]] = [
    ("georvq_hybrid", "GeoRVQ (≤1.25 B)\n+ Chunk-PCA res.", "#f59e0b"),
    ("rvq", "Multi-Stage RVQ\n(Tessera-VQ @ 1 B)", "#e11d48"),
    ("pca_undith", "Chunk-PCA 128² +\nLPCodec2 (R3: R,τ)", "#10b981"),
    ("pca_dith", "Chunk-PCA 128² +\nLPCodec2 (R2: Uncorr.)", "#059669"),
    ("direct_undith", "Direct LPCodec2\n(R3: K=128 Undith)", "#0284c7"),
    ("direct_dith", "Direct LPCodec2\n(R1: K=128 Indep.)", "#1d4ed8"),
]

TARGET_ROWS_BPX: list[tuple[float, str]] = [
    (0.0625, "~0.06 B/px\n(~0.004 b/el)\n(~2112×*)"),
    (0.25, "~0.25 B/px\n(~0.016 b/el)\n(~528×*)"),
    (1.0, "~1 B/px\n(~0.06 b/el)\n(~132×*)"),
    (4.0, "~4 B/px\n(~0.25 b/el)\n(~33×*)"),
    (16.0, "~16 B/px\n(~1.00 b/el)\n(~8.3×*)"),
    (32.0, "~32 B/px\n(~2.00 b/el)\n(~4.1×*)"),
]

GEORVQ_PURE_RUNGS: dict[float, tuple[str, float]] = {
    0.0625: ("20-2-0", 0.063),
    0.25: ("20-13-1", 0.217),
    1.0: ("20-13-9", 0.968),
}

HYB_PCA_R_BY_TARGET: dict[float, tuple[int, float]] = {
    4.0: (12, 1e-3),
    16.0: (48, 1e-3),
    32.0: (128, 1e-3),
}

PCA_R_BY_TARGET: dict[float, tuple[int, float]] = {
    0.0625: (1, 5e-3),
    0.25: (2, 5e-3),
    1.0: (6, 3e-3),
    4.0: (16, 1e-3),
    16.0: (48, 1e-3),
    32.0: (128, 1e-3),
}


def eval_rvq_v11_targets(emb: np.ndarray, targets: list[float]) -> dict[float, tuple[float, np.ndarray, str] | tuple[None, float, None]]:
    """Evaluate p=512 RVQ across k1 in {4, 20, 256} and S=1..36 to match targets from 0.0625 to 32 B/px."""
    h, w, d = emb.shape
    land_px = h * w
    candidates: list[tuple[float, np.ndarray, str]] = []

    for k1, s_max in ((4, 1), (20, 2), (256, 36)):
        fv = emb.reshape(-1, d).copy()
        acc = np.zeros((h, w, d), dtype=np.float32)
        kw: dict[str, Any] = {}
        for si in range(s_max):
            k = k1 if si == 0 else 256
            cb = bt.kmeans_fit(fv, min(k, fv.shape[0]), seed=42 + si, n_iter=15)
            iv = bt.assign_blocked(fv, cb)
            q, lo, hi = bt.quantize_codebook_uint8(cb[None])
            cb_r = bt.dequantize_codebook_uint8(q, lo, hi)[0]
            fv = (fv - cb_r[iv]).astype(np.float32)
            idx_plane = iv.reshape(h, w).astype(np.uint8)
            kw[f"q{si}"], kw[f"lo{si}"], kw[f"hi{si}"], kw[f"i{si}"] = q, lo, hi, idx_plane
            acc = acc + cb_r[idx_plane]
            s_now = si + 1
            est_bpx = s_now * 0.94
            if s_now <= 5 or any(abs(est_bpx - t) < 3.5 for t in targets):
                buf = io.BytesIO()
                np.savez_compressed(buf, **kw)
                bpx = len(buf.getvalue()) / land_px
                candidates.append((bpx, acc.copy(), f"p512,S={s_now},k1={k1}"))

    min_bpx = min(c[0] for c in candidates)
    out: dict[float, Any] = {}
    for tbpx in targets:
        best = min(candidates, key=lambda c: abs(c[0] - tbpx))
        if best[0] > tbpx * 1.25:
            out[tbpx] = (None, min_bpx, None)
        else:
            out[tbpx] = best
    return out


CHUNK_DCT_CFG_BY_TARGET: dict[float, tuple[int, float, int, int]] = {
    0.0625: (6, 1.5e-2, 300, 2_500),
    0.25: (16, 8.0e-3, 3_000, 20_000),
    1.0: (32, 4.5e-3, 20_000, 85_000),
    4.0: (56, 2.2e-3, 100_000, 340_000),
    16.0: (104, 1.2e-3, 450_000, 1_150_000),
}


def eval_prog_dct_pca_targets_2020(
    emb20: np.ndarray, targets: list[float]
) -> dict[float, tuple[float, np.ndarray, str]]:
    """Evaluate the single-archive 28-packet BFOS progressive `(DCT ⊗ PCA)` base (`<= 1.17 B/px`)
    plus `+ Chunk-PCA 128² + LPCodec2` residual (`>= 4 B/px`, identical residual schedule to GeoRVQ)."""
    jdata = json.loads(JSON_PATH.read_text())
    v11_j = jdata["lpcodecd_v11"]
    add_j = v11_j.get("wi_additional_experiments") or v11_j["wi_dct_pca_curves"]
    atoms_json = add_j["prog_interleaved_128"]["all_atoms"]
    r_blocks = rv11.PROG_R_BLOCKS
    f_shells = rv11.PROG_F_SHELLS
    sched = [(r_blocks.index(tuple(a["pca_block"])), f_shells.index(tuple(a["dct_shell"]))) for a in atoms_json]

    uu, vv = np.meshgrid(np.arange(128, dtype=np.int16), np.arange(128, dtype=np.int16), indexing="ij")
    ord_f = np.argsort((uu.astype(np.int32) ** 2 + vv.astype(np.int32) ** 2).ravel(), kind="mergesort")
    uu_f, vv_f = uu.ravel()[ord_f][:1024], vv.ravel()[ord_f][:1024]
    land_px = int(np.isfinite(emb20[..., 0]).sum())

    chks = []
    for r0 in range(0, 512, 128):
        for c0 in range(0, 512, 128):
            sub = emb20[r0 : r0 + 128, c0 : c0 + 128]
            valid = np.isfinite(sub[..., 0])
            fv = sub[valid].astype(np.float64)
            mu = fv.mean(axis=0).astype(np.float32)
            mu_eb = rv11.lpcodec.encode(mu, num_threads=1)
            mu_d = rv11.lpcodec.decode(mu_eb, num_threads=1).astype(np.float64)
            centered = fv - mu_d
            sig = max(1e-6, float(np.sqrt(np.mean(centered ** 2))))
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            q_raw = np.eye(128, dtype=np.float64)
            q_raw[: vt.shape[0]] = vt

            b_dec = np.zeros((32, 128), dtype=np.float64)
            b_bytes = []
            no = 0
            for rb0, rb1 in r_blocks:
                eb_b = rv11.lpcodec.encode(
                    np.ascontiguousarray(q_raw[rb0:rb1].astype(np.float32)),
                    tolerance=rv11.Tolerance.absolute(0.008),
                    dither="none",
                    preserve_zero_in_lossy=True,
                    num_threads=1,
                )
                b_bytes.append(len(eb_b))
                qd = rv11.lpcodec.decode(eb_b, num_threads=1).astype(np.float64)
                for i in range(rb1 - rb0):
                    v = qd[i].copy()
                    if no > 0:
                        v = v - b_dec[:no].T @ (b_dec[:no] @ v)
                    b_dec[no] = v / float(np.linalg.norm(v))
                    no += 1

            sc = np.zeros((32, 128, 128), dtype=np.float32)
            sc[:, valid] = (centered @ b_dec.T).T.astype(np.float32)
            dct_rad = rv11.dctn(sc, axes=(1, 2), norm="ortho")[:, uu_f, vv_f]
            tp = max(1e-4, 0.45 * sig)
            ab: dict[tuple[int, int], int] = {}
            arec: dict[tuple[int, int], np.ndarray] = {}
            for bi, (rb0, rb1) in enumerate(r_blocks):
                for fi, (f0, f1) in enumerate(f_shells):
                    tgt = dct_rad[rb0:rb1, f0:f1].astype(np.float32)
                    res = tgt.ravel()
                    if np.max(np.abs(res)) < tp:
                        ab[(bi, fi)] = 1
                        arec[(bi, fi)] = np.zeros_like(tgt)
                    else:
                        eb = rv11.lpcodec.encode(
                            np.ascontiguousarray(res),
                            tolerance=rv11.Tolerance.absolute(tp),
                            dither="none",
                            preserve_zero_in_lossy=False,
                            subchunk_shape=[min(len(res), 2048)],
                            num_threads=1,
                        )
                        ab[(bi, fi)] = len(eb)
                        arec[(bi, fi)] = rv11.lpcodec.decode(eb, num_threads=1).reshape(tgt.shape)
            chks.append({"mu_d": mu_d, "hb": len(mu_eb), "bb": b_bytes, "b_dec": b_dec, "ab": ab, "arec": arec})

    def _dec_prefix(ks: int) -> tuple[float, np.ndarray]:
        act = sched[:ks]
        mb = max(b for b, _ in act)
        r_end = r_blocks[mb][1]
        rec = np.empty_like(emb20)
        tb = 0
        idx = 0
        for r0 in range(0, 512, 128):
            for c0 in range(0, 512, 128):
                cd = chks[idx]
                idx += 1
                tb += cd["hb"] + sum(cd["bb"][: mb + 1]) + sum(cd["ab"][a] for a in act)
                dr = np.zeros((r_end, 1024), dtype=np.float32)
                for b, f in act:
                    dr[r_blocks[b][0] : r_blocks[b][1], f_shells[f][0] : f_shells[f][1]] = cd["arec"][(b, f)]
                d2 = np.zeros((r_end, 128, 128), dtype=np.float32)
                d2[:, uu_f, vv_f] = dr
                sr = rv11.idctn(d2, axes=(1, 2), norm="ortho")
                rec[r0 : r0 + 128, c0 : c0 + 128] = (
                    sr.reshape(r_end, -1).T.astype(np.float64) @ cd["b_dec"][:r_end] + cd["mu_d"]
                ).reshape(128, 128, 128).astype(np.float32)
        return tb / land_px, rec

    prefixes = [(ks, *_dec_prefix(ks)) for ks in range(1, len(sched) + 1)]
    bpx_base, rec_base = prefixes[-1][1], prefixes[-1][2]
    res_base = (emb20 - rec_base).astype(np.float32)
    prog_res_blocks = rt.precompute_pca_blocks(res_base)

    out: dict[float, tuple[float, np.ndarray, str]] = {}
    for tbpx in targets:
        if tbpx <= 1.5:
            ks, bpx, rec = min(prefixes, key=lambda p: abs(p[1] - tbpx))
            out[tbpx] = (bpx, rec, f"k={ks}/28")
        else:
            r_c, btau = HYB_PCA_R_BY_TARGET[tbpx]
            tau, got_res, rec_res = rt.search_tau_for_target_bpx(
                tbpx - bpx_base,
                0.005,
                3.0,
                lambda t, rc=r_c, bt_=btau: rt.eval_pca_2020(res_base, prog_res_blocks, rc, t, "none", bt_),
            )
            assert tau is not None and rec_res is not None
            out[tbpx] = (bpx_base + got_res, rec_base + rec_res, "+PCA res")
    return out


def eval_chunk_dct_128_target_2020(
    emb20: np.ndarray,
    chunks20: list[dict[str, Any]],
    freq20: tuple[np.ndarray, np.ndarray, np.ndarray],
    target_bpx: float,
) -> tuple[float, np.ndarray, str]:
    land_px = int(np.isfinite(emb20[..., 0]).sum())
    shape4 = (1, emb20.shape[0], emb20.shape[1], emb20.shape[2])
    if target_bpx >= 25.0:
        # At >= 25 B/px, all 128 * 16,383 = 2,097,024 modes are active; binary-search fixed_tau
        tau, got, rec = rt.search_tau_for_target_bpx(
            target_bpx,
            0.015,
            0.25,
            lambda t: (
                lambda res: (res[0] / land_px, res[1][0])
            )(rv11.encode_chunk_dct_pca_128_4d(shape4, chunks20, freq20, 128, 6.0e-4, 2_097_024, fixed_tau=t)),
        )
        assert tau is not None and rec is not None
        return got, rec, f"R=128,τ={tau:.3f}"

    r_c, btau, lo_n, hi_n = CHUNK_DCT_CFG_BY_TARGET[target_bpx]
    best: tuple[float, np.ndarray, int] | None = None
    best_diff = 1e18
    a, b = lo_n, hi_n
    for _ in range(12):
        mid = int(round(math.sqrt(a * b)))
        tb, rec4, _ = rv11.encode_chunk_dct_pca_128_4d(shape4, chunks20, freq20, r_c, btau, mid)
        bpx = tb / land_px
        diff = abs(bpx - target_bpx)
        if diff < best_diff:
            best_diff = diff
            best = (bpx, rec4[0], mid)
        if bpx < target_bpx:
            a = max(a + 1, mid)
        else:
            b = max(a, mid - 1)
        if best_diff <= max(0.002, 0.01 * target_bpx) or a >= b:
            break
    assert best is not None
    return best[0], best[1], f"R={r_c},N={best[2]//1000}k"


def main() -> None:
    t0 = time.perf_counter()
    cache_pkl = CACHE_DIR / "wi_v11_rgb_table_cache.pkl"
    if not ("--render-only" in sys.argv and cache_pkl.exists()):
        import render_tessera_v11_additional_experiments as r_add
        r_add.ensure_v11_georvq_artifacts()
    v11 = np.load(CACHE_DIR / "wi_driftless_v11_2019_2021.npz")
    q20 = v11["q"][1]
    s20 = v11["s"][1]
    emb20 = (q20.astype(np.float32) * s20[None, :, :]).transpose(1, 2, 0)  # (512, 512, 128)

    # Same 128x128 Wisconsin crop origin as Fig. 3(a) for direct visual consistency
    r0, c0 = 160, 32
    bounds = rt.compute_locked_rgb_bounds(emb20)

    if "--render-only" in sys.argv and cache_pkl.exists():
        raw_cells = pickle.loads(cache_pkl.read_bytes())
        max_ci = max(ci for _, ci in raw_cells.keys())
        if max_ci == 7:
            # Map 8-col cache back to the 6 baseline columns (dropping ci=1,2)
            cell_data = {}
            for (ri, oci), val in raw_cells.items():
                if oci == 0:
                    cell_data[(ri, 0)] = val
                elif oci >= 3:
                    cell_data[(ri, oci - 2)] = val
        elif max_ci == 6:
            cell_data = {}
            for (ri, oci), val in raw_cells.items():
                if oci == 0:
                    cell_data[(ri, 0)] = val
                elif oci >= 2:
                    cell_data[(ri, oci - 1)] = val
        else:
            cell_data = raw_cells
        print(f"Loaded cached baseline cell data from {cache_pkl}", flush=True)
    elif "--dct-only" in sys.argv and cache_pkl.exists():
        old_cells = pickle.loads(cache_pkl.read_bytes())
        max_old_ci = max(ci for _, ci in old_cells.keys())
        cell_data = {}
        if max_old_ci == 5:
            # Migrate 6-column cache -> 8-column cache (inserting chunk_dct_128 at ci=1, prog_dct_pca_128 at ci=2)
            for (ri, oci), val in old_cells.items():
                cell_data[(ri, 0 if oci == 0 else oci + 2)] = val
        elif max_old_ci == 6:
            # Migrate 7-column cache -> 8-column cache (inserting prog_dct_pca_128 at ci=2)
            for (ri, oci), val in old_cells.items():
                cell_data[(ri, oci if oci <= 1 else oci + 1)] = val
        else:
            cell_data = dict(old_cells)

        prep = loc.prepare_nonlocal_recall_queries(emb20, n_queries=500, seed=20261226)
        src_norms = np.maximum(np.linalg.norm(emb20.reshape(-1, 128).astype(np.float64), axis=-1), 1e-6)
        chunks20, freq20 = rv11.precompute_chunk_pca_128_4d(emb20[None, ...])
        targets = [t for t, _ in TARGET_ROWS_BPX]
        prog_by_target = eval_prog_dct_pca_targets_2020(emb20, targets)

        for ci, kind in ((1, "chunk_dct_128"), (2, "prog_dct_pca_128")):
            for ri, (tbpx, _rlbl) in enumerate(TARGET_ROWS_BPX):
                if kind == "chunk_dct_128":
                    got_bpx, rec, tag = eval_chunk_dct_128_target_2020(emb20, chunks20, freq20, tbpx)
                else:
                    got_bpx, rec, tag = prog_by_target[tbpx]
                diff = (rec - emb20).reshape(-1, 128).astype(np.float64)
                rel_l2 = float(np.mean(np.linalg.norm(diff, axis=-1) / src_norms))
                r10 = float(loc.eval_nonlocal_recall10(rec, prep))
                terr = rt.terracing_pct(rec, emb20)
                cell_data[(ri, ci)] = (got_bpx, rel_l2, r10, terr, rec[r0 : r0 + 128, c0 : c0 + 128, :3].copy(), tag)
                print(
                    f"  row={tbpx:6.4f} col={ci} ({kind:16s}): {got_bpx:6.3f} B/px ({got_bpx/16:6.4f} b/el) | "
                    f"relL2={rel_l2:.3f} | R@10={r10:.2f} | Terr={terr:5.2f}% {tag}",
                    flush=True,
                )
        cache_pkl.write_bytes(pickle.dumps(cell_data))
        print(f"Updated cell cache (preserving all 6 non-DCT columns) at {cache_pkl}", flush=True)
    else:
        g_rungs = np.load(CACHE_DIR / "wi_driftless_v11_2020_georvq_rungs.npz")
        rec_g_base = g_rungs["20-13-12"].astype(np.float32)
        res20 = (emb20 - rec_g_base).astype(np.float32)
        prep = loc.prepare_nonlocal_recall_queries(emb20, n_queries=500, seed=20261226)
        src_norms = np.maximum(np.linalg.norm(emb20.reshape(-1, 128).astype(np.float64), axis=-1), 1e-6)

        pca_blocks = rt.precompute_pca_blocks(emb20)
        hyb_pca_blocks = rt.precompute_pca_blocks(res20)
        chunks20, freq20 = rv11.precompute_chunk_pca_128_4d(emb20[None, ...])
        targets = [t for t, _ in TARGET_ROWS_BPX]
        rvq_by_target = eval_rvq_v11_targets(emb20, targets)
        prog_by_target = eval_prog_dct_pca_targets_2020(emb20, targets)

        cell_data: dict[tuple[int, int], Any] = {}

        def _score_store(ri: int, ci: int, kind: str, tbpx: float, bpx: float, rec: np.ndarray, tag: str = "") -> None:
            diff = (rec - emb20).reshape(-1, 128).astype(np.float64)
            rel_l2 = float(np.mean(np.linalg.norm(diff, axis=-1) / src_norms))
            r10 = float(loc.eval_nonlocal_recall10(rec, prep))
            terr = rt.terracing_pct(rec, emb20)
            cell_data[(ri, ci)] = (bpx, rel_l2, r10, terr, rec[r0 : r0 + 128, c0 : c0 + 128, :3].copy(), tag)
            print(
                f"  row={tbpx:6.4f} col={ci} ({kind:16s}): {bpx:6.3f} B/px ({bpx/16:6.4f} b/el) | "
                f"relL2={rel_l2:.3f} | R@10={r10:.2f} | Terr={terr:5.2f}% {tag}",
                flush=True,
            )

        for ci, (kind, _lbl, _col_hex) in enumerate(METHOD_COLUMNS):
            for ri, (tbpx, _rlbl) in enumerate(TARGET_ROWS_BPX):
                if kind == "georvq_hybrid":
                    if tbpx in GEORVQ_PURE_RUNGS:
                        rg, bpx = GEORVQ_PURE_RUNGS[tbpx]
                        _score_store(ri, ci, kind, tbpx, bpx, g_rungs[rg].astype(np.float32), f"GeoRVQ {rg}")
                    else:
                        r_c, btau = HYB_PCA_R_BY_TARGET[tbpx]
                        res_target = tbpx - GEORVQ_BASE_BPX
                        tau, got_res, rec_res = rt.search_tau_for_target_bpx(
                            res_target, 0.005, 3.0,
                            lambda t, rc=r_c, bt_=btau: rt.eval_pca_2020(res20, hyb_pca_blocks, rc, t, "none", bt_),
                        )
                        assert tau is not None and rec_res is not None
                        _score_store(ri, ci, kind, tbpx, GEORVQ_BASE_BPX + got_res, rec_g_base + rec_res, "+PCA res")
                elif kind == "chunk_dct_128":
                    got_bpx, rec_d, tag = eval_chunk_dct_128_target_2020(emb20, chunks20, freq20, tbpx)
                    _score_store(ri, ci, kind, tbpx, got_bpx, rec_d, tag)
                elif kind == "prog_dct_pca_128":
                    got_bpx, rec_p, tag = prog_by_target[tbpx]
                    _score_store(ri, ci, kind, tbpx, got_bpx, rec_p, tag)
                elif kind == "rvq":
                    entry = rvq_by_target[tbpx]
                    if entry[0] is None:
                        cell_data[(ri, ci)] = ("FLOOR", entry[1])
                        print(f"  row={tbpx:6.4f} col={ci} ({kind:13s}): FLOOR {entry[1]:.3f} B/px", flush=True)
                    else:
                        _score_store(ri, ci, kind, tbpx, entry[0], entry[1], entry[2])
                elif kind == "pca_undith":
                    r_c, btau = PCA_R_BY_TARGET[tbpx]
                    tau, got, rec = rt.search_tau_for_target_bpx(
                        tbpx, 0.005, 10.0,
                        lambda t, rc=r_c, bt_=btau: rt.eval_pca_2020(emb20, pca_blocks, rc, t, "none", bt_),
                    )
                    if tau is None:
                        cell_data[(ri, ci)] = ("FLOOR", got)
                        print(f"  row={tbpx:6.4f} col={ci} ({kind:13s}): FLOOR {got:.3f} B/px", flush=True)
                    else:
                        assert rec is not None
                        _score_store(ri, ci, kind, tbpx, got, rec, f"R={r_c}")
                elif kind == "pca_dith":
                    tau, got, rec = rt.search_tau_for_target_bpx(
                        tbpx, 0.01, 45.0,
                        lambda t: rt.eval_pca_2020(emb20, pca_blocks, 128, t, "auto", 1e-3),
                    )
                    if tau is None:
                        cell_data[(ri, ci)] = ("FLOOR", got)
                        print(f"  row={tbpx:6.4f} col={ci} ({kind:13s}): FLOOR {got:.3f} B/px", flush=True)
                    else:
                        assert rec is not None
                        _score_store(ri, ci, kind, tbpx, got, rec)
                elif kind == "direct_undith":
                    tau, got, rec = rt.search_tau_for_target_bpx(
                        tbpx, 0.01, 14.0,
                        lambda t: rt.eval_direct_2020(emb20, 128, t, "none"),
                    )
                    if tau is None:
                        cell_data[(ri, ci)] = ("FLOOR", got)
                        print(f"  row={tbpx:6.4f} col={ci} ({kind:13s}): FLOOR {got:.3f} B/px", flush=True)
                    else:
                        assert rec is not None
                        _score_store(ri, ci, kind, tbpx, got, rec)
                elif kind == "direct_dith":
                    tau, got, rec = rt.search_tau_for_target_bpx(
                        tbpx, 0.01, 60.0,
                        lambda t: rt.eval_direct_2020(emb20, 128, t, "auto"),
                    )
                    if tau is None:
                        cell_data[(ri, ci)] = ("FLOOR", got)
                        print(f"  row={tbpx:6.4f} col={ci} ({kind:13s}): FLOOR {got:.3f} B/px", flush=True)
                    else:
                        assert rec is not None
                        _score_store(ri, ci, kind, tbpx, got, rec)

        cache_pkl.write_bytes(pickle.dumps(cell_data))
        print(f"Saved cell cache to {cache_pkl}", flush=True)

    # Render square-cell grid matching Figures 3(a)-(b)
    ncols = 1 + len(METHOD_COLUMNS)
    nrows = len(TARGET_ROWS_BPX)
    cell_in = 1.98
    gap_in = 0.34
    left_in, right_in = 1.12, 0.14
    bottom_in, top_in = 0.14, 1.38
    fig_w = left_in + ncols * cell_in + (ncols - 1) * gap_in + right_in
    fig_h = bottom_in + nrows * cell_in + (nrows - 1) * gap_in + top_in

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), dpi=180)
    fig.subplots_adjust(
        left=left_in / fig_w,
        right=1.0 - right_in / fig_w,
        bottom=bottom_in / fig_h,
        top=1.0 - top_in / fig_h,
        wspace=gap_in / cell_in,
        hspace=gap_in / cell_in,
    )
    fig.suptitle(
        f"TESSERA v1.1 RGB Comparison — Wisconsin Driftless Area (2020, 100% Land, crop @ y={r0}..{r0+128}, x={c0}..{c0+128})\n"
        "([ch0, ch1, ch2] locked ground-truth RGB · *compression ratio vs. 132 B/px v1.1 int8+scale · outer red ticks mark 128×128 chunk seams)",
        fontsize=11.0,
        fontweight="bold",
        y=0.988,
    )

    full_rgb = rt.apply_locked_rgb(emb20[:, :, :3], bounds)
    orig_zoom = rt.apply_locked_rgb(emb20[r0 : r0 + 128, c0 : c0 + 128, :3], bounds)
    yt_seam = [g - r0 - 0.5 for g in (128, 256, 384) if r0 < g < r0 + 128]
    xt_seam = [g - c0 - 0.5 for g in (128, 256, 384) if c0 < g < c0 + 128]

    for ri, (_tbpx, row_lbl) in enumerate(TARGET_ROWS_BPX):
        ax0 = axes[ri, 0]
        if ri == 0:
            ax0.imshow(full_rgb, interpolation="nearest")
            for g in (128, 256, 384):
                ax0.axhline(g - 0.5, color="#facc15", ls="--", lw=0.75, alpha=0.80)
                ax0.axvline(g - 0.5, color="#facc15", ls="--", lw=0.75, alpha=0.80)
            ax0.add_patch(plt.Rectangle((c0 - 0.5, r0 - 0.5), 128, 128, fill=False, edgecolor="#ef4444", linewidth=1.4))
            ax0.text(
                0.5, 1.20, "Reference Scene\n(v1.1 Int8+Scale)",
                transform=ax0.transAxes, ha="center", va="bottom", fontsize=8.8, fontweight="bold",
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
        ax0.set_ylabel(row_lbl, fontsize=8.5, fontweight="bold", labelpad=6)

        for ci, (kind, col_lbl, col_hex) in enumerate(METHOD_COLUMNS):
            ax = axes[ri, 1 + ci]
            if ri == 0:
                if kind == "georvq_hybrid":
                    ax.text(
                        0.5, 1.29, "GeoRVQ (≤1.25 B)",
                        transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, fontweight="bold",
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
                        transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                        color=col_hex,
                    )
            entry = cell_data[(ri, ci)]
            if isinstance(entry, tuple) and entry[0] == "FLOOR":
                fl = float(entry[1])
                fl_s = f"{fl:.3f}" if fl < 0.2 else (f"{fl:.2f}" if fl < 10.0 else f"{fl:.1f}")
                ax.set_facecolor("#f1f5f9")
                ax.text(
                    0.5, 0.5,
                    f"—\nStructural floor\n({fl_s} B/px)",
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
                hyb_prefix = "[Hybrid] " if (kind in ("georvq_hybrid", "prog_dct_pca_128") and tag == "+PCA res") else ""
                if kind == "georvq_hybrid":
                    border_col = "#14b8a6" if tag == "+PCA res" else "#f59e0b"
                    title_col = "#0f766e" if tag == "+PCA res" else "#b45309"
                elif kind in ("chunk_dct_128", "prog_dct_pca_128"):
                    border_col = col_hex
                    title_col = col_hex
                else:
                    border_col = "#94a3b8"
                    title_col = col_hex
                ax.set_title(
                    f"{hyb_prefix}{bpx_s} B/px ({bpe_s} b/el)\nRelL₂ {rl2_s} · R@10 {r10:.2f} · T {t_s}",
                    fontsize=6.7,
                    pad=3.2,
                    linespacing=1.18,
                    color=title_col,
                )
                for sp in ax.spines.values():
                    sp.set_edgecolor(border_col)
                    sp.set_linewidth(1.2 if kind in ("georvq_hybrid", "chunk_dct_128", "prog_dct_pca_128") else 0.8)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_light_and_dark_png(fig, OUT_DIR / "tessera_v11_rgb_comparison_wi.png")
    plt.close(fig)
    print(f"Saved tessera_v11_rgb_comparison_wi (light & dark PNG+SVG) in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
