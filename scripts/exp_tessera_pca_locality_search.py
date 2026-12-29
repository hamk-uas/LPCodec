#!/usr/bin/env python3
"""Out-of-sample spatial & temporal locality search for Composable Zarr Group PCA + LPCodec2
on TESSERA v2 (`v2-2B-L` Matryoshka) embeddings.

Uses two 4-year (2021-2024) x 1024 x 1024 x 128 cubes in UTM32 (Europe), strictly disjoint in
continent, UTM zone, and years from the evaluation cubes (`WI Driftless` UTM15, `CA Delta` UTM10,
and `Cambridge UK` UTM31):
  1. `bavaria_1024_2021_2024` (Southern Bavaria farmland/forest/towns, 100.0% land, 4.19M pixel-years)
  2. `garda_alps_1024_2021_2024` (Lake Garda / Alpine-Po transition, 61.6% land / 38.4% water, 2.58M land pixel-years)

Every configuration encodes a self-contained Zarr Group of three LPCodec2-compressed arrays:
  - `scores`: rotated active principal-component scores (`[t_chunk, <=16, <=128, <=128]` chunks, `[1, 1, 64, 64]` sub-chunks)
  - `pca_basis`: per-(T_pca, S_pca, S_pca)-block `[r_active, 128]` orthonormal eigenvectors compressed by LPCodec2
  - `pca_mean`: per-(T_pca, S_pca, S_pca)-block `[128]` float32 channel mean compressed losslessly by LPCodec2
All three arrays are counted in `land_bytes_per_px` and in 64x64 parcel byte-range I/O.
"""

from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

try:
    import faiss  # type: ignore
except ImportError:
    faiss = None  # type: ignore
import lpcodec
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEARCH_DIR = ROOT / "tmp" / "tessera_pca_search"
OUT_JSON = ROOT / "docs" / "experiments" / "tessera_pca_locality_search.json"

SOURCE_COOP_V2_BUCKET = (
    "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/tessera/tessera/zarr/v2-2B-L~beta2"
)
SEARCH_CUBE_SPECS: dict[str, tuple[str, int, int, int, int]] = {
    "bavaria_1024_2021_2024": ("utm32", 0, 0, 32, 32),
    "garda_alps_1024_2021_2024": ("utm32", 4, 1, 32, 32),
}


def ensure_search_cube(name: str) -> Path:
    """Ensure out-of-sample European TESSERA v2 (`v2-2B-L~beta2`) 4x1024x1024x128 cube is cached locally."""
    out_p = SEARCH_DIR / f"{name}.npz"
    if out_p.exists():
        return out_p
    if name not in SEARCH_CUBE_SPECS:
        raise KeyError(f"Unknown search cube {name!r}; expected one of {sorted(SEARCH_CUBE_SPECS)}")
    import urllib.request
    import numcodecs

    SEARCH_DIR.mkdir(parents=True, exist_ok=True)
    zone, ry, rx, rin0, cin0 = SEARCH_CUBE_SPECS[name]
    blosc_i8 = numcodecs.Blosc.from_config({"cname": "zstd", "clevel": 3, "shuffle": 2})
    blosc_f4 = numcodecs.Blosc.from_config({"cname": "zstd", "clevel": 3, "shuffle": 1})

    def _http_range(url: str, start: int, end: int | None) -> bytes:
        hdr = f"bytes={start}-{end}" if end is not None else f"bytes={start}"
        for att in range(4):
            try:
                req = urllib.request.Request(url, headers={"Range": hdr})
                with urllib.request.urlopen(req, timeout=45) as r:
                    return r.read()
            except Exception:
                if att == 3:
                    raise
                time.sleep(0.8 * (att + 1))
        raise RuntimeError("unreachable")

    def _fetch_coalesced(url: str, items: list[tuple[int, int, int, int]]) -> list[tuple[int, int, bytes]]:
        if not items:
            return []
        items = sorted(items, key=lambda x: x[0])
        batches = []
        cur = [items[0]]
        cur_lo, cur_hi = items[0][0], items[0][0] + items[0][1]
        for it in items[1:]:
            off, ln = it[0], it[1]
            if off - cur_hi <= 65536 and (off + ln - cur_lo) <= 8_388_608:
                cur.append(it)
                cur_hi = max(cur_hi, off + ln)
            else:
                batches.append((cur_lo, cur_hi - 1, cur))
                cur = [it]
                cur_lo, cur_hi = off, off + ln
        batches.append((cur_lo, cur_hi - 1, cur))

        def _one(b: tuple[int, int, list[tuple[int, int, int, int]]]) -> list[tuple[int, int, bytes]]:
            lo, hi, sub = b
            buf = _http_range(url, lo, hi)
            return [(dr, dc, buf[off - lo : off - lo + ln]) for off, ln, dr, dc in sub]

        out: list[tuple[int, int, bytes]] = []
        with ThreadPoolExecutor(max_workers=24) as ex:
            for res in ex.map(_one, batches):
                out.extend(res)
        return out

    print(f"Downloading out-of-sample TESSERA v2 cube {name} from Source Cooperative...", flush=True)
    idx_nbytes = 128 * 128 * 16 + 4
    n_in = 32
    qs, ss = [], []
    for ti in (4, 5, 6, 7):  # 2021..2024
        emb_url = f"{SOURCE_COOP_V2_BUCKET}/{zone}/embeddings/c/{ti}/0/{ry}/{rx}"
        scl_url = f"{SOURCE_COOP_V2_BUCKET}/{zone}/scales/c/{ti}/{ry}/{rx}"
        e_idx = np.frombuffer(_http_range(emb_url, -idx_nbytes, None)[:-4], dtype="<u8").reshape(128, 128, 2)
        s_idx = np.frombuffer(_http_range(scl_url, -idx_nbytes, None)[:-4], dtype="<u8").reshape(128, 128, 2)
        q_out = np.zeros((128, 1024, 1024), dtype=np.int8)
        s_out = np.full((1024, 1024), np.nan, dtype=np.float32)
        s_items, e_items = [], []
        for dr in range(n_in):
            for dc in range(n_in):
                so, sl = int(s_idx[rin0 + dr, cin0 + dc, 0]), int(s_idx[rin0 + dr, cin0 + dc, 1])
                if so != 0xFFFFFFFFFFFFFFFF and sl > 0:
                    s_items.append((so, sl, dr, dc))
                eo, el = int(e_idx[rin0 + dr, cin0 + dc, 0]), int(e_idx[rin0 + dr, cin0 + dc, 1])
                if eo != 0xFFFFFFFFFFFFFFFF and el > 0:
                    e_items.append((eo, el, dr, dc))
        for dr, dc, raw in _fetch_coalesced(scl_url, s_items):
            blk = np.frombuffer(blosc_f4.decode(raw), dtype="<f4").reshape(32, 32)
            s_out[dr * 32 : (dr + 1) * 32, dc * 32 : (dc + 1) * 32] = np.where(np.isfinite(blk) & (blk > 0), blk, np.nan)
        for dr, dc, raw in _fetch_coalesced(emb_url, e_items):
            q_out[:, dr * 32 : (dr + 1) * 32, dc * 32 : (dc + 1) * 32] = np.frombuffer(blosc_i8.decode(raw), dtype=np.int8).reshape(128, 32, 32)
        qs.append(q_out)
        ss.append(s_out)
    np.savez(out_p, q=np.stack(qs, axis=0), scale=np.stack(ss, axis=0), years=np.array([2021, 2022, 2023, 2024]))
    return out_p


def load_search_cube(name: str) -> tuple[np.ndarray, int]:
    """Load `(4, 1024, 1024, 128)` float32 cube (`NaN` on water) from cached `int8 + scale`."""
    z = np.load(ensure_search_cube(name))
    q = z["q"]          # (T, 128, H, W) int8
    scl = z["scale"]    # (T, H, W) float32, NaN on water
    T, D, H, W = q.shape
    out = np.empty((T, H, W, D), dtype=np.float32)
    for t in range(T):
        valid = np.isfinite(scl[t]) & (scl[t] > 0.0)
        qt = np.transpose(q[t], (1, 2, 0)).astype(np.float32)
        ft = qt * scl[t][..., None]
        ft[~valid] = np.nan
        out[t] = ft
    land_px = int(np.sum(np.isfinite(out[..., 0])))
    return out, land_px


def prepare_nonlocal_recall_queries(emb_yr: np.ndarray, n_queries: int = 600, min_dist_px: int = 32, seed: int = 20261225):
    """Build exact cosine top-10 ground truth (`>= 320 m` away) with precomputed exclusion masks."""
    H, W, D = emb_yr.shape
    valid_mask = np.isfinite(emb_yr[..., 0])
    ys, xs = np.where(valid_mask)
    vecs = emb_yr[ys, xs].astype(np.float32, copy=True)
    norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    vecs_u = np.ascontiguousarray(vecs / norms)

    rng = np.random.default_rng(seed)
    q_sel = rng.choice(len(vecs_u), size=min(n_queries, len(vecs_u)), replace=False)

    # Map (y, x) -> compact valid index (-1 if invalid) so the radius-32 disk lookup is O(32^2) per query!
    idx_map = np.full((H, W), -1, dtype=np.int32)
    idx_map[ys, xs] = np.arange(len(vecs_u), dtype=np.int32)
    dy_grid, dx_grid = np.ogrid[-min_dist_px : min_dist_px + 1, -min_dist_px : min_dist_px + 1]
    disk_dy, disk_dx = np.where(dy_grid * dy_grid + dx_grid * dx_grid < min_dist_px * min_dist_px)
    disk_dy = disk_dy - min_dist_px
    disk_dx = disk_dx - min_dist_px

    excl_lists = []
    for src_i in q_sel:
        qy, qx = int(ys[src_i]), int(xs[src_i])
        ny = qy + disk_dy
        nx = qx + disk_dx
        in_b = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
        nbrs = idx_map[ny[in_b], nx[in_b]]
        excl_lists.append(nbrs[nbrs >= 0])

    sims = vecs_u[q_sel] @ vecs_u.T  # (Q, N) float32
    for qi, ex_idx in enumerate(excl_lists):
        sims[qi, ex_idx] = -2.0
    gt_top10 = np.argpartition(sims, -10, axis=1)[:, -10:]
    return ys, xs, q_sel, excl_lists, [set(int(v) for v in row) for row in gt_top10]


def eval_nonlocal_recall10(rec_yr: np.ndarray, prep) -> float:
    ys, xs, q_sel, excl_lists, gt_sets = prep
    vecs = rec_yr[ys, xs].astype(np.float32, copy=True)
    norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    vecs_u = np.ascontiguousarray(vecs / norms)
    sims = vecs_u[q_sel] @ vecs_u.T
    for qi, ex_idx in enumerate(excl_lists):
        sims[qi, ex_idx] = -2.0
    top10 = np.argpartition(sims, -10, axis=1)[:, -10:]
    hits = sum(sum(1 for int_v in row if int(int_v) in gt_sets[qi]) for qi, row in enumerate(top10))
    return hits / (10.0 * len(q_sel))


def precompute_rotated_blocks(
    emb_4d: np.ndarray,
    t_pca: int,
    s_pca: int,
    *,
    external_basis: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Fit `(mu, Q)` AND precompute rotated band-first `rot_bf` once per `(t_pca, s_pca, s_pca)` block."""
    T, H, W, D = emb_4d.shape
    coords = [
        (t0, r0, c0)
        for t0 in range(0, T, t_pca)
        for r0 in range(0, H, s_pca)
        for c0 in range(0, W, s_pca)
    ]

    def _fit_one(coord: tuple[int, int, int]) -> dict[str, Any] | None:
        t0, r0, c0 = coord
        patch = emb_4d[t0 : t0 + t_pca, r0 : r0 + s_pca, c0 : c0 + s_pca, :]
        water = ~np.isfinite(patch[..., 0])
        n_val = int(np.sum(~water))
        if n_val == 0:
            return None
        if external_basis is not None:
            mu, Q = external_basis
        else:
            pts = patch[~water].astype(np.float64)
            if len(pts) > 25000:
                rng = np.random.default_rng(1000003 + t0 * 997 + r0 * 31 + c0)
                pts = pts[rng.choice(len(pts), size=25000, replace=False)]
            mu = pts.mean(axis=0).astype(np.float32)
            centered = pts - mu
            if len(centered) >= 2:
                cov = (centered.T @ centered) / (len(centered) - 1)
                ev, eigvecs = np.linalg.eigh(cov)
                Q = eigvecs[:, np.argsort(ev)[::-1]].astype(np.float32)
            else:
                Q = np.eye(D, dtype=np.float32)
        clean = np.where(water[..., None], 0.0, patch - mu)
        rot = (clean @ Q).astype(np.float32)
        rot[water] = np.nan
        rot_bf = np.ascontiguousarray(np.transpose(rot, (0, 3, 1, 2)))
        abs_mx = np.max(np.where(np.isfinite(rot_bf), np.abs(rot_bf), 0.0), axis=(0, 2, 3))
        mean_b_fast = len(lpcodec.encode(mu, effort="fast", num_threads=1))
        return {
            "t0": t0, "r0": r0, "c0": c0,
            "mu": mu, "Q": Q, "water": water,
            "rot_bf": rot_bf, "abs_mx": abs_mx,
            "mean_b": mean_b_fast,
        }

    with ThreadPoolExecutor(max_workers=16) as pool:
        return [b for b in pool.map(_fit_one, coords) if b is not None]


def eval_pca_config(
    emb_4d: np.ndarray,
    land_px: int,
    blocks: list[dict[str, Any]],
    t_pca: int,
    s_pca: int,
    *,
    e_max: float,
    dither: str,
    t_chunk: int = 1,
    basis_emax: float | None = 1e-3,
    prune_inactive: bool = True,
    effort: str = "fast",
    recall_prep=None,
    recall_t_idx: int = 0,
) -> dict[str, Any]:
    T, H, W, D = emb_4d.shape
    rec_4d = np.full_like(emb_4d, np.nan, dtype=np.float32)
    tol_score = lpcodec.Tolerance.absolute(float(e_max))
    tol_basis = lpcodec.Tolerance.absolute(float(basis_emax)) if basis_emax is not None else None
    ch_hw = min(128, s_pca)
    sc_hw = min(64, s_pca)

    def _encode_block(blk: dict[str, Any]):
        t0, r0, c0 = blk["t0"], blk["r0"], blk["c0"]
        mu, Q, water, rot_bf = blk["mu"], blk["Q"], blk["water"], blk["rot_bf"]
        if dither == "none" and prune_inactive:
            nz = np.where(blk["abs_mx"] >= e_max)[0]
            r_act = int(nz[-1] + 1) if len(nz) > 0 else 0
        else:
            r_act = D

        mean_b = blk["mean_b"]
        if r_act == 0:
            rec_patch = np.where(water[..., None], np.nan, mu).astype(np.float32)
            return t0, r0, c0, 0, mean_b, 0, mean_b, rec_patch

        Q_rows = np.ascontiguousarray(Q[:, :r_act].T)
        if tol_basis is not None:
            q_enc = lpcodec.encode(Q_rows, tolerance=tol_basis, dither="none", effort=effort, num_threads=1)
            Q_dec = lpcodec.decode(q_enc, num_threads=1)
        else:
            q_enc = lpcodec.encode(Q_rows, effort=effort, num_threads=1)
            Q_dec = Q_rows
        basis_b = len(q_enc)

        score_b = 0
        roi_score_b = 0
        dec_bf = np.full((t_pca, r_act, s_pca, s_pca), np.nan, dtype=np.float32)
        for tc0 in range(0, t_pca, t_chunk):
            tc1 = min(tc0 + t_chunk, t_pca)
            for b0 in range(0, r_act, 16):
                b1 = min(b0 + 16, r_act)
                for y0 in range(0, s_pca, ch_hw):
                    y1 = min(y0 + ch_hw, s_pca)
                    for x0 in range(0, s_pca, ch_hw):
                        x1 = min(x0 + ch_hw, s_pca)
                        sub_arr = np.ascontiguousarray(rot_bf[tc0:tc1, b0:b1, y0:y1, x0:x1])
                        if not np.any(np.isfinite(sub_arr)):
                            continue
                        eb = lpcodec.encode(
                            sub_arr,
                            tolerance=tol_score,
                            nodata="nan",
                            subchunk_shape=[1, 1, min(sc_hw, y1 - y0), min(sc_hw, x1 - x0)],
                            dither=dither,
                            effort=effort,
                            num_threads=1,
                        )
                        score_b += len(eb)
                        dec_bf[tc0:tc1, b0:b1, y0:y1, x0:x1] = lpcodec.decode(eb, num_threads=1)
                        if tc0 == 0 and y0 == 0 and x0 == 0:
                            pdir = lpcodec.parse_chunk_directory(eb)
                            plan = lpcodec.plan_box_partial_decode(
                                pdir, [0, 0, 0, 0], [1, b1 - b0, min(64, y1 - y0), min(64, x1 - x0)]
                            )
                            roi_score_b += sum(ln for _, ln in plan.tile_byte_ranges) + 128

        dec_clean = np.where(np.isfinite(dec_bf), dec_bf, 0.0)
        rec_patch = (np.transpose(dec_clean, (0, 2, 3, 1)) @ Q_dec + mu).astype(np.float32)
        rec_patch[water] = np.nan
        return t0, r0, c0, score_b, basis_b + mean_b, r_act, roi_score_b + basis_b + mean_b, rec_patch

    tot_score_b = 0
    tot_basis_b = 0
    r_acts = []
    roi_samples = []

    if len(blocks) >= 4:
        with ThreadPoolExecutor(max_workers=18) as pool:
            for t0, r0, c0, sb, bb, ra, rb, rp in pool.map(_encode_block, blocks):
                tot_score_b += sb
                tot_basis_b += bb
                r_acts.append(ra)
                roi_samples.append(rb)
                rec_4d[t0 : t0 + t_pca, r0 : r0 + s_pca, c0 : c0 + s_pca, :] = rp
    else:
        for blk in blocks:
            t0, r0, c0 = blk["t0"], blk["r0"], blk["c0"]
            mu, Q, water, rot_bf = blk["mu"], blk["Q"], blk["water"], blk["rot_bf"]
            if dither == "none" and prune_inactive:
                nz = np.where(blk["abs_mx"] >= e_max)[0]
                r_act = int(nz[-1] + 1) if len(nz) > 0 else 0
            else:
                r_act = D
            mean_b = blk["mean_b"]
            Q_rows = np.ascontiguousarray(Q[:, :r_act].T)
            if r_act > 0:
                if tol_basis is not None:
                    q_enc = lpcodec.encode(Q_rows, tolerance=tol_basis, dither="none", effort=effort, num_threads=1)
                    Q_dec = lpcodec.decode(q_enc, num_threads=1)
                else:
                    q_enc = lpcodec.encode(Q_rows, effort=effort, num_threads=1)
                    Q_dec = Q_rows
                basis_b = len(q_enc)
            else:
                basis_b = 0
                Q_dec = Q_rows

            tasks = [
                (tc0, min(tc0 + t_chunk, t_pca), b0, min(b0 + 16, r_act), y0, min(y0 + ch_hw, s_pca), x0, min(x0 + ch_hw, s_pca))
                for tc0 in range(0, t_pca, t_chunk)
                for b0 in range(0, r_act, 16)
                for y0 in range(0, s_pca, ch_hw)
                for x0 in range(0, s_pca, ch_hw)
            ]

            def _do_chunk(tk):
                tc0, tc1, b0, b1, y0, y1, x0, x1 = tk
                sub_arr = np.ascontiguousarray(rot_bf[tc0:tc1, b0:b1, y0:y1, x0:x1])
                if not np.any(np.isfinite(sub_arr)):
                    return tk, 0, 0, None
                eb = lpcodec.encode(
                    sub_arr,
                    tolerance=tol_score,
                    nodata="nan",
                    subchunk_shape=[1, 1, min(sc_hw, y1 - y0), min(sc_hw, x1 - x0)],
                    dither=dither,
                    effort=effort,
                    num_threads=1,
                )
                roi_c = 0
                if tc0 == 0 and y0 == 0 and x0 == 0:
                    pdir = lpcodec.parse_chunk_directory(eb)
                    plan = lpcodec.plan_box_partial_decode(
                        pdir, [0, 0, 0, 0], [1, b1 - b0, min(64, y1 - y0), min(64, x1 - x0)]
                    )
                    roi_c = sum(ln for _, ln in plan.tile_byte_ranges) + 128
                return tk, len(eb), roi_c, lpcodec.decode(eb, num_threads=1)

            dec_bf = np.full((t_pca, r_act, s_pca, s_pca), np.nan, dtype=np.float32)
            sb = 0
            roi_sb = 0
            with ThreadPoolExecutor(max_workers=18) as pool:
                for tk, nb, rc, d_sub in pool.map(_do_chunk, tasks):
                    if d_sub is not None:
                        tc0, tc1, b0, b1, y0, y1, x0, x1 = tk
                        sb += nb
                        roi_sb += rc
                        dec_bf[tc0:tc1, b0:b1, y0:y1, x0:x1] = d_sub
            dec_clean = np.where(np.isfinite(dec_bf), dec_bf, 0.0)
            rec_patch = (np.transpose(dec_clean, (0, 2, 3, 1)) @ Q_dec + mu).astype(np.float32) if r_act > 0 else np.broadcast_to(mu, (t_pca, s_pca, s_pca, D)).copy()
            rec_patch[water] = np.nan
            rec_4d[t0 : t0 + t_pca, r0 : r0 + s_pca, c0 : c0 + s_pca, :] = rec_patch
            tot_score_b += sb
            tot_basis_b += basis_b + mean_b
            r_acts.append(r_act)
            roi_samples.append(roi_sb + basis_b + mean_b)

    valid_all = np.isfinite(emb_4d[..., 0])
    diff = (rec_4d[valid_all] - emb_4d[valid_all]).astype(np.float64)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    tot_b = tot_score_b + tot_basis_b
    res = {
        "e_max": e_max,
        "dither": dither,
        "land_bytes_per_px": round(tot_b / land_px, 3),
        "score_bytes_per_px": round(tot_score_b / land_px, 3),
        "basis_bytes_per_px": round(tot_basis_b / land_px, 3),
        "mean_r_active": round(float(np.mean(r_acts)), 1) if r_acts else 0.0,
        "roi64_all128_kb": round(float(np.median(roi_samples)) / 1000.0, 1) if roi_samples else 0.0,
        "rmse": round(rmse, 5),
    }
    if recall_prep is not None:
        res["recall_k128"] = round(eval_nonlocal_recall10(rec_4d[recall_t_idx], recall_prep), 4)
    return res


def interp_bpx_at_rmse(curve: list[dict[str, Any]], target_rmse: float) -> float | None:
    pts = sorted(curve, key=lambda d: d["rmse"])
    for i in range(len(pts) - 1):
        r0, r1 = pts[i]["rmse"], pts[i + 1]["rmse"]
        if r0 <= target_rmse <= r1 and r1 > r0:
            t = math.log(target_rmse / r0) / math.log(r1 / r0)
            b0, b1 = pts[i]["land_bytes_per_px"], pts[i + 1]["land_bytes_per_px"]
            return round(math.exp(math.log(b0) + t * math.log(b1 / b0)), 2)
    return None


def interp_bpx_at_recall(curve: list[dict[str, Any]], target_rec: float) -> float | None:
    pts = sorted(curve, key=lambda d: d["recall_k128"])
    for i in range(len(pts) - 1):
        y0, y1 = pts[i]["recall_k128"], pts[i + 1]["recall_k128"]
        if y0 <= target_rec <= y1 and y1 > y0:
            t = (target_rec - y0) / (y1 - y0)
            b0, b1 = pts[i]["land_bytes_per_px"], pts[i + 1]["land_bytes_per_px"]
            return round(math.exp(math.log(b0) + t * math.log(b1 / b0)), 2)
    return None


def main() -> None:
    t_start = time.perf_counter()
    print("Loading 4x1024x1024x128 search cubes...")
    bav, bav_px = load_search_cube("bavaria_1024_2021_2024")
    gar, gar_px = load_search_cube("garda_alps_1024_2021_2024")
    print(f"  bavaria: {bav.shape}, land_px={bav_px:,} | garda_alps: {gar.shape}, land_px={gar_px:,}")

    bav_prep = prepare_nonlocal_recall_queries(bav[2], n_queries=600, seed=20261225)
    gar_prep = prepare_nonlocal_recall_queries(gar[2], n_queries=600, seed=20261226)

    # Fit cross-region ("multi-biome") pooled PCA basis (30k samples from Bavaria + 30k from Garda/Alps)
    rng = np.random.default_rng(777)
    bav_v = bav[np.isfinite(bav[..., 0])]
    gar_v = gar[np.isfinite(gar[..., 0])]
    pool_pts = np.vstack([
        bav_v[rng.choice(len(bav_v), 25000, replace=False)],
        gar_v[rng.choice(len(gar_v), 25000, replace=False)],
    ]).astype(np.float64)
    mu_pool = pool_pts.mean(axis=0).astype(np.float32)
    c_pool = pool_pts - mu_pool
    ev_p, Q_p = np.linalg.eigh((c_pool.T @ c_pool) / (len(c_pool) - 1))
    Q_pool = Q_p[:, np.argsort(ev_p)[::-1]].astype(np.float32)

    # Part A: Full 1024x1024 spatial scale sweep (S in {32, 64, 128, 256, 512, 1024} + Cross-Region) on 2023 (1,048,576 px/site)
    # Part B: Full 4-year temporal scale sweep (T in {1, 2, 4} x S in {128, 256, 512}, t_chunk in {1, T}) on 4x512x512 (2021-2024)
    spatial_configs = [
        ("T=1, S=32 (0.32km)", 1, 32, 1, 1e-3, True, False),
        ("T=1, S=64 (0.64km)", 1, 64, 1, 1e-3, True, False),
        ("T=1, S=128 (1.28km)", 1, 128, 1, 1e-3, True, False),
        ("T=1, S=128 (lossless Q)", 1, 128, 1, None, True, False),
        ("T=1, S=256 (2.56km)", 1, 256, 1, 1e-3, True, False),
        ("T=1, S=256 (lossless Q)", 1, 256, 1, None, True, False),
        ("T=1, S=512 (5.12km)", 1, 512, 1, 1e-3, True, False),
        ("T=1, S=1024 (10.24km)", 1, 1024, 1, 1e-3, True, False),
        ("Cross-Region Pooled PCA", 1, 1024, 1, 1e-3, True, True),
    ]
    temporal_configs = [
        ("T=1, S=128 (t_chk=1)", 1, 128, 1, 1e-3, True, False),
        ("T=2, S=128 (t_chk=1)", 2, 128, 1, 1e-3, True, False),
        ("T=2, S=128 (t_chk=2)", 2, 128, 2, 1e-3, True, False),
        ("T=4, S=128 (t_chk=1)", 4, 128, 1, 1e-3, True, False),
        ("T=4, S=128 (t_chk=4)", 4, 128, 4, 1e-3, True, False),
        ("T=1, S=256 (t_chk=1)", 1, 256, 1, 1e-3, True, False),
        ("T=2, S=256 (t_chk=2)", 2, 256, 2, 1e-3, True, False),
        ("T=4, S=256 (t_chk=4)", 4, 256, 4, 1e-3, True, False),
        ("T=1, S=512 (t_chk=1)", 1, 512, 1, 1e-3, True, False),
        ("T=4, S=512 (t_chk=1)", 4, 512, 1, 1e-3, True, False),
        ("T=4, S=512 (t_chk=4)", 4, 512, 4, 1e-3, True, False),
    ]

    results_out: dict[str, Any] = {"spatial_1024": {}, "temporal_4yr_512": {}}

    def _run_suite(suite_label: str, cube_sub: np.ndarray, prep_sub, rec_t: int, cfg_list: list[tuple]) -> list[dict[str, Any]]:
        lpx_sub = int(np.sum(np.isfinite(cube_sub[..., 0])))
        print(f"\n=== {suite_label} ({cube_sub.shape}, land_px={lpx_sub:,}) ===")
        out_rows = []
        for label, tp, sp, tchk, b_emax, prune, use_pool in cfg_list:
            t_c = time.perf_counter()
            ext = (mu_pool, Q_pool) if use_pool else None
            blks = precompute_rotated_blocks(cube_sub, tp, sp, external_basis=ext)
            und_curve = [
                eval_pca_config(
                    cube_sub, lpx_sub, blks, tp, sp, e_max=em, dither="none",
                    t_chunk=tchk, basis_emax=b_emax, prune_inactive=prune, effort="fast",
                    recall_prep=prep_sub, recall_t_idx=rec_t,
                )
                for em in (0.04, 0.08, 0.14, 0.22, 0.35, 0.55, 0.80)
            ]
            dith_curve = [
                eval_pca_config(
                    cube_sub, lpx_sub, blks, tp, sp, e_max=em, dither="auto",
                    t_chunk=tchk, basis_emax=b_emax, prune_inactive=False, effort="fast",
                    recall_prep=prep_sub, recall_t_idx=rec_t,
                )
                for em in (0.05, 0.10)
            ]
            b_r04 = interp_bpx_at_rmse(und_curve, 0.040)
            b_r06 = interp_bpx_at_rmse(und_curve, 0.060)
            b_r09 = interp_bpx_at_rmse(und_curve, 0.090)
            b_r13 = interp_bpx_at_rmse(und_curve, 0.130)
            b_rec80 = interp_bpx_at_recall(und_curve, 0.80)
            b_rec60 = interp_bpx_at_recall(und_curve, 0.60)
            b_rec40 = interp_bpx_at_recall(und_curve, 0.40)
            d05 = dith_curve[0]
            print(
                f"  {label:25s} | Dith(.05): {d05['land_bytes_per_px']:5.2f}B (bas {d05['basis_bytes_per_px']:.2f}B, R@10={d05['recall_k128']:.3f}) "
                f"| Und @RMSE(.04/.06/.09/.13): {str(b_r04):>5s}/{str(b_r06):>5s}/{str(b_r09):>5s}/{str(b_r13):>5s} B "
                f"| @R@10(.80/.60/.40): {str(b_rec80):>5s}/{str(b_rec60):>5s}/{str(b_rec40):>5s} B "
                f"| ROI64: {und_curve[3]['roi64_all128_kb']:4.1f}kB ({time.perf_counter()-t_c:.1f}s)"
            )
            out_rows.append({
                "label": label,
                "t_pca": tp,
                "s_pca": sp,
                "t_chunk": tchk,
                "basis_emax": b_emax,
                "cross_region": use_pool,
                "dithered": dith_curve,
                "undithered": und_curve,
                "bpx_at_rmse": {"0.040": b_r04, "0.060": b_r06, "0.090": b_r09, "0.130": b_r13},
                "bpx_at_recall10": {"0.80": b_rec80, "0.60": b_rec60, "0.40": b_rec40},
            })
        return out_rows

    for sname, full_cube, prep_1024, seed_512 in [
        ("bavaria", bav, bav_prep, 20261227),
        ("garda_alps", gar, gar_prep, 20261228),
    ]:
        results_out["spatial_1024"][sname] = _run_suite(
            f"{sname} Spatial 1x1024x1024 (2023)", full_cube[2:3], prep_1024, 0, spatial_configs
        )
        cube_512 = np.ascontiguousarray(full_cube[:, 256:768, 256:768, :])
        prep_512 = prepare_nonlocal_recall_queries(cube_512[2], n_queries=600, seed=seed_512)
        results_out["temporal_4yr_512"][sname] = _run_suite(
            f"{sname} Temporal 4x512x512 (2021-2024)", cube_512, prep_512, 2, temporal_configs
        )

    results_out["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    OUT_JSON.write_text(json.dumps(results_out, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON} in {results_out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
