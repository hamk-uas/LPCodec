#!/usr/bin/env python3
"""Measure uncontended 1-thread (`1T`) and 18-thread (`Auto-MT`) compression & decompression
throughput (`MB/s`) vs. 13-stratum `GLOBAL-VOL` compression ratio across the 77-array
development corpus (`tmp/sample_data/`) for frozen `LPCodec2 v2.0.0` (`Fast`, `Default`, `Best`)
and external lossless & error-bounded codecs, and refresh `earthcompress_and_hpc_codecs.json`.

Writes:
  - `docs/experiments/dev_speed_pareto.json`
  - refreshes `lpcodecd-*`, `falcons-*`, and `sz3-abs` in `docs/experiments/earthcompress_and_hpc_codecs.json`
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import geozl
import imagecodecs
import lpcodec
from lpcodec import Dither, Tolerance
import numcodecs
from numcodecs import Blosc
import numpy as np
import pcodec
from pyfalcons import falcons, falconsAlgorithm, falconsConfig, falconsErrorBoundMode
import zstandard as zstd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from augment_dev_falcons_and_preproc import falcons_abs_timed, falcons_lossless_timed  # noqa: E402
from exp_earthcompress_and_hpc_codecs import (  # noqa: E402
    error_integrity,
    make_pde_field,
    run_geozl_linear,
    run_geozl_lossless,
    run_hdiff_zstd9,
    run_jpegls,
    run_lerc,
    run_openzl,
    run_quant_pco,
    run_safeguarded,
)
from volume_weights import attach_normalized_volume_weights  # noqa: E402

DEV_DIR = ROOT / "tmp" / "sample_data"
PARETO_JSON = ROOT / "docs" / "experiments" / "dev_speed_pareto.json"
EC_JSON = ROOT / "docs" / "experiments" / "earthcompress_and_hpc_codecs.json"
TOL_JSON = ROOT / "docs" / "experiments" / "corpus_tolerance_results.json"


def host_summary() -> str:
    cpu = platform.processor() or "x86_64 CPU"
    try:
        for ln in Path("/proc/cpuinfo").read_text().splitlines():
            if ln.startswith("model name"):
                cpu = ln.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    ncpu = os.cpu_count() or 1
    os_name = platform.platform()
    try:
        for ln in Path("/etc/os-release").read_text().splitlines():
            if ln.startswith("PRETTY_NAME="):
                os_name = ln.split("=", 1)[1].strip().strip('"')
                break
    except Exception:
        pass
    kern = platform.release()
    mem_gib = 0
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemTotal:"):
                mem_gib = round(int(ln.split()[1]) / (1024 * 1024))
                break
    except Exception:
        pass
    return f"{cpu} ({ncpu} logical CPUs, {platform.machine()}) | {os_name} (kernel {kern}) | {mem_gib} GiB RAM"


def run_sz3_imagecodecs(arr: np.ndarray, tol: float) -> tuple[int, np.ndarray, float, float] | None:
    if arr.dtype not in (np.float32, np.float64) or not (1 <= arr.ndim <= 4):
        return None
    work = np.ascontiguousarray(arr)
    try:
        t0 = time.perf_counter()
        enc = bytes(imagecodecs.sz3_encode(work, mode="abs", abs=float(tol)))
        t1 = time.perf_counter()
        dec = np.asarray(imagecodecs.sz3_decode(enc, shape=work.shape, dtype=work.dtype)).reshape(work.shape)
        t2 = time.perf_counter()
        return len(enc), dec, t1 - t0, t2 - t1
    except Exception:
        return None


def lpcodec2_encode_decode_tier(
    arr: np.ndarray,
    dmeta: dict[str, Any],
    sigma_arr: np.ndarray | None,
    tier: str,
    *,
    effort: str,
    num_threads: int,
    dithered: bool = True,
    force_uniform_sigma: bool = False,
) -> tuple[int, float, float]:
    raw_nd = dmeta.get("nodata")
    nd = np.nan if (isinstance(raw_nd, str) and raw_nd.lower() == "nan") else raw_nd
    se = dmeta.get("standard_error") or {}
    is_cplx = arr.dtype.kind == "c"
    is_exact = (
        tier == "lossless"
        or not se
        or se.get("kind") == "exact_discrete"
        or se.get("error_model") == "exact"
    )
    if is_exact:
        t0 = time.perf_counter()
        enc = lpcodec.encode(arr, nodata=nd, effort=effort, num_threads=num_threads)
        t1 = time.perf_counter()
        dec = lpcodec.decode(enc, as_complex=is_cplx, num_threads=num_threads)
        t2 = time.perf_counter()
        assert dec.shape == arr.shape and dec.dtype == arr.dtype
        return len(enc), t1 - t0, t2 - t1

    dith = 42 if dithered else "none"
    if tier in ("pm_0.25_sigma", "pm_0.50_sigma", "pm_1.00_sigma"):
        c_mul = {"pm_0.25_sigma": 0.25, "pm_0.50_sigma": 0.50, "pm_1.00_sigma": 1.00}[tier]
        if sigma_arr is not None and not force_uniform_sigma:
            sig_for_map = sigma_arr[..., np.newaxis] if (is_cplx and sigma_arr.ndim == arr.ndim) else sigma_arr
            t0 = time.perf_counter()
            enc = lpcodec.encode(
                arr,
                nodata=nd,
                noise_sigma_map=sig_for_map,
                step_over_sigma=2.0 * c_mul,
                nan_sigma_policy="lossless",
                dither=dith,
                effort=effort,
                num_threads=num_threads,
            )
            t1 = time.perf_counter()
            dec = lpcodec.decode(enc, as_complex=is_cplx, num_threads=num_threads)
            t2 = time.perf_counter()
            return len(enc), t1 - t0, t2 - t1

        sig_val = float(se.get("sigma_scalar") or 0.0)
        if sig_val <= 0.0 or not math.isfinite(sig_val):
            return lpcodec2_encode_decode_tier(
                arr, dmeta, None, "lossless", effort=effort, num_threads=num_threads, dithered=dithered
            )
        err_model = se.get("error_model", "additive")
        if err_model == "multiplicative":
            tol = Tolerance.relative_max_error(c_mul * sig_val)
            # Match `EncodeConfig::default()` (`DitherMode::Auto`), which keeps Relative undithered so tz strips cleanly
            dith_arg = Dither.auto() if dithered else "none"
        else:
            tol = Tolerance.from_noise_sigma(sig_val, step_over_sigma=2.0 * c_mul)
            dith_arg = dith
        t0 = time.perf_counter()
        enc = lpcodec.encode(arr, nodata=nd, tolerance=tol, dither=dith_arg, effort=effort, num_threads=num_threads)
        t1 = time.perf_counter()
        dec = lpcodec.decode(enc, as_complex=is_cplx, num_threads=num_threads)
        t2 = time.perf_counter()
        return len(enc), t1 - t0, t2 - t1

    if tier == "vq_crossover":
        vq_e = float(se.get("vq_crossover_max_error") or 0.0)
        if vq_e <= 0.0 or not math.isfinite(vq_e):
            return lpcodec2_encode_decode_tier(
                arr, dmeta, sigma_arr, "lossless", effort=effort, num_threads=num_threads, dithered=dithered
            )
        err_model = se.get("error_model", "additive")
        if sigma_arr is not None and not force_uniform_sigma:
            sig_ref = float(se.get("sigma_scalar") or se.get("sigma_median") or np.nanmedian(sigma_arr))
            scale = vq_e / max(sig_ref, 1e-30)
            sig_for_map = sigma_arr[..., np.newaxis] if (is_cplx and sigma_arr.ndim == arr.ndim) else sigma_arr
            t0 = time.perf_counter()
            enc = lpcodec.encode(
                arr,
                nodata=nd,
                noise_sigma_map=sig_for_map,
                step_over_sigma=2.0 * scale,
                nan_sigma_policy="lossless",
                dither=dith,
                effort=effort,
                num_threads=num_threads,
            )
            t1 = time.perf_counter()
            dec = lpcodec.decode(enc, as_complex=is_cplx, num_threads=num_threads)
            t2 = time.perf_counter()
            return len(enc), t1 - t0, t2 - t1
        if err_model == "multiplicative":
            tol = Tolerance.relative_max_error(vq_e)
            dith_arg = Dither.auto() if dithered else "none"
        else:
            tol = Tolerance.absolute(vq_e)
            dith_arg = dith
        t0 = time.perf_counter()
        enc = lpcodec.encode(arr, nodata=nd, tolerance=tol, dither=dith_arg, effort=effort, num_threads=num_threads)
        t1 = time.perf_counter()
        dec = lpcodec.decode(enc, as_complex=is_cplx, num_threads=num_threads)
        t2 = time.perf_counter()
        return len(enc), t1 - t0, t2 - t1

    raise ValueError(f"Unknown tier: {tier}")


def summarize_suite(rows: list[dict[str, Any]], weight_key: str) -> dict[str, Any]:
    raw_sum = sum(r["raw_bytes"] for r in rows)
    enc_sum = sum(r["bytes"] for r in rows)
    enc_s = sum(r["enc_s"] for r in rows)
    dec_s = sum(r["dec_s"] for r in rows)
    w_sum = sum(r[weight_key] for r in rows)
    gvol_cr = w_sum / sum(r[weight_key] * (r["bytes"] / r["raw_bytes"]) for r in rows)
    return {
        "n_datasets": len(rows),
        "raw_mb": round(raw_sum / 1e6, 4),
        "comp_bytes": int(enc_sum),
        "pool_cr": round(raw_sum / max(enc_sum, 1), 4),
        "gvol_cr": round(gvol_cr, 4),
        "gvol_saved_pct": round((1.0 - 1.0 / gvol_cr) * 100.0, 2),
        "enc_mb_s": round((raw_sum / 1e6) / max(enc_s, 1e-9), 2),
        "dec_mb_s": round((raw_sum / 1e6) / max(dec_s, 1e-9), 2),
    }


def main() -> None:
    host = host_summary()
    mt_threads = os.cpu_count() or 18
    print(f"Host: {host}")
    manifest = json.loads((DEV_DIR / "manifest.json").read_text(encoding="utf-8"))["datasets"]
    attach_normalized_volume_weights(manifest)

    # Pre-load all 77 arrays and companion sigma maps into RAM so disk I/O never pollutes timings
    loaded: list[dict[str, Any]] = []
    for d in manifest:
        arr = np.load(DEV_DIR / d["file"])
        se = d.get("standard_error") or {}
        sig_file = se.get("sigma_file")
        sig_arr = np.load(DEV_DIR / sig_file) if sig_file and (DEV_DIR / sig_file).exists() else None
        is_complex = str(d.get("dtype", "")).startswith("complex")
        loaded.append({
            "meta": d,
            "name": d["name"],
            "arr": arr,
            "sigma_arr": sig_arr,
            "is_complex": is_complex,
            "raw_bytes": int(arr.nbytes),
            "w_all": float(d["global_volume"]["weight_all"]),
            "w_scalar": float(d["global_volume"].get("weight_scalar", 0.0)),
        })

    # Warm up JIT / thread pool once before timing
    _w = lpcodec.encode(loaded[0]["arr"], num_threads=0)
    _ = lpcodec.decode(_w, num_threads=0)

    # =========================================================================
    # 1. LPCodec2 v2.0.0 Effort x Threads Matrix (All 77 Arrays + 73 Scalar)
    # =========================================================================
    print("\n=== 1. LPCODEC2 v2.0.0 EFFORT x THREADS MATRIX (77 ARRAYS & 73 SCALAR) ===")
    lp2_77: dict[str, Any] = {}
    lp2_73: dict[str, Any] = {}
    tiers_to_bench = [
        ("lossless", True),
        ("pm_0.25_sigma", True),
        ("pm_0.25_sigma_undith", False),
        ("pm_0.50_sigma", True),
        ("pm_1.00_sigma", True),
        ("vq_crossover", True),
    ]
    only_sec4 = "--only-sec4" in sys.argv[1:]
    if only_sec4 and PARETO_JSON.exists():
        prev_p = json.loads(PARETO_JSON.read_text(encoding="utf-8"))
        lp2_77 = prev_p["lpcodec2_77_all"]
        lp2_73 = prev_p["lpcodec2_73_scalar"]
    else:
        for tier_lbl, dith_flag in tiers_to_bench:
            base_tier = tier_lbl.replace("_undith", "")
            lp2_77[tier_lbl] = {}
            lp2_73[tier_lbl] = {}
            efforts = ["fast", "default", "best"] if base_tier in ("lossless", "pm_0.25_sigma") else ["default"]
            for eff in efforts:
                bytes_1t: dict[str, int] = {}
                for th_lbl, nth in [("1t", 1), ("mt", 0)]:
                    rows_all: list[dict[str, Any]] = []
                    rows_sc: list[dict[str, Any]] = []
                    for item in loaded:
                        nb, es, ds_t = lpcodec2_encode_decode_tier(
                            item["arr"],
                            item["meta"],
                            item["sigma_arr"],
                            base_tier,
                            effort=eff,
                            num_threads=nth,
                            dithered=dith_flag,
                        )
                        if th_lbl == "1t":
                            bytes_1t[item["name"]] = nb
                        else:
                            assert nb == bytes_1t[item["name"]], f"1T != MT byte drift on {item['name']} ({eff}, {tier_lbl})"
                        rec = {
                            "name": item["name"],
                            "raw_bytes": item["raw_bytes"],
                            "bytes": nb,
                            "enc_s": es,
                            "dec_s": ds_t,
                            "w_all": item["w_all"],
                            "w_scalar": item["w_scalar"],
                        }
                        rows_all.append(rec)
                        if not item["is_complex"]:
                            rows_sc.append(rec)
                    s77 = summarize_suite(rows_all, "w_all")
                    s73 = summarize_suite(rows_sc, "w_scalar")
                    key = f"{eff}-{th_lbl}"
                    lp2_77[tier_lbl][key] = s77
                    lp2_73[tier_lbl][key] = s73
                    print(
                        f"  77-arr {tier_lbl:20s} {key:10s}: GVol={s77['gvol_cr']:6.2f}x | "
                        f"{s77['enc_mb_s']:6.1f} / {s77['dec_mb_s']:6.1f} MB/s  "
                        f"(73-scalar: GVol={s73['gvol_cr']:5.2f}x, {s73['enc_mb_s']:6.1f}/{s73['dec_mb_s']:6.1f} MB/s)"
                    )


    # =========================================================================
    # 2. Refresh External Lossless Suite (1T + MT for Blosc2 & Falcons)
    # =========================================================================
    skip_ec = ("--skip-ec-refresh" in sys.argv[1:]) or ("--only-sec4" in sys.argv[1:])
    ec_doc = json.loads(EC_JSON.read_text(encoding="utf-8"))
    scalar_items = [it for it in loaded if not it["is_complex"]]
    by_name_item = {it["name"]: it for it in scalar_items}

    if skip_ec and PARETO_JSON.exists():
        prev_pareto = json.loads(PARETO_JSON.read_text(encoding="utf-8"))
        p_bbit_mt = prev_pareto["lossless_73_external"]["blosc-bitshf-mt"]
        p_bbyte_mt = prev_pareto["lossless_73_external"]["blosc-byteshf-mt"]
        print("\n=== 2 & 3. SKIPPING EC REFRESH (--skip-ec-refresh) ===")
    else:
        print("\n=== 2. EXTERNAL LOSSLESS PARETO SUITE (73 SCALAR ARRAYS) ===")
        numcodecs.blosc.set_nthreads(mt_threads)
        blosc_bit_mt = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
        blosc_byte_mt = Blosc(cname="zstd", clevel=3, shuffle=Blosc.SHUFFLE)
        bbit_mt_rows, bbyte_mt_rows = [], []
        for item in scalar_items:
            arr = np.ascontiguousarray(item["arr"])
            for codec, acc in [(blosc_bit_mt, bbit_mt_rows), (blosc_byte_mt, bbyte_mt_rows)]:
                t0 = time.perf_counter()
                bb = bytes(codec.encode(arr))
                t1 = time.perf_counter()
                _ = codec.decode(bb)
                t2 = time.perf_counter()
                acc.append({
                    "name": item["name"],
                    "raw_bytes": item["raw_bytes"],
                    "bytes": len(bb),
                    "enc_s": t1 - t0,
                    "dec_s": t2 - t1,
                    "w_scalar": item["w_scalar"],
                })
        numcodecs.blosc.set_nthreads(1)
        p_bbit_mt = summarize_suite(bbit_mt_rows, "w_scalar")
        p_bbyte_mt = summarize_suite(bbyte_mt_rows, "w_scalar")

        falc_1t_rows, falc_mt_rows = [], []
        for item in scalar_items:
            for omp, acc in [(False, falc_1t_rows), (True, falc_mt_rows)]:
                r = falcons_lossless_timed(item["arr"], openmp=omp)
                if r is not None:
                    acc.append({
                        "name": item["name"],
                        "raw_bytes": item["raw_bytes"],
                        "bytes": r[0],
                        "enc_s": r[1],
                        "dec_s": r[2],
                        "w_scalar": item["w_scalar"],
                    })

        for drow in ec_doc["lossless_per_dataset"]:
            it = by_name_item[drow["name"]]
            nd = np.nan if it["meta"].get("nodata") == "nan" else it["meta"].get("nodata")
            for cid, nth in [("lpcodecd-1t", 1), ("lpcodecd-mt", 0)]:
                t0 = time.perf_counter()
                lb = lpcodec.encode(it["arr"], nodata=nd, num_threads=nth)
                t1 = time.perf_counter()
                ld = lpcodec.decode(lb, num_threads=nth)
                t2 = time.perf_counter()
                assert np.array_equal(ld, it["arr"], equal_nan=True)
                drow["results"][cid] = {"bytes": len(lb), "enc_s": t1 - t0, "dec_s": t2 - t1}

        for cid, csum in list(ec_doc["lossless_summary"].items()):
            if cid in ("falcons-1t", "falcons-mt"):
                continue
            covered = [r for r in ec_doc["lossless_per_dataset"] if cid in r["results"]]
            if not covered:
                continue
            raw_sum = sum(r["raw_bytes"] for r in covered)
            enc_sum = sum(r["results"][cid]["bytes"] for r in covered)
            lp_sum = sum(r["results"]["lpcodecd-1t"]["bytes"] for r in covered)
            enc_s = sum(r["results"][cid]["enc_s"] for r in covered)
            dec_s = sum(r["results"][cid]["dec_s"] for r in covered)
            w_sum = sum(r["gvol_weight"] for r in covered)
            gv_cr = w_sum / sum(r["gvol_weight"] * (r["results"][cid]["bytes"] / r["raw_bytes"]) for r in covered)
            gv_lp_cr = w_sum / sum(r["gvol_weight"] * (r["results"]["lpcodecd-1t"]["bytes"] / r["raw_bytes"]) for r in covered)
            ec_doc["lossless_summary"][cid] = {
                "n_datasets": len(covered),
                "raw_mb": raw_sum / 1e6,
                "weighted_cr": raw_sum / max(enc_sum, 1),
                "lpcodecd_matched_weighted_cr": raw_sum / max(lp_sum, 1),
                "gvol_cr": gv_cr,
                "lpcodecd_matched_gvol_cr": gv_lp_cr,
                "gvol_saved_pct": (1.0 - 1.0 / gv_cr) * 100.0,
                "enc_mb_s": (raw_sum / 1e6) / max(enc_s, 1e-9),
                "dec_mb_s": (raw_sum / 1e6) / max(dec_s, 1e-9),
            }

        lp_bytes_map = {r["name"]: r["results"]["lpcodecd-1t"]["bytes"] for r in ec_doc["lossless_per_dataset"]}
        for cid, frows in [("falcons-1t", falc_1t_rows), ("falcons-mt", falc_mt_rows)]:
            raw_sum = sum(r["raw_bytes"] for r in frows)
            enc_sum = sum(r["bytes"] for r in frows)
            lp_sum = sum(lp_bytes_map[r["name"]] for r in frows)
            w_sum = sum(r["w_scalar"] for r in frows)
            gv_cr = w_sum / sum(r["w_scalar"] * (r["bytes"] / r["raw_bytes"]) for r in frows)
            gv_lp_cr = w_sum / sum(r["w_scalar"] * (lp_bytes_map[r["name"]] / r["raw_bytes"]) for r in frows)
            ec_doc["lossless_summary"][cid] = {
                "n_datasets": len(frows),
                "raw_mb": raw_sum / 1e6,
                "weighted_cr": raw_sum / max(enc_sum, 1),
                "lpcodecd_matched_weighted_cr": raw_sum / max(lp_sum, 1),
                "gvol_cr": gv_cr,
                "lpcodecd_matched_gvol_cr": gv_lp_cr,
                "gvol_saved_pct": (1.0 - 1.0 / gv_cr) * 100.0,
                "enc_mb_s": (raw_sum / 1e6) / max(sum(r["enc_s"] for r in frows), 1e-9),
                "dec_mb_s": (raw_sum / 1e6) / max(sum(r["dec_s"] for r in frows), 1e-9),
            }

        print("\n=== 3. REFRESHING PDE TESTBED & 15 BOUNDED-ERROR DATASETS ===")
        pde = make_pde_field()
        pde_tau = 0.005
        pde_by_codec = {r["codec"]: r for r in ec_doc["pde_testbed"]}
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
            st = error_integrity(pde, ed, pde_tau, None)
            pde_by_codec[cid] = {
                "codec": cid,
                "bytes": len(eb),
                "ratio": pde.nbytes / len(eb),
                "enc_mb_s": (pde.nbytes / 1e6) / max(t1 - t0, 1e-9),
                "dec_mb_s": (pde.nbytes / 1e6) / max(t2 - t1, 1e-9),
                **st,
            }
        sz3_pde = run_sz3_imagecodecs(pde, pde_tau)
        if sz3_pde is not None:
            nb, rec, es, ds_t = sz3_pde
            st = error_integrity(pde, rec, pde_tau, None)
            pde_by_codec["sz3-abs"] = {
                "codec": "sz3-abs",
                "bytes": nb,
                "ratio": pde.nbytes / nb,
                "enc_mb_s": (pde.nbytes / 1e6) / max(es, 1e-9),
                "dec_mb_s": (pde.nbytes / 1e6) / max(ds_t, 1e-9),
                **st,
            }
        ec_doc["pde_testbed"] = list(pde_by_codec.values())

        for rcase in ec_doc["real_bounded_error"]:
            it = by_name_item[rcase["name"]]
            arr = it["arr"]
            nd_raw = rcase["nodata"]
            nd = np.nan if nd_raw == "nan" else nd_raw
            tau = float(rcase["tau"])
            for cid, dith, pzl, nth in [
                ("lpcodecd-subdith", 42, False, 1),
                ("lpcodecd-subdith-mt", 42, False, 0),
                ("lpcodecd-near-zero", 42, True, 1),
                ("lpcodecd-undithered", "none", False, 1),
                ("lpcodecd-undithered-mt", "none", False, 0),
            ]:
                t0 = time.perf_counter()
                eb = lpcodec.encode(
                    arr,
                    nodata=nd,
                    tolerance=Tolerance.absolute(tau),
                    dither=dith,
                    preserve_zero_in_lossy=pzl,
                    num_threads=nth,
                )
                t1 = time.perf_counter()
                ed = lpcodec.decode(eb, num_threads=nth)
                t2 = time.perf_counter()
                st = error_integrity(arr, ed, tau, nd_raw)
                rcase["codecs"][cid] = {
                    "bytes": len(eb),
                    "ratio": arr.nbytes / len(eb),
                    "enc_mb_s": (arr.nbytes / 1e6) / max(t1 - t0, 1e-9),
                    "dec_mb_s": (arr.nbytes / 1e6) / max(t2 - t1, 1e-9),
                    **st,
                }
            if arr.dtype in (np.float32, np.float64) and 1 <= arr.ndim <= 4:
                sz_in = np.where(np.isnan(arr), 0.0, arr) if nd_raw == "nan" else arr
                sz_r = run_sz3_imagecodecs(sz_in, tau)
                if sz_r is not None:
                    nb, rec, es, ds_t = sz_r
                    st = error_integrity(arr, rec, tau, nd_raw)
                    rcase["codecs"]["sz3-abs"] = {
                        "bytes": nb,
                        "ratio": arr.nbytes / nb,
                        "enc_mb_s": (arr.nbytes / 1e6) / max(es, 1e-9),
                        "dec_mb_s": (arr.nbytes / 1e6) / max(ds_t, 1e-9),
                        **st,
                    }
                try:
                    sg_sz = run_safeguarded(
                        arr,
                        lambda a, _t=tau: bytes(imagecodecs.sz3_encode(np.where(np.isnan(a), 0.0, a), mode="abs", abs=float(_t))),
                        lambda b, _s=arr.shape, _d=arr.dtype: imagecodecs.sz3_decode(b, shape=_s, dtype=_d),
                        tau,
                        nd_raw,
                    )
                    nb, rec, es, ds_t = sg_sz
                    st = error_integrity(arr, rec, tau, nd_raw)
                    rcase["codecs"]["sg-sz3-abs"] = {
                        "bytes": nb,
                        "ratio": arr.nbytes / nb,
                        "enc_mb_s": (arr.nbytes / 1e6) / max(es, 1e-9),
                        "dec_mb_s": (arr.nbytes / 1e6) / max(ds_t, 1e-9),
                        **st,
                    }
                except Exception:
                    pass
            cs = rcase["codecs"]
            print(
                f"  {rcase['name']:26s} (tau={tau}): "
                f"LP2_d={cs['lpcodecd-subdith']['ratio']:.2f}x "
                f"LP2_u={cs['lpcodecd-undithered']['ratio']:.2f}x "
                f"GeoZL={cs.get('geozl-med-entropy-linear', {}).get('ratio', 0):.2f}x "
                f"SPERR={cs.get('sperr-pwe', {}).get('ratio', 0):.2f}x "
                f"SZ3={cs.get('sz3-abs', {}).get('ratio', 0):.2f}x"
            )

        ec_doc["versions"]["lpcodec"] = lpcodec.__version__
        EC_JSON.write_text(json.dumps(ec_doc, indent=2) + "\n", encoding="utf-8")
        print(f"Refreshed {EC_JSON}")

    # =========================================================================
    # 4. Calibrated ±0.25σ Scalar Dev-Corpus Speed vs. Ratio Pareto Suite
    # =========================================================================
    print("\n=== 4. CALIBRATED ±0.25σ DEV-CORPUS PARETO SUITE (EXTERNAL CODECS) ===")
    ext_025_acc: dict[str, list[dict[str, Any]]] = {
        "quant-pco-1t": [],
        "geozl-med-linear-1t": [],
        "geozl-planar-linear-1t": [],
        "sg-falcons-1t": [],
        "falcons-abs-1t": [],
        "falcons-abs-mt": [],
        "sg-sz3-1t": [],
        "sg-sperr-1t": [],
        "lerc-1t": [],
        "sg-zfp-1t": [],
    }
    for item in scalar_items:
        arr = item["arr"]
        dmeta = item["meta"]
        raw_nd = dmeta.get("nodata")
        nd_raw = "nan" if isinstance(raw_nd, str) and raw_nd.lower() == "nan" else raw_nd
        se = dmeta.get("standard_error") or {}
        if se.get("error_model") == "multiplicative":
            continue
        is_exact = (
            not se
            or se.get("kind") == "exact_discrete"
            or se.get("error_model") == "exact"
        )
        sig_arr = item["sigma_arr"]
        if sig_arr is not None:
            pos = sig_arr[np.isfinite(sig_arr) & (sig_arr > 0)]
            sig_scalar = float(np.median(pos)) if pos.size else 0.0
        else:
            sig_scalar = float(se.get("sigma_scalar") or 0.0)
        tau = 0.0 if (is_exact or sig_scalar <= 0.0 or not math.isfinite(sig_scalar)) else 0.25 * sig_scalar
        if arr.dtype.kind in ("i", "u") and math.floor(tau) < 1:
            tau = 0.0

        def add_pt(k: str, nb: int, es: float, ds_t: float) -> None:
            ext_025_acc[k].append({
                "name": item["name"],
                "raw_bytes": item["raw_bytes"],
                "bytes": int(nb),
                "enc_s": float(es),
                "dec_s": float(ds_t),
                "w_scalar": item["w_scalar"],
            })

        # 1. Quant + Pcodec-8 (falls back to Pcodec-8 lossless when tau == 0)
        if arr.dtype.itemsize in (2, 4, 8) and arr.dtype.kind in ("i", "u", "f"):
            if tau <= 0.0:
                flat = np.ascontiguousarray(arr).reshape(-1)
                t0 = time.perf_counter()
                pb = bytes(pcodec.standalone.simple_compress(flat, pcodec.ChunkConfig(compression_level=8)))
                t1 = time.perf_counter()
                _ = pcodec.standalone.simple_decompress(pb)
                t2 = time.perf_counter()
                add_pt("quant-pco-1t", len(pb), t1 - t0, t2 - t1)
            else:
                qp = run_quant_pco(arr, tau, nd_raw)
                if qp is not None:
                    add_pt("quant-pco-1t", qp[0], qp[2], qp[3])

        # 2. GeoZL-Linear (MED & Planar; falls back to GeoZL lossless when tau == 0)
        for gk, rec_ll_s, rec_lin_s in [
            ("geozl-med-linear-1t", "med>zigzag>transpose>entropy", "med>zigzag>transpose>entropy"),
            ("geozl-planar-linear-1t", "planar>zigzag>transpose>pivco", "planar>zigzag>transpose>pivco"),
        ]:
            if arr.ndim >= 2 and arr.dtype != np.float16:
                if tau <= 0.0:
                    gr = run_geozl_lossless(arr, rec_ll_s)
                    if gr is not None:
                        add_pt(gk, gr[0], gr[1], gr[2])
                else:
                    gr = run_geozl_linear(arr, rec_lin_s, tau, nd_raw)
                    if gr is not None:
                        st = error_integrity(arr, gr[1], tau, nd_raw)
                        if st["bound_ok"] and st["sentinel_ok"]:
                            add_pt(gk, gr[0], gr[2], gr[3])

        # 3. Falcons 1.1 (1T, MT, and Safeguarded 1T)
        for fk, omp in [("falcons-abs-1t", False), ("falcons-abs-mt", True)]:
            if tau <= 0.0:
                fr = falcons_lossless_timed(arr, openmp=omp)
                if fr is not None:
                    add_pt(fk, fr[0], fr[1], fr[2])
            else:
                fr = falcons_abs_timed(arr, tau, nd_raw, openmp=omp)
                if fr is not None:
                    add_pt(fk, fr[0], fr[2], fr[3])

        if 1 <= arr.ndim <= 4 and arr.dtype != np.uint64:
            if tau <= 0.0:
                fr = falcons_lossless_timed(arr, openmp=False)
                if fr is not None:
                    add_pt("sg-falcons-1t", fr[0], fr[1], fr[2])
            elif arr.dtype in (np.float32, np.float64):
                try:
                    def _f_enc(a: np.ndarray, _t: float = tau) -> bytes:
                        clean = np.where(np.isnan(a), 0.0, a)
                        cfg = falconsConfig(*clean.shape)
                        cfg.cmprAlgo = falconsAlgorithm.INTERP
                        cfg.errBoundMode = falconsErrorBoundMode.ABS
                        cfg.absErrorBound = float(_t)
                        cfg.openmp = False
                        comp, _ = falcons.compress(np.ascontiguousarray(clean), cfg, copy=True)
                        return bytes(comp)

                    def _f_dec(b: bytes, _dt=arr.dtype, _sh=arr.shape) -> np.ndarray:
                        u8 = np.frombuffer(b, dtype=np.uint8)
                        dec, _ = falcons.decompress(u8, _dt, _sh)
                        return dec.reshape(_sh)

                    sfr = run_safeguarded(arr, _f_enc, _f_dec, tau, nd_raw, preserve_zero=False)
                    add_pt("sg-falcons-1t", sfr[0], sfr[2], sfr[3])
                except Exception:
                    pass

        # 4. LERC 4.0 (2D/3D)
        lr = run_lerc(arr, tau, nd_raw)
        if lr is not None:
            st = error_integrity(arr, lr[1], max(tau, 0.0), nd_raw) if tau > 0 else {"bound_ok": np.array_equal(lr[1], arr, equal_nan=True), "sentinel_ok": True}
            if st["bound_ok"] and st["sentinel_ok"]:
                add_pt("lerc-1t", lr[0], lr[2], lr[3])

        # 5. Safeguarded SZ3, SPERR, ZFP on float arrays with tau > 0
        if arr.dtype in (np.float32, np.float64) and tau > 0.0:
            if 1 <= arr.ndim <= 4:
                try:
                    s_sz = run_safeguarded(
                        arr,
                        lambda a, _t=tau: bytes(imagecodecs.sz3_encode(np.where(np.isnan(a), 0.0, a), mode="abs", abs=float(_t))),
                        lambda b, _s=arr.shape, _d=arr.dtype: imagecodecs.sz3_decode(b, shape=_s, dtype=_d),
                        tau,
                        nd_raw,
                        preserve_zero=False,
                    )
                    add_pt("sg-sz3-1t", s_sz[0], s_sz[2], s_sz[3])
                except Exception:
                    pass
                try:
                    s_zf = run_safeguarded(
                        arr,
                        lambda a, _t=tau: bytes(imagecodecs.zfp_encode(np.where(np.isnan(a), 0.0, a), mode=imagecodecs.ZFP.MODE.FIXED_ACCURACY, level=float(_t), numthreads=1)),
                        lambda b: imagecodecs.zfp_decode(b, numthreads=1),
                        tau,
                        nd_raw,
                        preserve_zero=False,
                    )
                    add_pt("sg-zfp-1t", s_zf[0], s_zf[2], s_zf[3])
                except Exception:
                    pass
            if arr.ndim in (2, 3) and min(arr.shape) >= 9:
                try:
                    s_sp = run_safeguarded(
                        arr,
                        lambda a, _t=tau: bytes(imagecodecs.sperr_encode(np.where(np.isnan(a), 0.0, a), level=float(_t), mode="pwe", numthreads=1)),
                        lambda b: imagecodecs.sperr_decode(b),
                        tau,
                        nd_raw,
                        preserve_zero=False,
                    )
                    add_pt("sg-sperr-1t", s_sp[0], s_sp[2], s_sp[3])
                except Exception:
                    pass

    # Summarize all external ±0.25σ codecs alongside matched LPCodec2 ±0.25σ on exact same subsets!
    lp2_025_per_ds: dict[str, int] = {}
    for item in scalar_items:
        nb, _, _ = lpcodec2_encode_decode_tier(
            item["arr"], item["meta"], item["sigma_arr"], "pm_0.25_sigma", effort="default", num_threads=0, dithered=True
        )
        lp2_025_per_ds[item["name"]] = nb

    ext_025_summary: dict[str, Any] = {}
    for k, rows in ext_025_acc.items():
        if not rows:
            continue
        s = summarize_suite(rows, "w_scalar")
        w_sum = sum(r["w_scalar"] for r in rows)
        lp_gvol = w_sum / sum(r["w_scalar"] * (lp2_025_per_ds[r["name"]] / r["raw_bytes"]) for r in rows)
        s["lpcodec2_matched_gvol_cr"] = round(lp_gvol, 4)
        ext_025_summary[k] = s
        print(
            f"  ±0.25σ {k:24s} (n={s['n_datasets']:2d}): GVol={s['gvol_cr']:5.2f}x "
            f"(LP2 matched={s['lpcodec2_matched_gvol_cr']:5.2f}x) | {s['enc_mb_s']:6.1f} / {s['dec_mb_s']:6.1f} MB/s"
        )

    if not skip_ec:
        p_bbit_mt = summarize_suite(bbit_mt_rows, "w_scalar")
        p_bbyte_mt = summarize_suite(bbyte_mt_rows, "w_scalar")

    # Also compute LPCodec2 Fast/Default/Best (dithered & undithered, 1T & MT) on the exact 69-array additive/exact scalar suite
    add69_items = [
        it for it in scalar_items
        if (it["meta"].get("standard_error") or {}).get("error_model") != "multiplicative"
    ]
    lp2_69_add_025: dict[str, Any] = {}
    for dith_lbl, dith_f in [("dithered", True), ("undithered", False)]:
        lp2_69_add_025[dith_lbl] = {}
        for eff in ["fast", "default", "best"]:
            for th_lbl, nth in [("1t", 1), ("mt", 0)]:
                r69 = []
                for it in add69_items:
                    nb, es, ds_t = lpcodec2_encode_decode_tier(
                        it["arr"], it["meta"], it["sigma_arr"], "pm_0.25_sigma",
                        effort=eff, num_threads=nth, dithered=dith_f,
                    )
                    r69.append({
                        "name": it["name"],
                        "raw_bytes": it["raw_bytes"],
                        "bytes": nb,
                        "enc_s": es,
                        "dec_s": ds_t,
                        "w_scalar": it["w_scalar"],
                    })
                lp2_69_add_025[dith_lbl][f"{eff}-{th_lbl}"] = summarize_suite(r69, "w_scalar")

    pareto_out = {
        "format_version": "LPCodec2-v2.0.0",
        "host": host,
        "mt_threads": mt_threads,
        "lpcodec2_77_all": lp2_77,
        "lpcodec2_73_scalar": lp2_73,
        "lpcodec2_69_additive_025": lp2_69_add_025,
        "lossless_73_external": {
            "zstd-3-1t": ec_doc["lossless_summary"]["zstd-c3"],
            "blosc-bitshf-1t": ec_doc["lossless_summary"]["blosc-zstd3-bitshuffle"],
            "blosc-bitshf-mt": p_bbit_mt,
            "blosc-byteshf-1t": ec_doc["lossless_summary"]["byteshuf-zstd3"],
            "blosc-byteshf-mt": p_bbyte_mt,
            "pcodec-8-1t": ec_doc["lossless_summary"]["pco-8"],
            "openzl-generic-1t": ec_doc["lossless_summary"]["openzl-generic"],
            "openzl-delta-pivco-1t": ec_doc["lossless_summary"]["openzl-delta-pivco"],
            "geozl-med-entropy-1t": ec_doc["lossless_summary"]["geozl-med-entropy"],
            "geozl-planar-pivco-1t": ec_doc["lossless_summary"]["geozl-planar-pivco"],
            "geozl-planar-pfor-1t": ec_doc["lossless_summary"]["geozl-planar-pfor"],
            "falcons-1t": ec_doc["lossless_summary"]["falcons-1t"],
            "falcons-mt": ec_doc["lossless_summary"]["falcons-mt"],
            "hdiff-zstd9-1t": ec_doc["lossless_summary"]["hdiff-zstd9"],
            "lerc-1t": ec_doc["lossless_summary"]["lerc-lossless"],
            "jpegls-1t": ec_doc["lossless_summary"]["jpegls-lossless"],
            "zfp-rev-1t": ec_doc["lossless_summary"]["zfp-reversible"],
        },
        "lossy_025_sigma_external": ext_025_summary,
    }
    PARETO_JSON.write_text(json.dumps(pareto_out, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {PARETO_JSON}")


if __name__ == "__main__":
    main()
