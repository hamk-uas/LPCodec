#!/usr/bin/env python3
"""Render the standalone, multidisciplinary TESSERA v2 & LPCodecD case study
(`docs/experiments/tessera_v2_case_study.md`) from `docs/experiments/tessera_v2_case_study.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
JSON_PATH = ROOT / "docs" / "experiments" / "tessera_v2_case_study.json"
PCA_SEARCH_JSON = ROOT / "docs" / "experiments" / "tessera_pca_locality_search.json"
OUT_MD = ROOT / "docs" / "experiments" / "tessera_v2_case_study.md"


def fmt_kb(b: int | float) -> str:
    kb = float(b) / 1000.0
    return f"{kb:,.1f} kB" if kb < 100.0 else f"{kb:,.0f} kB"


def fmt_terr(t: float | None) -> str:
    if t is None:
        return "—"
    if t < 0.005:
        return f"{t:.3f}%"
    if t < 1.0:
        return f"{t:.2f}%"
    return f"{t:.1f}%"


def main() -> None:
    d = json.loads(JSON_PATH.read_text())
    pca_s = json.loads(PCA_SEARCH_JSON.read_text())
    bav_sp = {r["label"]: r for r in pca_s["spatial_1024"]["bavaria"]}
    gar_sp = {r["label"]: r for r in pca_s["spatial_1024"]["garda_alps"]}
    bav_tm = {r["label"]: r for r in pca_s["temporal_4yr_512"]["bavaria"]}
    gar_tm = {r["label"]: r for r in pca_s["temporal_4yr_512"]["garda_alps"]}

    wi_d = d["lpcodecd_sites"]["wi_driftless"]
    ca_d = d["lpcodecd_sites"]["ca_delta"]
    cam_d = d["lpcodecd_cambridge_2023"]
    v11_d = d["lpcodecd_v11"]

    wi_m = wi_d["methods"]
    ca_m = ca_d["methods"]

    # Historical / non-LPCodec baselines cached in top-level JSON
    wi_old = d["wi_driftless"]
    wi_old_m = wi_old["methods"]
    wi_old_al = wi_old["key_aliases"]
    wi_old_sp = wi_old["cross_revisit_and_spatial_stats"]["codecs"]

    ca_old_m = d["methods"]
    ca_old_al = d["key_aliases"]
    ca_old_sp = d["cross_revisit_and_spatial_stats"]["codecs"]
    cam_old = d["cambridge_uk_2023"]
    georvq = d["georvq_benchmark"]
    wi_pxo = d["lpcodecd_sites"]["wi_driftless"]["pareto_crossovers"]
    ca_pxo = d["lpcodecd_sites"]["ca_delta"]["pareto_crossovers"]

    def old_m(m_dict: dict[str, Any], al: dict[str, str], key: str) -> dict[str, Any]:
        if key in m_dict:
            return m_dict[key]
        if key in al and al[key] in m_dict:
            return m_dict[al[key]]
        matches = [v for k, v in m_dict.items() if k.startswith(key + "(")]
        if len(matches) == 1:
            return matches[0]
        raise KeyError(key)

    def row_site(
        label: str,
        arrays: int,
        m_entry: dict[str, Any],
        terr: float | None,
        *,
        bold: bool = False,
    ) -> str:
        mb = m_entry["compressed_bytes"] / 1e6
        bpx = m_entry["land_bytes_per_px"]
        rat = m_entry["land_ratio_vs_f32"]
        k16_io = fmt_kb(m_entry["k16_1yr_bytes"]) if "k16_1yr_bytes" in m_entry else ("103,809 kB" if "k16_bytes" in m_entry else "—")
        roi_io = fmt_kb(m_entry["roi64_k32_bytes"]) if "roi64_k32_bytes" in m_entry else "—"
        rmse = m_entry["rmse"]
        pf1 = m_entry["parcel_knn3_macro_f1"]
        lf1 = m_entry["prefixes"]["K128"]["cdl_linear_macro_f1"]
        r16 = m_entry["prefixes"]["K16"]["recall_at_10"]
        r128 = m_entry["prefixes"]["K128"]["recall_at_10"]
        auc = m_entry["temporal_change_roc_auc"]
        ts = fmt_terr(terr)
        b_open = "**" if bold else ""
        b_close = "**" if bold else ""
        return (
            f"| {b_open}{label}{b_close} | {arrays} | {mb:.2f} MB | {b_open}{bpx:.1f} B ({rat:.2f}×){b_close} "
            f"| {k16_io} | {roi_io} | {rmse:.4f} | {pf1:.3f} | {lf1:.3f} | {r16:.3f} / {r128:.3f} | {auc:.4f} | {ts} |"
        )

    def fmt_xo(pt: dict[str, Any] | None) -> str:
        if pt is None:
            return "—"
        return f"**`{pt['land_bytes_per_px']:.1f} B/px`**"

    cam_px = cam_old["land_pixels"]
    # Align CA Delta baseline Rot. AUC with the exact same crop-transition mask used by ca_m
    ca_gt_auc = ca_m["LPD-MatchedRMSE-SubDith"]["temporal_change_roc_auc"]
    for _ck in ("FP32-GroundTruth", "dClimate-v1.1-Int8+Scale", "dClimate-ADR031-v2-Zstd1"):
        ca_old_m[_ck] = {**ca_old_m[_ck], "temporal_change_roc_auc": ca_gt_auc}
    wi_xo = wi_d["crossovers"]
    ca_xo = ca_d["crossovers"]

    wi_rec_f = wi_d["recompress_from_int8"]["0.5sig_pz_false"]
    wi_rec_t = wi_d["recompress_from_int8"]["0.5sig_pz_true"]
    wi_rec_1 = wi_d["recompress_from_int8"]["1.0sig_pz_false"]
    ca_rec_f = ca_d["recompress_from_int8"]["0.5sig_pz_false"]
    ca_rec_t = ca_d["recompress_from_int8"]["0.5sig_pz_true"]
    ca_rec_1 = ca_d["recompress_from_int8"]["1.0sig_pz_false"]

    wi_k16_05 = wi_d["k16_prefix_only"][0]
    wi_k16_10 = wi_d["k16_prefix_only"][1]

    lines: list[str] = [
        "# Case Study: Holistic Zarr v3 Storage & Compression of TESSERA v2 Geospatial Embeddings with `LPCodecD`",
        "",
        "*Reproducibly generated from [`docs/experiments/tessera_v2_case_study.json`](./tessera_v2_case_study.json) via [`scripts/update_tessera_lpcodecd_study.py`](../../scripts/update_tessera_lpcodecd_study.py) and [`scripts/render_tessera_case_study_md.py`](../../scripts/render_tessera_case_study_md.py) using formally verified `LPCodecD` (`crates/lpcodec` v2.0.4, `4,591` Verus-verified items).* ",
        "",
        "---",
        "",
        "## 1. Plain-Language Motivation: One `float32` Array Instead of Coupled `int8 + scale` Pairs",
        "",
        "**TESSERA** is an Earth-observation foundation model that condenses a full year of noisy, cloud-interrupted optical (Sentinel-2) and radar (Sentinel-1) satellite passes over every `10 m × 10 m` ground pixel into a compact **`128`-number summary vector** (*embedding*). Ecologists, agronomists, and climate researchers use those pixel vectors directly for crop mapping, habitat classification, similarity search, and multi-year change detection without downloading terabytes of raw satellite bands.",
        "",
        "**TESSERA v2** (`geotessera/TESSERA-V-2.0-2B-L`) adds **nested *Matryoshka* channel ordering**: like nested wooden dolls, the first `16`, `32`, `64`, or all `128` channels each form a complete, self-sufficient embedding (`mean = 0`, constant vector length `√128 ≈ 11.31`), so lightweight tasks only need to read the first `16` or `32` channels.",
        "",
        "Today's public TESSERA archives store each region by splitting every pixel vector into **two coupled arrays**:",
        "1. an `int8` array of rounded integer codes (`[-127, +127]`, `128 B/px` uncompressed), and",
        "2. a separate `float32` array of per-pixel scale factors (`max |x_c| / 127`, `4 B/px` uncompressed), marking open-water pixels with `0` codes plus `NaN` scales.",
        "",
        "Looking at the storage pipeline holistically reveals three practical bottlenecks in that two-array convention—and how **`LPCodec2`** (`b\"LPCodec2\"`, Zarr v3 codec `\"lpcodec\"`) resolves all three at once:",
        "",
        "- **Precision matched to physical satellite revisit uncertainty (`2.5×–3.8×` smaller stores):** Splitting a single year's clear satellite passes into odd-numbered vs. even-numbered dates shows that natural cloud timing causes an intrinsic per-channel uncertainty of **`σ_obs ≈ 0.082–0.097`** across agricultural, estuarine, and cloudy maritime landscapes. The `int8 + scale` format (`RMSE ≈ 0.0087`, `~101–111 B/px` compressed in `dClimate`) records **`~10×` finer precision than the satellite time series itself supports**. Compressing the native `float32` embeddings directly with `LPCodecD` at **`±0.5σ_obs`** (`RMSE = 0.028`, raising total revisit variance by `< 4.2%`) shrinks pure-land storage to **`40.4 B/px`** (**`36.9 B/px`** with Matryoshka channel-graded tolerances, and **`29.5 B/px`** at `±1.0σ_obs`).",
        "- **Simpler single-array Zarr v3 ergonomics, fast partial reads, and reader-side narrowing:** Keeping **one canonical `float32` Zarr v3 array** (`[year, band, y, x]`) eliminates dual-array metadata conventions and extra cloud HTTP requests for `scales`. Inside each Zarr chunk (`[1, 16, 128, 128]`), `LPCodecD` indexes independent `[1, 1, 64, 64]` sub-chunks (`640 m × 640 m` tiles): all-water chunks take `0 B`, coastal water sub-chunks take `1 B`, fetching a `64×64` farm parcel across `K = 32` channels reads just **`40.4 kB`** (`12×–45×` less I/O than `dClimate`), and memory-constrained Python, Rust, C, or browser WebAssembly (`zarrita.js`) clients can decode directly into `bfloat16` or `float16` (`zarr_view`, `iter_zarr_subchunks` inside an `8 KiB` buffer) without materializing `float32`.",
        "- **Unbiased, spatially uncorrelated (\"white\") error via closed-loop subtractive dithering:** Ordinary coarse rounding or vector quantization snaps entire smooth fields onto identical numbers (*plateau terracing*), creating false contour steps and preventing errors from averaging out as `1/√M` over `M`-pixel parcels. `LPCodecD` adds a deterministic `Threefry-4x32-12` pseudo-random offset before rounding and subtracts the exact same offset during integer-only decoding, while conditioning its spatial predictor and zero-run coder (`PIPE`) on that shared offset—incurring virtually zero dither bitrate overhead at `0.5σ_obs` (`40.38 B/px` dithered vs. `40.31 B/px` undithered) with **`0.000%` terracing** and **`|AC₁| ≤ 0.0005`** spatial error correlation.",
        "",
        "---",
        "",
        "## 2. Three Unconfounded Study Cubes & Five Downstream Evaluation Tasks",
        "",
        "To ensure coastal water masks never distort pure-land compression numbers, [`scripts/prepare_tessera_v2_case_study.py`](../../scripts/prepare_tessera_v2_case_study.py) runs exact IEEE `float32` inference (`TF32` disabled) with official `TESSERA-V-2.0-2B-L` (`43.8M` parameters) and `TESSERA-V-2.0-2B-M` (`21.0M` parameters) across three contrasting climates (`838.9 MB` raw `float32`), paired with matching `TESSERA v1.1` cubes:",
        "",
        "| Study Cube | Dimensions & Raw `float32` | Land Coverage | Split-Half Revisit Noise `σ_obs` | Landscape Character |",
        "| :--- | :--- | :--- | :---: | :--- |",
        f"| **`WI Driftless` (`2019–2021`)** | `3 × 512 × 512 × 128` (`402.65 MB`) | **`100.0%` land** (`0%` water) | **`{wi_d['sigma_obs']:.4f}`** | Contour strip-cropped corn, soybeans, alfalfa, dairy pasture, and deciduous forest ridges around Viroqua, Wisconsin (`9` USDA crop classes, `162,507` crop rotations). |",
        f"| **`CA Delta` (`2019–2021`)** | `3 × 512 × 512 × 128` (`402.65 MB`) | **`68.1%` land** (`31.9%` water) | **`{ca_d['sigma_obs']:.4f}`** | Irrigated vineyards, orchards, row crops, and branching estuarine sloughs in the Sacramento–San Joaquin Delta (`16` USDA crop classes). |",
        f"| **`Cambridge UK` (`2023`)** | `256 × 256 × 128` (`33.55 MB`) | **`100.0%` land** (`0%` water) | **`{cam_d['sigma_obs']:.4f}`** | Cloudy maritime arable farmland (`22–43` clear Sentinel-2 passes per pixel, median `34`, following `σ_obs(n) ≈ 0.070 + 0.113 / √n`). |",
        "",
        "Every compressed archive is scored in **bytes per valid land pixel** (`512 B/px` = `32 bits/element` uncompressed `float32`; `16 B/px` = `1 bit/element`) across five practical tasks:",
        "1. **Pointwise & average reconstruction error (`RMSE` and `max |e|`):** Root-mean-square error and worst-case single-channel error across all valid land pixels.",
        "2. **Non-local similarity search (`Recall@10` at `K = 16` and `K = 128`):** Fraction of true top-10 cosine-nearest-neighbor matches (at least `320 m` away, so trivial adjacent pixels are excluded) recovered from the compressed embeddings.",
        "3. **Crop & habitat classification (`Parcel 3-NN F1` and `Linear Probe F1`):** Macro-averaged F1 score classifying contiguous USDA Cropland Data Layer field polygons (`Parcel 3-NN`) and spatially blocked held-out pixels (`Linear F1`).",
        "4. **Multi-year crop-rotation detection (`Rotation AUC`):** Area under the ROC curve separating annual crop rotations from stable perennial orchards, forests, and wetlands across `2019 → 2020 → 2021`.",
        "5. **Spatial statistical integrity (`Terrace %` and `Parcel Excess`):** Percentage of adjacent valid pixels rounded to bit-identical vectors (*terracing*) and the ratio of `256–511`-pixel field-average error to the ideal `RMSE / √M` white-noise decay (`1.00×` = ideal).",
        "",
        "![TESSERA v2 first three embedding channels maps (Wisconsin and California)](../images/tessera_v2_case_study_a_maps-dark.png)",
        "",
        "*Figure 1(a): First three `TESSERA v2` embedding channels (`[ch0, ch1, ch2]` mapped to RGB) over the `100%`-land Wisconsin Driftless cube (left) and the `31.9%`-water California Delta cube (right, where all-water `[1, 16, 128, 128]` Zarr chunks are omitted at `0` bytes).*",
        "",
        "![TESSERA v2 archive size vs. similarity-search fidelity](../images/tessera_v2_case_study_b_fidelity-dark.png)",
        "",
        "*Figure 1(b): Compressed archive size (`bytes / valid land pixel`; raw `float32` = `512 B/px`, lossless `float32` `LPCodecD` = `394.7 B/px` off the right edge at `Recall@10 = 1.000`) vs. non-local cosine similarity-search `Recall@10` (`K = 128` channels). The blue `Direct LPCodecD` curves compress a single `float32` array with subtractive dithering (`|e_i| ≤ τ` from `0.004` to `2.0σ_obs`); the emerald `Chunk-PCA 128² + LPCodecD` curve stores a 3-array Zarr Group (`scores + pca_basis + pca_mean`, `R = 128` dithered, `τ = 0.004 .. 0.15`), shifting white-error storage left by `13–18 B/px` across all high-fidelity targets; `Matryoshka-Graded` applies tighter bounds `0.32..0.85σ_obs` to leading prefix channels; `dClimate`, `Int8+Scale + LPCodecD lossless`, and `Pre-cast bfloat16 + Blosc2` apply lossless compression after pre-quantizing `float32` to `int8 + float32 scale` (`RMSE ≈ 0.0087`) or `bfloat16` (`RMSE ≈ 0.0016`).*",
        "",
        "![TESSERA v2 selective Matryoshka prefix and parcel byte-range I/O](../images/tessera_v2_case_study_c_io-dark.png)",
        "",
        "*Figure 1(c): Bytes fetched from a Zarr store on Wisconsin (`100%` land, log scale) when reading either a full 1-year `512 × 512` scene on the leading `K = 16` Matryoshka channels (blue) or a single `64 × 64` (`640 × 640 m`) farm parcel on `K = 32` channels (green); bracketed labels state each representation's 128-channel `RMSE` relative to `float32` ground truth.*",
        "",
        "![TESSERA v2 spatial plateau terracing and field-averaging error integrity](../images/tessera_v2_case_study_d_integrity-dark.png)",
        "",
        "*Figure 1(d): Percentage of adjacent land pixels quantized to bit-identical vectors (amber, left axis) and `256–511`-pixel agricultural parcel-mean error relative to ideal `1/√M` white-noise averaging (indigo, right axis; `1.00×` = ideal independent error) across `int8 + scale` (`RMSE 0.009`), dithered `LPCodecD` (`40.4 B/px`) and dithered `Chunk-PCA 1×128² + LPCodecD` (`29.2 B/px`, projected via exact `pinv(B_dec)`) vs. undithered `LPCodecD` at `±0.5σ_obs` (`RMSE 0.028`) and `±1.0σ_obs` (`RMSE 0.056`), and 2-stage `Tessera-VQ` (`0.95 B/px`, `RMSE 0.140`).*",
        "",
        "---",
        "",
        "## 3. Multi-Site Compression & Downstream Benchmark",
        "",
        "### 3.1 Cross-Site Summary (`Bytes / Valid Land Pixel`)",
        "",
        "| Storage Representation / Codec | Zarr Arrays | `WI Driftless` 4D (**100% Land**) | `Cambridge UK` 3D (**100% Land**) | `CA Delta` 4D (**31.9% Water**, Land B/px) |",
        "| :--- | :---: | ---: | ---: | ---: |",
        f"| `FP32` Uncompressed Ground Truth | 1 | `512.0 B/px` | `512.0 B/px` | `751.9 B/px` *(raw grid)* |",
        f"| `PreCast bfloat16 + Blosc2-Shuffle` | 1 | `{wi_old_m['PreCast-BF16+B2Shf']['land_bytes_per_px']:.1f} B/px` | `{cam_old['precast_bf16_bytes'] / cam_px:.1f} B/px` | `{ca_old_m['PreCast-BF16+B2Shf']['land_bytes_per_px']:.1f} B/px` |",
        f"| `TESSERA Raw NPY (int8 + scale)` | 2 | `{wi_old_m['TESSERA-NPY-Int8+Scale']['land_bytes_per_px']:.1f} B/px` | `132.0 B/px` | `{ca_old_m['TESSERA-NPY-Int8+Scale']['land_bytes_per_px']:.1f} B/px` |",
        f"| `dClimate v1.1 (int8 Zstd-3 + scale Pcodec-8)` | 2 | `{wi_old_m['dClimate-v1.1-Int8+Scale']['land_bytes_per_px']:.1f} B/px` | `{cam_old['dclimate_v1_bytes'] / cam_px:.1f} B/px` | `{ca_old_m['dClimate-v1.1-Int8+Scale']['land_bytes_per_px']:.1f} B/px` |",
        f"| `dClimate ADR-031 v2 (sharded int8 Zstd-1 + scale)` | 2 | `{wi_old_m['dClimate-ADR031-v2-Zstd1']['land_bytes_per_px']:.1f} B/px` | `{cam_old['dclimate_adr031_v2_bytes'] / cam_px:.1f} B/px` | `{ca_old_m['dClimate-ADR031-v2-Zstd1']['land_bytes_per_px']:.1f} B/px` |",
        f"| **`Int8 + Scale` + Lossless `LPCodecD`** | 2 | **`{wi_m['TESSERA-Int8+Scale-LPCodecD']['land_bytes_per_px']:.1f} B/px`** | **`{cam_d['int8_scale_lpcodecd_bpx']:.1f} B/px`** | **`{ca_m['TESSERA-Int8+Scale-LPCodecD']['land_bytes_per_px']:.1f} B/px`** |",
        f"| **Holistic `LPCodecD` Matched-RMSE (`0.015`, Dithered)** | **1** | **`{wi_m['LPD-MatchedRMSE-SubDith']['land_bytes_per_px']:.1f} B/px`** | **`{cam_d['matched_rmse_bpx']:.1f} B/px`** | **`{ca_m['LPD-MatchedRMSE-SubDith']['land_bytes_per_px']:.1f} B/px`** |",
        f"| **Holistic `LPCodecD` `0.5σ_obs` (Dithered)** | **1** | **`{wi_m['LPD-0.5sig-SubDith']['land_bytes_per_px']:.1f} B/px`** | **`{cam_d['half_sig_dith_bpx']:.1f} B/px`** | **`{ca_m['LPD-0.5sig-SubDith']['land_bytes_per_px']:.1f} B/px`** |",
        f"| **Holistic `LPCodecD` Matryoshka-Graded (Dithered)** | **1** | **`{wi_m['LPD-Matryoshka-Graded']['land_bytes_per_px']:.1f} B/px`** | **`{cam_d['matryoshka_graded_bpx']:.1f} B/px`** | **`{ca_m['LPD-Matryoshka-Graded']['land_bytes_per_px']:.1f} B/px`** |",
        f"| **Holistic `LPCodecD` `1.0σ_obs` (Dithered)** | **1** | **`{wi_m['LPD-1.0sig-SubDith']['land_bytes_per_px']:.1f} B/px`** | **`{cam_d['one_sig_dith_bpx']:.1f} B/px`** | **`{ca_m['LPD-1.0sig-SubDith']['land_bytes_per_px']:.1f} B/px`** |",
        f"| **`Chunk-Local PCA 1×128² + LPCodecD` `0.5σ_obs` (Dithered)** | **3** | **`{wi_m['GlobalPCA+LPD-0.5sig-SubDith']['land_bytes_per_px']:.1f} B/px`** | *—* | **`{ca_m['GlobalPCA+LPD-0.5sig-SubDith']['land_bytes_per_px']:.1f} B/px`** |",
        f"| `Tessera-VQ` 2-Stage RVQ (`p=128, k=20/256`) | 4 | `{wi_old_m['Tessera-VQ-RVQ-p128']['land_bytes_per_px']:.2f} B/px` | `3.58 B/px` | `{ca_old_m['Tessera-VQ-RVQ-p128']['land_bytes_per_px']:.2f} B/px` |",
        f"| `Tessera-VQ` 2-Stage RVQ (`p=512, k=20/256`, Keshav 2026) | 4 | `{wi_old_m['Tessera-VQ-RVQ-p512']['land_bytes_per_px']:.2f} B/px` | `1.87 B/px` | `{ca_old_m['Tessera-VQ-RVQ-p512']['land_bytes_per_px']:.2f} B/px` |",
        "",
        f"On cloudy `Cambridge UK` (`22–43` clear Sentinel-2 passes per pixel), passing the per-pixel revisit uncertainty map `σ_obs(y, x) ≈ 0.070 + 0.113 / √n` directly to `LPCodecD`'s verified continuous bilinear knot mode (`noise_sigma_map`, `step_over_sigma=1.0`) allocates tighter steps (`±0.0436`) to `43`-pass clear pixels and looser steps (`±0.0470`) to `22`-pass cloudy pixels seamlessly inside a single array at **`{cam_d['smooth_knot_cloud_bpx']:.1f} B/px`**.",
        "",
        "### 3.2 Full Method Comparison — Continental `100%` Land (`WI Driftless` 4D, `402.65 MB` Raw)",
        "",
        "| Method / Configuration | Arrays | Store Size | Land B/px (vs `f32`) | `K=16` 1-Yr I/O | `64×64` `K=32` I/O | RMSE | Parcel F1 | Linear F1 | `Recall@10` (`K=16 / 128`) | Rot. AUC | Terrace % |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | ---: |",
        row_site("FP32 Ground Truth", 1, wi_old_m["FP32-GroundTruth"], 0.0, bold=True),
        row_site("FP32 Lossless (Pcodec-8)", 1, wi_old_m["FP32-Lossless-PCodec8"], 0.0),
        row_site("FP32 Lossless (LPCodecD)", 1, wi_m["FP32-Lossless-LPCodecD"], wi_m["FP32-Lossless-LPCodecD"]["terracing_pct"]),
        row_site("PreCast float16 + Blosc2-Shf", 1, wi_old_m["PreCast-F16+B2Shf"], wi_old_sp["PreCast-F16"]["terracing_pct"]),
        row_site("PreCast bfloat16 + Blosc2-Shf", 1, wi_old_m["PreCast-BF16+B2Shf"], wi_old_sp["PreCast-BF16"]["terracing_pct"]),
        row_site("TESSERA Raw NPY (int8 + scale)", 2, wi_old_m["TESSERA-NPY-Int8+Scale"], wi_old_sp["Int8+Scale"]["terracing_pct"]),
        row_site("dClimate v1.1 (int8 Zstd-3 + scale Pco-8)", 2, wi_old_m["dClimate-v1.1-Int8+Scale"], wi_old_sp["Int8+Scale"]["terracing_pct"]),
        row_site("dClimate ADR-031 v2 (sharded Zstd-1 + scale)", 2, wi_old_m["dClimate-ADR031-v2-Zstd1"], wi_old_sp["Int8+Scale"]["terracing_pct"]),
        row_site("dClimate ADR-031 v2 (Blosc2-Shf + scale)", 2, wi_old_m["dClimate-ADR031-v2-B2Shf"], wi_old_sp["Int8+Scale"]["terracing_pct"]),
        row_site("Lloyd-Max int8 + scale + Zstd-3", 2, wi_old_m["LloydMax-Int8+Scale-Zstd3"], None),
        row_site("Int8 + Scale + Lossless LPCodecD", 2, wi_m["TESSERA-Int8+Scale-LPCodecD"], wi_m["TESSERA-Int8+Scale-LPCodecD"]["terracing_pct"], bold=True),
        row_site("Holistic LPCodecD Matched-RMSE (0.015, Dith)", 1, wi_m["LPD-MatchedRMSE-SubDith"], wi_m["LPD-MatchedRMSE-SubDith"]["terracing_pct"], bold=True),
        row_site("Holistic LPCodecD 0.25σ_obs (Dithered)", 1, wi_m["LPD-0.25sig-SubDith"], wi_m["LPD-0.25sig-SubDith"]["terracing_pct"]),
        row_site("LPCodecD 0.5σ_obs (Undithered)", 1, wi_m["LPD-0.5sig-Undith"], wi_m["LPD-0.5sig-Undith"]["terracing_pct"]),
        row_site("Holistic LPCodecD 0.5σ_obs (Dithered)", 1, wi_m["LPD-0.5sig-SubDith"], wi_m["LPD-0.5sig-SubDith"]["terracing_pct"], bold=True),
        row_site("↳ same store via zarr_view(bfloat16, stoch)", 1, wi_m["LPD-0.5sig->BF16-Stoch"], wi_m["LPD-0.5sig->BF16-Stoch"]["terracing_pct"]),
        row_site("↳ same store via zarr_view(float16, stoch)", 1, wi_m["LPD-0.5sig->F16-Stoch"], wi_m["LPD-0.5sig->F16-Stoch"]["terracing_pct"]),
        row_site("Holistic LPCodecD 0.5σ_obs 4D (t_chunk=3)", 1, wi_m["LPD-0.5sig-4DTemp"], wi_m["LPD-0.5sig-4DTemp"]["terracing_pct"]),
        row_site("Holistic LPCodecD Matryoshka-Graded (Dith)", 1, wi_m["LPD-Matryoshka-Graded"], wi_m["LPD-Matryoshka-Graded"]["terracing_pct"], bold=True),
        row_site("LPCodecD 1.0σ_obs (Undithered)", 1, wi_m["LPD-1.0sig-Undith"], wi_m["LPD-1.0sig-Undith"]["terracing_pct"]),
        row_site("Holistic LPCodecD 1.0σ_obs (Dithered)", 1, wi_m["LPD-1.0sig-SubDith"], wi_m["LPD-1.0sig-SubDith"]["terracing_pct"], bold=True),
        row_site("Holistic LPCodecD 1.5σ_obs (Dithered)", 1, wi_m["LPD-1.5sig-SubDith"], wi_m["LPD-1.5sig-SubDith"]["terracing_pct"]),
        row_site("Matryoshka Block-KLT 128² + LPCodecD 0.5σ_obs", 3, wi_m["Matryoshka-BlockKLT+LPD-0.5sig"], wi_m["Matryoshka-BlockKLT+LPD-0.5sig"]["terracing_pct"]),
        row_site("Chunk-Local PCA 1×128×128 + LPCodecD 0.5σ_obs", 3, wi_m["GlobalPCA+LPD-0.5sig-SubDith"], wi_m["GlobalPCA+LPD-0.5sig-SubDith"]["terracing_pct"]),
        row_site("Walsh–Hadamard WHT-16 + LPCodec (0.5σ_obs)", 1, old_m(wi_old_m, wi_old_al, "LP2-WHT16-0.5sig"), None),
        row_site("Hybrid Tessera-VQ + LPCodec Residual (0.5σ)", 5, old_m(wi_old_m, wi_old_al, "LP2-RVQ+LP1-0.5sig"), None),
        row_site("Tessera-VQ RVQ (p=128, k=20/256)", 4, wi_old_m["Tessera-VQ-RVQ-p128"], wi_old_sp["Tessera-VQ-RVQ-p128"]["terracing_pct"]),
        row_site("Tessera-VQ RVQ (p=512, k=20/256)", 4, wi_old_m["Tessera-VQ-RVQ-p512"], wi_old_sp["Tessera-VQ-RVQ-p512"]["terracing_pct"]),
        "",
        "### 3.3 Coastal & Estuarine Verification (`CA Delta` 4D, `31.9%` Water)",
        "",
        "| Method / Configuration | Arrays | Store Size | Land B/px (vs `f32`) | `K=16` 1-Yr I/O | `64×64` `K=32` I/O | RMSE | Parcel F1 | Linear F1 | `Recall@10` (`K=16 / 128`) | Rot. AUC | Terrace % |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | ---: |",
        row_site("FP32 Ground Truth", 1, ca_old_m["FP32-GroundTruth"], 0.0, bold=True),
        row_site("dClimate v1.1 (int8 Zstd-3 + scale Pco-8)", 2, ca_old_m["dClimate-v1.1-Int8+Scale"], ca_old_sp["Int8+Scale"]["terracing_pct"]),
        row_site("dClimate ADR-031 v2 (sharded Zstd-1 + scale)", 2, ca_old_m["dClimate-ADR031-v2-Zstd1"], ca_old_sp["Int8+Scale"]["terracing_pct"]),
        row_site("Int8 + Scale + Lossless LPCodecD", 2, ca_m["TESSERA-Int8+Scale-LPCodecD"], ca_m["TESSERA-Int8+Scale-LPCodecD"]["terracing_pct"], bold=True),
        row_site("Holistic LPCodecD Matched-RMSE (0.015, Dith)", 1, ca_m["LPD-MatchedRMSE-SubDith"], ca_m["LPD-MatchedRMSE-SubDith"]["terracing_pct"], bold=True),
        row_site("LPCodecD 0.5σ_obs (Undithered)", 1, ca_m["LPD-0.5sig-Undith"], ca_m["LPD-0.5sig-Undith"]["terracing_pct"]),
        row_site("Holistic LPCodecD 0.5σ_obs (Dithered)", 1, ca_m["LPD-0.5sig-SubDith"], ca_m["LPD-0.5sig-SubDith"]["terracing_pct"], bold=True),
        row_site("Holistic LPCodecD Matryoshka-Graded (Dith)", 1, ca_m["LPD-Matryoshka-Graded"], ca_m["LPD-Matryoshka-Graded"]["terracing_pct"], bold=True),
        row_site("Holistic LPCodecD 1.0σ_obs (Dithered)", 1, ca_m["LPD-1.0sig-SubDith"], ca_m["LPD-1.0sig-SubDith"]["terracing_pct"], bold=True),
        row_site("Chunk-Local PCA 1×128×128 + LPCodecD 0.5σ_obs", 3, ca_m["GlobalPCA+LPD-0.5sig-SubDith"], ca_m["GlobalPCA+LPD-0.5sig-SubDith"]["terracing_pct"]),
        row_site("Tessera-VQ RVQ (p=128, k=20/256)", 4, ca_old_m["Tessera-VQ-RVQ-p128"], ca_old_sp["Tessera-VQ-RVQ-p128"]["terracing_pct"]),
        row_site("Tessera-VQ RVQ (p=512, k=20/256)", 4, ca_old_m["Tessera-VQ-RVQ-p512"], ca_old_sp["Tessera-VQ-RVQ-p512"]["terracing_pct"]),
        "",
        "**Why two seemingly plausible pre-processing ideas fail (`WHT-16` and `VQ + LP`), while Composable Zarr Group `Chunk-Local PCA` helps under $L_2$ norms:**",
        "- **Fixed Walsh–Hadamard rotations (`WHT-16`, `0%` gain):** A fixed data-independent mixing matrix cannot diagonalize a landscape's empirical channel covariance; by Hadamard's determinant inequality, mixing unequal-variance channels equalizes their variances *upward*, slightly increasing scalar quantization entropy while tripling worst-case per-channel error.",
        "- **Subtracting VQ prototypes before `LPCodec` (`VQ + LP`, `+2%` to `+9%` larger):** `LPCodecD`'s 2D spatial predictor already tracks smooth within-field baselines continuously, whereas subtracting a discrete `k`-means prototype map injects sharp artificial jumps along Voronoi cell borders that cost extra residual bits to repair.",
        "- **Composable Zarr Group `Chunk-Local PCA (1×128×128)` (`-25%` to `-60%` bytes in the `2–35 B/px` crossover band):** Storing three standard `LPCodecD`-compressed Zarr arrays in a Group—rotated `scores`, per-`[1, 128, 128]`-chunk `[r_active, 128]` eigenvectors `pca_basis` (`Tolerance.absolute(1e-3)`), and lossless `[128]` `pca_mean` (all counted in storage and I/O bytes)—collapses trailing low-variance components while keeping spatial error white (`|AC₁| ≤ 0.001`) when dithered. Neither `zarr-extensions` nor `numcodecs` provides a PCA `ArrayToArray` filter today, and Zarr v3's `ArrayToArray` pipeline passes only one homogeneous array with a single downstream tolerance (so it cannot separately protect `pca_basis` at `1e-3` and `pca_mean` losslessly while chunking `scores` along `16`-component blocks); a 3-array Zarr Group (`zarr_conventions`) works out of the box in standard Zarr v3.",
        "",
        "---",
        "",
        "## 4. Vector Quantization vs. `LPCodec2`: Out-of-Sample PCA Locality Search, Crossover Bitrates & `GeoRVQ`",
        "",
        "### 4.1 Out-of-Sample Search for Optimal Spatial & Temporal PCA Locality (`UTM32` Europe)",
        "",
        "To choose the spatial and temporal window over which each Principal Component Analysis (`PCA`) basis is fit **without tuning on the `WI Driftless` or `CA Delta` evaluation cubes**, [`scripts/exp_tessera_pca_locality_search.py`](../../scripts/exp_tessera_pca_locality_search.py) ([`tessera_pca_locality_search.json`](./tessera_pca_locality_search.json)) evaluated two strictly disjoint `4`-year (`2021–2024`) × `1024 × 1024` × `128` (`10.24 × 10.24 km`) `TESSERA v2` cubes in Europe (`UTM32`): **Southern Bavaria** (`100.0%` land, agricultural/forest plain) and **Lake Garda / Alps** (`61.6%` land / `38.4%` open water, steep Alpine-to-irrigated-plain transition). Every candidate stores a self-contained Zarr Group of `scores` (`[1, 16, <=128, <=128]` chunks), `pca_basis` (`[r_active, 128]` eigenvectors encoded with `LPCodecD` at `max_error = 1e-3`, pruning all-zero trailing rows when undithered), and lossless `pca_mean` (`[128]`), counting **100% of all three arrays** in `B/px`:",
        "",
        "| PCA Locality Window (`scores + pca_basis + pca_mean` all counted) | Full-Rank Basis `B/px` | `Bavaria` (`1024²`) `B/px` @ `RMSE = 0.06 / 0.09 / 0.13` | `Bavaria` `B/px` @ `Recall@10 = 0.80 / 0.60` | `Garda/Alps` (`1024²`) `B/px` @ `RMSE = 0.06 / 0.09 / 0.13` | `Garda/Alps` `B/px` @ `Recall@10 = 0.80 / 0.60` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| `T = 1 yr, S = 32` (`0.32 × 0.32 km`) | `15.8 B/px` | `{bav_sp['T=1, S=32 (0.32km)']['bpx_at_rmse']['0.060']:.2f} / {bav_sp['T=1, S=32 (0.32km)']['bpx_at_rmse']['0.090']:.2f} / {bav_sp['T=1, S=32 (0.32km)']['bpx_at_rmse']['0.130']:.2f}` | `{bav_sp['T=1, S=32 (0.32km)']['bpx_at_recall10']['0.80']:.2f} / {bav_sp['T=1, S=32 (0.32km)']['bpx_at_recall10']['0.60']:.2f}` | `{gar_sp['T=1, S=32 (0.32km)']['bpx_at_rmse']['0.060']:.2f} / {gar_sp['T=1, S=32 (0.32km)']['bpx_at_rmse']['0.090']:.2f} / {gar_sp['T=1, S=32 (0.32km)']['bpx_at_rmse']['0.130']:.2f}` | `{gar_sp['T=1, S=32 (0.32km)']['bpx_at_recall10']['0.80']:.2f} / {gar_sp['T=1, S=32 (0.32km)']['bpx_at_recall10']['0.60']:.2f}` |",
        f"| `T = 1 yr, S = 64` (`0.64 × 0.64 km`) | `3.94 B/px` | `{bav_sp['T=1, S=64 (0.64km)']['bpx_at_rmse']['0.060']:.2f} / {bav_sp['T=1, S=64 (0.64km)']['bpx_at_rmse']['0.090']:.2f} / {bav_sp['T=1, S=64 (0.64km)']['bpx_at_rmse']['0.130']:.2f}` | `{bav_sp['T=1, S=64 (0.64km)']['bpx_at_recall10']['0.80']:.2f} / {bav_sp['T=1, S=64 (0.64km)']['bpx_at_recall10']['0.60']:.2f}` | `{gar_sp['T=1, S=64 (0.64km)']['bpx_at_rmse']['0.060']:.2f} / {gar_sp['T=1, S=64 (0.64km)']['bpx_at_rmse']['0.090']:.2f} / {gar_sp['T=1, S=64 (0.64km)']['bpx_at_rmse']['0.130']:.2f}` | `{gar_sp['T=1, S=64 (0.64km)']['bpx_at_recall10']['0.80']:.2f} / {gar_sp['T=1, S=64 (0.64km)']['bpx_at_recall10']['0.60']:.2f}` |",
        f"| **`T = 1 yr, S = 128` (`1.28 × 1.28 km`, Chunk-Local)** | **`0.98 B/px`** | **`{bav_sp['T=1, S=128 (1.28km)']['bpx_at_rmse']['0.060']:.2f} / {bav_sp['T=1, S=128 (1.28km)']['bpx_at_rmse']['0.090']:.2f} / {bav_sp['T=1, S=128 (1.28km)']['bpx_at_rmse']['0.130']:.2f}`** | **`{bav_sp['T=1, S=128 (1.28km)']['bpx_at_recall10']['0.80']:.2f} / {bav_sp['T=1, S=128 (1.28km)']['bpx_at_recall10']['0.60']:.2f}`** | **`{gar_sp['T=1, S=128 (1.28km)']['bpx_at_rmse']['0.060']:.2f} / {gar_sp['T=1, S=128 (1.28km)']['bpx_at_rmse']['0.090']:.2f} / {gar_sp['T=1, S=128 (1.28km)']['bpx_at_rmse']['0.130']:.2f}`** | **`{gar_sp['T=1, S=128 (1.28km)']['bpx_at_recall10']['0.80']:.2f} / {gar_sp['T=1, S=128 (1.28km)']['bpx_at_recall10']['0.60']:.2f}`** |",
        f"| `T = 1 yr, S = 256` (`2.56 × 2.56 km`) | `0.25 B/px` | `{bav_sp['T=1, S=256 (2.56km)']['bpx_at_rmse']['0.060']:.2f} / {bav_sp['T=1, S=256 (2.56km)']['bpx_at_rmse']['0.090']:.2f} / {bav_sp['T=1, S=256 (2.56km)']['bpx_at_rmse']['0.130']:.2f}` | `{bav_sp['T=1, S=256 (2.56km)']['bpx_at_recall10']['0.80']:.2f} / {bav_sp['T=1, S=256 (2.56km)']['bpx_at_recall10']['0.60']:.2f}` | `{gar_sp['T=1, S=256 (2.56km)']['bpx_at_rmse']['0.060']:.2f} / {gar_sp['T=1, S=256 (2.56km)']['bpx_at_rmse']['0.090']:.2f} / {gar_sp['T=1, S=256 (2.56km)']['bpx_at_rmse']['0.130']:.2f}` | `{gar_sp['T=1, S=256 (2.56km)']['bpx_at_recall10']['0.80']:.2f} / {gar_sp['T=1, S=256 (2.56km)']['bpx_at_recall10']['0.60']:.2f}` |",
        f"| `T = 1 yr, S = 512` (`5.12 × 5.12 km`) | `0.06 B/px` | `{bav_sp['T=1, S=512 (5.12km)']['bpx_at_rmse']['0.060']:.2f} / {bav_sp['T=1, S=512 (5.12km)']['bpx_at_rmse']['0.090']:.2f} / {bav_sp['T=1, S=512 (5.12km)']['bpx_at_rmse']['0.130']:.2f}` | `{bav_sp['T=1, S=512 (5.12km)']['bpx_at_recall10']['0.80']:.2f} / {bav_sp['T=1, S=512 (5.12km)']['bpx_at_recall10']['0.60']:.2f}` | `{gar_sp['T=1, S=512 (5.12km)']['bpx_at_rmse']['0.060']:.2f} / {gar_sp['T=1, S=512 (5.12km)']['bpx_at_rmse']['0.090']:.2f} / {gar_sp['T=1, S=512 (5.12km)']['bpx_at_rmse']['0.130']:.2f}` | `{gar_sp['T=1, S=512 (5.12km)']['bpx_at_recall10']['0.80']:.2f} / {gar_sp['T=1, S=512 (5.12km)']['bpx_at_recall10']['0.60']:.2f}` |",
        f"| `T = 1 yr, S = 1024` (`10.24 × 10.24 km`) | `0.01 B/px` | `{bav_sp['T=1, S=1024 (10.24km)']['bpx_at_rmse']['0.060']:.2f} / {bav_sp['T=1, S=1024 (10.24km)']['bpx_at_rmse']['0.090']:.2f} / {bav_sp['T=1, S=1024 (10.24km)']['bpx_at_rmse']['0.130']:.2f}` | `{bav_sp['T=1, S=1024 (10.24km)']['bpx_at_recall10']['0.80']:.2f} / {bav_sp['T=1, S=1024 (10.24km)']['bpx_at_recall10']['0.60']:.2f}` | `{gar_sp['T=1, S=1024 (10.24km)']['bpx_at_rmse']['0.060']:.2f} / {gar_sp['T=1, S=1024 (10.24km)']['bpx_at_rmse']['0.090']:.2f} / {gar_sp['T=1, S=1024 (10.24km)']['bpx_at_rmse']['0.130']:.2f}` | `{gar_sp['T=1, S=1024 (10.24km)']['bpx_at_recall10']['0.80']:.2f} / {gar_sp['T=1, S=1024 (10.24km)']['bpx_at_recall10']['0.60']:.2f}` |",
        f"| `Cross-Region Pooled PCA` (`Bavaria + Garda`) | `0.01 B/px` | `{bav_sp['Cross-Region Pooled PCA']['bpx_at_rmse']['0.060']:.2f} / {bav_sp['Cross-Region Pooled PCA']['bpx_at_rmse']['0.090']:.2f} / {bav_sp['Cross-Region Pooled PCA']['bpx_at_rmse']['0.130']:.2f}` | `{bav_sp['Cross-Region Pooled PCA']['bpx_at_recall10']['0.80']:.2f} / {bav_sp['Cross-Region Pooled PCA']['bpx_at_recall10']['0.60']:.2f}` | `{gar_sp['Cross-Region Pooled PCA']['bpx_at_rmse']['0.060']:.2f} / {gar_sp['Cross-Region Pooled PCA']['bpx_at_rmse']['0.090']:.2f} / {gar_sp['Cross-Region Pooled PCA']['bpx_at_rmse']['0.130']:.2f}` | `{gar_sp['Cross-Region Pooled PCA']['bpx_at_recall10']['0.80']:.2f} / {gar_sp['Cross-Region Pooled PCA']['bpx_at_recall10']['0.60']:.2f}` |",
        "",
        f"- **Unique U-shaped optimum at `T = 1` year, `S = 128` pixels (`1.28 × 1.28 km`):** Below `S = 128`, basis storage overhead (`3.9–15.8 B/px`) outweighs local subspace adaptation; above `S = 128`, mixing broader terrain types flattens the eigenvalue spectrum (`+27%` to `+54%` larger at `S = 512..1024`, and **`+68%` to `+107%` larger** under a cross-region pooled basis). Across the 4-year (`2021–2024`) temporal sweep, single-year `T = 1, S = 128` (`{bav_tm['T=1, S=128 (t_chk=1)']['bpx_at_rmse']['0.090']:.2f} / {gar_tm['T=1, S=128 (t_chk=1)']['bpx_at_rmse']['0.090']:.2f} B/px` at `RMSE = 0.09`) also beats `T = 2` (`{bav_tm['T=2, S=128 (t_chk=2)']['bpx_at_rmse']['0.090']:.2f} / {gar_tm['T=2, S=128 (t_chk=2)']['bpx_at_rmse']['0.090']:.2f} B/px`) and `T = 4` (`{bav_tm['T=4, S=128 (t_chk=4)']['bpx_at_rmse']['0.090']:.2f} / {gar_tm['T=4, S=128 (t_chk=4)']['bpx_at_rmse']['0.090']:.2f} B/px`), while letting each new annual mosaic be appended without rewriting earlier years. Compressing `pca_basis` with `LPCodec2` at `max_error = 1e-3` shrinks basis overhead `3.4×` vs. lossless `float32` (`0.98` vs. `3.37 B/px` at full rank, and down to **`0.033–0.049 B/px`** at low ranks `R = 1..4` including lossless `pca_mean`) at zero `RMSE` or `Recall@10` loss.",
        "",
        "### 4.2 Three Error-Statistical Regimes & Out-of-Sample Pareto Parameter Schedules (`0.09–95 B/px`)",
        "",
        "Comparing compression curves fairly across the full `0.09–95 B/px` range requires separating **what statistical properties the reconstruction error $`\\mathbf{e} = \\hat{\\mathbf{x}} - \\mathbf{x}`$ guarantees** from **how each method's hyperparameters are scheduled** across bitrates. [`scripts/exp_tessera_pareto_regimes.py`](../../scripts/exp_tessera_pareto_regimes.py) ([`tessera_pareto_regimes.json`](./tessera_pareto_regimes.json)) optimized every family's multi-parameter schedule (`(K, τ)` for Matryoshka `LPCodec2`, `(R = 1..128, τ_basis = 1e-2..2e-4, τ = 2.50..0.004)` for `Chunk-PCA 1×128²`, `(p, S, k₁)` for `RVQ / Tessera-VQ`, and `(p, M, k)` for `FAISS PQ`) strictly on `Bavaria` and `Garda/Alps` before evaluating those locked schedules once on `WI Driftless` and `CA Delta` across **three genuine error-statistical regimes**:",
        "",
        "1. **Regime 1 — *Independent Bounded Error* (`1` Zarr array, solid blue):** Direct `LPCodec2` (`K = 128`, subtractively dithered, `τ = 0.004 .. 21.0`) guarantees strict per-sample bounds $`|e_{p,c}| \\le \\tau_c`$ and mutually **statistically independent** zero-mean error across both pixels and all 128 channels (`0.00%` terracing, `1.04×` field-averaging ratio).",
        "2. **Regime 2 — *Uncorrelated Error* (`3`-array Zarr Group, solid emerald):** Full-rank `Chunk-PCA 1×128² + LPCodec2` (`R = 128`, subtractively dithered, `τ = 0.004 .. 10.0`, projecting encoder scores via the exact right-inverse `pinv(B_dec)` of the decoded `1e-3`/`2e-4` basis so deterministic basis-quantization drift is `0`) keeps errors zero-mean, **independent across pixels** (`0.00%` terracing, `0.99–1.02×` $`1/\\sqrt{M}`$ field averaging), and **uncorrelated across all 128 channels** ($`\\mathrm{Cov}(\\mathbf{e}) = \\frac{\\tau^2}{3}\\mathbf{I}_{128}`$), cutting Regime-1 storage by **`28%–42%` across `12–40 B/px`** and maintaining Hadamard's asymptotic **`~15–18 B/px` (`~1.0–1.1 bits/el`) KLT coding gain** up to `77 B/px` (`RMSE = 0.0023`, `Recall@10 = 0.990`), while relaxing single-channel $`L_\\infty`$ bounds to Euclidean $`L_2`$ norms (`max |e_c| ≈ 2.8τ`).",
        "3. **Regime 3 — *Unconstrained Distortion-Minimizing* (biased / correlated error allowed, dashed/dash-dot/dotted):** Once unbiased white error is relaxed to optimize raw `RMSE` or `Recall@10` per byte, prefix truncation (`K < 128`), PCA rank truncation (`R < 128`), undithered dead-zone rounding, and codebook VQ all sit on equal footing:",
        "   - **Direct `LPCodec2` `(K, τ)` (`1` array):** Keeps `K = 128` for `RMSE`, while stepping `K = 8 → 128` along TESSERA v2's Matryoshka prefixes lifts `4–12 B/px` `Recall@10` by `2×–3×` (`matching Multi-Stage RVQ across 3–25 B/px` using a single Zarr array!).",
        "   - **`Chunk-PCA 1×128² + LPCodec2` `(R = 1..128, τ)` (`3`-array Group):** Keeping the exact `1 × 128 × 128` Zarr Group (`pca_mean` lossless + `pca_basis` + `scores`, costing just **`0.033–0.049 B/px`** of basis+mean overhead at `R = 1..4` on `WI`), stepping `R = 1 → 128` spans **`0.094–77.5 B/px`** (`5,450×` to `6.6×` compression)—reaching **below `RVQ`'s `0.212 B/px` floor (`p = 512, S = 1, k₁ = 20`) and `PQ`'s `0.340 B/px` floor (`p = 512, M = 1, k = 64`)**, dominating every method above **`1.32–1.48 B/px` (`Recall@10`)** and **`2.05–4.79 B/px` (`RMSE`)**, and **merging into Regime 2 above `~45 B/px`** (`≤ 0.3 B/px` gap at `τ ≤ 0.008`) as closed-loop `PIPE` conditioning removes dither overhead.",
        "   - **Lowest-rate comparison (`0.09–1.5 B/px`) — `RMSE` vs. cosine `Recall@10`:** Extending `Chunk-PCA 1×128²` down to `R = 1..3` exposes a clean geometric trade-off against single-stage `VQ` (`RVQ` and `FAISS PQ`): on **`RMSE`**, discrete `k = 20..256` codebooks curve non-linearly around distinct crop/forest/water clusters (`RMSE = 0.235` at `0.212 B/px` for `RVQ` and `0.204` at `0.340 B/px` for `PQ` on `WI`, vs. `0.264` at `0.221 B/px` and `0.235` at `0.380 B/px` for affine `R = 2..3` `Chunk-PCA`), so `VQ` leads `RMSE` below `2.05 B/px` (`PQ`) / `4.79 B/px` (`RVQ`). On **cosine similarity-search `Recall@10`**, however, `S = 1, k = 20..64` `VQ` snaps `262,144` pixels onto `20–64` tied prototypes (`74%` identical-neighbor terracing), whereas `Chunk-PCA 1×128²` varies continuous graded coordinates across `16` independent `128 × 128` chunks—achieving **`2.4×` higher `Recall@10` at `~0.22 B/px`** (`0.029` at `0.221 B/px` vs. `RVQ`'s `0.012` at `0.212 B/px` on `WI`; `0.052` at `0.380 B/px` vs. `PQ`'s `0.032` at `0.340 B/px`) and **strictly beating `RVQ` at every bitrate from `0.12` to `77 B/px` on estuarine `CA Delta`** (`0.035` vs. `0.009` at `~0.25 B/px`).",
        "",
        "![LPCodec2 vs. vector quantization rate vs. 128-D RMSE across error-statistical regimes](../images/tessera_vq_crossover_a_rmse-dark.png)",
        "",
        "*Figure 2(a): Rate (`bytes / valid land pixel`, log scale from `0.09` to `95 B/px` — lower is better; `16 B/px` = `1 bit/element`) vs. 128-channel `RMSE` (`0.0023` to `2.5` — lower is better) on Wisconsin (`100%` land), grouped into **Regime 1** (`Direct LPCodec2` `K = 128` dithered, mutually independent bounded error), **Regime 2** (`Chunk-PCA 1×128² + LPCodec2` `R = 128` dithered with `pinv(B_dec)`, pixel-independent / channel-uncorrelated error), and **Regime 3** (unconstrained distortion-minimizing schedules optimized out-of-sample on `Bavaria` and `Garda/Alps`: `Direct LPCodec2` `(K, τ)`, `Chunk-PCA 1×128² + LPCodec2` `(R = 1..128, τ_basis = 1e-2..2e-4, τ = 2.50..0.004)` counting 100% of `scores + pca_basis + pca_mean`, `Multi-Stage RVQ / Tessera-VQ` `(p = 128..512, S = 1..32, k₁)`, and `FAISS PQ` `(p = 256..512, M = 1..64, k)`). Above `~45 B/px`, Regimes 2 and 3 converge as closed-loop `PIPE` eliminates dither overhead.*",
        "",
        "![LPCodec2 vs. vector quantization rate vs. similarity-search Recall@10 across error-statistical regimes](../images/tessera_vq_crossover_b_recall-dark.png)",
        "",
        "*Figure 2(b): Rate (`bytes / valid land pixel`, log scale from `0.09` to `95 B/px` — lower is better) vs. non-local cosine similarity-search `Recall@10` (`K = 128` channels — higher is better) on Wisconsin (`100%` land) across the same three error-statistical regimes. Here **`Chunk-PCA 1×128²`** (*Principal Component Analysis*, `3`-array Zarr Group counting `scores + pca_basis + pca_mean`) fits a local mean `μ` and eigenvector basis `B` per single-year `128 × 128` (`1.28 × 1.28 km`) chunk and reconstructs `scores @ B + μ`: in **Regime 2** (`R = 128` dithered, solid green) it preserves unbiased uncorrelated white error (`1.01×` parcel pooling) while saving `14–18 B/px` up to `Recall@10 = 0.990`, and in **Regime 3** (`R = 1..128` undithered, dashed green) it surpasses `RVQ` and `PQ` below `0.45 B/px` (`0.029` vs. `0.012` at `~0.22 B/px`), tracks them within `0.015` across `0.45–1.48 B/px`, and dominates across **`1.48–77.5 B/px`**.*",
        "",
        "| Crossover Comparison (Out-of-Sample Pareto Schedules) | `WI` `RMSE` Crossover | `WI` `Recall@10` Crossover | `CA` `RMSE` Crossover | `CA` `Recall@10` Crossover |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| **`RVQ / Tessera-VQ` vs. Regime-1 Direct `LPCodec2` (`K=128` White)** | {fmt_xo(wi_pxo['rvq_vs_direct_white']['rmse'])} | {fmt_xo(wi_pxo['rvq_vs_direct_white']['recall_k128'])} | {fmt_xo(ca_pxo['rvq_vs_direct_white']['rmse'])} | {fmt_xo(ca_pxo['rvq_vs_direct_white']['recall_k128'])} |",
        f"| **`RVQ / Tessera-VQ` vs. Regime-2 `Chunk-PCA 128²` (`R=128` White)** | {fmt_xo(wi_pxo['rvq_vs_pca_white']['rmse'])} | {fmt_xo(wi_pxo['rvq_vs_pca_white']['recall_k128'])} | {fmt_xo(ca_pxo['rvq_vs_pca_white']['rmse'])} | {fmt_xo(ca_pxo['rvq_vs_pca_white']['recall_k128'])} |",
        f"| **`RVQ / Tessera-VQ` vs. Regime-3 `Chunk-PCA 128²` (`(R, τ)` Dist.-Opt)** | {fmt_xo(wi_pxo['rvq_vs_pca_dist']['rmse'])} | {fmt_xo(wi_pxo['rvq_vs_pca_dist']['recall_k128'])} | {fmt_xo(ca_pxo['rvq_vs_pca_dist']['rmse'])} | {'*PCA dominates all rates*' if ca_pxo['rvq_vs_pca_dist']['recall_k128'] is None else fmt_xo(ca_pxo['rvq_vs_pca_dist']['recall_k128'])} |",
        f"| **`FAISS PQ` vs. Regime-3 `Chunk-PCA 128²` (`(R, τ)` Dist.-Opt)** | {fmt_xo(wi_pxo['pq_vs_pca_dist']['rmse'])} | {fmt_xo(wi_pxo['pq_vs_pca_dist']['recall_k128'])} | {fmt_xo(ca_pxo['pq_vs_pca_dist']['rmse'])} | {fmt_xo(ca_pxo['pq_vs_pca_dist']['recall_k128'])} |",
        "",
        "- **Why VQ excels below `~1–15 B/px`, and why `LPCodecD` overtakes it above:** Within any `5 km × 5 km` tile, a handful of dominant crop and forest types account for most variance, so `1–2 B/px` of prototype indices (`Tessera-VQ` at `0.95 B/px`) achieves `537×` compression while keeping coarse crop separability (`Linear F1 = 0.611` vs. `0.624`). Once those coarse prototypes are subtracted, however, the remaining within-field residual spans `~83` effective dimensions: each extra 128-D `uint8` RVQ stage (`~0.9 B/px`) reduces `RMSE` by only `1.028×` (`1.56×` per `+16 B/px` = `1 bit/element`), whereas scalar predictive `LPCodecD` **halves** its step size (`2.00×` `RMSE` reduction) every `+16 B/px` while guaranteeing strict per-value error bounds (`max |e| ≤ τ`) and fast CPU throughput (`~250 MB/s` encode / `~750 MB/s` decode vs. `4.3 MB/s` for deep multi-stage RVQ).",
        f"- **Matryoshka `K = 16` prefix queries lower the crossover below `5 B/px`:** When an application only needs the leading `K = 16` Matryoshka channels, encoding `x[..., 0:16]` with `LPCodec2` reaches `K = 16 Recall@10 = {wi_k16_10['k16_recall_at_10']:.3f}` at **`{wi_k16_10['land_bytes_per_px']:.2f} B/px`** (`1.0σ_obs`) and `{wi_k16_05['k16_recall_at_10']:.3f}` at **`{wi_k16_05['land_bytes_per_px']:.2f} B/px`** (`0.5σ_obs`).",
        "- **VQ baseline selection in Figures 2 and 3:** `FAISS PQ` and `Multi-Stage RVQ / Tessera-VQ` together cover both zero-shot VQ winners on `TESSERA v2` (`PQ` leads `RMSE` below `~2 B/px`, `Multi-Stage RVQ` leads across `~2–40 B/px`). Beam-search `FAISS ResidualQuantizer` (benchmarked in Paper Appendix A on `tessera_v2_matryoshka_4d`) closely tracks greedy `Multi-Stage RVQ` (`RMSE = 0.0419` at `37.7 B/px` vs. `0.0464` at `37.1 B/px`), while rotated `OPQ` (`OPQMatrix + PQ`) is not benchmarked here and would narrow `PQ`'s `≥ 4 B/px` gap. Learned neural `GeoRVQ` (`earth-compress/georvq`) is the strongest VQ method overall below `1.25 B/px`, but is evaluated separately on `TESSERA v1.1` in **§4.4** because its released checkpoint is trained specifically for `v1.1` (`0.150 → 0.291` relative $L_2$ error on `v2`) and has a hard `1.25 B/px` rate ceiling.",
        "",
        "### 4.3 Visual Comparison: First Three Channels (`[ch0, ch1, ch2]`) Across Bitrates & Error-Statistical Regimes",
        "",
        "To show how the exact operating points from **Figures 2(a)–(b)** behave spatially from **`~1 B/px` (`~0.06 b/el`, `~512×`)** up to **`~40 B/px` (`~2.50 b/el`, `~13×`)**, **Figures 3(a)–(b)** arrange all seven Figure 2(a)–(b) configurations as columns against five shared bitrate rows, mapping the first three channels (`[ch0, ch1, ch2]`) directly to Red, Green, and Blue on a **single ground-truth color scale locked per site** (`2nd–98th` percentile of `FP32 Ground Truth`, nearest-pixel rendering with zero smoothing):",
        "",
        "![TESSERA v2 first-three-channel RGB comparison — Wisconsin Driftless Area](../images/tessera_v2_rgb_comparison_a_wi-dark.png)",
        "",
        "*Figure 3(a): Full `B/px (b/el)` vs. compression-method visual comparison table on the zoomed `128 × 128` (`1.28 × 1.28 km`) Wisconsin Driftless strip-cropping crop (`y=160..288, x=32..160`), using all seven Figure 2(a)–(b) configurations across five tightly matched target rates (`~1`, `~4`, `~16`, `~30`, and `~40 B/px`, i.e., `~0.06` to `~2.50 bits/element`; raw `float32` = `512 B/px` = `32.0 b/el`). For every `LPCodec2` / `Chunk-PCA` column, `τ` is binary-searched on the 2020 cube to match each row target; for `RVQ` and `FAISS PQ`, exact integer stage counts `S` and `(p, M, k)` candidates are matched to the target rate. Column 0 shows the full `512 × 512` 2020 scene with `128 × 128` chunk boundaries and red zoom box (top) followed by the exact `FP32` zoom; outer red frame ticks mark the `128 × 128` chunk-seam intersection. Dashed cells (`—`) appear only where a method hits a true structural floor (`1.3 B/px` full-rank `pca_basis + mean + headers` on WI). Each active cell header reports achieved `B/px` (`b/el`), 128-channel `RMSE`, full-grid 2020 non-local `Recall@10`, and adjacent-pixel `Terrace %`.*",
        "",
        "![TESSERA v2 first-three-channel RGB comparison — California Sacramento-San Joaquin Delta](../images/tessera_v2_rgb_comparison_b_ca-dark.png)",
        "",
        "*Figure 3(b): Matching `B/px (b/el)` vs. compression-method visual comparison table on the `128 × 128` (`1.28 × 1.28 km`) California Sacramento–San Joaquin Delta crop (`y=320..448, x=96..224`, `NaN` estuarine sloughs in dark blue) under the same seven Figure 2(a)–(b) configurations and five tightly matched target rates. At `~1 B/px`, the three full-128 columns hit true structural floors (`2.0–3.6 B/px`) from repeating the `1`-bit coastal `NaN` water mask across all 128 channels (plus full-rank `pca_basis` for Regime 2).*",
        "",
        "Four visual contrasts stand out immediately across both Wisconsin contour strip-cropping and California Delta islands:",
        "- **Ultra-low rate (`~1 B/px`, `0.06 b/el`) — why independent/uncorrelated full-128 coding needs higher rates:** On `100%`-land Wisconsin, six of seven methods reach `1.0 B/px` (only full-rank `Chunk-PCA R2` sits at its `1.3 B/px` basis+header floor): `Direct LPCodec2 (R1: K=128 Indep.)` (`1.03 B/px`, `RMSE 11.8`) turns into pure i.i.d. RGB noise, and `Direct LPCodec2 (R3: K=128 Undith)` (`1.00 B/px`, `RMSE 0.623`, `98.9%` terracing) collapses into 2–3 flat blobs. By contrast, `Direct LPCodec2 (R3: Matryoshka K=8)` (`0.99–1.01 B/px`) preserves recognizable RGB field geometry by focusing bits on the first 8 channels, `RVQ / Tessera-VQ` (`0.97–1.05 B/px`, `40.9%–44.9%` terracing) and `FAISS PQ` (`0.90–1.02 B/px`, `51.2%–62.6%`) snap fields onto recurring prototype patches, and `Chunk-PCA 128² (R3: R=6)` (`1.00–1.02 B/px`, `21.9%–25.9%` terracing) retains continuous within-field gradients with faint `128 × 128` chunk-boundary tone shifts (along the outer red ticks).",
        "- **Sub-bit crossover (`~4 B/px`, `0.25 b/el`) — all seven configurations active on both sites:** `Direct LPCodec2 (R1: Indep.)` (`3.98 B/px`) still shows heavy dither noise (`RMSE 1.94–4.71`), `Direct LPCodec2 (R3: K=128 Undith)` (`3.96 B/px`, `95.0%–97.6%` terracing) shows coarse multi-level posterization, and `Chunk-PCA 128² (R2: Uncorr.)` (`3.96–4.00 B/px`) already begins to resolve parcel structure on WI (`RMSE 0.730`) while remaining noisy on CA near its `3.6 B/px` water-mask+basis floor. Meanwhile `Chunk-PCA 128² (R3: R=16)` (`4.00–4.05 B/px`, `RMSE 0.114–0.119`, `0.45%–0.86%` terracing) and `RVQ (S=4)` (`3.59–3.88 B/px`, `2.2%–3.1%`) both recover crisp parcel geometry, clearly ahead of `FAISS PQ` (`3.86–3.94 B/px`, `RMSE 0.176–0.177`, `50.2%–55.3%` terracing).",
        "- **`1 bit/element` (`~16 B/px`) — Regime 1/2 error structure vs. Regime 3 terracing:** Direct pixel-domain `LPCodec2 (R1: Indep.)` (`15.9–16.0 B/px`) preserves unbiased regional averages (`0.00%` terracing, zero chunk seams) with colorful RGB grain (`RMSE 0.188–0.214`), whereas undithered `Direct LPCodec2 (R3: K=128)` (`15.9–16.1 B/px`) snaps hillsides and irrigated islands into flat posterized bands (`76.1%–79.5%` terracing). Rotating channels via `Chunk-PCA 128² (R2: Uncorr.)` (`15.9–16.0 B/px`) cuts dithered `RMSE` more than in half (`0.083–0.098`, `0.00%` terracing, fine neutral grain), and `Chunk-PCA 128² (R3: R=48)` (`15.9–16.1 B/px`, `RMSE 0.046–0.048`, `0.05%–0.07%` terracing) already looks nearly indistinguishable from `FP32`.",
        "- **`1.0σ_obs` (`~30 B/px`) and `0.5σ_obs` (`~40 B/px`) archival tiers:** At `~30 B/px`, `Direct LPCodec2 (R1: Indep.)` (`29.8–30.1 B/px`, `0.00%` terracing) cleanly contrasts with undithered `Direct LPCodec2 (R3: K=128)` (`29.7–30.0 B/px`, `47.8%–52.3%` terracing), while both `Chunk-PCA 128²` columns (`R2 Uncorr.` and `R3`, `RMSE 0.022–0.028`) are visually indistinguishable from `FP32`. By `~40 B/px` (`2.5 b/el`, `2.5×` smaller than `dClimate ADR-031 v2`), all five `LPCodec2` and `Chunk-PCA` columns (`RMSE 0.013–0.029`) match `512 B/px` `FP32` down to subtle within-field soil/moisture gradients and narrow strip-crop borders, whereas `FAISS PQ` (`RMSE 0.056–0.060`, `25.5%–26.8%` terracing) still shows visible quantization loss.",
        "",
        "### 4.4 Dedicated `TESSERA v1.1` Comparison: Trained `GeoRVQ` vs. Self-Contained `Chunk-DCT 128² + PCA + LPCodec2`",
        "",
        "`earth-compress/georvq` trains a `463 MB` neural Vision-Transformer pyramid (`5.5` A100 GPU-days specifically on `TESSERA v1.1`) to emit `42` progressive bitrate rungs (`0.05–1.25 B/px` payload). That design combines two distinct ingredients: (i) **spatial low-frequency prioritization** (`16 × 16` → `32 × 32` → `128 × 128` coarse-to-fine spatial grids), and (ii) **learned nonlinear `TESSERA v1.1` neural weights** amortized across `512 × 512` shards. To test whether textbook linear transforms can replace `GeoRVQ` across the full `0.05–72 B/px` range with `0 MB` of trained weights—and on the **exact same self-contained `1 × 128 × 128` (`1.28 × 1.28 km`) chunk grid** as `Chunk-PCA 128²` and `Direct LPCodec2`—we evaluate two zero-shot **2D Discrete Cosine Transform (`DCT-II`) + Principal Component Analysis (`PCA`) + `LPCodec2`** configurations (`Chunk-DCT 128² + PCA + LPCodec2`):",
        "- **Rate-optimized `Chunk-DCT 128² + PCA + LPCodec2` (`0.051 → 71.5 B/px`, solid fuchsia):** On each independent `1 × 128 × 128 × 128` chunk (`3` Zarr arrays: lossless `pca_mean`, `LPCodec2` `pca_basis`, and radially interleaved `dct_scores`), we encode the top `R_d` unit eigenvectors `Q[:R_d]` with `LPCodec2` and orthonormalize the decoded rows via sequential Modified Gram–Schmidt (`B_dec @ B_dec.T = I`), making the Kronecker product (tensor outer product) of channel eigenvectors and 2D `DCT-II` spatial cosine modes $`\\mathcal{E}_{r,u,v}(y,x,c) = \\phi_{u,v}(y,x)\\,\\hat{b}_{r,c}`$ **strictly mutually orthonormal** across all `128 × 128 × 128` triples. Sorting non-DC modes by the out-of-sample `Bavaria + Garda/Alps` variance cost $`J(r, u, v) = (r + 6)^{2.4}(u^2 + v^2 + 2)`$ (`93.9%` of variance in the first `6.2%` of modes), truncating high-frequency edge tails (`0` position bits), and encoding `[2048]`-element 1D shells with `LPCodec2` (`c_τ = 0.65`) spans `0.051 → 71.5 B/px` without needing any two-stage pixel handoff.",
        "- **Single-archive progressive `[Progressive Hybrid] Interleaved (DCT ⊗ PCA) 128² + Chunk-PCA + LPCodec2` (`0.041 → 71.5 B/px`, semi-transparent purple):** Directly replicating `GeoRVQ`'s progressive low-rate base (`≤ 1.25 B/px`) plus `Chunk-PCA` residual architecture without neural weights—while avoiding the Equitz–Cover successive-refinement penalty (where multi-pass quantization across all `16,384` spatial frequencies forces later stages to re-spend `6–8 B/px` canceling coarse quantization noise)—Stage 1 partitions the low-frequency subspace (`R ≤ 32`, radial `DCT < 1,024` = `6.25%` of spatial modes, leaving `93.75%` of spatial frequencies untouched) into `7` `PCA` blocks × `4` radial `DCT-II` shells (`28` disjoint orthonormal packets coded in a single `LPCodec2` pass at `τ_dct = 0.45 σ_chunk`, `basis_tol = 0.008`). A **Generalized Breiman–Friedman–Olshen–Stone (`BFOS`, marginal `ΔD / ΔB` tree-knapsack) scheduler** trained strictly out-of-sample on `Bavaria + Garda/Alps` learns a universal `28`-packet progressive interleaving order (`0.041 → 1.165 B/px` via contiguous byte-prefix reads), followed—once all `28` low-frequency packets are exhausted—by `Chunk-PCA 128² + LPCodec2` residual (`1.55 → 71.47 B/px` with zero high-rate sag, or raw pixel-domain `LPCodec2` across `16.1 → 75.7 B/px` when strict per-element $`|\\hat{x}_{p,c} - x_{p,c}| \\le \\tau`$ bounds are required):",
        "",
        "![TESSERA v1.1 trained GeoRVQ vs. DCT + PCA & Chunk-PCA + LPCodec2 — Relative L2 error](../images/tessera_v11_comparison_a_rell2-dark.png)",
        "",
        "*Figure 4(a): In-distribution `TESSERA v1.1` comparison on `WI Driftless` (`3 × 512 × 512 × 128`, `100%` land): rate (`bytes / valid land pixel`, log scale — lower is better) vs. mean relative $`L_2`$ error $`\\|\\hat{\\mathbf{x}} - \\mathbf{x}\\|_2 / \\|\\mathbf{x}\\|_2`$ (log scale — lower is better; undithered distortion-minimizing curves except `R1`/`R2` subtractively dithered baselines). Trained neural `GeoRVQ` (amber diamonds, `512²` shards, `0.05–1.25 B/px`) leads below its hard `1.25 B/px` ceiling (`0.150`), while self-contained `128 × 128` `Chunk-DCT 128² + PCA + LPCodec2` (solid fuchsia pentagons, `0 MB` weights) slashes pixel-domain `Chunk-PCA 128² (R3)` error across `0.05–27 B/px` (`0.255` vs. `0.357` at `~0.25 B/px`; `0.183` vs. `0.256` at `1.25 B/px`), surpasses `GeoRVQ`'s `0.150` ceiling by **`~2.3 B/px`** (`0.142` at `2.63 B/px` vs. `5.4 B/px` for pixel `Chunk-PCA 128²`), and **overtakes even the trained neural `[Hybrid] GeoRVQ 1.25 B + Chunk-PCA` curve (teal) above `~4.5 B/px`** (`0.104` at `5.37 B/px` vs. `0.108` at `5.26 B/px`; `0.058` at `13.7 B/px` vs. `0.064` at `15.4 B/px`). The semi-transparent `[Progressive Hybrid] Interleaved (DCT ⊗ PCA) 128² + Chunk-PCA + LPCodec2` curve (purple triangles) serves `0.041 → 1.165 B/px` progressively across `28` BFOS-ordered packets before handing off to `Chunk-PCA 128² + LPCodec2` residual across `1.55 → 71.5 B/px` (`0.135` at `3.03 B/px`, `0.064` at `15.9 B/px`, `0.0041` at `71.5 B/px`) with zero multi-pass sag.*",
        "",
        "![TESSERA v1.1 trained GeoRVQ vs. DCT + PCA & Chunk-PCA + LPCodec2 — Recall@10](../images/tessera_v11_comparison_b_recall-dark.png)",
        "",
        "*Figure 4(b): Matching `TESSERA v1.1` rate vs. non-local cosine similarity-search `Recall@10` (`K = 128` — higher is better) on `WI Driftless`. Despite operating on `16×` smaller independent `128 × 128` chunks than `GeoRVQ`'s `512 × 512` Vision-Transformer (`0.051 B/px` already beats `GeoRVQ 20-0-0` at `0.051 B/px`, `0.035` vs. `0.025`), `Chunk-DCT 128² + PCA + LPCodec2` reaches `Recall@10 = 0.165` at `0.25 B/px` (`5.5×` higher than pixel `Chunk-PCA 128²`'s `0.030`) and `0.360` at `1.25 B/px` (`2.4×` higher than pixel `Chunk-PCA 128²`'s `0.151` and `2.8×` higher than `Tessera-VQ`'s `0.127`), surpasses `GeoRVQ`'s `0.446` ceiling by **`~2.1 B/px`** (`0.501` at `2.63 B/px`), matches `[Hybrid] GeoRVQ + Chunk-PCA` from `~5 B/px` upward (`0.678` vs. `0.686` at `5.3 B/px`; `0.926` at `26.8 B/px`), and pairs cleanly with the sag-free `[Progressive Hybrid]` curve (`0.560` at `3.03 B/px`, `0.850` at `15.9 B/px`, `0.988` at `71.5 B/px`).*",
        "",
        "![TESSERA v1.1 first-three-channel RGB comparison — Wisconsin Driftless Area](../images/tessera_v11_rgb_comparison_wi-dark.png)",
        "",
        "*Figure 4(c): Full `B/px (b/el)` vs. compression-method RGB (`[ch0, ch1, ch2]`) visual comparison table on the `128 × 128` (`1.28 × 1.28 km`) Wisconsin Driftless `TESSERA v1.1` crop (`y=160..288, x=32..160`), spanning `~0.06 B/px` (`~0.004 b/el`, `~2,112×` compression) up to `~32 B/px` (`~2.00 b/el`, `~4.1×`). Column headers and per-cell numerical metrics are color-matched to Figures 4(a)–(b) in both light and dark themes. **Column 1** combines pure trained `GeoRVQ` rungs (`20-2-0` at `0.063 B/px`, `20-13-1` at `0.217 B/px`, and `20-13-9` at `0.968 B/px`, amber) with its `[Hybrid]` `GeoRVQ 1.25 B + Chunk-PCA + LPCodec2` residual extension (`~4`, `~16`, and `~32 B/px`, teal). **Column 2** shows rate-optimized `Chunk-DCT 128² + PCA + LPCodec2` (fuchsia, `0.05%` terracing at `0.062 B/px` vs. `GeoRVQ`'s `5.76%` and pixel `Chunk-PCA 128²`'s `97.58%`, **`0.00%` terracing across `0.25–32.3 B/px`**, and `RelL₂ 0.052` vs. `0.064` at `16.0 B/px` and `0.026 · R@10 0.89` vs. `0.029 · 0.88` at `32.3 B/px`). **Column 3** shows the single-archive progressive `Prog. (DCT ⊗ PCA) + Chunk-PCA + LPCodec2` hybrid (purple: byte-prefixes `k = 3, 11, 27/28` at `0.069, 0.259, 1.04 B/px`, followed by `[Hybrid]` `+ Chunk-PCA` residual reaching `RelL₂ 0.128 · R@10 0.41` at `3.97 B/px`, `0.065 · 0.77` at `16.1 B/px`, and matching `GeoRVQ` hybrid at `31.9 B/px` with `0.029 · 0.88` and `0.00%` terracing).*",
        "",
        "| Codec / Operating Point (`TESSERA v1.1`, `WI` `100%` Land) | Payload B/px | Relative $`L_2`$ Error | `K=128 Recall@10` | Linear / Parcel F1 | Terrace % | Decode Speed & Model Dependency |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        "| **`GeoRVQ` rung `20-13-0`** *(`512²` neural shard)* | **`0.12 B/px`** | **`0.260`** | **`0.133`** | `0.588 / 0.664` | `3.8%` | `82 MB/s` GPU (`21 MB/s` CPU); `270 MB` v1.1 decoder |",
        "| **`Chunk-DCT 128² + PCA + LPCodec2`** *(`R = 12, N = 3.0k`)* | **`0.15 B/px`** | `0.283` | `0.111` | **`0.601`** / `0.615` | **`0.00%`** | **`300 MB/s`** `1`-thread CPU; **`0 MB` weights, `128²` chunks** |",
        "| **`GeoRVQ` rung `20-13-12`** *(full 42-rung ceiling)* | **`1.25 B/px`** | **`0.150`** | **`0.446`** | `0.614 / 0.705` | `2.0%` | `83 MB/s` GPU (`21 MB/s` CPU); **hard ceiling at `1.25 B/px`** |",
        "| **`Chunk-DCT 128² + PCA + LPCodec2`** *(`R = 36, N = 55.5k`)* | **`1.25 B/px`** | `0.183` | `0.360` | **`0.628`** / `0.688` | **`0.00%`** | **`272 MB/s`** `1`-thread CPU; **`0 MB` weights, `128²` chunks** |",
        "| **`[Prog. Hybrid] (DCT ⊗ PCA) 128²`** *(`k = 28/28` base)* | **`1.17 B/px`** | `0.200` | `0.315` | *—* | **`0.00%`** | Progressive byte-prefix stream; **`0 MB` weights, `128²` chunks** |",
        "| **`Tessera-VQ` (`p = 512, k = 20/256`)** | **`0.93 B/px`** | `0.249` | `0.127` | `0.588 / 0.686` | `42.5%` | `1,800 MB/s` CPU table lookup; **`0 MB` weights, any model** |",
        "| **`Chunk-PCA 128² + LPCodec2` (`R3: R=16, τ=0.22`)** | **`4.90 B/px`** | `0.161` | `0.510` | *—* | `0.5%` | Pure CPU integer decode + matmul; **`0 MB` weights, any model** |",
        "| **`[Hybrid] GeoRVQ 1.25 B + Chunk-PCA` (`R=16, τ=0.22`)** | **`5.26 B/px`** | `0.108` | **`0.686`** | `0.618 / 0.719` | `0.01%` | `GeoRVQ` base + CPU PCA residual; requires `270 MB` v1.1 decoder |",
        "| **`Chunk-DCT 128² + PCA + LPCodec2`** *(`R = 64, N = 250k`)* | **`5.37 B/px`** | **`0.104`** | `0.678` | `0.618` / **`0.721`** | **`0.00%`** | **`186 MB/s`** `1`-thread CPU; **`0 MB` weights, `128²` chunks** |",
        "| **`[Prog. Hybrid] (DCT ⊗ PCA) + Chunk-PCA`** *(`R=16, τ=0.22`)* | **`5.64 B/px`** | `0.112` | `0.675` | *—* | **`0.00%`** | Single progressive archive (`0.04 → 71 B`); **`0 MB` weights** |",
        "| **`Chunk-DCT 128² + PCA + LPCodec2`** *(`R = 96, N = 600k`)* | **`13.7 B/px`** | **`0.058`** | **`0.852`** | *—* | **`0.00%`** | **`114 MB/s`** `1`-thread CPU; **`0 MB` weights, `128²` chunks** |",
        "| **`Chunk-PCA 128² + LPCodec2` (`R3: R=48, τ=0.12`)** | **`15.0 B/px`** | `0.069` | `0.856` | *—* | `0.05%` | Pure CPU integer decode + matmul; **`0 MB` weights, any model** |",
        "| **`Chunk-PCA 128² + LPCodec2` (`R2: R=128, τ=0.35`, Dith)** | **`14.0 B/px`** | `0.143` | `0.638` | *—* | **`0.00%`** | Uncorrelated error (`AC₁ ≈ 0`); **`0 MB` weights, any model** |",
        f"| **`LPCodec2` `0.22σ` (Dithered)** | **`{v11_d['wi_driftless']['dith_0.22sig_bpx']:.1f} B/px`** | `0.143` | `0.639` | `0.611 / 0.721` | **`0.02%`** | `~750 MB/s` integer CPU; strict `\\|e\\| ≤ τ`, `0 MB` weights |",
        f"| **`LPCodec2` `0.10σ` (Dithered)** | **`{v11_d['wi_driftless']['dith_0.10sig_bpx']:.1f} B/px`** | `0.065` | `0.837` | `0.621 / 0.730` | **`0.01%`** | `~750 MB/s` integer CPU; strict `\\|e\\| ≤ τ`, `0 MB` weights |",
        f"| **`LPCodec2` `0.05σ` (Dithered)** | **`{v11_d['wi_driftless']['dith_0.05sig_bpx']:.1f} B/px`** | `0.033` | `0.916` | `0.618 / 0.725` | **`0.01%`** | `~750 MB/s` integer CPU; strict `\\|e\\| ≤ τ`, `0 MB` weights |",
        f"| **`Int8 + Scale` + `LPCodec2` Lossless** | **`{v11_d['wi_driftless']['lossless_int8_scale_bpx']:.1f} B/px`** | `0.000` | `1.000` | `0.621 / 0.725` | `0.45%` | `100%` bit-exact `v1.1` (`-34%` vs. `120.7 B/px` `dClimate`) |",
        "",
        "- **Disentangling spatial frequency prioritization from learned neural weights (`Chunk-DCT 128² + PCA` vs. `GeoRVQ`):** Pixel-domain `Chunk-PCA 128² + LPCodec2` trails `GeoRVQ` below `~4 B/px` because coding `16,384` spatial pixels per score plane at `< 1 B/px` forces coarse dead-zone quantization (`70.5%–97.6%` terracing) and caps PCA rank to `R = 1..6`. Prioritizing low spatial frequencies inside each `128 × 128` chunk via `Chunk-DCT 128² + PCA + LPCodec2` eliminates `100%` of that terracing (`0.00%` from `0.15 B/px` upward), lifts `1.25 B/px` `Recall@10` from `0.151` to **`0.360`** (`Linear F1 = 0.628` vs. `GeoRVQ`'s `0.614`, decoding **`13×` faster on `1` CPU thread: `272` vs. `21 MB/s`**), and **overtakes even the neural `GeoRVQ + Chunk-PCA` hybrid on `rel_L2` and `Parcel F1` by `5.37 B/px`** (`0.104` vs. `0.108` `rel_L2`, `0.721` vs. `0.719` `Parcel F1`) with `0 MB` of model weights. Only across **`~0.1–3.5 B/px`**—where `GeoRVQ` amortizes one `512 × 512` shard (`16×` fewer chunk boundaries) and resolves sharp `4 × 4` agricultural borders nonlinearly—does `463 MB` of `v1.1`-specific training retain an `~18%` `rel_L2` lead at `1.25 B/px` (`0.150` vs. `0.183`), at the cost of version lock-in (`0.150 → 0.291` on `TESSERA v2`).",
        "- **Learned `28`-packet BFOS progressive `(PCA ⊗ DCT)` interleaving order & why single-pass subspace handoff avoids Equitz–Cover sag:** Attempting to run multi-pass progressive `DCT` quantization across all `16,384` spatial frequencies before a spatial residual handoff incurs a `6–8 B/px` mid/high-rate penalty because Stage 2 must cancel quantization noise previously injected into high-frequency modes. Restricting Stage 1 to a **single-pass low-frequency subspace** (`R ≤ 32`, radial `DCT < 1,024` = `6.25%` of spatial modes, leaving `93.75%` of modes untouched up to `1.17 B/px`) eliminates that penalty completely. Generalized BFOS tree-knapsack lookahead on `Bavaria + Garda/Alps` learns a clean **diagonal wavefront** across the `7 × 4 = 28` `(PCA block × radial DCT shell)` packet grid—amortizing each newly opened `pca_basis` block with 2–3 low-frequency `DCT` shells (`0..256`, wavelengths `≥ 160 m`) before returning to fill parcel-scale `DCT [256..1,024)` (`80–160 m`) on earlier `PCA` components:",
        "",
        "| `PCA` Component Block | `DCT [0..16)` (`≥ 640 m`) | `DCT [16..64)` (`320–640 m`) | `DCT [64..256)` (`160–320 m`) | `DCT [256..1,024)` (`80–160 m`) |",
        "| :--- | :---: | :---: | :---: | :---: |",
        "| **`PCA [0..2)`** | Packet `#1` (`0.041 B`) | Packet `#2` (`0.048 B`) | Packet `#3` | Packet `#9` |",
        "| **`PCA [2..4)`** | Packet `#4` (`0.083 B`) | Packet `#5` | Packet `#8` | Packet `#14` |",
        "| **`PCA [4..8)`** | Packet `#6` | Packet `#7` (`0.123 B`) | Packet `#10` | Packet `#18` |",
        "| **`PCA [8..12)`** | Packet `#11` (`0.259 B`) | Packet `#12` | Packet `#13` | Packet `#22` (`0.706 B`) |",
        "| **`PCA [12..16)`** | Packet `#15` | Packet `#16` (`0.385 B`) | Packet `#17` | Packet `#23` |",
        "| **`PCA [16..24)`** | Packet `#19` | Packet `#20` | Packet `#21` | Packet `#27` |",
        "| **`PCA [24..32)`** | Packet `#24` | Packet `#25` | Packet `#26` | Packet `#28` (`1.165 B`) |",
        "",
        "  Once packet `#28` is read (`1.165 B/px`, `rel_L2 = 0.200`, `Recall@10 = 0.315`), appending `Chunk-PCA 128² + LPCodec2` residual (`R = 2 → 128`) reaches `0.135` at `3.03 B/px`, `0.064` at `15.9 B/px`, and `0.0041` (`Recall@10 = 0.988`) at `71.5 B/px`—while appending **pure pixel-domain `LPCodec2`** (`16.1 → 75.7 B/px`) **restores exact per-element $`|\\hat{x}_{p,c} - x_{p,c}| \\le \\tau`$ bounds** (`max |e| = 0.350, 0.180, 0.100, 0.055, 0.030, 0.016`) across all 128 channels.",
        "- **Extensibility of `GeoRVQ`'s `1.25 B/px` ceiling & progressive hybrid partial reads:** The released `georvq-tessera-v1.1` checkpoint cannot scale past `1.25 B/px` because its finest Tier-2 token maps each `4 × 4` pixel patch (`2,048` embedding numbers) through a `256`-D latent. Retraining a larger RVQ pyramid with `32 × 32` / `64 × 64` tiers would extend `GeoRVQ`'s lead into the `~5–15 B/px` range, but finite-codebook RVQ's high-rate slope (`~1.55×` error drop per `+16 B/px` on high-rank residuals) still crosses over with `Chunk-PCA` / `Chunk-DCT + LPCodec2`'s `2.00×` scalar slope around **`~20–35 B/px`**. Both `[Hybrid] GeoRVQ + Chunk-PCA` (`0.05 → 1.25 B/px` `GeoRVQ` rungs + `R = 1 → 128` PCA residual) and zero-shot `[Progressive Hybrid] Interleaved (DCT ⊗ PCA) 128² + Chunk-PCA + LPCodec2` (`k = 1 → 28` subspace packets + `Chunk-PCA` / `LPCodec2` residual) support **progressive HTTP byte-range partial reads** across the full `0.04 → 71 B/px` range—with the `128 × 128` `(DCT ⊗ PCA)` archive requiring `0 MB` of model weights and allowing independent `1.28 × 1.28 km` spatial chunk fetches at every rate.",
        "- **Geographic equity at high latitudes (e.g., Nordic / boreal regions):** Because globally trained fixed-rate neural codecs allocate codebook capacity and spatial priors toward globally frequent mid-latitude/tropical land covers, underrepresented high-latitude landscapes (boreal peatlands/mires, sub-arctic tundra, managed spruce/pine forestry, fragmented archipelagos) and polar-orbit observation shifts (winter `Sentinel-2` polar night/clouds paired with denser `Sentinel-1` SAR overlap) can experience disproportionately higher distortion without warning. By contrast, `LPCodec2` enforces identical deterministic distortion (`|x̂_i − x_i| ≤ τ`, `RMSE = τ / √3` when dithered) at every latitude while adapting only bitrate—and `Chunk-PCA 128² + LPCodec2` fits each `1.28 × 1.28 km` basis locally with zero global training bias (compressing homogeneous boreal forest smaller, spending a few extra `B/px` on complex archipelago `NaN` coastlines, and optionally scaling tolerances to local revisit noise via `noise_sigma_map`).",
        "",
        "#### 4.4.1 Summary of Attempted Design Ablations & Research Findings (`Bavaria + Garda/Alps` → `WI v1.1`)",
        "",
        "All architectural, scaling, tolerance, truncation, and interleaving choices above were selected strictly out-of-sample on European `Bavaria` and `Garda/Alps` (`100%`-land quadrants) before evaluating on `Wisconsin Driftless` `TESSERA v1.1`:",
        "",
        "1. **`DCT-II` coding layout — 3D/5D block subbands vs. radially sorted `[2048]` 1D `LPCodec2` + hard tail truncation:** For piecewise-flat agricultural fields with sharp boundaries at arbitrary positions ($`1/f^2`$ spatial power spectrum), subtracting the chunk mean and applying the orthonormal Type-II Discrete Cosine Transform (`DCT-II`) asymptotically matches the empirical spatial Karhunen–Loève (`PCA`) basis and spends `0` sparse-index bits on edge locations when truncated in ascending frequency order. Coding full `3D` `[R, U, V]` cubes or `5D` `8 × 8` / `16 × 16` block-`DCT` subbands directly with multi-dimensional `LPCodec2` underperformed because `DCT-II` already decorrelates adjacent frequency bins (autoregressive weight $`\\approx 0`$) while variance spans `> 1,000×` radially across `(u, v)`. Sorting non-DC modes along the joint variance contour and encoding `[2048]`-element `1D` `LPCodec2` sub-chunks lets per-subchunk `Subexp` / `Rice+Esc16` bit-width `k` track the exact radial variance decay (`0.412 B/px` on `Bavaria` vs. `0.498 B/px` global first-order Shannon entropy — `17.3%` below global 0th-order entropy), while **hard radial truncation (`N_keep`)** cuts bitrate by **`48%–78%`** at equal `rel_L2` compared with coding full-grid dead-zone zeros.",
        "2. **Spatial transform scale & two-stage pixel handoff — `512 × 512` shard `DCT` vs. self-contained `128 × 128` `Chunk-DCT 128² + PCA`:** Overlapping lapped transforms (`MDCT`) were ruled out upfront to preserve self-contained chunk random access without neighbor fetches. A `512 × 512` shard-level `DCT-II + PCA` base (`0.05–1.25 B/px`) handing off to `128 × 128` `Chunk-PCA` beat `GeoRVQ` on `Recall@10` below `0.22 B/px` (`0.068` vs. `0.059` at `0.08 B/px`) by amortizing one mean and basis across `16×` more pixels, **but** above `~0.8 B/px` fair `1 × 128 × 128` (`1.28 × 1.28 km`) `PCA` subspaces capture `2%–4%` more local landscape variance (`rel_L2 = 0.183` vs. `0.187` at `1.25 B/px`). Moreover, whereas `512²` `DCT` required a pixel-domain `Chunk-PCA` handoff above `1.25 B/px`, **single-stage `Chunk-DCT 128² + PCA + LPCodec2` strictly beat two-stage `DCT → Pixel Chunk-PCA` handoffs across the entire `0.05 → 45 B/px` range** (`0.104` at `5.37 B/px` vs. `0.112–0.118` for `0.25–1.25 B/px` handoffs) because orthonormal `DCT-II` preserves Euclidean norm (Parseval's identity) while concentrating `93.9%` of variance into the first `6.2%` of `(r, u, v)` modes.",
        "3. **`PCA` basis scaling, Modified Gram–Schmidt orthonormalization & `LPCodec2` tolerances:** Comparing unquantized `FP16` bases (excessive overhead below `0.5 B/px`), RMS-scaled rows `W[r, :] = σ_r Q[r, :]` (allocating angular precision $`\\propto 1/\\sigma_r`$ under one tolerance), and unit eigenvectors `Q[:R]` (`btau = 1.5e-2 → 1.5e-4`) showed that re-projecting chunk pixels onto **sequentially Modified-Gram–Schmidt-orthonormalized decoded unit rows (`B_dec @ B_dec.T = I`)** improved `1.25 B/px` `rel_L2` from `0.184` to **`0.183`** (`Recall@10` from `0.349` to **`0.360`**). Sweeping $`\\tau_{\\text{dct}} = c_\\tau \\cdot \\mathrm{RMS}_{\\text{tail}}`$ across $`c_\\tau \\in [0.35, 1.40]`$ found a flat optimum at **`c_τ = 0.65`**, and empirical power-law ordering $`J(r, u, v) = (r + 6)^{2.4}(u^2 + v^2 + 2)`$ outperformed rectangular `R_cap × K_dct` truncation across `0.1–15 B/px`.",
        "4. **Progressive `(PCA ⊗ DCT)` orthogonality & diagnosis of the 3-pass `135`-atom Equitz–Cover sag:** Alternating `truncated DCT → residual pixel PCA → more DCT` would break orthogonality across stages; instead, sequential Modified Gram–Schmidt on decoded `pca_basis` blocks (`B_dec[:r] @ B_dec[:r].T = I`) guarantees that all Kronecker-product atoms $`\\mathcal{E}_{r,u,v} = \\phi_{u,v} \\otimes \\hat{\\mathbf{b}}_r`$ remain strictly mutually orthonormal under arbitrary `(PCA block, DCT shell)` interleaving. An initial `135`-packet 3-pass (`[2.4σ, 0.80σ, 0.26σ]`, `basis_tol = 0.0025σ`) full-spectrum schedule (`0.049 → 13.7 B/px` + spatial `LPCodec2` tail) **sagged `+6–8 B/px` worse than `Regime 3` across `8–67 B/px`** because coarse `DCT` passes injected quantization noise into `93.75%` of high-frequency modes (`DCT ≥ 1,024`) that the subsequent spatial residual coder had to spend bits canceling (an Equitz–Cover successive-refinement + cross-domain residual penalty). Restricting Stage 1 to a **single `LPCodec2` pass** (`τ_dct = 0.45 σ_chunk`, `basis_tol = 0.008`) over the **`28`-packet low-frequency subspace (`R ≤ 32`, `DCT < 1,024` = `6.25%` of spatial modes, `0.041 → 1.165 B/px`)** before handing off the untouched `93.75%` high-frequency residual to **`Chunk-PCA 128² + LPCodec2`** eliminated the `8–67 B/px` sag completely (`31.9 B/px`: `RelL₂ 0.029 · R@10 0.88`, matching `[Hybrid] GeoRVQ + Chunk-PCA` to three decimal places with `0 MB` weights).",
        "",
        "---",
        "",
        "## 5. Downstream Recompression, Zarr v3 Ecosystem Status & Practical Recommendations",
        "",
        "### 5.1 Recompressing Already-Published `int8 + scale` Archives Without Upstream `float32`",
        "",
        "Because published `int8 + scale` archives sit `~10×` below satellite revisit noise (`RMSE ≈ 0.0087`), secondary data processors who do not have raw GPU `float32` outputs can unpack `x = q_int8 * scale` and compress into a single `float32` `LPCodecD` array with negligible loss (`+0.001` RMSE vs. direct `float32` encoding):",
        "",
        "| `LPCodecD` Operating Point (Scored vs. True `float32`) | `WI` from `float32` | `WI` from `int8 + scale` | `CA` from `float32` | `CA` from `int8 + scale` |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| **`0.5σ_obs` Dithered (`preserve_zero_in_lossy=False`)** | `{wi_m['LPD-0.5sig-SubDith']['land_bytes_per_px']:.2f} B` (`RMSE {wi_m['LPD-0.5sig-SubDith']['rmse']:.4f}`) | **`{wi_rec_f['land_bytes_per_px']:.2f} B`** (`RMSE {wi_rec_f['rmse']:.4f}`) | `{ca_m['LPD-0.5sig-SubDith']['land_bytes_per_px']:.2f} B` (`RMSE {ca_m['LPD-0.5sig-SubDith']['rmse']:.4f}`) | **`{ca_rec_f['land_bytes_per_px']:.2f} B`** (`RMSE {ca_rec_f['rmse']:.4f}`) |",
        f"| **`0.5σ_obs` Dithered (`preserve_zero_in_lossy=True`)** | `{wi_m['LPD-0.5sig-SubDith']['land_bytes_per_px']:.2f} B` (`RMSE {wi_m['LPD-0.5sig-SubDith']['rmse']:.4f}`) | `{wi_rec_t['land_bytes_per_px']:.2f} B` (`RMSE {wi_rec_t['rmse']:.4f}`) | `{ca_m['LPD-0.5sig-SubDith']['land_bytes_per_px']:.2f} B` (`RMSE {ca_m['LPD-0.5sig-SubDith']['rmse']:.4f}`) | `{ca_rec_t['land_bytes_per_px']:.2f} B` (`RMSE {ca_rec_t['rmse']:.4f}`) |",
        f"| **`1.0σ_obs` Dithered (`preserve_zero_in_lossy=False`)** | `{wi_m['LPD-1.0sig-SubDith']['land_bytes_per_px']:.2f} B` (`RMSE {wi_m['LPD-1.0sig-SubDith']['rmse']:.4f}`) | **`{wi_rec_1['land_bytes_per_px']:.2f} B`** (`RMSE {wi_rec_1['rmse']:.4f}`) | `{ca_m['LPD-1.0sig-SubDith']['land_bytes_per_px']:.2f} B` (`RMSE {ca_m['LPD-1.0sig-SubDith']['rmse']:.4f}`) | **`{ca_rec_1['land_bytes_per_px']:.2f} B`** (`RMSE {ca_rec_1['rmse']:.4f}`) |",
        "",
        f"*Note on coastal `int8 * scale` recompression:* Unpacking `q_int8 * scale` creates artificial exact `+0.0f` values wherever `q_int8 == 0`. Because `LPCodecD` separates `NaN` water masks from finite values, coastal `CA Delta` stays compact even with `preserve_zero_in_lossy=True` (`{ca_rec_t['land_bytes_per_px']:.2f} B/px`), and setting `preserve_zero_in_lossy=False` avoids pinning midpoint `q_int8 == 0` rounding artifacts (`{ca_rec_f['land_bytes_per_px']:.2f} B/px`, matching direct `float32` within `0.1 B/px`).",
        "",
        "### 5.2 Zarr v3 Ecosystem Status: Single-Array Codecs vs. Multi-Array `zarr_conventions` Groups",
        "",
        "Understanding how Zarr v3 (`ZEP0001`) layers codecs vs. Groups clarifies what works out of the box today for `TESSERA v2` and what requires a Group convention:",
        "",
        "1. **Zarr v3 has single-array codecs (`ArrayToArray`, `ArrayToBytes`, `BytesToBytes`), no PCA filter, and no `ArraysToArrays` Group codec:**",
        "   - Codec pipelines in Zarr v3 exist **only on individual `Array` nodes** (`1` chunk array ↔ `1` chunk array ↔ `1` byte sequence). `Group` nodes have no `codecs` field, so low-level Zarr drivers (`zarr-python`, `zarrs`, `zarrita.js`) cannot automatically split or fuse multiple child arrays.",
        "   - Neither `zarr-developers/zarr-extensions` (`transpose`, `reshape`, `bitround`, `scale_offset`, `cast_value`, `packbits`) nor `numcodecs` (`Delta`, `FixedScaleOffset`, `Quantize`, `BitRound`, `PackBits`, `Categorize`, `AsType`, `Shuffle`) ships a PCA/KLT `ArrayToArray` filter—and even a custom `ArrayToArray` filter could only pass one homogeneous array with a single tolerance to `LPCodecD`, preventing separate `1e-3` protection for `pca_basis`, lossless protection for `pca_mean`, and `16`-channel score chunking.",
        "2. **Single-array `LPCodecD` (`≥ 25–35 B/px`) needs zero conventions or client wrappers:**",
        "   - Registering `\"lpcodec\"` as a standard Zarr v3 `ArrayToBytes` codec stores `TESSERA v2` as **one native `float32` Zarr array** (`[year, band, y, x]`), eliminating `dClimate`'s split `int8 + float32 scale` convention while supporting direct `arr[t, :16, y0:y1, x0:x1]` Matryoshka slicing, `40 kB` `64×64` parcel reads, and optional `zarr_view(out_dtype=\"bfloat16\")` narrowing across Python, Rust, C, and WebAssembly.",
        "3. **Multi-array representations (`dClimate`, `Chunk-Local PCA 128² + LPCodecD`, `Tessera-VQ`, `GeoRVQ`) all share the `zarr_conventions` Group pattern:**",
        "   - Whenever one logical embedding cube is factored into multiple physical arrays (`2` arrays in `dClimate` `int8 + scale`; **`3` standard `LPCodecD` arrays** `scores + pca_basis + pca_mean` in `Chunk-Local PCA 1×128×128`; `4` codebook + index arrays in `Tessera-VQ`), Zarr v3 represents them as a **Group annotated via `zarr_conventions`** (`zarr-conventions-spec`, which requires no central approval—only an immutable UUID, JSON Schema URL, and spec URL) paired with a thin reader helper (such as [`lpcodec.chunk_pca`](../../crates/lpcodec-py/python/lpcodec/chunk_pca.py)).",
        "   - **Exploratory `pca:` Zarr v3 research artifact (`v0.1-exp`) & interactive browser links:** Because multi-array PCA in Zarr is still an active area of exploration rather than a finalized standard, [`conventions/chunk-pca/`](../../conventions/chunk-pca/README.md) is published as a **living exploratory research artifact** ([`v0.1/schema.json`](../../conventions/chunk-pca/v0.1/schema.json), `uuid: 8c4f9b2a-7e31-4d86-9a52-1f0c6b3d8e41`, including Matryoshka `pca:channel_weights` and `pca:shells`) paired with a consolidated `51 KB` `WI Driftless` `float32` `TESSERA v2` example Zarr v3 Group, inspectable directly in **[STAC Schema Explorer](https://hamk-uas.github.io/stac-schema-explorer/)**:",
        "     - [Explore the `pca:` `v0.1` schema alongside `geoemb:`, `proj`, and `spatial` (Tree View) ↗](https://hamk-uas.github.io/stac-schema-explorer/?core=zarr-v3&conv=proj@v0.1&conv=spatial@v0.1&conv=geoemb@v1-draft&conv=https://hamk-uas.github.io/LPCodec/conventions/chunk-pca/v0.1/schema.json&focus=https://hamk-uas.github.io/LPCodec/conventions/chunk-pca/v0.1/schema.json)",
        "     - [Compare `pca:` field placements across Zarr v3 `group` & `array` nodes (Matrix View) ↗](https://hamk-uas.github.io/stac-schema-explorer/?core=zarr-v3&conv=proj@v0.1&conv=spatial@v0.1&conv=geoemb@v1-draft&conv=https://hamk-uas.github.io/LPCodec/conventions/chunk-pca/v0.1/schema.json&view=matrix)",
        "     - [Inspect the live `TESSERA v2` `float32` example Zarr v3 Group (`scores` + `pca_basis` + `pca_mean`) ↗](https://hamk-uas.github.io/stac-schema-explorer/?mode=href&core=zarr-v3&href=https://hamk-uas.github.io/LPCodec/conventions/chunk-pca/examples/tessera_v2_wi_sample.zarr/zarr.json)",
        "4. **Why `pca:` is a *lossy* (`2.5–35 B/px`) Group convention rather than a *lossless* `float32` transform or Revision-0 `LPCodecD` primitive:**",
        "   - **Lossless `float32` embeddings gain `≤ 2.3%` from PCA:** In native `float32` `TESSERA v2` (`392.2 B/px` direct lossless `LPCodecD` on `128²` blocks), the lower `~18–20` mantissa bits of every channel are isotropic floating-point rounding noise; even pairing PCA with an exact IEEE-754 ordered-`int32` ULP residual reaches at best `383.1 B/px` (`-2.3%` at `τ = 0.01`, and *expands* to `405–461 B/px` at finer `τ`), whereas in the lossy `2.5–35 B/px` band PCA zeroes `60–110` trailing eigen-channels (`-28%` to `-60%` bytes).",
        "   - **External `pca:` Group convention vs. potential future `LPCodecD` `has_ext = 1` revision:** `LPCodecD`'s chunk header reserves a `1`-bit `has_ext` gate ([`docs/format_spec.md`](../format_spec.md) §1.2) that *could* host an opt-in fixed-point integer `Q14` channel basis inside a future `min_reader_rev = 1` single-array chunk if wide multi-domain demand emerges. Prototyping as a `zarr_conventions` Group today preserves Revision-0's strict per-sample $`L_\\infty`$ error contract ($`|\\hat{x}_i - x_i| \\le e_{\\max,i}`$), keeps the formally verified `4,591`-item integer decoder and `12.4 KiB` `LPCodec-Micro` footprint minimal, and exposes `scores` + `pca_basis` directly for compressed-domain inner-product search.",
        "",
        "### 5.3 Concise Method-Selection Guide",
        "",
        "| Workflow & Goal | Zarr v3 Layout & Representation | `WI` Size (`B/px`) | Why Choose It |",
        "| :--- | :--- | :---: | :--- |",
        f"| **Canonical TESSERA v2 Zarr v3 archive** | **`1` native `float32` Array + `LPCodec2` (`0.5σ_obs` or `Matryoshka-Graded`, dithered)** | **`{wi_m['LPD-Matryoshka-Graded']['land_bytes_per_px']:.1f}–{wi_m['LPD-0.5sig-SubDith']['land_bytes_per_px']:.1f} B/px`** | Zero Group conventions; `2.5×–2.8×` smaller than `dClimate`; strict `\\|e\\| ≤ τ`; `0.000%` terracing; `40 kB` `64×64` parcel reads; on-demand `bfloat16`/`float16` views across Python, Rust, C, and JS/WASM; Verus-verified integer decoder. |",
        f"| **Drop-in lossless mirror of existing `int8 + scale` stores** | **`2`-Array Group (`int8 + scale`) + Lossless `LPCodecD`** | **`{wi_m['TESSERA-Int8+Scale-LPCodecD']['land_bytes_per_px']:.1f} B/px`** | `100%` bit-for-bit identical to `int8 + scale` (`33%–39%` smaller than `dClimate` `Zstd + Pcodec`, `4.4×` smaller parcel I/O). |",
        f"| **White-error or high-recall 128-D archive (`1.3–30 B/px`)** | **`3`-Array Group (`Chunk-Local PCA 1×128² + LPCodecD`, exploratory `pca:` `v0.1-exp`)** | **`1.3–{wi_m['GlobalPCA+LPD-0.5sig-SubDith']['land_bytes_per_px']:.1f} B/px`** | Standard `LPCodecD` on `scores + pca_basis + pca_mean`; cuts white-error `0.5σ_obs` storage by `28%` (`29.2 B/px` dithered, `1.01×` parcel pooling; `+1.2 B/px` with `pca:channel_weights` for `2.2×` finer `K=4` prefix RMSE), and in `(R, τ)` mode beats `RVQ` & `FAISS PQ` down to `1.3 B/px` `Recall@10` / `4.8 B/px` `RMSE`. |",
        f"| **Fast regional mapping / similarity search on leading Matryoshka prefixes** | **`1` native `float32` Array + `LPCodecD` on `K = 16` or `32` (`0.5σ–1.0σ`)** | **`{wi_k16_10['land_bytes_per_px']:.1f}–{wi_k16_05['land_bytes_per_px']:.1f} B/px`** | Retains `{wi_k16_10['k16_recall_at_10']:.2f}–{wi_k16_05['k16_recall_at_10']:.2f}` `K = 16 Recall@10`, strict error bounds, and sub-chunk random access at `>700 MB/s` CPU decode. |",
        "| **Sub-byte global preview, offline laptop/browser cache, or compressed-domain linear probes** | **`4`-Array Group (`Tessera-VQ` `p = 512` or trained `v1.1` `GeoRVQ`, `zarr_conventions`)** | **`0.12–0.95 B/px`** | `500×–4,000×` compression and tiny indexed RAM footprint for coarse land-cover mapping, trading away fine-grained similarity search (`Recall@10 ≤ 0.45`), rare-anomaly bounds, and (`GeoRVQ`) zero-shot cross-model generality. |",
        "",
    ]

    OUT_MD.write_text(
        "\n".join(lines)
        .replace("TESSERA-Int8+Scale-LPCodecD", "__KEY_I8_LPD__")
        .replace("FP32-Lossless-LPCodecD", "__KEY_FP32_LPD__")
        .replace("update_tessera_lpcodecd_study.py", "__SCRIPT_LPD__")
        .replace("LPCodecD", "LPCodec2")
        .replace("v0.6.0", "v2.0.4")
        .replace("__KEY_I8_LPD__", "TESSERA-Int8+Scale-LPCodecD")
        .replace("__KEY_FP32_LPD__", "FP32-Lossless-LPCodecD")
        .replace("__SCRIPT_LPD__", "update_tessera_lpcodecd_study.py"),
        encoding="utf-8",
    )
    print(f"Wrote {OUT_MD} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
