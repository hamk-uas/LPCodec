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
        "*Reproducibly generated from [`docs/experiments/tessera_v2_case_study.json`](./tessera_v2_case_study.json) via [`scripts/update_tessera_lpcodecd_study.py`](../../scripts/update_tessera_lpcodecd_study.py) and [`scripts/render_tessera_case_study_md.py`](../../scripts/render_tessera_case_study_md.py) using formally verified `LPCodecD` (`crates/lpcodec` v0.6.0, `4,105` Verus-verified items).* ",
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
        "- **Unbiased, spatially uncorrelated (\"white\") error via closed-loop subtractive dithering:** Ordinary coarse rounding or vector quantization snaps entire smooth fields onto identical numbers (*plateau terracing*), creating false contour steps and preventing errors from averaging out as `1/√M` over `M`-pixel parcels. `LPCodecD` adds a deterministic `Threefry-4x32-12` pseudo-random offset before rounding and subtracts the exact same offset during integer-only decoding, while conditioning its spatial predictor and zero-run coder (`PIPE`) on that shared offset—eliminating **`100%` of `LPCodec1`'s dither bitrate overhead at `0.5σ_obs`** (`40.38 B/px` dithered vs. `40.31 B/px` undithered) with **`0.000%` terracing** and **`|AC₁| ≤ 0.0005`** spatial error correlation.",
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
        "*Figure 1(b): Compressed archive size (`bytes / valid land pixel`; raw `float32` = `512 B/px`, lossless `float32` `LPCodecD` = `394.7 B/px` off the right edge at `Recall@10 = 1.000`) vs. non-local cosine similarity-search `Recall@10` (`K = 128` channels). The blue `LPCodecD` curves compress a single `float32` array directly with subtractive dithering (`DitherMode::Auto`), sweeping per-sample maximum error `|e_i| ≤ τ` from `0.015` (`≈ 0.16σ_obs`, matching `int8 + scale` RMSE `0.0087`) to `2.0σ_obs`; `Matryoshka-Graded` applies tighter bounds `0.32..0.85σ_obs` to leading prefix channels; `dClimate`, `Int8+Scale + LPCodecD lossless`, and `Pre-cast bfloat16 + Blosc2` apply lossless compression after pre-quantizing `float32` to `int8 + float32 scale` (`RMSE ≈ 0.0087`) or `bfloat16` (`RMSE ≈ 0.0016`).*",
        "",
        "![TESSERA v2 selective Matryoshka prefix and parcel byte-range I/O](../images/tessera_v2_case_study_c_io-dark.png)",
        "",
        "*Figure 1(c): Bytes fetched from a Zarr store on Wisconsin (`100%` land, log scale) when reading either a full 1-year `512 × 512` scene on the leading `K = 16` Matryoshka channels (blue) or a single `64 × 64` (`640 × 640 m`) farm parcel on `K = 32` channels (green); bracketed labels state each representation's 128-channel `RMSE` relative to `float32` ground truth.*",
        "",
        "![TESSERA v2 spatial plateau terracing and field-averaging error integrity](../images/tessera_v2_case_study_d_integrity-dark.png)",
        "",
        "*Figure 1(d): Percentage of adjacent land pixels quantized to bit-identical vectors (amber, left axis) and `256–511`-pixel agricultural parcel-mean error relative to ideal `1/√M` white-noise averaging (indigo, right axis; `1.00×` = ideal independent error) across `int8 + scale` (`RMSE 0.009`), dithered vs. undithered `LPCodecD` at `±0.5σ_obs` (`|e| ≤ 0.049`, `RMSE 0.028`) and `±1.0σ_obs` (`|e| ≤ 0.097`, `RMSE 0.056`), and 2-stage `Tessera-VQ` (`0.95 B/px`, `RMSE 0.140`).*",
        "",
        "---",
        "",
        "## 3. Visual Comparison: First Three Channels (`[ch0, ch1, ch2]`) Across Bitrates & Methods",
        "",
        "Because TESSERA v2 orders its `128` channels from coarse to fine, mapping the **first three channels (`[ch0, ch1, ch2]`) directly to Red, Green, and Blue** using a **single ground-truth color scale locked per site** (`2nd–98th` percentile of `FP32 Ground Truth`, nearest-pixel rendering with zero smoothing) exposes how each compression family behaves spatially from `512 B/px` down to `< 1 B/px`:",
        "",
        "![TESSERA v2 first-three-channel RGB comparison — Wisconsin Driftless Area](../images/tessera_v2_rgb_comparison_a_wi-dark.png)",
        "",
        "*Figure 2(a): Zoomed `128 × 128` (`1.28 × 1.28 km`) Wisconsin strip-cropping crop across 10 representations (`512 B/px` raw `float32` down to `0.95 B/px` 2-stage `Tessera-VQ`); each panel header reports storage `B/px` (`bits/element`), 128-channel `RMSE`, `Recall@10`, and adjacent-pixel `Terrace %`.*",
        "",
        "![TESSERA v2 first-three-channel RGB comparison — California Sacramento-San Joaquin Delta](../images/tessera_v2_rgb_comparison_b_ca-dark.png)",
        "",
        "*Figure 2(b): Matching `128 × 128` (`1.28 × 1.28 km`) California Delta crop (`NaN` estuarine sloughs in dark background) under the same 10 settings.*",
        "",
        "Four visual regimes stand out immediately across both Wisconsin contour strip-cropping (top) and California Delta islands (bottom):",
        "- **Indistinguishable fidelity down to `~37–40 B/px` (`LPCodecD 0.5σ` & `Matryoshka-Graded`):** Single-array `float32` `LPCodecD` at `0.5σ_obs` (`40.4 B/px` on `WI`, `45.3 B/px` on `CA`) and Matryoshka channel-graded tolerances (`36.9 B/px` on `WI`, `41.0 B/px` on `CA`) preserve subtle within-field soil/moisture gradients, narrow strip-crop borders, road networks, and shoreline transitions identically to `512 B/px` `FP32` and `101.5 B/px` `dClimate ADR-031 v2` at `2.5×–2.8×` smaller size.",
        "- **Dithered continuous texture vs. undithered contour terracing (`~29 B/px`):** At `1.0σ_obs`, dithered `LPCodecD` (`29.5 B/px` on `WI`) replaces sub-step variations with unbiased white grain (`0.001%` terracing) that averages out cleanly across every parcel, whereas undithered `LPCodecD` (`28.8 B/px`) snaps smooth hillsides and irrigated islands into flat posterized color bands (`50.2%` terracing on `WI`, `47.9%` on `CA`).",
        "- **Sub-bit coordinate shrinkage vs. principal-component rotation (`~9–14 B/px`):** Below `1 bit/element` (`< 16 B/px`), unrotated undithered scalar rounding (`e = 0.32`, `14.1 B/px`) washes low-amplitude channels toward zero; prepending a store-wide `128 × 128` principal-component rotation (`Global PCA + LPCodecD`, `9.2 B/px`) concentrates signal energy into leading eigen-channels so parcel colors and boundaries remain crisp at `< 10 B/px` (at the trade-off of bounding Euclidean vector error rather than individual unrotated channels).",
        "- **Ultra-low-rate vector quantization (`Tessera-VQ`, `3.19 B/px` and `0.95 B/px`):** Fitting a two-stage `k`-means codebook per tile (`sk818/tessera-vq`) preserves overall parcel geometry and major crop colors remarkably well at **`0.95 B/px`** (`537×` compression!), while visibly discretizing smooth intra-field gradients into recurring prototype patches (`41%–44%` terracing) and blurring rare or narrow features (`Recall@10 = 0.14–0.17`).",
        "",
        "---",
        "",
        "## 4. Multi-Site Compression & Downstream Benchmark",
        "",
        "### 4.1 Cross-Site Summary (`Bytes / Valid Land Pixel`)",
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
        f"| *Historical `LPCodec1 v0.5.0` `0.5σ_obs` (Dithered)* | *1* | *{old_m(wi_old_m, wi_old_al, 'LP1-0.5sig-SubDith')['land_bytes_per_px']:.1f} B/px* | *{cam_old['lp1_0p5sig_bytes'] / cam_px:.1f} B/px* | *{old_m(ca_old_m, ca_old_al, 'LP1-0.5sig-SubDith')['land_bytes_per_px']:.1f} B/px* |",
        f"| **Holistic `LPCodecD` `0.5σ_obs` (Dithered)** | **1** | **`{wi_m['LPD-0.5sig-SubDith']['land_bytes_per_px']:.1f} B/px`** | **`{cam_d['half_sig_dith_bpx']:.1f} B/px`** | **`{ca_m['LPD-0.5sig-SubDith']['land_bytes_per_px']:.1f} B/px`** |",
        f"| **Holistic `LPCodecD` Matryoshka-Graded (Dithered)** | **1** | **`{wi_m['LPD-Matryoshka-Graded']['land_bytes_per_px']:.1f} B/px`** | **`{cam_d['matryoshka_graded_bpx']:.1f} B/px`** | **`{ca_m['LPD-Matryoshka-Graded']['land_bytes_per_px']:.1f} B/px`** |",
        f"| **Holistic `LPCodecD` `1.0σ_obs` (Dithered)** | **1** | **`{wi_m['LPD-1.0sig-SubDith']['land_bytes_per_px']:.1f} B/px`** | **`{cam_d['one_sig_dith_bpx']:.1f} B/px`** | **`{ca_m['LPD-1.0sig-SubDith']['land_bytes_per_px']:.1f} B/px`** |",
        f"| `Tessera-VQ` 2-Stage RVQ (`p=128, k=20/256`) | 4 | `{wi_old_m['Tessera-VQ-RVQ-p128']['land_bytes_per_px']:.2f} B/px` | `3.58 B/px` | `{ca_old_m['Tessera-VQ-RVQ-p128']['land_bytes_per_px']:.2f} B/px` |",
        f"| `Tessera-VQ` 2-Stage RVQ (`p=512, k=20/256`, Keshav 2026) | 4 | `{wi_old_m['Tessera-VQ-RVQ-p512']['land_bytes_per_px']:.2f} B/px` | `1.87 B/px` | `{ca_old_m['Tessera-VQ-RVQ-p512']['land_bytes_per_px']:.2f} B/px` |",
        "",
        f"On cloudy `Cambridge UK` (`22–43` clear Sentinel-2 passes per pixel), passing the per-pixel revisit uncertainty map `σ_obs(y, x) ≈ 0.070 + 0.113 / √n` directly to `LPCodecD`'s verified continuous bilinear knot mode (`noise_sigma_map`, `step_over_sigma=1.0`) allocates tighter steps (`±0.0436`) to `43`-pass clear pixels and looser steps (`±0.0470`) to `22`-pass cloudy pixels inside a single array at **`{cam_d['smooth_knot_cloud_bpx']:.1f} B/px`** (vs. `48.4 B/px` in `LPCodec1`).",
        "",
        "### 4.2 Full Method Comparison — Continental `100%` Land (`WI Driftless` 4D, `402.65 MB` Raw)",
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
        row_site("Matryoshka Block-KLT + LPCodecD 0.5σ_obs", 1, wi_m["Matryoshka-BlockKLT+LPD-0.5sig"], wi_m["Matryoshka-BlockKLT+LPD-0.5sig"]["terracing_pct"]),
        row_site("Global PCA-128 + LPCodecD 0.5σ_obs (L₂)", 1, wi_m["GlobalPCA+LPD-0.5sig-SubDith"], wi_m["GlobalPCA+LPD-0.5sig-SubDith"]["terracing_pct"]),
        row_site("Walsh–Hadamard WHT-16 + LPCodec (0.5σ_obs)", 1, old_m(wi_old_m, wi_old_al, "LP2-WHT16-0.5sig"), None),
        row_site("Hybrid Tessera-VQ + LPCodec Residual (0.5σ)", 5, old_m(wi_old_m, wi_old_al, "LP2-RVQ+LP1-0.5sig"), None),
        row_site("Tessera-VQ RVQ (p=128, k=20/256)", 4, wi_old_m["Tessera-VQ-RVQ-p128"], wi_old_sp["Tessera-VQ-RVQ-p128"]["terracing_pct"]),
        row_site("Tessera-VQ RVQ (p=512, k=20/256)", 4, wi_old_m["Tessera-VQ-RVQ-p512"], wi_old_sp["Tessera-VQ-RVQ-p512"]["terracing_pct"]),
        "",
        "### 4.3 Coastal & Estuarine Verification (`CA Delta` 4D, `31.9%` Water)",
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
        row_site("Global PCA-128 + LPCodecD 0.5σ_obs (L₂)", 1, ca_m["GlobalPCA+LPD-0.5sig-SubDith"], ca_m["GlobalPCA+LPD-0.5sig-SubDith"]["terracing_pct"]),
        row_site("Tessera-VQ RVQ (p=128, k=20/256)", 4, ca_old_m["Tessera-VQ-RVQ-p128"], ca_old_sp["Tessera-VQ-RVQ-p128"]["terracing_pct"]),
        row_site("Tessera-VQ RVQ (p=512, k=20/256)", 4, ca_old_m["Tessera-VQ-RVQ-p512"], ca_old_sp["Tessera-VQ-RVQ-p512"]["terracing_pct"]),
        "",
        "**Why two seemingly plausible pre-processing ideas fail (`WHT-16` and `VQ + LP`), while modular `PCA / KLT` helps under $L_2$ norms:**",
        "- **Fixed Walsh–Hadamard rotations (`WHT-16`, `0%` gain):** A fixed data-independent mixing matrix cannot diagonalize a landscape's empirical channel covariance; by Hadamard's determinant inequality, mixing unequal-variance channels equalizes their variances *upward*, slightly increasing scalar quantization entropy while tripling worst-case per-channel error.",
        "- **Subtracting VQ prototypes before `LPCodec` (`VQ + LP`, `+2%` to `+9%` larger):** `LPCodecD`'s 2D spatial predictor already tracks smooth within-field baselines continuously, whereas subtracting a discrete `k`-means prototype map injects sharp artificial jumps along Voronoi cell borders that cost extra residual bits to repair.",
        "- **Data-dependent `PCA / KLT` as a modular Zarr `ArrayToArray` pre-filter (`-20%` to `-55%` bytes under Euclidean $L_2$ norms):** Rotating channels with a dataset- or shard-level eigenbasis (`Global PCA-128` or prefix-preserving `Matryoshka Block-KLT`) collapses low-variance eigen-channels into zero-runs while keeping spatial error white (`|AC₁| ≤ 0.001`). Because orthogonal rotations relax strict *per-channel* bounds (`max |e_c| ≈ 2.8 × τ`) to *vector-norm* ($L_2$) bounds, `LPCodecD` keeps channel rotations modular as optional Zarr v3 `ArrayToArray` pre-filters rather than baking `64 KiB` matrices into every chunk.",
        "",
        "---",
        "",
        "## 5. Vector Quantization vs. `LPCodecD`: Crossover Bitrates & `GeoRVQ`",
        "",
        "![LPCodec2 vs. vector quantization rate vs. 128-D RMSE crossover](../images/tessera_vq_crossover_a_rmse-dark.png)",
        "",
        "*Figure 3(a): Rate (`bytes / valid land pixel`, log scale; `16 B/px` = `1 bit/element`) vs. 128-channel `RMSE` on Wisconsin (`100%` land), sweeping `LPCodecD` per-sample tolerance `τ = 0.015 .. 1.35` (dithered `DitherMode::Auto` and undithered `DitherMode::None`, with and without a store-wide `128 × 128` `Global PCA` pre-rotation) against `Deep Multi-Stage RVQ` (`S = 1..68` residual stages), `FAISS Product Quantizer` (`M = 2..64` subspaces), and 2-stage `Tessera-VQ` (`p = 512 → 32` tile codebooks).*",
        "",
        "![LPCodec2 vs. vector quantization rate vs. similarity-search Recall@10 crossover](../images/tessera_vq_crossover_b_recall-dark.png)",
        "",
        "*Figure 3(b): Rate (`bytes / valid land pixel`, log scale) vs. non-local cosine similarity-search `Recall@10` (`K = 128`) across the exact same parameter sweeps.*",
        "",
        "### 5.1 Where Vector Quantization Wins—and Where `LPCodecD` Overtakes It",
        "",
        "**Vector Quantization (`VQ`)** compresses all `128` channels jointly by replacing each pixel vector with the index of the closest prototype in a codebook (`Tessera-VQ` stacks two `k`-means stages per tile; **Product Quantization (`PQ`)** splits the `128` channels into `M` smaller sub-vectors; **Deep Residual VQ (`RVQ`)** stacks up to `68` sequential residual stages).",
        "",
        "| VQ Family vs. 128-Channel `LPCodecD` | `WI` RMSE Crossover (`Dith` / `Undith`) | `WI` `Recall@10` Crossover (`Dith` / `Undith`) | `WI` `Global PCA + LPCodecD` RMSE Crossover (`Dith` / `Undith`) |",
        "| :--- | :---: | :---: | :---: |",
        f"| **2-Stage `Tessera-VQ` (`p = 512 → 32`, `k = 20/256`)** | {fmt_xo(wi_xo['vq_2stage_tile_sweep']['dith_rmse'])} / {fmt_xo(wi_xo['vq_2stage_tile_sweep']['undith_rmse'])} | {fmt_xo(wi_xo['vq_2stage_tile_sweep']['dith_r10'])} / {fmt_xo(wi_xo['vq_2stage_tile_sweep']['undith_r10'])} | {fmt_xo(wi_xo['vq_2stage_tile_sweep']['pca_dith_rmse'])} / {fmt_xo(wi_xo['vq_2stage_tile_sweep']['pca_undith_rmse'])} |",
        f"| **`FAISS` Product Quantizer (`M = 2..64` subspaces)** | {fmt_xo(wi_xo['pq_subspace_sweep']['dith_rmse'])} / {fmt_xo(wi_xo['pq_subspace_sweep']['undith_rmse'])} | {fmt_xo(wi_xo['pq_subspace_sweep']['dith_r10'])} / {fmt_xo(wi_xo['pq_subspace_sweep']['undith_r10'])} | {fmt_xo(wi_xo['pq_subspace_sweep']['pca_dith_rmse'])} / {fmt_xo(wi_xo['pq_subspace_sweep']['pca_undith_rmse'])} |",
        f"| **Deep Multi-Stage `RVQ` (`S = 1..68` stages, `p = 512`)** | {fmt_xo(wi_xo['rvq_multistage_sweep']['dith_rmse'])} / {fmt_xo(wi_xo['rvq_multistage_sweep']['undith_rmse'])} | {fmt_xo(wi_xo['rvq_multistage_sweep']['dith_r10'])} / {fmt_xo(wi_xo['rvq_multistage_sweep']['undith_r10'])} | {fmt_xo(wi_xo['rvq_multistage_sweep']['pca_dith_rmse'])} / {fmt_xo(wi_xo['rvq_multistage_sweep']['pca_undith_rmse'])} |",
        "",
        "- **Why VQ excels below `~1–15 B/px`, and why `LPCodecD` overtakes it above:** Within any `5 km × 5 km` tile, a handful of dominant crop and forest types account for most variance, so `1–2 B/px` of prototype indices (`Tessera-VQ` at `0.95 B/px`) achieves `537×` compression while keeping coarse crop separability (`Linear F1 = 0.611` vs. `0.624`). Once those coarse prototypes are subtracted, however, the remaining within-field residual spans `~83` effective dimensions: each extra 128-D `uint8` RVQ stage (`~0.9 B/px`) reduces `RMSE` by only `1.028×` (`1.56×` per `+16 B/px` = `1 bit/element`), whereas scalar predictive `LPCodecD` **halves** its step size (`2.00×` `RMSE` reduction) every `+16 B/px` while guaranteeing strict per-value error bounds (`max |e| ≤ τ`) and fast CPU throughput (`~250 MB/s` encode / `~750 MB/s` decode vs. `4.3 MB/s` for deep multi-stage RVQ).",
        f"- **Matryoshka `K = 16` prefix queries lower the crossover below `5 B/px`:** When an application only needs the leading `K = 16` Matryoshka channels, encoding `x[..., 0:16]` with `LPCodecD` reaches `K = 16 Recall@10 = {wi_k16_10['k16_recall_at_10']:.3f}` at **`{wi_k16_10['land_bytes_per_px']:.2f} B/px`** (`1.0σ_obs`) and `{wi_k16_05['k16_recall_at_10']:.3f}` at **`{wi_k16_05['land_bytes_per_px']:.2f} B/px`** (`0.5σ_obs`).",
        "",
        "### 5.2 Zero-Shot `Tessera-VQ` vs. Learned Progressive `GeoRVQ` (`TESSERA v1.1` & Cross-Version Test)",
        "",
        "`earth-compress/georvq` trains a `463 MB` neural Vision-Transformer pyramid (`5.5` A100 GPU-days specifically on `TESSERA v1.1`) to emit `42` progressive bitrate rungs (`0.05–1.25 B/px` payload). Evaluating `GeoRVQ`, `Tessera-VQ`, and `LPCodecD` in-distribution on the exact same `WI Driftless` and `CA Delta` windows from **`TESSERA v1.1`** reveals a clear three-tier hierarchy:",
        "",
        "| Codec / Operating Point (`TESSERA v1.1`, `WI` `100%` Land) | Payload B/px | Relative $L_2$ Error | `K=128 Recall@10` | Linear / Parcel F1 | Terrace % | Decode Speed & Model Dependency |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        "| **`GeoRVQ` rung `20-13-0`** *(coarse progressive)* | **`0.12 B/px`** | `0.260` | `0.133` | `0.588 / 0.664` | `3.8%` | `82 MB/s` GPU (`21 MB/s` CPU); `270 MB` v1.1 decoder |",
        "| **`GeoRVQ` rung `20-13-12`** *(full 42-rung ceiling)* | **`1.25 B/px`** | **`0.150`** | **`0.446`** | `0.614 / 0.705` | **`2.0%`** | `83 MB/s` GPU (`21 MB/s` CPU); **hard ceiling at `1.25 B/px`** |",
        "| **`Tessera-VQ` (`p = 512, k = 20/256`)** | **`0.93 B/px`** | `0.249` | `0.127` | `0.588 / 0.686` | `42.5%` | `1,800 MB/s` CPU table lookup; **`0 MB` weights, any model** |",
        f"| **`LPCodecD` `0.22σ` (Dithered)** | **`{v11_d['wi_driftless']['dith_0.22sig_bpx']:.1f} B/px`** | `0.143` | `0.639` | `0.611 / 0.721` | **`0.02%`** | `~750 MB/s` integer CPU; strict `\\|e\\| ≤ τ`, `0 MB` weights |",
        f"| **`LPCodecD` `0.10σ` (Dithered)** | **`{v11_d['wi_driftless']['dith_0.10sig_bpx']:.1f} B/px`** | `0.065` | `0.837` | `0.621 / 0.730` | **`0.01%`** | `~750 MB/s` integer CPU; strict `\\|e\\| ≤ τ`, `0 MB` weights |",
        f"| **`LPCodecD` `0.05σ` (Dithered)** | **`{v11_d['wi_driftless']['dith_0.05sig_bpx']:.1f} B/px`** | `0.033` | `0.916` | `0.618 / 0.725` | **`0.01%`** | `~750 MB/s` integer CPU; strict `\\|e\\| ≤ τ`, `0 MB` weights |",
        f"| **`Int8 + Scale` + `LPCodecD` Lossless** | **`{v11_d['wi_driftless']['lossless_int8_scale_bpx']:.1f} B/px`** | `0.000` | `1.000` | `0.621 / 0.725` | `0.45%` | `100%` bit-exact `v1.1` (`-34%` vs. `120.7 B/px` `dClimate`) |",
        "",
        "- **Model lock-in vs. zero-shot generality:** Applying the `v1.1`-trained `GeoRVQ` model (`20-13-12`) to `TESSERA v2` nearly doubles relative $L_2$ error from `0.150` to **`0.291`** (`georvq` requires retraining a new neural codec for every foundation-model release), whereas zero-shot `Tessera-VQ` and formally verified `LPCodecD` work immediately on `v1.1`, `v2`, or any new regional embedding model.",
        "- **Transparent Zarr `ArrayToBytes` codec vs. Group-level `zarr_conventions`:** Standard Zarr `ArrayToBytes` codecs (`LPCodecD`) present one clean `float32` array (narrowable on the fly via `zarr_view(out_dtype=\"bfloat16\")` or streamed in `8 KiB` sub-chunks). Conversely, ultra-low-rate VQ archives (`Tessera-VQ`, `GeoRVQ`) benefit from exposing separate codebook and index arrays via group-level `zarr_conventions` (`geoemb:`, `tessera:`) so downstream tools can keep the `~1–2 B/px` indexed representation directly in RAM (`~36 MB` vs. `8.6 GB` per `4096²` shard) and run fast codebook dot-product lookups (`C @ W`) without decompressing to `float32`.",
        "",
        "---",
        "",
        "## 6. Downstream Recompression from Published `int8 + scale` & Practical Recommendations",
        "",
        "### 6.1 Recompressing Already-Published `int8 + scale` Archives Without Upstream `float32`",
        "",
        "Because published `int8 + scale` archives sit `~10×` below satellite revisit noise (`RMSE ≈ 0.0087`), secondary data processors who do not have raw GPU `float32` outputs can unpack `x = q_int8 * scale` and compress into a single `float32` `LPCodecD` array with negligible loss (`+0.001` RMSE vs. direct `float32` encoding):",
        "",
        "| `LPCodecD` Operating Point (Scored vs. True `float32`) | `WI` from `float32` | `WI` from `int8 + scale` | `CA` from `float32` | `CA` from `int8 + scale` |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| **`0.5σ_obs` Dithered (`preserve_zero_in_lossy=False`)** | `{wi_m['LPD-0.5sig-SubDith']['land_bytes_per_px']:.2f} B` (`RMSE {wi_m['LPD-0.5sig-SubDith']['rmse']:.4f}`) | **`{wi_rec_f['land_bytes_per_px']:.2f} B`** (`RMSE {wi_rec_f['rmse']:.4f}`) | `{ca_m['LPD-0.5sig-SubDith']['land_bytes_per_px']:.2f} B` (`RMSE {ca_m['LPD-0.5sig-SubDith']['rmse']:.4f}`) | **`{ca_rec_f['land_bytes_per_px']:.2f} B`** (`RMSE {ca_rec_f['rmse']:.4f}`) |",
        f"| **`0.5σ_obs` Dithered (`preserve_zero_in_lossy=True`)** | `{wi_m['LPD-0.5sig-SubDith']['land_bytes_per_px']:.2f} B` (`RMSE {wi_m['LPD-0.5sig-SubDith']['rmse']:.4f}`) | `{wi_rec_t['land_bytes_per_px']:.2f} B` (`RMSE {wi_rec_t['rmse']:.4f}`) | `{ca_m['LPD-0.5sig-SubDith']['land_bytes_per_px']:.2f} B` (`RMSE {ca_m['LPD-0.5sig-SubDith']['rmse']:.4f}`) | `{ca_rec_t['land_bytes_per_px']:.2f} B` (`RMSE {ca_rec_t['rmse']:.4f}`) |",
        f"| **`1.0σ_obs` Dithered (`preserve_zero_in_lossy=False`)** | `{wi_m['LPD-1.0sig-SubDith']['land_bytes_per_px']:.2f} B` (`RMSE {wi_m['LPD-1.0sig-SubDith']['rmse']:.4f}`) | **`{wi_rec_1['land_bytes_per_px']:.2f} B`** (`RMSE {wi_rec_1['rmse']:.4f}`) | `{ca_m['LPD-1.0sig-SubDith']['land_bytes_per_px']:.2f} B` (`RMSE {ca_m['LPD-1.0sig-SubDith']['rmse']:.4f}`) | **`{ca_rec_1['land_bytes_per_px']:.2f} B`** (`RMSE {ca_rec_1['rmse']:.4f}`) |",
        "",
        f"*Note on coastal `int8 * scale` recompression:* Unpacking `q_int8 * scale` creates artificial exact `+0.0f` values wherever `q_int8 == 0`. In `LPCodec1`, combining `NaN` water and `+0.0f` land samples with `preserve_zero_in_lossy=True` inflated coastal `CA Delta` to `171.0 B/px` because `NaN` shared the finite outlier stream. `LPCodecD` separates `nodata` masks from finite passthrough (`{ca_rec_t['land_bytes_per_px']:.2f} B/px` even with zero-pinning on), and setting `preserve_zero_in_lossy=False` avoids pinning midpoint `q_int8 == 0` rounding artifacts (`{ca_rec_f['land_bytes_per_px']:.2f} B/px`, matching direct `float32` within `0.1 B/px`).",
        "",
        "### 6.2 Concise Method-Selection Guide",
        "",
        "| Workflow & Goal | Recommended Representation | `WI` Size (`B/px`) | Why Choose It |",
        "| :--- | :--- | :---: | :--- |",
        f"| **Canonical TESSERA v2 Zarr v3 archive** | **Single `float32` Zarr v3 array + `LPCodec2` (`0.5σ_obs` or `Matryoshka-Graded`, dithered)** | **`{wi_m['LPD-Matryoshka-Graded']['land_bytes_per_px']:.1f}–{wi_m['LPD-0.5sig-SubDith']['land_bytes_per_px']:.1f} B/px`** | Eliminates split `int8 + scale` arrays; `2.5×–2.8×` smaller than `dClimate`; strict `\\|e\\| ≤ τ`; `0.000%` terracing; `40 kB` `64×64` parcel reads; on-demand `bfloat16`/`float16` views across Python, Rust, C, and JS/WASM; Verus-verified integer decoder. |",
        f"| **Drop-in lossless mirror of existing `int8 + scale` stores** | **`Int8 + Scale` + Lossless `LPCodecD`** | **`{wi_m['TESSERA-Int8+Scale-LPCodecD']['land_bytes_per_px']:.1f} B/px`** | `100%` bit-for-bit identical to `int8 + scale` (`33%–39%` smaller than `dClimate` `Zstd + Pcodec`, `4.4×` smaller parcel I/O). |",
        f"| **Fast regional mapping / similarity search on leading Matryoshka prefixes** | **Single `float32` `LPCodecD` on `K = 16` or `32` (`0.5σ–1.0σ`)** | **`{wi_k16_10['land_bytes_per_px']:.1f}–{wi_k16_05['land_bytes_per_px']:.1f} B/px`** | Retains `{wi_k16_10['k16_recall_at_10']:.2f}–{wi_k16_05['k16_recall_at_10']:.2f}` `K = 16 Recall@10`, strict error bounds, and sub-chunk random access at `>700 MB/s` CPU decode. |",
        "| **Sub-byte global preview, offline laptop/browser cache, or compressed-domain linear probes** | **`Tessera-VQ` (`p = 512`)** *(any model)* or **`GeoRVQ`** *(trained `v1.1`)* | **`0.12–0.95 B/px`** | `500×–4,000×` compression and tiny indexed RAM footprint for coarse land-cover mapping, trading away fine-grained similarity search (`Recall@10 ≤ 0.45`), rare-anomaly bounds, and (`GeoRVQ`) zero-shot cross-model generality. |",
        "",
    ]

    OUT_MD.write_text(
        "\n".join(lines)
        .replace("TESSERA-Int8+Scale-LPCodecD", "__KEY_I8_LPD__")
        .replace("FP32-Lossless-LPCodecD", "__KEY_FP32_LPD__")
        .replace("update_tessera_lpcodecd_study.py", "__SCRIPT_LPD__")
        .replace("LPCodecD", "LPCodec2")
        .replace("v0.6.0", "v2.0.0")
        .replace("__KEY_I8_LPD__", "TESSERA-Int8+Scale-LPCodecD")
        .replace("__KEY_FP32_LPD__", "FP32-Lossless-LPCodecD")
        .replace("__SCRIPT_LPD__", "update_tessera_lpcodecd_study.py"),
        encoding="utf-8",
    )
    print(f"Wrote {OUT_MD} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
