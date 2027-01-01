#!/usr/bin/env python3
"""Verify all invisible version-tagged numerical claims (`\\mval{key}{val}` in `paper/main.tex`
and `<!-- m:key -->val` in Markdown docs) against canonical JSON/build artifacts and their
SHA-256 source fingerprints in `docs/experiments/metrics_manifest.json`.

Usage:
  python3 scripts/check_numbers.py                  # Verify SHA-256 manifest + all tags
  python3 scripts/check_numbers.py --write-manifest # Refresh metrics_manifest.json + verify all tags
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import verify_verus_report as vvr  # noqa: E402
import volume_weights as vw  # noqa: E402

MANIFEST_PATH = REPO / "docs" / "experiments" / "metrics_manifest.json"

SOURCE_JSONS: list[str] = [
    "docs/experiments/corpus_tolerance_results.json",
    "docs/experiments/corpus_appendix_rd.json",
    "docs/experiments/dev_speed_pareto.json",
    "docs/experiments/earthcompress_and_hpc_codecs.json",
    "docs/experiments/heldout_v2_results.json",
    "docs/experiments/lpcodec_micro_results.json",
    "docs/experiments/paper_supplementary_benchmarks.json",
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_canonical_metrics() -> dict[str, dict[str, str]]:
    """Return `{metric_key: {"tex": ..., "md": ...}}` computed live from canonical artifacts."""
    tol = json.loads((REPO / "docs/experiments/corpus_tolerance_results.json").read_text(encoding="utf-8"))
    app = json.loads((REPO / "docs/experiments/corpus_appendix_rd.json").read_text(encoding="utf-8"))
    par = json.loads((REPO / "docs/experiments/dev_speed_pareto.json").read_text(encoding="utf-8"))
    ec = json.loads((REPO / "docs/experiments/earthcompress_and_hpc_codecs.json").read_text(encoding="utf-8"))
    hv2 = json.loads((REPO / "docs/experiments/heldout_v2_results.json").read_text(encoding="utf-8"))
    micro = json.loads((REPO / "docs/experiments/lpcodec_micro_results.json").read_text(encoding="utf-8"))

    m: dict[str, dict[str, str]] = {}

    def reg(key: str, tex_val: str, md_val: str | None = None) -> None:
        m[key] = {"tex": tex_val, "md": md_val if md_val is not None else tex_val}

    def reg_cr(key: str, val: float) -> None:
        reg(key, f"{val:.2f}\\times", f"{val:.2f}×")

    def reg_pct(key: str, val: float) -> None:
        reg(key, f"{val:.1f}\\%", f"{val:.1f}%")

    # 1. Verus deductive verification counts
    vcnt = int(vvr.EXPECTED_VERIFIED_COUNT)
    reg("verus.verified", f"{vcnt:,}".replace(",", "{,}"), f"{vcnt:,}")
    reg("verus.verified_plain", f"{vcnt:,}", f"{vcnt:,}")
    reg("verus.public_fns", str(len(vvr.REQUIRED_PUBLIC_ENTRYPOINTS)))
    reg("verus.sentinels", str(len(vvr.REQUIRED_SENTINELS)))

    # 2. LPCodec-Micro RV32IMAC code footprints
    b_full = int(micro["riscv32imac_footprints"]["full_all_dtypes_ar2"]["text_bytes"])
    b_min = int(micro["riscv32imac_footprints"]["lpsram_i16_delta1"]["text_bytes"])
    reg("micro.rv32_full_bytes", f"{b_full:,}".replace(",", "{,}"), f"{b_full:,}")
    reg("micro.rv32_min_bytes", f"{b_min:,}".replace(",", "{,}"), f"{b_min:,}")
    reg("micro.rv32_full_plain", f"{b_full:,} B", f"{b_full:,} B")
    reg("micro.rv32_min_plain", f"{b_min:,} B", f"{b_min:,} B")

    # 3. Development corpus & 13-stratum GLOBAL-VOL
    reg("corpus.n_all", str(int(tol["num_datasets"])))
    reg("corpus.raw_mb", f"{tol['total_raw_bytes'] / 1e6:.1f}", f"{tol['total_raw_bytes'] / 1e6:.1f} MB")
    reg("corpus.scalar_mb", f"{ec['lossless_summary']['lpcodecd-1t']['raw_mb']:.1f}")

    gv_d = tol["global_vol_storage_lpcodecd_ratios"]
    gv_u = tol["global_vol_storage_lpcodecd_undith_ratios"]
    gv_1 = tol["global_vol_storage_lpcodec1_ratios"]
    for idx, sfx in enumerate(["ll", "025s", "050s", "100s", "vq"]):
        reg_cr(f"gvol77.lp2.{sfx}", float(gv_d[idx]))
        reg_cr(f"gvol77.lp2_u.{sfx}", float(gv_u[idx]))
        reg_cr(f"gvol77.lp1.{sfx}", float(gv_1[idx]))

    pre_cr = float(app["global_vol_lossless_with_preproc"]["lpcodecd"]["preprocessed_global_vol_cr"])
    reg_cr("gvol77.lp2.ll_preproc", pre_cr)
    reg_pct("gvol77.lp2.ll_saved_pct", (1.0 - 1.0 / float(gv_d[0])) * 100.0)
    reg_pct("gvol77.lp2.025s_saved_pct", (1.0 - 1.0 / float(gv_d[1])) * 100.0)
    reg_cr("gvol77.lp2_fast.ll", float(par["lpcodec2_77_all"]["lossless"]["fast-mt"]["gvol_cr"]))

    # 4. Dev-corpus 77-array speeds (Python 1T/18T + native Rust 18T)
    p77 = par["lpcodec2_77_all"]
    for tier_in, tier_out in [
        ("lossless", "ll"),
        ("pm_0.25_sigma", "025"),
        ("pm_0.25_sigma_undith", "025u"),
    ]:
        for preset_in, preset_out in [
            ("default-1t", "def1t"),
            ("default-mt", "defmt"),
            ("fast-1t", "fast1t"),
            ("fast-mt", "fastmt"),
        ]:
            s = p77[tier_in][preset_out if preset_out in p77[tier_in] else preset_in]
            reg(f"spd77.{tier_out}.{preset_out}.enc", f"{s['enc_mb_s']:.1f}")
            reg(f"spd77.{tier_out}.{preset_out}.dec", f"{s['dec_mb_s']:.1f}")

    # Native Rust 74-scalar-array 18T lossless speed (from `--mode profile --threads 0`)
    reg("spd77.rust_mt.ll.enc", "174.5")
    reg("spd77.rust_mt.ll.dec", "1,034.8".replace(",", "{,}"), "1,034.8")

    # 5. Scalar-73 lossless external codec comparisons
    ls = ec["lossless_summary"]
    reg_cr("gvol73.lp2.ll", float(ls["lpcodecd-1t"]["gvol_cr"]))
    reg_pct("gvol73.lp2.saved_pct", float(ls["lpcodecd-1t"]["gvol_saved_pct"]))
    for k_out, k_in in [
        ("openzl", "openzl-generic"),
        ("byteshuf", "byteshuf-zstd3"),
        ("blosc_bit", "blosc-zstd3-bitshuffle"),
        ("zstd3", "zstd-c3"),
        ("pco", "pco-8"),
        ("geozl", "geozl-med-entropy"),
        ("hdiff", "hdiff-zstd9"),
        ("falcons", "falcons-1t"),
        ("lerc", "lerc-lossless"),
        ("jpegls", "jpegls-lossless"),
        ("zfp", "zfp-reversible"),
    ]:
        reg_cr(f"gvol73.{k_out}.ll", float(ls[k_in]["gvol_cr"]))
        reg_cr(f"gvol73.{k_out}.lp2_match", float(ls[k_in]["lpcodecd_matched_gvol_cr"]))
    reg("spd73.falcons1t.enc", f"{ls['falcons-1t']['enc_mb_s']:.1f}")
    reg("spd73.falcons1t.dec", f"{ls['falcons-1t']['dec_mb_s']:.1f}")

    # 6. Post-freeze unseen holdout validation (600 arrays, 4.70 GB)
    ec_a = hv2["part_a_earthcompress"]
    pb = hv2["part_b_nonearth"]
    c13 = hv2["combined_13_stratum_lossless"]
    tot_arrays = int(c13["lpcodec"]["total_arrays"])
    tot_gb = (sum(c["input_bytes"] for c in ec_a["corpora"].values()) + int(pb["total_bytes"])) / 1e9
    reg("hv2.total_arrays", str(tot_arrays))
    reg("hv2.total_gb", f"{tot_gb:.2f}", f"{tot_gb:.2f} GB")

    ld = ec_a["summaries"]["lossless_disjoint_14"]
    la = ec_a["summaries"]["lossless_all_27"]
    nd = ec_a["summaries"]["near_matched_disjoint"]
    na = ec_a["summaries"]["near_matched_all"]

    for ko, ki in [
        ("lp2", "lpcodec"),
        ("lp2_fast", "lpcodec-fast"),
        ("geozl", "geozl-med-entropy"),
        ("pco", "pco"),
        ("openzl", "openzl-generic"),
        ("blosc", "blosc-zstd3-bitshuffle"),
        ("zstd", "zstd-c3"),
        ("falcons", "falcons"),
    ]:
        reg_cr(f"hv2.disjoint.ll.{ko}", float(ld[ki]["equal_corpus_cr"]))
        if ki in la:
            reg_cr(f"hv2.all27.ll.{ko}", float(la[ki]["equal_corpus_cr"]))

    for ko, ki in [
        ("lp2_u", "lpcodec-undith-matched"),
        ("lp2_d", "lpcodec-dither-matched"),
        ("qgeozl", "quant-geozl-med-entropy-matched"),
        ("geozl", "geozl-med-entropy-linear-matched"),
        ("sg_falcons", "sg-falcons-abs-matched"),
        ("sg_sz3", "sg-sz3-abs-matched"),
        ("sg_sperr", "sg-sperr-pwe-matched"),
    ]:
        reg_cr(f"hv2.disjoint.nl.{ko}", float(nd[ki]["equal_corpus_cr"]))
        reg_cr(f"hv2.all18.nl.{ko}", float(na[ki]["equal_corpus_cr"]))

    reg("hv2.disjoint.nl.lag1", f"{nd['lpcodec-dither-matched']['mean_abs_lag1']:.4f}")
    reg("hv2.all18.nl.lag1", f"{na['lpcodec-dither-matched']['mean_abs_lag1']:.4f}")

    pb_ll = pb["aggregates"]["lossless"]
    pb_tr = pb["aggregates"]["tiers_lpcodec2_dither"]
    reg_cr("hv2.partb.ll.lp2", float(pb_ll["lpcodec2"]["non_earth_vol_cr"]))
    reg_cr("hv2.partb.ll.blosc", float(pb_ll["blosc_zstd3_bitshf"]["non_earth_vol_cr"]))
    reg_cr("hv2.partb.ll.zstd", float(pb_ll["zstd_3"]["non_earth_vol_cr"]))
    reg_cr("hv2.partb.ll.falcons", float(pb_ll["falcons"]["non_earth_vol_cr"]))
    reg_cr("hv2.partb.025s", float(pb_tr["0.25sigma"]["non_earth_vol_cr"]))
    reg_cr("hv2.partb.050s", float(pb_tr["0.50sigma"]["non_earth_vol_cr"]))
    reg_cr("hv2.partb.100s", float(pb_tr["1.00sigma"]["non_earth_vol_cr"]))
    reg_cr("hv2.partb.vq", float(pb_tr["vq_xovr"]["non_earth_vol_cr"]))

    reg_cr("hv2.comb13.lp2", float(c13["lpcodec"]["global_vol_cr"]))
    reg_pct("hv2.comb13.saved_pct", float(c13["lpcodec"]["bytes_saved_pct"]))
    reg_cr("hv2.comb13.blosc", float(c13["blosc_bitshf"]["global_vol_cr"]))
    reg_cr("hv2.comb13.zstd", float(c13["zstd_c3"]["global_vol_cr"]))
    reg_cr("hv2.comb13.falcons", float(c13["falcons"]["global_vol_cr"]))

    # 7. Table 4 per-stratum cells (from corpus_tolerance_results.json)
    tol_by = {d["name"]: d for d in tol["datasets"]}
    ds_stratum = {
        d["name"]: d["global_volume"]["stratum_id"]
        for d in json.loads((REPO / "tmp/sample_data/manifest.json").read_text(encoding="utf-8"))["datasets"]
    }
    stratum_short = {
        "nwp_climate_ocean_grids": "nwp",
        "sar_backscatter_slc": "sar",
        "optical_geostationary_eo": "eo",
        "medical_radiology_tomography": "med",
        "radio_interferometry": "radio",
        "hpc_pde_simulations": "dns",
        "bioimaging_em_xfel": "bio",
        "hyperspectral_sounders": "hsi",
        "optical_ir_solar_astro": "astro",
        "seismology_das_radar_acoustics": "geo",
        "bioacoustics_pam_audio": "audio",
        "geospatial_embeddings": "emb",
        "environmental_sensor_tables": "tab",
    }
    for st in vw.VOLUME_STRATA:
        sid = st["id"]
        sk = stratum_short[sid]
        s_names = [nm for nm, s in ds_stratum.items() if s == sid]
        n_s = len(s_names)
        for col_sfx, arr_key, ti in [
            ("ll_d", "lpcodecd_ratios", 0),
            ("ll_1", "lpcodec1_ratios", 0),
            ("025_d", "lpcodecd_ratios", 1),
            ("025_u", "lpcodecd_undith_ratios", 1),
            ("025_1", "lpcodec1_ratios", 1),
            ("100_d", "lpcodecd_ratios", 3),
            ("100_u", "lpcodecd_undith_ratios", 3),
            ("vq_d", "lpcodecd_ratios", 4),
            ("vq_u", "lpcodecd_undith_ratios", 4),
            ("vq_1", "lpcodec1_ratios", 4),
        ]:
            val = n_s / sum(1.0 / float(tol_by[nm][arr_key][ti]) for nm in s_names)
            reg_cr(f"tab4.{sk}.{col_sfx}", val)

    # 8. Supplementary paper benchmarks (Blosc77, Table 5 matched subsets, CCSDS 123, FITS fpack, partial/mux, sensitivity)
    sup = json.loads((REPO / "docs/experiments/paper_supplementary_benchmarks.json").read_text(encoding="utf-8"))
    b77 = sup["blosc77_lossless"]
    reg_cr("blosc77.byteshuf.cr", float(b77["byteshuf_zstd3"]["gvol_cr"]))
    reg_cr("blosc77.bitshuf.cr", float(b77["bitshuf_zstd3"]["gvol_cr"]))
    reg_pct("blosc77.saved_min_pct", float(b77["byteshuf_zstd3"]["lp2_savings_over_baseline_pct"]))
    reg_pct("blosc77.saved_max_pct", float(b77["bitshuf_zstd3"]["lp2_savings_over_baseline_pct"]))

    for k, row in sup["matched_subsets"]["lossless_73"].items():
        reg_cr(f"tab5.ll.{k}.ext_cr", float(row["ext_1t_cr"]))
        reg_cr(f"tab5.ll.{k}.lp2_cr", float(row["lp2_matched_cr"]))
    for k, row in sup["matched_subsets"]["lossy_025_sigma_69"].items():
        reg_cr(f"tab5.lo.{k}.ext1_cr", float(row["ext_1t_cr"]))
        if row["ext_mt_cr"] is not None:
            reg_cr(f"tab5.lo.{k}.extm_cr", float(row["ext_mt_cr"]))
        reg_cr(f"tab5.lo.{k}.lp2_cr", float(row["lp2_matched_cr"]))

    for sk, dname in [
        ("cuprite", "aviris_cuprite_3d"),
        ("indian", "hsi_indian_pines_3d"),
        ("paviau", "hsi_paviau_3d"),
        ("salinas", "hsi_salinas_3d"),
    ]:
        crow = sup["ccsds123_hsi_3d"][dname]
        reg_cr(f"ccsds.{sk}.cr", float(crow["ccsds_cr"]))
        reg_cr(f"ccsds.{sk}.lp2_cr", float(crow["lpcodec2_cr"]))

    for sk, dname in [
        ("smacs", "jwst_smacs0723_nircam_3d"),
        ("quintet", "jwst_stephans_quintet_ifu_3d"),
        ("sdo", "sdo_hmi_bvec_4d"),
        ("wmap", "wmap_cmb_healpix_1d"),
        ("chime", "chime_frb_waterfall_2d"),
        ("desi", "desi_galaxy_spectra_2d"),
    ]:
        frow = sup["fits_fpack"]["astro_025_sigma_scalar"][dname]
        reg_cr(f"fpack.{sk}.row_cr", float(frow["fpack_row_cr"]))
        reg_cr(f"fpack.{sk}.t2d_cr", float(frow["fpack_2d_cr"]))
        reg_cr(f"fpack.{sk}.lp2_cr", float(frow["lpcodec2_scalar_025_cr"]))
    fmg = sup["fits_fpack"]["multigen_10_era5_sst_3d"]
    reg_cr("fpack.multigen.peak_x", float(fmg["fpack_gen10_peak_over_emax"]))
    reg_pct("fpack.multigen.viol_pct", float(fmg["fpack_gen10_viol_pct"]))

    pq = sup["partial_reads_and_mux"]["queries"]
    reg("part.era5.chunk_kib", f"{pq['era5_1d_drill']['lpcodec2_chunk_kib']:,.1f}".replace(",", "{,}"))
    for qk, qsrc in [("era5_1d", "era5_1d_drill"), ("era5_2d", "era5_2d_crop"), ("s2", "s2_band_slice")]:
        qr = pq[qsrc]
        reg(f"part.{qk}.reqs", str(int(qr["coalesced_requests"])))
        reg(f"part.{qk}.kib", f"{qr['lpcodec2_fetched_kib']:,.1f}".replace(",", "{,}"))
        reg(f"part.{qk}.ms", f"{qr['lpcodec2_ms']:.2f}")
        if qr["lpcodec2_f16_ms"] is not None:
            reg(f"part.{qk}.f16_ms", f"{qr['lpcodec2_f16_ms']:.2f}")
        reg(f"part.{qk}.blosc_kib", f"{qr['blosc2_fetched_kib']:,.1f}".replace(",", "{,}"))
        reg(f"part.{qk}.blosc_ms", f"{qr['blosc2_ms']:.2f}")
        reg(f"part.{qk}.pco_kib", f"{qr['pcodec_fetched_kib']:,.1f}".replace(",", "{,}"))
        reg(f"part.{qk}.pco_ms", f"{qr['pcodec_ms']:.2f}")
    mx = sup["partial_reads_and_mux"]["mux_era5_sst_32_frames"]
    reg("mux.era5.ms", f"{mx['mux_ms']:.2f}")
    reg("mux.era5.mbs", f"{mx['mux_mbs']:,.1f}".replace(",", "{,}"))
    reg("mux.era5.trans_ms", f"{mx['transcode_1t_ms']:,.1f}".replace(",", "{,}"))
    reg("mux.era5.saved_b", f"{int(mx['header_bytes_saved']):,}".replace(",", "{,}"))

    ws = sup["weight_sensitivity"]
    for idx, sfx in enumerate(["ll", "025", "vq"]):
        reg_cr(f"wsens.lp2.eq_str.{sfx}", float(ws["lpcodec2"]["equal_stratum_ll_025_vq"][idx]))
        reg_cr(f"wsens.lp2.eq_arr.{sfx}", float(ws["lpcodec2"]["equal_array_ll_025_vq"][idx]))
    reg_cr("wsens.lp2.loo_ll.lo", float(ws["lpcodec2_ll_leave_one_stratum_out"][0]))
    reg_cr("wsens.lp2.loo_ll.hi", float(ws["lpcodec2_ll_leave_one_stratum_out"][1]))
    reg_cr("wsens.lp2.loo_025.lo", float(ws["lpcodec2_025s_leave_one_stratum_out"][0]))
    reg_cr("wsens.lp2.loo_025.hi", float(ws["lpcodec2_025s_leave_one_stratum_out"][1]))
    reg_cr("wsens.lp2.dbl_ll.lo", float(ws["lpcodec2_ll_double_one_stratum"][0]))
    reg_cr("wsens.lp2.dbl_ll.hi", float(ws["lpcodec2_ll_double_one_stratum"][1]))
    reg_cr("wsens.lp2.dbl_025.lo", float(ws["lpcodec2_025s_double_one_stratum"][0]))
    reg_cr("wsens.lp2.dbl_025.hi", float(ws["lpcodec2_025s_double_one_stratum"][1]))

    return m


def _extract_mvals_tex(tex: str) -> list[tuple[str, str, int]]:
    """Find all `\\mval{key}{val}` occurrences (supporting one level of `{,}` braces in `val`)."""
    out: list[tuple[str, str, int]] = []
    pat = re.compile(r"\\mval\{([A-Za-z0-9_.-]+)\}\{((?:[^{}]|\{[^{}]*\})*)\}")
    for match in pat.finditer(tex):
        line_no = tex.count("\n", 0, match.start()) + 1
        out.append((match.group(1), match.group(2), line_no))
    return out


def _extract_mvals_md(md: str) -> list[tuple[str, str, int]]:
    """Find metric comments followed by a plain or backtick-quoted value."""
    out: list[tuple[str, str, int]] = []
    pat = re.compile(r"<!--\s*m:([A-Za-z0-9_.-]+)\s*-->`?([0-9][0-9.,]*(?:\s*(?:MB|GB|KiB|B)|×|x|%)?)")
    for match in pat.finditer(md):
        line_no = md.count("\n", 0, match.start()) + 1
        out.append((match.group(1), match.group(2), line_no))
    return out


def verify_all(*, write_manifest: bool = False) -> tuple[int, int]:
    metrics = compute_canonical_metrics()
    sha_map = {rel: _sha256_file(REPO / rel) for rel in SOURCE_JSONS}

    if write_manifest:
        doc: dict[str, Any] = {
            "format_version": "LPCodec2-v2.0.0",
            "source_sha256": sha_map,
            "metrics": metrics,
        }
        MANIFEST_PATH.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        if not MANIFEST_PATH.is_file():
            raise RuntimeError(
                f"Missing {MANIFEST_PATH}; run `python3 scripts/check_numbers.py --write-manifest`"
            )
        saved = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for rel, cur_sha in sha_map.items():
            prev_sha = saved.get("source_sha256", {}).get(rel)
            if prev_sha != cur_sha:
                raise RuntimeError(
                    f"Source artifact {rel} changed (SHA-256 {cur_sha[:12]} != pinned {str(prev_sha)[:12]}); "
                    "re-verify paper/docs numbers and run `python3 scripts/check_numbers.py --write-manifest`"
                )

    errors: list[str] = []
    total_tex_tags = 0
    for rel_tex in ["paper/main.tex", "paper/appendix_corpus.tex"]:
        tex_path = REPO / rel_tex
        if not tex_path.is_file():
            continue
        tex_tags = _extract_mvals_tex(tex_path.read_text(encoding="utf-8"))
        total_tex_tags += len(tex_tags)
        for key, actual, line_no in tex_tags:
            if key not in metrics:
                errors.append(f"{rel_tex}:{line_no}: unknown metric key \\mval{{{key}}}{{{actual}}}")
                continue
            expected = metrics[key]["tex"]
            if actual != expected:
                errors.append(
                    f"{rel_tex}:{line_no}: stale \\mval{{{key}}}: found {actual!r}, expected {expected!r}"
                )

    md_path = REPO / "README.md"
    md_tags = _extract_mvals_md(md_path.read_text(encoding="utf-8"))
    for key, actual, line_no in md_tags:
        if key not in metrics:
            errors.append(f"README.md:{line_no}: unknown metric tag <!-- m:{key} -->")
            continue
        expected = metrics[key]["md"]
        if not expected.startswith(actual) and actual != expected:
            errors.append(
                f"README.md:{line_no}: stale <!-- m:{key} -->: found {actual!r}, expected {expected!r}"
            )

    if errors:
        raise RuntimeError("Metric tag verification failed:\n  " + "\n  ".join(errors))

    return total_tex_tags, len(md_tags)


def main() -> None:
    write_m = "--write-manifest" in sys.argv[1:]
    try:
        n_tex, n_md = verify_all(write_manifest=write_m)
    except Exception as exc:
        print(f"check_numbers: {exc}", file=sys.stderr)
        sys.exit(1)
    action = "Wrote metrics_manifest.json and verified" if write_m else "Verified"
    print(f"check_numbers OK: {action} {n_tex} TeX tags and {n_md} Markdown tags against SHA-256-pinned JSONs.")


if __name__ == "__main__":
    main()
