#!/usr/bin/env python3
"""Verify Verus `--time --output-json` report for `crates/lpcodec`.

Checks that:
1. Verus verified the entire `lpcodec` crate (`is-verifying-entire-crate == true`) with 0 errors
   and the exact pinned item count `EXPECTED_VERIFIED_COUNT` (so any silently dropped or unverified
   item immediately fails CI).
2. Every function recorded across all modules in `smt-run-module-times` succeeded (`success == true`).
3. Module `theorem_audit` ran in Verus SMT verification with all 19 independent public-API sentinels
   succeeded (`success == true`).
4. All 143 public API entry points across `nd`, `rev0_decoder`, `rev0_prim`, `decoder`, `quant`,
   `dtype`, `order`, and `dither` appear in `smt-run-module-times` with `success == true`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

EXPECTED_VERIFIED_COUNT = 4591

REQUIRED_SENTINELS = (
    "lpcodec::theorem_audit::audit_e2e_lossless",
    "lpcodec::theorem_audit::audit_e2e_lossless_unsigned_zero",
    "lpcodec::theorem_audit::audit_e2e_relative",
    "lpcodec::theorem_audit::audit_e2e_relative_unsigned_zero",
    "lpcodec::theorem_audit::audit_e2e_int_absolute",
    "lpcodec::theorem_audit::audit_e2e_float_absolute",
    "lpcodec::theorem_audit::audit_e2e_relative_max_error_and_db",
    "lpcodec::theorem_audit::audit_e2e_cf_physical_and_noise_sigma",
    "lpcodec::theorem_audit::audit_e2e_scale_offset",
    "lpcodec::theorem_audit::audit_e2e_heteroscedastic_and_sigma_map",
    "lpcodec::theorem_audit::audit_corrupt_input_decoder_no_panic",
    "lpcodec::theorem_audit::audit_e2e_partial_decode",
    "lpcodec::theorem_audit::audit_e2e_box_partial_decode",
    "lpcodec::theorem_audit::audit_e2e_reencode_zero_additional_error",
    "lpcodec::theorem_audit::audit_e2e_decode_as_and_tile_decode",
    "lpcodec::theorem_audit::audit_e2e_dither_no_undithered_fallback",
    "lpcodec::theorem_audit::audit_e2e_valid_range_and_categorical",
    "lpcodec::theorem_audit::audit_e2e_abs_and_rel_shot_compand",
    "lpcodec::theorem_audit::audit_e2e_option_combination_rejections",
)

REQUIRED_PUBLIC_ENTRYPOINTS = (
    "lpcodec::nd::encode_array",
    "lpcodec::nd::encode_array_heteroscedastic",
    "lpcodec::nd::encode_array_heteroscedastic_with_policy",
    "lpcodec::nd::encode_array_noise_sigma_map",
    "lpcodec::nd::encode_array_noise_sigma_map_with_policy",
    "lpcodec::nd::encode_array_with_subchunk_dither",
    "lpcodec::nd::encode_then_decode_lossless_verified",
    "lpcodec::nd::reencode_preserving_dither",
    "lpcodec::nd::encode_packed_array_rev0",
    "lpcodec::nd::mux_subchunk_frames",
    "lpcodec::nd::encode_subchunk_frame_at_index",
    "lpcodec::nd::EncodeConfig::with_effort",
    "lpcodec::nd::EncodeStats::dither_chunk_key_u128",
    "lpcodec::rev0_decoder::decode_array_rev0",
    "lpcodec::rev0_prim::ResolvedValidRange::is_none",
    "lpcodec::rev0_prim::Rev0Dtype::from_base_dtype",
    "lpcodec::rev0_prim::Rev0Dtype::to_base_dtype",
    "lpcodec::rev0_prim::ValidRange::at_least",
    "lpcodec::rev0_prim::ValidRange::at_most",
    "lpcodec::rev0_prim::ValidRange::between",
    "lpcodec::rev0_prim::ValidRange::is_none",
    "lpcodec::rev0_prim::ValidRange::raw_bounds",
    "lpcodec::decoder::decode_array",
    "lpcodec::decoder::decode_array_with_threads",
    "lpcodec::decoder::decode_array_as",
    "lpcodec::decoder::decode_array_as_with_threads",
    "lpcodec::decoder::parse_chunk_directory",
    "lpcodec::decoder::parse_chunk_directory_prefix",
    "lpcodec::decoder::ChunkDirectory::chunk_dither_key",
    "lpcodec::decoder::ChunkDirectory::clamped_sc",
    "lpcodec::decoder::ChunkDirectory::data_offset",
    "lpcodec::decoder::ChunkDirectory::dtype",
    "lpcodec::decoder::ChunkDirectory::grid_dims",
    "lpcodec::decoder::ChunkDirectory::is_chunk_raw",
    "lpcodec::decoder::ChunkDirectory::nodata",
    "lpcodec::decoder::ChunkDirectory::num_elems",
    "lpcodec::decoder::ChunkDirectory::plan",
    "lpcodec::decoder::ChunkDirectory::sc_lens",
    "lpcodec::decoder::ChunkDirectory::sc_shape",
    "lpcodec::decoder::ChunkDirectory::shape",
    "lpcodec::decoder::ChunkDirectory::subchunk_dither_keys",
    "lpcodec::decoder::ChunkDirectory::extract_subchunk_dither",
    "lpcodec::decoder::ChunkDirectory::tile_meta",
    "lpcodec::decoder::ChunkDirectory::decode_tile_le",
    "lpcodec::decoder::ChunkDirectory::decode_tile_as_le",
    "lpcodec::decoder::ChunkDirectory::decode_box_slot_overlap_as_le",
    "lpcodec::decoder::ChunkDirectory::valid_range",
    "lpcodec::decoder::decode_one_subchunk",
    "lpcodec::decoder::plan_partial_decode",
    "lpcodec::decoder::PartialDecodePlan::num_reqs",
    "lpcodec::decoder::PartialDecodePlan::tile_byte_ranges",
    "lpcodec::decoder::PartialDecodePlan::tile_ids",
    "lpcodec::decoder::PartialDecodePlan::total_bytes",
    "lpcodec::decoder::gather_partial_decode",
    "lpcodec::decoder::gather_partial_decode_with_threads",
    "lpcodec::decoder::gather_partial_decode_as",
    "lpcodec::decoder::gather_partial_decode_as_with_threads",
    "lpcodec::decoder::plan_box_partial_decode",
    "lpcodec::decoder::BoxPartialDecodePlan::box_shape",
    "lpcodec::decoder::BoxPartialDecodePlan::box_start",
    "lpcodec::decoder::BoxPartialDecodePlan::num_elems",
    "lpcodec::decoder::BoxPartialDecodePlan::tile_byte_ranges",
    "lpcodec::decoder::BoxPartialDecodePlan::tile_clipped_shapes",
    "lpcodec::decoder::BoxPartialDecodePlan::tile_ids",
    "lpcodec::decoder::BoxPartialDecodePlan::total_bytes",
    "lpcodec::decoder::BoxPartialDecodePlan::tile_overlap",
    "lpcodec::decoder::gather_box_partial_decode",
    "lpcodec::decoder::gather_box_partial_decode_with_threads",
    "lpcodec::decoder::gather_box_partial_decode_as",
    "lpcodec::decoder::gather_box_partial_decode_as_with_threads",
    "lpcodec::quant::Tolerance::absolute",
    "lpcodec::quant::Tolerance::int_step_for_max_error",
    "lpcodec::quant::Tolerance::lossless",
    "lpcodec::quant::Tolerance::lossless_unsigned_zero",
    "lpcodec::quant::Tolerance::relative_keepbits",
    "lpcodec::quant::Tolerance::relative_keepbits_unsigned_zero",
    "lpcodec::quant::Tolerance::relative_max_error",
    "lpcodec::quant::Tolerance::relative_db",
    "lpcodec::quant::Tolerance::abs_and_rel",
    "lpcodec::quant::Tolerance::abs_and_rel_max_error",
    "lpcodec::quant::Tolerance::abs_and_rel_db",
    "lpcodec::quant::Tolerance::resolved_keepbits",
    "lpcodec::quant::Tolerance::effective_max_rel_error",
    "lpcodec::quant::Tolerance::from_cf_physical_error",
    "lpcodec::quant::Tolerance::from_scale_offset_error",
    "lpcodec::quant::Tolerance::from_noise_sigma",
    "lpcodec::quant::bitround_buffer",
    "lpcodec::quant::bitround_raw",
    "lpcodec::quant::canonicalize_float_zero_raw",
    "lpcodec::quant::canonicalize_float_zeros_buffer",
    "lpcodec::quant::rel_db_ceil_f64_bits",
    "lpcodec::dtype::DecodeOutputSpec::is_supported_from",
    "lpcodec::dtype::DecodeOutputSpec::new",
    "lpcodec::dtype::DecodeOutputSpec::with_nodata_to_nan",
    "lpcodec::dtype::DecodeOutputSpec::with_rounding",
    "lpcodec::dtype::DecodeOutputSpec::with_saturate_overflow",
    "lpcodec::dtype::Dtype::bit_width",
    "lpcodec::dtype::Dtype::byte_width",
    "lpcodec::dtype::Dtype::eq_dtype",
    "lpcodec::dtype::Dtype::from_id",
    "lpcodec::dtype::Dtype::from_numpy_name",
    "lpcodec::dtype::Dtype::is_float",
    "lpcodec::dtype::Dtype::is_unsigned_int",
    "lpcodec::dtype::Dtype::name",
    "lpcodec::dtype::Dtype::to_id",
    "lpcodec::dtype::Dtype::width_mask",
    "lpcodec::dtype::NodataValue::from_int",
    "lpcodec::dtype::NodataValue::from_f64",
    "lpcodec::dtype::NodataValue::is_nodata_raw",
    "lpcodec::dtype::NodataValue::normalize_for_dtype",
    "lpcodec::dtype::RoundingMode::nearest_even",
    "lpcodec::dtype::RoundingMode::stochastic",
    "lpcodec::dtype::RoundingMode::stochastic_u128",
    "lpcodec::dtype::RoundingMode::truncate",
    "lpcodec::dtype::cast_raw_element",
    "lpcodec::dtype::checked_num_elements",
    "lpcodec::dtype::int_raw_to_signed",
    "lpcodec::dtype::int_signed_to_raw",
    "lpcodec::dtype::read_raw_element_checked",
    "lpcodec::dtype::write_raw_element_checked",
    "lpcodec::order::DimPlan::clone_verified",
    "lpcodec::order::DimPlan::contiguous_flattenings",
    "lpcodec::order::DimPlan::effective_shape_checked",
    "lpcodec::order::DimPlan::flattened_1d",
    "lpcodec::order::DimPlan::from_perm",
    "lpcodec::order::DimPlan::groups",
    "lpcodec::order::DimPlan::identity",
    "lpcodec::order::DimPlan::identity_verified",
    "lpcodec::order::DimPlan::is_identity_perm",
    "lpcodec::order::DimPlan::label",
    "lpcodec::order::DimPlan::new",
    "lpcodec::order::DimPlan::perm",
    "lpcodec::order::DimPlan::validate",
    "lpcodec::order::compute_strides_checked",
    "lpcodec::dither::DitherMode::auto",
    "lpcodec::dither::DitherMode::none",
    "lpcodec::dither::DitherMode::seeded_u128",
    "lpcodec::dither::DitherMode::seeded_u64",
    "lpcodec::dither::DitherMode::seeded_with_relative_u128",
    "lpcodec::dither::threefry4x32_12",
    "lpcodec::dither::derive_chunk_key",
    "lpcodec::dither::derive_subchunk_key",
    "lpcodec::dither::pack_key_u128",
)


def extract_json_objects(text: str) -> list[dict]:
    decoder = json.JSONDecoder()
    objs: list[dict] = []
    idx = 0
    n = len(text)
    while idx < n:
        brace = text.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
        except json.JSONDecodeError:
            idx = brace + 1
            continue
        if isinstance(obj, dict) and "verification-results" in obj:
            objs.append(obj)
        idx = end
    return objs


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <verus-json-output-file>", file=sys.stderr)
        return 2

    raw = Path(sys.argv[1]).read_text(encoding="utf-8")
    reports = extract_json_objects(raw)
    if not reports:
        print("ERROR: no Verus JSON verification-results object found in output", file=sys.stderr)
        return 1

    # When `vstd` is checked in the same invocation, its JSON precedes `lpcodec`'s JSON.
    report = reports[-1]
    vr = report.get("verification-results", {})
    if vr.get("encountered-error") is not False or vr.get("encountered-vir-error") is not False:
        print(f"ERROR: Verus encountered compiler/VIR error: {vr}", file=sys.stderr)
        return 1
    if vr.get("errors") != 0:
        print(f"ERROR: Verus reported non-zero errors: {vr}", file=sys.stderr)
        return 1
    if vr.get("is-verifying-entire-crate") is not True:
        print(
            f"ERROR: Verus partial verification detected (`is-verifying-entire-crate` != true): {vr}",
            file=sys.stderr,
        )
        return 1
    verified_count = vr.get("verified", 0)
    if verified_count != EXPECTED_VERIFIED_COUNT:
        print(
            f"ERROR: verified item count {verified_count!r} != EXPECTED_VERIFIED_COUNT "
            f"({EXPECTED_VERIFIED_COUNT}): {vr}",
            file=sys.stderr,
        )
        return 1

    smt_modules = (
        report.get("times-ms", {})
        .get("smt", {})
        .get("smt-run-module-times", [])
    )
    all_fn_status: dict[str, object] = {}
    failed_any: list[str] = []
    for mod in smt_modules:
        for entry in mod.get("function-breakdown", []):
            fn_name = entry.get("function")
            ok = entry.get("success")
            if isinstance(fn_name, str):
                all_fn_status[fn_name] = ok
                if ok is not True:
                    failed_any.append(fn_name)
    if failed_any:
        print(
            f"ERROR: functions with non-true SMT status: {failed_any}",
            file=sys.stderr,
        )
        return 1

    audit_mod = next((m for m in smt_modules if m.get("module") == "theorem_audit"), None)
    if audit_mod is None:
        print(
            "ERROR: module `theorem_audit` missing from Verus `smt-run-module-times` "
            "(sentinels were not SMT-verified!)",
            file=sys.stderr,
        )
        return 1

    fn_status = {
        entry.get("function"): entry.get("success")
        for entry in audit_mod.get("function-breakdown", [])
    }
    missing_or_failed = [s for s in REQUIRED_SENTINELS if fn_status.get(s) is not True]
    if missing_or_failed:
        print(
            f"ERROR: required sentinels missing or failed in `theorem_audit`: {missing_or_failed}",
            file=sys.stderr,
        )
        return 1

    missing_pub = [p for p in REQUIRED_PUBLIC_ENTRYPOINTS if all_fn_status.get(p) is not True]
    if missing_pub:
        print(
            f"ERROR: required public entrypoints missing or failed in Verus SMT breakdown: {missing_pub}",
            file=sys.stderr,
        )
        return 1

    print(
        f"Verus JSON audit OK: {verified_count} verified (exact match), 0 errors, full crate verified, "
        f"all {len(REQUIRED_SENTINELS)} `theorem_audit` sentinels and "
        f"{len(REQUIRED_PUBLIC_ENTRYPOINTS)} public entrypoints SMT-verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
