#!/usr/bin/env python3
"""Refresh LPCodec2 lossless/R-D entries in `docs/experiments/corpus_appendix_rd.json`
for selected (or auto-detected changed) datasets without re-running external codecs.

Usage:
  python3 scripts/refresh_appendix_rd_lpcodec.py --only ds1,ds2
  python3 scripts/refresh_appendix_rd_lpcodec.py --from-git-diff
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOL_JSON = ROOT / "docs" / "experiments" / "corpus_tolerance_results.json"
RD_JSON = ROOT / "docs" / "experiments" / "corpus_appendix_rd.json"
PATCH_JSON = ROOT / "tmp" / "lpcodec_appendix_rd_patch.json"
BENCH_BIN = ROOT / "target" / "release" / "lpcodec-bench"


def detect_changed_datasets() -> list[str]:
    old = json.loads(
        subprocess.check_output(
            ["git", "show", "HEAD:docs/experiments/corpus_tolerance_results.json"],
            cwd=ROOT,
        )
    )
    cur = json.loads(TOL_JSON.read_text(encoding="utf-8"))
    old_by = {d["name"]: d for d in old["datasets"]}
    changed: list[str] = []
    for d in cur["datasets"]:
        o = old_by.get(d["name"])
        if o is None:
            changed.append(d["name"])
            continue
        if any(
            abs(a - b) > 1e-4
            for a, b in zip(o.get("lpcodecd_ratios", []), d.get("lpcodecd_ratios", []))
        ):
            changed.append(d["name"])
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--only", help="Comma-separated dataset names to refresh")
    group.add_argument(
        "--from-git-diff",
        action="store_true",
        help="Auto-detect datasets whose LPCodec2 ratios changed in corpus_tolerance_results.json vs HEAD",
    )
    args = parser.parse_args()

    names = (
        [s.strip() for s in args.only.split(",") if s.strip()]
        if args.only
        else detect_changed_datasets()
    )
    if not names:
        print("No changed datasets detected; corpus_appendix_rd.json is already up to date.")
        return 0

    if not BENCH_BIN.exists():
        subprocess.check_call(
            ["cargo", "build", "--release", "--locked", "-p", "lpcodec-bench"],
            cwd=ROOT,
        )

    subprocess.check_call(
        [
            str(BENCH_BIN),
            "--mode",
            "appendix-rd",
            "--only",
            ",".join(names),
            "--json-out",
            str(PATCH_JSON),
        ],
        cwd=ROOT,
    )

    patch = json.loads(PATCH_JSON.read_text(encoding="utf-8"))
    archive = json.loads(RD_JSON.read_text(encoding="utf-8"))
    by_name = {d["name"]: d for d in archive["datasets"]}
    for pd in patch["datasets"]:
        ad = by_name[pd["name"]]
        ad["lossless"]["lpcodecd"] = pd["lossless"]["lpcodecd"]
        for rk in (
            "lpcodecd_rd",
            "lpcodecd_undith_rd",
            "lpcodecd_sigmap_rd",
            "lpcodecd_sigmap_undith_rd",
        ):
            if rk in pd and rk in ad:
                ad[rk] = pd[rk]
    RD_JSON.write_text(json.dumps(archive, indent=2) + "\n", encoding="utf-8")
    PATCH_JSON.unlink(missing_ok=True)
    print(f"Merged updated LPCodec2 R-D entries for {len(names)} dataset(s) into {RD_JSON}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
