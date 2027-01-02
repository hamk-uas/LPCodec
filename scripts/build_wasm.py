#!/usr/bin/env python3
"""Build and strip both full (`lpcodec_wasm.wasm`) and decode-only (`lpcodec_wasm_decode.wasm`)
WebAssembly artifacts for `crates/lpcodec-wasm/pkg/`.

Uses the workspace `wasm-release` Cargo profile (`opt-level = "s"`, `lto = "fat"`,
`codegen-units = 1`, `strip = "symbols"`) and removes non-essential WASM custom sections
(`name`, `producers`) so browser bundles stay minimal without requiring external Binaryen tools.
"""

from __future__ import annotations

import argparse
import gzip
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WASM_TARGET = "wasm32-unknown-unknown"
WASM_OUT = REPO_ROOT / "target" / WASM_TARGET / "wasm-release" / "lpcodec_wasm.wasm"
PKG_DIR = REPO_ROOT / "crates" / "lpcodec-wasm" / "pkg"


def _read_uleb128(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7


def strip_wasm_custom_sections(wasm_bytes: bytes, keep_names: set[str] | None = None) -> bytes:
    """Strip WASM custom sections (`id == 0`) except `target_features` (or `keep_names`)."""
    if len(wasm_bytes) < 8 or wasm_bytes[:4] != b"\x00asm":
        raise ValueError("not a valid WebAssembly binary")
    keep = {"target_features"} if keep_names is None else keep_names
    out = bytearray(wasm_bytes[:8])
    pos = 8
    n = len(wasm_bytes)
    while pos < n:
        sec_start = pos
        sec_id = wasm_bytes[pos]
        pos += 1
        sec_len, body_start = _read_uleb128(wasm_bytes, pos)
        sec_end = body_start + sec_len
        if sec_end > n:
            raise ValueError("truncated WebAssembly section")
        if sec_id == 0:
            name_len, name_start = _read_uleb128(wasm_bytes, body_start)
            cname = wasm_bytes[name_start : name_start + name_len].decode("utf-8", errors="replace")
            if cname in keep:
                out.extend(wasm_bytes[sec_start:sec_end])
        else:
            out.extend(wasm_bytes[sec_start:sec_end])
        pos = sec_end
    return bytes(out)


def build_variant(*, encode_feature: bool, dst_path: Path, locked: bool) -> tuple[int, int]:
    cmd = [
        "cargo",
        "build",
        "--profile",
        "wasm-release",
        "--target",
        WASM_TARGET,
        "-p",
        "lpcodec-wasm",
    ]
    if locked:
        cmd.append("--locked")
    if not encode_feature:
        cmd.append("--no-default-features")
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    stripped = strip_wasm_custom_sections(WASM_OUT.read_bytes())
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_bytes(stripped)
    gz_len = len(gzip.compress(stripped, 9))
    return len(stripped), gz_len


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--unlocked",
        action="store_true",
        help="Omit `--locked` when invoking cargo build.",
    )
    args = parser.parse_args()
    locked = not args.unlocked

    dec_dst = PKG_DIR / "lpcodec_wasm_decode.wasm"
    full_dst = PKG_DIR / "lpcodec_wasm.wasm"

    dec_raw, dec_gz = build_variant(encode_feature=False, dst_path=dec_dst, locked=locked)
    full_raw, full_gz = build_variant(encode_feature=True, dst_path=full_dst, locked=locked)

    print(
        f"Built {dec_dst.relative_to(REPO_ROOT)}: "
        f"{dec_raw:,} B ({dec_raw / 1024:.1f} KiB raw, {dec_gz / 1024:.1f} KiB gzip-9)"
    )
    print(
        f"Built {full_dst.relative_to(REPO_ROOT)}: "
        f"{full_raw:,} B ({full_raw / 1024:.1f} KiB raw, {full_gz / 1024:.1f} KiB gzip-9)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
