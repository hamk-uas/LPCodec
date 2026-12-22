#!/usr/bin/env python3
"""Transcode `.lpc` chunks and Zarr v2/v3 archives across LPCodec format generations.

Why a subprocess worker?
Python virtual environments (`pip` / `uv`) and CPython's C-extension loader (`PyInit__lpcodec`)
cannot import two versions of the `lpcodec` package inside a single interpreter, whereas we want
to keep the single package name `lpcodec` on PyPI rather than publishing `lpcodec2`, `lpcodec3`,
etc.  This script runs in the *target* (new) Python environment and spawns a persistent isolated
decoder worker in the *source* (old) `lpcodec` version (either via `uv run --isolated --with
lpcodec==<ver>`, an automatic temporary `venv`, or an explicit `--old-python` interpreter),
streaming chunks over an in-memory binary pipe with zero temporary chunk files on disk.

Features:
- `--inspect <PATH>`: Inspect `.lpc` files or Zarr v2/v3 stores (`zarr.json` / `.zarray`,
  including `sharding_indexed`) to report wire format generations (`LPCodec1`, `LPCodecD`, etc.)
  without needing the legacy `lpcodec` version installed.
- `.lpc` chunk files: Preserves `dtype`, `shape`, and `nodata` sentinels automatically.
- Zarr v3 (unsharded & `sharding_indexed`, `index_location="start"` or `"end"`, optional `crc32c`
  index checksums) and Zarr v2 (`numcodecs`) stores: Preserves array shapes, chunking/sharding,
  attributes, unwritten `0 B` chunks/inner-slots, and non-LPCodec coordinate arrays (`zstd`,
  `bytes`, etc.), while upgrading codec metadata to the target `lpcodec` version.
- Lossy dither safety & zero-drift seed replay:
  * Lossless and undithered lossy (`dither="none"`) chunks transcode with zero additional error.
  * When a lossy source chunk carries a chunk-global 128-bit `dither_chunk_key` (`LPCodecD` /
    `LPCodec2+`), re-encoding at the same tolerance automatically replays `Dither.seeded(key)` to
    avoid double-dither error accumulation.
  * When a legacy `LPCodec1` (`v0.5.0`) chunk used per-subchunk `0xA6` dither (whose internal
    offset formula differs from `LPCodec2+`), requesting a fresh-seed lossy re-encode raises a
    clear error explaining the +3 dB / 2x worst-case double-dither penalty unless
    `--allow-redither` (or `--dither none`) is explicitly passed.

Examples:
    # Inspect which LPCodec format generation a Zarr store or .lpc file uses:
    python3 scripts/transcode_archive.py --inspect path/to/archive.zarr

    # Transcode a Zarr store or .lpc file written with lpcodec==0.5.0 (LPCodec1):
    python3 scripts/transcode_archive.py old_v1.zarr -o new.zarr --old-version 0.5.0

    # Or use an existing virtualenv containing the old lpcodec package:
    python3 scripts/transcode_archive.py old_v1.lpc -o new.lpc --old-python /path/to/old_venv/bin/python
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any

import numpy as np

import lpcodec
from lpcodec import Dither, Tolerance, ValidRange

KNOWN_LPCODEC_CODEC_NAMES: frozenset[str] = frozenset(
    {
        "lpcodec",
        "lpcodec-dev",
        "https://github.com/hamk-uas/LPCodec#lpcodec-dev",
        "https://github.com/hamk-uas/LPCodec#lpcodec-v2",
        "https://github.com/OlliNiemitalo/LPCodec#lpcodec-v1",
        "https://github.com/OlliNiemitalo/LPCodec#lpcodec-dev",
        "https://github.com/OlliNiemitalo/LPCodec#lpcodec-v2",
    }
)

# Self-contained persistent decoder worker executed inside the OLD `lpcodec` Python environment.
# Compatible with `lpcodec == 0.5.0` (`LPCodec1`) as well as `lpcodec >= 0.6.0` (`LPCodecD`/`LPCodec2+`).
_OLD_DECODER_WORKER_CODE = r"""
import json
import struct
import sys
import numpy as _np
import lpcodec

stdin = sys.stdin.buffer
stdout = sys.stdout.buffer

def read_exact(n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        part = stdin.read(rem)
        if not part:
            if rem == n:
                return b""
            raise EOFError("unexpected EOF reading chunk frame")
        chunks.append(part)
        rem -= len(part)
    return b"".join(chunks)

# Handshake: report worker's lpcodec version and MAGIC bytes
hello = json.dumps({
    "version": getattr(lpcodec, "__version__", "unknown"),
    "magic": lpcodec.MAGIC.decode("latin1"),
}).encode("utf-8")
stdout.write(struct.pack("<I", len(hello)) + hello)
stdout.flush()

while True:
    hdr = read_exact(4)
    if not hdr:
        break
    (n_bytes,) = struct.unpack("<I", hdr)
    if n_bytes == 0:
        break
    encoded = read_exact(n_bytes)
    try:
        d = lpcodec.parse_chunk_directory(encoded)
        chunk_key = getattr(d, "dither_chunk_key", None)
        sc_keys = d.subchunk_dither_keys(encoded) if hasattr(d, "subchunk_dither_keys") else []
        had_sc_dither = chunk_key is None and any(k is not None for k in sc_keys)
        if d.dtype == "bfloat16":
            raw_le = lpcodec.decode(encoded, out_dtype="bfloat16", bfloat16_as_uint16=True).astype("<u2", copy=False).tobytes()
        else:
            arr = lpcodec.decode(encoded)
            le_dt = arr.dtype.newbyteorder("<")
            raw_le = _np.ascontiguousarray(arr, dtype=le_dt).tobytes()
        meta = {
            "ok": True,
            "dtype": d.dtype,
            "shape": list(d.shape),
            "nodata_kind": d.nodata_kind,
            "nodata_bits": d.nodata_bits,
            "dither_chunk_key": chunk_key,
            "had_subchunk_dither": had_sc_dither,
        }
        meta_bytes = json.dumps(meta).encode("utf-8")
        stdout.write(struct.pack("<BII", 1, len(meta_bytes), len(raw_le)))
        stdout.write(meta_bytes)
        stdout.write(raw_le)
        stdout.flush()
    except Exception as exc:
        err_bytes = f"{type(exc).__name__}: {exc}".encode("utf-8")
        stdout.write(struct.pack("<BII", 0, len(err_bytes), 0))
        stdout.write(err_bytes)
        stdout.flush()
"""


def _read_exact_pipe(stream: Any, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        chunk = stream.read(n - len(out))
        if not chunk:
            raise RuntimeError("Legacy lpcodec worker terminated unexpectedly")
        out.extend(chunk)
    return bytes(out)


class LegacyDecoderWorker:
    """Persistent binary-pipe child process running an isolated `lpcodec` interpreter."""

    def __init__(self, *, old_python: str | None = None, old_version: str | None = None) -> None:
        self._tmp_venv: tempfile.TemporaryDirectory[str] | None = None
        if old_python is not None and old_version is not None:
            raise ValueError("Specify either --old-python or --old-version, not both")

        if old_python is not None:
            cmd = [old_python, "-u", "-c", _OLD_DECODER_WORKER_CODE]
        else:
            ver = old_version or "0.5.0"
            uv_bin = shutil.which("uv")
            if uv_bin is not None:
                cmd = [
                    uv_bin,
                    "run",
                    "--isolated",
                    "--no-project",
                    "--with",
                    f"lpcodec=={ver}",
                    "--with",
                    "numpy",
                    "python",
                    "-u",
                    "-c",
                    _OLD_DECODER_WORKER_CODE,
                ]
            else:
                self._tmp_venv = tempfile.TemporaryDirectory(prefix="lpcodec_legacy_venv_")
                venv_dir = Path(self._tmp_venv.name) / "venv"
                subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
                py_exe = (
                    venv_dir / "Scripts" / "python.exe"
                    if sys.platform == "win32"
                    else venv_dir / "bin" / "python"
                )
                subprocess.run(
                    [str(py_exe), "-m", "pip", "install", "-q", f"lpcodec=={ver}", "numpy"],
                    check=True,
                )
                cmd = [str(py_exe), "-u", "-c", _OLD_DECODER_WORKER_CODE]

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert self._proc.stdout is not None
        try:
            (hello_len,) = struct.unpack("<I", _read_exact_pipe(self._proc.stdout, 4))
            hello = json.loads(_read_exact_pipe(self._proc.stdout, hello_len).decode("utf-8"))
        except Exception as exc:
            stderr_txt = ""
            if self._proc.stderr is not None:
                stderr_txt = self._proc.stderr.read().decode("utf-8", errors="replace")
            self.close()
            raise RuntimeError(
                f"Failed to start legacy lpcodec decoder worker ({exc}).\nWorker stderr:\n{stderr_txt}"
            ) from exc
        self.worker_version: str = hello["version"]
        self.worker_magic: str = hello["magic"]

    def decode_chunk(self, encoded: bytes) -> tuple[dict[str, Any], bytes]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(struct.pack("<I", len(encoded)))
        self._proc.stdin.write(encoded)
        self._proc.stdin.flush()

        status, meta_len, raw_len = struct.unpack("<BII", _read_exact_pipe(self._proc.stdout, 9))
        meta_raw = _read_exact_pipe(self._proc.stdout, meta_len)
        if status == 0:
            raise ValueError(f"Legacy worker failed to decode chunk: {meta_raw.decode('utf-8', errors='replace')}")
        payload = _read_exact_pipe(self._proc.stdout, raw_len)
        return json.loads(meta_raw.decode("utf-8")), payload

    def close(self) -> None:
        if getattr(self, "_proc", None) is not None:
            try:
                if self._proc.stdin is not None and self._proc.poll() is None:
                    self._proc.stdin.write(struct.pack("<I", 0))
                    self._proc.stdin.flush()
                    self._proc.stdin.close()
            except OSError:
                pass
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        if self._tmp_venv is not None:
            self._tmp_venv.cleanup()
            self._tmp_venv = None

    def __enter__(self) -> LegacyDecoderWorker:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _infer_format_from_v3_codec_entry(entry: dict[str, Any]) -> str | None:
    name = entry.get("name")
    cfg = entry.get("configuration") or {}
    if name not in KNOWN_LPCODEC_CODEC_NAMES:
        return None
    if isinstance(cfg, dict) and isinstance(cfg.get("format"), str):
        return cfg["format"]
    if name == "https://github.com/OlliNiemitalo/LPCodec#lpcodec-v1" or name == "lpcodec":
        return "LPCodec1"
    if name in (
        "https://github.com/hamk-uas/LPCodec#lpcodec-v2",
        "https://github.com/OlliNiemitalo/LPCodec#lpcodec-v2",
    ):
        return "LPCodec2"
    if name in (
        "lpcodec-dev",
        "https://github.com/hamk-uas/LPCodec#lpcodec-dev",
        "https://github.com/OlliNiemitalo/LPCodec#lpcodec-dev",
    ):
        return "LPCodecD"
    return "unknown"


def inspect_target(path: Path) -> dict[str, Any]:
    """Inspect a `.lpc` chunk file or Zarr v2/v3 directory without decoding payloads."""
    target_magic = lpcodec.MAGIC.decode("ascii")
    if path.is_file():
        head = path.read_bytes()[:8]
        magic_str = head.decode("ascii", errors="replace") if len(head) == 8 else "<truncated>"
        return {
            "path": str(path),
            "kind": "lpc_file",
            "format": magic_str,
            "matches_current_build": head == lpcodec.MAGIC,
            "current_build_format": target_magic,
        }

    if not path.is_dir():
        raise FileNotFoundError(f"Path does not exist: {path}")

    arrays: list[dict[str, Any]] = []
    for meta_file in sorted(path.rglob("zarr.json")):
        doc = json.loads(meta_file.read_text(encoding="utf-8"))
        if doc.get("node_type") != "array":
            continue
        rel = str(meta_file.parent.relative_to(path))
        codecs = doc.get("codecs") or []
        detected_fmt: str | None = None
        sharded = False
        for c in codecs:
            if not isinstance(c, dict):
                continue
            if c.get("name") == "sharding_indexed":
                inner = (c.get("configuration") or {}).get("codecs") or []
                for ic in inner:
                    if isinstance(ic, dict):
                        f = _infer_format_from_v3_codec_entry(ic)
                        if f is not None:
                            detected_fmt = f
                            sharded = True
            else:
                f = _infer_format_from_v3_codec_entry(c)
                if f is not None:
                    detected_fmt = f
        arrays.append(
            {
                "array": "." if rel == "." else rel,
                "zarr_format": 3,
                "sharded": sharded,
                "lpcodec_format": detected_fmt,
                "needs_transcode": detected_fmt is not None and detected_fmt != target_magic,
            }
        )

    for zarray_file in sorted(path.rglob(".zarray")):
        doc = json.loads(zarray_file.read_text(encoding="utf-8"))
        rel = str(zarray_file.parent.relative_to(path))
        comp = doc.get("compressor")
        detected_fmt = None
        if isinstance(comp, dict) and comp.get("id") in ("lpcodec", "lpcodec-dev"):
            detected_fmt = comp.get("format") or (
                "LPCodec1" if comp.get("id") == "lpcodec" else "LPCodecD"
            )
        arrays.append(
            {
                "array": "." if rel == "." else rel,
                "zarr_format": 2,
                "sharded": False,
                "lpcodec_format": detected_fmt,
                "needs_transcode": detected_fmt is not None and detected_fmt != target_magic,
            }
        )

    return {
        "path": str(path),
        "kind": "zarr_store",
        "current_build_format": target_magic,
        "arrays": arrays,
    }


def _reconstruct_numpy_array(meta: dict[str, Any], raw_le: bytes) -> np.ndarray[Any, Any]:
    dtype_name = meta["dtype"]
    shape = tuple(int(s) for s in meta["shape"])
    if dtype_name == "bfloat16":
        import ml_dtypes  # type: ignore[import-not-found]

        u16 = np.frombuffer(raw_le, dtype="<u2").reshape(shape)
        return u16.view(np.dtype(ml_dtypes.bfloat16)).copy()
    dt_map = {
        "int8": "|i1",
        "uint8": "|u1",
        "int16": "<i2",
        "uint16": "<u2",
        "int32": "<i4",
        "uint32": "<u4",
        "int64": "<i8",
        "uint64": "<u8",
        "float16": "<f2",
        "float32": "<f4",
        "float64": "<f8",
    }
    arr_le = np.frombuffer(raw_le, dtype=dt_map[dtype_name]).reshape(shape)
    return arr_le.astype(arr_le.dtype.newbyteorder("="), copy=True)


def _meta_to_nodata_arg(meta: dict[str, Any], arr_dtype: np.dtype[Any]) -> Any:
    kind = meta["nodata_kind"]
    if kind == "none":
        return None
    if kind == "float_nan":
        return "nan"
    bits = int(meta["nodata_bits"])
    raw_u = np.array([bits], dtype=f"<u{arr_dtype.itemsize}")
    return raw_u.view(arr_dtype.newbyteorder("<"))[0]


def _resolve_dither_for_transcode(
    meta: dict[str, Any],
    tolerance: Tolerance,
    requested_dither: str | Dither | dict[str, Any] | None,
    allow_redither: bool,
) -> Dither | str:
    if tolerance.mode == "lossless":
        return "none"
    d_obj = Dither.coerce(requested_dither if requested_dither is not None else "auto")
    if d_obj.mode == "none":
        return "none"

    is_rel = tolerance.mode.startswith("relative_")
    chunk_key = meta.get("dither_chunk_key")
    if chunk_key is not None:
        # Source chunk came from LPCodecD / LPCodec2+ with a chunk-global Threefry-4x32-12 key:
        # replay the exact chunk_key so re-encoding introduces zero double-dither error!
        return (
            Dither.seeded_with_relative(int(chunk_key))
            if is_rel
            else Dither.seeded(int(chunk_key))
        )

    if meta.get("had_subchunk_dither") and not allow_redither:
        raise ValueError(
            "Source chunk used legacy per-subchunk subtractive dithering (e.g. LPCodec1 0xA6) "
            "without a chunk-global key. Re-encoding with a fresh lossy dither seed would double "
            "MSE (+3 dB) and worst-case error (2x). Either transcode losslessly, pass "
            "--dither none, or pass --allow-redither if intentional."
        )
    return d_obj


def _transcode_single_chunk_bytes(
    encoded: bytes,
    worker: LegacyDecoderWorker,
    *,
    effort: str,
    tolerance: Tolerance,
    dither: str | Dither | dict[str, Any] | None,
    allow_redither: bool,
    subchunk_target_elems: int = 16_384,
    subchunk_shape: tuple[int, ...] | None = None,
    max_subchunk_shape: tuple[int | None, ...] | None = None,
    dim_order: tuple[int, ...] | None = None,
    preserve_signed_zero: bool = True,
    preserve_zero_in_lossy: bool = False,
    valid_range: ValidRange | None = None,
    categorical_values: list[Any] | None = None,
    categorical_bits: list[int] | None = None,
) -> bytes:
    meta, raw_le = worker.decode_chunk(encoded)
    arr = _reconstruct_numpy_array(meta, raw_le)
    nodata_arg = _meta_to_nodata_arg(meta, arr.dtype)
    eff_dither = _resolve_dither_for_transcode(meta, tolerance, dither, allow_redither)
    return lpcodec.encode(
        arr,
        effort=effort,
        tolerance=tolerance,
        nodata=nodata_arg,
        subchunk_target_elems=subchunk_target_elems,
        subchunk_shape=subchunk_shape,
        max_subchunk_shape=max_subchunk_shape,
        dim_order=dim_order,
        dither=eff_dither,
        preserve_signed_zero=preserve_signed_zero,
        preserve_zero_in_lossy=preserve_zero_in_lossy,
        valid_range=valid_range,
        categorical_values=categorical_values,
        categorical_bits=categorical_bits,
    )


def _crc32c_le(data: bytes) -> bytes:
    # Pure-Python Castagnoli CRC-32C (polynomial 0x82F63B78) for Zarr v3 shard index footers
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if (crc & 1) else 0)
    return struct.pack("<I", crc ^ 0xFFFFFFFF)


def _transcode_sharded_blob(
    shard_bytes: bytes,
    sharding_cfg: dict[str, Any],
    outer_shape: list[int],
    worker: LegacyDecoderWorker,
    encode_kwargs: dict[str, Any],
) -> bytes:
    inner_shape = [int(x) for x in sharding_cfg["chunk_shape"]]
    num_inner = 1
    for o, i in zip(outer_shape, inner_shape, strict=True):
        num_inner *= (o + i - 1) // i
    idx_codecs = sharding_cfg.get("index_codecs") or []
    has_crc32c = any(isinstance(ic, dict) and ic.get("name") == "crc32c" for ic in idx_codecs)
    idx_raw_len = num_inner * 16
    idx_total_len = idx_raw_len + (4 if has_crc32c else 0)
    idx_loc = sharding_cfg.get("index_location", "end")

    if len(shard_bytes) < idx_total_len:
        raise ValueError(f"Truncated Zarr v3 shard ({len(shard_bytes)} < {idx_total_len} bytes)")
    idx_buf = (
        shard_bytes[:idx_raw_len]
        if idx_loc == "start"
        else shard_bytes[len(shard_bytes) - idx_total_len : len(shard_bytes) - (4 if has_crc32c else 0)]
    )
    entries = [struct.unpack_from("<QQ", idx_buf, slot * 16) for slot in range(num_inner)]

    new_inners: list[bytes | None] = []
    for off, nbytes in entries:
        if off == 0xFFFFFFFFFFFFFFFF and nbytes == 0xFFFFFFFFFFFFFFFF:
            new_inners.append(None)
        else:
            old_inner = shard_bytes[off : off + nbytes]
            new_inners.append(_transcode_single_chunk_bytes(old_inner, worker, **encode_kwargs))

    if idx_loc == "start":
        cur_off = idx_total_len
        idx_out = bytearray()
        payload_parts: list[bytes] = []
        for blob in new_inners:
            if blob is None:
                idx_out.extend(struct.pack("<QQ", 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF))
            else:
                idx_out.extend(struct.pack("<QQ", cur_off, len(blob)))
                payload_parts.append(blob)
                cur_off += len(blob)
        if has_crc32c:
            idx_out.extend(_crc32c_le(bytes(idx_out)))
        return bytes(idx_out) + b"".join(payload_parts)
    else:
        cur_off = 0
        idx_out = bytearray()
        payload_parts = []
        for blob in new_inners:
            if blob is None:
                idx_out.extend(struct.pack("<QQ", 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF))
            else:
                idx_out.extend(struct.pack("<QQ", cur_off, len(blob)))
                payload_parts.append(blob)
                cur_off += len(blob)
        if has_crc32c:
            idx_out.extend(_crc32c_le(bytes(idx_out)))
        return b"".join(payload_parts) + bytes(idx_out)


def _upgrade_v3_lpcodec_entry(
    entry: dict[str, Any],
    *,
    effort_override: str | None,
    tol_override: Tolerance | None,
    sc_override: tuple[int, ...] | None,
    max_sc_override: tuple[int | None, ...] | None,
    dither_override: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    old_cfg = dict(entry.get("configuration") or {})
    effort = effort_override or old_cfg.get("effort", "default")
    tol = tol_override if tol_override is not None else Tolerance.from_dict(old_cfg.get("tolerance"))
    sc = sc_override if sc_override is not None else (
        tuple(int(x) for x in old_cfg["subchunk_shape"]) if old_cfg.get("subchunk_shape") is not None else None
    )
    msc = max_sc_override if max_sc_override is not None else (
        tuple(None if x is None else int(x) for x in old_cfg["max_subchunk_shape"])
        if old_cfg.get("max_subchunk_shape") is not None
        else None
    )
    dither_cfg = dither_override if dither_override is not None else old_cfg.get("dither", "auto")
    vr = ValidRange.coerce(old_cfg.get("valid_range"))
    raw_cats = list(old_cfg["categorical_values"]) if old_cfg.get("categorical_values") else []
    if old_cfg.get("exact_special_bits") is not None:
        raw_cats.append(old_cfg["exact_special_bits"])
    cats = raw_cats if raw_cats else None

    new_codec = lpcodec.LpcodecCodec(
        effort=effort,
        tolerance=tol,
        nodata_mode=old_cfg.get("nodata_mode", "fill_value"),
        subchunk_target_elems=int(old_cfg.get("subchunk_target_elems", 16_384)),
        subchunk_shape=sc,
        max_subchunk_shape=msc,
        dim_order=old_cfg.get("dim_order"),
        dither=dither_cfg,
        preserve_signed_zero=bool(old_cfg.get("preserve_signed_zero", True)),
        preserve_zero_in_lossy=bool(old_cfg.get("preserve_zero_in_lossy", False)),
        categorical_values=cats,
        valid_range=vr,
    )
    encode_kwargs: dict[str, Any] = {
        "effort": new_codec.effort,
        "tolerance": tol if tol.mode not in ("heteroscedastic_noise_sigma", "heteroscedastic_max_error") else Tolerance.lossless(),
        "dither": None if dither_override is None and isinstance(dither_cfg, dict) and dither_cfg.get("mode", "").startswith("dataset_seeded") else dither_cfg,
        "subchunk_target_elems": new_codec.subchunk_target_elems,
        "subchunk_shape": new_codec.subchunk_shape,
        "max_subchunk_shape": new_codec.max_subchunk_shape,
        "dim_order": new_codec.dim_order,
        "preserve_signed_zero": new_codec.preserve_signed_zero,
        "preserve_zero_in_lossy": new_codec.preserve_zero_in_lossy,
        "valid_range": new_codec.valid_range,
        "categorical_bits": list(new_codec.categorical_values) if new_codec.categorical_values else None,
    }
    return new_codec.to_dict(), encode_kwargs


def transcode_path(
    src: Path,
    dst: Path,
    *,
    old_python: str | None = None,
    old_version: str | None = None,
    effort: str | None = None,
    tolerance: Tolerance | None = None,
    dither: str | None = None,
    allow_redither: bool = False,
    subchunk_shape: tuple[int, ...] | None = None,
    max_subchunk_shape: tuple[int | None, ...] | None = None,
) -> dict[str, Any]:
    """Transcode a `.lpc` chunk file or Zarr v2/v3 directory from a legacy `lpcodec` version."""
    if src.resolve() == dst.resolve():
        raise ValueError("Source and destination paths must be distinct")

    with LegacyDecoderWorker(old_python=old_python, old_version=old_version) as worker:
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            old_bytes = src.read_bytes()
            new_bytes = _transcode_single_chunk_bytes(
                old_bytes,
                worker,
                effort=effort or "default",
                tolerance=tolerance or Tolerance.lossless(),
                dither=dither,
                allow_redither=allow_redither,
                subchunk_shape=subchunk_shape,
                max_subchunk_shape=max_subchunk_shape,
            )
            dst.write_bytes(new_bytes)
            return {
                "kind": "lpc_file",
                "worker_version": worker.worker_version,
                "worker_magic": worker.worker_magic,
                "target_magic": lpcodec.MAGIC.decode("ascii"),
                "chunks_transcoded": 1,
                "bytes_in": len(old_bytes),
                "bytes_out": len(new_bytes),
            }

        if not src.is_dir():
            raise FileNotFoundError(f"Source path not found: {src}")
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True, exist_ok=True)

        chunks_transcoded = 0
        bytes_in = 0
        bytes_out = 0
        handled_dirs: set[Path] = set()

        # 1. Process Zarr v3 arrays (`zarr.json` with `node_type == "array"`):
        for meta_file in sorted(src.rglob("zarr.json")):
            arr_dir = meta_file.parent
            rel_dir = arr_dir.relative_to(src)
            dst_arr_dir = dst / rel_dir
            dst_arr_dir.mkdir(parents=True, exist_ok=True)
            doc = json.loads(meta_file.read_text(encoding="utf-8"))
            if doc.get("node_type") != "array":
                (dst_arr_dir / "zarr.json").write_text(
                    json.dumps(doc, indent=2) + "\n", encoding="utf-8"
                )
                continue

            codecs = doc.get("codecs") or []
            sharding_cfg: dict[str, Any] | None = None
            encode_kwargs: dict[str, Any] | None = None

            if (
                len(codecs) == 1
                and isinstance(codecs[0], dict)
                and codecs[0].get("name") in KNOWN_LPCODEC_CODEC_NAMES
            ):
                new_entry, encode_kwargs = _upgrade_v3_lpcodec_entry(
                    codecs[0],
                    effort_override=effort,
                    tol_override=tolerance,
                    sc_override=subchunk_shape,
                    max_sc_override=max_subchunk_shape,
                    dither_override=dither,
                )
                doc["codecs"] = [new_entry]
            elif (
                len(codecs) == 1
                and isinstance(codecs[0], dict)
                and codecs[0].get("name") == "sharding_indexed"
            ):
                scfg = dict(codecs[0].get("configuration") or {})
                inners = list(scfg.get("codecs") or [])
                if (
                    len(inners) == 1
                    and isinstance(inners[0], dict)
                    and inners[0].get("name") in KNOWN_LPCODEC_CODEC_NAMES
                ):
                    new_inner, encode_kwargs = _upgrade_v3_lpcodec_entry(
                        inners[0],
                        effort_override=effort,
                        tol_override=tolerance,
                        sc_override=subchunk_shape,
                        max_sc_override=max_subchunk_shape,
                        dither_override=dither,
                    )
                    scfg["codecs"] = [new_inner]
                    codecs[0] = {"name": "sharding_indexed", "configuration": scfg}
                    doc["codecs"] = codecs
                    sharding_cfg = scfg

            if encode_kwargs is None:
                # Non-LPCodec Zarr v3 array (e.g. coordinate array): copy verbatim!
                shutil.copytree(arr_dir, dst_arr_dir, dirs_exist_ok=True)
                handled_dirs.add(arr_dir)
                continue

            encode_kwargs["allow_redither"] = allow_redither
            outer_chunk_shape = [
                int(x) for x in ((doc.get("chunk_grid") or {}).get("configuration") or {}).get("chunk_shape", [])
            ]
            (dst_arr_dir / "zarr.json").write_text(
                json.dumps(doc, indent=2) + "\n", encoding="utf-8"
            )
            for item in sorted(arr_dir.rglob("*")):
                if item == meta_file or item.is_dir():
                    continue
                # Skip nested child arrays if this were ever mixed (standard Zarr v3 leaves arrays at leaf nodes)
                rel_item = item.relative_to(arr_dir)
                dst_item = dst_arr_dir / rel_item
                dst_item.parent.mkdir(parents=True, exist_ok=True)
                raw_blob = item.read_bytes()
                bytes_in += len(raw_blob)
                if sharding_cfg is not None:
                    out_blob = _transcode_sharded_blob(
                        raw_blob, sharding_cfg, outer_chunk_shape, worker, encode_kwargs
                    )
                else:
                    out_blob = _transcode_single_chunk_bytes(raw_blob, worker, **encode_kwargs)
                dst_item.write_bytes(out_blob)
                bytes_out += len(out_blob)
                chunks_transcoded += 1
            handled_dirs.add(arr_dir)

        # 2. Process Zarr v2 arrays (`.zarray` with `compressor.id in ("lpcodec", "lpcodec-dev")`):
        for zarray_file in sorted(src.rglob(".zarray")):
            arr_dir = zarray_file.parent
            if arr_dir in handled_dirs:
                continue
            rel_dir = arr_dir.relative_to(src)
            dst_arr_dir = dst / rel_dir
            dst_arr_dir.mkdir(parents=True, exist_ok=True)
            doc = json.loads(zarray_file.read_text(encoding="utf-8"))
            comp = doc.get("compressor")
            if not (isinstance(comp, dict) and comp.get("id") in ("lpcodec", "lpcodec-dev")):
                shutil.copytree(arr_dir, dst_arr_dir, dirs_exist_ok=True)
                handled_dirs.add(arr_dir)
                continue

            eff = effort or comp.get("effort", "default")
            tol = tolerance if tolerance is not None else Tolerance.from_dict(comp.get("tolerance"))
            dith = dither if dither is not None else comp.get("dither", "auto")
            cat_vals = list(comp["categorical_values"]) if comp.get("categorical_values") is not None else None
            cat_bits = list(comp["categorical_bits"]) if comp.get("categorical_bits") is not None else None
            if comp.get("exact_value") is not None:
                cat_vals = (cat_vals or []) + [comp["exact_value"]]
            elif comp.get("exact_special_bits") is not None:
                cat_bits = (cat_bits or []) + [comp["exact_special_bits"]]
            new_nc = lpcodec.LPCodec(
                effort=eff,
                tolerance=tol,
                nodata=comp.get("nodata"),
                subchunk_target_elems=int(comp.get("subchunk_target_elems", 16_384)),
                subchunk_shape=subchunk_shape or comp.get("subchunk_shape"),
                max_subchunk_shape=max_subchunk_shape or comp.get("max_subchunk_shape"),
                dim_order=comp.get("dim_order"),
                dither=dith,
                preserve_signed_zero=bool(comp.get("preserve_signed_zero", True)),
                preserve_zero_in_lossy=bool(comp.get("preserve_zero_in_lossy", False)),
                valid_range=comp.get("valid_range"),
                categorical_values=cat_vals,
                categorical_bits=cat_bits,
            )
            doc["compressor"] = new_nc.get_config()
            (dst_arr_dir / ".zarray").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
            for item in sorted(arr_dir.rglob("*")):
                if item == zarray_file or item.is_dir():
                    continue
                rel_item = item.relative_to(arr_dir)
                dst_item = dst_arr_dir / rel_item
                dst_item.parent.mkdir(parents=True, exist_ok=True)
                if item.name.startswith("."):
                    shutil.copy2(item, dst_item)
                    continue
                raw_blob = item.read_bytes()
                bytes_in += len(raw_blob)
                out_blob = _transcode_single_chunk_bytes(
                    raw_blob,
                    worker,
                    effort=eff,
                    tolerance=tol,
                    dither=dith,
                    allow_redither=allow_redither,
                    subchunk_target_elems=new_nc.subchunk_target_elems,
                    subchunk_shape=tuple(new_nc.subchunk_shape) if new_nc.subchunk_shape else None,
                    max_subchunk_shape=tuple(new_nc.max_subchunk_shape) if new_nc.max_subchunk_shape else None,
                    dim_order=tuple(new_nc.dim_order) if new_nc.dim_order else None,
                    preserve_signed_zero=new_nc.preserve_signed_zero,
                    preserve_zero_in_lossy=new_nc.preserve_zero_in_lossy,
                    valid_range=ValidRange.coerce(new_nc.valid_range),
                    categorical_values=new_nc.categorical_values,
                    categorical_bits=new_nc.categorical_bits,
                )
                dst_item.write_bytes(out_blob)
                bytes_out += len(out_blob)
                chunks_transcoded += 1
            handled_dirs.add(arr_dir)

        # Copy any remaining group-level metadata files (`.zgroup`, `.zattrs`, `.zmetadata`):
        for item in sorted(src.rglob("*")):
            if item.is_dir():
                continue
            if any(item == hd or hd in item.parents for hd in handled_dirs):
                continue
            dst_item = dst / item.relative_to(src)
            if not dst_item.exists():
                dst_item.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dst_item)

        return {
            "kind": "zarr_store",
            "worker_version": worker.worker_version,
            "worker_magic": worker.worker_magic,
            "target_magic": lpcodec.MAGIC.decode("ascii"),
            "chunks_transcoded": chunks_transcoded,
            "bytes_in": bytes_in,
            "bytes_out": bytes_out,
        }


def _parse_int_tuple(spec: str) -> tuple[int, ...]:
    return tuple(int(p.strip()) for p in spec.split(",") if p.strip())


def _parse_opt_int_tuple(spec: str) -> tuple[int | None, ...]:
    out: list[int | None] = []
    for p in spec.split(","):
        t = p.strip().lower()
        if not t:
            continue
        out.append(None if t in ("none", "0", "-") else int(t))
    return tuple(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect and transcode .lpc chunks and Zarr v2/v3 stores across LPCodec format generations."
    )
    parser.add_argument("input", type=Path, help="Input .lpc file or Zarr v2/v3 directory")
    parser.add_argument("-o", "--output", type=Path, help="Output .lpc file or Zarr directory")
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Inspect format generation metadata without transcoding or spawning a legacy worker",
    )
    parser.add_argument(
        "--old-version",
        default=None,
        help="PyPI version of `lpcodec` used to decode the source archive (default: 0.5.0 when --old-python is omitted)",
    )
    parser.add_argument(
        "--old-python",
        default=None,
        help="Explicit Python interpreter path that has the legacy `lpcodec` version installed",
    )
    parser.add_argument("--effort", choices=["fast", "default", "best"], default=None)
    parser.add_argument("--abs-error", type=float, default=None, help="Override tolerance with Absolute max_error")
    parser.add_argument("--rel-error", type=float, default=None, help="Override tolerance with Relative max_rel_error")
    parser.add_argument("--keepbits", type=int, default=None, help="Override tolerance with Relative keepbits")
    parser.add_argument("--dither", default=None, help="Override dither mode (`auto`, `none`, `auto_with_relative`)")
    parser.add_argument(
        "--allow-redither",
        action="store_true",
        help="Allow fresh-seed lossy re-dithering on legacy per-subchunk dithered chunks (adds +3 dB error)",
    )
    parser.add_argument("--subchunk-shape", type=_parse_int_tuple, default=None)
    parser.add_argument("--max-subchunk-shape", type=_parse_opt_int_tuple, default=None)
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary")
    args = parser.parse_args(argv)

    if args.inspect:
        report = inspect_target(args.input)
        print(json.dumps(report, indent=2))
        return 0

    if args.output is None:
        parser.error("-o / --output is required unless --inspect is specified")

    tol_override: Tolerance | None = None
    tol_flags = [args.abs_error is not None, args.rel_error is not None, args.keepbits is not None]
    if sum(tol_flags) > 1:
        parser.error("Specify at most one of --abs-error, --rel-error, or --keepbits")
    if args.abs_error is not None:
        tol_override = Tolerance.absolute(args.abs_error)
    elif args.rel_error is not None:
        tol_override = Tolerance.relative_max_error(args.rel_error)
    elif args.keepbits is not None:
        tol_override = Tolerance.relative_keepbits(args.keepbits)

    summary = transcode_path(
        args.input,
        args.output,
        old_python=args.old_python,
        old_version=args.old_version,
        effort=args.effort,
        tolerance=tol_override,
        dither=args.dither,
        allow_redither=args.allow_redither,
        subchunk_shape=args.subchunk_shape,
        max_subchunk_shape=args.max_subchunk_shape,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Transcoded {summary['chunks_transcoded']} chunk(s) "
            f"({summary['worker_magic']} v{summary['worker_version']} -> {summary['target_magic']} v{lpcodec.__version__}): "
            f"{summary['bytes_in']:,} B -> {summary['bytes_out']:,} B"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
