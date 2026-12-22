"""`numcodecs` Codec adapter for `LPCodecD` (`lpcodec-dev`), compatible with Zarr v2 and direct buffers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numcodecs.abc import Codec
from numcodecs.compat import ensure_bytes, ndarray_copy
from numcodecs.registry import register_codec

from ._lpcodec import LPCODEC_V3_NAME, MAGIC, decode_bytes, encode_bytes, py_parse_chunk_directory
from ._types import (
    Dither,
    Tolerance,
    ValidRange,
    array_to_le_bytes,
    le_bytes_to_array,
    max_subchunk_shape_to_rust,
    normalize_decode_options,
    numpy_dtype_to_lpcodec,
    resolve_categorical_values,
    scalar_to_nodata_args,
    serialize_categorical_bits_json,
    validate_bool_flag,
    validate_categorical_bits,
    validate_dim_order,
    validate_effort,
    validate_max_subchunk_shape,
    validate_num_threads,
    validate_subchunk_shape,
    validate_subchunk_target_elems,
)


class LPCodec(Codec):
    """`numcodecs` codec wrapping the Verus-verified `LPCodecD` engine.

    Preserves the ND shape and dtype of any NumPy array passed to `encode(buf)` (including Zarr v2
    chunks). Raw byte-buffer inputs (`bytes`, `bytearray`, `memoryview`) are encoded as 1D `uint8`.
    """

    codec_id = LPCODEC_V3_NAME

    def __init__(
        self,
        *,
        format: str = MAGIC.decode("ascii"),
        effort: str = "default",
        tolerance: Tolerance | dict[str, Any] | None = None,
        nodata: Any = None,
        subchunk_target_elems: int = 16_384,
        subchunk_shape: Sequence[int] | None = None,
        max_subchunk_shape: Sequence[int | None] | None = None,
        dim_order: Sequence[int] | None = None,
        dither: Dither | dict[str, Any] | int | str | bool | None = "auto",
        preserve_signed_zero: bool = True,
        preserve_zero_in_lossy: bool = False,
        valid_range: ValidRange | dict[str, Any] | str | tuple[float | None, float | None] | None = None,
        categorical_values: Sequence[Any] | None = None,
        categorical_bits: Sequence[int | str] | None = None,
        num_threads: int = 0,
    ) -> None:
        cur_fmt = MAGIC.decode("ascii")
        if format != cur_fmt:
            if format == "LPCodec1":
                raise ValueError(
                    "LPCodec1 codec config is retired in lpcodec >= 2.0; decode with lpcodec==0.5.0 or transcode via scripts/transcode_archive.py"
                )
            if format == "LPCodecD":
                raise ValueError(
                    "pre-freeze LPCodecD codec config is retired in lpcodec >= 2.0; transcode via scripts/transcode_archive.py"
                )
            raise ValueError(
                f"Unsupported LPCodec format {format!r} (this build supports {cur_fmt!r}); upgrade lpcodec or transcode via scripts/transcode_archive.py"
            )
        self.format = format
        self.effort = validate_effort(effort)
        self._tolerance = Tolerance.from_dict(tolerance)
        self.tolerance = self._tolerance.to_dict()
        self.nodata = nodata
        self.subchunk_target_elems = validate_subchunk_target_elems(subchunk_target_elems)
        sc = validate_subchunk_shape(subchunk_shape)
        self.subchunk_shape = list(sc) if sc is not None else None
        msc = validate_max_subchunk_shape(max_subchunk_shape)
        self.max_subchunk_shape = list(msc) if msc is not None else None
        order = validate_dim_order(dim_order)
        self.dim_order = list(order) if order is not None else None
        self._dither = Dither.coerce(dither)
        self.dither = self._dither.to_dict()
        self.preserve_signed_zero = validate_bool_flag(preserve_signed_zero, "preserve_signed_zero")
        self.preserve_zero_in_lossy = validate_bool_flag(preserve_zero_in_lossy, "preserve_zero_in_lossy")
        self._valid_range = ValidRange.coerce(valid_range)
        self.valid_range = None if self._valid_range.is_none() else self._valid_range.to_dict()
        if categorical_values is not None and categorical_bits is not None:
            raise ValueError("Specify at most one of 'categorical_values' or 'categorical_bits'")
        self.categorical_values = list(categorical_values) if categorical_values is not None else None
        cb = validate_categorical_bits(categorical_bits)
        self.categorical_bits = list(cb) if cb else None
        self.num_threads = validate_num_threads(num_threads)

    def encode(self, buf: Any) -> bytes:
        is_complex = False
        sc_shape_eff: list[int] | None = list(self.subchunk_shape) if self.subchunk_shape is not None else None
        order_eff: list[int] | None = list(self.dim_order) if self.dim_order is not None else None
        target_eff = self.subchunk_target_elems
        nodata_eff = self.nodata
        if isinstance(buf, np.ndarray):
            if buf.dtype in (np.complex64, np.dtype("<c8"), np.dtype(">c8"), np.complex128, np.dtype("<c16"), np.dtype(">c16")):
                is_complex = True
                is_c64 = buf.dtype.itemsize == 8
                arr_c = np.ascontiguousarray(buf, dtype="<c8" if is_c64 else "<c16")
                logical_shape = tuple(int(s) for s in arr_c.shape)
                if len(logical_shape) > 14:
                    raise ValueError("complex64/complex128 arrays support at most 14 logical dimensions")
                if self.categorical_values is not None or self.categorical_bits is not None:
                    raise ValueError("categorical_values / categorical_bits are not supported on complex64/complex128 arrays")
                if nodata_eff is not None:
                    if isinstance(nodata_eff, str) and nodata_eff.lower() == "nan":
                        nodata_eff = "nan"
                    elif isinstance(nodata_eff, (float, np.floating)) and bool(np.isnan(nodata_eff)):
                        nodata_eff = "nan"
                    elif (
                        isinstance(nodata_eff, (complex, np.complexfloating))
                        and bool(np.isnan(nodata_eff.real))
                        and bool(np.isnan(nodata_eff.imag))
                    ):
                        nodata_eff = "nan"
                    else:
                        raise ValueError(
                            f"complex64/complex128 arrays only support nodata=None or 'nan' (NaN+NaNj), got {nodata_eff!r}"
                        )
                f_dt = np.dtype("<f4") if is_c64 else np.dtype("<f8")
                le_raw = arr_c.view(f_dt).reshape(-1).view(np.uint8).data
                lp_dtype = "float32" if is_c64 else "float64"
                shape = (*logical_shape, 2)
                target_eff *= 2
                if sc_shape_eff is not None and len(sc_shape_eff) == len(logical_shape):
                    sc_shape_eff = [*sc_shape_eff, 2]
                if order_eff is not None and len(order_eff) == len(logical_shape):
                    order_eff = [*order_eff, len(logical_shape)]
            else:
                le_raw, lp_dtype, shape = array_to_le_bytes(buf)
                logical_shape = shape
        else:
            raw = ensure_bytes(buf)
            le_raw = raw
            lp_dtype = "uint8"
            shape = (len(raw),)
            logical_shape = shape

        per_axis_pair = self._tolerance.per_axis_map_for_shape(logical_shape, is_complex=is_complex)
        err_map_bytes, err_map_shape = per_axis_pair if per_axis_pair is not None else (None, None)
        nodata_kind, nodata_bits = scalar_to_nodata_args(lp_dtype, nodata_eff)
        tol_mode, tol_a, tol_b, tol_kb = self._tolerance.to_rust_args()
        dith_mode, dith_key = self._dither.to_rust_args()
        vr_mode, vr_min, vr_max = self._valid_range.to_rust_args()
        cat_bits = resolve_categorical_values(lp_dtype, self.categorical_values, self.categorical_bits)
        msc_rust = max_subchunk_shape_to_rust(
            tuple(self.max_subchunk_shape) if self.max_subchunk_shape is not None else None,
            is_complex=is_complex,
            logical_ndim=len(logical_shape),
        )
        encoded, _stats = encode_bytes(
            le_raw,
            lp_dtype,
            list(shape),
            effort=self.effort,
            tolerance_mode=tol_mode,
            tolerance_param_a=tol_a,
            tolerance_param_b=tol_b,
            tolerance_keepbits=tol_kb,
            nodata_kind=nodata_kind,
            nodata_bits=nodata_bits,
            subchunk_target_elems=target_eff,
            subchunk_shape=sc_shape_eff,
            max_subchunk_shape=msc_rust,
            dim_order=order_eff,
            dither_mode=dith_mode,
            dither_key=dith_key,
            preserve_signed_zero=self.preserve_signed_zero,
            preserve_zero_in_lossy=self.preserve_zero_in_lossy,
            valid_range_mode=vr_mode,
            valid_range_min=vr_min,
            valid_range_max=vr_max,
            categorical_values=cat_bits,
            num_threads=self.num_threads,
            max_error_map_f64_le=err_map_bytes,
            max_error_map_shape=err_map_shape,
        )
        return encoded

    def decode(
        self,
        buf: Any,
        out: Any = None,
        *,
        out_dtype: Any = None,
        rounding: Any = "nearest_even",
        saturate_overflow: bool = False,
        nodata_to_nan: bool = False,
        as_complex: bool = False,
    ) -> Any:
        raw_encoded = ensure_bytes(buf)
        eff_out_dtype, rnd, rnd_seed, sat, nd_nan, _, implied_cplx = normalize_decode_options(
            out_dtype=out_dtype,
            rounding=rounding,
            saturate_overflow=saturate_overflow,
            nodata_to_nan=nodata_to_nan,
            out=out if isinstance(out, np.ndarray) and np.iscomplexobj(out) else None,
            allow_complex=True,
        )
        use_complex = validate_bool_flag(as_complex, "as_complex") or implied_cplx
        if not use_complex and eff_out_dtype is None and isinstance(out, np.ndarray) and out.dtype != object and out.dtype.kind != "V":
            try:
                cand_dt = numpy_dtype_to_lpcodec(out.dtype)
            except ValueError:
                cand_dt = None
            if cand_dt is not None:
                dir_hdr = py_parse_chunk_directory(raw_encoded)
                # Only infer target dtype when `out` is element-shaped (`size == num_elems`),
                # never when Zarr v2 passes a flat raw-byte `uint8` destination (`size == num_elems * bw`).
                if out.size == dir_hdr.num_elems and cand_dt != dir_hdr.dtype:
                    eff_out_dtype = cand_dt
        lp_dtype, shape, raw_le = decode_bytes(
            raw_encoded,
            num_threads=self.num_threads,
            out_dtype=eff_out_dtype,
            rounding=rnd,
            rounding_seed=rnd_seed,
            saturate_overflow=sat,
            nodata_to_nan=nd_nan,
        )
        if use_complex:
            if len(shape) == 0 or shape[-1] != 2 or lp_dtype not in ("float32", "float64"):
                raise ValueError(
                    f"Complex decode requires a trailing (..., 2) float32/float64 chunk, got {lp_dtype} {tuple(shape)}"
                )
            le_c = np.dtype("<c8") if lp_dtype == "float32" else np.dtype("<c16")
            arr_c = np.frombuffer(raw_le, dtype=le_c).reshape(tuple(shape[:-1]))
            arr = arr_c.astype(np.complex64 if lp_dtype == "float32" else np.complex128, copy=True)
        else:
            arr = le_bytes_to_array(raw_le, lp_dtype, tuple(shape))
        if out is not None:
            return ndarray_copy(arr, out)
        return arr

    def get_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "id": self.codec_id,
            "effort": self.effort,
            "tolerance": self._tolerance.to_dict(),
            "nodata": self.nodata,
            "subchunk_target_elems": self.subchunk_target_elems,
        }
        if self.subchunk_shape is not None:
            cfg["subchunk_shape"] = list(self.subchunk_shape)
        if self.max_subchunk_shape is not None:
            cfg["max_subchunk_shape"] = list(self.max_subchunk_shape)
        if self.dim_order is not None:
            cfg["dim_order"] = list(self.dim_order)
        if not self._dither.is_default():
            cfg["dither"] = self._dither.to_dict()
        if not self.preserve_signed_zero:
            cfg["preserve_signed_zero"] = False
        if self.preserve_zero_in_lossy:
            cfg["preserve_zero_in_lossy"] = True
        if self.valid_range is not None:
            cfg["valid_range"] = self.valid_range
        if self.categorical_values is not None:
            cfg["categorical_values"] = list(self.categorical_values)
        if self.categorical_bits is not None:
            cfg["categorical_bits"] = serialize_categorical_bits_json(self.categorical_bits)
        if self.num_threads != 0:
            cfg["num_threads"] = self.num_threads
        return cfg

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> LPCodec:
        cfg = dict(config)
        cfg.pop("id", None)
        return cls(**cfg)


register_codec(LPCodec)

__all__ = ["LPCodec"]
