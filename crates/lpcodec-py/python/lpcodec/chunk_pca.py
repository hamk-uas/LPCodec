"""Reference writer and lazy reader for the draft `pca:` Zarr v3 Group convention (`v0.1`).

Represents an `N`-dimensional multi-channel floating-point array (such as 128-channel
`TESSERA v2` geospatial embeddings, hyperspectral cubes, or ensemble fields) as a standard
3-array Zarr v3 Group (`scores`, `pca_basis`, `pca_mean`) compressed by `LPCodec2`:

- `scores`: rotated principal-component coordinates `s = (x - mu) @ Q^T`, chunked along
  sub-blocks of components (default `16`) and the block window on non-channel axes,
- `pca_basis`: per-block orthonormal eigenvector matrices `Q` (`[..., R, C]`), compressed
  with `Tolerance.absolute(basis_tolerance)` (default `1e-3`) and `preserve_zero_in_lossy=True`
  so zeroed inactive rows compress to 1-byte constant-zero sub-chunks,
- `pca_mean`: per-block channel means `mu` (`[..., C]`), compressed losslessly.

Conforms to `https://hamk-uas.github.io/LPCodec/conventions/chunk-pca/v0.1/schema.json`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
import zarr

from ._types import Dither, Tolerance
from .zarr3 import LpcodecCodec

CHUNK_PCA_UUID = "8c4f9b2a-7e31-4d86-9a52-1f0c6b3d8e41"
CHUNK_PCA_SCHEMA_URL = "https://hamk-uas.github.io/LPCodec/conventions/chunk-pca/v0.1/schema.json"
CHUNK_PCA_SPEC_URL = "https://github.com/hamk-uas/LPCodec/blob/main/conventions/chunk-pca/README.md"


def chunk_pca_convention_metadata() -> dict[str, str]:
    """Return the `zarr_conventions` Convention Metadata Object (CMO) for `pca:` `v0.1`."""
    return {
        "uuid": CHUNK_PCA_UUID,
        "schema_url": CHUNK_PCA_SCHEMA_URL,
        "spec_url": CHUNK_PCA_SPEC_URL,
        "name": "pca:",
        "description": "Chunk-local Principal Component Analysis (PCA / KLT) decomposition for multi-channel Zarr v3 groups.",
    }


def _fit_local_basis(
    flat_valid: np.ndarray[Any, Any],
    n_components: int,
    shells: tuple[int, ...] | None,
    weights: np.ndarray[Any, Any] | None = None,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Fit centered synthesis basis `B` (`[R, C]`), analysis matrix `A` (`[C, R]`), and mean `mu` (`[C]`).

    When `weights` (`w_c > 0`) is given, fits SVD on `(x - mu) * w`, returning `B = V^T / w`
    and `A = diag(w) @ V` so `s = (x - mu) @ A` and `x_hat = s @ B + mu` achieve exact `1 / w_c`
    Matryoshka per-channel error scaling with zero extra decode steps.
    """
    c_dim = int(flat_valid.shape[1])
    w = np.ones((c_dim,), dtype=np.float64) if weights is None else weights.astype(np.float64, copy=False)
    if flat_valid.shape[0] == 0:
        return (
            np.zeros((n_components, c_dim), dtype=np.float32),
            np.zeros((c_dim, n_components), dtype=np.float64),
            np.zeros((c_dim,), dtype=np.float32),
        )
    x64 = flat_valid.astype(np.float64, copy=False)
    mu = x64.mean(axis=0)
    xc_w = (x64 - mu) * w[None, :]
    if shells is None:
        if xc_w.shape[0] >= 2:
            _, _, vt = np.linalg.svd(xc_w, full_matrices=False)
            q_full = np.eye(c_dim, dtype=np.float64)
            q_full[: vt.shape[0], :] = vt
        else:
            q_full = np.eye(c_dim, dtype=np.float64)
        vt_r = q_full[:n_components]
        b_syn = (vt_r / w[None, :]).astype(np.float32)
        a_ana = w[:, None] * vt_r.T
        return b_syn, a_ana, mu.astype(np.float32)

    q_blk = np.zeros((c_dim, c_dim), dtype=np.float64)
    off = 0
    for width in shells:
        sub = xc_w[:, off : off + width]
        if sub.shape[0] >= 2:
            _, _, vt_s = np.linalg.svd(sub, full_matrices=False)
            eye_s = np.eye(width, dtype=np.float64)
            eye_s[: vt_s.shape[0], :] = vt_s
            q_blk[off : off + width, off : off + width] = eye_s
        else:
            q_blk[off : off + width, off : off + width] = np.eye(width, dtype=np.float64)
        off += width
    vt_r = q_blk[:n_components]
    b_syn = (vt_r / w[None, :]).astype(np.float32)
    a_ana = w[:, None] * vt_r.T
    return b_syn, a_ana, mu.astype(np.float32)


def write_chunk_pca_zarr(
    store: Any,
    array: np.ndarray[Any, Any],
    *,
    channel_axis: int = 1,
    block_shape: Sequence[int | None] | None = None,
    n_components: int | None = None,
    shells: Sequence[int] | None = None,
    channel_weights: Sequence[float] | np.ndarray[Any, Any] | None = None,
    score_tolerance: Tolerance | dict[str, Any] | float | None = None,
    basis_tolerance: float = 1e-3,
    dither: Dither | str | int | bool | None = "auto",
    effort: str = "default",
    score_channel_chunk: int = 16,
    subchunk_target_elems: int = 4_096,
    prune_inactive_rows: bool = True,
    dimension_names: Sequence[str] | None = None,
    extra_conventions: Sequence[dict[str, Any]] | None = None,
    extra_group_attributes: dict[str, Any] | None = None,
    scores_attributes: dict[str, Any] | None = None,
    consolidate: bool = True,
) -> zarr.Group:
    """Write an `N`-D floating-point array as a `pca:` v0.1 3-array Zarr v3 Group.

    Parameters
    ----------
    store:
        Zarr v3 store or path (e.g. `zarr.storage.LocalStore(path)` or `MemoryStore()`).
    array:
        Input `float32` or `float64` NumPy ndarray with `ndim >= 2`. Non-finite (`NaN`)
        samples along `channel_axis` are preserved at their exact spatial/temporal positions.
    channel_axis:
        Axis index of the channel/embedding dimension (default `1` for `[time, band, y, x]`).
    block_shape:
        Locality block shape of length `array.ndim` with `None` at `channel_axis`
        (defaults to `1` on leading axes and `min(128, dim)` on the last two spatial axes).
    n_components:
        Number of principal components `R` (`1 <= R <= C`, default `C`).
    shells:
        Optional contiguous channel widths summing to `C` for Matryoshka prefix-preserving
        block-diagonal PCA (e.g. `[4, 12, 16, 32, 64]`). Requires `n_components == C`.
    score_tolerance:
        `Tolerance` (or scalar absolute `max_error` float, or `None` for lossless) for `scores`.
    basis_tolerance:
        Absolute `max_error` for `pca_basis` (default `1e-3`).
    dither:
        Dither mode for `scores` (`"auto"`, `"none"`, or seeded `Dither`).
    prune_inactive_rows:
        When `True` and `dither` is `"none"` under scalar absolute `score_tolerance`, rows
        `[r_active:, :]` whose quantized scores are all zero are zeroed in `pca_basis`.
    """
    arr = np.asarray(array)
    if arr.ndim < 2 or arr.dtype not in (np.float32, np.float64):
        raise ValueError(f"array must be float32 or float64 with ndim >= 2, got {arr.dtype} shape={arr.shape}")
    ndim = arr.ndim
    ch_ax = int(channel_axis) % ndim
    c_dim = int(arr.shape[ch_ax])
    r_dim = c_dim if n_components is None else int(n_components)
    if not (1 <= r_dim <= c_dim):
        raise ValueError(f"n_components must be in 1..={c_dim}, got {r_dim}")

    shells_t: tuple[int, ...] | None = None
    if shells is not None:
        shells_t = tuple(int(s) for s in shells)
        if any(s < 1 for s in shells_t) or sum(shells_t) != c_dim:
            raise ValueError(f"shells must be positive integers summing to {c_dim}, got {shells_t}")
        if r_dim != c_dim:
            raise ValueError("shells requires n_components == n_channels")

    weights_arr: np.ndarray[Any, Any] | None = None
    if channel_weights is not None:
        weights_arr = np.asarray(channel_weights, dtype=np.float64)
        if weights_arr.shape != (c_dim,) or not np.all(np.isfinite(weights_arr)) or np.any(weights_arr <= 0.0):
            raise ValueError(
                f"channel_weights must be a finite positive 1D sequence of length {c_dim}, got shape={weights_arr.shape}"
            )

    if block_shape is None:
        non_ch_axes = [ax for ax in range(ndim) if ax != ch_ax]
        spatial_axes = set(non_ch_axes[-2:])
        blk: list[int | None] = [
            None if ax == ch_ax else (min(128, int(arr.shape[ax])) if ax in spatial_axes else 1)
            for ax in range(ndim)
        ]
    else:
        if len(block_shape) != ndim:
            raise ValueError(f"block_shape must have length {ndim}, got {block_shape!r}")
        blk = [None if i == ch_ax else int(block_shape[i]) for i in range(ndim)]  # type: ignore[arg-type]
        if block_shape[ch_ax] is not None:
            raise ValueError(f"block_shape[{ch_ax}] (channel_axis) must be None, got {block_shape[ch_ax]!r}")
        if any(b is not None and b < 1 for b in blk):
            raise ValueError(f"non-channel block_shape entries must be >= 1, got {block_shape!r}")

    if isinstance(score_tolerance, (int, float)) and not isinstance(score_tolerance, bool):
        sc_tol = Tolerance.absolute(float(score_tolerance))
    else:
        sc_tol = Tolerance.from_dict(score_tolerance)
    dith_obj = Dither.coerce(dither)
    tol_mode, tol_a, _, _ = sc_tol.to_rust_args()
    is_undith_abs = dith_obj.mode == "none" and tol_mode == "absolute"
    tau_abs = float(tol_a) if tol_mode == "absolute" and tol_a is not None else 0.0

    non_ch_axes = [ax for ax in range(ndim) if ax != ch_ax]
    grid_dims = [math.ceil(int(arr.shape[ax]) / int(blk[ax])) for ax in non_ch_axes]  # type: ignore[arg-type]

    scores_shape = tuple(r_dim if ax == ch_ax else int(arr.shape[ax]) for ax in range(ndim))
    basis_shape = (*grid_dims, r_dim, c_dim)
    mean_shape = (*grid_dims, c_dim)

    scores_data = np.full(scores_shape, np.nan, dtype=np.float32)
    basis_data = np.zeros(basis_shape, dtype=np.float32)
    mean_data = np.zeros(mean_shape, dtype=np.float32)

    basis_tol = Tolerance.absolute(float(basis_tolerance))
    did_prune = False

    for g_idx in product(*(range(g) for g in grid_dims)):
        slc: list[slice] = [slice(None)] * ndim
        for ax, gi in zip(non_ch_axes, g_idx, strict=True):
            step_b = int(blk[ax])  # type: ignore[arg-type]
            s0 = gi * step_b
            slc[ax] = slice(s0, min(int(arr.shape[ax]), s0 + step_b))

        sub = np.moveaxis(arr[tuple(slc)], ch_ax, -1)  # [..., C]
        sub_shape = sub.shape[:-1]
        flat = sub.reshape(-1, c_dim)
        valid_mask = np.all(np.isfinite(flat), axis=1)
        if not np.any(valid_mask):
            continue

        b_mat, _, mu_vec = _fit_local_basis(flat[valid_mask], r_dim, shells_t, weights_arr)
        # Quantize basis & mean through exact LPCodec2 round-trip and project with the exact
        # (weighted) right-pseudoinverse of the quantized basis `b_enc` so `(x - mu) @ A @ b_enc == x - mu`
        # at full rank (eliminating 100% of `1e-3` basis-quantization non-orthogonality drift!).
        b_enc, _ = _roundtrip_lpcodec(b_mat, tolerance=basis_tol)
        mu_enc, _ = _roundtrip_lpcodec(mu_vec, tolerance=Tolerance.lossless())
        w_vec = np.ones((c_dim,), dtype=np.float64) if weights_arr is None else weights_arr
        a_pinv = w_vec[:, None] * np.linalg.pinv(b_enc.astype(np.float64) * w_vec[None, :], rcond=1e-4)
        proj_valid = (flat[valid_mask].astype(np.float64) - mu_enc.astype(np.float64)) @ a_pinv

        if prune_inactive_rows and is_undith_abs and shells_t is None and tau_abs > 0.0:
            active_rows = np.any(np.abs(proj_valid) >= tau_abs, axis=0)
            r_act = int(np.max(np.where(active_rows)[0]) + 1) if np.any(active_rows) else 1
            if r_act < r_dim:
                b_mat_pruned = b_mat.copy()
                b_mat_pruned[r_act:, :] = 0.0
                b_enc, _ = _roundtrip_lpcodec(b_mat_pruned, tolerance=basis_tol, preserve_zero_in_lossy=True)
                a_pinv_act = w_vec[:, None] * np.linalg.pinv(
                    b_enc[:r_act].astype(np.float64) * w_vec[None, :], rcond=1e-4
                )
                proj_valid[:, :r_act] = (
                    flat[valid_mask].astype(np.float64) - mu_enc.astype(np.float64)
                ) @ a_pinv_act
                proj_valid[:, r_act:] = 0.0
                did_prune = True

        block_scores = np.full((flat.shape[0], r_dim), np.nan, dtype=np.float32)
        block_scores[valid_mask] = proj_valid.astype(np.float32)
        restored_scores = np.moveaxis(block_scores.reshape(*sub_shape, r_dim), -1, ch_ax)

        scores_data[tuple(slc)] = restored_scores
        basis_data[g_idx] = b_enc
        mean_data[g_idx] = mu_enc

    pca_cmo = chunk_pca_convention_metadata()
    group_convs = [*(extra_conventions or []), pca_cmo]
    group_attrs: dict[str, Any] = {
        **(extra_group_attributes or {}),
        "zarr_conventions": group_convs,
        "pca:version": "0.1",
        "pca:scores_array": "scores",
        "pca:basis_array": "pca_basis",
        "pca:mean_array": "pca_mean",
        "pca:channel_axis": ch_ax,
        "pca:n_channels": c_dim,
        "pca:n_components": r_dim,
        "pca:block_shape": blk,
        "pca:reconstruction": "scores_times_basis_plus_mean",
        "pca:logical_dtype": str(arr.dtype),
        "pca:pruned_rows_zeroed": bool(did_prune),
    }
    if shells_t is not None:
        group_attrs["pca:shells"] = list(shells_t)
    if weights_arr is not None:
        group_attrs["pca:channel_weights"] = [float(w) for w in weights_arr]

    grp = zarr.create_group(store=store, overwrite=True, attributes=group_attrs)

    scores_chunks = tuple(
        min(r_dim, int(score_channel_chunk)) if ax == ch_ax else int(blk[ax])  # type: ignore[arg-type]
        for ax in range(ndim)
    )
    scores_subchunk_max: list[int | None] = [
        1 if ax == ch_ax else (min(64, int(blk[ax])) if ax in set(non_ch_axes[-2:]) else 1)  # type: ignore[arg-type]
        for ax in range(ndim)
    ]
    sc_attrs: dict[str, Any] = {
        **(scores_attributes or {}),
        "zarr_conventions": [
            *([c for c in (scores_attributes or {}).get("zarr_conventions", [])]),
            pca_cmo,
        ],
        "pca:role": "scores",
    }
    arr_scores = grp.create_array(
        "scores",
        shape=scores_shape,
        chunks=scores_chunks,
        dtype="float32",
        fill_value=float("nan"),
        dimension_names=list(dimension_names) if dimension_names is not None else None,
        serializer=LpcodecCodec(
            effort=effort,
            tolerance=sc_tol,
            dither=dith_obj,
            subchunk_target_elems=subchunk_target_elems,
            max_subchunk_shape=scores_subchunk_max,
        ),
        compressors=None,
        attributes=sc_attrs,
    )
    arr_scores[...] = scores_data

    basis_chunks = (*(1 for _ in grid_dims), r_dim, c_dim)
    basis_sc = (*(1 for _ in grid_dims), min(16, r_dim), c_dim)
    basis_dim_names = [*(f"block_{i}" for i in range(len(grid_dims))), "component", "channel"]
    arr_basis = grp.create_array(
        "pca_basis",
        shape=basis_shape,
        chunks=basis_chunks,
        dtype="float32",
        dimension_names=basis_dim_names,
        serializer=LpcodecCodec(
            effort=effort,
            tolerance=basis_tol,
            dither=Dither.none(),
            preserve_zero_in_lossy=True,
            subchunk_shape=basis_sc,
        ),
        compressors=None,
        attributes={
            "zarr_conventions": [pca_cmo],
            "pca:role": "basis",
        },
    )
    arr_basis[...] = basis_data

    mean_chunks = (*(1 for _ in grid_dims), c_dim)
    mean_dim_names = [*(f"block_{i}" for i in range(len(grid_dims))), "channel"]
    arr_mean = grp.create_array(
        "pca_mean",
        shape=mean_shape,
        chunks=mean_chunks,
        dtype="float32",
        dimension_names=mean_dim_names,
        serializer=LpcodecCodec(effort=effort),
        compressors=None,
        attributes={
            "zarr_conventions": [pca_cmo],
            "pca:role": "mean",
        },
    )
    arr_mean[...] = mean_data

    if consolidate:
        zarr.consolidate_metadata(store)
        grp = zarr.open_consolidated(store=store, mode="r")
    return grp


def _roundtrip_lpcodec(
    arr: np.ndarray[Any, Any],
    *,
    tolerance: Tolerance,
    preserve_zero_in_lossy: bool = False,
) -> tuple[np.ndarray[Any, Any], bytes]:
    from . import decode, encode

    raw = encode(
        arr,
        tolerance=tolerance,
        dither=Dither.none(),
        preserve_zero_in_lossy=preserve_zero_in_lossy,
    )
    return decode(raw), raw


@dataclass(frozen=True)
class ChunkPcaGroup:
    """Lazy array-like reader over a `pca:` v0.1 Zarr v3 Group."""

    group: zarr.Group
    shape: tuple[int, ...]
    dtype: np.dtype[Any]
    channel_axis: int
    n_channels: int
    n_components: int
    block_shape: tuple[int | None, ...]
    shells: tuple[int, ...] | None
    reconstruction: str

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def attrs(self) -> dict[str, Any]:
        return dict(self.group.attrs)

    def __getitem__(self, selection: Any) -> np.ndarray[Any, Any]:
        norm_sel, squeeze_axes = _normalize_selection(selection, self.shape)
        ch_ax = self.channel_axis
        ch_slice = norm_sel[ch_ax]
        ch_indices = np.arange(self.n_channels)[ch_slice]

        # Determine how many leading components / basis rows are needed (shell-aware prefix optimization!)
        r_needed = self.n_components
        c_needed = self.n_channels
        if self.shells is not None and ch_indices.size > 0:
            max_ch = int(ch_indices.max()) + 1
            cum = 0
            for width in self.shells:
                cum += width
                if cum >= max_ch:
                    r_needed = min(self.n_components, cum)
                    c_needed = cum
                    break

        scores_arr = self.group[str(self.group.attrs["pca:scores_array"])]
        basis_arr = self.group[str(self.group.attrs["pca:basis_array"])]
        mean_arr = (
            self.group[str(self.group.attrs["pca:mean_array"])]
            if self.reconstruction == "scores_times_basis_plus_mean"
            else None
        )

        non_ch_axes = [ax for ax in range(self.ndim) if ax != ch_ax]
        out_shape = [
            int(ch_indices.size) if ax == ch_ax else len(range(*norm_sel[ax].indices(self.shape[ax])))
            for ax in range(self.ndim)
        ]
        out = np.full(out_shape, np.nan, dtype=np.float32)
        if out.size == 0:
            return _finalize_out(out, squeeze_axes, self.dtype)

        # Intersecting block ranges along each non-channel axis
        blk_ranges: list[range] = []
        axis_starts: list[int] = []
        axis_stops: list[int] = []
        axis_steps: list[int] = []
        for ax in non_ch_axes:
            s0, s1, st = norm_sel[ax].indices(self.shape[ax])
            if st <= 0:
                raise ValueError("ChunkPcaGroup slicing requires positive step sizes")
            axis_starts.append(s0)
            axis_stops.append(s1)
            axis_steps.append(st)
            if s1 <= s0:
                return _finalize_out(out, squeeze_axes, self.dtype)
            b_len = int(self.block_shape[ax])  # type: ignore[arg-type]
            blk_ranges.append(range(s0 // b_len, ((s1 - 1) // b_len) + 1))

        for g_idx in product(*blk_ranges):
            sc_query: list[Any] = [slice(None)] * self.ndim
            sc_query[ch_ax] = slice(0, r_needed)
            out_dst: list[Any] = [slice(None)] * self.ndim
            empty_tile = False

            for pos_idx, (ax, gi) in enumerate(zip(non_ch_axes, g_idx, strict=True)):
                b_len = int(self.block_shape[ax])  # type: ignore[arg-type]
                b0 = gi * b_len
                b1 = min(self.shape[ax], b0 + b_len)
                s0 = axis_starts[pos_idx]
                s1 = axis_stops[pos_idx]
                st = axis_steps[pos_idx]
                first_k = 0 if b0 <= s0 else math.ceil((b0 - s0) / st)
                first_coord = s0 + first_k * st
                if first_coord >= min(b1, s1):
                    empty_tile = True
                    break
                last_coord = min(b1, s1) - 1
                last_k = (last_coord - s0) // st
                sc_query[ax] = slice(first_coord, s0 + last_k * st + 1, st)
                out_dst[ax] = slice(first_k, last_k + 1)

            if empty_tile:
                continue

            sc_sub = np.asarray(scores_arr[tuple(sc_query)], dtype=np.float32)
            q_blk = np.asarray(basis_arr[(*g_idx, slice(0, r_needed), slice(0, c_needed))], dtype=np.float32)
            sc_last = np.moveaxis(sc_sub, ch_ax, -1)  # [..., r_needed]
            rec = sc_last @ q_blk  # [..., c_needed]
            if mean_arr is not None:
                mu_blk = np.asarray(mean_arr[(*g_idx, slice(0, c_needed))], dtype=np.float32)
                rec = rec + mu_blk
            rec_sel = rec[..., ch_indices]
            out[tuple(out_dst)] = np.moveaxis(rec_sel, -1, ch_ax)

        return _finalize_out(out, squeeze_axes, self.dtype)


def open_chunk_pca_zarr(store: Any, *, consolidated: bool | None = None) -> ChunkPcaGroup:
    """Open a `pca:` v0.1 Zarr v3 Group for lazy slice reconstruction."""
    if isinstance(store, zarr.Group):
        grp = store
    else:
        if consolidated is True:
            grp = zarr.open_consolidated(store=store, mode="r")
        elif consolidated is False:
            grp = zarr.open_group(store=store, mode="r")
        else:
            try:
                grp = zarr.open_consolidated(store=store, mode="r")
            except Exception:
                grp = zarr.open_group(store=store, mode="r")

    attrs = dict(grp.attrs)
    if "pca:scores_array" not in attrs or "pca:basis_array" not in attrs:
        raise ValueError("Zarr group does not declare required pca: attributes")
    scores_arr = grp[str(attrs["pca:scores_array"])]
    ch_ax = int(attrs["pca:channel_axis"])
    n_ch = int(attrs["pca:n_channels"])
    n_comp = int(attrs["pca:n_components"])
    logical_shape = tuple(n_ch if ax == ch_ax else int(scores_arr.shape[ax]) for ax in range(scores_arr.ndim))
    blk = tuple(None if x is None else int(x) for x in attrs["pca:block_shape"])
    shells_raw = attrs.get("pca:shells")
    shells = tuple(int(s) for s in shells_raw) if shells_raw is not None else None
    dt = np.dtype(str(attrs.get("pca:logical_dtype", "float32")))
    return ChunkPcaGroup(
        group=grp,
        shape=logical_shape,
        dtype=dt,
        channel_axis=ch_ax,
        n_channels=n_ch,
        n_components=n_comp,
        block_shape=blk,
        shells=shells,
        reconstruction=str(attrs.get("pca:reconstruction", "scores_times_basis_plus_mean")),
    )


def _normalize_selection(
    selection: Any, shape: tuple[int, ...]
) -> tuple[list[slice], list[int]]:
    ndim = len(shape)
    items = list(selection) if isinstance(selection, tuple) else [selection]
    if Ellipsis in items:
        e_pos = items.index(Ellipsis)
        if items.count(Ellipsis) > 1:
            raise IndexError("an index can only have a single ellipsis ('...')")
        fill = ndim - (len(items) - 1)
        items = [*items[:e_pos], *([slice(None)] * max(0, fill)), *items[e_pos + 1 :]]
    while len(items) < ndim:
        items.append(slice(None))
    if len(items) > ndim:
        raise IndexError(f"too many indices for array of dimension {ndim}")

    slices: list[slice] = []
    squeeze_axes: list[int] = []
    for ax, item in enumerate(items):
        if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            idx = int(item)
            if idx < 0:
                idx += shape[ax]
            if not (0 <= idx < shape[ax]):
                raise IndexError(f"index {item} is out of bounds for axis {ax} with size {shape[ax]}")
            slices.append(slice(idx, idx + 1, 1))
            squeeze_axes.append(ax)
        elif isinstance(item, slice):
            slices.append(item)
        else:
            raise TypeError(f"Unsupported index entry {item!r}; use int, slice, or Ellipsis")
    return slices, squeeze_axes


def _finalize_out(
    arr: np.ndarray[Any, Any], squeeze_axes: list[int], dtype: np.dtype[Any]
) -> np.ndarray[Any, Any]:
    res = arr.astype(dtype, copy=False)
    if squeeze_axes:
        res = np.squeeze(res, axis=tuple(squeeze_axes))
    return res
