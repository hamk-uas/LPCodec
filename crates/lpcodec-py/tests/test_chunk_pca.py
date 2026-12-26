"""Tests for the `lpcodec.chunk_pca` reference writer/reader and `pca:` v0.1 schema."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

zarr = pytest.importorskip("zarr")
from zarr.storage import MemoryStore  # noqa: E402

import lpcodec  # noqa: E402
from lpcodec.chunk_pca import (  # noqa: E402
    CHUNK_PCA_UUID,
    open_chunk_pca_zarr,
    write_chunk_pca_zarr,
)


def test_chunk_pca_roundtrip_dithered_and_undithered_with_nan() -> None:
    rng = np.random.default_rng(42)
    # Correlated 32-channel 4D array [2, 32, 48, 48] with coastal NaN block
    latent = rng.normal(0.0, 1.0, size=(2, 6, 48, 48)).astype(np.float32)
    mix = rng.normal(0.0, 0.4, size=(6, 32)).astype(np.float32)
    x = np.einsum("tkhw,kc->tchw", latent, mix) + rng.normal(0.0, 0.02, size=(2, 32, 48, 48)).astype(np.float32)
    x[0, :, :8, :8] = np.nan

    for dither_mode in ("auto", "none"):
        store = MemoryStore()
        write_chunk_pca_zarr(
            store,
            x,
            channel_axis=1,
            block_shape=(1, None, 32, 32),
            score_tolerance=0.05,
            basis_tolerance=1e-3,
            dither=dither_mode,
            score_channel_chunk=8,
            dimension_names=("time", "band", "y", "x"),
        )
        view = open_chunk_pca_zarr(store)
        assert view.shape == x.shape
        assert view.attrs["pca:version"] == "0.1"
        assert any(c.get("uuid") == CHUNK_PCA_UUID for c in view.attrs["zarr_conventions"])

        full = view[:]
        assert full.shape == x.shape
        assert np.array_equal(np.isnan(full), np.isnan(x))
        valid = ~np.isnan(x)
        rmse = float(np.sqrt(np.mean((full[valid] - x[valid]) ** 2)))
        assert rmse < 0.05

        # Partial spatial/temporal/channel slice matches full reconstruction
        sub = view[1, 4:20, 10:42, 15:45]
        np.testing.assert_allclose(sub, full[1, 4:20, 10:42, 15:45], rtol=1e-5, atol=1e-5)


def test_chunk_pca_matryoshka_shells_prefix_slicing() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 0.5, size=(1, 32, 32, 32)).astype(np.float32)
    store = MemoryStore()
    write_chunk_pca_zarr(
        store,
        x,
        channel_axis=1,
        block_shape=(1, None, 32, 32),
        shells=(4, 12, 16),
        score_tolerance=0.02,
        dither="none",
        score_channel_chunk=4,
    )
    view = open_chunk_pca_zarr(store)
    assert view.shells == (4, 12, 16)
    full = view[:]
    prefix4 = view[:, :4, :, :]
    prefix16 = view[:, :16, :, :]
    np.testing.assert_allclose(prefix4, full[:, :4, :, :], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(prefix16, full[:, :16, :, :], rtol=1e-5, atol=1e-5)


def test_schema_json_exists_and_matches_uuid() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    schema_path = repo_root / "conventions" / "chunk-pca" / "v0.1" / "schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["$defs"]["conventionMetadata"]["properties"]["uuid"]["const"] == CHUNK_PCA_UUID


def test_chunk_pca_matryoshka_channel_weights() -> None:
    rng = np.random.default_rng(123)
    latent = rng.normal(0.0, 1.0, size=(1, 8, 64, 64)).astype(np.float32)
    mix = rng.normal(0.0, 0.5, size=(8, 32)).astype(np.float32)
    x = np.einsum("tkhw,kc->tchw", latent, mix) + rng.normal(0.0, 0.05, size=(1, 32, 64, 64)).astype(np.float32)

    weights = np.ones(32, dtype=np.float64)
    weights[:4] = 3.0
    weights[4:16] = 1.5
    weights[16:] = 0.75

    store = MemoryStore()
    write_chunk_pca_zarr(
        store,
        x,
        channel_axis=1,
        block_shape=(1, None, 64, 64),
        channel_weights=weights,
        score_tolerance=0.06,
        dither="auto",
    )
    view = open_chunk_pca_zarr(store)
    assert "pca:channel_weights" in view.attrs
    rec = view[:]
    rmse_k4 = float(np.sqrt(np.mean((rec[:, :4] - x[:, :4]) ** 2)))
    rmse_tail = float(np.sqrt(np.mean((rec[:, 16:] - x[:, 16:]) ** 2)))
    assert rmse_k4 < 0.45 * rmse_tail


def test_chunk_pca_full_rank_dithered_errors_are_uncorrelated_white() -> None:
    rng = np.random.default_rng(99)
    # Smoothly correlated spatial + cross-channel field so any basis leak would inflate pooling
    gy, gx = np.meshgrid(np.linspace(0, 2 * np.pi, 128), np.linspace(0, 2 * np.pi, 128), indexing="ij")
    modes = np.stack([np.sin(gy + k * 0.4) * np.cos(gx - k * 0.3) for k in range(6)], axis=0).astype(np.float32)
    mix = rng.normal(0.0, 0.8, size=(6, 16)).astype(np.float32)
    x = np.einsum("khw,kc->chw", modes, mix)[None, ...]

    store = MemoryStore()
    write_chunk_pca_zarr(
        store,
        x,
        channel_axis=1,
        block_shape=(1, None, 128, 128),
        score_tolerance=0.05,
        basis_tolerance=1e-3,
        dither="auto",
    )
    rec = open_chunk_pca_zarr(store)[:]
    err = (rec - x)[0]  # [16, 128, 128]
    ac1_x = float(np.mean(err[:, :, :-1] * err[:, :, 1:]) / np.mean(err**2))
    corr_mat = np.corrcoef(err.reshape(16, -1))
    off_diag = float(np.mean(np.abs(corr_mat[~np.eye(16, dtype=bool)])))
    blk_e = err.reshape(16, 8, 16, 8, 16).mean(axis=(2, 4))
    pool_ratio = float(np.sqrt(np.mean(blk_e**2)) / (np.sqrt(np.mean(err**2)) / 16.0))
    assert abs(ac1_x) < 0.02
    assert off_diag < 0.02
    assert 0.94 <= pool_ratio <= 1.06


