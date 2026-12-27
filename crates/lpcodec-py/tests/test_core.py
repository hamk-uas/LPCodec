"""Core Python binding tests: all 12 dtypes, ND shapes, tolerances, nodata, and partial decode."""

from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest

import lpcodec
from lpcodec import (
    MAGIC,
    Tolerance,
    TruncatedInputError,
    decode,
    decode_one_subchunk,
    encode,
    encode_with_stats,
    gather_partial_decode,
    parse_chunk_directory,
    parse_chunk_directory_prefix,
    plan_partial_decode,
)


def _sample_array_for_dtype(dtype_name: str, shape: tuple[int, ...] = (12, 16)) -> tuple[np.ndarray, object]:
    n = int(np.prod(shape))
    if dtype_name == "bfloat16":
        dt = np.dtype(ml_dtypes.bfloat16)
        raw_u16 = np.array(
            [0x7FC0 if i % 11 == 0 else (0x3F80 + (i % 64)) for i in range(n)],
            dtype="<u2",
        )
        return raw_u16.view(dt).reshape(shape).copy(), "nan"
    if dtype_name == "float16":
        raw_u16 = np.array(
            [0x7E00 if i % 11 == 0 else (0x3C00 + (i % 64)) for i in range(n)],
            dtype="<u2",
        )
        return raw_u16.view(np.float16).reshape(shape).copy(), np.float16("nan")
    if dtype_name == "float32":
        arr = (250.0 + np.arange(n, dtype=np.float32) * 0.125).reshape(shape)
        arr.ravel()[::11] = np.nan
        return arr, np.float32("nan")
    if dtype_name == "float64":
        arr = (-0.5 + np.arange(n, dtype=np.float64) * 1e-4).reshape(shape)
        arr.ravel()[::11] = np.nan
        return arr, np.float64("nan")
    dt = np.dtype(dtype_name)
    info = np.iinfo(dt)
    nodata = info.min if info.min < 0 else info.max
    arr = ((np.arange(n, dtype=np.int64) * 7 + 3) % 100).astype(dt).reshape(shape)
    arr.ravel()[::13] = nodata
    return arr, nodata


@pytest.mark.parametrize("dtype_name", lpcodec.SUPPORTED_DTYPES)
def test_all_12_dtypes_bit_exact_roundtrip(dtype_name: str) -> None:
    assert MAGIC == b"LPCodec2"
    arr, nodata = _sample_array_for_dtype(dtype_name)
    encoded, stats = encode_with_stats(arr, nodata=nodata)
    assert encoded.startswith(MAGIC)
    assert stats.num_subchunks >= 1
    got = decode(encoded)
    assert got.dtype == arr.dtype
    assert got.shape == arr.shape
    assert got.tobytes() == arr.tobytes()


@pytest.mark.parametrize("shape", [(), (0,), (0, 5), (7,), (8, 12), (4, 6, 8), (2, 3, 4, 5)])
def test_shapes_0d_to_4d_and_empty(shape: tuple[int, ...]) -> None:
    n = int(np.prod(shape)) if shape else 1
    arr = np.arange(n, dtype=np.int16).reshape(shape)
    encoded = encode(arr)
    got = decode(encoded)
    assert got.shape == shape
    assert got.dtype == arr.dtype
    assert np.array_equal(got, arr)


def test_non_contiguous_and_big_endian_inputs() -> None:
    base = np.arange(24 * 18, dtype=">i2").reshape(24, 18)
    sliced = base[::2, ::-2]  # non-contiguous, negative stride, big-endian
    assert not sliced.flags.c_contiguous
    encoded = encode(sliced)
    got = decode(encoded)
    assert got.shape == sliced.shape
    assert np.array_equal(got, sliced)


def test_all_tolerance_modes_respect_bounds_and_preserve_nan() -> None:
    arr = (280.0 + np.arange(16 * 32, dtype=np.float32) * 0.037).reshape(16, 32)
    arr.ravel()[::11] = np.nan
    arr[0, 1] = np.inf
    arr[0, 2] = -np.inf

    cases = [
        (Tolerance.absolute(0.005), 0.005, None),
        (Tolerance.from_noise_sigma(0.01, 0.5), 0.005, None),
        (Tolerance.relative_keepbits(10), None, 1.0 / ((1 << 11) + 1)),
        (Tolerance.relative_max_error(1e-3), None, 1e-3),
        (Tolerance.relative_db(0.5), None, 10.0 ** (0.5 / 10.0) - 1.0),
    ]
    for tol, abs_lim, rel_lim in cases:
        enc = encode(arr, effort="fast", tolerance=tol, nodata="nan")
        got = decode(enc)
        assert got.shape == arr.shape
        assert got.dtype == arr.dtype
        assert np.array_equal(np.isnan(got), np.isnan(arr))
        assert np.array_equal(np.isposinf(got), np.isposinf(arr))
        assert np.array_equal(np.isneginf(got), np.isneginf(arr))
        finite = np.isfinite(arr)
        err = np.abs(got[finite].astype(np.float64) - arr[finite].astype(np.float64))
        if abs_lim is not None:
            assert np.all(err <= abs_lim + 1e-6)
        if rel_lim is not None:
            assert np.all(err <= rel_lim * np.abs(arr[finite].astype(np.float64)) + 1e-6)


def test_integer_absolute_tolerance_and_zero_exact() -> None:
    arr = (np.arange(16 * 32, dtype=np.int16) * 13 - 2000).reshape(16, 32)
    arr[3, 4] = 0
    arr[5, 6] = -9999
    # Default preserve_zero_in_lossy=False dithers 0 unbiasedly within +-10:
    enc = encode(arr, tolerance=Tolerance.absolute(10.0), nodata=-9999)
    got = decode(enc)
    assert got[5, 6] == -9999
    valid = arr != -9999
    assert np.all(np.abs(got[valid].astype(np.int64) - arr[valid].astype(np.int64)) <= 10)

    # Opt-in preserve_zero_in_lossy=True preserves exact 0 -> 0:
    enc_pz = encode(
        arr,
        tolerance=Tolerance.absolute(10.0),
        nodata=-9999,
        preserve_zero_in_lossy=True,
    )
    got_pz = decode(enc_pz)
    assert got_pz[3, 4] == 0
    assert got_pz[5, 6] == -9999
    assert np.all(np.abs(got_pz[valid].astype(np.int64) - arr[valid].astype(np.int64)) <= 10)


def test_low_level_directory_and_partial_decode_api() -> None:
    vol = (np.arange(32 * 64 * 64, dtype=np.int16) % 4096).reshape(32, 64, 64)
    enc = encode(vol, effort="fast", subchunk_shape=(8, 16, 16))
    directory = parse_chunk_directory(enc)
    assert directory.dtype == "int16"
    assert directory.shape == [32, 64, 64]
    assert directory.num_subchunks == 64

    # Prefix parsing detects truncation cleanly and agrees with full directory once header fits.
    with pytest.raises(TruncatedInputError):
        parse_chunk_directory_prefix(enc[:12])
    dir_prefix = parse_chunk_directory_prefix(enc[: directory.data_offset])
    assert dir_prefix.sc_lens == directory.sc_lens
    assert dir_prefix.data_offset == directory.data_offset

    # Request 4 points from a single sub-chunk.
    coords = np.array([[10, 20, 36], [10, 21, 37], [11, 22, 38], [11, 23, 39]], dtype=np.uint64)
    plan = plan_partial_decode(dir_prefix, coords)
    assert len(plan.tile_ids) == 1
    fetched = [
        enc[off : off + length] if length is not None else enc[off:]
        for off, length in plan.tile_byte_ranges
    ]
    got = gather_partial_decode(dir_prefix, plan, fetched)
    expected = np.array([vol[tuple(c)] for c in coords], dtype=np.int16)
    assert np.array_equal(got, expected)

    # Decode single sub-chunk standalone.
    tile_arr = decode_one_subchunk(fetched[0], (8, 16, 16), dir_prefix)
    assert tile_arr.shape == (8, 16, 16)
    assert np.array_equal(tile_arr, vol[8:16, 16:32, 32:48])


def test_corrupt_input_and_max_elements_errors() -> None:
    arr = np.arange(64, dtype=np.int16)
    enc = encode(arr)
    with pytest.raises(ValueError):
        decode(enc, max_elements=10)
    with pytest.raises(ValueError):
        decode(b"not_lpcodec")
    with pytest.raises(ValueError):
        decode(enc[:-1])
    with pytest.raises(ValueError):
        decode(enc + b"\x00")


def test_python_dither_signed_zero_exact_value_and_inf() -> None:
    from lpcodec import Dither, derive_chunk_key

    # 1. Subtractive dithering eliminates ramp terracing and obeys exact bound + deterministic seed.
    y, x = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    ramp = (1.0 + 0.0002 * x + 0.00013 * y).astype(np.float32)
    k0 = derive_chunk_key(999, [0, 0])
    k1 = derive_chunk_key(999, [0, 1])
    assert k0 != k1

    enc_u = encode(ramp, tolerance=Tolerance.absolute(0.005), dither=False)
    enc_d1 = encode(ramp, tolerance=Tolerance.absolute(0.005), dither=Dither.seeded(k0))
    enc_d2 = encode(ramp, tolerance=Tolerance.absolute(0.005), dither=Dither.seeded(k0))
    assert enc_d1 == enc_d2
    got_u = decode(enc_u)
    got_d = decode(enc_d1)
    assert np.max(np.abs(got_d - ramp)) <= 0.005 * (1.0 + 1e-6)
    assert np.mean(np.diff(got_u, axis=1) == 0) > 0.75
    assert np.mean(np.diff(got_d, axis=1) == 0) < 0.02

    # 2. Signed zero preservation vs canonicalization + ±Inf + categorical_values.
    arr = np.array(
        [[0.0, -0.0, np.inf, -np.inf], [np.nan, -999.0, 1.25, -2.5]],
        dtype=np.float32,
    )
    got_ll_uz = decode(encode(arr, nodata="nan", preserve_signed_zero=False))
    assert np.copysign(1.0, got_ll_uz[0, 1]) == 1.0  # -0.0 -> +0.0
    assert np.isposinf(got_ll_uz[0, 2]) and np.isneginf(got_ll_uz[0, 3])
    assert np.isnan(got_ll_uz[1, 0])

    got_abs = decode(
        encode(
            arr,
            nodata="nan",
            tolerance=Tolerance.absolute(0.05),
            dither=Dither.seeded(12345),
            preserve_signed_zero=False,
            categorical_values=[-999.0],
        )
    )
    assert np.copysign(1.0, got_abs[0, 1]) == 1.0
    assert np.isposinf(got_abs[0, 2]) and np.isneginf(got_abs[0, 3])
    assert np.isnan(got_abs[1, 0])
    assert got_abs[1, 1] == np.float32(-999.0)


def test_box_partial_decode_and_memoryview_encode() -> None:
    from lpcodec import (
        gather_box_partial_decode,
        gather_partial_decode,
        parse_chunk_directory_prefix,
        plan_box_partial_decode,
        plan_partial_decode,
    )

    # 1. 0D scalar, non-contiguous view, and bfloat16 zero-`tobytes()` memoryview encode.
    s0 = np.array(12345, dtype=np.int32)
    assert np.array_equal(decode(encode(s0)), s0)

    strided = np.arange(300, dtype=np.int16).reshape(15, 20)[:, ::2]
    assert not strided.flags.c_contiguous
    assert np.array_equal(decode(encode(strided)), strided)

    bf16 = pytest.importorskip("ml_dtypes").bfloat16
    bf_arr = np.array([[1.0, -2.5, 0.0], [3.25, -0.0, 64.0]], dtype=bf16)
    got_bf = decode(encode(bf_arr))
    assert got_bf.dtype == bf_arr.dtype
    assert np.array_equal(got_bf.view(np.uint16), bf_arr.view(np.uint16))

    # 2. Box partial decode + threaded partial decode across multi-subchunk 3D array.
    vol = (np.arange(17 * 29 * 31, dtype=np.int32).reshape(17, 29, 31) * 7 - 5000)
    enc = encode(vol, subchunk_shape=(6, 10, 11))
    directory = parse_chunk_directory_prefix(enc[:4096], max_elements=vol.size)

    bplan = plan_box_partial_decode(directory, [4, 8, 9], [9, 15, 17])
    assert bplan.num_elems == 9 * 15 * 17
    assert bplan.box_start == [4, 8, 9]
    assert bplan.box_shape == [9, 15, 17]
    tiles = [
        enc[off:] if length is None else enc[off : off + length]
        for off, length in bplan.tile_byte_ranges
    ]
    for nth in (0, 1, 2):
        got_box = gather_box_partial_decode(directory, bplan, tiles, num_threads=nth)
        assert got_box.flags.writeable
        assert np.array_equal(got_box, vol[4:13, 8:23, 9:26])

    coords = np.array([[0, 0, 0], [4, 8, 9], [16, 28, 30]], dtype=np.uint64)
    cplan = plan_partial_decode(directory, coords)
    ctiles = [
        enc[off:] if length is None else enc[off : off + length]
        for off, length in cplan.tile_byte_ranges
    ]
    got_pts = gather_partial_decode(directory, cplan, ctiles, num_threads=2)
    assert got_pts.flags.writeable
    assert np.array_equal(got_pts, np.array([vol[0, 0, 0], vol[4, 8, 9], vol[16, 28, 30]]))


def test_package_version_and_py_typed_marker() -> None:
    from pathlib import Path
    import tomllib

    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    expected_ver = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    assert isinstance(lpcodec.__version__, str) and lpcodec.__version__ == expected_ver
    pkg_dir = Path(lpcodec.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file()


def test_from_noise_sigma_step_over_sigma_and_heteroscedastic_maps() -> None:
    # 1. `step_over_sigma` positional, keyword, dict, and legacy `factor` compatibility:
    t_pos = Tolerance.from_noise_sigma(2.0, 1.0)
    t_kw = Tolerance.from_noise_sigma(2.0, step_over_sigma=1.0)
    t_fac = Tolerance.from_noise_sigma(2.0, factor=1.0)
    t_dict = Tolerance.from_dict({"mode": "noise_sigma", "noise_sigma": 2.0, "step_over_sigma": 1.0})
    assert t_pos == t_kw == t_fac == t_dict
    assert t_kw.step_over_sigma == 1.0
    assert t_kw.to_dict() == {"mode": "noise_sigma", "noise_sigma": 2.0, "factor": 1.0}
    with pytest.raises(ValueError, match="Specify at most one"):
        Tolerance.from_noise_sigma(2.0, 1.0, factor=1.0)

    # 2. Sparse TROPOMI-style 3D float32 array with NaN pixels and 12x heteroscedastic sigma span:
    rng = np.random.default_rng(12345)
    shape = (6, 24, 24)
    ch4 = np.full(shape, np.nan, dtype=np.float32)
    sigma = np.full(shape, np.nan, dtype=np.float32)
    for t in range(3, 6):
        yy, xx = np.meshgrid(np.arange(24, dtype=np.float32), np.arange(24, dtype=np.float32), indexing="ij")
        mask = ((yy.astype(int) + xx.astype(int) + t) % 4) != 0
        ch4[t, mask] = (1890.0 + 0.8 * t + 0.25 * yy + 0.15 * xx)[mask]
        sig_slice = np.where(xx < 8, 0.85, np.where(xx < 16, 3.4, 10.2)).astype(np.float32)
        sigma[t, mask] = sig_slice[mask]

    buf_global = encode(
        ch4,
        nodata=np.nan,
        tolerance=Tolerance.from_noise_sigma(0.85, step_over_sigma=1.0),
        subchunk_shape=(1, 8, 8),
        dither=0xCAFE_BABE,
    )
    buf_het, stats_het = encode_with_stats(
        ch4,
        nodata=np.nan,
        noise_sigma_map=sigma,
        step_over_sigma=1.0,
        subchunk_shape=(1, 8, 8),
        dither=0xCAFE_BABE,
    )
    assert stats_het.mode_all_nodata >= 27
    assert len(buf_het) < len(buf_global)

    dec_het = decode(buf_het)
    assert np.array_equal(np.isnan(dec_het), np.isnan(ch4))
    valid = ~np.isnan(ch4)
    err = np.abs(dec_het[valid].astype(np.float64) - ch4[valid].astype(np.float64))
    assert np.all(err <= 0.5 * sigma[valid].astype(np.float64))

    # 3. Direct `max_error_map` on integer `int16` with `nodata=-9999` and `0 -> 0` exact:
    i16_arr = rng.integers(-500, 500, size=(4, 32), dtype=np.int16)
    i16_arr[0, :] = -9999
    i16_arr[1, 0] = 0
    err_map = np.full((4, 32), 10.0, dtype=np.float64)
    err_map[0, :] = np.nan
    err_map[1, :] = 1.0
    buf_i16 = encode(i16_arr, nodata=-9999, max_error_map=err_map, subchunk_shape=(1, 32), dither=42)
    dec_i16 = decode(buf_i16)
    assert np.all(dec_i16[0, :] == -9999)
    assert dec_i16[1, 0] == 0
    assert np.all(np.abs(dec_i16[1, :].astype(np.int32) - i16_arr[1, :].astype(np.int32)) <= 1)
    assert np.all(np.abs(dec_i16[2:, :].astype(np.int32) - i16_arr[2:, :].astype(np.int32)) <= 10)

    # Mutual-exclusion & broadcast-shape validation:
    with pytest.raises(ValueError, match="Specify either 'tolerance'"):
        encode(ch4, tolerance=Tolerance.absolute(0.5), noise_sigma_map=sigma)
    with pytest.raises(ValueError, match="not broadcast-compatible"):
        encode(ch4, max_error_map=np.ones((3, 3)))

    # 4. Native NumPy-style broadcasting (`()`, `(4,)`, `(8, 8, 1)`, `np.broadcast_to`) & `Tolerance.per_axis_absolute`:
    cube = np.sin(np.arange(2 * 6 * 8 * 4, dtype=np.float32) * 0.13).reshape(2, 6, 8, 4)
    cube[0, 0, 0, :] = np.nan
    ch_errs = np.array([0.002, 0.01, 0.05, 0.20], dtype=np.float32)
    enc_bcast = encode(cube, effort="fast", nodata="nan", max_error_map=ch_errs, subchunk_shape=(1, 6, 8, 1), dither=11)
    enc_stride0 = encode(
        cube,
        effort="fast",
        nodata="nan",
        max_error_map=np.broadcast_to(ch_errs, cube.shape),
        subchunk_shape=(1, 6, 8, 1),
        dither=11,
    )
    enc_per_axis = encode(
        cube,
        effort="fast",
        nodata="nan",
        tolerance=Tolerance.per_axis_absolute(3, ch_errs),
        subchunk_shape=(1, 6, 8, 1),
        dither=11,
    )
    assert enc_bcast == enc_stride0 == enc_per_axis
    dec_bcast = decode(enc_bcast)
    assert np.all(np.isnan(dec_bcast[0, 0, 0, :]))
    valid_c = ~np.isnan(cube)
    for c in range(4):
        vc = valid_c[..., c]
        assert np.all(np.abs(dec_bcast[..., c][vc] - cube[..., c][vc]) <= ch_errs[c] + 1e-9)


def test_dither_key_inspection_and_zero_degradation_reencode() -> None:
    rng = np.random.default_rng(2026)
    # 66 elements with sc_shape=(64,) creates one 0xA6 tile + one 2-elem (<36 B) remainder tile!
    arr = rng.normal(280.0, 3.0, size=(66,)).astype(np.float32)
    enc_fast, stats_fast = encode_with_stats(
        arr,
        effort="fast",
        tolerance=Tolerance.absolute(0.05),
        dither="auto",
        subchunk_shape=(64,),
    )
    assert isinstance(stats_fast.dither_chunk_key, int)
    assert 0 <= stats_fast.dither_chunk_key < (1 << 128)

    dir_fast = lpcodec.parse_chunk_directory(enc_fast)
    sc_keys = dir_fast.subchunk_dither_keys(enc_fast)
    assert len(sc_keys) == 2
    assert isinstance(sc_keys[0], int)
    assert isinstance(sc_keys[1], int)

    dec_g1 = decode(enc_fast)
    cur = enc_fast
    for eff in ("default", "best", "fast", "best"):
        cur, st_re = lpcodec.reencode_with_stats(
            cur,
            effort=eff,
            tolerance=Tolerance.absolute(0.05),
        )
        assert st_re.dither_chunk_key == stats_fast.dither_chunk_key
        assert np.array_equal(decode(cur), dec_g1)

    # Arbitrary `subchunk_shape` re-tiling (`(64,) -> (32,)`) on a dithered `LPCodec2` chunk
    # succeeds unconditionally with ZERO bit drift!
    re_retiled, st_retiled = lpcodec.reencode_with_stats(
        enc_fast,
        effort="best",
        tolerance=Tolerance.absolute(0.05),
        subchunk_shape=(32,),
    )
    assert st_retiled.subchunk_shape == [32]
    assert np.array_equal(decode(re_retiled), dec_g1)

    # Undithered lossy stream (e.g. LPCodec-Micro gateway packets): reencode forces dither="none"
    # and allows merging sub-chunks freely with 0 incremental error!
    i_arr = rng.integers(-800, 800, size=(16, 16), dtype=np.int16)
    enc_mcu, st_mcu = encode_with_stats(
        i_arr,
        effort="fast",
        tolerance=Tolerance.absolute(7),
        dither="none",
        subchunk_shape=(4, 16),
    )
    assert st_mcu.dither_chunk_key is None
    dec_mcu = decode(enc_mcu)
    enc_gw, st_gw = lpcodec.reencode_with_stats(
        enc_mcu,
        effort="best",
        tolerance=Tolerance.absolute(7),
        subchunk_shape=(16, 16),
    )
    assert st_gw.subchunk_shape == [16, 16]
    assert np.array_equal(decode(enc_gw), dec_mcu)

    # Decode-blind reencode preserves exact decoded values even if caller passes coarser tolerance:
    enc_gw2 = lpcodec.reencode(enc_mcu, effort="best", tolerance=Tolerance.absolute(25))
    assert np.array_equal(decode(enc_gw2), dec_mcu)

    # Zero-transcode frame muxing via `mux_subchunk_frames`:
    f0 = encode(i_arr[0:1, :], effort="fast")
    f1 = encode(i_arr[1:2, :], effort="fast")
    muxed = lpcodec.mux_subchunk_frames([f0, f1])
    assert np.array_equal(decode(muxed), i_arr[0:2, :])

    # Parameter-free reencode (`tolerance=None`) on a heteroscedastic `noise_sigma_map` chunk
    # preserves exact 0xA6 quantized values (`0` additional error) without needing `noise_sigma_map`:
    sigma_map = np.where(np.arange(66) < 32, 0.02, 0.40).astype(np.float64)
    enc_het_fast = encode(arr, effort="fast", noise_sigma_map=sigma_map, subchunk_shape=(32,))
    dec_het_fast = decode(enc_het_fast)
    enc_het_best = lpcodec.reencode(enc_het_fast, effort="best")
    assert np.array_equal(decode(enc_het_best), dec_het_fast)


def test_reader_out_dtype_rounding_saturation_nodata_and_bf16_u16() -> None:
    # 1. float64 -> float16 / bfloat16 / float32 with rounding modes, overflow saturation, ±inf & NaN.
    f64 = np.array(
        [
            [0.0, -0.0, 1.0, 1.0 + 2.0**-11],  # exact half-way tie in float16
            [70000.0, -70000.0, np.inf, -np.inf],
            [np.nan, 1e-8, 3.141592653589793, -273.15],
        ],
        dtype=np.float64,
    )
    enc_f64 = encode(f64, effort="fast", nodata="nan", subchunk_shape=(2, 2))

    # Nearest-even without saturation: 70000 -> +inf, stored ±inf -> ±inf, NaN -> NaN.
    d_f16 = decode(enc_f64, out_dtype="float16")
    assert d_f16.dtype == np.float16
    assert d_f16[0, 3] == np.float16(1.0)  # tie to even (LSB 0)
    assert np.isposinf(d_f16[1, 0]) and np.isneginf(d_f16[1, 1])
    assert np.isposinf(d_f16[1, 2]) and np.isneginf(d_f16[1, 3])
    assert np.isnan(d_f16[2, 0])

    # Nearest-even WITH saturate_overflow=True: finite 70000 clamps to ±65504, stored ±inf stays ±inf!
    d_f16_sat = decode(enc_f64, out_dtype=np.float16, saturate_overflow=True)
    assert d_f16_sat[1, 0] == np.float16(65504.0)
    assert d_f16_sat[1, 1] == np.float16(-65504.0)
    assert np.isposinf(d_f16_sat[1, 2]) and np.isneginf(d_f16_sat[1, 3])

    # Truncate never promotes finite values to ±inf:
    d_f16_trunc = decode(enc_f64, out_dtype="f16", rounding="truncate")
    assert d_f16_trunc[1, 0] == np.float16(65504.0)
    assert d_f16_trunc[1, 1] == np.float16(-65504.0)

    # bfloat16_as_uint16=True returns raw 16-bit BF16 words without ml_dtypes dependency:
    bf_u16 = decode(enc_f64, out_dtype="bfloat16", bfloat16_as_uint16=True)
    assert bf_u16.dtype == np.uint16
    bf_ml = decode(enc_f64, out_dtype=ml_dtypes.bfloat16)
    assert np.array_equal(bf_u16, bf_ml.view(np.uint16))

    # Pre-allocated `out` infers `out_dtype` automatically (including `bfloat16_as_uint16=True`):
    out_u16 = np.empty(f64.shape, dtype=np.uint16)
    ret_u16 = decode(enc_f64, out=out_u16, bfloat16_as_uint16=True)
    assert ret_u16 is out_u16
    assert np.array_equal(out_u16, bf_u16)

    # 2. Stochastic rounding unbiasedness + deterministic `Rounding.stochastic(seed)` across thread counts:
    mid = np.full((32, 32), 1.0 + 0.25 * (2.0**-7), dtype=np.float32)  # 25% of 1 BF16 ULP above 1.0
    enc_mid = encode(mid, effort="fast", subchunk_shape=(8, 8))
    stoch = lpcodec.Rounding.stochastic(12345)
    assert stoch.to_dict() == {"mode": "stochastic", "seed": 12345}
    s1 = decode(enc_mid, out_dtype=ml_dtypes.bfloat16, rounding=stoch, num_threads=1)
    s4 = decode(enc_mid, out_dtype=ml_dtypes.bfloat16, rounding={"mode": "stochastic", "seed": 12345}, num_threads=4)
    assert np.array_equal(s1.view(np.uint16), s4.view(np.uint16))
    mean_val = float(s1.astype(np.float64).mean())
    assert abs(mean_val - (1.0 + 0.25 * (2.0**-7))) < 0.0015

    # 3. int16 -> float32 with nodata=-9999 and nodata_to_nan=True vs False:
    i16 = (np.arange(48, dtype=np.int16) * 10 - 100).reshape(6, 8)
    i16[1, 2] = -9999
    i16[4, 5] = -9999
    enc_i16 = encode(i16, effort="fast", nodata=-9999, subchunk_shape=(3, 4))
    as_f32_nan = decode(enc_i16, out_dtype="float32", nodata_to_nan=True)
    assert as_f32_nan.dtype == np.float32
    assert np.isnan(as_f32_nan[1, 2]) and np.isnan(as_f32_nan[4, 5])
    valid_mask = i16 != -9999
    assert np.array_equal(as_f32_nan[valid_mask], i16[valid_mask].astype(np.float32))
    as_f32_keep = decode(enc_i16, out_dtype="float32", nodata_to_nan=False)
    assert as_f32_keep[1, 2] == np.float32(-9999.0)

    # 4. int32 -> int16 / uint8 saturating integer narrowing:
    i32 = np.array([[-50000, -10, 0, 200, 40000]], dtype=np.int32)
    enc_i32 = encode(i32, effort="fast")
    assert np.array_equal(
        decode(enc_i32, out_dtype="int16"),
        np.array([[-32768, -10, 0, 200, 32767]], dtype=np.int16),
    )
    assert np.array_equal(
        decode(enc_i32, out_dtype="uint8"),
        np.array([[0, 0, 0, 200, 255]], dtype=np.uint8),
    )

    # 5. complex128 -> complex64 reader-side narrowing:
    c128 = (np.linspace(-2.0, 2.0, 24) + 1j * np.linspace(1.0, -1.0, 24)).reshape(4, 6).astype(np.complex128)
    enc_c128 = encode(c128, effort="fast")
    c64 = decode(enc_c128, out_dtype=np.complex64)
    assert c64.dtype == np.complex64 and c64.shape == (4, 6)
    assert np.allclose(c64, c128.astype(np.complex64))

    # 6. Float -> Int is explicitly rejected:
    with pytest.raises(ValueError):
        decode(enc_f64, out_dtype="int16")


def test_partial_decode_as_and_iter_subchunks_exact_parity() -> None:
    rng = np.random.default_rng(77)
    arr = rng.normal(10.0, 4.0, size=(20, 26)).astype(np.float64)
    arr[3, 4] = np.nan
    arr[15, 21] = np.nan
    enc, stats = encode_with_stats(
        arr,
        effort="default",
        tolerance=Tolerance.absolute(0.01),
        dither=lpcodec.Dither.seeded(987654321),
        nodata="nan",
        subchunk_shape=(6, 8),
    )
    assert stats.num_subchunks == 16
    directory = lpcodec.parse_chunk_directory(enc)
    expected_keys = directory.subchunk_dither_keys(enc)

    # Full chunk decode with stochastic rounding to float16:
    seed = 0xCAFE_BABE_1234_5678
    rnd_stoch = lpcodec.Rounding.stochastic(seed)
    full_f16 = decode(
        enc,
        out_dtype="float16",
        rounding=rnd_stoch,
        num_threads=4,
    )

    # Box partial decode must match full_f16[box] bit-for-bit (including NaN & stochastic PRNG!):
    box_start, box_shape = (3, 5), (13, 17)
    bplan = lpcodec.plan_box_partial_decode(directory, box_start, box_shape)
    assert bplan.total_bytes == sum(length for _off, length in bplan.tile_byte_ranges if length is not None)
    btiles = [
        enc[off:] if length is None else enc[off : off + length]
        for off, length in bplan.tile_byte_ranges
    ]
    box_f16 = lpcodec.gather_box_partial_decode(
        directory,
        bplan,
        btiles,
        out_dtype="float16",
        rounding=rnd_stoch,
        num_threads=2,
    )
    ref_box = full_f16[3:16, 5:22]
    assert np.array_equal(box_f16.view(np.uint16), ref_box.view(np.uint16))

    # Point coordinate partial decode must also match bit-for-bit:
    coords = np.array([[3, 4], [0, 0], [7, 9], [19, 25], [15, 21]], dtype=np.uint64)
    pplan = lpcodec.plan_partial_decode(directory, coords)
    assert pplan.total_bytes == sum(length for _off, length in pplan.tile_byte_ranges if length is not None)
    ptiles = [
        enc[off:] if length is None else enc[off : off + length]
        for off, length in pplan.tile_byte_ranges
    ]
    pts_f16 = lpcodec.gather_partial_decode(
        directory,
        pplan,
        ptiles,
        out_dtype="float16",
        rounding=rnd_stoch,
    )
    ref_pts = full_f16[coords[:, 0], coords[:, 1]]
    assert np.array_equal(pts_f16.view(np.uint16), ref_pts.view(np.uint16))

    # Full `iter_subchunks` reassembly + metadata + dither_key parity:
    reassembled = np.empty_like(full_f16)
    seen_keys: list[int | None] = []
    count = 0
    for sc in lpcodec.iter_subchunks(
        enc,
        out_dtype="float16",
        rounding=rnd_stoch,
        batch_tiles=3,
        num_threads=2,
    ):
        assert sc.data.dtype == np.float16
        assert sc.data.shape == sc.shape
        assert sc.slices == sc.chunk_slices == sc.array_slices
        reassembled[sc.slices] = sc.data
        seen_keys.append(sc.dither_key)
        count += 1
    assert count == 16
    assert seen_keys == expected_keys
    assert np.array_equal(reassembled.view(np.uint16), full_f16.view(np.uint16))

    # Box-clipped `iter_subchunks(enc, box=(box_start, box_shape))` reassembly parity via `sc.slices`:
    box_reassembled = np.empty_like(ref_box)
    box_count = 0
    for sc in lpcodec.iter_subchunks(
        enc,
        box=(box_start, box_shape),
        out_dtype="float16",
        rounding=rnd_stoch,
        batch_tiles=2,
        num_threads=2,
    ):
        box_reassembled[sc.slices] = sc.data
        box_count += 1
    assert box_count == len(bplan.tile_ids)
    assert np.array_equal(box_reassembled.view(np.uint16), ref_box.view(np.uint16))


def test_abs_and_rel_frame_at_index_and_packed_integers() -> None:
    # 1. Read-plus-shot-noise companding tolerances (`abs_and_rel*`):
    arr = np.concatenate([
        np.linspace(-0.2, 0.2, 64, dtype=np.float32),
        np.linspace(10.0, 2000.0, 192, dtype=np.float32),
    ]).reshape(16, 16)
    arr[0, 0] = np.nan
    for tol, abs_lim, rel_lim in [
        (Tolerance.abs_and_rel(0.02, keepbits=8), 0.02, 1.0 / ((1 << 9) + 1)),
        (Tolerance.abs_and_rel_max_error(0.02, 0.005), 0.02, 0.005),
        (Tolerance.abs_and_rel_db(0.02, 0.25), 0.02, 10.0 ** (0.25 / 10.0) - 1.0),
    ]:
        enc = encode(arr, tolerance=tol, nodata="nan", dither=123)
        got = decode(enc)
        assert np.isnan(got[0, 0])
        fin = np.isfinite(arr)
        x = arr[fin].astype(np.float64)
        y = got[fin].astype(np.float64)
        assert np.all(np.abs(y - x) <= np.maximum(abs_lim, rel_lim * np.abs(x)) + 1e-6)

    # 2. Streaming `encode_subchunk_frame_at_index` + `mux_subchunk_frames` matches chunk-global dither:
    frames = []
    src3 = np.arange(3 * 8, dtype=np.int16).reshape(3, 8) * 5
    for idx in range(3):
        frames.append(
            lpcodec.encode_subchunk_frame_at_index(
                src3[idx],
                frame_index=idx,
                tolerance=Tolerance.absolute(2),
                dither=lpcodec.Dither.seeded(999),
            )
        )
    muxed = lpcodec.mux_subchunk_frames(frames)
    dec_mux = decode(muxed)
    assert dec_mux.shape == (3, 8)
    assert np.all(np.abs(dec_mux.astype(np.int32) - src3.astype(np.int32)) <= 2)

    # 3. Arbitrary `1..=64`-bit LSB-packed integers (`int4` & `uint12`):
    packed_i4 = bytes([0x10, 0x32, 0xFE, 0xDC])  # [0, 1, 2, 3, -2, -1, -4, -3]
    enc_i4 = lpcodec.encode_packed(packed_i4, bit_width=4, signed=True, shape=(2, 4))
    dec_i4 = lpcodec.decode_packed(enc_i4)
    assert dec_i4.bit_width == 4 and dec_i4.signed and not dec_i4.is_float
    assert dec_i4.shape == (2, 4)
    assert dec_i4.packed_bytes == packed_i4
    arr_i4 = dec_i4.to_numpy()
    assert arr_i4.dtype == np.int8 and arr_i4.shape == (2, 4)
    assert np.array_equal(arr_i4.ravel(), np.array([0, 1, 2, 3, -2, -1, -4, -3], dtype=np.int8))


def test_adversarial_option_data_combinations_core() -> None:
    import lpcodec
    from lpcodec import Dither, Tolerance, ValidRange

    # 1. `encode_packed` rejects float tolerances, accepts signed negative `nodata_bits=-8` / `categorical_bits=[-7]`,
    #    raises `ValueError` (never `OverflowError`) on out-of-range bit words, and `lpcodec.reencode` works on `int6`!
    arr_i6 = np.array([[-32, -7, 0, 15], [31, -1, 0, 12]], dtype=np.int8)
    with pytest.raises(ValueError):
        lpcodec.encode_packed(arr_i6, bit_width=6, signed=True, tolerance=Tolerance.relative_keepbits(2))
    with pytest.raises(ValueError):
        lpcodec.encode_packed(arr_i6, bit_width=6, signed=True, nodata_bits=10**30)
    with pytest.raises(ValueError):
        lpcodec.encode_packed(arr_i6, bit_width=6, signed=False, nodata_bits=-1)

    enc_i6 = lpcodec.encode_packed(
        arr_i6,
        bit_width=6,
        signed=True,
        tolerance=Tolerance.absolute(2),
        dither=Dither.seeded(555),
        nodata_bits=-32,
        categorical_bits=[-7],
        preserve_zero_in_lossy=True,
        subchunk_shape=(1, 4),
    )
    re_i6 = lpcodec.reencode(enc_i6, effort="best", subchunk_shape=(2, 4))
    got_i6 = lpcodec.decode_packed(re_i6).to_numpy()
    assert np.array_equal(got_i6, lpcodec.decode_packed(enc_i6).to_numpy())
    assert got_i6[0, 0] == -32 and got_i6[0, 1] == -7
    assert got_i6[0, 2] == 0 and got_i6[1, 2] == 0

    # 2. Empty streaming frame raises `ValueError` (never panics!), and dithered non-zero streaming frame
    #    envelope blocks standalone decode and out-of-order muxing:
    with pytest.raises(ValueError):
        lpcodec.encode_subchunk_frame_at_index(np.zeros((0, 4), dtype=np.int16), frame_index=0)
    f0 = lpcodec.encode_subchunk_frame_at_index(
        np.ones((8,), dtype=np.float32),
        frame_index=0,
        tolerance=Tolerance.relative_keepbits(2),
        dither=Dither.seeded_with_relative(99),
    )
    f1 = lpcodec.encode_subchunk_frame_at_index(
        np.ones((8,), dtype=np.float32),
        frame_index=1,
        tolerance=Tolerance.relative_keepbits(2),
        dither=Dither.seeded_with_relative(99),
    )
    with pytest.raises(ValueError):
        lpcodec.decode(f1)
    with pytest.raises(ValueError):
        lpcodec.mux_subchunk_frames([f1, f0])
    mux_ok = lpcodec.decode(lpcodec.mux_subchunk_frames([f0, f1]))
    assert np.all(np.abs(mux_ok.astype(np.float64) - 1.0) <= (1.0 / 9.0) + 1e-12)

    # 3. `complex64` rejects finite `nodata` (`0+0j`, `1+2j`) and `categorical_values`, while allowing `nodata="nan"` / `nan+nanj`:
    c_arr = np.array([0.0 + 5.0j, 3.0 + 0.0j, np.nan + 1j * np.nan], dtype=np.complex64)
    with pytest.raises(ValueError, match="nodata"):
        lpcodec.encode(c_arr, nodata=0.0 + 0.0j)
    with pytest.raises(ValueError, match="nodata"):
        lpcodec.encode(c_arr, nodata=1.0 + 2.0j)
    with pytest.raises(ValueError, match="categorical"):
        lpcodec.encode(c_arr, categorical_values=[1.0])
    c_dec = lpcodec.decode(
        lpcodec.encode(c_arr, nodata=complex(np.nan, np.nan), tolerance=Tolerance.absolute(0.05)),
        as_complex=True,
    )
    assert abs(c_dec[0] - (0.0 + 5.0j)) <= 0.08
    assert abs(c_dec[1] - (3.0 + 0.0j)) <= 0.08
    assert np.isnan(c_dec[2].real) and np.isnan(c_dec[2].imag)

    # 4. Float `preserve_zero_in_lossy=True` preserves `-0.0` vs `+0.0`, `ValidRange.bounds(float(2**63), None)`
    #    rejects `int64` `2**63 - 1`, and `Lossless + NonNegative` rejects `[-0.0]`:
    z4 = np.array([0.0, -0.0, 0.0, -0.0], dtype=np.float32)
    z4_dec = lpcodec.decode(
        lpcodec.encode(z4, tolerance=Tolerance.absolute(0.5), dither=Dither.seeded(7), preserve_zero_in_lossy=True)
    )
    assert np.array_equal(z4_dec.view(np.uint32), z4.view(np.uint32))

    with pytest.raises(ValueError):
        lpcodec.encode(np.array([np.iinfo(np.int64).max], dtype=np.int64), valid_range=ValidRange.bounds(float(1 << 63), None))
    with pytest.raises(ValueError):
        lpcodec.encode(np.array([-0.0], dtype=np.float32), valid_range=ValidRange.non_negative())

    # 5. Fast Rust packed integer packing/unpacking (`encode_packed_with_stats`, `nodata`, `categorical_values`),
    #    NumPy `ndarray` + `bit_width` and `complex64` streaming frames, and low-level `lossless_unsigned_zero` tri-state:
    arr_u12 = np.array([[0, 42, 4095], [17, 1024, 4095]], dtype=np.uint16)
    enc_u12, st_u12 = lpcodec.encode_packed_with_stats(
        arr_u12,
        bit_width=12,
        signed=False,
        nodata=4095,
        categorical_values=[42],
    )
    assert st_u12.num_subchunks == 1
    assert np.array_equal(lpcodec.decode_packed(enc_u12).to_numpy(), arr_u12)

    sf_u12_0 = lpcodec.encode_subchunk_frame_at_index(arr_u12[0], frame_index=0, bit_width=12, signed=False, nodata=4095)
    sf_u12_1 = lpcodec.encode_subchunk_frame_at_index(arr_u12[1], frame_index=1, bit_width=12, signed=False, nodata=4095)
    mux_u12 = lpcodec.mux_subchunk_frames((sf_u12_0, sf_u12_1))
    assert np.array_equal(lpcodec.decode_packed(mux_u12).to_numpy(), arr_u12)

    cf0 = lpcodec.encode_subchunk_frame_at_index(np.array([1.0 + 2.0j, 3.0 - 4.0j], dtype=np.complex64), frame_index=0)
    cf1 = lpcodec.encode_subchunk_frame_at_index(np.array([5.0 + 6.0j, 7.0 - 8.0j], dtype=np.complex64), frame_index=1)
    cf_mux = lpcodec.decode(lpcodec.mux_subchunk_frames([cf0, cf1]), as_complex=True)
    assert cf_mux.shape == (2, 2) and np.array_equal(
        cf_mux, np.array([[1.0 + 2.0j, 3.0 - 4.0j], [5.0 + 6.0j, 7.0 - 8.0j]], dtype=np.complex64)
    )

    nz_raw = np.array([-0.0, 3.5], dtype="<f4").tobytes()
    luz_enc, _ = lpcodec._lpcodec.encode_bytes(nz_raw, "float32", [2], tolerance_mode="lossless_unsigned_zero")
    _, _, luz_dec = lpcodec._lpcodec.decode_bytes(luz_enc)
    assert np.frombuffer(luz_dec, dtype="<u4")[0] == 0
    with pytest.raises(ValueError):
        lpcodec._lpcodec.encode_bytes(
            nz_raw, "float32", [2], tolerance_mode="lossless_unsigned_zero", preserve_signed_zero=True
        )


def test_fork_safe_auto_dither_and_stochastic_rounding_warm_parent(tmp_path) -> None:
    """Layer 1 fork-safety: warm parent initializes all dither/stochastic paths and Zarr view before os.fork()."""
    import os
    import subprocess
    import sys

    if not hasattr(os, "fork"):
        pytest.skip("os.fork() is unavailable on this platform")

    import zarr

    # Create the Zarr store outside the fork-testing subprocess so the child process can clean up
    # Zarr's background I/O thread before calling `os.fork()` (zero multi-threaded fork warnings).
    halfway_f32 = np.full((256,), np.float32(1.0 + 2.0**-11), dtype=np.float32)
    store_path = tmp_path / "fork_stoch.zarr"
    zarr_arr = zarr.create_array(
        store=str(store_path),
        shape=halfway_f32.shape,
        chunks=halfway_f32.shape,
        dtype="float32",
        serializer=lpcodec.LpcodecCodec(),
        compressors=None,
    )
    zarr_arr[:] = halfway_f32

    script = f"""
import json, os, threading, traceback
import numpy as np
import zarr
import zarr.core.sync as zcs
import lpcodec

const_f32 = np.full((64,), 2.5, dtype=np.float32)
halfway_f32 = np.full((256,), np.float32(1.0 + 2.0**-11), dtype=np.float32)
enc_halfway = lpcodec.encode(halfway_f32)

# Warm parent paths before forking:
_, st_warm_abs = lpcodec.encode_with_stats(const_f32, tolerance=lpcodec.Tolerance.absolute(0.05), dither="auto")
_, st_warm_rel = lpcodec.encode_with_stats(
    const_f32, tolerance=lpcodec.Tolerance.relative_keepbits(8), dither="auto_with_relative"
)
assert st_warm_abs.dither_chunk_key is not None
assert st_warm_rel.dither_chunk_key is not None
_ = lpcodec.decode(enc_halfway, out_dtype=np.float16, rounding="stochastic")

# Construct an unseeded stochastic `zarr_view` in the parent BEFORE fork (PyTorch DataLoader pattern),
# then shut down Zarr's async I/O thread and asyncio default executor so the process is strictly
# single-threaded at `os.fork()`.
zarr_arr = zarr.open_array(store={str(store_path)!r}, mode="r")
view = lpcodec.zarr_view(zarr_arr, out_dtype=np.float16, rounding="stochastic")
assert view._rounding_seed is None
zcs.sync(zcs._get_loop().shutdown_default_executor())
zcs.cleanup_resources()
assert threading.active_count() == 1, f"expected single thread before fork, got {{threading.enumerate()}}"

n_workers = 4
n_chunks = 8
pipes = [os.pipe() for _ in range(n_workers)]
pids = []
for w in range(n_workers):
    r_fd, w_fd = pipes[w]
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        try:
            abs_keys = []
            rel_keys = []
            first_errs = []
            for c in range(n_chunks):
                enc_a, st_a = lpcodec.encode_with_stats(
                    const_f32, tolerance=lpcodec.Tolerance.absolute(0.05), dither="auto"
                )
                _, st_r = lpcodec.encode_with_stats(
                    const_f32, tolerance=lpcodec.Tolerance.relative_keepbits(8), dither="auto_with_relative"
                )
                assert st_a.dither_chunk_key is not None
                assert st_r.dither_chunk_key is not None
                abs_keys.append(st_a.dither_chunk_key)
                rel_keys.append(st_r.dither_chunk_key)
                if c == 0:
                    first_errs = (lpcodec.decode(enc_a) - const_f32).astype(np.float64).tolist()
            dec_stoch = lpcodec.decode(enc_halfway, out_dtype=np.float16, rounding="stochastic").view(np.uint16).tolist()
            view_stoch = view[:].view(np.uint16).tolist()
            payload = json.dumps(
                {{
                    "abs_keys": abs_keys,
                    "rel_keys": rel_keys,
                    "first_errs": first_errs,
                    "dec_stoch": dec_stoch,
                    "view_stoch": view_stoch,
                }}
            ).encode("utf-8")
            with os.fdopen(w_fd, "wb") as wf:
                wf.write(payload)
            os._exit(0)
        except BaseException:
            traceback.print_exc()
            os._exit(1)
    else:
        os.close(w_fd)
        pids.append(pid)

results = []
for w, pid in enumerate(pids):
    r_fd, _ = pipes[w]
    with os.fdopen(r_fd, "rb") as rf:
        raw = rf.read()
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"worker {{w}} failed with status {{status}}"
    results.append(json.loads(raw.decode("utf-8")))

all_abs_keys = [k for r in results for k in r["abs_keys"]]
all_rel_keys = [k for r in results for k in r["rel_keys"]]
assert len(set(all_abs_keys)) == n_workers * n_chunks, "duplicate auto dither keys across forked workers!"
assert len(set(all_rel_keys)) == n_workers * n_chunks, "duplicate auto_with_relative keys across forked workers!"

err_vecs = [np.array(r["first_errs"], dtype=np.float64) for r in results]
for i in range(n_workers):
    for j in range(i + 1, n_workers):
        assert not np.array_equal(err_vecs[i], err_vecs[j])
        corr = float(np.corrcoef(err_vecs[i], err_vecs[j])[0, 1])
        assert abs(corr) < 0.6, f"suspicious cross-worker error correlation {{corr:.3f}}"

dec_outputs = {{tuple(r["dec_stoch"]) for r in results}}
view_outputs = {{tuple(r["view_stoch"]) for r in results}}
assert len(dec_outputs) == n_workers, "duplicate unseeded stochastic decode outputs across forked workers!"
assert len(view_outputs) == n_workers, "duplicate unseeded zarr_view stochastic outputs across forked workers!"
"""
    proc = subprocess.run([sys.executable, "-W", "error", "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"warm-fork subprocess failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_fork_safe_auto_dither_and_stochastic_rounding_cold_import() -> None:
    """Layer 2 fork-safety: cold lpcodec import (never called before fork) still produces distinct keys across workers."""
    import os
    import subprocess
    import sys

    if not hasattr(os, "fork"):
        pytest.skip("os.fork() is unavailable on this platform")

    script = r"""
import json, os, traceback
import numpy as np
import lpcodec

# Prepare inputs without ever calling `lpcodec.encode` or `lpcodec.decode` in the parent.
# Construct an unencoded `halfway` array; each child encodes+decodes on its very first call.
const_f32 = np.full((64,), 2.5, dtype=np.float32)
halfway_f32 = np.full((256,), np.float32(1.0 + 2.0**-11), dtype=np.float32)

n_workers = 4
pipes = [os.pipe() for _ in range(n_workers)]
pids = []
for w in range(n_workers):
    r_fd, w_fd = pipes[w]
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        try:
            _, st = lpcodec.encode_with_stats(
                const_f32, tolerance=lpcodec.Tolerance.absolute(0.05), dither="auto"
            )
            enc_h = lpcodec.encode(halfway_f32)
            dec_h = lpcodec.decode(enc_h, out_dtype=np.float16, rounding="stochastic").view(np.uint16).tolist()
            with os.fdopen(w_fd, "wb") as wf:
                wf.write(json.dumps({"key": st.dither_chunk_key, "dec": dec_h}).encode("utf-8"))
            os._exit(0)
        except BaseException:
            traceback.print_exc()
            os._exit(1)
    else:
        os.close(w_fd)
        pids.append(pid)

keys = []
decs = []
for w, pid in enumerate(pids):
    r_fd, _ = pipes[w]
    with os.fdopen(r_fd, "rb") as rf:
        data = json.loads(rf.read().decode("utf-8"))
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
    keys.append(data["key"])
    decs.append(tuple(data["dec"]))

assert len(set(keys)) == n_workers, f"duplicate cold-fork dither keys: {keys}"
assert len(set(decs)) == n_workers, "duplicate cold-fork stochastic decode outputs!"
"""
    proc = subprocess.run([sys.executable, "-W", "error", "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"cold-fork subprocess failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"



