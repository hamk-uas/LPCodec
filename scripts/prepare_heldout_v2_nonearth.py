#!/usr/bin/env python3
"""Fetch and materialize the 15-array unseen non-Earth holdout supplement (lpcodec_heldout_v2 Part B).

Strict post-freeze protocol (docs/experiments/heldout_v2_protocol.md Section 3):
- Every dataset is completely disjoint in instrument/cohort/simulation code from the 77-array dev corpus.
- Deterministic central crop <= 32 MB for oversized files; first qualifying sample, zero cherry-picking.
- Uses unmodified scripts/noise_estimation.py and scripts/volume_weights.py.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import sys
import urllib.request
import zipfile
from pathlib import Path

import astropy.io.fits as fits
import h5py
import mrcfile
import nibabel as nib
import numpy as np
import soundfile as sf
import tifffile

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import noise_estimation as ne  # noqa: E402
import volume_weights as vw  # noqa: E402

OUT_DIR = REPO_ROOT / "tmp" / "heldout_v2" / "non_earth"
RAW_DIR = OUT_DIR / "raw"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

STRATUM_MAP = {s["id"]: s for s in vw.VOLUME_STRATA}


def fetch_bytes(url: str, cache_name: str, byte_range: tuple[int, int] | None = None) -> bytes:
    cpath = RAW_DIR / cache_name
    if cpath.is_file() and cpath.stat().st_size > 0:
        return cpath.read_bytes()
    headers = {"User-Agent": "LPCodec-HoldoutV2/2.0"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    cpath.write_bytes(data)
    return data


def central_crop(arr: np.ndarray, max_bytes: int = 32 * 1000 * 1000) -> np.ndarray:
    if arr.nbytes <= max_bytes:
        return np.ascontiguousarray(arr)
    shape = list(arr.shape)
    item = arr.dtype.itemsize
    # Trim outermost axis first if slices fit cleanly, else trim proportionally across axes > 4
    while math.prod(shape) * item > max_bytes:
        # Pick largest axis > 1 (prefer axis 0 when slices are 2D/3D slabs, else largest axis)
        ax = int(np.argmax(shape))
        if shape[0] > 8 and math.prod(shape[1:]) * item <= max_bytes // 4:
            ax = 0
        shape[ax] = max(1, int(shape[ax] * 0.85))
    slices = tuple(slice((orig - s) // 2, (orig - s) // 2 + s) for orig, s in zip(arr.shape, shape))
    return np.ascontiguousarray(arr[slices])


def save_dataset(
    entries: list[dict],
    *,
    name: str,
    domain: str,
    stratum_id: str,
    arr: np.ndarray,
    axes: list[str],
    nodata,
    source_name: str,
    source_url: str,
    license_or_origin: str,
    description: str,
    discrete_exact: bool = False,
    companion_sigma: tuple[np.ndarray, str, str] | None = None,
) -> None:
    le_dt = arr.dtype.newbyteorder("<") if arr.dtype.itemsize > 1 else arr.dtype
    arr_le = np.ascontiguousarray(arr, dtype=le_dt)
    npy_rel = f"{name}.npy"
    npy_path = OUT_DIR / npy_rel
    np.save(npy_path, arr_le, allow_pickle=False)

    if discrete_exact:
        se = {
            "kind": "exact_discrete",
            "error_model": "exact",
            "method": "Categorical human cortical brain parcellation IDs; kept strictly lossless at noise tiers.",
            "sigma_scalar": 0.0,
            "innovation_sigma": 0.0,
            "vq_crossover_max_error": 0.0,
            "vq_crossover_sigma_mult": 0.0,
            "units_note": "discrete parcellation label ID",
        }
    elif companion_sigma is not None:
        sig_arr, method, units_note = companion_sigma
        se = ne.build_companion_standard_error(
            OUT_DIR,
            name=name,
            data_arr=arr_le,
            nodata=nodata,
            sigma_arr=sig_arr,
            method=method,
            units_note=units_note,
        )
        se = ne.attach_vq_crossover_threshold(se, name=name, arr=arr_le, nodata=nodata)
    else:
        se = ne.estimate_standard_error_good_practice(
            OUT_DIR, name=name, arr=arr_le, axes=axes, nodata=nodata
        )

    st = STRATUM_MAP[stratum_id]
    entries.append(
        {
            "name": name,
            "file": npy_rel,
            "domain": domain,
            "dtype": str(arr_le.dtype.name),
            "shape": [int(s) for s in arr_le.shape],
            "axes": axes,
            "nbytes": int(arr_le.nbytes),
            "nodata": nodata,
            "source_name": source_name,
            "source_url": source_url,
            "license_or_origin": license_or_origin,
            "description": description,
            "data_sha256": ne._array_data_sha256(arr_le),
            "npy_sha256": ne._file_sha256(npy_path),
            "standard_error": se,
            "global_volume": {
                "stratum_id": stratum_id,
                "stratum_label": st["label"],
                "stratum_global_share": st["global_share"],
            },
        }
    )
    print(
        f"  [OK] {name:30s} {str(arr_le.shape):22s} {str(arr_le.dtype):10s} "
        f"{arr_le.nbytes/1e6:6.2f} MB | kind={se['kind']} sigma={se.get('sigma_scalar')}",
        flush=True,
    )


def main() -> None:
    entries: list[dict] = []

    # 1. Clinical Philips 3D CT (int16 Hounsfield units)
    print("1/15 Fetching holdout_ct_philips_3d...", flush=True)
    url = "https://raw.githubusercontent.com/niivue/niivue-demo-images/main/CT_Philips.nii.gz"
    b = fetch_bytes(url, "CT_Philips.nii.gz")
    img = nib.Nifti1Image.from_bytes(gzip.decompress(b))
    ct = np.asarray(img.dataobj)
    if ct.dtype.kind == "f":
        ct = np.rint(ct).astype(np.int16)
    else:
        ct = ct.astype(np.int16)
    ct = np.moveaxis(ct, -1, 0)  # [z, y, x]
    ct_crop = central_crop(ct)
    nodata_ct = int(ct_crop.min()) if int((ct_crop == ct_crop.min()).sum()) > 0.05 * ct_crop.size and ct_crop.min() <= -1000 else None
    save_dataset(
        entries,
        name="holdout_ct_philips_3d",
        domain="medical",
        stratum_id="medical_radiology_tomography",
        arr=ct_crop,
        axes=["z", "y", "x"],
        nodata=nodata_ct,
        source_name="Philips Clinical Thoracic/Cranial 3D CT (NiiVue Open Demo Corpus)",
        source_url=url,
        license_or_origin="BSD-2-Clause / Public Clinical Demo NIfTI",
        description="Unseen 3D clinical Philips CT volume in Hounsfield units.",
    )

    # 2. Pediatric 4D fMRI BOLD (OpenNeuro ds000228 sub-pixar001)
    print("2/15 Fetching holdout_fmri_pixar_4d...", flush=True)
    url = "https://s3.amazonaws.com/openneuro.org/ds000228/sub-pixar001/func/sub-pixar001_task-pixar_bold.nii.gz"
    b = fetch_bytes(url, "sub-pixar001_task-pixar_bold.nii.gz")
    img = nib.Nifti1Image.from_bytes(gzip.decompress(b))
    bold = np.asarray(img.dataobj)
    bold = np.moveaxis(bold, -1, 0)  # [t, x, y, z] -> transpose spatial to [t, z, y, x]
    bold = np.transpose(bold, (0, 3, 2, 1))
    if bold.dtype.kind == "f" and np.all(np.isfinite(bold)) and np.all(bold == np.floor(bold)):
        bold = bold.astype(np.int16)
    bold_crop = central_crop(bold)
    save_dataset(
        entries,
        name="holdout_fmri_pixar_4d",
        domain="medical",
        stratum_id="medical_radiology_tomography",
        arr=bold_crop,
        axes=["time", "z", "y", "x"],
        nodata=None,
        source_name="OpenNeuro ds000228 Pediatric Movie-Viewing 4D BOLD fMRI (`sub-pixar001`)",
        source_url=url,
        license_or_origin="CC0 1.0 Public Domain (OpenNeuro ds000228, Richardson et al. 2018)",
        description="Unseen 4D Siemens 3T Trio pediatric functional brain MRI time series.",
    )

    # 3. 3D Human Cortical Parcellation Segmentation (Schaefer 2018 400-parcel 17-network MNI152 1mm)
    print("3/15 Fetching holdout_brain_schaefer400_3d...", flush=True)
    url = "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/MNI/Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.nii.gz"
    b = fetch_bytes(url, "Schaefer2018_400Parcels_1mm.nii.gz")
    img = nib.Nifti1Image.from_bytes(gzip.decompress(b))
    seg = np.rint(np.asarray(img.dataobj)).astype(np.uint16)
    seg = np.transpose(seg, (2, 1, 0))
    seg_crop = central_crop(seg)
    save_dataset(
        entries,
        name="holdout_brain_schaefer400_3d",
        domain="medical",
        stratum_id="medical_radiology_tomography",
        arr=seg_crop,
        axes=["z", "y", "x"],
        nodata=None,
        source_name="Schaefer et al. (2018) 400-Parcel 17-Network Human Cortical Atlas (1mm MNI152)",
        source_url=url,
        license_or_origin="MIT / Open Neuroimaging Atlas (CBIG, Schaefer et al. Cereb. Cortex 2018)",
        description="Unseen 3D human cortical 400-region parcellation label volume (`uint16`, 0..400).",
        discrete_exact=True,
    )

    # 4. Allen Telescope Array 3C 286 Polarimetric Radio Interferometer Visibilities (complex64 + WEIGHT)
    print("4/15 Fetching holdout_ata_3c286_vis_4d...", flush=True)
    url = "https://zenodo.org/api/records/4272018/files/3c286_4820.uvfits/content"
    b = fetch_bytes(url, "3c286_4820.uvfits")
    with fits.open(io.BytesIO(b)) as hdul:
        raw_d = np.asarray(hdul[0].data.data, dtype=np.float32)  # (N_blt, ..., nfreq, npol, 3=[Re, Im, Wt])
        sq = raw_d.squeeze()
        if sq.ndim == 3:
            # [blt, freq, 3] or [blt, pol, 3]
            sq = sq[:, None, :, :]
        elif sq.ndim == 4:
            pass
        else:
            sq = sq.reshape(sq.shape[0], -1, sq.shape[-2], sq.shape[-1])
        # Crop along baseline-time axis 0 so complex64 stays <= 32 MB
        max_blt = min(sq.shape[0], (32 * 1000 * 1000) // (math.prod(sq.shape[1:-1]) * 8))
        i0 = (sq.shape[0] - max_blt) // 2
        sub = sq[i0 : i0 + max_blt]
        re = sub[..., 0]
        im = sub[..., 1]
        wt = sub[..., 2]
        vis = np.empty(re.shape, dtype=np.complex64)
        vis.real = np.where(wt > 0, re, np.nan)
        vis.imag = np.where(wt > 0, im, np.nan)
        # Check if UVFITS WEIGHT is calibrated 1/sigma^2 by comparing against spectral 2nd-diff MAD
        pos_w = wt[wt > 0]
        # Empirical spectral 2nd-diff MAD along frequency axis (-2)
        if vis.shape[-2] >= 4:
            d2r = np.abs(vis[..., 2:, :].real - 2.0 * vis[..., 1:-1, :].real + vis[..., :-2, :].real)
            d2i = np.abs(vis[..., 2:, :].imag - 2.0 * vis[..., 1:-1, :].imag + vis[..., :-2, :].imag)
            fin = np.isfinite(d2r) & np.isfinite(d2i)
            emp_sig = 0.5 * (float(np.median(d2r[fin])) + float(np.median(d2i[fin]))) / (math.sqrt(6.0) * ne.PHI_INV_75)
        else:
            emp_sig = 0.0
        wt_sig_med = float(1.0 / math.sqrt(2.0 * float(np.median(pos_w)))) if pos_w.size else 0.0
        if emp_sig > 0 and 0.1 * emp_sig <= wt_sig_med <= 10.0 * emp_sig:
            sig_vis = np.where(wt > 0, 1.0 / np.sqrt(np.maximum(2.0 * wt, 1e-30)), np.nan).astype(np.float32)
            comp_ata = (sig_vis, "Archive UVFITS visibility `1 / sqrt(2 * WEIGHT)` per Re/Im component.", "Jy per Re/Im component")
        else:
            # Rescale relative `1/sqrt(WEIGHT)` spatial/channel pattern to empirical thermal-noise scale
            rel_s = np.where(wt > 0, np.sqrt(float(np.median(pos_w)) / np.maximum(wt, 1e-30)), np.nan)
            sig_vis = (rel_s * emp_sig).astype(np.float32)
            comp_ata = (
                sig_vis,
                "UVFITS `1/sqrt(WEIGHT)` relative visibility weights anchored to spectral 2nd-difference radiometer MAD.",
                "visibility amplitude units per Re/Im component",
            )
    save_dataset(
        entries,
        name="holdout_ata_3c286_vis_4d",
        domain="astrophysics",
        stratum_id="radio_interferometry",
        arr=vis,
        axes=["baseline_time", "if_band", "freq", "pol"][: vis.ndim],
        nodata="NaN",
        source_name="Allen Telescope Array 4.82 GHz Polarimetric Visibilities of Quasar 3C 286 (Zenodo 4272018)",
        source_url=url,
        license_or_origin="CC-BY-4.0 (HCRO / Allen Telescope Array, Zenodo 4272018)",
        description="Unseen complex64 polarimetric radio-interferometer visibilities with flagged channels masked as NaN.",
        companion_sigma=comp_ata,
    )

    # 5. FCRAO L1448 13CO Spectral-Line Radio Cube (float32 3D with NaN sky border)
    print("5/15 Fetching holdout_fcrao_l1448_co_3d...", flush=True)
    url = "https://www.astropy.org/astropy-data/l1448/l1448_13co.fits"
    b = fetch_bytes(url, "l1448_13co.fits")
    with fits.open(io.BytesIO(b)) as hdul:
        co = np.asarray(hdul[0].data, dtype=np.float32)
    save_dataset(
        entries,
        name="holdout_fcrao_l1448_co_3d",
        domain="astrophysics",
        stratum_id="radio_interferometry",
        arr=central_crop(co),
        axes=["velocity", "dec", "ra"],
        nodata="NaN",
        source_name="FCRAO COMPLETE Survey L1448 13CO (J=1-0) Spectral-Line Radio Cube",
        source_url=url,
        license_or_origin="Open Astronomical Survey Archive (COMPLETE / Astropy Data)",
        description="Unseen 3D millimeter radio-astronomy position-position-velocity brightness-temperature cube (`float32`).",
    )

    # 6. DOE SDRBench QMCPACK 4D Quantum Monte Carlo Wavefunctions (float32)
    print("6/15 Fetching holdout_qmcpack_orbital_4d...", flush=True)
    url = "https://huggingface.co/datasets/sdrbench/qmcpack/resolve/main/115x69x69x288/einspline_115_69_69_288.f32"
    slab_elems = 69 * 69 * 288
    off = 55 * slab_elems * 4
    ln = 5 * slab_elems * 4
    b = fetch_bytes(url, "qmcpack_x55_60.f32", byte_range=(off, off + ln - 1))
    qmc = np.frombuffer(b, dtype="<f4").reshape(5, 69, 69, 288).copy()
    save_dataset(
        entries,
        name="holdout_qmcpack_orbital_4d",
        domain="simulation",
        stratum_id="hpc_pde_simulations",
        arr=qmc,
        axes=["x", "y", "z", "orbital"],
        nodata=None,
        source_name="DOE SDRBench QMCPACK 3D B-Spline Electronic Wavefunctions (`einspline_115_69_69_288`)",
        source_url=url,
        license_or_origin="SDRBench Open Scientific Benchmark (ANL / ORNL)",
        description="Unseen 4D quantum Monte Carlo electronic orbital B-spline coefficients (`[5, 69, 69, 288]`, `float32`).",
    )

    # 7. DOE SDRBench Sandia S3D Turbulent Premixed Flame DNS (float64)
    print("7/15 Fetching holdout_s3d_combustion_3d...", flush=True)
    url = "https://huggingface.co/datasets/sdrbench/s3d/resolve/main/s3d/stat_planar.1.1000E-03.field.d64"
    # Field 6 = Normalized Temperature in [11, 500, 500, 500]; central 16 z-slices [242:258] = 32.0 MB
    field6_base = 6 * 500 * 500 * 500 * 8
    off = field6_base + 242 * 500 * 500 * 8
    ln = 16 * 500 * 500 * 8
    b = fetch_bytes(url, "s3d_temp_z242_258.d64", byte_range=(off, off + ln - 1))
    s3d = np.frombuffer(b, dtype="<f8").reshape(16, 500, 500).copy()
    save_dataset(
        entries,
        name="holdout_s3d_combustion_3d",
        domain="simulation",
        stratum_id="hpc_pde_simulations",
        arr=s3d,
        axes=["z", "y", "x"],
        nodata=None,
        source_name="DOE SDRBench Sandia S3D Turbulent Premixed Flame DNS (`Normalized Temperature`, `float64`)",
        source_url=url,
        license_or_origin="SDRBench Open Scientific Benchmark (Sandia National Laboratories)",
        description="Unseen 3D double-precision reacting-flow DNS temperature slab (`[16, 500, 500]`, `float64`).",
    )

    # 8. wwPDB EMDB EMD-11638 1.22 A Human Apoferritin Cryo-EM + Gold-Standard Half-Maps
    print("8/15 Fetching holdout_emdb_apoferritin_3d + half-maps...", flush=True)
    url_map = "https://files.wwpdb.org/pub/emdb/structures/EMD-11638/map/emd_11638.map.gz"
    url_hm1 = "https://files.wwpdb.org/pub/emdb/structures/EMD-11638/other/emd_11638_half_map_1.map.gz"
    url_hm2 = "https://files.wwpdb.org/pub/emdb/structures/EMD-11638/other/emd_11638_half_map_2.map.gz"
    for u, cn in [(url_map, "emd_11638.map.gz"), (url_hm1, "emd_11638_hm1.map.gz"), (url_hm2, "emd_11638_hm2.map.gz")]:
        fetch_bytes(u, cn)
    with mrcfile.open(RAW_DIR / "emd_11638.map.gz", permissive=True) as m0, \
         mrcfile.open(RAW_DIR / "emd_11638_hm1.map.gz", permissive=True) as m1, \
         mrcfile.open(RAW_DIR / "emd_11638_hm2.map.gz", permissive=True) as m2:
        full_map = np.asarray(m0.data, dtype=np.float32)
        hm1 = np.asarray(m1.data, dtype=np.float32)
        hm2 = np.asarray(m2.data, dtype=np.float32)
    # Central 192^3 crop (28.31 MB <= 32 MB)
    c0 = [(s - 192) // 2 for s in full_map.shape]
    sl = tuple(slice(i, i + 192) for i in c0)
    apof = np.ascontiguousarray(full_map[sl])
    diff_half = 0.5 * (hm1[sl].astype(np.float64) - hm2[sl].astype(np.float64))
    # Local 8x8x8 block RMS of (hm1 - hm2)/2 -> smooth broadcast/upsampled or block-constant 3D standard-error map
    blk = diff_half.reshape(24, 8, 24, 8, 24, 8)
    blk_sig = np.sqrt(np.mean(blk ** 2, axis=(1, 3, 5))).astype(np.float32)
    apof_sig = np.repeat(np.repeat(np.repeat(blk_sig, 8, axis=0), 8, axis=1), 8, axis=2)
    save_dataset(
        entries,
        name="holdout_emdb_apoferritin_3d",
        domain="microscopy",
        stratum_id="bioimaging_em_xfel",
        arr=apof,
        axes=["z", "y", "x"],
        nodata=None,
        source_name="wwPDB EMDB EMD-11638 Atomic-Resolution (1.22 Å) Human Apoferritin Cryo-EM Reconstruction",
        source_url=url_map,
        license_or_origin="CC0 1.0 Public Domain (EMDB EMD-11638, Yip et al. Nature 2020)",
        description="Unseen 3D atomic-resolution cryo-EM electrostatic potential map (`[192, 192, 192]`, `float32`) paired with gold-standard half-map noise.",
        companion_sigma=(
            apof_sig,
            "Gold-standard independent half-map local 8x8x8 RMS `sqrt(mean(((hm1 - hm2)/2)^2))`.",
            "cryo-EM Coulomb potential map units",
        ),
    )

    # 9. EPFL CVLab Mouse CA1 Hippocampus 3D FIB-SEM (uint8)
    print("9/15 Fetching holdout_epfl_hippocampus_em_3d...", flush=True)
    url = "https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/%20ElectronMicroscopy_Hippocampus/training.tif"
    b = fetch_bytes(url, "epfl_hippocampus_training.tif")
    em = tifffile.imread(io.BytesIO(b))
    i0 = (em.shape[0] - 40) // 2
    em_crop = np.ascontiguousarray(em[i0 : i0 + 40], dtype=np.uint8)
    save_dataset(
        entries,
        name="holdout_epfl_hippocampus_em_3d",
        domain="microscopy",
        stratum_id="bioimaging_em_xfel",
        arr=em_crop,
        axes=["z", "y", "x"],
        nodata=None,
        source_name="EPFL CVLab Mouse Brain CA1 Hippocampus 3D FIB-SEM (`training.tif`, 5nm isotropic)",
        source_url=url,
        license_or_origin="CC-BY-4.0 (EPFL CVLab, Lucchi et al. IEEE TMI 2012)",
        description="Unseen 3D mammalian neural tissue focused-ion-beam SEM volume (`[40, 768, 1024]`, `uint8`).",
    )

    # 10. NASA Kepler-10b 60s Short-Cadence Light Curve + Official PDCSAP_FLUX_ERR
    print("10/15 Fetching holdout_kepler10b_slc_1d...", flush=True)
    url = "https://archive.stsci.edu/missions/kepler/lightcurves/0119/011904151/kplr011904151-2010203174610_slc.fits"
    b = fetch_bytes(url, "kplr011904151_slc.fits")
    with fits.open(io.BytesIO(b)) as hdul:
        tbl = hdul[1].data
        flux = np.asarray(tbl["PDCSAP_FLUX"], dtype=np.float32)
        ferr = np.asarray(tbl["PDCSAP_FLUX_ERR"], dtype=np.float32)
        bad = ~np.isfinite(flux) | ~np.isfinite(ferr) | (ferr <= 0)
        flux = np.where(bad, np.float32(np.nan), flux)
        ferr = np.where(bad, np.float32(np.nan), ferr)
    save_dataset(
        entries,
        name="holdout_kepler10b_slc_1d",
        domain="astrophysics",
        stratum_id="optical_ir_solar_astro",
        arr=flux,
        axes=["cadence"],
        nodata="NaN",
        source_name="NASA Kepler Short-Cadence Photometric Light Curve of Rocky Exoplanet Host Kepler-10 (`KIC 11904151`)",
        source_url=url,
        license_or_origin="Public Domain (NASA / STScI MAST Archive)",
        description="Unseen 1D 60-second cadence exoplanet transit light curve (`float32` e-/s) with official `PDCSAP_FLUX_ERR`.",
        companion_sigma=(
            ferr,
            "Official Kepler pipeline per-cadence photometric uncertainty (`PDCSAP_FLUX_ERR`).",
            "electrons per second (e-/s)",
        ),
    )

    # 11. NASA SDO/AIA 171 A Extreme-Ultraviolet Solar Corona Image (2D)
    print("11/15 Fetching holdout_sdo_aia171_2d...", flush=True)
    url = "https://jsoc1.stanford.edu/data/aia/synoptic/2023/01/01/H0000/AIA20230101_0000_0171.fits"
    b = fetch_bytes(url, "AIA20230101_0000_0171.fits")
    with fits.open(io.BytesIO(b)) as hdul:
        hdu = hdul[1] if len(hdul) > 1 and hdul[1].data is not None else hdul[0]
        aia = np.asarray(hdu.data, dtype=np.float32)
    save_dataset(
        entries,
        name="holdout_sdo_aia171_2d",
        domain="astrophysics",
        stratum_id="optical_ir_solar_astro",
        arr=central_crop(aia),
        axes=["y", "x"],
        nodata="NaN" if np.isnan(aia).any() else None,
        source_name="NASA Solar Dynamics Observatory AIA 171 Å Extreme-Ultraviolet Corona Synoptic Frame",
        source_url=url,
        license_or_origin="Public Domain (NASA SDO / Stanford JSOC)",
        description="Unseen 2D Fe IX 171 Å extreme-ultraviolet solar corona image (`float32`).",
    )

    # 12. CO2CRC Otway Downhole Borehole Fiber-Optic DAS VSP Gather (Zenodo 5584797)
    print("12/15 Fetching holdout_otway_downhole_das_2d...", flush=True)
    url = "https://zenodo.org/api/records/5584797/files/Fig2_seismogram_CRC2.h5/content"
    b = fetch_bytes(url, "Fig2_seismogram_CRC2.h5")
    with h5py.File(io.BytesIO(b), "r") as hf:
        # Pick largest 2D numeric dataset deterministically
        best_ds = None
        def visit(name, obj):
            nonlocal best_ds
            if isinstance(obj, h5py.Dataset) and obj.ndim >= 2 and obj.dtype.kind in "iuf":
                if best_ds is None or obj.size > best_ds.size:
                    best_ds = obj
        hf.visititems(visit)
        das = np.asarray(best_ds[()], dtype=np.float32 if best_ds.dtype.kind == "f" else best_ds.dtype)
    save_dataset(
        entries,
        name="holdout_otway_downhole_das_2d",
        domain="geophysics",
        stratum_id="seismology_das_radar_acoustics",
        arr=central_crop(das),
        axes=["time", "depth_channel"][: das.ndim],
        nodata=None,
        source_name="CO2CRC Otway Borehole CRC-2 Downhole Fiber-Optic DAS Seismogram (Zenodo 5584797)",
        source_url=url,
        license_or_origin="CC-BY-4.0 (Curtin University / CO2CRC Otway, Zenodo 5584797)",
        description="Unseen 2D downhole fiber-optic distributed acoustic sensing borehole seismic gather.",
    )

    # 13. EarthScope IRIS Global Seismographic Network 2024 M7.5 Noto Peninsula Earthquake Waveforms
    print("13/15 Fetching holdout_iris_noto_seismic_2d...", flush=True)
    stas = [
        "ANMO", "CCM", "COR", "DWPF", "GUMO", "HKT", "HRV", "INCN",
        "KIP", "KONO", "MAJO", "PAB", "PAYG", "PFO", "POHA", "SFJD",
        "SLBS", "SSPA", "TATO", "TUC", "ULN", "WAKE", "WCI", "YAK",
    ]
    traces = []
    used_stas = []
    for sta in stas:
        u = f"https://service.iris.edu/fdsnws/dataselect/1/query?net=IU&sta={sta}&loc=00&cha=BHZ&start=2024-01-01T07:00:00&end=2024-01-01T09:30:00&format=geocsv"
        try:
            txt = fetch_bytes(u, f"iris_IU_{sta}_BHZ_0700.csv").decode("utf-8", "replace")
        except Exception:
            continue
        vals = [
            int(float(line.split(",")[1].strip()))
            for line in txt.splitlines()
            if line and not line.startswith("#") and not line.startswith("Time") and "," in line
        ]
        if len(vals) >= 100_000:
            traces.append(np.asarray(vals, dtype=np.int32))
            used_stas.append(sta)
        if len(traces) >= 16:
            break
    min_len = min(len(t) for t in traces)
    seis = np.stack([t[:min_len] for t in traces], axis=0)
    # Per-station temporal finite-difference noise floor using unmodified ne._diff_window_mad_1d
    sta_sig = np.array(
        [
            ne._diff_window_mad_1d(seis[i], np.ones(min_len, dtype=bool), window=512, quantile=15.0)
            for i in range(len(traces))
        ],
        dtype=np.float32,
    ).reshape(len(traces), 1)
    save_dataset(
        entries,
        name="holdout_iris_noto_seismic_2d",
        domain="geophysics",
        stratum_id="seismology_das_radar_acoustics",
        arr=central_crop(seis),
        axes=["station", "sample"],
        nodata=None,
        source_name=f"EarthScope IRIS GSN (`IU` Network, {len(traces)} Stations, `BHZ` 40 Hz) 2024 M7.5 Noto Earthquake Waveforms",
        source_url="https://service.iris.edu/fdsnws/dataselect/1/",
        license_or_origin="CC-BY-4.0 / Open Seismological Archive (USGS / EarthScope IRIS DMC)",
        description="Unseen 2D broadband vertical-component earthquake velocity seismograms (`int32` counts).",
        companion_sigma=(
            sta_sig,
            "Per-station quiet-window (p15) temporal 2nd/3rd-difference MAD (`noise_estimation._diff_window_mad_1d`).",
            "digital seismometer counts per station",
        ),
    )

    # 14. Azores Risso's Dolphin Passive Underwater Hydrophone Audio (Zenodo 23927414)
    print("14/15 Fetching holdout_azores_dolphin_pam_1d...", flush=True)
    url = "https://zenodo.org/api/records/23927414/files/rissos_dolphin_Azores.zip/content"
    b = fetch_bytes(url, "rissos_dolphin_Azores.zip")
    pcm_parts = []
    total_samples = 0
    target_samples = 6_000_000  # 12 MB int16
    with zipfile.ZipFile(io.BytesIO(b)) as zf:
        wav_names = sorted(n for n in zf.namelist() if n.lower().endswith(".wav") and not Path(n).name.startswith("."))
        for wn in wav_names:
            audio, _sr = sf.read(io.BytesIO(zf.read(wn)), dtype="int16", always_2d=True)
            mono = audio[:, 0]
            pcm_parts.append(mono)
            total_samples += mono.size
            if total_samples >= target_samples:
                break
    pam = np.concatenate(pcm_parts)[:target_samples]
    save_dataset(
        entries,
        name="holdout_azores_dolphin_pam_1d",
        domain="audio",
        stratum_id="bioacoustics_pam_audio",
        arr=pam,
        axes=["sample"],
        nodata=None,
        source_name="Azores Passive Marine Hydrophone Risso's Dolphin Acoustic Recordings (Zenodo 23927414)",
        source_url=url,
        license_or_origin="CC-BY-4.0 (Zenodo 23927414)",
        description="Unseen 1D underwater hydrophone passive acoustic cetacean soundscape (`int16` PCM).",
    )

    # 15. NOAA NDBC Station 46042 Monterey Bay Multi-Year Continuous Ocean Buoy Barometric & Temp Telemetry (1D float32)
    print("15/15 Fetching holdout_ndbc_buoy_wtmp_1d...", flush=True)
    vals_1d = []
    for yr in range(2015, 2024):
        u = f"https://www.ndbc.noaa.gov/data/historical/stdmet/46042h{yr}.txt.gz"
        b = fetch_bytes(u, f"46042h{yr}.txt.gz")
        txt = gzip.decompress(b).decode("utf-8", "replace")
        for line in txt.splitlines():
            if not line or line.startswith("#") or line.startswith("YY"):
                continue
            parts = line.split()
            if len(parts) < 15:
                continue
            # Column 14 = WTMP (sea-surface water temperature in degC; 999.0/99.0 = missing -> NaN)
            v = float(parts[14])
            vals_1d.append(np.nan if v >= 99.0 else v)
    buoy_1d = np.asarray(vals_1d, dtype=np.float32)
    save_dataset(
        entries,
        name="holdout_ndbc_buoy_wtmp_1d",
        domain="tabular",
        stratum_id="environmental_sensor_tables",
        arr=buoy_1d,
        axes=["timestamp_10min"],
        nodata="NaN",
        source_name="NOAA National Data Buoy Center Station 46042 (Monterey Bay, 2015-2023 10-min Sea Temperature)",
        source_url="https://www.ndbc.noaa.gov/data/historical/stdmet/",
        license_or_origin="Public Domain (NOAA NDBC)",
        description="Unseen 9-year 10-minute columnar buoy sea-temperature sensor series (`float32` degC with `NaN` outages).",
    )

    manifest = {"version": "heldout_v2_nonearth_1.0", "datasets": entries}
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    total_mb = sum(e["nbytes"] for e in entries) / 1e6
    print(f"\nBuilt {len(entries)} unseen non-Earth holdout datasets ({total_mb:.2f} MB) -> {OUT_DIR / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
