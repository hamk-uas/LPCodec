"""Dataset-specific, number-free archive producer usage guidance for all 77 datasets
in the LPCodec development corpus across 10 scientific domains.

Design rules:
  1. All numerical benchmark results (shapes, data types, lossless bits per element,
     compression ratios across tolerance tiers, and Rate-RMSE curves) are populated
     automatically from `docs/experiments/corpus_appendix_rd.json` by
     `scripts/render_paper_appendix.py`.
  2. Guidance prose in this module MUST remain strictly free of hardcoded benchmark
     numbers so future codec or corpus updates never leave stale prose behind.
  3. Write in plain, accessible multidisciplinary language suitable for domain data
     producers evaluating how to configure LPCodec in production archives.
"""

from __future__ import annotations

DOMAIN_ORDER: list[tuple[str, str, str]] = [
    (
        "eo",
        "Earth Observation, Weather, Ocean & Atmospheric Sounding",
        "Gridded weather reanalyses, coupled ocean-climate models, geostationary and polar-orbiting optical/infrared imagers, imaging spectrometers, synthetic aperture radar, radar altimeters, and ground cloud profiling stations.",
    ),
    (
        "sits",
        "Satellite Image Time Series & Land-Cover Monitoring",
        "Harmonized multi-year optical and radar land-monitoring cubes, quality-assurance cloud masks, and multi-year agricultural crop classification maps.",
    ),
    (
        "astrophysics",
        "Astrophysics, Heliophysics, Cosmology & Interferometry",
        "Gravitational-wave strain streams, exoplanet transit photometry, cosmic microwave background sky maps, fast radio burst dynamic spectra, galaxy spectroscopic surveys, space-telescope imaging and integral-field cubes, radio-interferometer visibilities, and solar vector magnetograms.",
    ),
    (
        "medical",
        "Medical Volumetric Radiology & Magnetic Resonance",
        "Projection radiography, abdominal computed tomography, raw multi-coil magnetic resonance Fourier measurements, structural and complex susceptibility brain volumes, anatomical organ segmentations, and functional neuroimaging time series.",
    ),
    (
        "microscopy",
        "Bioimaging, Volume Electron Microscopy & X-Ray Light Sources",
        "Cryogenic electron-microscopy density maps, focused-ion-beam scanning electron volumes, dense organelle and whole-brain anatomical parcellations, multi-channel fluorescence confocal stacks, and free-electron laser diffraction detector frames.",
    ),
    (
        "geophysics",
        "Geophysics, Seismology & Ocean Acoustics",
        "Cabled seafloor hydrophone streams and distributed acoustic sensing fiber-optic strain-rate waterfalls.",
    ),
    (
        "audio",
        "Biodiversity Passive Acoustic Monitoring & Studio Audio",
        "Autonomous avian and ultrasonic bat echolocation field recordings alongside reference monophonic and stereophonic waveform streams.",
    ),
    (
        "simulation",
        "High-Performance Direct Numerical Simulations",
        "Compressible hydrodynamics and cosmological baryon-density simulation snapshots spanning smooth voids and sharp shock or filamentary fronts.",
    ),
    (
        "tabular",
        "Environmental Station & Sensor Telemetry Columns",
        "Columnar air-quality particulate series paired with monotonic sensor and message-broker event timestamps.",
    ),
    (
        "embeddings",
        "Planetary Geospatial Foundation-Model Embeddings",
        "Learned multi-channel Earth-representation feature maps, companion scale arrays, and nested-prefix Matryoshka embeddings.",
    ),
]


# Maps each dataset name -> {"summary": short dataset role, "guidance": producer configuration advice}
DATASET_GUIDANCE: dict[str, dict[str, str]] = {
    # --- 1. Earth Observation, Weather, Ocean & Atmospheric Sounding (eo) ---
    "jason3_altitude_1d": {
        "summary": "Along-track satellite radar altimeter orbital altitude profile.",
        "guidance": (
            "Keep continuous orbital passes in dedicated per-variable along-track arrays rather than interleaving altitude with "
            "housekeeping columns, and store raw integer millimeter ticks with Climate-and-Forecast or Zarr scale-and-offset metadata "
            "instead of baking scale factors into floats. Smooth orbital dynamics let second-order integer prediction reach compact "
            "lossless bitrates directly while isolating coastal/dropout fill markers."
        ),
    },
    "jason3_range_ocean_1d": {
        "summary": "Along-track ocean radar altimeter range measurements with official scatter uncertainty.",
        "guidance": (
            "Keep raw tracker range integers paired with declarative scale metadata and feed the altimeter's per-record range-scatter "
            "column as a companion uncertainty map under a lossless policy for missing uncertainty entries: calm open-ocean segments "
            "receive sea-state-matched precision, rough high-wave segments avoid spending bits on tracker noise, and land or sea-ice "
            "returns where ocean scatter is undefined automatically stay lossless inside the same Zarr array."
        ),
    },
    "jason3_waveforms_2d": {
        "summary": "Along-track radar altimeter return power waveforms across delay gates.",
        "guidance": (
            "Multiplying raw unsigned converter counts by a fractional passband gain curve per delay gate scatters discrete levels across "
            "wide integers with irregular step gaps: archive the unmultiplied sixteen-bit gate counts alongside the one-dimensional "
            "per-gate calibration vector in Zarr metadata. For lossy archival of calibrated waveforms, combine a non-negative clamp with "
            "subtractive dithering so coastal multi-waveform retracking averages stay free of step bias."
        ),
    },
    "argo_socean_psal_2d": {
        "summary": "Gridded Southern Ocean profiling-float practical salinity cross-section.",
        "guidance": (
            "Because objective ocean-float interpolations are genuinely continuous floating-point fields rather than discrete sensor "
            "counts, store native floating-point salinity directly with bathymetry and sea-ice not-a-number cells declared as missing "
            "data, calibrating dithered tolerances from deep-water conductivity repeatability so vertical density gradients stay smooth."
        ),
    },
    "argo_socean_temp_2d": {
        "summary": "Gridded Southern Ocean profiling-float potential temperature cross-section.",
        "guidance": (
            "Archive continuous interpolated potential temperature directly in floating point with continental-shelf masks marked as "
            "missing data so predictor state resets cleanly at ocean boundaries. When uniform quality-controlled error bars apply across "
            "the section, pass a scalar sensor-sigma tolerance rather than storing a redundant constant uncertainty array."
        ),
    },
    "cloudnet_lidar_beta_2d": {
        "summary": "Ground-based backscatter lidar attenuated scattering profile spanning several orders of magnitude.",
        "guidance": (
            "Instead of pre-taking logarithms (which distorts linear optical-depth integrals and turns zero-sky noise into minus-infinity "
            "dropouts), keep linear physical backscatter in floating point and pair LPCodec's relative-error tolerance with dither-with-relative "
            "mode, a strictly positive clamp, and clear-sky missing-data markers so tenuous aerosol layers and bright liquid cloud bases "
            "share uniform fractional fidelity."
        ),
    },
    "cloudnet_radar_z_2d": {
        "summary": "Millimeter-wavelength cloud radar reflectivity time-height curtain in logarithmic decibel units.",
        "guidance": (
            "When archival products are standardized in logarithmic reflectivity units with range-dependent sensitivity, pass the radar's "
            "range-and-attenuation uncertainty curtain as a companion sigma map and mark hydrometeor-free sky gates as missing data; "
            "LPCodec's smooth chunk-header step map adapts precision continuously with altitude without tile-border jumps."
        ),
    },
    "esa_worldcover_2d": {
        "summary": "Global high-resolution discrete land-cover classification map.",
        "guidance": (
            "Keep original published taxonomy codes intact without pre-remapping sparse class numbers into dense sequential integers: "
            "in lossless mode LPCodec automatically indexes the active symbol subset per chunk and per tile and predicts contiguous "
            "forest, cropland, water, and urban parcels via causal spatial neighbor matching with fast regional tile reads."
        ),
    },
    "tropomi_co_2d": {
        "summary": "Spaceborne atmospheric carbon-monoxide total vertical column swath with per-pixel retrieval uncertainty.",
        "guidance": (
            "Supply the retrieval's companion standard-error swath directly as the uncertainty map during encoding, clamp columns "
            "non-negative, and mark cloud-screened pixels as missing data. Once encoded, each LPCodec chunk is self-describing and "
            "decodes without reading the uncertainty swath, while subtractive dithering keeps regional plume inversions unbiased."
        ),
    },
    "tropomi_co_qa_2d": {
        "summary": "Quality-screened atmospheric carbon-monoxide column swath with heavy speckled cloud and retrieval gaps.",
        "guidance": (
            "Burning a hard quality-assurance threshold directly into a continuous retrieval swath fragments smooth trace-gas plumes "
            "into short valid runs peppered with missing-data holes and prevents downstream analysts from choosing stricter or looser "
            "screening cuts. Archive the unscreened retrieval swath alongside a separate compact quality-score array, and when reading "
            "already-screened swaths, rely on LPCodec's adaptive short-gap predictor bridging with cloud holes declared as missing data."
        ),
    },
    "tropomi_co_ak_3d": {
        "summary": "Three-dimensional atmospheric trace-gas column averaging-kernel profiles across vertical layers.",
        "guidance": (
            "Auxiliary averaging-kernel cubes often dwarf primary column products in archive size; keep vertical layers and swath axes "
            "together in three-dimensional chunks and apply a modest uniform additive tolerance with subtractive dithering, shrinking "
            "auxiliary storage dramatically while keeping vertical profile inner products unbiased."
        ),
    },
    "umbra_sar_slc_2d": {
        "summary": "Spotlight synthetic aperture radar complex single-look slant-range image.",
        "guidance": (
            "Store complex radar echoes natively in a single complex Zarr array rather than splitting into amplitude and wrapped-phase "
            "files (whose modulo-pi phase jumps defeat spatial prediction). LPCodec shares tile geometry and chunk-global dithering "
            "across real and imaginary components, preserving interferometric phase coherence and seam-free multi-look speckle averaging."
        ),
    },
    "aviris_cuprite_3d": {
        "summary": "Airborne visible-to-shortwave-infrared hyperspectral surface-reflectance cube.",
        "guidance": (
            "Keep scaled integer reflectance counts with Climate-and-Forecast or Zarr scale metadata (rather than expanding fixed integer "
            "reflectance units into floats) and order chunks so spectral channels coexist with local spatial patches inside sub-chunks: "
            "cross-band reference scaling compresses lossless bands tightly, while a one-dimensional spectrometer noise profile broadcast "
            "across space allocates coarser steps to noisy water-vapor bands than to diagnostic mineral bands."
        ),
    },
    "era5_mslp_3d": {
        "summary": "Global atmospheric reanalysis mean sea-level pressure hourly fields with ensemble-spread uncertainty.",
        "guidance": (
            "When upstream meteorological models quantize outputs onto binary fixed-point grids, either expose those underlying packed "
            "integers directly with Zarr or Climate-and-Forecast scale-and-offset metadata or archive unrounded model floats—converting "
            "coarse binary steps into floats creates artificial step-alignment knees. Drive lossy archival from the ensemble spread map "
            "so calm subtropics and deep cyclones receive regime-matched precision without contour terracing."
        ),
    },
    "era5_precip_6hr_3d": {
        "summary": "Global reanalysis accumulated precipitation fields with skewed dry-to-intense-rain distribution.",
        "guidance": (
            "Pair exact zero preservation with a non-negative physical clamp on accumulated precipitation: vast dry regions remain "
            "strictly zero via compact tile masks instead of acquiring faint dithered drizzle, while active frontal and convective "
            "rainbands retain unbiased catchment totals."
        ),
    },
    "era5_sst_3d": {
        "summary": "Global reanalysis sea-surface temperature fields masked over continents with ensemble uncertainty.",
        "guidance": (
            "Reanalysis sea-surface temperature grids re-interpolated from binary-scaled forecast archives carry continental missing-data "
            "masks (often with non-canonical negative not-a-number sign bits): declare not-a-number as missing data so coastal predictor "
            "histories reset cleanly without spending passthrough bits on arbitrary sign/payload bits, and drive lossy archival from the "
            "ensemble-spread uncertainty map."
        ),
    },
    "era5_u10_wind_3d": {
        "summary": "Global reanalysis near-surface zonal wind component with ensemble-spread uncertainty.",
        "guidance": (
            "Keep zonal and meridional wind components as separate signed arrays rather than converting to wind speed and wrapped "
            "direction (which introduces directional cliffs at north crossings), and leave exact-zero pinning disabled so winds passing "
            "smoothly through zero velocity suffer no dead-zone kink."
        ),
    },
    "goes18_abi_limb_3d": {
        "summary": "Geostationary cloud-top height retrieval loop crossing clear sky and Earth's circular outer-space limb.",
        "guidance": (
            "Derived cloud-top height products combine smooth cloudy-deck altitudes in integer meters with abrupt clear-sky and off-disk "
            "space fill regions: keep the unsigned sixteen-bit height integers with Climate-and-Forecast or Zarr scale-and-offset metadata "
            "rather than expanding to floats, declare the space-and-clear-sky fill integer as missing data so spatial prediction resets "
            "cleanly at cloud boundaries, and cap temporal sub-chunk extent for fast single-scan reads."
        ),
    },
    "goes18_abi_rrqpe_3d": {
        "summary": "Geostationary satellite quantitative rainfall-rate estimation loop dominated by rain-free regions.",
        "guidance": (
            "When upstream rainfall retrievals map discrete table indices through a non-linear lookup curve into wide unsigned integers, "
            "archive the unexpanded retrieval index alongside a Climate-and-Forecast or Zarr lookup table to avoid empty lossless code gaps; "
            "for physical rain-rate grids, combine off-disk missing-data markers with exact zero preservation and a non-negative clamp while "
            "capping temporal sub-chunk extent via max-subchunk-shape for single-scan map tiles."
        ),
    },
    "goes18_abi_radm_4d": {
        "summary": "Four-dimensional geostationary mesoscale multi-band radiance cube at rapid scan cadence.",
        "guidance": (
            "When detector channels share a common spatial scan grid, store raw integer imager counts with per-channel radiometric "
            "scale metadata (or pass a per-channel noise vector via per-axis tolerance on calibrated cubes) so four-dimensional "
            "spatiotemporal prediction captures rapid cloud motion while single-band slices stay fast to read."
        ),
    },
    "osisaf_ice_drift_4d": {
        "summary": "Daily polar sea-ice drift displacement vector time series with per-pixel retrieval uncertainty.",
        "guidance": (
            "Stack orthogonal grid-eastward and grid-northward displacement components in one multi-dimensional floating-point array with "
            "open-ocean and land cells declared as missing data rather than storing derived endpoint latitudes and longitudes (which can "
            "be reconstructed from the projection grid) or converting vectors into speed and wrapped direction (which introduces angular "
            "cliffs). Pass the archive's companion per-pixel standard-error grid directly into bounded-error encoding with subtractive "
            "dithering enabled and exact-zero pinning disabled so nominal pack-ice cells receive tighter step sizes than marginal-ice or "
            "wind-filled zones while basin-wide sea-ice flux integrals remain unbiased."
        ),
    },
    "hsi_indian_pines_3d": {
        "summary": "Airborne agricultural and forest hyperspectral radiance cube across contiguous wavelength channels.",
        "guidance": (
            "Retain the spectrometer's native unsigned integer digital numbers with spectral calibration metadata in one three-dimensional "
            "cube rather than per-band float files; LPCodec balances spatial parcel smoothness against dense inter-band spectral "
            "redundancy while keeping single-wavelength map slices fast to fetch."
        ),
    },
    "hsi_paviau_3d": {
        "summary": "High-spatial-resolution urban airborne hyperspectral reflectance cube.",
        "guidance": (
            "Keep unmultiplied integer reflectance units with declarative scale metadata: sharp urban roof, shadow, and asphalt edges "
            "cause ringing in global block-transform codecs, whereas LPCodec's subexponential residual coding absorbs sharp edges locally "
            "and lets GPU classifiers request half-precision floats on the fly at decode time."
        ),
    },
    "hsi_salinas_3d": {
        "summary": "Irrigated-valley agricultural hyperspectral reflectance cube with homogeneous field parcels.",
        "guidance": (
            "Preserve integer reflectance counts with scale metadata and supply the spectrometer's per-channel signal-to-noise curve as "
            "a one-dimensional uncertainty profile: noisy water-vapor absorption bands are quantized coarsely while clean visible bands "
            "stay sharp, avoiding the flat within-field terracing of vector codebooks above the ultra-low-rate preview regime."
        ),
    },
    "itslive_glacier_vel_3d": {
        "summary": "Multi-decade satellite-derived glacier ice-surface velocity time series with per-pair error maps.",
        "guidance": (
            "Because image-correlation velocity uncertainty varies strongly between featureless snowfields and crevassed termini—and "
            "between short summer pairs and annual pairs—drive encoding directly from the product's per-pair error cube while leaving "
            "uncorrelated snow-cover dropouts as missing data rather than pre-interpolating them."
        ),
    },
    "noaa_oisst_3d": {
        "summary": "Daily global interpolated sea-surface temperature archive in scaled integer hundredths of a degree.",
        "guidance": (
            "This archive exemplifies clean fixed-point metadata design: keep the sixteen-bit centi-degree integers and Climate-and-Forecast "
            "scale-factor attributes intact (declaring the land fill integer as missing data) rather than expanding to floats, and pass "
            "physical degree error budgets directly through LPCodec's scale-factor tolerance helper."
        ),
    },
    "noaa_ssh_sla_3d": {
        "summary": "Multi-mission gridded sea-level anomaly double-precision ocean topography cube.",
        "guidance": (
            "When gridded anomalies are quantized in integer tenth-millimeters before conversion to double-precision meters, storing "
            "the underlying integer grid with Zarr or Climate-and-Forecast scale metadata is cleaner and smaller than relying on float "
            "decimal-scale recovery—and readers needing floats can convert tiles on the fly during decoding."
        ),
    },
    "cmip6_ocean_thetao_4d": {
        "summary": "Four-dimensional coupled climate-model ocean potential temperature across time, depth, latitude, and longitude.",
        "guidance": (
            "Coupled ocean simulations solve continuous partial differential equations in native floating point: keep time, depth, and "
            "horizontal axes in one four-dimensional floating-point Zarr array while capping time and depth sub-chunks via max-subchunk-shape, "
            "preferring subtractively dithered physical tolerances over raw mantissa bit-rounding so abyssal heat budgets stay unbiased."
        ),
    },
    "cmip6_ocean_thetao_bitround_4d": {
        "summary": "Pre-bit-rounded four-dimensional climate-model ocean temperature grid.",
        "guidance": (
            "Do not apply standalone mantissa bit-rounding filters ahead of LPCodec on new climate archives, as undithered bit truncation "
            "introduces power-of-two exponent step jumps and regional mean bias. When ingesting legacy archives that were already "
            "bit-rounded upstream, compress them strictly losslessly—LPCodec strips zeroed low-order mantissa bits automatically."
        ),
    },
    "cris_fs_lwir_4d": {
        "summary": "Spaceborne Fourier-transform infrared sounder longwave spectral radiance interferometric channels.",
        "guidance": (
            "Because calibrated interferometric spectra come from continuous Fourier-transformed complex interferograms, archive native "
            "floating-point radiances with the instrument's per-channel noise-equivalent radiance curve along the wavenumber axis so "
            "weather assimilation systems receive uniform signal-to-noise fidelity across window and absorption channels."
        ),
    },
    "cris_fs_swir_4d": {
        "summary": "Spaceborne Fourier-transform sounder shortwave-infrared spectral radiance cube with photon-plus-readout noise.",
        "guidance": (
            "Daytime reflected solar channels transition from dark nightside detector noise to bright sunlit cloud tops: combine the "
            "channel thermal noise floor with LPCodec's continuous absolute-and-relative shot-noise tolerance and a non-negative radiance "
            "clamp so nightside observations and bright solar glint compress coherently in one pass."
        ),
    },
    "wb2_ifs_ens_5d": {
        "summary": "Five-dimensional numerical weather forecast ensemble array spanning member, lead time, level, latitude, and longitude.",
        "guidance": (
            "Keep all five physical dimensions explicit in a single floating-point Zarr array rather than splitting pressure levels or "
            "ensemble members into hundreds of variables, and cap member and lead-time sub-chunks via max-subchunk-shape so cross-member "
            "coherence boosts compression at short lead times while single-member forecast fetches stay selective."
        ),
    },

    # --- 2. Satellite Image Time Series & Land-Cover Monitoring (sits) ---
    "hls_s30_fmask_3d": {
        "summary": "Harmonized optical satellite cloud, shadow, snow, water, and aerosol bit-packed quality mask stack.",
        "guidance": (
            "Store bit-packed quality masks in a dedicated lossless companion array rather than burning cloud flags into reflectance "
            "bands; LPCodec indexes the active subset of bit-flag combinations per tile and predicts persistent water masks and cloud "
            "decks across space and time."
        ),
    },
    "usda_cdl_crops_3d": {
        "summary": "Multi-year national agricultural cropland data layer discrete crop-type classification stack.",
        "guidance": (
            "Stack annual classification rasters into a single three-dimensional multi-year Zarr cube in original national class codes "
            "and archive losslessly: three-dimensional categorical neighbor prediction captures both contiguous field parcels and "
            "multi-year crop-rotation persistence while serving county-level bounding-box reads in kilobytes."
        ),
    },
    "hls_s30_ard_4d": {
        "summary": "Analysis-ready multi-band optical surface-reflectance time series with frequent cloud and swath gaps.",
        "guidance": (
            "Consolidate separate per-band GeoTIFF granules into a single four-dimensional time-band-height-width Zarr array, keeping "
            "unmultiplied signed sixteen-bit reflectance integers paired with Climate-and-Forecast or Zarr ten-thousandths scale "
            "metadata (declaring cloud/swath fill codes as missing data) rather than expanding to floats: balanced four-dimensional "
            "sub-chunks serve both regional map composites and single-farm phenology histories from one store."
        ),
    },
    "hls_s30_sits_4d": {
        "summary": "Dense multi-season optical surface-reflectance time series containing natural cloud dropouts.",
        "guidance": (
            "Preserve integer reflectance counts with declarative scale metadata and never gap-fill cloud dropouts prior to archival; "
            "leave missing-data markers intact so LPCodec bridges isolated dropouts internally while preserving true observation masks "
            "for downstream harmonic phenology fits."
        ),
    },
    "hls_s30_sits_clear_4d": {
        "summary": "Cloud-free multi-temporal optical surface-reflectance stack over agricultural and natural landscapes.",
        "guidance": (
            "Store scaled integer reflectance counts in one four-dimensional array and use reader-side output-type conversion (with "
            "unclipped dither widening into half-precision or brain-floating-point) during machine-learning training rather than storing "
            "duplicate floating-point copies."
        ),
    },
    "sentinel1_rtc_4d": {
        "summary": "Radiometrically terrain-corrected dual-polarization radar backscatter time series.",
        "guidance": (
            "Keep linear-power terrain-corrected backscatter in native floating point (rather than converting to truncated decibel bytes "
            "that bias spatial multi-looking) and pair LPCodec's relative-error tolerance with dither-with-relative mode, a strictly "
            "positive range clamp, and radar-shadow missing-data masks."
        ),
    },
    "sentinel2_l2a_4d": {
        "summary": "Multi-temporal ten-meter optical surface-reflectance cube with zero no-data swath margins.",
        "guidance": (
            "Keep unsigned integer reflectance digital numbers with Zarr or Climate-and-Forecast scale-and-offset metadata rather than "
            "multiplying by decimal ten-thousandths into floats, declare zero swath margins as missing data, and list any in-band "
            "saturation codes in categorical-values so lossy dithering never collides with special flags."
        ),
    },

    # --- 3. Astrophysics, Heliophysics, Cosmology & Interferometry (astrophysics) ---
    "ligo_gw150914_strain_1d": {
        "summary": "Laser interferometer gravitational-wave strain time series dominated by steep seismic and quantum noise walls.",
        "guidance": (
            "Keep each interferometer channel in its own contiguous time-indexed floating-point array segmented into multi-second "
            "sub-chunks for rapid event-window byte-range retrieval. Primary calibrated strain stays bit-exact lossless, while bulk "
            "auxiliary monitor channels can apply raw converter integers with scale metadata or sub-noise dithered bounds."
        ),
    },
    "tess_wasp18b_lc_1d": {
        "summary": "Space-telescope exoplanet transit photometric flux light curve with per-cadence photon-shot uncertainty.",
        "guidance": (
            "Store cadence timestamps and calibrated flux as separate parallel one-dimensional arrays per target star (lossless on the "
            "barycentric time array, companion photometric-error map plus subtractive dithering on flux) so phase-folded transit stacks "
            "converge cleanly across hundreds of orbits."
        ),
    },
    "wmap_cmb_healpix_1d": {
        "summary": "Full-sky cosmic microwave background temperature anisotropy map in nested spherical pixelation with hit-count noise.",
        "guidance": (
            "Order one-dimensional spherical sky arrays in nested hierarchical pixelation rather than latitude-ring order so adjacent "
            "indices trace compact sky patches, and pass the radiometer noise map derived from scan hit counts so deeply observed "
            "ecliptic poles retain finer precision than lightly scanned ecliptic regions."
        ),
    },
    "chime_frb_waterfall_2d": {
        "summary": "Radio-telescope fast radio burst dynamic spectrum across frequency channels and millisecond time samples.",
        "guidance": (
            "When beamformers output low-bit-depth unsigned filterbank integers before flux calibration, store the raw integer stream "
            "with per-channel gain/offset metadata (marking excised interference channels as missing data) so joint time-frequency "
            "prediction tracks dispersed sweeps without float expansion."
        ),
    },
    "desi_galaxy_spectra_2d": {
        "summary": "Multiplexed fiber-fed optical galaxy spectra paired with inverse-variance sky-and-readout noise arrays.",
        "guidance": (
            "Convert the pipeline's inverse-variance array into a companion sigma map (mapping zero-weight cosmic-ray and skyline pixels "
            "to missing data): bright night-sky emission residuals are quantized coarsely in proportion to their large sky noise, while "
            "clean continuum windows keep full redshift-fitting precision."
        ),
    },
    "jwst_smacs0723_nircam_3d": {
        "summary": "Deep space-telescope near-infrared multi-filter galaxy-cluster image mosaic with Poisson-plus-readout error maps.",
        "guidance": (
            "Deep drizzled mosaics combine variable exposure weights and span faint sky background to bright galaxy cores: drive encoding "
            "from the pipeline's readout-plus-Poisson uncertainty map (or LPCodec's combined absolute-and-relative shot-noise tolerance "
            "on single-exposure frames) so faint halos stay unbiased without overspending bits on bright cores."
        ),
    },
    "jwst_stephans_quintet_ifu_3d": {
        "summary": "Mid-infrared integral-field spectroscopic cube with spatial sky axes, wavelength axis, and detector error cube.",
        "guidance": (
            "Archive calibrated surface-brightness cubes in one three-dimensional array with off-slice field borders declared as missing "
            "data and tolerances driven by the pipeline's error cube, enabling narrow wavelength slabs around specific molecular lines "
            "to be fetched via Zarr box partial reads."
        ),
    },
    "alma_antennae_vis_4d": {
        "summary": "Millimeter radio-interferometer complex visibility measurements with per-baseline thermal weights.",
        "guidance": (
            "Group visibilities by baseline/time, spectral window, and polarization in complex Zarr arrays (or raw correlator integers "
            "with scale metadata prior to visibility calibration) alongside thermal-weight uncertainty maps; unbiased white dithering "
            "prevents ghost sources across million-visibility Fourier imaging sums."
        ),
    },
    "sdo_hmi_bvec_4d": {
        "summary": "Spaceborne solar photospheric vector magnetic-field time series with inversion uncertainty maps.",
        "guidance": (
            "Keep the three magnetic-field components in one four-dimensional solar-disk time series with off-limb space marked as "
            "missing data and precision governed by the spectropolarimetric inversion uncertainty cube, preserving flux-balance and "
            "current-helicity curl diagnostics across active-region emergence."
        ),
    },

    # --- 4. Medical Volumetric Radiology & Magnetic Resonance (medical) ---
    "silesia_xray_2d": {
        "summary": "High-bit-depth projection medical radiograph with smooth anatomical attenuation gradients.",
        "guidance": (
            "Flat-panel X-ray detectors typically capture twelve- or fourteen-bit integers that pipelines left-shift or pad into "
            "sixteen-bit words: pass the unmultiplied raw detector bit depth directly (or attach Zarr/DICOM window-scale metadata) in "
            "verified lossless mode, using reader-side output conversion for eight-bit or floating-point viewer previews."
        ),
    },
    "medical_ct_abdo_3d": {
        "summary": "Three-dimensional abdominal computed tomography volume in calibrated Hounsfield attenuation units.",
        "guidance": (
            "Store twelve-bit detector attenuation integers with DICOM rescale-slope and intercept metadata (or integer Hounsfield units "
            "in one three-dimensional Zarr volume rather than hundreds of single-slice files), declaring outside-scanner padding as "
            "missing data; LPCodec prevents quantized air/lung voxels from colliding with adjacent padding markers."
        ),
    },
    "mri_kspace_complex_3d": {
        "summary": "Raw multi-coil magnetic resonance complex Fourier-space acquisition volume.",
        "guidance": (
            "Retain raw complex coil acquisitions in a single complex array across coil and Fourier readout axes, calibrating additive "
            "tolerance from outer-corner receiver thermal noise. Unbiased white complex dithering maps through inverse Fourier coil "
            "combination into spatially uniform thermal background without structured aliasing rings."
        ),
    },
    "openneuro_mri_t1w_3d": {
        "summary": "Three-dimensional structural brain magnetic resonance volume with skull-stripped or air background zeros.",
        "guidance": (
            "When scanner reconstructions originate as twelve- or sixteen-bit integers scaled by a header slope into floats, retain the "
            "raw integer volume with NIfTI/Zarr scale-and-offset metadata instead of materializing scaled floats, declaring air/mask "
            "zeros as missing data and narrowing on the fly for deep-learning readers."
        ),
    },
    "openneuro_mri_t2star_complex_3d": {
        "summary": "Complex susceptibility-weighted brain magnetic resonance volume combining magnitude and phase.",
        "guidance": (
            "When scanners export discrete integer magnitude and wrapped-phase images, synthesizing Cartesian complex floats upstream creates "
            "repeated complex pairs with empty binary gaps that penalize lossless float coding relative to raw integer components; for "
            "susceptibility inversions, archive the joint complex volume under scanner-noise tolerances so phase-wrap cliffs disappear while "
            "isotropic complex error is bounded."
        ),
    },
    "silesia_mr_3d": {
        "summary": "Multi-slice clinical magnetic resonance image stack.",
        "guidance": (
            "Consolidate raw scanner integer slice series into three-dimensional volumetric chunks (preserving any header scale factor "
            "in metadata rather than rescaling pixels) so LPCodec predicts anatomy across through-plane slices as well as in-plane rows "
            "and columns while supporting fast single-slice viewer reads."
        ),
    },
    "totalseg_ct_organs_3d": {
        "summary": "Three-dimensional multi-organ anatomical segmentation mask volume over human computed tomography.",
        "guidance": (
            "Store multi-organ segmentation masks in a single lossless integer volume using canonical anatomical taxonomy IDs (rather "
            "than exploding dozens of binary per-organ mask files): LPCodec's three-dimensional categorical predictor exploits shared "
            "organ boundaries and supports instant bounding-box organ extraction."
        ),
    },
    "openneuro_fmri_bold_4d": {
        "summary": "Four-dimensional blood-oxygen-level-dependent functional neuroimaging brain time series.",
        "guidance": (
            "Keep raw scanner integer volumes across repetition times in one four-dimensional array with NIfTI/Zarr scale metadata and "
            "out-of-brain zeros marked as missing data: small hemodynamic fluctuations ride atop a static anatomical baseline, letting "
            "four-dimensional prediction dramatically beat per-volume compression while preserving voxelwise regression statistics."
        ),
    },

    # --- 5. Bioimaging, Volume Electron Microscopy & X-Ray Light Sources (microscopy) ---
    "allen_brain_ccfv3_3d": {
        "summary": "Whole-brain three-dimensional hierarchical anatomical atlas parcellation with wide integer region identifiers.",
        "guidance": (
            "Keep original thirty-two-bit hierarchical brain-ontology identifiers directly in a lossless Zarr volume without maintaining "
            "fragile sidecar lookup tables to densify IDs: LPCodec's chunk and sub-chunk categorical dictionaries index active region "
            "codes automatically and compress contiguous anatomical structures to tiny fractions of a bit per voxel."
        ),
    },
    "emdb_cryoem_map_3d": {
        "summary": "Three-dimensional cryogenic electron-microscopy macromolecular electrostatic potential density map.",
        "guidance": (
            "Three-dimensional Fourier reconstructions are genuinely continuous floating-point potential maps: archive them in isotropic "
            "three-dimensional sub-chunks calibrated to vitreous-ice solvent sigma outside the particle envelope so gold-standard "
            "Fourier-shell-correlation curves stay flat up to Nyquist frequency without smoothing side-chain peaks."
        ),
    },
    "janelia_fibsem_3d": {
        "summary": "Isotropic nanometer-resolution focused-ion-beam scanning electron microscopy connectomics volume.",
        "guidance": (
            "Keep raw detector byte or twelve-bit counts with contrast-stretch metadata aligned to isotropic octree viewer bricks (such "
            "as Neuroglancer): subtractive dithering at electron shot-noise tolerance prevents brick-boundary seams that sever automated "
            "axon tracings, and unclipped reader-side float widening avoids intensity bias near black/white rails."
        ),
    },
    "janelia_organelle_seg_3d": {
        "summary": "Dense multi-class subcellular organelle segmentation volume derived from volume electron microscopy.",
        "guidance": (
            "Combine non-overlapping organelle classes into one lossless multi-class label volume rather than separate boolean masks; "
            "three-dimensional causal neighbor matching preserves thin endoplasmic-reticulum sheets and single-voxel membrane contacts "
            "with fast sub-volume cutout queries."
        ),
    },
    "cells3d_confocal_4d": {
        "summary": "Four-dimensional dual-channel fluorescence confocal microscopy stack across focal planes and dye channels.",
        "guidance": (
            "Store unstretched raw photomultiplier integer counts with intensity-calibration metadata (rather than linearly stretching "
            "lower-bit-depth detector readings across the full sixteen-bit range, which injects empty quantization gaps into lossless "
            "residuals) with a non-negative clamp; for lossy reduction, readout-plus-shot-noise tolerances protect dim membranes while "
            "compressing noisy bright nuclear puncta."
        ),
    },
    "exafel_diffraction_4d": {
        "summary": "X-ray free-electron laser serial crystallography multi-panel detector frames with sparse Bragg peaks.",
        "guidance": (
            "When raw detector gain-stage integers are available prior to pedestal subtraction, archive the raw stream with panel gain "
            "and dark-pedestal metadata; on pedestal-corrected floating-point frames, pair the dark-run sigma map with a non-negative "
            "clamp so background scattering rings compress heavily while intense single-pixel Bragg spots stay strictly bounded."
        ),
    },

    # --- 6. Geophysics, Seismology & Ocean Acoustics (geophysics) ---
    "mbari_hydrophone_1d": {
        "summary": "Continuous deep-ocean cabled observatory broadband hydrophone acoustic pressure stream.",
        "guidance": (
            "Instead of left-shifting or padding twenty-four-bit sigma-delta hydrophone samples into thirty-two-bit words (or converting "
            "to micro-Pascal floats), stream native twenty-four-bit packed integers paired with hydrophone sensitivity scale metadata "
            "and concatenate acquisition buffers via zero-transcode Zarr frame muxing."
        ),
    },
    "porotomo_das_2d": {
        "summary": "Geothermal field distributed acoustic sensing fiber-optic strain-rate array across channels and time.",
        "guidance": (
            "Archive interrogator phase-rate integers directly with radian-to-strain scale metadata in two-dimensional channel-by-time "
            "chunks (muxing incoming time windows without re-encoding at the wellhead gateway) so joint channel-time prediction tracks "
            "propagating seismic moveouts while white dithering preserves full array-beamforming gain."
        ),
    },

    # --- 7. Biodiversity Passive Acoustic Monitoring & Studio Audio (audio) ---
    "pam_audiomoth_bird_1d": {
        "summary": "Autonomous forest biodiversity recorder audible-band avian soundscape waveform.",
        "guidance": (
            "Keep raw microphone converter integers with acoustic gain metadata: on low-power field recorders running LPCodec-Micro in "
            "SRAM, encode fixed-length buffers as standalone streaming frames and mux them directly into cloud Zarr chunks upon SD-card "
            "harvest without decompression, or apply preamp-floor dithering on multi-terabyte ecoacoustic archives."
        ),
    },
    "pam_bat_ultrasound_1d": {
        "summary": "High-sample-rate ultrasonic passive acoustic recording capturing frequency-modulated bat echolocation calls.",
        "guidance": (
            "Store raw twelve- or sixteen-bit ultrasonic converter samples in sub-second sub-chunks so automated call detectors can "
            "fetch short candidate windows via HTTP byte ranges without downloading multi-minute files; second-order prediction follows "
            "rapid frequency-modulated chirps while thermal-floor dithering keeps spectrogram backgrounds uniform."
        ),
    },
    "xiph_ed_audio_mono_1d": {
        "summary": "Reference monophonic studio audio waveform mixing dialogue, Foley effects, and music.",
        "guidance": (
            "Keep native integer pulse-code waveforms (never normalized float waveforms with wasted mantissa bits) in lossless mode for "
            "master stems, or apply subtractively dithered integer tolerances when sample-accurate random access and zero filterbank "
            "pre-echo are needed inside multi-modal Zarr datasets."
        ),
    },
    "xiph_ed_audio_stereo_2d": {
        "summary": "Interleaved stereophonic waveform exhibiting strong left-right inter-channel coherence.",
        "guidance": (
            "Keep synchronized multi-microphone or stereo integer channels in a single two-dimensional time-by-channel array so LPCodec's "
            "inter-channel reference scaling exploits shared acoustic wavefronts alongside temporal waveform prediction inside each tile."
        ),
    },

    # --- 8. High-Performance Direct Numerical Simulations (simulation) ---
    "miranda_density_3d": {
        "summary": "Double-precision hydrodynamics Rayleigh-Taylor instability fluid-density simulation volume.",
        "guidance": (
            "Enforce physical two-fluid density bounds via ValidRange on continuous solver floats so lossy reconstructions never "
            "overshoot pure-fluid limits across sharp mixing interfaces (where spectral and wavelet codecs ring), and let visualization "
            "clients narrow double-precision checkpoints to single or half precision on the fly during partial box reads."
        ),
    },
    "nyx_baryon_density_3d": {
        "summary": "Cosmological hydrodynamics baryon overdensity volume spanning underdense cosmic voids and dense filaments.",
        "guidance": (
            "Cosmological density fields span many orders of magnitude from deep voids to collapsed halos: pair LPCodec's relative or "
            "combined absolute-and-relative tolerance with dither-with-relative mode and a strictly positive clamp on native density "
            "floats rather than archiving log-density (which biases spatial mass-conservation integrals)."
        ),
    },

    # --- 9. Environmental Station & Sensor Telemetry Columns (tabular) ---
    "pco_airq_kafkats_1d": {
        "summary": "Sixty-four-bit message-broker ingestion timestamps from stationary environmental sensor telemetry.",
        "guidance": (
            "Message-broker arrival timestamps largely duplicate the primary sensor clock plus a narrow network ingestion delay and "
            "pad millisecond precision by a million into nanosecond integers: record broker arrival lag as a compact integer millisecond "
            "offset relative to the sensor timestamp column rather than storing a second sixty-four-bit epoch column."
        ),
    },
    "pco_airq_timestamp_1d": {
        "summary": "Sixty-four-bit sensor-originating measurement clock column with variable sub-frame polling skips.",
        "guidance": (
            "Host read loops polling a periodic hardware sub-frame register often step by variable small integer multiples of the "
            "sub-frame period (one, two, or three ticks) and pad microseconds by a thousand into nanoseconds: store native microsecond "
            "Climate-and-Forecast units and, when polling skips occur, separate the integer hardware tick counter from sub-tick clock "
            "jitter (and partition multi-station tables by sensor so independent clocks are never interleaved)."
        ),
    },
    "pco_airq_p03_1d": {
        "summary": "Optical particle-counter ultra-fine count column from stationary air-quality monitoring.",
        "guidance": (
            "Keep each station's continuous particle stream in dedicated arrays rather than row-oriented message logs, strip fixed "
            "air-volume integer multipliers via Climate-and-Forecast or Zarr scale metadata on raw chamber counts (which LPCodec also "
            "detects automatically in lossless integer mode), and stack co-sampled particle size bins into a two-dimensional "
            "time-by-channel array so cross-bin correlation compresses all bins jointly."
        ),
    },
    "pco_airq_pm25_1d": {
        "summary": "Particulate-matter mass-concentration sensor telemetry column exhibiting long clean baselines and smoke spikes.",
        "guidance": (
            "Store each station's particulate channels separately from its timestamp array (or as a time-by-channel matrix across "
            "correlated size fractions of that sensor), pairing a non-negative clamp with sensor repeatability bounds so calm clean-air "
            "baselines compress tightly while wildfire or traffic plumes retain full peak accuracy."
        ),
    },

    # --- 10. Planetary Geospatial Foundation-Model Embeddings (embeddings) ---
    "tessera_scales_3d": {
        "summary": "Per-pixel positive normalization scale maps from legacy split-quantized geospatial embedding archives.",
        "guidance": (
            "For new geospatial embedding releases, do not split outputs into value and scale arrays—simply compress the native "
            "single-precision floating-point embeddings as one LPCodec Zarr array. When maintaining legacy split archives, keep scale "
            "maps lossless or tightly relative-bounded with water not-a-number masks and strictly positive clamping."
        ),
    },
    "tessera_embeddings_4d": {
        "summary": "Quantized signed-byte geospatial foundation-model feature embeddings from legacy split-array stores.",
        "guidance": (
            "Unlike discrete hardware sensors, neural embeddings originate in continuous floating point: compress the native "
            "single-precision floating-point embeddings directly as one LPCodec Zarr array calibrated to satellite revisit noise rather "
            "than splitting into signed-byte values plus scale arrays, using reader-side narrowing when compact RAM tensors are wanted."
        ),
    },
    "tessera_v2_matryoshka_4d": {
        "summary": "Floating-point nested-prefix Matryoshka geospatial embeddings where early channels carry coarse-to-fine energy.",
        "guidance": (
            "Simply store and compress the native single-precision floating-point embeddings in a single Zarr array without splitting "
            "into value and scale arrays. Pair a prefix-graded per-channel uncertainty map with channel-grouped sub-chunks so leading "
            "Matryoshka dimensions stay tight, tail channels compress aggressively, and small parcels or channel prefixes read selectively."
        ),
    },
    "tessera_v2_matryoshka_int8_4d": {
        "summary": "Signed-byte pre-quantized nested-prefix Matryoshka geospatial foundation-model embeddings.",
        "guidance": (
            "Producers should archive native single-precision floating-point Matryoshka embeddings directly rather than pre-splitting "
            "into signed-byte codes and scale rasters. When recompressing already-published byte-plus-scale archives without upstream "
            "floats, unpack to floating point with zero-pinning disabled so shoreline water masks and zero midpoints never collide."
        ),
    },
}
