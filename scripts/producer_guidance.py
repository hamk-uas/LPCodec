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
            "Store orbital altitude tracks along continuous orbital segments with the integer fill marker declared as missing data. "
            "Smooth orbital mechanics make linear along-track prediction highly effective in lossless mode; when lossy storage is used, "
            "apply a conservative additive fraction of the orbit-determination uncertainty with subtractive dithering so along-track slope "
            "estimates remain free of staircase bias."
        ),
    },
    "jason3_range_ocean_1d": {
        "summary": "Along-track ocean radar altimeter range measurements with official scatter uncertainty.",
        "guidance": (
            "Pass the instrument range-scatter array directly as a per-sample uncertainty map rather than a single global error bound, "
            "so calm open-ocean segments retain fine sea-surface height precision while rough high-wave segments avoid spending bits on "
            "measurement noise. Declare the land/ice integer fill marker as missing data so coastal transitions reset predictor state cleanly."
        ),
    },
    "jason3_waveforms_2d": {
        "summary": "Along-track radar altimeter return power waveforms across range gates.",
        "guidance": (
            "Keep the along-track and delay-bin axes together inside two-dimensional tiles and enforce a non-negative physical range clamp "
            "so return power never reconstructs below zero in the pre-leading-edge thermal noise floor. Subtractive dithering preserves "
            "unbiased multi-waveform averaging when retracking faint coastal or sea-ice leads."
        ),
    },
    "argo_socean_psal_2d": {
        "summary": "Gridded Southern Ocean profiling-float practical salinity cross-section.",
        "guidance": (
            "Declare floating-point not-a-number bathymetry and sea-ice gaps as missing data and tile across horizontal distance and depth "
            "levels. Calibrate lossy tolerances from deep-water salinity sensor repeatability and keep subtractive dithering active so "
            "vertical density-gradient and water-mass mixing diagnostics do not suffer artificial step plateaus."
        ),
    },
    "argo_socean_temp_2d": {
        "summary": "Gridded Southern Ocean profiling-float potential temperature cross-section.",
        "guidance": (
            "Configure missing-value handling for continental-shelf bathymetry masks and orient sub-chunk tiles across depth and latitude/longitude "
            "to capture thermocline continuity. Use a sub-sensor-noise additive error bound with chunk-global dithering so basin-wide ocean "
            "heat-content integrals average down without systematic bias."
        ),
    },
    "cloudnet_lidar_beta_2d": {
        "summary": "Ground-based backscatter lidar attenuated scattering profile spanning several orders of magnitude.",
        "guidance": (
            "Because attenuated aerosol and cloud backscatter spans many decades of positive dynamic range, configure a relative-error tolerance "
            "paired with a strictly positive physical range clamp rather than a uniform additive step, which would either erase thin aerosol "
            "layers or overspend bits on bright liquid cloud bases. Declare clear-sky extinction dropouts as missing data."
        ),
    },
    "cloudnet_radar_z_2d": {
        "summary": "Millimeter-wavelength cloud radar reflectivity time-height curtain in logarithmic decibel units.",
        "guidance": (
            "Because reflectivity is already expressed on a logarithmic decibel scale, a uniform additive tolerance corresponds directly to "
            "constant fractional power uncertainty across drizzle and deep ice clouds. Declare clear-air hydrometeor-free gates as missing "
            "data so cloud-boundary sharp edges are isolated from empty sky."
        ),
    },
    "esa_worldcover_2d": {
        "summary": "Global high-resolution discrete land-cover classification map.",
        "guidance": (
            "Archive discrete thematic land-cover maps strictly losslessly; LPCodec automatically activates its chunk-level categorical "
            "dictionary and spatial neighbor-match predictor to exploit contiguous forest, cropland, urban, and water parcels while supporting "
            "fast regional tile reads without full-scene decompression."
        ),
    },
    "tropomi_co_2d": {
        "summary": "Spaceborne atmospheric carbon-monoxide total vertical column swath with per-pixel retrieval uncertainty.",
        "guidance": (
            "Supply the official per-pixel retrieval standard-error array as a companion uncertainty map and enforce a non-negative column "
            "clamp. Cloud-screened swath pixels should be marked as missing data, and subtractive dithering ensures regional emission-plume "
            "flux inversions and monthly gridded averages remain statistically unbiased."
        ),
    },
    "tropomi_co_qa_2d": {
        "summary": "Continuous retrieval quality-assurance score swath accompanying atmospheric trace-gas columns.",
        "guidance": (
            "Quality-assurance weights follow discrete retrieval-flag levels mixed with smooth viewing-geometry ramps; preserve them losslessly "
            "when downstream pipelines apply exact threshold cuts, or bound lossy error well inside the minimum decision-threshold spacing "
            "with a unit-interval physical range clamp."
        ),
    },
    "tropomi_co_ak_3d": {
        "summary": "Three-dimensional atmospheric trace-gas column averaging-kernel profiles across vertical layers.",
        "guidance": (
            "Keep the vertical-layer axis contiguous inside three-dimensional swath tiles so smooth vertical sensitivity profiles are predicted "
            "jointly with horizontal neighbors. A modest additive tolerance keeps forward-model inner products accurate while dramatically "
            "shrinking bulky auxiliary retrieval diagnostics."
        ),
    },
    "umbra_sar_slc_2d": {
        "summary": "Spotlight synthetic aperture radar complex single-look slant-range image.",
        "guidance": (
            "Pass complex radar imagery natively so real and imaginary quadrature components share common spatial tile framing and chunk-global "
            "dithering. Coherent interferometric phase differences and multi-look speckle averages require unbiased, spatially uncorrelated "
            "error across both components—avoid spatial wavelet or block transforms that introduce block phase jumps at chunk seams."
        ),
    },
    "aviris_cuprite_3d": {
        "summary": "Airborne visible-to-shortwave-infrared hyperspectral surface-reflectance cube.",
        "guidance": (
            "Order chunks so spectral wavelength bands sit inside sub-chunk tiles alongside local spatial patches, enabling cross-band "
            "reference scaling in lossless mode and per-band noise adaptation in lossy mode. Declare swath-border zero padding as missing "
            "data and calibrate per-band tolerances from laboratory radiometric noise curves so narrow mineral absorption features stay intact."
        ),
    },
    "era5_mslp_3d": {
        "summary": "Global atmospheric reanalysis mean sea-level pressure hourly fields with ensemble-spread uncertainty.",
        "guidance": (
            "Feed the reanalysis ensemble-spread field as a companion uncertainty map so synoptically calm subtropics and intense extratropical "
            "cyclones each receive physically matched precision. Subtractive dithering preserves geostrophic pressure-gradient and Laplacian "
            "vorticity derivatives without introducing contour terracing across latitude-longitude tiles."
        ),
    },
    "era5_precip_6hr_3d": {
        "summary": "Global reanalysis accumulated precipitation fields with skewed dry-to-intense-rain distribution.",
        "guidance": (
            "Enable exact zero preservation alongside a non-negative physical range clamp so dry grid cells remain strictly zero rather than "
            "acquiring tiny dithered drizzle, while wet convective and frontal cells receive unbiased error bounded by ensemble uncertainty."
        ),
    },
    "era5_sst_3d": {
        "summary": "Global reanalysis sea-surface temperature fields masked over continents with ensemble uncertainty.",
        "guidance": (
            "Declare continental land cells as missing data so coastal ocean pixels are never predicted across land discontinuities, and "
            "pair ensemble-spread uncertainty maps with subtractive dithering so marine heatwave trends and spatial front gradients remain "
            "unbiased across independent Zarr chunks."
        ),
    },
    "era5_u10_wind_3d": {
        "summary": "Global reanalysis near-surface zonal wind component with ensemble-spread uncertainty.",
        "guidance": (
            "Do not clamp signed wind components to positive ranges, and keep exact zero preservation disabled so winds crossing zero velocity "
            "stay statistically uniform without dead-zone bias. Chunk-global subtractive dithering keeps surface wind-curl and divergence "
            "fields free of artificial tile-border seams."
        ),
    },
    "goes18_abi_limb_3d": {
        "summary": "Geostationary thermal-infrared full-disk limb brightness radiance loop crossing deep space.",
        "guidance": (
            "Declare the off-Earth space fill value as missing data so the sharp planetary limb does not contaminate predictor weights on "
            "high-altitude cloud tops. Tile across consecutive scan times as well as image rows and columns to exploit rapid geostationary "
            "cadence, using sensor noise-equivalent radiance to set lossy tolerances."
        ),
    },
    "goes18_abi_rrqpe_3d": {
        "summary": "Geostationary satellite quantitative rainfall-rate estimation loop dominated by rain-free regions.",
        "guidance": (
            "Combine missing-data markers for off-disk pixels with exact zero preservation and a non-negative physical clamp so vast rain-free "
            "regions compress into compact zero masks while active storm cores maintain bounded, unbiased rain-rate accuracy for watershed "
            "accumulation totals."
        ),
    },
    "goes18_abi_radm_4d": {
        "summary": "Four-dimensional geostationary mesoscale multi-band radiance cube at rapid scan cadence.",
        "guidance": (
            "Group time, spectral channel, and local spatial patches within four-dimensional sub-chunks so cross-channel and frame-to-frame "
            "motion redundancy are captured simultaneously while allowing single-frame or regional byte-range reads. Declare saturated or "
            "off-disk fill integers as missing data."
        ),
    },
    "hsi_indian_pines_3d": {
        "summary": "Airborne agricultural and forest hyperspectral radiance cube across contiguous wavelength channels.",
        "guidance": (
            "Keep contiguous spectral bands inside the sub-chunk tile shape so inter-band correlation sharply reduces residual entropy in "
            "both lossless and bounded-error modes, and enforce a non-negative radiance clamp when archiving calibrated positive radiance units."
        ),
    },
    "hsi_paviau_3d": {
        "summary": "High-spatial-resolution urban airborne hyperspectral reflectance cube.",
        "guidance": (
            "Balance spatial and spectral sub-chunk extents so sharp urban roof/road edges adapt locally while strong visible-near-infrared "
            "band correlation is exploited across channels. Subtractive dithering avoids spectral angle distortion and spatial chunk seams "
            "when generating true-color or false-color composites."
        ),
    },
    "hsi_salinas_3d": {
        "summary": "Irrigated-valley agricultural hyperspectral reflectance cube with homogeneous field parcels.",
        "guidance": (
            "Homogeneous crop parcels paired with dense spectral sampling yield strong multi-dimensional predictability; use laboratory "
            "spectrometer signal-to-noise curves to set per-channel uncertainty maps so noisy water-vapor absorption bands do not dominate "
            "archive storage volume."
        ),
    },
    "itslive_glacier_vel_3d": {
        "summary": "Multi-decade satellite-derived glacier ice-surface velocity time series with per-pair error maps.",
        "guidance": (
            "Pass the official per-observation velocity error cube directly as the companion uncertainty map and declare missing-correlation "
            "snow/cloud dropouts as missing data. Subtractive dithering preserves multi-year ice-acceleration regressions without biasing "
            "slow interior ice-sheet flow."
        ),
    },
    "noaa_oisst_3d": {
        "summary": "Daily global interpolated sea-surface temperature archive in scaled integer hundredths of a degree.",
        "guidance": (
            "Pass the companion interpolation error grid scaled to the same integer units as the temperature array, and declare the land "
            "fill integer as missing data. Subtractive dithering prevents coarse integer rounding steps from creating artificial isotherm "
            "contours in climatological anomalies."
        ),
    },
    "noaa_ssh_sla_3d": {
        "summary": "Multi-mission gridded sea-level anomaly double-precision ocean topography cube.",
        "guidance": (
            "Double-precision sea-level grids often carry far more mantissa bits than altimeter mapping accuracy warrants; declare land "
            "not-a-number cells as missing data and either compress losslessly via floating-point exponent/mantissa squeezing or apply a "
            "physical millimeter-scale additive bound with subtractive dithering so geostrophic eddy currents remain seam-free."
        ),
    },
    "cmip6_ocean_thetao_4d": {
        "summary": "Four-dimensional coupled climate-model ocean potential temperature across time, depth, latitude, and longitude.",
        "guidance": (
            "Include vertical depth, horizontal space, and time inside four-dimensional Zarr chunks while sizing sub-chunks to support fast "
            "single-depth-slice or single-basin reads. Prefer subtractive-dithered bounded-error compression over raw mantissa bit-rounding "
            "so deep-ocean abyssal warming trends stay completely free of truncation bias."
        ),
    },
    "cmip6_ocean_thetao_bitround_4d": {
        "summary": "Pre-bit-rounded four-dimensional climate-model ocean temperature grid.",
        "guidance": (
            "When ingesting archives whose trailing floating-point mantissa bits were already zeroed upstream, archive them in lossless mode: "
            "LPCodec automatically strips zeroed low-order mantissa bits before multi-dimensional integer prediction, outperforming generic "
            "byte-shuffle compressors without compounding rounding error a second time."
        ),
    },
    "cris_fs_lwir_4d": {
        "summary": "Spaceborne Fourier-transform infrared sounder longwave spectral radiance interferometric channels.",
        "guidance": (
            "Tile across interferometer spectral channels and scan fields-of-view, and supply the official instrument noise-equivalent "
            "spectral radiance profile across channels so noisy band edges and clean window channels are quantized to uniform signal-to-noise "
            "fidelity for numerical weather assimilation."
        ),
    },
    "cris_fs_swir_4d": {
        "summary": "Spaceborne Fourier-transform sounder shortwave-infrared spectral radiance cube with photon-plus-readout noise.",
        "guidance": (
            "Pair the instrument noise-equivalent radiance curve with a non-negative physical clamp on calibrated radiances, keeping "
            "subtractive dithering enabled so assimilated brightness-temperature Jacobians and trace-gas retrievals see white, zero-mean "
            "radiometric error."
        ),
    },
    "wb2_ifs_ens_5d": {
        "summary": "Five-dimensional numerical weather forecast ensemble array spanning member, lead time, level, latitude, and longitude.",
        "guidance": (
            "LPCodec natively compresses five-dimensional arrays without flattening axes: keep ensemble member, forecast step, pressure level, "
            "and horizontal grid dimensions explicit so sub-chunk correlation probing exploits cross-member and vertical coherence while "
            "retaining independent partial reads of individual forecast members."
        ),
    },

    # --- 2. Satellite Image Time Series & Land-Cover Monitoring (sits) ---
    "hls_s30_fmask_3d": {
        "summary": "Harmonized optical satellite cloud, shadow, snow, water, and aerosol bit-packed quality mask stack.",
        "guidance": (
            "Always archive quality-assurance bitmasks strictly losslessly so bit-flag tests remain exact. LPCodec detects the compact set "
            "of active flag combinations per tile and applies three-dimensional spatiotemporal categorical neighbor prediction across "
            "persistent water bodies and moving cloud decks."
        ),
    },
    "usda_cdl_crops_3d": {
        "summary": "Multi-year national agricultural cropland data layer discrete crop-type classification stack.",
        "guidance": (
            "Archive annual crop-type classification stacks strictly losslessly with the background border code declared as missing or "
            "categorical. Three-dimensional categorical coding exploits both spatial field homogeneity and multi-year crop-rotation persistence "
            "while allowing fast county-level byte-range extraction."
        ),
    },
    "hls_s30_ard_4d": {
        "summary": "Analysis-ready multi-band optical surface-reflectance time series with frequent cloud and swath gaps.",
        "guidance": (
            "Declare the integer fill value for cloud-masked and out-of-swath pixels as missing data and enforce non-negative reflectance "
            "bounds. Sub-chunking across time, spectral band, and local spatial blocks lets clear-sky phenology trajectories compress "
            "tightly while supporting both regional map reads and point pixel-history queries."
        ),
    },
    "hls_s30_sits_4d": {
        "summary": "Dense multi-season optical surface-reflectance time series containing natural cloud dropouts.",
        "guidance": (
            "Retain native cloud-gap fill markers as missing data rather than pre-interpolating gaps before archival, and apply radiometric "
            "uncertainty bounds with subtractive dithering so downstream vegetation-index harmonic fits weight only genuine observations "
            "without quantization stair-stepping."
        ),
    },
    "hls_s30_sits_clear_4d": {
        "summary": "Cloud-free multi-temporal optical surface-reflectance stack over agricultural and natural landscapes.",
        "guidance": (
            "On cloud-screened analysis cubes, size sub-chunk tiles across temporal revisits, spectral bands, and spatial patches so seasonal "
            "reflectance evolution and visible-to-infrared band ratios are predicted jointly, with chunk-global dithering preventing "
            "tile-boundary seams in mosaic composites."
        ),
    },
    "sentinel1_rtc_4d": {
        "summary": "Radiometrically terrain-corrected dual-polarization radar backscatter time series.",
        "guidance": (
            "Linear-power radar terrain-corrected backscatter exhibits multiplicative speckle across several decades of dynamic range; configure "
            "a relative-error tolerance with a strictly positive clamp and radar shadow/layover not-a-number masking so dark calm water and "
            "bright urban/mountain returns retain uniform decibel accuracy."
        ),
    },
    "sentinel2_l2a_4d": {
        "summary": "Multi-temporal ten-meter optical surface-reflectance cube with zero no-data swath margins.",
        "guidance": (
            "Declare zero swath-margin fill values as missing data (or list special scene-classification integers as lossless categorical "
            "values if mixed in-band) and enforce non-negative surface reflectance bounds. Subtractive dithering eliminates false contour "
            "banding over coastal water and smooth desert or snow scenes while keeping four-dimensional chunks seam-free."
        ),
    },

    # --- 3. Astrophysics, Heliophysics, Cosmology & Interferometry (astrophysics) ---
    "ligo_gw150914_strain_1d": {
        "summary": "Laser interferometer gravitational-wave strain time series dominated by steep seismic and quantum noise walls.",
        "guidance": (
            "Archive calibrated strain losslessly for primary event catalogs, or set additive error bounds well below the interferometer "
            "in-band strain noise floor with subtractive dithering for bulk auxiliary channels—guaranteeing that matched-filter template "
            "cross-correlations suffer zero waveform phase or amplitude bias."
        ),
    },
    "tess_wasp18b_lc_1d": {
        "summary": "Space-telescope exoplanet transit photometric flux light curve with per-cadence photon-shot uncertainty.",
        "guidance": (
            "Pass the pipeline's per-cadence photometric uncertainty column as a companion error map and declare momentum-dump or safe-mode "
            "gaps as missing data. Subtractive dithering is essential here so phase-folded secondary-eclipse and transit-depth averages "
            "converge as the inverse square root of stacked transits without quantization plateaus."
        ),
    },
    "wmap_cmb_healpix_1d": {
        "summary": "Full-sky cosmic microwave background temperature anisotropy map in nested spherical pixelation with hit-count noise.",
        "guidance": (
            "Keep spherical sky maps in nested hierarchical pixel order so consecutive one-dimensional indices trace spatially local sky "
            "patches, and supply the per-pixel radiometer noise derived from observation hit counts as the companion uncertainty map so "
            "ecliptic-pole deep fields keep higher precision than lightly scanned ecliptic-plane pixels."
        ),
    },
    "chime_frb_waterfall_2d": {
        "summary": "Radio-telescope fast radio burst dynamic spectrum across frequency channels and millisecond time samples.",
        "guidance": (
            "Declare radio-frequency-interference excised channels as missing data and tile across both frequency and arrival time so "
            "dispersed broadband sweeps remain locally coherent. Subtractive dithering preserves coherent dedispersion signal-to-noise "
            "when summing across hundreds of frequency channels to detect faint sub-threshold bursts."
        ),
    },
    "desi_galaxy_spectra_2d": {
        "summary": "Multiplexed fiber-fed optical galaxy spectra paired with inverse-variance sky-and-readout noise arrays.",
        "guidance": (
            "Convert each spectrum's official inverse-variance array into a per-wavelength standard-error map (masking zero-weight skylines "
            "and cosmic-ray hits as missing data) so noisy night-sky emission lines are quantized coarsely while continuum and faint emission "
            "lines retain full redshift-fitting precision."
        ),
    },
    "jwst_smacs0723_nircam_3d": {
        "summary": "Deep space-telescope near-infrared multi-filter galaxy-cluster image mosaic with Poisson-plus-readout error maps.",
        "guidance": (
            "Pass the pipeline's combined readout-plus-photon uncertainty map directly so ultra-faint sky background and bright galaxy cores "
            "each match detector statistics. Chunk-global subtractive dithering guarantees that aperture photometry and weak-lensing galaxy "
            "shape moments remain completely unbiased and free of tile-border artifacts."
        ),
    },
    "jwst_stephans_quintet_ifu_3d": {
        "summary": "Mid-infrared integral-field spectroscopic cube with spatial sky axes, wavelength axis, and detector error cube.",
        "guidance": (
            "Include wavelength and both sky axes in three-dimensional tiles, mask off-slice detector borders as missing data, and drive "
            "lossy tolerances from the pipeline's three-dimensional uncertainty cube so shock-excited molecular emission lines and faint "
            "intergalactic continuum retain unbiased line-flux integrals."
        ),
    },
    "alma_antennae_vis_4d": {
        "summary": "Millimeter radio-interferometer complex visibility measurements with per-baseline thermal weights.",
        "guidance": (
            "Pass complex visibilities natively alongside a per-visibility thermal standard-error map derived from the interferometer weight "
            "spectrum. Because aperture-synthesis imaging performs massive weighted Fourier sums over millions of visibilities, unbiased "
            "subtractive dithering is critical to prevent ghost sources or dynamic-range floors in synthesized sky maps."
        ),
    },
    "sdo_hmi_bvec_4d": {
        "summary": "Spaceborne solar photospheric vector magnetic-field time series with inversion uncertainty maps.",
        "guidance": (
            "Supply the Milne-Eddington spectropolarimetric inversion uncertainty cube as a companion error map and mark off-limb zero pixels "
            "as missing data. Subtractive dithering preserves magnetic flux conservation and spatial curl calculations used to monitor "
            "coronal flare energy buildup."
        ),
    },

    # --- 4. Medical Volumetric Radiology & Magnetic Resonance (medical) ---
    "silesia_xray_2d": {
        "summary": "High-bit-depth projection medical radiograph with smooth anatomical attenuation gradients.",
        "guidance": (
            "For primary clinical diagnostic archives, operate in strictly verified lossless mode so every detector count is bit-exact. "
            "For research cohort training or rapid teleradiology previews, enforce a non-negative intensity clamp and calibrate tolerances "
            "to detector quantum noise with subtractive dithering to prevent false Mach-band contours in soft tissue."
        ),
    },
    "medical_ct_abdo_3d": {
        "summary": "Three-dimensional abdominal computed tomography volume in calibrated Hounsfield attenuation units.",
        "guidance": (
            "Declare the outside-field-of-view scanner padding marker as missing data; LPCodec automatically protects valid low-density lung "
            "and air voxels whose quantized values might otherwise collide with the adjacent padding marker. Use lossless storage for primary "
            "clinical records, or sub-Hounsfield quantum-noise bounds with three-dimensional tiling for large research biobanks."
        ),
    },
    "mri_kspace_complex_3d": {
        "summary": "Raw multi-coil magnetic resonance complex Fourier-space acquisition volume.",
        "guidance": (
            "Archive complex coil measurements natively across coil, readout, and phase-encode dimensions, calibrating additive tolerances "
            "from receiver thermal noise measured in outer Fourier corners. Because image reconstruction applies an inverse Fourier transform "
            "across the entire acquisition grid, white zero-mean dithered error translates cleanly into uniform thermal background noise "
            "without spatial aliasing rings."
        ),
    },
    "openneuro_mri_t1w_3d": {
        "summary": "Three-dimensional structural brain magnetic resonance volume with skull-stripped or air background zeros.",
        "guidance": (
            "Declare zero air/background voxels outside the head mask as missing data and enforce non-negative magnitude bounds. Isotropic "
            "three-dimensional sub-chunk tiles support fast axial, sagittal, and coronal viewer slicing while keeping cortical gray-white "
            "matter boundary gradients free of block artifacts."
        ),
    },
    "openneuro_mri_t2star_complex_3d": {
        "summary": "Complex susceptibility-weighted brain magnetic resonance volume combining magnitude and phase.",
        "guidance": (
            "Compress complex volumetric reconstructions natively rather than splitting magnitude and wrapped phase into separate files, "
            "avoiding artificial phase-wrap cliffs that defeat spatial predictors and ensuring quantitative susceptibility mapping sees "
            "isotropic, unbiased complex thermal error."
        ),
    },
    "silesia_mr_3d": {
        "summary": "Multi-slice clinical magnetic resonance image stack.",
        "guidance": (
            "Include through-plane slices alongside in-plane rows and columns in three-dimensional sub-chunks so anatomical continuity "
            "between adjacent slices boosts lossless and near-lossless ratios while allowing single-slice retrieval for radiology viewers."
        ),
    },
    "totalseg_ct_organs_3d": {
        "summary": "Three-dimensional multi-organ anatomical segmentation mask volume over human computed tomography.",
        "guidance": (
            "Always store anatomical organ label masks strictly losslessly. LPCodec's chunk-level categorical dictionary and three-dimensional "
            "causal neighbor-match predictor compress hundreds of sparse organ identifiers per scan into tiny byte-aligned tiles with instant "
            "bounding-box organ queries."
        ),
    },
    "openneuro_fmri_bold_4d": {
        "summary": "Four-dimensional blood-oxygen-level-dependent functional neuroimaging brain time series.",
        "guidance": (
            "Keep repetition-time frames and three-dimensional brain voxels together in four-dimensional tiles with out-of-brain zeros "
            "declared as missing data. Temporal physiological fluctuations ride atop a nearly static anatomical baseline, so four-dimensional "
            "prediction dramatically outperforms frame-by-frame three-dimensional compression while subtractive dithering preserves voxelwise "
            "general-linear-model activation statistics."
        ),
    },

    # --- 5. Bioimaging, Volume Electron Microscopy & X-Ray Light Sources (microscopy) ---
    "allen_brain_ccfv3_3d": {
        "summary": "Whole-brain three-dimensional hierarchical anatomical atlas parcellation with wide integer region identifiers.",
        "guidance": (
            "Store brain-atlas ontology identifiers strictly losslessly; even when region labels are sparse thirty-two-bit ontology integers, "
            "LPCodec maps active labels per chunk and per sub-chunk into compact local indices with three-dimensional boundary prediction, "
            "enabling rapid sub-volume coordinate lookups."
        ),
    },
    "emdb_cryoem_map_3d": {
        "summary": "Three-dimensional cryogenic electron-microscopy macromolecular electrostatic potential density map.",
        "guidance": (
            "Tile isotropically across all three spatial axes and calibrate lossy tolerances from the solvent-shell noise floor outside the "
            "macromolecular envelope. Subtractive dithering preserves Fourier-shell-correlation resolution curves and atomic model refinement "
            "densities without smoothing side-chain peaks."
        ),
    },
    "janelia_fibsem_3d": {
        "summary": "Isotropic nanometer-resolution focused-ion-beam scanning electron microscopy connectomics volume.",
        "guidance": (
            "Use isotropic three-dimensional sub-chunks aligned with octree visualization bricks so interactive connectomics proofreading "
            "and automated synapse/membrane neural networks can fetch arbitrary sub-volumes directly. Subtractive dithering calibrated to "
            "electron-detector shot noise avoids membrane blurring and chunk-border discontinuities that break three-dimensional axon tracing."
        ),
    },
    "janelia_organelle_seg_3d": {
        "summary": "Dense multi-class subcellular organelle segmentation volume derived from volume electron microscopy.",
        "guidance": (
            "Archive subcellular organelle class maps strictly losslessly so thin endoplasmic-reticulum sheets and mitochondrial cristae "
            "never suffer morphological erosion; three-dimensional categorical neighbor coding exploits local organelle continuity."
        ),
    },
    "cells3d_confocal_4d": {
        "summary": "Four-dimensional dual-channel fluorescence confocal microscopy stack across focal planes and dye channels.",
        "guidance": (
            "Enforce a non-negative detector count clamp and combine focal depth, fluorescence channel, and lateral coordinates inside "
            "four-dimensional tiles. For photon-limited fluorescence stacks with bright labeled nuclei over dark cytoplasm, read-plus-shot-noise "
            "tolerances preserve dim membrane structures while compressing noisy bright puncta efficiently."
        ),
    },
    "exafel_diffraction_4d": {
        "summary": "X-ray free-electron laser serial crystallography multi-panel detector frames with sparse Bragg peaks.",
        "guidance": (
            "Tile across detector panel rows and columns with a non-negative ADU clamp. Calibrate tolerances to detector dark-pedestal "
            "readout noise (or enable read-plus-shot photon scaling) so background scattering rings compress heavily while sharp high-intensity "
            "Bragg diffraction spots remain quantitatively unbiased for structure-factor integration."
        ),
    },

    # --- 6. Geophysics, Seismology & Ocean Acoustics (geophysics) ---
    "mbari_hydrophone_1d": {
        "summary": "Continuous deep-ocean cabled observatory broadband hydrophone acoustic pressure stream.",
        "guidance": (
            "Partition continuous twenty-four-bit-in-thirty-two-bit hydrophone streams into multi-second sub-chunks for low-latency time-window "
            "retrieval. When archiving at ambient ocean-noise tolerances, subtractive dithering guarantees flat spectral noise floors without "
            "harmonic distortion spurs in whale-call spectrograms or ship-noise power spectra."
        ),
    },
    "porotomo_das_2d": {
        "summary": "Geothermal field distributed acoustic sensing fiber-optic strain-rate array across channels and time.",
        "guidance": (
            "Tile jointly across adjacent fiber gauge channels and time samples so propagating seismic wavefronts are predicted across both "
            "space and time. Maintain unbiased subtractive dithering at optical interrogator floor tolerances so cross-channel seismic "
            "interferometry and beamforming stacks gain full square-root-of-channels array processing sensitivity."
        ),
    },

    # --- 7. Biodiversity Passive Acoustic Monitoring & Studio Audio (audio) ---
    "pam_audiomoth_bird_1d": {
        "summary": "Autonomous forest biodiversity recorder audible-band avian soundscape waveform.",
        "guidance": (
            "On battery-powered field recorders using `LPCodec-Micro` or archive servers ingesting multi-terabyte ecoacoustic deployments, "
            "lossless mode preserves exact waveforms while ambient-preamp-floor dithered tolerances shrink long quiet intervals without "
            "introducing spectral bird-call artifacts or frame-boundary clicks."
        ),
    },
    "pam_bat_ultrasound_1d": {
        "summary": "High-sample-rate ultrasonic passive acoustic recording capturing frequency-modulated bat echolocation calls.",
        "guidance": (
            "Ultrasonic sampling rates produce vast predominantly thermal-noise streams punctuated by brief, high-slew-rate echolocation "
            "chirps; second-order linear prediction tracks narrowband chirp sweeps cleanly while subtractive dithering at microphone thermal "
            "noise preserves spectrogram call-onset timing and harmonic ratios."
        ),
    },
    "xiph_ed_audio_mono_1d": {
        "summary": "Reference monophonic studio audio waveform mixing dialogue, Foley effects, and music.",
        "guidance": (
            "Use lossless mode for archival master stems, or apply uniform subtractive dithering when bit-rate reduction without psychoacoustic "
            "filterbank pre-echo or block framing delay is desired."
        ),
    },
    "xiph_ed_audio_stereo_2d": {
        "summary": "Interleaved stereophonic waveform exhibiting strong left-right inter-channel coherence.",
        "guidance": (
            "Keep the two-element stereo channel axis together with sample time so LPCodec exploits inter-channel mid/side correlation "
            "alongside temporal waveform prediction within each byte-aligned audio tile."
        ),
    },

    # --- 8. High-Performance Direct Numerical Simulations (simulation) ---
    "miranda_density_3d": {
        "summary": "Double-precision hydrodynamics Rayleigh-Taylor instability fluid-density simulation volume.",
        "guidance": (
            "Tile isotropically in three dimensions and enforce physical density bounds matching the two-fluid extremes. Subtractive-dithered "
            "error control guarantees strict pointwise error bounds across sharp mixing-layer interfaces without Gibbs oscillatory ringing "
            "that violates positivity or conservation diagnostics."
        ),
    },
    "nyx_baryon_density_3d": {
        "summary": "Cosmological hydrodynamics baryon overdensity volume spanning underdense cosmic voids and dense filaments.",
        "guidance": (
            "Because cosmological baryon density spans many orders of magnitude from deep voids to collapsed halos, always pair a relative-error "
            "tolerance with a strictly positive physical clamp so void Lyman-alpha forest statistics and halo mass profiles both maintain "
            "bounded fractional accuracy."
        ),
    },

    # --- 9. Environmental Station & Sensor Telemetry Columns (tabular) ---
    "pco_airq_kafkats_1d": {
        "summary": "Sixty-four-bit message-broker ingestion timestamps from multi-sensor environmental telemetry.",
        "guidance": (
            "Always compress event and ingestion timestamps strictly losslessly; first-order differencing inside LPCodec reduces monotonic "
            "millisecond clock increments to tiny jitter residuals while allowing direct indexed time-slice lookups."
        ),
    },
    "pco_airq_timestamp_1d": {
        "summary": "Sixty-four-bit sensor-originating measurement clock column with periodic sampling cadence.",
        "guidance": (
            "Keep sensor clock columns strictly lossless; LPCodec automatically exploits near-constant sampling intervals and integer "
            "greatest-common-divisor tick multiples without custom schema configuration."
        ),
    },
    "pco_airq_p03_1d": {
        "summary": "Optical particle-counter ultra-fine count column from stationary air-quality monitoring.",
        "guidance": (
            "Enforce a non-negative integer count clamp; compress losslessly for regulatory reporting, or use Poisson counting-noise bounds "
            "with subtractive dithering on high-rate edge sensor streams (including multiplexed multi-sensor struct wrappers on microcontrollers)."
        ),
    },
    "pco_airq_pm25_1d": {
        "summary": "Particulate-matter mass-concentration sensor telemetry column exhibiting long clean baselines and smoke spikes.",
        "guidance": (
            "Enable a non-negative physical concentration clamp (and exact zero preservation if zero denotes below-detection-limit clean air) "
            "so long baseline runs compress tightly while transient wildfire or traffic plumes retain full peak fidelity."
        ),
    },

    # --- 10. Planetary Geospatial Foundation-Model Embeddings (embeddings) ---
    "tessera_scales_3d": {
        "summary": "Per-pixel positive normalization scale maps accompanying quantized geospatial foundation-model embeddings.",
        "guidance": (
            "Because every embedding channel at a pixel is multiplied by its scale factor during dequantization, archive scale maps either "
            "losslessly or under a tight relative-error tolerance with zero no-data masking and strictly positive clamping on valid land/ocean "
            "pixels so vector norms never drift."
        ),
    },
    "tessera_embeddings_4d": {
        "summary": "Quantized signed-byte geospatial foundation-model feature embeddings across latent channels and spatial tiles.",
        "guidance": (
            "Keep spatial tile height and width large inside each Zarr chunk while letting LPCodec size sub-chunks automatically: learned "
            "latent channels are nearly orthogonal across channels yet remain spatially smooth across neighboring land parcels, and "
            "subtractive dithering preserves unbiased cosine-similarity and linear-probe downstream accuracy."
        ),
    },
    "tessera_v2_matryoshka_4d": {
        "summary": "Floating-point nested-prefix Matryoshka geospatial embeddings where early channels carry nested coarse-to-fine energy.",
        "guidance": (
            "Construct a per-channel companion uncertainty map weighted inversely by nested prefix importance so leading Matryoshka dimensions "
            "used by lightweight downstream searches retain tight precision while tail refinement channels compress aggressively—and store "
            "leading channel slices in separate or prefix-accessible sub-chunks for partial-prefix reads."
        ),
    },
    "tessera_v2_matryoshka_int8_4d": {
        "summary": "Signed-byte pre-quantized nested-prefix Matryoshka geospatial foundation-model embeddings.",
        "guidance": (
            "Pair prefix-weighted per-channel tolerances with LPCodec's per-slice step-scale adaptation so variable bit allocation across "
            "early versus late Matryoshka channels is achieved directly on integer feature maps without re-projecting to floating point."
        ),
    },
}
