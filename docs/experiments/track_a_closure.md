# `LPCodecD` Track A Closure Study: Unified Chunk-Global `ChunkLossySpec`, $C^0$ Shot-Noise Companding & Escape Refinement

- **Host:** `Intel(R) Core(TM) Ultra 5 125H (18 logical CPUs, x86_64) | Ubuntu 26.04.1 LTS (kernel 7.0.0-43-generic) | 61 GiB RAM`
- **Reproduce:** `cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode track-a --json-out docs/experiments/track_a_closure.json --markdown-out docs/experiments/track_a_closure.md`

## 1. Multi-Scale (`16,384` / `2,048` / `512` Tiles) Evaluation Across All 30 `sigma/` Datasets

| Subset | Tier | Tile Scale | `FlatChunk` (`GVOL` / gm) | `LPCodec1` Per-Subchunk (`GVOL` / gm) | **`LPCodecD` `ChunkLossySpec`** (`GVOL` / gm) | W / T / L vs `LPCodec1` | Mean Spec `b/el` |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| `all_30_sigma` | `pm_0.25_sigma` | `16384` | `3.87×` (`5.50×`) | `4.21×` (`5.82×`) | **`5.52×` (`6.50×`)** | `26W / 1T / 3L` | `0.0103` |
| `spatial_17` | `pm_0.25_sigma` | `16384` | `4.04×` (`7.54×`) | `4.44×` (`7.82×`) | **`6.46×` (`8.64×`)** | `14W / 0T / 3L` | `0.0181` |
| `perslice_13` | `pm_0.25_sigma` | `16384` | `3.59×` (`3.64×`) | `3.82×` (`3.96×`) | **`4.30×` (`4.48×`)** | `12W / 1T / 0L` | `0.0000` |
| `all_30_sigma` | `pm_0.25_sigma` | `2048` | `3.84×` (`5.44×`) | `4.19×` (`5.65×`) | **`5.50×` (`6.44×`)** | `28W / 0T / 2L` | `0.0103` |
| `spatial_17` | `pm_0.25_sigma` | `2048` | `4.04×` (`7.51×`) | `4.72×` (`7.81×`) | **`6.59×` (`8.64×`)** | `15W / 0T / 2L` | `0.0181` |
| `perslice_13` | `pm_0.25_sigma` | `2048` | `3.51×` (`3.57×`) | `3.45×` (`3.70×`) | **`4.17×` (`4.38×`)** | `13W / 0T / 0L` | `0.0000` |
| `all_30_sigma` | `pm_0.25_sigma` | `512` | `3.68×` (`5.19×`) | `3.80×` (`4.90×`) | **`5.21×` (`6.12×`)** | `30W / 0T / 0L` | `0.0103` |
| `spatial_17` | `pm_0.25_sigma` | `512` | `3.89×` (`7.18×`) | `4.33×` (`6.65×`) | **`6.24×` (`8.23×`)** | `17W / 0T / 0L` | `0.0181` |
| `perslice_13` | `pm_0.25_sigma` | `512` | `3.33×` (`3.39×`) | `3.07×` (`3.29×`) | **`3.95×` (`4.16×`)** | `13W / 0T / 0L` | `0.0000` |
| `all_30_sigma` | `pm_0.50_sigma` | `16384` | `4.63×` (`6.64×`) | `4.91×` (`7.06×`) | **`6.85×` (`8.17×`)** | `28W / 0T / 2L` | `0.0103` |
| `spatial_17` | `pm_0.50_sigma` | `16384` | `4.86×` (`9.15×`) | `5.06×` (`9.40×`) | **`8.00×` (`10.74×`)** | `15W / 0T / 2L` | `0.0182` |
| `perslice_13` | `pm_0.50_sigma` | `16384` | `4.26×` (`4.36×`) | `4.64×` (`4.86×`) | **`5.38×` (`5.72×`)** | `13W / 0T / 0L` | `0.0001` |
| `all_30_sigma` | `pm_0.50_sigma` | `2048` | `4.62×` (`6.55×`) | `4.85×` (`6.75×`) | **`6.79×` (`8.05×`)** | `28W / 1T / 1L` | `0.0103` |
| `spatial_17` | `pm_0.50_sigma` | `2048` | `4.92×` (`9.12×`) | `5.42×` (`9.33×`) | **`8.13×` (`10.72×`)** | `15W / 1T / 1L` | `0.0182` |
| `perslice_13` | `pm_0.50_sigma` | `2048` | `4.14×` (`4.25×`) | `4.04×` (`4.42×`) | **`5.16×` (`5.53×`)** | `13W / 0T / 0L` | `0.0001` |
| `all_30_sigma` | `pm_0.50_sigma` | `512` | `4.40×` (`6.21×`) | `4.33×` (`5.67×`) | **`6.36×` (`7.56×`)** | `30W / 0T / 0L` | `0.0103` |
| `spatial_17` | `pm_0.50_sigma` | `512` | `4.70×` (`8.65×`) | `4.91×` (`7.71×`) | **`7.61×` (`10.10×`)** | `17W / 0T / 0L` | `0.0182` |
| `perslice_13` | `pm_0.50_sigma` | `512` | `3.91×` (`4.02×`) | `3.52×` (`3.79×`) | **`4.83×` (`5.18×`)** | `13W / 0T / 0L` | `0.0001` |
| `all_30_sigma` | `pm_1.00_sigma` | `16384` | `5.53×` (`8.09×`) | `5.80×` (`8.66×`) | **`8.53×` (`10.47×`)** | `28W / 1T / 1L` | `0.0137` |
| `spatial_17` | `pm_1.00_sigma` | `16384` | `5.83×` (`11.34×`) | `5.93×` (`11.57×`) | **`9.86×` (`13.63×`)** | `15W / 1T / 1L` | `0.0241` |
| `perslice_13` | `pm_1.00_sigma` | `16384` | `5.02×` (`5.20×`) | `5.58×` (`5.92×`) | **`6.78×` (`7.41×`)** | `13W / 0T / 0L` | `0.0001` |
| `all_30_sigma` | `pm_1.00_sigma` | `512` | `5.21×` (`7.47×`) | `4.98×` (`6.62×`) | **`7.73×` (`9.47×`)** | `30W / 0T / 0L` | `0.0137` |
| `spatial_17` | `pm_1.00_sigma` | `512` | `5.62×` (`10.58×`) | `5.66×` (`9.05×`) | **`9.16×` (`12.63×`)** | `17W / 0T / 0L` | `0.0241` |
| `perslice_13` | `pm_1.00_sigma` | `512` | `4.57×` (`4.74×`) | `4.03×` (`4.41×`) | **`5.94×` (`6.50×`)** | `13W / 0T / 0L` | `0.0001` |
| `all_30_sigma` | `vq_crossover` | `16384` | `7.78×` (`12.24×`) | `7.83×` (`12.21×`) | **`13.28×` (`16.48×`)** | `29W / 0T / 1L` | `0.0140` |
| `spatial_17` | `vq_crossover` | `16384` | `7.66×` (`16.62×`) | `7.58×` (`16.13×`) | **`14.46×` (`20.93×`)** | `16W / 0T / 1L` | `0.0247` |
| `perslice_13` | `vq_crossover` | `16384` | `8.01×` (`8.20×`) | `8.36×` (`8.48×`) | **`11.46×` (`12.05×`)** | `13W / 0T / 0L` | `0.0001` |
| `all_30_sigma` | `vq_crossover` | `512` | `7.17×` (`10.75×`) | `6.31×` (`8.45×`) | **`11.28×` (`13.76×`)** | `30W / 0T / 0L` | `0.0140` |
| `spatial_17` | `vq_crossover` | `512` | `7.31×` (`14.79×`) | `6.98×` (`11.46×`) | **`12.93×` (`18.21×`)** | `17W / 0T / 0L` | `0.0247` |
| `perslice_13` | `vq_crossover` | `512` | `6.93×` (`7.09×`) | `5.32×` (`5.68×`) | **`9.05×` (`9.54×`)** | `13W / 0T / 0L` | `0.0001` |

## 2. Sub-Chunk Boundary Variance Jumps (`Quant RMS Jump`), Seam `BGER`, & `AC₁` (`±0.50σ`)

| Dataset | Tile Scale | Method | Ratio | Spec (`b/el`) | `max(∣e∣/e_max)` | Violations | `norm AC₁` | `Corr(X, E)` | **Tile-Border RMS Jump** | `Seam BGER` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `argo_socean_temp_2d` | `16384` | `LPCodec1-PerSubchunk` | `9.39×` | `0.0000` | `0.996×` | `0` | `+0.0022` | `-0.0037` | **`1.055×`** | `1.016` |
| `argo_socean_temp_2d` | `16384` | `LPCodecD (FloatAbsUniform)` | `9.56×` | `0.0003` | `1.000×` | `0` | `-0.0061` | `+0.0033` | **`1.117×`** | `1.033` |
| `cloudnet_radar_z_2d` | `16384` | `LPCodec1-PerSubchunk` | `18.14×` | `0.0000` | `0.995×` | `0` | `-0.0005` | `+0.0015` | **`4.837×`** | `1.050` |
| `cloudnet_radar_z_2d` | `16384` | `LPCodecD (SmoothKnotFloat)` | `21.02×` | `0.0265` | `0.999×` | `0` | `-0.0023` | `+0.0002` | **`1.288×`** | `0.998` |
| `tropomi_co_2d` | `16384` | `LPCodec1-PerSubchunk` | `9.98×` | `0.0000` | `0.978×` | `0` | `-0.0050` | `+0.0041` | **`1.199×`** | `0.954` |
| `tropomi_co_2d` | `16384` | `LPCodecD (SmoothKnotFloat)` | `11.51×` | `0.0695` | `0.993×` | `0` | `+0.0039` | `-0.0080` | **`1.099×`** | `0.974` |
| `emdb_cryoem_map_3d` | `16384` | `LPCodec1-PerSubchunk` | `10.30×` | `0.0000` | `0.988×` | `0` | `+0.0013` | `-0.0010` | **`1.087×`** | `0.986` |
| `emdb_cryoem_map_3d` | `16384` | `LPCodecD (SmoothKnotFloat)` | `11.85×` | `0.0065` | `1.000×` | `0` | `+0.0003` | `+0.0003` | **`1.029×`** | `0.996` |
| `jwst_smacs0723_nircam_3d` | `16384` | `LPCodec1-PerSubchunk` | `10.29×` | `0.0000` | `0.992×` | `0` | `-0.0018` | `-0.0001` | **`1.063×`** | `1.014` |
| `jwst_smacs0723_nircam_3d` | `16384` | `LPCodecD (ExactSlicesFloat)` | `10.24×` | `0.0002` | `0.988×` | `0` | `-0.0014` | `+0.0001` | **`1.035×`** | `1.013` |
| `noaa_oisst_3d` | `16384` | `LPCodec1-PerSubchunk` | `8.68×` | `0.0000` | `1.000×` | `0` | `-0.0003` | `-0.0006` | **`1.779×`** | `0.999` |
| `noaa_oisst_3d` | `16384` | `LPCodecD (ExactSlicesInt)` | `12.67×` | `0.0001` | `1.000×` | `0` | `-0.0006` | `-0.0002` | **`1.110×`** | `0.997` |
| `argo_socean_temp_2d` | `2048` | `LPCodec1-PerSubchunk` | `9.18×` | `0.0000` | `0.996×` | `0` | `-0.0020` | `+0.0037` | **`1.071×`** | `1.008` |
| `argo_socean_temp_2d` | `2048` | `LPCodecD (FloatAbsUniform)` | `9.72×` | `0.0003` | `1.000×` | `0` | `-0.0061` | `+0.0033` | **`1.123×`** | `0.998` |
| `cloudnet_radar_z_2d` | `2048` | `LPCodec1-PerSubchunk` | `19.11×` | `0.0000` | `0.996×` | `0` | `-0.0014` | `-0.0012` | **`4.542×`** | `1.035` |
| `cloudnet_radar_z_2d` | `2048` | `LPCodecD (SmoothKnotFloat)` | `20.90×` | `0.0265` | `0.999×` | `0` | `-0.0023` | `+0.0002` | **`1.288×`** | `1.003` |
| `tropomi_co_2d` | `2048` | `LPCodec1-PerSubchunk` | `10.61×` | `0.0000` | `0.990×` | `0` | `-0.0004` | `+0.0039` | **`1.878×`** | `1.003` |
| `tropomi_co_2d` | `2048` | `LPCodecD (SmoothKnotFloat)` | `11.62×` | `0.0695` | `0.993×` | `0` | `+0.0039` | `-0.0080` | **`1.155×`** | `0.970` |
| `emdb_cryoem_map_3d` | `2048` | `LPCodec1-PerSubchunk` | `11.52×` | `0.0000` | `0.995×` | `0` | `-0.0005` | `-0.0004` | **`1.417×`** | `1.002` |
| `emdb_cryoem_map_3d` | `2048` | `LPCodecD (SmoothKnotFloat)` | `13.08×` | `0.0065` | `1.000×` | `0` | `+0.0003` | `+0.0003` | **`1.020×`** | `0.997` |
| `jwst_smacs0723_nircam_3d` | `2048` | `LPCodec1-PerSubchunk` | `10.39×` | `0.0000` | `0.996×` | `0` | `-0.0009` | `+0.0001` | **`1.445×`** | `1.005` |
| `jwst_smacs0723_nircam_3d` | `2048` | `LPCodecD (ExactSlicesFloat)` | `11.60×` | `0.0002` | `0.988×` | `0` | `-0.0014` | `+0.0001` | **`1.044×`** | `1.000` |
| `noaa_oisst_3d` | `2048` | `LPCodec1-PerSubchunk` | `9.25×` | `0.0000` | `1.000×` | `0` | `-0.0002` | `-0.0000` | **`1.571×`** | `1.000` |
| `noaa_oisst_3d` | `2048` | `LPCodecD (ExactSlicesInt)` | `11.73×` | `0.0001` | `1.000×` | `0` | `-0.0006` | `-0.0002` | **`1.069×`** | `0.998` |
| `argo_socean_temp_2d` | `512` | `LPCodec1-PerSubchunk` | `7.89×` | `0.0000` | `0.996×` | `0` | `-0.0009` | `+0.0005` | **`1.240×`** | `1.000` |
| `argo_socean_temp_2d` | `512` | `LPCodecD (FloatAbsUniform)` | `9.38×` | `0.0003` | `1.000×` | `0` | `-0.0061` | `+0.0033` | **`1.279×`** | `1.002` |
| `cloudnet_radar_z_2d` | `512` | `LPCodec1-PerSubchunk` | `16.30×` | `0.0000` | `0.996×` | `0` | `+0.0008` | `+0.0015` | **`6.093×`** | `1.010` |
| `cloudnet_radar_z_2d` | `512` | `LPCodecD (SmoothKnotFloat)` | `19.41×` | `0.0265` | `0.999×` | `0` | `-0.0023` | `+0.0002` | **`1.301×`** | `0.996` |
| `tropomi_co_2d` | `512` | `LPCodec1-PerSubchunk` | `8.71×` | `0.0000` | `0.993×` | `0` | `+0.0023` | `-0.0006` | **`1.795×`** | `0.998` |
| `tropomi_co_2d` | `512` | `LPCodecD (SmoothKnotFloat)` | `10.98×` | `0.0695` | `0.993×` | `0` | `+0.0039` | `-0.0080` | **`1.262×`** | `1.013` |
| `emdb_cryoem_map_3d` | `512` | `LPCodec1-PerSubchunk` | `9.97×` | `0.0000` | `0.996×` | `0` | `-0.0010` | `-0.0001` | **`1.234×`** | `1.002` |
| `emdb_cryoem_map_3d` | `512` | `LPCodecD (SmoothKnotFloat)` | `12.42×` | `0.0065` | `1.000×` | `0` | `+0.0003` | `+0.0003` | **`1.020×`** | `0.999` |
| `jwst_smacs0723_nircam_3d` | `512` | `LPCodec1-PerSubchunk` | `8.53×` | `0.0000` | `0.995×` | `0` | `-0.0000` | `-0.0001` | **`1.490×`** | `0.999` |
| `jwst_smacs0723_nircam_3d` | `512` | `LPCodecD (ExactSlicesFloat)` | `11.12×` | `0.0002` | `0.988×` | `0` | `-0.0014` | `+0.0001` | **`1.044×`** | `0.999` |
| `noaa_oisst_3d` | `512` | `LPCodec1-PerSubchunk` | `6.75×` | `0.0000` | `1.000×` | `0` | `-0.0002` | `-0.0005` | **`1.421×`** | `1.000` |
| `noaa_oisst_3d` | `512` | `LPCodecD (ExactSlicesInt)` | `10.32×` | `0.0001` | `1.000×` | `0` | `-0.0006` | `-0.0002` | **`1.174×`** | `1.001` |
| `synthetic_smooth_16x_ramp_2d` | `16384` | `LPCodec1-PerSubchunk` | `16.89×` | `0.0000` | `0.995×` | `0` | `+0.0007` | `-0.0003` | **`2.029×`** | `1.034` |
| `synthetic_smooth_16x_ramp_2d` | `16384` | `LPCodecD (ExactSlicesFloat)` | `19.37×` | `0.0625` | `1.000×` | `0` | `-0.0015` | `-0.0018` | **`1.043×`** | `1.008` |
| `synthetic_smooth_16x_ramp_2d` | `2048` | `LPCodec1-PerSubchunk` | `16.62×` | `0.0000` | `0.995×` | `0` | `+0.0004` | `-0.0027` | **`1.448×`** | `1.016` |
| `synthetic_smooth_16x_ramp_2d` | `2048` | `LPCodecD (ExactSlicesFloat)` | `21.29×` | `0.0625` | `1.000×` | `0` | `-0.0015` | `-0.0018` | **`1.129×`** | `1.000` |
| `synthetic_smooth_16x_ramp_2d` | `512` | `LPCodec1-PerSubchunk` | `12.89×` | `0.0000` | `0.996×` | `0` | `+0.0001` | `+0.0014` | **`1.285×`** | `1.002` |
| `synthetic_smooth_16x_ramp_2d` | `512` | `LPCodecD (ExactSlicesFloat)` | `18.39×` | `0.0625` | `1.000×` | `0` | `-0.0015` | `-0.0018` | **`1.129×`** | `1.003` |

## 3. 10-Generation Production Decode-Blind Arbitrary-Shape Re-Tiling (`reencode_preserving_dither`) on Heteroscedastic `sigma_map` Chunks

| Dataset | Chosen `ChunkLossySpec` | Gen | Tile Shape | Drift vs Gen 1 | Violations vs Orig | `LPCodecD` Bytes | `FlatChunk` Fallback Bytes |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `tropomi_co_2d` | `SmoothKnotFloat` | `1` | `[128, 128]` | **`0.000000`** | `0` | `27372` | `34646` |
| `tropomi_co_2d` | `SmoothKnotFloat` | `2` | `[64, 64]` | **`0.000000`** | `0` | `27047` | `34646` |
| `tropomi_co_2d` | `SmoothKnotFloat` | `5` | `[16, 32]` | **`0.000000`** | `0` | `28789` | `34646` |
| `tropomi_co_2d` | `SmoothKnotFloat` | `10` | `[16, 32]` | **`0.000000`** | `0` | `28498` | `34646` |
| `cloudnet_radar_z_2d` | `SmoothKnotFloat` | `1` | `[128, 128]` | **`0.000000`** | `0` | `205300` | `265835` |
| `cloudnet_radar_z_2d` | `SmoothKnotFloat` | `2` | `[64, 64]` | **`0.000000`** | `0` | `201112` | `265835` |
| `cloudnet_radar_z_2d` | `SmoothKnotFloat` | `5` | `[16, 32]` | **`0.000000`** | `0` | `216350` | `265835` |
| `cloudnet_radar_z_2d` | `SmoothKnotFloat` | `10` | `[16, 32]` | **`0.000000`** | `0` | `207863` | `265835` |
| `noaa_oisst_3d` | `ExactSlicesInt` | `1` | `[4, 64, 64]` | **`0.000000`** | `0` | `769959` | `672723` |
| `noaa_oisst_3d` | `ExactSlicesInt` | `2` | `[8, 48, 48]` | **`0.000000`** | `0` | `703926` | `672723` |
| `noaa_oisst_3d` | `ExactSlicesInt` | `5` | `[1, 32, 16]` | **`0.000000`** | `0` | `1080647` | `672723` |
| `noaa_oisst_3d` | `ExactSlicesInt` | `10` | `[1, 32, 16]` | **`0.000000`** | `0` | `1037560` | `672723` |
| `tessera_v2_matryoshka_4d` | `ExactSlicesFloat` | `1` | `[4, 16, 16, 16]` | **`0.000000`** | `0` | `658292` | `988605` |
| `tessera_v2_matryoshka_4d` | `ExactSlicesFloat` | `2` | `[4, 8, 16, 16]` | **`0.000000`** | `0` | `681897` | `988605` |
| `tessera_v2_matryoshka_4d` | `ExactSlicesFloat` | `5` | `[4, 4, 4, 8]` | **`0.000000`** | `0` | `758054` | `988605` |
| `tessera_v2_matryoshka_4d` | `ExactSlicesFloat` | `10` | `[4, 4, 4, 8]` | **`0.000000`** | `0` | `750359` | `988605` |
| `itslive_glacier_vel_3d` | `ExactSlicesInt` | `1` | `[4, 30, 30]` | **`0.000000`** | `0` | `139159` | `336059` |
| `itslive_glacier_vel_3d` | `ExactSlicesInt` | `2` | `[8, 30, 30]` | **`0.000000`** | `0` | `147326` | `336059` |
| `itslive_glacier_vel_3d` | `ExactSlicesInt` | `5` | `[1, 30, 16]` | **`0.000000`** | `0` | `136698` | `336059` |
| `itslive_glacier_vel_3d` | `ExactSlicesInt` | `10` | `[1, 30, 16]` | **`0.000000`** | `0` | `140191` | `336059` |

## 4. Exact FPU-Free $C^0$ Piecewise-Dyadic Read+Shot-Noise Companding (`Tolerance::AbsAndRel`)

| Dataset | Tile Scale | Bright Tail | `FlatReadFloor` | `PureRel` | `RawShotWords` | **`LPCodecD` $C^0$ `PiecewiseDyadic`** | Bytes vs `RawShotWords` | `AC₁` | 10-Gen Drift |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `jwst_smacs0723_nircam_3d` | `16384` | `19.0%` | `10.70×` | `8.24×` | `8.58×` | **`11.01×`** | **`-22.08%`** | `-0.0006` | `0.000000` |
| `jwst_smacs0723_nircam_3d` | `2048` | `19.0%` | `11.41×` | `8.41×` | `8.89×` | **`11.66×`** | **`-23.77%`** | `-0.0006` | `0.000000` |
| `jwst_smacs0723_nircam_3d` | `512` | `19.0%` | `10.95×` | `8.07×` | `8.58×` | **`11.15×`** | **`-23.01%`** | `-0.0006` | `0.000000` |
| `jwst_stephans_quintet_ifu_3d` | `16384` | `0.7%` | `20.15×` | `4.41×` | `19.72×` | **`20.18×`** | **`-2.32%`** | `-0.0000` | `0.000000` |
| `jwst_stephans_quintet_ifu_3d` | `2048` | `0.7%` | `19.43×` | `4.39×` | `18.92×` | **`19.44×`** | **`-2.66%`** | `-0.0000` | `0.000000` |
| `jwst_stephans_quintet_ifu_3d` | `512` | `0.7%` | `18.85×` | `4.34×` | `18.39×` | **`18.87×`** | **`-2.56%`** | `-0.0000` | `0.000000` |
| `tropomi_co_2d` | `16384` | `0.0%` | `10.68×` | `8.19×` | `10.68×` | **`10.68×`** | **`-0.03%`** | `+0.0094` | `0.000000` |
| `tropomi_co_2d` | `2048` | `0.0%` | `10.64×` | `8.13×` | `10.64×` | **`10.65×`** | **`-0.03%`** | `+0.0094` | `0.000000` |
| `tropomi_co_2d` | `512` | `0.0%` | `10.10×` | `7.81×` | `10.10×` | **`10.09×`** | **`+0.05%`** | `+0.0094` | `0.000000` |
| `emdb_cryoem_map_3d` | `16384` | `0.0%` | `14.06×` | `2.26×` | `14.06×` | **`14.05×`** | **`+0.01%`** | `+0.0001` | `0.000000` |
| `emdb_cryoem_map_3d` | `2048` | `0.0%` | `14.00×` | `2.29×` | `14.00×` | **`14.00×`** | **`+0.04%`** | `+0.0001` | `0.000000` |
| `emdb_cryoem_map_3d` | `512` | `0.0%` | `13.25×` | `2.29×` | `13.25×` | **`13.25×`** | **`+0.02%`** | `+0.0001` | `0.000000` |
| `cloudnet_lidar_beta_2d` | `16384` | `0.0%` | `432.42×` | `20.70×` | `432.42×` | **`430.76×`** | **`+0.39%`** | `+0.0007` | `0.000000` |
| `cloudnet_lidar_beta_2d` | `2048` | `0.0%` | `317.21×` | `20.69×` | `317.21×` | **`316.23×`** | **`+0.31%`** | `+0.0007` | `0.000000` |
| `cloudnet_lidar_beta_2d` | `512` | `0.0%` | `165.02×` | `19.44×` | `165.02×` | **`164.83×`** | **`+0.12%`** | `+0.0007` | `0.000000` |
| `desi_galaxy_spectra_2d` | `16384` | `0.4%` | `11.74×` | `2.64×` | `11.64×` | **`11.74×`** | **`-0.90%`** | `-0.0004` | `0.000000` |
| `desi_galaxy_spectra_2d` | `2048` | `0.4%` | `11.35×` | `2.63×` | `11.26×` | **`11.35×`** | **`-0.82%`** | `-0.0004` | `0.000000` |
| `desi_galaxy_spectra_2d` | `512` | `0.4%` | `10.28×` | `2.57×` | `10.21×` | **`10.28×`** | **`-0.69%`** | `-0.0004` | `0.000000` |
| `nyx_baryon_density_3d` | `16384` | `78.3%` | `6.16×` | `7.02×` | `1.77×` | **`7.42×`** | **`-76.21%`** | `+0.0009` | `0.000000` |
| `nyx_baryon_density_3d` | `2048` | `78.3%` | `6.43×` | `7.06×` | `1.81×` | **`7.56×`** | **`-76.09%`** | `+0.0009` | `0.000000` |
| `nyx_baryon_density_3d` | `512` | `78.3%` | `6.40×` | `6.96×` | `1.83×` | **`7.44×`** | **`-75.45%`** | `+0.0009` | `0.000000` |

## 5. Sparse ROI & Bit-Plane Escape Refinement (`P = 3`, `8×` Finer ROI)

- **Max theoretical additional gain of `Escape-ExplicitTier` on top of `ChunkLossySpec + pt_words` across all 30 real `sigma/` arrays (`±0.25σ`):** **`0.0046%`** of compressed bits.

| Dataset | ROI Pattern | `f_fine` | `TileMin` (`b/el`) | `Outlier-PtWords` (`b/el`) | `Escape-ShiftedCoset` (`b/el`) | **`Escape-ExplicitTier`** (`b/el`) | Winner |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `noaa_oisst_3d` | `localized_roi` | `0.10%` | `2.24` | `1.24` | `1.23` | **`1.23`** | `Escape-ExplicitTier` |
| `noaa_oisst_3d` | `localized_roi` | `0.49%` | `2.24` | `1.30` | `1.26` | **`1.24`** | `Escape-ExplicitTier` |
| `noaa_oisst_3d` | `localized_roi` | `1.01%` | `2.24` | `1.38` | `1.31` | **`1.27`** | `Escape-ExplicitTier` |
| `noaa_oisst_3d` | `localized_roi` | `2.02%` | `2.24` | `1.55` | `1.40` | **`1.32`** | `Escape-ExplicitTier` |
| `noaa_oisst_3d` | `localized_roi` | `5.06%` | `2.24` | `2.03` | `1.67` | **`1.48`** | `Escape-ExplicitTier` |
| `noaa_oisst_3d` | `localized_roi` | `10.00%` | `2.24` | `3.05` | `2.12` | **`1.95`** | `Escape-ExplicitTier` |
| `noaa_oisst_3d` | `localized_roi` | `20.02%` | `2.24` | `4.73` | `3.02` | **`2.53`** | `TileMin` |
| `noaa_oisst_3d` | `localized_roi` | `35.02%` | `2.24` | `7.13` | `4.37` | **`3.27`** | `TileMin` |
| `noaa_oisst_3d` | `localized_roi` | `49.92%` | `2.24` | `9.54` | `5.71` | **`4.05`** | `TileMin` |
| `noaa_oisst_3d` | `scattered_speckle` | `0.10%` | `2.24` | `1.27` | `1.23` | **`1.25`** | `Escape-ShiftedCoset` |
| `noaa_oisst_3d` | `scattered_speckle` | `0.49%` | `2.24` | `1.41` | `1.26` | **`1.36`** | `Escape-ShiftedCoset` |
| `noaa_oisst_3d` | `scattered_speckle` | `0.99%` | `2.24` | `1.58` | `1.31` | **`1.47`** | `Escape-ShiftedCoset` |
| `noaa_oisst_3d` | `scattered_speckle` | `1.99%` | `2.24` | `1.88` | `1.40` | **`1.66`** | `Escape-ShiftedCoset` |
| `noaa_oisst_3d` | `scattered_speckle` | `5.00%` | `2.24` | `2.67` | `1.67` | **`2.12`** | `Escape-ShiftedCoset` |
| `noaa_oisst_3d` | `scattered_speckle` | `9.99%` | `2.24` | `3.80` | `2.12` | **`2.70`** | `Escape-ShiftedCoset` |
| `noaa_oisst_3d` | `scattered_speckle` | `19.98%` | `2.24` | `5.75` | `3.02` | **`3.56`** | `TileMin` |
| `noaa_oisst_3d` | `scattered_speckle` | `34.96%` | `2.24` | `8.31` | `4.37` | **`4.47`** | `TileMin` |
| `noaa_oisst_3d` | `scattered_speckle` | `49.96%` | `2.24` | `10.71` | `5.72` | **`5.22`** | `TileMin` |
| `era5_sst_3d` | `localized_roi` | `4.06%` | `1.98` | `2.75` | `1.73` | **`1.65`** | `Escape-ExplicitTier` |
| `era5_sst_3d` | `localized_roi` | `3.99%` | `1.98` | `3.18` | `1.72` | **`2.10`** | `Escape-ShiftedCoset` |
| `jwst_smacs0723_nircam_3d` | `localized_roi` | `5.00%` | `3.81` | `3.56` | `2.35` | **`2.21`** | `Escape-ExplicitTier` |

## 6. Unclipped Boundary Dither Stencil Under Production Wide `decode_array_as`

| Cast | Odd Step | Max Interior Bias | Native-Clamped Rail Bias | **Wide `decode_array_as` Rail Bias** |
| :--- | ---: | ---: | ---: | ---: |
| `uint8 -> float32 (production decode_array_as)` | `15` | `0.12378` | `1.92456` | **`0.12378`** |
| `int4 -> bfloat16 (production decode_array_as)` | `3` | `0.00415` | `0.33496` | **`0.00415`** |
