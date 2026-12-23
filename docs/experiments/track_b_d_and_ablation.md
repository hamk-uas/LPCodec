# Track B Closure, Track D Closure & 75-Array Feature-Pruning Ablation (`LPCodecD`)

- **Host:** `Intel(R) Core(TM) Ultra 5 125H (18 logical CPUs, x86_64) | Ubuntu 26.04.1 LTS (kernel 7.0.0-43-generic) | 61 GiB RAM`
- **Corpus:** `75` arrays (`623.5 MB` uncompressed across 10 scientific & engineering domains; `GLOBAL-VOL` 12-stratum worldwide scientific archive storage compression `(sum_i w_i c_i)^-1`).

## 1. Track B Closure — Multi-Dimensional Dither-Conditioned Prediction & Wiener/EMA

| Tier | Tile (`sc`) | Candidate | `GLOBAL-VOL` CR | Storage Bytes vs Full | `W / T / L` vs Full | Max `\|e\|/e_max` | Mean `\|AC₁\|` | Mean `\|Corr(X,E)\|` | Seam `BGER` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `+-0.25sigma` | `16384` | B0: Uncond-Cascade (dither_cond=false) | `6.72×` | `+0.80%` | `3/18/54` | `1.0000` | `0.0029` | `0.0047` | `0.994` |
| `+-0.25sigma` | `16384` | B1: Pass0-1D-DithCond + OuterIntCascade | `6.77×` | `+0.15%` | `19/18/38` | `1.0000` | `0.0030` | `0.0044` | `1.002` |
| `+-0.25sigma` | `16384` | B2a: Q8-ND-Product (CleanOLS-Unatten) | `6.77×` | `+0.11%` | `23/18/34` | `1.0000` | `0.0031` | `0.0044` | `1.002` |
| `+-0.25sigma` | `16384` | B2b: Q8-ND-Product (DecoderWiener-CleanQ4+k) | `6.77×` | `+0.09%` | `19/18/38` | `1.0000` | `0.0030` | `0.0043` | `0.995` |
| `+-0.25sigma` | `16384` | B2c: Q8-ND-Product (DirectNoisyOLS) | `6.78×` | `+0.04%` | `20/19/36` | `1.0000` | `0.0029` | `0.0044` | `1.002` |
| `+-0.25sigma` | `16384` | B2d: Q8-ND-Product (DirectNoisyOLS + BitSearch) | `6.78×` | `+0.03%` | `26/19/30` | `1.0000` | `0.0028` | `0.0045` | `0.997` |
| `+-0.25sigma` | `16384` | B2e: Full LPCodecD (+EMA(1..3) + ChannelRef) | `6.78×` | `+0.00%` | `0/75/0` | `1.0000` | `0.0029` | `0.0046` | `0.996` |
| `+-1.00sigma` | `16384` | B0: Uncond-Cascade (dither_cond=false) | `9.69×` | `+3.03%` | `2/16/57` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `+-1.00sigma` | `16384` | B1: Pass0-1D-DithCond + OuterIntCascade | `9.79×` | `+1.93%` | `7/17/51` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `+-1.00sigma` | `16384` | B2a: Q8-ND-Product (CleanOLS-Unatten) | `9.91×` | `+0.75%` | `16/16/43` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `+-1.00sigma` | `16384` | B2b: Q8-ND-Product (DecoderWiener-CleanQ4+k) | `9.94×` | `+0.39%` | `20/17/38` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `+-1.00sigma` | `16384` | B2c: Q8-ND-Product (DirectNoisyOLS) | `9.97×` | `+0.11%` | `26/16/33` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `+-1.00sigma` | `16384` | B2d: Q8-ND-Product (DirectNoisyOLS + BitSearch) | `9.97×` | `+0.06%` | `28/16/31` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `+-1.00sigma` | `16384` | B2e: Full LPCodecD (+EMA(1..3) + ChannelRef) | `9.98×` | `+0.00%` | `0/75/0` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `VQ-Xovr` | `16384` | B0: Uncond-Cascade (dither_cond=false) | `15.23×` | `+10.35%` | `3/14/58` | `1.0000` | `0.0089` | `0.0066` | `1.003` |
| `VQ-Xovr` | `16384` | B1: Pass0-1D-DithCond + OuterIntCascade | `15.40×` | `+9.16%` | `3/14/58` | `1.0000` | `0.0088` | `0.0068` | `1.000` |
| `VQ-Xovr` | `16384` | B2a: Q8-ND-Product (CleanOLS-Unatten) | `15.67×` | `+7.27%` | `7/14/54` | `1.0000` | `0.0089` | `0.0069` | `0.999` |
| `VQ-Xovr` | `16384` | B2b: Q8-ND-Product (DecoderWiener-CleanQ4+k) | `16.36×` | `+2.75%` | `14/14/47` | `1.0000` | `0.0089` | `0.0066` | `0.994` |
| `VQ-Xovr` | `16384` | B2c: Q8-ND-Product (DirectNoisyOLS) | `16.72×` | `+0.56%` | `27/14/34` | `1.0000` | `0.0087` | `0.0068` | `1.001` |
| `VQ-Xovr` | `16384` | B2d: Q8-ND-Product (DirectNoisyOLS + BitSearch) | `16.76×` | `+0.34%` | `29/14/32` | `1.0000` | `0.0088` | `0.0064` | `1.000` |
| `VQ-Xovr` | `16384` | B2e: Full LPCodecD (+EMA(1..3) + ChannelRef) | `16.81×` | `+0.00%` | `0/75/0` | `1.0000` | `0.0087` | `0.0066` | `0.998` |
| `+-0.25sigma` | `512` | B0: Uncond-Cascade (dither_cond=false) | `6.39×` | `+1.17%` | `7/18/50` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `+-0.25sigma` | `512` | B1: Pass0-1D-DithCond + OuterIntCascade | `6.44×` | `+0.41%` | `15/18/42` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `+-0.25sigma` | `512` | B2a: Q8-ND-Product (CleanOLS-Unatten) | `6.44×` | `+0.31%` | `4/18/53` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `+-0.25sigma` | `512` | B2b: Q8-ND-Product (DecoderWiener-CleanQ4+k) | `6.45×` | `+0.20%` | `5/18/52` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `+-0.25sigma` | `512` | B2c: Q8-ND-Product (DirectNoisyOLS) | `6.45×` | `+0.16%` | `2/18/55` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `+-0.25sigma` | `512` | B2d: Q8-ND-Product (DirectNoisyOLS + BitSearch) | `6.46×` | `+0.01%` | `28/20/27` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `+-0.25sigma` | `512` | B2e: Full LPCodecD (+EMA(1..3) + ChannelRef) | `6.46×` | `+0.00%` | `0/75/0` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `VQ-Xovr` | `512` | B0: Uncond-Cascade (dither_cond=false) | `13.73×` | `+9.15%` | `1/14/60` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `VQ-Xovr` | `512` | B1: Pass0-1D-DithCond + OuterIntCascade | `13.95×` | `+7.48%` | `0/14/61` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `VQ-Xovr` | `512` | B2a: Q8-ND-Product (CleanOLS-Unatten) | `13.60×` | `+10.19%` | `1/14/60` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `VQ-Xovr` | `512` | B2b: Q8-ND-Product (DecoderWiener-CleanQ4+k) | `14.38×` | `+4.25%` | `4/14/57` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `VQ-Xovr` | `512` | B2c: Q8-ND-Product (DirectNoisyOLS) | `14.87×` | `+0.82%` | `12/14/49` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `VQ-Xovr` | `512` | B2d: Q8-ND-Product (DirectNoisyOLS + BitSearch) | `14.95×` | `+0.25%` | `23/14/38` | `1.0000` | `0.0000` | `0.0000` | `1.000` |
| `VQ-Xovr` | `512` | B2e: Full LPCodecD (+EMA(1..3) + ChannelRef) | `14.99×` | `+0.00%` | `0/75/0` | `1.0000` | `0.0000` | `0.0000` | `1.000` |

## 2. Track D Closure — In-Loop `ChannelRef` & Modular Store-Wide Zarr `Q_global`

### 2.1 Multi-Band & 4D/5D Arrays (`ChannelRef` Ablation)

| Dataset | Shape | Tier | `sc` | `Off` | `PerSliceK` Only | `Adjacent` (`c - 1`) | `Arbitrary Ref` (`0 <= ref_c < c`) | Bytes Saved vs `Off` | Bytes Saved vs `Adj` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `sentinel2_l2a_4d` | `[32, 4, 128, 128]` | `Lossless` | `16384` | `2.01×` | `2.06×` | `2.06×` | **`2.07×`** | `+2.54%` | `+0.20%` |
| `sentinel2_l2a_4d` | `[32, 4, 128, 128]` | `Lossless` | `512` | `2.01×` | `2.05×` | `2.06×` | **`2.06×`** | `+2.80%` | `+0.24%` |
| `sentinel2_l2a_4d` | `[32, 4, 128, 128]` | `+-0.25sigma` | `16384` | `2.97×` | `3.00×` | `3.00×` | **`3.00×`** | `+0.90%` | `+0.03%` |
| `sentinel2_l2a_4d` | `[32, 4, 128, 128]` | `+-0.25sigma` | `512` | `2.88×` | `2.90×` | `2.90×` | **`2.90×`** | `+0.72%` | `+0.00%` |
| `hls_s30_ard_4d` | `[32, 6, 128, 128]` | `Lossless` | `16384` | `2.87×` | `2.89×` | `2.89×` | **`2.89×`** | `+0.63%` | `+0.00%` |
| `hls_s30_ard_4d` | `[32, 6, 128, 128]` | `Lossless` | `512` | `2.79×` | `2.80×` | `2.80×` | **`2.80×`** | `+0.45%` | `+0.00%` |
| `hls_s30_ard_4d` | `[32, 6, 128, 128]` | `+-0.25sigma` | `16384` | `5.15×` | `5.30×` | `5.30×` | **`5.30×`** | `+2.81%` | `-0.01%` |
| `hls_s30_ard_4d` | `[32, 6, 128, 128]` | `+-0.25sigma` | `512` | `4.96×` | `5.06×` | `5.06×` | **`5.06×`** | `+1.98%` | `+0.01%` |
| `hls_s30_sits_4d` | `[64, 4, 128, 128]` | `Lossless` | `16384` | `1.83×` | `1.86×` | `1.90×` | **`1.93×`** | `+4.96%` | `+1.24%` |
| `hls_s30_sits_4d` | `[64, 4, 128, 128]` | `Lossless` | `512` | `1.76×` | `1.77×` | `1.77×` | **`1.77×`** | `+0.28%` | `+0.00%` |
| `hls_s30_sits_4d` | `[64, 4, 128, 128]` | `+-0.25sigma` | `16384` | `3.28×` | `3.38×` | `3.46×` | **`3.53×`** | `+7.25%` | `+1.89%` |
| `hls_s30_sits_4d` | `[64, 4, 128, 128]` | `+-0.25sigma` | `512` | `3.15×` | `3.25×` | `3.25×` | **`3.25×`** | `+3.06%` | `+0.01%` |
| `goes18_abi_radm_4d` | `[48, 4, 128, 128]` | `Lossless` | `16384` | `3.30×` | `3.46×` | `3.46×` | **`3.46×`** | `+4.62%` | `+0.00%` |
| `goes18_abi_radm_4d` | `[48, 4, 128, 128]` | `Lossless` | `512` | `3.28×` | `3.27×` | `3.27×` | **`3.27×`** | `-0.09%` | `+0.00%` |
| `goes18_abi_radm_4d` | `[48, 4, 128, 128]` | `+-0.25sigma` | `16384` | `5.01×` | `5.08×` | `5.09×` | **`5.08×`** | `+1.46%` | `-0.09%` |
| `goes18_abi_radm_4d` | `[48, 4, 128, 128]` | `+-0.25sigma` | `512` | `4.69×` | `4.70×` | `4.70×` | **`4.70×`** | `+0.22%` | `-0.00%` |
| `goes18_abi_limb_3d` | `[36, 256, 256]` | `Lossless` | `16384` | `1.61×` | `1.62×` | `1.62×` | **`1.62×`** | `+1.03%` | `-0.00%` |
| `goes18_abi_limb_3d` | `[36, 256, 256]` | `Lossless` | `512` | `1.60×` | `1.60×` | `1.60×` | **`1.60×`** | `+0.17%` | `-0.00%` |
| `goes18_abi_limb_3d` | `[36, 256, 256]` | `+-0.25sigma` | `16384` | `4.06×` | `4.13×` | `4.13×` | **`4.13×`** | `+1.81%` | `-0.02%` |
| `goes18_abi_limb_3d` | `[36, 256, 256]` | `+-0.25sigma` | `512` | `3.98×` | `4.01×` | `4.01×` | **`4.01×`** | `+0.58%` | `-0.01%` |
| `aviris_cuprite_3d` | `[128, 128, 224]` | `Lossless` | `16384` | `2.26×` | `2.38×` | `2.38×` | **`2.38×`** | `+4.76%` | `+0.00%` |
| `aviris_cuprite_3d` | `[128, 128, 224]` | `Lossless` | `512` | `2.09×` | `2.15×` | `2.16×` | **`2.16×`** | `+3.45%` | `+0.02%` |
| `aviris_cuprite_3d` | `[128, 128, 224]` | `+-0.25sigma` | `16384` | `3.43×` | `3.71×` | `3.71×` | **`3.71×`** | `+7.52%` | `+0.01%` |
| `aviris_cuprite_3d` | `[128, 128, 224]` | `+-0.25sigma` | `512` | `3.21×` | `3.36×` | `3.42×` | **`3.42×`** | `+5.99%` | `+0.05%` |
| `cmip6_ocean_thetao_4d` | `[36, 40, 32, 48]` | `Lossless` | `16384` | `3.10×` | `3.14×` | `3.14×` | **`3.15×`** | `+1.45%` | `+0.11%` |
| `cmip6_ocean_thetao_4d` | `[36, 40, 32, 48]` | `Lossless` | `512` | `2.91×` | `2.92×` | `2.93×` | **`2.93×`** | `+0.69%` | `+0.00%` |
| `cmip6_ocean_thetao_4d` | `[36, 40, 32, 48]` | `+-0.25sigma` | `16384` | `7.66×` | `7.83×` | `7.86×` | **`7.85×`** | `+2.47%` | `-0.07%` |
| `cmip6_ocean_thetao_4d` | `[36, 40, 32, 48]` | `+-0.25sigma` | `512` | `6.89×` | `7.03×` | `7.05×` | **`7.05×`** | `+2.31%` | `+0.04%` |
| `tessera_embeddings_4d` | `[9, 64, 128, 128]` | `Lossless` | `16384` | `1.38×` | `1.38×` | `1.38×` | **`1.38×`** | `+0.08%` | `+0.00%` |
| `tessera_embeddings_4d` | `[9, 64, 128, 128]` | `Lossless` | `512` | `1.36×` | `1.36×` | `1.36×` | **`1.36×`** | `-0.00%` | `+0.00%` |
| `tessera_v2_matryoshka_4d` | `[4, 128, 64, 64]` | `Lossless` | `16384` | `1.34×` | `1.34×` | `1.34×` | **`1.34×`** | `+0.05%` | `+0.00%` |
| `tessera_v2_matryoshka_4d` | `[4, 128, 64, 64]` | `Lossless` | `512` | `1.30×` | `1.31×` | `1.31×` | **`1.31×`** | `+0.49%` | `+0.01%` |
| `tessera_v2_matryoshka_4d` | `[4, 128, 64, 64]` | `+-0.25sigma` | `16384` | `9.68×` | `9.74×` | `9.74×` | **`9.74×`** | `+0.65%` | `-0.02%` |
| `tessera_v2_matryoshka_4d` | `[4, 128, 64, 64]` | `+-0.25sigma` | `512` | `9.26×` | `9.52×` | `9.52×` | **`9.52×`** | `+2.73%` | `-0.01%` |
| `tessera_v2_matryoshka_int8_4d` | `[4, 128, 64, 64]` | `Lossless` | `16384` | `2.28×` | `2.29×` | `2.29×` | **`2.29×`** | `+0.26%` | `+0.04%` |
| `tessera_v2_matryoshka_int8_4d` | `[4, 128, 64, 64]` | `Lossless` | `512` | `2.24×` | `2.25×` | `2.26×` | **`2.26×`** | `+0.81%` | `+0.06%` |
| `tessera_v2_matryoshka_int8_4d` | `[4, 128, 64, 64]` | `+-0.25sigma` | `16384` | `2.28×` | `2.29×` | `2.29×` | **`2.29×`** | `+0.26%` | `+0.04%` |
| `tessera_v2_matryoshka_int8_4d` | `[4, 128, 64, 64]` | `+-0.25sigma` | `512` | `2.24×` | `2.25×` | `2.26×` | **`2.26×`** | `+0.81%` | `+0.06%` |

### 2.2 Full 75-Array Corpus `ChannelMode` Summary (`sc = 16,384`)

| Tier | Mode | `GLOBAL-VOL` CR | Storage Bytes vs `D4` | `W / T / L` vs `D4` |
|---|---|---:|---:|---:|
| `Lossless` | D0: ChannelMode::Off | `2.21×` | `+0.90%` | `4/14/57` |
| `Lossless` | D1: PerSliceK-Only (no ChannelRef) | `2.22×` | `+0.11%` | `0/33/42` |
| `Lossless` | D2: Adjacent-Only (ref_c = c - 1) | `2.23×` | `+0.04%` | `13/45/17` |
| `Lossless` | D3: LPCodecD Default (0 <= ref_c < c, lossy PerSliceK/DC) | `2.23×` | `+0.00%` | `0/75/0` |
| `Lossless` | D4: Research (+in-loop lossy ChannelRef inside dither_cond) | `2.23×` | `+0.00%` | `0/75/0` |
| `+-0.25sigma` | D0: ChannelMode::Off | `6.65×` | `+1.94%` | `8/7/60` |
| `+-0.25sigma` | D1: PerSliceK-Only (no ChannelRef) | `6.76×` | `+0.23%` | `18/11/46` |
| `+-0.25sigma` | D2: Adjacent-Only (ref_c = c - 1) | `6.77×` | `+0.08%` | `24/16/35` |
| `+-0.25sigma` | D3: LPCodecD Default (0 <= ref_c < c, lossy PerSliceK/DC) | `6.78×` | `+0.00%` | `26/20/29` |
| `+-0.25sigma` | D4: Research (+in-loop lossy ChannelRef inside dither_cond) | `6.78×` | `-0.04%` | `33/19/23` |
| `VQ-Xovr` | D0: ChannelMode::Off | `16.49×` | `+1.95%` | `15/5/55` |
| `VQ-Xovr` | D1: PerSliceK-Only (no ChannelRef) | `16.81×` | `+0.02%` | `26/10/39` |
| `VQ-Xovr` | D2: Adjacent-Only (ref_c = c - 1) | `16.81×` | `+0.01%` | `22/13/40` |
| `VQ-Xovr` | D3: LPCodecD Default (0 <= ref_c < c, lossy PerSliceK/DC) | `16.81×` | `-0.01%` | `27/14/34` |
| `VQ-Xovr` | D4: Research (+in-loop lossy ChannelRef inside dither_cond) | `16.83×` | `-0.08%` | `35/14/26` |

### 2.3 Store-Wide Zarr v3 `ArrayToArray` Orthogonal Rotation `Q_global` (`0 B/chunk`) vs. Per-Chunk `KLT` & Statistical Trade-offs

| Dataset | Test Shape | Tier | Chunk | Raw `LPCodecD` | `Q_global` ($L_2$-matched, `0 B`) | Per-Chunk `KLT` (`+2C² B`) | `Q_global` ($L_\infty$-safe shrunk $\Delta$) | Max `\|e_c\|/e_max` ($L_2$ `Q_global`) | Spatial `\|AC₁\|` | Chunk `BGER` | Same-Pixel Cross-Ch `\|Corr\|` (Equal $\Delta$ / Water-Fill $\Delta_k$) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tessera_embeddings_4d` | `[192, 128, 128]` | `+-0.25sigma` | `64²×128` | `2.57×` | **`2.67×`** (`+4.0%`) | `2.57×` (`-0.1%`) | `2.10×` (`-22.1%`) | **`2.88×`** | `0.0085` | `1.006` | `0.019` / **`0.100`** |
| `tessera_embeddings_4d` | `[192, 128, 128]` | `+-0.25sigma` | `16²×128` | `2.57×` | **`2.67×`** (`+3.8%`) | `1.59×` (`-61.3%`) | `2.10×` (`-22.4%`) | **`2.96×`** | `0.0022` | `0.994` | `0.017` / **`0.100`** |
| `tessera_embeddings_4d` | `[192, 128, 128]` | `VQ-Xovr` | `64²×128` | `22.90×` | **`27.99×`** (`+18.2%`) | `19.39×` (`-18.1%`) | `9.17×` (`-149.8%`) | **`2.80×`** | `0.0087` | `0.960` | `0.017` / **`0.100`** |
| `tessera_embeddings_4d` | `[192, 128, 128]` | `VQ-Xovr` | `16²×128` | `22.58×` | **`26.59×`** (`+15.1%`) | `3.43×` (`-558.1%`) | `9.20×` (`-145.5%`) | **`2.99×`** | `0.0105` | `1.056` | `0.018` / **`0.100`** |
| `tessera_v2_matryoshka_4d` | `[96, 64, 64]` | `+-0.25sigma` | `64²×64` | `11.14×` | **`11.77×`** (`+5.4%`) | `10.45×` (`-6.6%`) | `6.07×` (`-83.3%`) | **`2.45×`** | `0.0197` | `0.955` | `0.032` / **`0.416`** |
| `tessera_v2_matryoshka_4d` | `[96, 64, 64]` | `+-0.25sigma` | `16²×64` | `11.08×` | **`10.20×`** (`-8.6%`) | `4.41×` (`-151.2%`) | `5.50×` (`-101.2%`) | **`2.57×`** | `0.0189` | `0.921` | `0.036` / **`0.416`** |
| `tessera_v2_matryoshka_4d` | `[96, 64, 64]` | `VQ-Xovr` | `64²×64` | `28.81×` | **`40.98×`** (`+29.7%`) | `28.46×` (`-1.2%`) | `12.70×` (`-126.9%`) | **`2.48×`** | `0.0023` | `0.982` | `0.027` / **`0.416`** |
| `tessera_v2_matryoshka_4d` | `[96, 64, 64]` | `VQ-Xovr` | `16²×64` | `27.69×` | **`26.37×`** (`-5.0%`) | `6.00×` (`-361.6%`) | `10.81×` (`-156.1%`) | **`2.70×`** | `0.0274` | `1.034` | `0.038` / **`0.416`** |

## 3. Full 75-Array Leave-One-Out Feature-Pruning Ablation

| Tier | `sc` | Configuration (Leave-One-Out) | `GLOBAL-VOL` CR | Storage Bytes vs Full | `W / T / L` vs Full |
|---|---:|---|---:|---:|---:|
| `Lossless` | `16384` | Full LPCodecD (reference) | `2.23×` | `+0.00%` | `0/75/0` |
| `Lossless` | `16384` | -Rice(k)+Esc16 (Subexp-only) | `2.21×` | `+0.56%` | `5/6/64` |
| `Lossless` | `16384` | -StepDownLut31B (RawC1 1-lag) | `2.23×` | `+0.05%` | `17/14/44` |
| `Lossless` | `16384` | -AdaptiveShortGap (ZeroReset-only) | `2.23×` | `+0.00%` | `11/47/17` |
| `Lossless` | `16384` | -ChunkCategoricalDict / Palette | `2.21×` | `+0.65%` | `1/65/9` |
| `Lossless` | `16384` | -IntMult Binary-GCD | `2.22×` | `+0.23%` | `27/39/9` |
| `Lossless` | `16384` | -Sub50 Zero Pre-Masking | `2.22×` | `+0.14%` | `0/71/4` |
| `Lossless` | `16384` | -SignSplitCenteredMag (TotalOrder-only) | `2.18×` | `+2.11%` | `1/56/18` |
| `Lossless` | `16384` | -ChannelRef & PerSliceK | `2.21×` | `+0.90%` | `4/14/57` |
| `Lossless` | `16384` | -SparseZero RLC | `2.22×` | `+0.08%` | `60/3/12` |
| `Lossless` | `512` | Full LPCodecD (reference) | `2.20×` | `+0.00%` | `0/75/0` |
| `Lossless` | `512` | -Rice(k)+Esc16 (Subexp-only) | `2.18×` | `+0.63%` | `9/0/66` |
| `Lossless` | `512` | -StepDownLut31B (RawC1 1-lag) | `2.19×` | `+0.19%` | `7/7/61` |
| `Lossless` | `512` | -AdaptiveShortGap (ZeroReset-only) | `2.20×` | `+0.01%` | `17/45/13` |
| `Lossless` | `512` | -ChunkCategoricalDict / Palette | `2.18×` | `+0.71%` | `2/56/17` |
| `Lossless` | `512` | -IntMult Binary-GCD | `2.19×` | `+0.24%` | `30/36/9` |
| `Lossless` | `512` | -Sub50 Zero Pre-Masking | `2.19×` | `+0.08%` | `0/69/6` |
| `Lossless` | `512` | -SignSplitCenteredMag (TotalOrder-only) | `2.16×` | `+1.45%` | `3/54/18` |
| `Lossless` | `512` | -ChannelRef & PerSliceK | `2.19×` | `+0.48%` | `25/9/41` |
| `Lossless` | `512` | -SparseZero RLC | `2.19×` | `+0.05%` | `63/0/12` |
| `+-0.25sigma` | `16384` | Full LPCodecD (reference) | `6.78×` | `+0.00%` | `0/75/0` |
| `+-0.25sigma` | `16384` | -Rice(k)+Esc16 (Subexp-only) | `6.72×` | `+0.93%` | `6/5/64` |
| `+-0.25sigma` | `16384` | -StepDownLut31B (RawC1 1-lag) | `6.78×` | `+0.04%` | `22/8/45` |
| `+-0.25sigma` | `16384` | -AdaptiveShortGap (ZeroReset-only) | `6.78×` | `+0.02%` | `21/17/37` |
| `+-0.25sigma` | `16384` | -ChunkCategoricalDict / Palette | `6.66×` | `+1.76%` | `27/11/37` |
| `+-0.25sigma` | `16384` | -IntMult Binary-GCD | `6.75×` | `+0.41%` | `35/8/32` |
| `+-0.25sigma` | `16384` | -Sub50 Zero Pre-Masking | `6.78×` | `+0.01%` | `26/19/30` |
| `+-0.25sigma` | `16384` | -SignSplitCenteredMag (TotalOrder-only) | `6.78×` | `-0.04%` | `25/18/32` |
| `+-0.25sigma` | `16384` | -ChannelRef & PerSliceK | `6.65×` | `+1.95%` | `5/7/63` |
| `+-0.25sigma` | `16384` | -SparseZero RLC | `6.75×` | `+0.43%` | `35/2/38` |
| `+-0.25sigma` | `16384` | -DitherCond (unconditioned cascade) | `6.72×` | `+0.80%` | `4/19/52` |
| `+-0.25sigma` | `16384` | -PIPE 3-Band Conditional RLC | `6.78×` | `+0.04%` | `30/19/26` |
| `+-0.25sigma` | `16384` | -EMA(1..3) Coarse Smoother | `6.78×` | `+0.02%` | `28/19/28` |
| `+-0.25sigma` | `16384` | -ChunkLossySpec SmoothKnot/ExactSlices (FlatMin) | `5.25×` | `+29.01%` | `15/18/42` |
| `+-0.25sigma` | `16384` | Dither=None (undithered deterministic quant) | `6.80×` | `-0.36%` | `37/18/20` |
| `+-0.25sigma` | `512` | Full LPCodecD (reference) | `6.46×` | `+0.00%` | `0/75/0` |
| `+-0.25sigma` | `512` | -Rice(k)+Esc16 (Subexp-only) | `6.41×` | `+0.91%` | `9/0/66` |
| `+-0.25sigma` | `512` | -StepDownLut31B (RawC1 1-lag) | `6.45×` | `+0.18%` | `12/5/58` |
| `+-0.25sigma` | `512` | -AdaptiveShortGap (ZeroReset-only) | `6.46×` | `+0.03%` | `35/17/23` |
| `+-0.25sigma` | `512` | -ChunkCategoricalDict / Palette | `6.37×` | `+1.53%` | `25/12/38` |
| `+-0.25sigma` | `512` | -IntMult Binary-GCD | `6.44×` | `+0.37%` | `41/6/28` |
| `+-0.25sigma` | `512` | -Sub50 Zero Pre-Masking | `6.46×` | `-0.00%` | `27/17/31` |
| `+-0.25sigma` | `512` | -SignSplitCenteredMag (TotalOrder-only) | `6.47×` | `-0.05%` | `30/16/29` |
| `+-0.25sigma` | `512` | -ChannelRef & PerSliceK | `6.39×` | `+1.18%` | `22/3/50` |
| `+-0.25sigma` | `512` | -SparseZero RLC | `6.46×` | `+0.10%` | `58/0/17` |
| `+-0.25sigma` | `512` | -DitherCond (unconditioned cascade) | `6.39×` | `+1.17%` | `5/18/52` |
| `+-0.25sigma` | `512` | -PIPE 3-Band Conditional RLC | `6.46×` | `+0.02%` | `25/20/30` |
| `+-0.25sigma` | `512` | -EMA(1..3) Coarse Smoother | `6.46×` | `+0.01%` | `21/20/34` |
| `+-0.25sigma` | `512` | -ChunkLossySpec SmoothKnot/ExactSlices (FlatMin) | `5.06×` | `+27.85%` | `15/18/42` |
| `+-0.25sigma` | `512` | Dither=None (undithered deterministic quant) | `6.45×` | `+0.20%` | `30/18/27` |
| `VQ-Xovr` | `16384` | Full LPCodecD (reference) | `16.82×` | `+0.00%` | `0/75/0` |
| `VQ-Xovr` | `16384` | -Rice(k)+Esc16 (Subexp-only) | `16.69×` | `+0.77%` | `27/5/43` |
| `VQ-Xovr` | `16384` | -StepDownLut31B (RawC1 1-lag) | `16.81×` | `+0.05%` | `28/5/42` |
| `VQ-Xovr` | `16384` | -AdaptiveShortGap (ZeroReset-only) | `16.82×` | `+0.00%` | `29/12/34` |
| `VQ-Xovr` | `16384` | -ChunkCategoricalDict / Palette | `16.11×` | `+4.38%` | `35/7/33` |
| `VQ-Xovr` | `16384` | -IntMult Binary-GCD | `16.65×` | `+1.02%` | `32/7/36` |
| `VQ-Xovr` | `16384` | -Sub50 Zero Pre-Masking | `16.82×` | `-0.04%` | `39/13/23` |
| `VQ-Xovr` | `16384` | -SignSplitCenteredMag (TotalOrder-only) | `16.82×` | `-0.00%` | `34/14/27` |
| `VQ-Xovr` | `16384` | -ChannelRef & PerSliceK | `16.48×` | `+2.01%` | `13/5/57` |
| `VQ-Xovr` | `16384` | -SparseZero RLC | `16.76×` | `+0.33%` | `28/1/46` |
| `VQ-Xovr` | `16384` | -DitherCond (unconditioned cascade) | `15.23×` | `+10.39%` | `1/14/60` |
| `VQ-Xovr` | `16384` | -PIPE 3-Band Conditional RLC | `15.99×` | `+5.15%` | `2/14/59` |
| `VQ-Xovr` | `16384` | -EMA(1..3) Coarse Smoother | `16.76×` | `+0.32%` | `31/14/30` |
| `VQ-Xovr` | `16384` | -ChunkLossySpec SmoothKnot/ExactSlices (FlatMin) | `8.73×` | `+92.73%` | `13/14/48` |
| `VQ-Xovr` | `16384` | Dither=None (undithered deterministic quant) | `15.71×` | `+7.07%` | `44/14/17` |

## 4. `Effort::Best` `warmup_margin_k` Pruning Check (18 Threads)

| Tier | Configuration | `GLOBAL-VOL` CR | Storage Bytes vs `false` | Encode `MB/s` | Decode `MB/s` |
|---|---|---:|---:|---:|---:|
| `Lossless` | Best (warmup_margin_k = false) | `2.23×` | `+0.000%` | `62.7` | `670.0` |
| `Lossless` | Best (warmup_margin_k = true) | `2.23×` | `-0.031%` | `58.8` | `623.7` |
| `+-0.25sigma` | Best (warmup_margin_k = false) | `6.81×` | `+0.000%` | `37.2` | `417.0` |
| `+-0.25sigma` | Best (warmup_margin_k = true) | `6.82×` | `-0.057%` | `35.5` | `396.5` |

## 5. Error Statistical Guarantees Audit Across Dither & Feature Regimes

| Tier | Configuration | Arrays | `GLOBAL-VOL` CR | Max `\|e\|/e_max` | Mean `\|Bias\|/e_max` | Mean `\|Corr(X,E)\|` | Mean `\|AC₁\|` | `16×16` Avg Ratio (`1.00×` ideal) | Seam `BGER` | Tile Std `CV` | Max Cross-Band `\|Corr\|` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `+-0.25sigma` | LPCodecD (DitherMode::Auto — default) | `65` | `6.38×` | `1.0000` | `0.0042` | `0.0045` | `0.0027` | **`1.23×`** | `0.999` | `0.067` | `0.0763` |
| `+-0.25sigma` | LPCodecD (DitherMode::AutoWithRelative) | `65` | `6.38×` | `1.0000` | `0.0041` | `0.0046` | `0.0025` | **`1.23×`** | `0.996` | `0.067` | `0.0700` |
| `+-0.25sigma` | LPCodecD (DitherMode::None — undithered) | `65` | `6.40×` | `1.0000` | `0.0026` | `0.0076` | `0.0182` | **`1.39×`** | `0.987` | `0.086` | `0.1089` |
| `+-0.25sigma` | Multiplicative-Rel subset: DitherMode::Auto (undithered Rel) | `4` | `6.61×` | `0.9999` | `0.0030` | `0.0013` | `0.0093` | **`1.04×`** | `1.006` | `0.036` | `0.0946` |
| `+-0.25sigma` | Multiplicative-Rel subset: DitherMode::AutoWithRelative | `4` | `6.59×` | `1.0000` | `0.0022` | `0.0020` | `0.0027` | **`1.01×`** | `0.992` | `0.034` | `0.0758` |
| `VQ-Xovr` | LPCodecD (DitherMode::Auto — default) | `65` | `17.11×` | `1.0000` | `0.0084` | `0.0067` | `0.0088` | **`1.42×`** | `1.001` | `0.028` | `0.0778` |
| `VQ-Xovr` | LPCodecD (DitherMode::AutoWithRelative) | `65` | `16.62×` | `1.0000` | `0.0084` | `0.0059` | `0.0029` | **`1.34×`** | `1.003` | `0.027` | `0.0735` |
| `VQ-Xovr` | LPCodecD (DitherMode::None — undithered) | `65` | `15.84×` | `1.0000` | `0.0189` | `0.0402` | `0.0955` | **`2.64×`** | `1.005` | `0.073` | `0.1818` |
| `VQ-Xovr` | Multiplicative-Rel subset: DitherMode::Auto (undithered Rel) | `4` | `23.97×` | `1.0000` | `0.0584` | `0.0177` | `0.1004` | **`3.03×`** | `1.002` | `0.049` | `0.1213` |
| `VQ-Xovr` | Multiplicative-Rel subset: DitherMode::AutoWithRelative | `4` | `16.95×` | `1.0000` | `0.0588` | `0.0039` | `0.0058` | **`2.25×`** | `1.012` | `0.032` | `0.0750` |
