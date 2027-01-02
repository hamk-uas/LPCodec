# GPU Acceleration Roadmap for `LPCodec2`

> **Scope & Compatibility Contract:** Every GPU implementation in this plan targets the frozen **`"LPCodec2"` (`b"LPCodec2"`, Revision `0`, `has_ext = 0`)** wire format ([format_spec.md](./format_spec.md)) with **zero bitstream changes**, **100% bit-for-bit decode identity** against the deductively verified Rust reference ([`crates/lpcodec`](../crates/lpcodec)), and full preservation of `LPCodec2`'s statistical lossy guarantees (strict per-sample error bounds $`|\hat{x}_i - x_i| \le e_{\max,i}`$, zero bias, and uncorrelated "white" error across space, time, and channels).

---

## Executive Summary

On an 18-thread workstation CPU ([README.md](../README.md)), `LPCodec2` decodes at **`969 MB/s` losslessly** and **`450–684 MB/s` at `±0.25σ` bounded error**, and encodes at **`167 MB/s` losslessly** and **`57–84 MB/s` at `±0.25σ`**. That CPU throughput comfortably saturates single-client cloud reads, yet leaves four major high-impact bottlenecks on the table:

1. **Multi-GPU machine-learning (`ML`) training starvation:** Modern `4×–8×` GPU nodes consume `20–80+ GB/s` of multi-dimensional training windows, stalling on host CPU decompression and PCIe host-to-device copies.
2. **Petabyte- to exabyte-scale archive creation:** Saving `~23%–27%` losslessly and `~73%–75%` at `±0.25σ` across global climate, Earth observation, medical, astronomy, and simulation archives requires multi-`GB/s` encoding so data centers can compress or migrate petabytes economically.
3. **Cloud-native 3D/4D browser visualization & client GPUs:** Single-threaded WebAssembly (`wasm32`, `~60–150 MB/s`) and uncompressed CPU-to-GPU uploads bottleneck interactive volume rendering, geospatial digital twins, and browser ML.
4. **High-rate scientific instrument ingest:** X-ray free-electron lasers (*XFELs*), cryo-electron microscopy (*Cryo-EM*) cameras, distributed acoustic sensing (*DAS*) arrays, and radio telescopes stream raw detector frames at `2–50+ GB/s`.

Because `LPCodec2` uses **100% integer-only decoding**, **stateless byte-aligned tiles (*sub-chunks*)** indexed by an upfront byte-length directory, and a **GPU-native 32-bit counter-based random number generator (`Threefry-4x32-12`)** for subtractive dithering, both decoding and encoding map cleanly onto modern GPUs. This document prioritizes GPU investments by real-world impact, establishes hard compute-vs.-bandwidth (*roofline*) boundaries to avoid low-payoff dead ends, details a **vendor-agnostic single-source kernel architecture** (delegating all chunk header and sub-chunk directory parsing to Verus-verified [`crates/lpcodec`](../crates/lpcodec) on the host rather than duplicating parser logic), and defines a sequenced execution roadmap centered on **single-source Vulkan 1.3 `SPIR-V`** (covering **NVIDIA**, **AMD**, **Intel `Arc`**, **Apple `MoltenVK`**, and **headless `Mesa llvmpipe` CPU CI**, with zero-copy `VK_KHR_external_memory_fd` / `DMA-BUF` VRAM slab export into **PyTorch**, **CuPy**, and **JAX** `CUDA`/`ROCm` `DLPack` tensors) alongside **WebGPU (`WGSL`)** for browsers.

---

## 1. High-Impact Use Cases, Priorities & Explicit Non-Goals

### 1.1 Background: GPU Memory Hierarchy & Direct Streaming

A modern graphics processing unit (*GPU*) has three distinct bandwidth tiers:

- **External I/O (`7–50+ GB/s`):** PCIe Gen4/Gen5 links from host CPU memory, local NVMe solid-state drives, or high-speed network cards (`100–400 GbE` / InfiniBand). **Direct memory access (`DMA`)** technologies—such as NVIDIA **GPUDirect Storage (`cuFile`)** and **GPUDirect RDMA** (*remote direct memory access*), AMD **ROCm RDMA / `hipFile`**, and Linux **`DMA-BUF`** peer-to-peer transfers—stream compressed bytes directly from storage or network cards into **GPU device memory (*VRAM* / *HBM*, high-bandwidth memory)** without touching host CPU RAM.
- **Off-chip GPU VRAM / HBM (`500–3,350+ GB/s`):** Large (`16–192 GB`) off-chip memory holding tensors and cached chunks.
- **On-chip GPU shared SRAM (`>10,000 GB/s` aggregate across cores):** Small (`16–228 KiB` per multiprocessor), ultra-fast scratchpad memory—called **Shared Memory (`__shared__`)** on NVIDIA, **Local Data Share (`LDS`)** on AMD, **Shared Local Memory (`SLM`)** on Intel, and **`var<workgroup>`** in WebGPU—accessible cooperatively by threads in the same workgroup.

GPU compression accelerates a workflow whenever **GPU codec throughput (`~10–50+ GB/s`) exceeds the upstream I/O or host CPU bottleneck** while keeping intermediate state inside on-chip SRAM so off-chip VRAM is touched only once.

### 1.2 Priority-Ranked Target Use Cases

| Priority | Target Workload | Why `LPCodec2` Uniquely Fits | Bottleneck Unlocked by GPU |
|---|---|---|---|
| **P1 (Highest Immediate ROI)** | **Random-window ML training & foundation-model inference from Zarr v3** *(climate/weather AI, Earth observation, `TESSERA` Matryoshka embeddings, 3D CT/MRI, Cryo-EM)* | Arbitrary sub-chunk partial reads (`plan_box_partial_decode`), unbiased spatially white lossy error (preventing models from overfitting to block/wavelet artifacts), and reader-side `bfloat16`/`float16` narrowing with unbiased **stochastic rounding** (randomized rounding whose average equals the exact value). | Eliminates CPU `DataLoader` starvation; streams intact compressed sub-chunks straight to VRAM, caches `6.7×–17×` more canonical tiles in limited VRAM/RAM, and fuses input-stem preprocessing and halo cropping. |
| **P2 (Unlocks Archive Supply)** | **Petabyte/exabyte archive encoding & legacy store transcoding** *(weather reanalysis `27.5%` global share, SAR `15.5%`, optical EO `15.0%`, medical `11.0%`, radio astronomy `9.0%`)* | Cuts raw archive size by `55.6%` losslessly and `85.1%` at `±0.25σ` (`~73%–75%` smaller than `Blosc`/`Zstd`) while preserving $`1/\sqrt{M}`$ regional-averaging accuracy. | Accelerates encoding **`50×–150×`** (`57 MB/s` CPU → `5–25+ GB/s` GPU), turning multi-month petabyte ingestion or [`scripts/transcode_archive.py`](../scripts/transcode_archive.py) runs into overnight GPU jobs. |
| **P3 (Client & Browser Reach)** | **Interactive 3D/4D browser viewers & desktop workstations** *(OME-Zarr microscopy, `29×–71×` 3D brain/organ segmentation atlases, geospatial maps via [`lpcodec-wasm`](../crates/lpcodec-wasm) + `zarrita.js`)* | HTTP `Range` sub-chunk box queries fetch `15–64 KiB` instead of `5+ MiB` monolithic chunks, preserving `NaN` and categorical labels natively. | Replaces single-core `wasm32` decode (`~60–150 MB/s`), shrinks CPU-to-GPU upload bytes `2.25×–17×`, and outputs WebGPU buffers/textures directly—while giving native **Apple `Metal`, Intel `Arc`, and `DX12`** via Rust `wgpu`. |
| **P4 (Live Edge/Facility Ingest)** | **High-rate detector & telescope acquisition** *(XFEL diffraction, Cryo-EM cameras, fiber-optic `DAS`, satellite ground stations)* | Read-plus-shot-noise companding (`FloatShotCompand`), rare spike passthrough (`pt_words`), and `30.5 GB/s` zero-transcode frame concatenation (`mux_subchunk_frames`). | Real-time `5–30+ GB/s` GPU tile encoding on beamline/readout nodes with zero downstream re-encoding. |
| **P5 (Adjacent AI State)** | **Training checkpoints, multimodal key-value (`KV`) attention caches, 3D neural fields & PCIe expert offloading** *(`3D Gaussian Splatting`, `NeRF` grids, federated deltas, long-context `KV` paging)* | Unbiased dithered errors average down as $`1/\sqrt{M}`$ across federated workers, checkpoint soups, and attention dot products $`q^\top \hat{k}_t`$; `pt_words` isolates heavy-tailed `KV` channel outliers. | Compacts cold `100K+`-token multimodal `KV` blocks `4×–8×` in VRAM and multiplies effective PCIe bandwidth (`~25–50 GB/s`) when streaming offloaded Mixture-of-Experts (`MoE`) weights. |

### 1.3 Explicit Non-Goals (Roofline Discipline)

To keep engineering focused on genuine speedups, two superficially appealing ideas are **explicitly out of scope**:

1. **No in-register weight decompression inside `batch = 1` autoregressive LLM matrix-vector multiplies (`GEMV`):**
    Single-token large language model (*LLM*) generation is bound by on-package VRAM bandwidth (`672 GB/s` on GeForce RTX 4070 Ti SUPER; `3,350 GB/s` on H100). Fixed-width `4`-bit weight kernels (`AWQ`/`Marlin`) dequantize in `2` instructions per weight with 100% independent lanes, achieving `~2,400–12,000 GB/s` effective `bf16` weight bandwidth. Dense multilayer perceptron (*MLP*) and attention weight matrices also have near-zero neighbor correlation (`r ≈ 0.00–0.03`), giving linear prediction no leverage, while `LPCodec2`'s prefix bitstreams and causal recurrences target `~10–50+ GB/s`—ideal for saturating NVMe, network, and PCIe links (or asynchronous double-buffered `batch * seq_len >= 512` compute-bound prefill), **not** beating fixed-bit `int4` out of HBM at `batch = 1`.
2. **No fusion of `"LPCodec2"` decode *inside* first-layer training `Conv`/`Linear` general matrix-multiply (`GEMM`) Tensor Core kernels:**
    During neural-network training, computing the first-layer weight gradient $`\nabla_{W_1}\mathcal{L} = (\nabla_{Y_1}\mathcal{L})^\top X_{\text{in}}`$ in the backward pass requires the decoded input tensor $`X_{\text{in}}`$ anyway (avoiding materializing $`X_{\text{in}}`$ would force re-decoding every batch a second time during backpropagation), and a `bf16` input batch (e.g., `32 × 12 × 256 × 256` = `50 MiB`) occupies `< 1%` of GPU memory compared to model states and deeper activations. Instead, **fuse the pre-GEMM input stem** (crop halo trimming, `NaN` masking, normalization, augmentation, and `bf16` cast) into the `"LPCodec2"` decode epilogue on a background GPU stream, leaving Layer 1 on peak vendor `cuDNN`/`MIOpen` Tensor Core kernels.

---

## 2. GPU Kernel Architecture for Frozen `"LPCodec2"`

### 2.1 Execution & Memory Model: Two-Tier L2 Arena + `<= 32 KiB` Shared SRAM

GPUs execute threads in lockstep groups of `32` (NVIDIA *warps* and AMD RDNA *wavefronts*) or `64` (AMD Instinct CDNA *wavefronts*) under a **single-instruction, multiple-thread (`SIMT`)** model. Two naive memory layouts fail immediately on `16,384`-element sub-chunks:

- **Trap 1 (`1` lane = `1` full tile reconstruction):** `16,384` elements of `4`–`8`-byte scratch per lane would require `2–4 MiB` per 32-lane warp, spilling to off-chip VRAM with uncoalesced strided accesses and severe branch divergence across tile modes.
- **Trap 2 (Stuffing the entire tile workspace into on-chip shared SRAM):** While `16,384 × 4 B = 64 KiB` holds quantized indices `q` alone, lossy `dither_cond` also needs multi-axis `i64` predictor-stage state (`DitherWavefront`, `16–32 KiB` on `16 × 32 × 32` tiles because each axis `ua` tracks separate `i64` stage residuals `cur_r -= stage_preds[ua]`), unpacked probability-interval-partitioned entropy (`PIPE`) queues (`32–64 KiB`), and masks—totaling **`112–160 KiB`** per tile. That exceeds hardware block limits on **NVIDIA Consumer/Workstation Ada (`99 KiB` per block on `sm_89`, e.g., GeForce RTX 4070 Ti SUPER)**, **AMD `LDS` (`64 KiB`)**, **Apple Silicon `Metal` (`32 KiB` threadgroup limit)**, and **WebGPU (`16 KiB` default `var<workgroup>`)**.

Instead, all `"LPCodec2"` GPU backends share one **portable two-tier workspace**:

1. **L2-resident per-active-workgroup tile arena (`~128–192 KiB × active_workgroups ≈ 16–24 MiB` in device memory):**
    Pre-allocated once per stream and indexed by hardware slot ID (`0 .. max_active_workgroups`), this ring stays **100% resident inside modern GPU L2 caches** (`48 MiB` on RTX 4070 Ti SUPER, `50 MiB` on H100, `256 MiB` on MI300X) to hold unpacked residual arrays, `64`-bit lossless cascades, and `PIPE` symbol queues without consuming VRAM capacity or overflowing shared SRAM.
2. **Strict `<= 32 KiB` on-chip shared SRAM (`__shared__` / `LDS` / `SLM` / `var<workgroup>`):**
    Reserved for high-reuse cooperative state: the rolling `DitherWavefront` predictor ring (`0` bytes on `Zero` axes, `stride` `i64`s on exponential moving average `EMA(1..=3)` axes, `2 × stride` `i64`s on 2-step autoregressive `AR(2)` axes), active hyperplane/fiber working strips, and coalesced bit-reader staging buffers—fitting **every** vendor from WebGPU (`16–32 KiB`) and Apple `Metal` (`32 KiB`) up to `CUDA` and `ROCm`.
3. **On-the-fly register `Threefry-4x32-12` evaluation:**
    Rather than materializing a `32 KiB` `u_q8` dither buffer in shared memory, lanes evaluate `threefry4x32_12(chunk_key, I_global >> 1)` (`12` rounds of pure `32`-bit `add`/`xor`/rotate) directly in registers from `(tile_origin, coord, perm, full_strides)` ([format_spec.md §4.3](./format_spec.md)).
4. **Optional producer-side tuning (`0` spec changes):**
    Archives authored specifically for ultra-low-latency GPU serving or tiny 3D/4D patches can set `subchunk_target_elems = 2048` or `4096`, boosting multiprocessor occupancy `2×–4×` at `< 0.5%` framing overhead.

### 2.2 Decoupled Two-Stage GPU Decode Pipeline

```text
Compressed Sub-Chunks in VRAM (via GPUDirect Storage / RDMA, Upload, or VRAM Tile Cache)
  │
  ▼
[Kernel 1: Header Parse + Prefix-Sum Directory + Mode Bucketing]
  ├── Bucket A: Raw / Constant / AllNodata ──► Vectorized VRAM Fill/Copy (~500+ GB/s)
  ├── Bucket B: Palette (Categorical)      ──► Parallel Bit-Plane XOR/RLC or 3D Match
  └── Buckets C & D (Lossless Lp & Lossy dither_cond):
        │
        ▼
  [Stage A — Inter-Tile SIMT Bitstream Unpacker (1 Lane = 1 Independent Bitstream)]
     Coalesced shared-SRAM staging ──► Unpacks Subexp / Rice+Esc16 / 3 PIPE bands
     into the L2-resident per-workgroup tile arena across thousands of tiles
        │
        ▼
  [Stage B — Cooperative Reconstruction + Fused Epilogue (64–128 Lanes / Tile)]
     Lossless cascade fibers | Dense dither_cond hyperplanes | Batched PIPE demux
     + Register Threefry + Pre-transform inverse + Axis un-permute + ValidRange/nudge
     + Crop-window halo discard + Normalization + bf16/fp16 cast (nearest/stochastic)
        │
        ▼
   Coalesced 128-Byte Writes of Exact Cropped Window(s) to Output Tensor in VRAM
```

Separating **Stage A (inter-tile bitstream unpacking)** from **Stage B (intra-tile reconstruction)** directly respects the bit-level structure of Revision `0` ([format_spec.md §2–§4](./format_spec.md)):

1. **Why bit unpacking runs inter-tile (`1` lane = `1` bitstream) rather than intra-word `__ffsll`:**
    In Howard–Vitter subexponential (`Subexp(k)`) and escape-bounded Golomb–Rice (`Rice(k)+Esc16`) codes, each unary `1...10` prefix is followed by $`k`$, $`d - 1`$, or $`W - 1`$ **raw suffix bits** containing arbitrary `0`s and `1`s (and full-width $`d = W`$ symbols omit the `0` stop bit altogether), while multi-layer lossless cascades pack layers back-to-back without upfront bit-length headers. A stream therefore cannot be split across `64`-bit words without a heavyweight $`O(W)`$-state speculative transducer. Instead, **Stage A** assigns `1` GPU lane to `1` independent bitstream (`1` lossless tile stream, or **`3` concurrent lanes per `PIPE` tile** using `PIPE`'s explicit upfront `bl0, bl1, bl2` bit lengths!), staging compressed `u32` words cooperatively through shared SRAM so global reads stay coalesced and writing unpacked residuals into the L2 arena. Across a Zarr batch of `1,000–8,000` sub-chunks, thousands of independent bitstreams saturate every multiprocessor with zero speculative state machines.
2. **Fiber-parallel lossless cascades (`Bucket C`):**
    Inside Stage B, each lossless `cascade_exec` pass sweeps mutually independent 1D fibers along one axis (`512` independent length-`32` fibers on a `16 × 32 × 32` tile, i.e., `4–8` fibers per lane with zero inter-lane barriers inside a pass; long pure-1D audio tiles can optionally use a $`3 \times 3`$ affine matrix prefix scan).
3. **Hyperplane-parallel `Dense` vs. row-major-coupled `PIPE` lossy reconstruction (`Bucket D`):**

    - **`Dense` (`rmode == 2`), `PerSliceK` (`rmode == 3`), and `SparseMask` (`rmode == 1`):** Every foreground coordinate `idx` has a statically indexed residual `r[idx]` in the L2 arena, so `64–128` lanes step across **anti-diagonal hyperplanes** ($`i_0 + i_1 + \dots = s`$) in shared SRAM—each coordinate on hyperplane $`s`$ depends only on hyperplanes $`s - 1`$ and $`s - 2`$, giving `32–256`-way intra-tile parallelism.
    - **`PIPE` 3-band coding (`rmode == 4`):** Although Stage A unpacks all three `PIPE` bitstreams (`d_bound in [0..8]`, `[9..32]`, `[33..128]`) in parallel upfront, `PIPE` demultiplexes those three queues strictly in **flat row-major order `idx = 0 .. n - 1`**: coordinate `(1, 0)` on hyperplane $`s = 1`$ cannot pop its band residual until all elements `(0, 0 .. W - 1)` of row `0` have computed `d_bound` and advanced their respective band cursors. For `PIPE` tiles, Stage B therefore runs the tight register/L2 demux + `Q8` prediction loop **inter-tile parallel (`1` lane = `1` `PIPE` tile across `32` tiles per warp)**—skipping whole zero-run segments whenever `zero_rem >= row_len`—before handing off to the `128`-lane cooperative post-transform and epilogue. (Producers prioritizing single-tile latency over `~1%–2%` `PIPE` bit savings can also emit `Dense` `dither_cond`.)

4. **Coalesced global write & fused ML input stem:**
    All `64–128` lanes cooperatively un-permute `eff_shape` to `clipped_shape`, apply integer `ValidRange` clamps and `nodata`/categorical non-collision nudges (step-by-`1` least-significant-bit / unit-in-the-last-place `ULP` isolation), **discard out-of-window boundary halo elements in registers**, apply optional `(x - mean) * inv_std` normalization, cast to `out_dtype` (`float16`/`bfloat16`/`float32`), and write contiguous `128`-byte cache lines to VRAM.

### 2.3 Why GPU *Encoding* Unlocks `50×–150×` Speedups

On a GPU, encoding exposes massive parallelism in both lossless and lossy modes while respecting their distinct feedback structures:

- **Single-step parallel lossless residuals (`Tolerance::Lossless` & undithered `FloatRel`):**
    Because all exact input samples $`x_t`$ are already known, forward lossless `AR(2)` residual evaluation

    $`\displaystyle r_t = x_t \ominus_W \left\lfloor \frac{c_1 x_{t-1} + c_2 x_{t-2} + 8}{16} \right\rfloor`$

    has **zero serial recurrence**—all `16,384` elements of a pass compute simultaneously in one SIMT sweep.
- **Closed-loop hyperplane lossy quantization + parallel `PIPE` compaction (`dither_cond`):**
    Unlike lossless coding, closed-loop `dither_cond` predicts each element from **dither-subtracted quantized reconstructions** $`\tilde{y}_{<i} = 256 q_{<i} - u_{Q8,<i}`$ (and `EMA` states), not raw inputs $`x_{<i}`$. On GPU:

    1. All lanes evaluate `Threefry-4x32-12` and independent noisy-`y_tilde` ordinary least-squares (`OLS`, minimizing squared prediction error over complete valid tuples) in parallel;
    2. The workgroup steps along **anti-diagonal hyperplanes** $`s = i_0 + i_1 + \dots`$ in shared SRAM to compute closed-loop `(q[idx], band_id[idx], r_oriented[idx])`;
    3. **Asymmetry vs. `PIPE` decode:** Once the hyperplane pass finishes, every element's `(band_id[idx], r_oriented[idx])` is known in memory—so **encoding all three `PIPE` bands in row-major order reduces to a 100% parallel 3-way stream compaction and run-length coding (`RLC`) prefix sum**!

- **Parallel histograms, prefix-sum bit packing & in-place witness check:**
    `DualEntropyHist` `(bit_depth, 3-bit_mantissa)` reduction, per-symbol codeword generation `(bits_i, len_i)`, workgroup **exclusive prefix-sum (`ExclusiveScan`)** bit scattering into `32`/`64`-bit words, and lossy translation-validation witness checks ($`|\hat{x}_i - x_i| \le e_{\max,i}`$, falling back to quantized `ScMode::Raw` on any rare violation) all execute in parallel on-device.

### 2.4 Sub-Chunk-Boundary Gathering & Canonical VRAM Tile Caching (`0` CPU Transcoding)

Randomly sampling training windows `[t0:t0+T, z0:z0+D, y0:y0+H, x0:x0+W]` from cloud or HPC Zarr stores is often bound by storage input/output operations per second (*IOPS*). Rather than building complex CPU bit-splicers to re-crop tiles at individual element boundaries, **fetching and caching intact Revision-`0` sub-chunks and cropping halo elements inside the GPU decode epilogue** is simpler, faster, and `100%` bit-exact across `1D`–`5D`:

1. **Modest boundary halo on realistic 3D–5D ML training patches:**
    The theoretical $`2^d`$ straddling corner case only occurs on tiny micro-boxes smaller than a single tile along every axis at once. On realistic training windows over default `16,384`-element (`SubchunkPolicy::CorrelationAware`) sub-chunks:

    - **3D volumetric patches (`128 × 128 × 128` over `16 × 32 × 32` sub-chunks):** An unaligned random box touches on average $`(8 + \tfrac{15}{16}) \times (4 + \tfrac{31}{32})^2 = 220.8`$ tiles vs. $`128`$ (`1.72×` elements = `+72%` boundary halo). At `±0.25σ` (`6.7×` compression), those `221` compressed tiles total **`~2.1 MiB` vs. `8.0 MiB` raw `float32`**—cutting NVMe/PCIe traffic by `74%` with zero CPU pixel work.
    - **4D/5D Earth-observation & weather windows (e.g., `[T=4, B=12, Y=256, X=256]`):** Models typically select **all spectral bands or pressure levels** (`0:B` $\implies$ `1.00×` halo on `band`/`level`), while `CorrelationAware` already shrinks weakly correlated axes (`ensemble`, coarse `time`) toward `1–4` and `256 × 256` over `32 × 32` adds just `1.26×` spatial halo—yielding **`~1.6×–2.2×` total fetched elements** (`3×–10×` smaller than uncompressed windows).
    - **Small-patch archives (`16³–32³`):** Stores authored specifically for micro-patch training can set `subchunk_target_elems = 2048` or `4096` (`< 0.5%` ratio cost, `0` format changes) to shrink boundary halo at write time.

2. **`0%` halo waste in VRAM / pinned-RAM caches via canonical tile indexing:**
    Keying a `1–8 GiB` GPU VRAM (or `16–64 GiB` pinned host RAM) least-recently-used (*LRU*) slab cache by **`(array_id, chunk_id, tile_id)`**—storing **intact compressed sub-chunks** rather than per-window cropped copies—stores each sub-chunk **at most once (`0%` halo duplication in cache capacity)** and shares cached tiles across overlapping random windows and epochs. Boundary halo pixels exist only transiently in the GPU kernel's L2/SRAM workspace and are dropped in registers before writing the output batch tensor.
3. **Automatic preservation of both write-time dither and reader-side stochastic rounding:**
    Passing each intact sub-chunk alongside a compact `32–48 B` launch descriptor `(chunk_key, tile_id, tile_origin, full_strides, window_crop)` preserves **both** chunk-global `Threefry-4x32-12` subtractive dither (`I_global`) **and** reader-side `RoundingMode::Stochastic` narrowing (`derive_subchunk_key(seed, tile_id)` in [format_spec.md §4.3.4](./format_spec.md)) with `0` bits of discrepancy against `gather_box_partial_decode_as`.

---

## 3. Ecosystem Integration Architecture

### 3.1 `zarr-python` v3, RAPIDS `kvikio` & Multi-Vendor DLPack Buffers

Inspecting `zarr-python` (`>= 3.4`) alongside [`crates/lpcodec-py/python/lpcodec/zarr3.py`](../crates/lpcodec-py/python/lpcodec/zarr3.py) provides four clean integration hooks without waiting on Zarr specification changes:

1. **Zero accidental CPU bounce (`compressors=None`):**
    In `zarr-python` v3, built-in byte compressors such as `ZstdCodec` wrap CPU libraries via `as_numpy_array_wrapper`, silently copying `gpu.Buffer` payloads back to host RAM and back to VRAM. Because `LpcodecCodec` registers as a single self-compressing `ArrayBytesCodec` (`serializer=LpcodecCodec(), compressors=None`), compressed `gpu.Buffer` slices pass straight from storage into the `"LPCodec2"` GPU kernel with zero host copies.
2. **Batched multi-chunk kernel dispatch (`ArrayBytesCodec.decode` / `encode`):**
    In addition to `_decode_single`, `LpcodecCodec` will override batched `ArrayBytesCodec.decode(chunks_and_specs)` and `encode(chunks_and_specs)` when inputs/prototypes are GPU-resident—packing tens of chunks (`thousands` of sub-chunks) into a **single GPU kernel launch** ordered on the caller's active stream (`torch.cuda.current_stream()` / `cupy.cuda.get_current_stream()`).
3. **GPUDirect Storage & Network (`kvikio` + hybrid `ChunkDirectory` planning):**
    Pair `zarr-python` v3 with `kvikio.zarr.GDSStore` (local NVMe / Lustre `cuFile`) and `kvikio.RemoteFile` (HTTP/S3 `Range` → VRAM). For partial reads (`ArrayBytesCodecPartialDecodeMixin`), parse the tiny `<= 16 KiB` `ChunkDirectory` prefix (`< 0.05 ms`), plan coalesced byte ranges via `plan_box_partial_decode`, and DMA **only** the overlapping sub-chunk byte ranges straight into `gpu.Buffer`.
4. **Vendor-neutral DLPack `BufferPrototype` (`lpcodec.gpu_buffer_prototype`):**
    Because `zarr.core.buffer.gpu` currently hardcodes `CuPy` (`__cuda_array_interface__`), `lpcodec-py` will register a lightweight **DLPack** (`__dlpack__` / `__dlpack_device__`) `Buffer` and `NDBuffer` pair via `zarr.registry.register_buffer` and `register_ndbuffer`—enabling zero-copy `zarr-python` v3 reads directly into **PyTorch (`cuda`, AMD `rocm`, Intel `xpu`)** and **JAX** without requiring `CuPy` (and suitable for upstreaming to `zarr-python`).

### 3.2 PyTorch, NVIDIA DALI, JAX, Browser `zarrita.js` & Rust `zarrs`

- **PyTorch & NVIDIA DALI:** Expose `torch.ops.lpcodec.decode_windows_stem` (with `torch.library` fake-tensor meta registration for `torch.compile`) plus a DALI/async `IterableDataset` prefetcher running on a side `cudaStream` / `hipStream`.
- **JAX (`jax.ffi`):** Expose stream-aware XLA FFI targets (`jax.ffi.ffi_call`) accepting compressed sub-chunk buffers and `(chunk_key, orig_shape, crop_box)` descriptors inside `@jax.jit`.
- **Browser WebGPU + `zarrita.js` ([`crates/lpcodec-wasm`](../crates/lpcodec-wasm)):** Because `zarrita.get()` returns CPU `TypedArray`s while [`zarrita.mjs`](../crates/lpcodec-wasm/js/zarrita.mjs) already implements its own Zarr v3 + `sharding_indexed` HTTP `Range` planner, add `getGpuBuffer(device, arr, selection, opts)` and `getGpuTexture(...)` directly to `lpcodec-wasm/zarrita`—uploading `2.25×–17×` smaller compressed byte ranges via `queue.writeBuffer()` and returning live WebGPU resources with zero WASM decode or JS readback.
- **Rust `zarrs` ([`crates/lpcodec-zarrs`](../crates/lpcodec-zarrs)):** Offload batched multi-tile GPU encode/decode behind `ArrayToBytesCodecTraits` today (dramatically accelerating `zarrs` archive writing), while exposing a zero-copy device-slice API (`cudarc` / `wgpu::Buffer`) ready to wire into `zarrs_codec` once upstream device-buffer traits land.

---

## 4. Verification Boundary & Mandatory Conformance Gates

Deductive formal verification in Verus covers [`crates/lpcodec`](../crates/lpcodec) (`4,634` verified items, `0` `unsafe`). GPU and SIMD kernels sit **outside** the Verus proof boundary and treat `crates/lpcodec` as an executable mathematical specification:

1. **Decoder Bit-Exactness & Safety Gate (`0` bits of tolerance):**

    - Every GPU decoder backend (`Vulkan SPIR-V`, `WebGPU WGSL`) MUST produce **100% byte-for-byte identical output** (`memcmp == 0`) to `lpcodec::decode_array_rev0` and `decode_array_as` across all `78` development corpus arrays (`1D`–`5D`, all `12` scalar types, `complex64`/`128`, `1..=63`-bit `IntBits`/`UintBits`, `Palette`, `SmoothKnot`, `FloatShotCompand`, `PIPE`, `ShortGapKalman`, and reader-side stochastic rounding).
    - Adversarial/mutated bitstream fuzzing MUST verify no out-of-bounds shared/global memory accesses (`VK_LAYER_KHRONOS_validation` GPU-Assisted Validation, `Mesa llvmpipe` CPU sanitizers in CI, and bounds checks in `SPIR-V`/`WGSL`) and deterministic error reporting on malformed inputs.

2. **Encoder Soundness, Statistical White-Error & Ratio Gate:**

    - Every bitstream produced by a GPU encoder MUST decode cleanly through Verus-verified `crates/lpcodec`, satisfy strict pointwise $`|\hat{x}_i - x_i| \le e_{\max,i}`$ and `ValidRange` / `nodata` / `categorical_values` invariants on 100% of samples, pass the statistical integrity suite (zero bias, source-error orthogonality, neighbor lag-1 autocorrelation $`|\mathrm{AC}_1| \approx 0`$, $`16 \times 16`$ regional-averaging ratio $`\approx 1.00\times`$, homogeneous `ScMode::Raw` quantized fallback), and stay within `<= 0.5%–1.5%` `GLOBAL-VOL` compressed bytes of CPU `Effort::Fast`/`Default`.

---

## 5. Sequenced Vendor-Agnostic Execution Roadmap

```text
Phase 0: Conformance & Fuzz Oracle (crates/lpcodec-gpu-conformance)
   │
   ├──► Phase 1: Single-Source Vulkan 1.3 SPIR-V Decoder + Zero-Copy DLPack Slabs
   │       │     (Verus `crates/lpcodec` host header/directory parser + offline-compiled SPIR-V
   │       │      + lightweight `ash` runner + `VK_KHR_external_memory_fd` -> CUDA/ROCm DLPack
   │       │      + headless `Mesa llvmpipe` CPU Vulkan CI on every pull request)
   │       ▼
   │    Phase 2: Single-Source Vulkan 1.3 SPIR-V Batch Encoder
   │             (Lossless + hyperplane `dither_cond` / `PIPE` stream compaction)
   │
   ├──► Phase 3: Browser WebGPU (`WGSL`) Decoder ──► `zarrita.js` (`lpcodec-wasm/webgpu`)
   │
   ├──► Phase 4: Hardware Texture Block Transcoding (`BC6H` / `BC4` / `ASTC`) & FPGA `LPCodec-Micro` IP
   │
   └──► Independent Parallel Host Track: CPU SIMD (`AVX2` / `AVX-512` / `NEON` / `wasm-simd128`)
```

### Architectural Principle: Zero Vendor Lock-In & Zero Parser Duplication

To keep the repository compact, auditable, and free of duplicated per-vendor codebases:

1. **Verus-verified host header & directory parsing (`0` duplicated framing code):** Chunk headers, sub-chunk byte directories, `ChunkLossySpec`, `SmoothKnot` tables, and box-query tile plans are parsed on the host by [`crates/lpcodec`](../crates/lpcodec) (`parse_chunk_directory` and `plan_box_partial_decode`, `> 150 GB/s` equivalent host throughput) and passed to the GPU as compact flat descriptors.
2. **Offline-compiled `SPIR-V` + thin `ash` runtime (`0` runtime compiler bloat):** Device kernels compile offline to portable Vulkan 1.3 `SPIR-V` (`shaderInt64`, `<= 32 KiB` workgroup SRAM, subgroup-size-independent barriers across `8`/`16`/`32`/`64`-lane subgroups) and load directly via `ash` with `VkPipelineCache`—avoiding both multi-hundred-crate runtime shader compilers and vendor-locked `nvcc`/`hipcc` forks.
3. **Producer-owned exportable VRAM slabs for zero-copy `PyTorch` / `CuPy` / `JAX` handoff:** Because ML frameworks expect `kDLCUDA` or `kDLROCM` device pointers rather than `kDLVulkan`, the Vulkan runtime allocates persistent `VkExportMemoryAllocateInfo` (`OPAQUE_FD` / `DMA-BUF` / `OPAQUE_WIN32`) VRAM slabs, imports each slab once into a `CUdeviceptr` (`cudaImportExternalMemory`) or `hipDeviceptr_t` (`hipImportExternalMemory`), and synchronizes batches via external GPU semaphores with **zero VRAM-to-VRAM copies**.
4. **Mandatory GPU-free PR CI via `Mesa llvmpipe` (`Lavapipe`):** Every pull request runs the full `SPIR-V` compute suite headlessly on standard CPU runners under `Mesa llvmpipe` (`subgroupSize = 8`), catching bit-exactness regressions and subgroup-width assumptions without requiring proprietary GPU runners.

### Phase 0 — Differential Conformance Suite & Benchmark Harness (`crates/lpcodec-gpu-conformance`)

- **Deliverables:**

    - Language-agnostic test-vector generator exporting golden `(compressed_bytes, expected_decoded_bytes, partial_box_specs, out_dtype_specs)` across all `78` corpus arrays plus synthetic corner cases (every `Rev0Dtype` `1..=64`-bit width, `SmoothKnot`, `FloatShotCompand`, `ShortGapKalman`, `Palette` Lehmer-code permutation subsets, rail nudges, and truncated/corrupted streams).
    - End-to-end throughput & roofline benchmark measuring both kernel-only `GB/s` (VRAM → VRAM) and end-to-end streaming `GB/s` (pinned DMA / VRAM sub-chunk cache → cropped `DLPack` output tensor).

- **Exit Criteria:** Automated single-command conformance check runnable in standard GitHub Actions CI (`Mesa llvmpipe`) and on discrete/integrated GPUs.

### Phase 1 — Single-Source Vulkan 1.3 `SPIR-V` Decoder & Zero-Copy `DLPack` Integration (`crates/lpcodec-vulkan`)

- **Why First:** One compact, vendor-neutral `SPIR-V` + `ash` implementation simultaneously accelerates **NVIDIA**, **AMD**, **Intel `Arc`**, and **Apple Silicon (`MoltenVK`)** at `20+ GB/s` VRAM→VRAM without locking `LPCodec` into parallel vendor-specific C++ codebases.
- **Deliverables:**

    - Decoupled Stage-A/Stage-B `SPIR-V` tile kernels (`L2` tile arena + `<= 32 KiB` shared workgroup SRAM) covering Revision-`0` lossless and lossy modes (`Raw`/`Constant`/`AllNodata`, `1..=64`-bit integers, `f16`/`bf16`/`f32`/`f64`, `dither_cond` + `PIPE`, `SmoothKnot`, `FloatShotCompand`, `ShortGapKalman`, `Palette` Lehmer subsets, and fused `bf16`/`fp16` nearest-even + stochastic-rounding ML input stems), with automatic per-tile fallback to [`crates/lpcodec`](../crates/lpcodec) on oversized `> 32,768`-element tiles.
    - Persistent exportable Vulkan VRAM slab pool (`VK_KHR_external_memory_fd` / `DMA-BUF` / `OPAQUE_WIN32`) + external-semaphore bridge exporting zero-copy `DLPack` tensors (`kDLCUDA` / `kDLROCM`) and pinned `HOST_VISIBLE | HOST_CACHED` PCIe DMA staging rings.
    - Optional Python integration (`lpcodec-py`) with batched `LpcodecCodec` GPU decode, canonical `(array_id, chunk_id, tile_id)` sub-chunk caching, and `DLPack` `BufferPrototype`—keeping default `pip install lpcodec` `100%` CPU-only and GPU-bloat-free.

- **Exit Criteria:** `100%` Phase-0 `memcmp == 0` bit-exactness across `NVIDIA`, `AMD`, `Intel`, and `Mesa llvmpipe` (`subgroupSize = 8`) CI on all `78` corpus arrays; `>= 15–25+ GB/s` VRAM→VRAM batched decode on workstation/datacenter GPUs.

### Phase 2 — Single-Source Vulkan 1.3 `SPIR-V` Batch Encoder

- **Why Second:** Unlocks petabyte-scale archive creation, `scripts/transcode_archive.py` GPU acceleration, and live `10+ GB/s` detector ingest across all GPU vendors from the same `ash` + `SPIR-V` runtime.
- **Deliverables:**

    - Cooperative `SPIR-V` tile encoder (`Effort::Fast` and `Effort::Default`): single-step parallel lossless `AR(2)`/pre-transforms, subgroup/workgroup-reduced `OLS` and `DualEntropyHist`, anti-diagonal hyperplane closed-loop `dither_cond` quantizer, parallel 3-band `PIPE` stream compaction + `ExclusiveScan` bit packing, and in-place GPU witness verification with quantized `ScMode::Raw` fallback.
    - Batched `LpcodecCodec.encode` GPU dispatch in `lpcodec-py` and `lpcodec-zarrs` + GPU offload flag in `scripts/transcode_archive.py`.

- **Exit Criteria:** `100%` Verus decode & statistical white-error gate pass; `<= 1.0%` `GLOBAL-VOL` ratio gap vs. CPU `Effort::Fast`/`Default`; `>= 5–20+ GB/s` GPU encode (`50×–150×` over 18-thread CPU lossy encode).

### Phase 3 — Browser WebGPU (`WGSL`) Decoder (`lpcodec-wasm` + `zarrita.js`)

- **Why Third:** Unlocks zero-install browser GPU decoding (`zarrita.js`) where `64`-bit `SPIR-V` (`shaderInt64`) is unavailable, uploading `2.25×–17×` smaller compressed HTTP `Range` sub-chunks directly to the browser GPU.
- **Deliverables:**

    - Browser `WGSL` compute shaders (`32`-bit fast paths for `Threefry-4x32-12` and `eff_width <= 25` `AR(2)` + `vec2<u32>` `(lo, hi)` exact wide-integer helpers) and `getGpuBuffer` / `getGpuTexture` helpers in `lpcodec-wasm/zarrita`.

- **Exit Criteria:** `100%` Phase-0 bit-exactness across Chromium, WebKit, and Firefox WebGPU.

### Phase 4 — Direct GPU Compressed Texture Transcoding & Edge FPGA Silicon

- **Deliverables:**

    - **VRAM-resident hardware block transcoding (`BC6H` / `BC4` / `ASTC`):** Optional compute epilogue transcoding decoded `LPCodec2` 2D/3D tiles in shared SRAM directly into hardware-sampled GPU texture blocks (`4×–8×` smaller VRAM footprint with native trilinear hardware sampling for scientific 3D volume renderers and geospatial viewers).
    - **Streaming Hardware/FPGA Tile Encoder (`LPCodec-Micro` RTL):** Pipelined register-transfer-level (*RTL*, SystemVerilog / high-level synthesis *HLS*) implementation of [`crates/lpcodec-micro`](../crates/lpcodec-micro) (`1..=32`-bit zero-heap integer / analog-to-digital converter *ADC* tile encoding) for spacecraft payloads and synchrotron/XFEL detector front-ends, emitting standard `"LPCodec2"` tiles ready for `30+ GB/s` cloud Zarr assembly via `mux_subchunk_frames`.

### Independent Parallel Host Track — Multi-Architecture CPU SIMD (`AVX2` / `AVX-512` / `NEON` / `wasm-simd128`)

- **Why Decoupled from GPU Phases:** Accelerates every default CPU and browser caller (`zarr-python`, `zarrs`, CLI, `lpcodec-wasm` on `wasm-simd128` without WebGPU) immediately without waiting on GPU milestones, while staying outside the Verus `0`-`unsafe` core (`crates/lpcodec`) and validating every tile/buffer differentially against `crates/lpcodec` in CI.
- **Deliverables:** Multi-block SIMD `Threefry-4x32-12`, table-accelerated `Subexp`/`Rice` bit unpacking, and multi-fiber `AR(2)` / pre-transform kernels targeting `2×–3.5×` faster single-thread CPU and `wasm-simd128` decode and encode.
