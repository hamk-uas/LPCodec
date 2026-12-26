# Chunk-Local PCA (`pca:`) for Zarr v3 — Exploratory Research Artifact (`v0.1-exp`)

> **Status — Living Exploratory Research Artifact:** This specification, JSON Schema, and reference helper are an **exploratory research artifact** accompanying the [`TESSERA v2` compression study](../../docs/experiments/tessera_v2_case_study.md), intended to evaluate and iterate on composable Zarr v3 Group designs with the community rather than prescribe a finalized standard.

- **Convention UUID:** `8c4f9b2a-7e31-4d86-9a52-1f0c6b3d8e41`
- **Namespace prefix:** `pca:`
- **JSON Schema (`v0.1`):** [`https://hamk-uas.github.io/LPCodec/conventions/chunk-pca/v0.1/schema.json`](https://hamk-uas.github.io/LPCodec/conventions/chunk-pca/v0.1/schema.json) ([GitHub source](./v0.1/schema.json))
- **Example Zarr v3 Group (`TESSERA v2` `float32`):** [`examples/tessera_v2_wi_sample.zarr/zarr.json`](./examples/tessera_v2_wi_sample.zarr/zarr.json) (`51.0 KB` total including `LPCodec2` chunks and consolidated metadata)
- **Reference Python implementation:** [`lpcodec.chunk_pca`](../../crates/lpcodec-py/python/lpcodec/chunk_pca.py) (`write_chunk_pca_zarr`, `open_chunk_pca_zarr`)

---

## Interactive Exploration in `stac-schema-explorer`

Every attribute, nested object, and allowed value in [`v0.1/schema.json`](./v0.1/schema.json) carries human-readable titles and plain-language descriptions designed for interactive inspection in **[STAC Schema Explorer](https://hamk-uas.github.io/stac-schema-explorer/)**:

1. **[Explore `pca:` Schema & Example Zarr v3 Nodes (Tree View) ↗](https://hamk-uas.github.io/stac-schema-explorer/?core=zarr-v3&conv=proj@v0.1&conv=spatial@v0.1&conv=geoemb@v1-draft&conv=https://hamk-uas.github.io/LPCodec/conventions/chunk-pca/v0.1/schema.json&focus=https://hamk-uas.github.io/LPCodec/conventions/chunk-pca/v0.1/schema.json)** — Inspect every required (`*`) and conditional (`(*)`) `pca:` field alongside `proj`, `spatial`, and `geoemb:` on Zarr v3 `group` and `array` nodes.
2. **[Compare `pca:` Field Placement Matrix (`group` vs. `array`) ↗](https://hamk-uas.github.io/stac-schema-explorer/?core=zarr-v3&conv=proj@v0.1&conv=spatial@v0.1&conv=geoemb@v1-draft&conv=https://hamk-uas.github.io/LPCodec/conventions/chunk-pca/v0.1/schema.json&view=matrix)** — Side-by-side matrix of where `pca:`, `geoemb:`, `proj`, and `spatial` place metadata across Zarr v3 hierarchy nodes.
3. **[Inspect Live `TESSERA v2` `float32` Example Zarr v3 Store (`zarr.json`) ↗](https://hamk-uas.github.io/stac-schema-explorer/?mode=href&core=zarr-v3&href=https://hamk-uas.github.io/LPCodec/conventions/chunk-pca/examples/tessera_v2_wi_sample.zarr/zarr.json)** — Browse the consolidated `WI Driftless` `TESSERA v2` Zarr v3 Group (`/`, `scores`, `pca_basis`, `pca_mean`), click any attribute or `"lpcodec"` codec entry for documentation, and prototype local metadata edits (`+` / `−`).

---

## 1. Purpose & Motivation

Multi-channel scientific arrays—such as `128`-channel `float32` geospatial foundation-model embeddings (`TESSERA v2`), hyperspectral reflectance cubes, and multi-variable ensembles—often exhibit strong local correlation across channels inside a spatial neighborhood (such as `128 × 128` pixels = `1.28 × 1.28 km` at `10 m` resolution), while rotating across regions and years.

In Zarr v3 (`ZEP0001`), codec pipelines (`ArrayToArray → ArrayToBytes → BytesToBytes`) operate strictly on **individual `Array` nodes** (`1` chunk array ↔ `1` byte sequence): there is no `ArraysToArrays` Group codec, and a single-array `ArrayToArray` filter cannot attach separate tolerances (`1e-3` on eigenvectors, lossless on means, user tolerance `τ` on scores) while chunking scores into `16`-component blocks.

Following the [`zarr-conventions` specification](https://github.com/zarr-conventions/zarr-conventions-spec), **`pca:`** standardizes a self-describing **3-array Zarr v3 Group** (`scores`, `pca_basis`, and optional `pca_mean`):

- **Codec-agnostic metadata:** Any standard Zarr v3 codec can compress the member arrays; low-level Zarr readers (`zarr-python`, `zarrs`, `zarrita.js`) read each array without custom filter plugins.
- **Synergy with `LPCodec2` (`"lpcodec"`):**
    - **`scores` (`[T, R, Y, X]`):** Compressed with `LPCodec2` at user tolerance `τ` (either subtractively dithered `DitherMode::Auto` for isotropic white vector error $\mathbf{Q}(\frac{\Delta^2}{12}\mathbf{I})\mathbf{Q}^\top = \frac{\Delta^2}{12}\mathbf{I}$, or `DitherMode::None` at ultra-low bitrates to avoid dithering empty trailing components).
    - **`pca_basis` (`[..., R, C]`):** Compressed with `LPCodec2` at `Tolerance.absolute(1e-3)` and `preserve_zero_in_lossy=True`. When trailing rows `[r_active:, :]` have identically zero quantized scores, zeroing those rows lets `LPCodec2` compress inactive basis sub-chunks to `1` byte each (`0.03–0.98 B/px` total basis overhead across `R = 1..128` on `128 × 128` spatial blocks).
    - **`pca_mean` (`[..., C]`):** Compressed losslessly with `LPCodec2` (`< 0.03 B/px` on `128 × 128` blocks).

---

## 2. Group & Member-Array Attributes

### 2.1 Declaration in `attributes.zarr_conventions`

```json
{
  "uuid": "8c4f9b2a-7e31-4d86-9a52-1f0c6b3d8e41",
  "schema_url": "https://hamk-uas.github.io/LPCodec/conventions/chunk-pca/v0.1/schema.json",
  "spec_url": "https://github.com/hamk-uas/LPCodec/blob/main/conventions/chunk-pca/README.md",
  "name": "pca:",
  "description": "Chunk-local Principal Component Analysis (PCA / KLT) decomposition for multi-channel Zarr v3 groups."
}
```

### 2.2 Group Attributes (`node_type == "group"`)

| Attribute | Type | Requirement | Meaning |
| :--- | :---: | :---: | :--- |
| `pca:version` | `"0.1"` | **Required** | Version of the `pca:` convention schema. |
| `pca:scores_array` | `string` | **Required** | Relative path to the principal-component scores array (e.g. `"scores"`). |
| `pca:basis_array` | `string` | **Required** | Relative path to the orthonormal row-eigenvector array `Q` (e.g. `"pca_basis"`). |
| `pca:mean_array` | `string` | **Conditional** | Relative path to the per-block channel mean array `mu` (e.g. `"pca_mean"`); required when `pca:reconstruction == "scores_times_basis_plus_mean"`. |
| `pca:channel_axis` | `integer >= 0` | **Required** | Zero-based axis index of the channel dimension in the logical array (e.g. `1` for `[time, band, y, x]`). |
| `pca:n_channels` | `integer >= 1` | **Required** | Number of unrotated channels $`C`$ in the logical array (e.g. `128`). |
| `pca:n_components` | `integer >= 1` | **Required** | Number of stored principal components $`R`$ ($`1 \le R \le C`$). |
| `pca:block_shape` | `array<int \| null>` | **Required** | Block size along each logical axis over which one local basis $`\mathbf{Q}`$ and mean $`\boldsymbol{\mu}`$ are fitted, with `null` at `pca:channel_axis` (e.g. `[1, null, 128, 128]`). |
| `pca:reconstruction` | `string` | **Required** | `"scores_times_basis_plus_mean"` ($`\hat{\mathbf{x}} = \mathbf{s}\mathbf{Q} + \boldsymbol{\mu}`$) or `"scores_times_basis"` ($`\hat{\mathbf{x}} = \mathbf{s}\mathbf{Q}`$). |
| `pca:shells` | `array<int>` | Optional | Contiguous channel widths summing to $`C`$ (e.g. `[4, 12, 16, 32, 64]`) for block-diagonal Matryoshka PCA preserving selective prefix reads $`K \in \{4, 16, 32, 64, 128\}`$. |
| `pca:channel_weights` | `array<number>` | Optional | Positive per-channel importance weights $`w_0 \dots w_{C-1}`$ for Matryoshka-weighted PCA ($`\mathbf{z} = (\mathbf{x}-\boldsymbol{\mu})\mathrm{diag}(\mathbf{w}) = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top`$, storing pre-unweighted synthesis rows $`\mathbf{B} = \mathbf{V}^\top \mathrm{diag}(1/\mathbf{w})`$ in `pca_basis` so `scores @ pca_basis + pca_mean` grades per-channel error as $`\propto 1/w_c`$ with zero extra decode steps). |
| `pca:logical_dtype` | `string` | Optional | Reconstructed floating-point data type (`"float32"`, `"float64"`, `"float16"`, or `"bfloat16"`; defaults to `"float32"`). |
| `pca:pruned_rows_zeroed` | `boolean` | Optional | `true` when inactive trailing rows `[r_active:, :]` of `pca_basis` are stored as exact `0.0`. |

### 2.3 Member-Array Attribute (`node_type == "array"`)

| Attribute | Type | Requirement | Allowed Values |
| :--- | :---: | :---: | :--- |
| `pca:role` | `string` | **Required** *(when `pca:` declared on array)* | `"scores"`, `"basis"`, or `"mean"`. |

---

## 3. Array Shapes & Reconstruction Contract

Let the logical array have $`N`$ dimensions of shape $`[D_0, \dots, D_{N-1}]`$ with channel axis $`a = \text{pca:channel\_axis}`$ ($`D_a = C`$) and non-channel axes $`(d_0, \dots, d_{N-2})`$ with block sizes $`(B_0, \dots, B_{N-2})`$, giving block-grid counts $`G_k = \lceil D_{d_k} / B_k \rceil`$:

1. **`scores` (`pca:scores_array`):** Shape $`[D_0, \dots, D_{a-1}, R, D_{a+1}, \dots, D_{N-1}]`$. Missing-data (`NaN`) samples in the original input retain `NaN` across `scores`.
2. **`pca_basis` (`pca:basis_array`):** Shape $`[G_0, \dots, G_{N-2}, R, C]`$. Each block entry $`\mathbf{Q}_{\mathbf{g}} \in \mathbb{R}^{R \times C}`$ contains orthonormal active row vectors.
3. **`pca_mean` (`pca:mean_array`):** Shape $`[G_0, \dots, G_{N-2}, C]`$.
4. **Reconstruction & exact white-error encoder projection (`pinv`):** For any sample index whose non-channel coordinates fall in block $`\mathbf{g} = (\lfloor i_{d_0}/B_0 \rfloor, \dots, \lfloor i_{d_{N-2}}/B_{N-2} \rfloor)`$:

```math
\hat{\mathbf{x}} = \mathbf{s}\,\mathbf{B}_{\mathbf{g}} + \boldsymbol{\mu}_{\mathbf{g}} \qquad (\text{or } \mathbf{s}\,\mathbf{B}_{\mathbf{g}} \text{ when uncentered}).
```

   *Important encoder invariant for uncorrelated white error:* Because `pca_basis` ($`\mathbf{B}_{\mathbf{g}}`$) is itself compressed at tight lossy tolerance (e.g. `1e-3`), $`\mathbf{B}_{\mathbf{g}}^\top \mathbf{B}_{\mathbf{g}}`$ deviates from $`\mathbf{I}`$ by $`O(10^{-3})`$. Encoders MUST compute `scores` against the **decoded** basis $`\mathbf{B}_{\mathbf{g}}`$ using its exact right-inverse / pseudoinverse $`\mathbf{s} = (\mathbf{x} - \boldsymbol{\mu}_{\mathbf{g}})\,\mathbf{B}_{\mathbf{g}}^{+}`$ rather than its transpose $`\mathbf{B}_{\mathbf{g}}^\top`$. At full rank ($`R = C`$), $`\mathbf{B}_{\mathbf{g}}^{+}\mathbf{B}_{\mathbf{g}} = \mathbf{I}`$ eliminates `100%` of deterministic basis-quantization leakage at zero extra byte or decode cost, keeping `16×16` (`M = 256`) spatial averaging at `1.004×` ideal $`1/\sqrt{M}`$ white decay.

When `pca:shells` is present (e.g. `[4, 12, 16, 32, 64]`), $`\mathbf{Q}_{\mathbf{g}}`$ is block-diagonal across those contiguous channel shells, so reconstructing a leading prefix `:K` bounded by shell cumulative sum $`S_m \ge K`$ only needs `scores[..., :S_m, ...]` and `pca_basis[..., :S_m, :S_m]`.

---

## 4. Python Quickstart (`lpcodec.chunk_pca`)

```python
import numpy as np
from zarr.storage import LocalStore
from lpcodec import open_chunk_pca_zarr, write_chunk_pca_zarr

# Write a [time=1, band=128, y=512, x=512] float32 cube as a 1x128x128 Chunk-PCA Zarr v3 Group
store = LocalStore("embeddings_pca.zarr")
write_chunk_pca_zarr(
    store,
    embeddings_f32,          # float32 [1, 128, 512, 512]
    channel_axis=1,
    block_shape=(1, None, 128, 128),
    score_tolerance=0.049,   # e.g. 0.5 * sigma_obs (or ~0.22 in the sub-bit crossover band)
    basis_tolerance=1e-3,
    dither="auto",           # "auto" for white error; "none" for ultra-low-rate rank pruning
    dimension_names=("time", "band", "y", "x"),
)

# Lazy slice read — fetches only intersecting 1x128x128 blocks!
view = open_chunk_pca_zarr(store)
parcel = view[0, :, 128:192, 256:320]  # -> float32 [128, 64, 64]
```

---

## 5. Design Scope: Lossy vs. Lossless `float32`, and External Convention vs. `LPCodec2` `has_ext = 1`

1. **Why `pca:` targets *lossy* (`2.5–35 B/px`) rather than *lossless* `float32` embeddings:**
   In IEEE 754 `float32` foundation-model outputs (`512 B/px` raw, `~392 B/px` lossless `LPCodec2`), the lower `~18–20` mantissa bits of every channel are isotropic floating-point rounding noise. Even if PCA scores are paired with an exact IEEE-754 ordered-`int32` unit-in-the-last-place (`ULP`) residual array, total lossless `float32` size moves by at most **`2.3%`** (`392.2 → 383.1 B/px` at `τ = 0.01`, and *expands* to `405–461 B/px` at tighter `τ`). By contrast, in the lossy `2.5–35 B/px` band, coarse quantization zeroes `60–110` low-variance eigen-channels (`-28%` to `-60%` smaller than unrotated `LPCodec2`).
2. **External Zarr Group (`pca:`) vs. a potential future `LPCodec2` internal revision (`has_ext = 1`):**
   `LPCodec2`'s chunk header reserves a `1`-bit `has_ext` gate ([`docs/format_spec.md`](../../docs/format_spec.md) §1.2 & §3.2.3) so a future opt-in revision (`min_reader_rev = 1`) *could* embed a fixed-point integer `Q14` channel basis inside a single `ArrayToBytes` chunk—making chunk-local PCA transparent inside `1` Zarr array. Keeping `pca:` as an external Zarr v3 Group convention today has three practical advantages while the design matures: (i) `LPCodec2` Revision-`0`'s strict *per-sample* $`L_\infty`$ error guarantee ($`|\hat{x}_i - x_i| \le e_{\max,i}`$) remains uncompromised (orthogonal rotations bound Euclidean $`L_2`$ vector error rather than individual unrotated channels), (ii) the formally verified integer-only `LPCodec2` decoder (`4,591` Verus items) and `12.4 KiB` `LPCodec-Micro` footprint stay minimal, and (iii) downstream search tools can inspect `scores` and `pca_basis` directly without decompressing to `float32`. Because `zarr_conventions` identifies this convention by its immutable `uuid`, it can later move into a standalone `github.com/zarr-conventions/` repository without breaking existing stores.
