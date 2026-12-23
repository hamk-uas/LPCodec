//! Formally verified `"LPCodec2"` Revision-0 top-level chunk & sub-chunk decoder
//! (`0` `unsafe`, `0` `assume`, `0` `admit`, `0` `external_body`, `0` FPU instructions).
//!
//! Covers:
//! - `"LPCodec2"` 8-byte magic + Revision-0 chunk header (`has_ext == 0` 1-bit gate ->
//!   `LpcodecError::UnsupportedExtension`), `CHUNK_MODE_RAW`, `u8`/`u16`/`u32` tile directory,
//!   and 2-level non-recursive `SmoothKnot` `U8` knot-packet decoding (`allow_lossy_spec = false`).
//! - All 5 sub-chunk modes (`ScMode::{Lp, Constant, AllNodata, Palette, Raw}`), both lossless
//!   (`TotalOrderTzSqueeze`, `SignSplitCenteredMag`, `DecimalScale`, `IntMult`, `dominant_bg`,
//!   `semantic_cat`, `ShortGapKalman`) and lossy (`IntUniform`, `FloatAbsUniform`, `FloatRel`,
//!   `FloatShotCompand`, `ExactSlicesInt`, `ExactSlicesFloat`, `SmoothKnotInt`, `SmoothKnotFloat`
//!   with `Threefry-4x32-12` chunk-global subtractive dithering, `dither_cond` + `PIPE`,
//!   `pt_words`, and `ResolvedValidRange` clamping).
//! - Arbitrary `1..=64`-bit LSB-packed output assembly (`Rev0Dtype::{IntBits, UintBits}` + standard
//!   `i8`..`u64` / `f16`..`f64`).

use vstd::prelude::*;

use crate::bitstream::{BitReader, BitWriter};
#[cfg(verus_only)]
use crate::bitstream::{
    align_zero_padded_spec, bits_of, bytes_bits, lemma_align_zero_padded_prefix, lemma_bytes_bits,
    lemma_bytes_bits_concat, lemma_pow2_eq_u64_shift, lemma_read_unary_prefix, lemma_wbits_bound,
    lemma_wbits_prefix, lemma_wbits_subrange, read_unary_spec, wbits,
};
use crate::dtype::NodataValue;
#[cfg(verus_only)]
use crate::dtype::shape_prod_spec;
use crate::error::LpcodecError;
use crate::order::{compute_strides_checked, DimPlan};
#[cfg(verus_only)]
use crate::order::{is_valid_perm, shape_suffix_prod};
use crate::rev0_categorical::Rev0CategoricalDict;
#[cfg(verus_only)]
use crate::rev0_categorical::{
    decode_cat_dict_opt_spec, decode_cat_dict_syms_loop_spec, Rev0CategoricalDictView,
};
use crate::rev0_framing::read_rev0_dims_verified;
#[cfg(verus_only)]
use crate::rev0_framing::decode_rev0_dims_spec;
use crate::rev0_lp_cascade::checked_shape_product_rev0;
use crate::rev0_prim::{
    packed_byte_len_checked, read_dir_width, read_dtype_header, read_valid_range,
    verify_packed_padding_zero, DirWidth, ResolvedValidRange, Rev0Dtype,
};
#[cfg(verus_only)]
use crate::rev0_prim::{
    decode_dir_width_spec, decode_dtype_header_spec, decode_valid_range_spec, packed_byte_len_spec,
    packed_padding_zero_spec,
};
use crate::rev0_step_map::{read_lossy_spec_header_meta, Rev0LossySpec};
#[cfg(verus_only)]
use crate::rev0_step_map::{
    decode_exact_slices_float_loop_spec, decode_exact_slices_int_loop_spec,
    decode_lossy_spec_header_meta_spec, decode_smooth_knot_axes_loop_spec, AxisKnotMode,
    Rev0LossySpecView,
};
use crate::rev0_subchunk::{
    compute_elem_global_idx_rev0, compute_positive_strides_rev0, decode_one_subchunk_rev0,
    Rev0TileHdr,
};
#[cfg(verus_only)]
use crate::rev0_subchunk::{
    compute_elem_global_idx_rev0_spec, compute_positive_strides_rev0_spec,
    spec_decode_one_subchunk_rev0, Rev0TileHdrSpec,
};
use crate::subexp::read_unsigned_subexp;
#[cfg(verus_only)]
use crate::subexp::{decode_signed_subexp_spec, decode_unsigned_subexp_spec};

verus! {

pub const REV0_MAGIC: [u8; 8] = *b"LPCodec2";

#[inline]
pub(crate) fn bad_magic_header_error(magic: &[u8]) -> (err: LpcodecError)
    requires
        magic@.len() >= 8,
{
    if magic[0] == b'L'
        && magic[1] == b'P'
        && magic[2] == b'C'
        && magic[3] == b'o'
        && magic[4] == b'd'
        && magic[5] == b'e'
        && magic[6] == b'c'
    {
        if magic[7] == b'1' {
            LpcodecError::InvalidHeader(
                "LPCodec1 bitstream is retired in lpcodec >= 2.0; decode with lpcodec==0.5.0 or transcode via scripts/transcode_archive.py",
            )
        } else if magic[7] == b'D' {
            LpcodecError::InvalidHeader(
                "pre-freeze LPCodecD bitstream is retired in lpcodec >= 2.0; transcode via scripts/transcode_archive.py",
            )
        } else {
            LpcodecError::InvalidHeader(
                "unsupported LPCodec format generation in magic header; upgrade lpcodec or transcode via scripts/transcode_archive.py",
            )
        }
    } else {
        LpcodecError::InvalidHeader("bad LPCodec2 magic")
    }
}

/// Decoded `"LPCodec2"` N-D array supporting all `1..=64`-bit integer and standard float dtypes.
pub struct Rev0DecodedArray {
    pub dtype: Rev0Dtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

#[cfg(verus_only)]
pub struct Rev0ChunkHeaderSpec {
    pub tile: Rev0TileHdrSpec,
    pub lossy_enabled: bool,
    pub shape: Seq<usize>,
    pub num_elems: usize,
    pub sc_shape: Seq<usize>,
    pub dir_width: DirWidth,
    pub payload_offset: usize,
}

#[cfg(verus_only)]
impl Rev0ChunkHeaderSpec {
    pub open spec fn wf(self) -> bool {
        self.tile.wf()
            && self.shape.len() == self.tile.ndim
            && self.sc_shape.len() == self.tile.ndim
            && (self.num_elems as nat) == shape_prod_spec(self.shape, self.shape.len() as int)
            && (match self.tile.dtype.to_base_dtype_spec() {
                Some(bdt) => self.tile.nodata.wf_for_dtype_spec(bdt),
                None => !matches!(self.tile.nodata, NodataValue::FloatNaN),
            })
            && (self.num_elems > 0
                ==> forall|d: int| 0 <= d < self.sc_shape.len() ==> #[trigger] self.sc_shape[d] >= 1)
    }
}

pub struct Rev0ChunkHeader {
    pub tile: Rev0TileHdr,
    pub lossy_enabled: bool,
    pub shape: Vec<usize>,
    pub num_elems: usize,
    pub sc_shape: Vec<usize>,
    pub dir_width: DirWidth,
    pub payload_offset: usize,
}

impl Rev0ChunkHeader {
    pub open spec fn spec_view(&self) -> Rev0ChunkHeaderSpec {
        Rev0ChunkHeaderSpec {
            tile: self.tile.spec_view(),
            lossy_enabled: self.lossy_enabled,
            shape: self.shape@,
            num_elems: self.num_elems,
            sc_shape: self.sc_shape@,
            dir_width: self.dir_width,
            payload_offset: self.payload_offset,
        }
    }

    pub open spec fn wf(&self) -> bool {
        self.tile.wf()
            && self.shape@.len() == self.tile.ndim
            && self.sc_shape@.len() == self.tile.ndim
            && (self.num_elems as nat) == shape_prod_spec(self.shape@, self.shape@.len() as int)
            && (match self.tile.dtype.to_base_dtype_spec() {
                Some(bdt) => self.tile.nodata.wf_for_dtype_spec(bdt),
                None => !matches!(self.tile.nodata, NodataValue::FloatNaN),
            })
            && (self.num_elems > 0
                ==> forall|d: int| 0 <= d < self.sc_shape@.len() ==> #[trigger] self.sc_shape@[d] >= 1)
    }
}

#[verifier::opaque]
pub open spec fn count_grid_axes_loop_spec(
    shape: Seq<usize>,
    sc_shape: Seq<usize>,
    d: nat,
    has_zero: bool,
    counts: Seq<usize>,
) -> Option<(Seq<usize>, bool)>
    decreases shape.len() - d,
{
    if d >= shape.len() {
        Some((counts, has_zero))
    } else {
        let dim = shape[d as int];
        let sc = sc_shape[d as int];
        if dim == 0 {
            count_grid_axes_loop_spec(shape, sc_shape, d + 1, true, counts.push(0usize))
        } else if sc == 0 {
            None
        } else {
            let q_nat: nat = (((dim - 1) as usize) / sc) as nat;
            if q_nat + 1 > usize::MAX as nat {
                None
            } else {
                count_grid_axes_loop_spec(
                    shape,
                    sc_shape,
                    d + 1,
                    has_zero,
                    counts.push((q_nat + 1) as usize),
                )
            }
        }
    }
}

#[verifier::opaque]
pub open spec fn count_grid_tiles_checked_spec(
    shape: Seq<usize>,
    sc_shape: Seq<usize>,
) -> Option<(Seq<usize>, usize)> {
    match count_grid_axes_loop_spec(shape, sc_shape, 0, false, Seq::empty()) {
        None => None,
        Some((counts, has_zero)) => {
            if has_zero {
                Some((counts, 0usize))
            } else {
                let p_nat = shape_prod_spec(counts, counts.len() as int);
                if p_nat > usize::MAX as nat {
                    None
                } else {
                    Some((counts, p_nat as usize))
                }
            }
        }
    }
}

fn count_grid_axes_loop_exec(
    shape: &[usize],
    sc_shape: &[usize],
) -> (res: Result<(Vec<usize>, bool), LpcodecError>)
    requires
        shape@.len() == sc_shape@.len(),
    ensures
        match res {
            Ok((counts, hz)) => {
                counts@.len() == shape@.len()
                && count_grid_axes_loop_spec(shape@, sc_shape@, 0, false, Seq::empty())
                    == Some((counts@, hz))
            }
            Err(_) => count_grid_axes_loop_spec(shape@, sc_shape@, 0, false, Seq::empty()).is_none(),
        },
{
    let ghost init_c = count_grid_axes_loop_spec(shape@, sc_shape@, 0, false, Seq::empty());
    let ndim = shape.len();
    let mut counts: Vec<usize> = Vec::with_capacity(ndim);
    proof { assert(counts@ =~= Seq::empty()); }
    let mut has_zero = false;
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            ndim == shape@.len(),
            sc_shape@.len() == ndim,
            counts@.len() == d,
            init_c == count_grid_axes_loop_spec(shape@, sc_shape@, d as nat, has_zero, counts@),
            init_c == count_grid_axes_loop_spec(shape@, sc_shape@, 0, false, Seq::empty()),
        decreases ndim - d,
    {
        let ghost pre_c = counts@;
        let ghost pre_hz = has_zero;
        let dim = shape[d];
        let sc = sc_shape[d];
        if dim == 0 {
            has_zero = true;
            counts.push(0usize);
            proof {
                assert(counts@ =~= pre_c.push(0usize));
                assert(count_grid_axes_loop_spec(shape@, sc_shape@, d as nat, pre_hz, pre_c)
                    == count_grid_axes_loop_spec(shape@, sc_shape@, (d + 1) as nat, has_zero, counts@))
                    by { reveal(count_grid_axes_loop_spec); };
            }
        } else {
            if sc == 0 {
                proof {
                    assert(count_grid_axes_loop_spec(shape@, sc_shape@, d as nat, pre_hz, pre_c).is_none())
                        by { reveal(count_grid_axes_loop_spec); };
                }
                return Err(LpcodecError::InvalidHeader("zero subchunk dimension"));
            }
            let q = (dim - 1) / sc;
            let cnt = match q.checked_add(1) {
                Some(v) => v,
                None => {
                    proof {
                        assert(count_grid_axes_loop_spec(shape@, sc_shape@, d as nat, pre_hz, pre_c).is_none())
                            by { reveal(count_grid_axes_loop_spec); };
                    }
                    return Err(LpcodecError::InvalidHeader("tile count overflow"));
                }
            };
            counts.push(cnt);
            proof {
                assert(counts@ =~= pre_c.push(cnt));
                assert(count_grid_axes_loop_spec(shape@, sc_shape@, d as nat, pre_hz, pre_c)
                    == count_grid_axes_loop_spec(shape@, sc_shape@, (d + 1) as nat, has_zero, counts@))
                    by { reveal(count_grid_axes_loop_spec); };
            }
        }
        d += 1;
    }
    proof {
        assert(count_grid_axes_loop_spec(shape@, sc_shape@, ndim as nat, has_zero, counts@)
            == Some((counts@, has_zero)))
            by { reveal(count_grid_axes_loop_spec); };
    }
    Ok((counts, has_zero))
}

pub(crate) fn count_grid_tiles_checked(
    shape: &[usize],
    sc_shape: &[usize],
) -> (res: Result<(Vec<usize>, usize), LpcodecError>)
    requires
        shape@.len() == sc_shape@.len(),
    ensures
        match res {
            Ok((counts, total)) => {
                counts@.len() == shape@.len()
                && count_grid_tiles_checked_spec(shape@, sc_shape@) == Some((counts@, total))
            }
            Err(_) => count_grid_tiles_checked_spec(shape@, sc_shape@).is_none(),
        },
{
    proof { reveal(count_grid_tiles_checked_spec); }
    let cg = count_grid_axes_loop_exec(shape, sc_shape)?;
    let counts = cg.0;
    let has_zero = cg.1;
    if has_zero {
        return Ok((counts, 0usize));
    }
    let total = checked_shape_product_rev0(counts.as_slice())?;
    Ok((counts, total))
}

#[verifier::opaque]
pub open spec fn tile_tc_rev_loop_spec(
    tile_counts: Seq<usize>,
    dr: nat,
    rem: usize,
    acc: Seq<usize>,
) -> Option<Seq<usize>>
    decreases dr,
{
    if dr == 0 {
        Some(acc)
    } else {
        let d_idx: int = (dr - 1) as int;
        let cnt = tile_counts[d_idx];
        if cnt == 0 {
            None
        } else {
            tile_tc_rev_loop_spec(
                tile_counts,
                (dr - 1) as nat,
                (rem / cnt) as usize,
                acc.push((rem % cnt) as usize),
            )
        }
    }
}

#[verifier::opaque]
pub open spec fn tile_orig_clip_loop_spec(
    shape: Seq<usize>,
    sc_shape: Seq<usize>,
    tc_rev: Seq<usize>,
    d: nat,
    orig_acc: Seq<usize>,
    clip_acc: Seq<usize>,
) -> Option<(Seq<usize>, Seq<usize>)>
    decreases shape.len() - d,
{
    if d >= shape.len() {
        Some((orig_acc, clip_acc))
    } else {
        let ndim = shape.len();
        let tc = tc_rev[ndim - 1 - (d as int)];
        let org_nat: nat = (tc as nat) * (sc_shape[d as int] as nat);
        if org_nat > usize::MAX as nat || org_nat > (shape[d as int] as nat) {
            None
        } else {
            let org = org_nat as usize;
            let rem_dim: usize = (shape[d as int] - org) as usize;
            let clp: usize = if sc_shape[d as int] < rem_dim {
                sc_shape[d as int]
            } else {
                rem_dim
            };
            tile_orig_clip_loop_spec(
                shape,
                sc_shape,
                tc_rev,
                d + 1,
                orig_acc.push(org),
                clip_acc.push(clp),
            )
        }
    }
}

#[verifier::opaque]
pub open spec fn tile_coords_at_rev0_spec(
    shape: Seq<usize>,
    sc_shape: Seq<usize>,
    tile_counts: Seq<usize>,
    tile_idx: usize,
) -> Option<(Seq<usize>, Seq<usize>)> {
    if shape.len() == 0 {
        Some((Seq::empty(), Seq::empty()))
    } else {
        match tile_tc_rev_loop_spec(tile_counts, shape.len(), tile_idx, Seq::empty()) {
            None => None,
            Some(tc_rev) => {
                tile_orig_clip_loop_spec(shape, sc_shape, tc_rev, 0, Seq::empty(), Seq::empty())
            }
        }
    }
}

fn tile_tc_rev_loop_exec(tile_counts: &[usize], tile_idx: usize) -> (res: Result<Vec<usize>, LpcodecError>)
    ensures
        match res {
            Ok(v) => {
                v@.len() == tile_counts@.len()
                && tile_tc_rev_loop_spec(tile_counts@, tile_counts@.len(), tile_idx, Seq::empty())
                    == Some(v@)
            }
            Err(_) => {
                tile_tc_rev_loop_spec(tile_counts@, tile_counts@.len(), tile_idx, Seq::empty())
                    .is_none()
            }
        },
{
    let ndim = tile_counts.len();
    let ghost init_t = tile_tc_rev_loop_spec(tile_counts@, ndim as nat, tile_idx, Seq::empty());
    let mut tc_rev: Vec<usize> = Vec::with_capacity(ndim);
    proof { assert(tc_rev@ =~= Seq::empty()); }
    let mut rem = tile_idx;
    let mut dr: usize = ndim;
    while dr > 0
        invariant
            0 <= dr <= ndim,
            ndim == tile_counts@.len(),
            tc_rev@.len() == ndim - dr,
            init_t == tile_tc_rev_loop_spec(tile_counts@, dr as nat, rem, tc_rev@),
            init_t == tile_tc_rev_loop_spec(tile_counts@, ndim as nat, tile_idx, Seq::empty()),
        decreases dr,
    {
        let ghost pre_t = tc_rev@;
        let ghost pre_r = rem;
        let ghost pre_dr = dr;
        dr = dr - 1;
        let cnt = tile_counts[dr];
        if cnt == 0 {
            proof {
                assert(tile_tc_rev_loop_spec(tile_counts@, pre_dr as nat, pre_r, pre_t).is_none())
                    by { reveal(tile_tc_rev_loop_spec); };
            }
            return Err(LpcodecError::InvalidHeader("empty tile count during indexing"));
        }
        tc_rev.push(rem % cnt);
        rem = rem / cnt;
        proof {
            assert(tc_rev@ =~= pre_t.push((pre_r % cnt) as usize));
            assert(tile_tc_rev_loop_spec(tile_counts@, pre_dr as nat, pre_r, pre_t)
                == tile_tc_rev_loop_spec(tile_counts@, dr as nat, rem, tc_rev@))
                by { reveal(tile_tc_rev_loop_spec); };
        }
    }
    proof {
        assert(tile_tc_rev_loop_spec(tile_counts@, 0, rem, tc_rev@) == Some(tc_rev@))
            by { reveal(tile_tc_rev_loop_spec); };
    }
    Ok(tc_rev)
}

fn tile_orig_clip_loop_exec(
    shape: &[usize],
    sc_shape: &[usize],
    tc_rev: &[usize],
) -> (res: Result<(Vec<usize>, Vec<usize>), LpcodecError>)
    requires
        shape@.len() == sc_shape@.len(),
        tc_rev@.len() == shape@.len(),
    ensures
        match res {
            Ok((origin, clipped)) => {
                origin@.len() == shape@.len()
                && clipped@.len() == shape@.len()
                && (forall|d: int| #![trigger origin@[d], clipped@[d]] 0 <= d < shape@.len() ==>
                    origin@[d] + clipped@[d] <= shape@[d])
                && tile_orig_clip_loop_spec(
                    shape@,
                    sc_shape@,
                    tc_rev@,
                    0,
                    Seq::empty(),
                    Seq::empty(),
                ) == Some((origin@, clipped@))
            }
            Err(_) => {
                tile_orig_clip_loop_spec(
                    shape@,
                    sc_shape@,
                    tc_rev@,
                    0,
                    Seq::empty(),
                    Seq::empty(),
                ).is_none()
            }
        },
{
    let ndim = shape.len();
    let ghost init_o =
        tile_orig_clip_loop_spec(shape@, sc_shape@, tc_rev@, 0, Seq::empty(), Seq::empty());
    let mut origin: Vec<usize> = Vec::with_capacity(ndim);
    let mut clipped: Vec<usize> = Vec::with_capacity(ndim);
    proof {
        assert(origin@ =~= Seq::empty());
        assert(clipped@ =~= Seq::empty());
    }
    let mut d: usize = 0;
    while d < ndim
        invariant
            0 <= d <= ndim,
            ndim == shape@.len(),
            sc_shape@.len() == ndim,
            tc_rev@.len() == ndim,
            origin@.len() == d,
            clipped@.len() == d,
            forall|k: int| #![trigger origin@[k], clipped@[k]] 0 <= k < d ==>
                origin@[k] + clipped@[k] <= shape@[k],
            init_o
                == tile_orig_clip_loop_spec(
                    shape@,
                    sc_shape@,
                    tc_rev@,
                    d as nat,
                    origin@,
                    clipped@,
                ),
            init_o
                == tile_orig_clip_loop_spec(
                    shape@,
                    sc_shape@,
                    tc_rev@,
                    0,
                    Seq::empty(),
                    Seq::empty(),
                ),
        decreases ndim - d,
    {
        let ghost pre_o = origin@;
        let ghost pre_c = clipped@;
        let tc = tc_rev[ndim - 1 - d];
        let org = match tc.checked_mul(sc_shape[d]) {
            Some(v) => v,
            None => {
                proof {
                    assert(tile_orig_clip_loop_spec(
                        shape@, sc_shape@, tc_rev@, d as nat, pre_o, pre_c,
                    ).is_none()) by { reveal(tile_orig_clip_loop_spec); };
                }
                return Err(LpcodecError::InvalidHeader("tile origin overflow"));
            }
        };
        if org > shape[d] {
            proof {
                assert(tile_orig_clip_loop_spec(
                    shape@, sc_shape@, tc_rev@, d as nat, pre_o, pre_c,
                ).is_none()) by { reveal(tile_orig_clip_loop_spec); };
            }
            return Err(LpcodecError::InvalidHeader("tile origin exceeds shape"));
        }
        let rem_dim = shape[d] - org;
        let clp = if sc_shape[d] < rem_dim { sc_shape[d] } else { rem_dim };
        origin.push(org);
        clipped.push(clp);
        proof {
            assert(origin@ =~= pre_o.push(org));
            assert(clipped@ =~= pre_c.push(clp));
            assert(tile_orig_clip_loop_spec(shape@, sc_shape@, tc_rev@, d as nat, pre_o, pre_c)
                == tile_orig_clip_loop_spec(
                    shape@, sc_shape@, tc_rev@, (d + 1) as nat, origin@, clipped@,
                )) by { reveal(tile_orig_clip_loop_spec); };
        }
        d += 1;
    }
    proof {
        assert(tile_orig_clip_loop_spec(
            shape@, sc_shape@, tc_rev@, ndim as nat, origin@, clipped@,
        ) == Some((origin@, clipped@))) by { reveal(tile_orig_clip_loop_spec); };
    }
    Ok((origin, clipped))
}

fn tile_coords_at_rev0(
    shape: &[usize],
    sc_shape: &[usize],
    tile_counts: &[usize],
    tile_idx: usize,
) -> (res: Result<(Vec<usize>, Vec<usize>), LpcodecError>)
    requires
        shape@.len() == sc_shape@.len(),
        tile_counts@.len() == shape@.len(),
    ensures
        match res {
            Ok((origin, clipped)) => {
                origin@.len() == shape@.len()
                && clipped@.len() == shape@.len()
                && (forall|d: int| #![trigger origin@[d], clipped@[d]] 0 <= d < shape@.len() ==>
                    origin@[d] + clipped@[d] <= shape@[d])
                && tile_coords_at_rev0_spec(shape@, sc_shape@, tile_counts@, tile_idx)
                    == Some((origin@, clipped@))
            }
            Err(_) => {
                tile_coords_at_rev0_spec(shape@, sc_shape@, tile_counts@, tile_idx).is_none()
            }
        },
{
    proof { reveal(tile_coords_at_rev0_spec); }
    let ndim = shape.len();
    if ndim == 0 {
        let o: Vec<usize> = Vec::new();
        let c: Vec<usize> = Vec::new();
        proof {
            assert(o@ =~= Seq::empty());
            assert(c@ =~= Seq::empty());
        }
        return Ok((o, c));
    }
    let tc_rev = tile_tc_rev_loop_exec(tile_counts, tile_idx)?;
    tile_orig_clip_loop_exec(shape, sc_shape, tc_rev.as_slice())
}


pub open spec fn rev0_dir_entry_len_spec(
    encoded: Seq<u8>,
    payload_offset: usize,
    dir_width: DirWidth,
    ti: int,
) -> usize {
    let entry_sz = dir_width.entry_bytes_spec() as int;
    let d_off: int = (payload_offset as int) + ti * entry_sz;
    match dir_width {
        DirWidth::U8 => ((encoded[d_off] as usize) + 1) as usize,
        DirWidth::U16 => {
            let b0 = encoded[d_off] as u16;
            let b1 = encoded[d_off + 1] as u16;
            (b0 | (b1 << 8u16)) as usize
        }
        DirWidth::U32 => {
            let b0 = encoded[d_off] as u32;
            let b1 = encoded[d_off + 1] as u32;
            let b2 = encoded[d_off + 2] as u32;
            let b3 = encoded[d_off + 3] as u32;
            (b0 | (b1 << 8u32) | (b2 << 16u32) | (b3 << 24u32)) as usize
        }
    }
}

#[inline]
pub(crate) fn read_rev0_dir_entry_len(
    encoded: &[u8],
    payload_offset: usize,
    dir_width: DirWidth,
    ti: usize,
    entry_sz: usize,
) -> (len: usize)
    requires
        entry_sz == dir_width.entry_bytes_spec(),
        (payload_offset as nat) + ((ti as nat) + 1) * (entry_sz as nat) <= encoded@.len(),
    ensures
        len == rev0_dir_entry_len_spec(encoded@, payload_offset, dir_width, ti as int),
{
    let _enc_len = encoded.len();
    proof {
        assert((ti as nat) * (entry_sz as nat) <= encoded@.len()
            && (payload_offset as nat) + (ti as nat) * (entry_sz as nat) <= encoded@.len()
            && (payload_offset as nat) + (ti as nat) * (entry_sz as nat) + (entry_sz as nat)
                == (payload_offset as nat) + ((ti as nat) + 1) * (entry_sz as nat))
            by (nonlinear_arith)
            requires
                entry_sz >= 0,
                (payload_offset as nat) + ((ti as nat) + 1) * (entry_sz as nat) <= encoded@.len();
        assert((ti as nat) * (entry_sz as nat) <= usize::MAX as nat);
        assert((payload_offset as nat) + (ti as nat) * (entry_sz as nat) <= usize::MAX as nat);
    }
    let d_off = payload_offset + ti * entry_sz;
    match dir_width {
        DirWidth::U8 => (encoded[d_off] as usize) + 1,
        DirWidth::U16 => {
            let b0 = encoded[d_off] as u16;
            let b1 = encoded[d_off + 1] as u16;
            (b0 | (b1 << 8u16)) as usize
        }
        DirWidth::U32 => {
            let b0 = encoded[d_off] as u32;
            let b1 = encoded[d_off + 1] as u32;
            let b2 = encoded[d_off + 2] as u32;
            let b3 = encoded[d_off + 3] as u32;
            (b0 | (b1 << 8u32) | (b2 << 16u32) | (b3 << 24u32)) as usize
        }
    }
}

#[verifier::opaque]
pub open spec fn parse_subchunk_dir_loop_spec(
    encoded: Seq<u8>,
    payload_offset: usize,
    dir_width: DirWidth,
    num_tiles: usize,
    ti: nat,
    cur: usize,
    acc: Seq<(usize, usize)>,
) -> Option<(Seq<(usize, usize)>, usize)>
    decreases (num_tiles as nat) - ti,
{
    if ti >= num_tiles as nat {
        Some((acc, cur))
    } else {
        let len = rev0_dir_entry_len_spec(encoded, payload_offset, dir_width, ti as int);
        let next_nat: nat = (cur as nat) + (len as nat);
        if len == 0 || next_nat > usize::MAX as nat || next_nat > encoded.len() {
            None
        } else {
            parse_subchunk_dir_loop_spec(
                encoded,
                payload_offset,
                dir_width,
                num_tiles,
                ti + 1,
                next_nat as usize,
                acc.push((cur, len)),
            )
        }
    }
}

#[verifier::opaque]
pub open spec fn parse_subchunk_directory_rev0_spec(
    encoded: Seq<u8>,
    payload_offset: usize,
    dir_width: DirWidth,
    num_tiles: usize,
) -> Option<Seq<(usize, usize)>> {
    if num_tiles == 0 {
        if (payload_offset as int) != encoded.len() {
            None
        } else {
            Some(Seq::empty())
        }
    } else if num_tiles == 1 {
        if (payload_offset as int) >= encoded.len() {
            None
        } else {
            Some(seq![(payload_offset, (encoded.len() - (payload_offset as int)) as usize)])
        }
    } else {
        let entry_sz = dir_width.entry_bytes_spec();
        let dir_bytes_nat: nat = (num_tiles as nat) * (entry_sz as nat);
        let data_start_nat: nat = (payload_offset as nat) + dir_bytes_nat;
        if dir_bytes_nat > usize::MAX as nat
            || data_start_nat > usize::MAX as nat
            || data_start_nat > encoded.len()
        {
            None
        } else {
            match parse_subchunk_dir_loop_spec(
                encoded,
                payload_offset,
                dir_width,
                num_tiles,
                0,
                data_start_nat as usize,
                Seq::empty(),
            ) {
                None => None,
                Some((slices, end_cur)) => {
                    if (end_cur as int) != encoded.len() {
                        None
                    } else {
                        Some(slices)
                    }
                }
            }
        }
    }
}

fn parse_subchunk_dir_loop_exec(
    encoded: &[u8],
    payload_offset: usize,
    dir_width: DirWidth,
    num_tiles: usize,
    data_start: usize,
) -> (res: Result<(Vec<(usize, usize)>, usize), LpcodecError>)
    requires
        (payload_offset as nat) + (num_tiles as nat) * (dir_width.entry_bytes_spec() as nat)
            == data_start as nat,
        data_start <= encoded@.len(),
    ensures
        match res {
            Ok((slices, cur)) => {
                slices@.len() == num_tiles
                && (forall|ti: int| #![trigger slices@[ti]] 0 <= ti < num_tiles ==>
                    slices@[ti].0 + slices@[ti].1 <= encoded@.len())
                && parse_subchunk_dir_loop_spec(
                    encoded@,
                    payload_offset,
                    dir_width,
                    num_tiles,
                    0,
                    data_start,
                    Seq::empty(),
                ) == Some((slices@, cur))
            }
            Err(_) => {
                parse_subchunk_dir_loop_spec(
                    encoded@,
                    payload_offset,
                    dir_width,
                    num_tiles,
                    0,
                    data_start,
                    Seq::empty(),
                ).is_none()
            }
        },
{
    let entry_sz = dir_width.entry_bytes();
    let ghost init_d = parse_subchunk_dir_loop_spec(
        encoded@,
        payload_offset,
        dir_width,
        num_tiles,
        0,
        data_start,
        Seq::empty(),
    );
    let mut slices: Vec<(usize, usize)> = Vec::with_capacity(num_tiles);
    proof { assert(slices@ =~= Seq::empty()); }
    let mut cur = data_start;
    let mut ti: usize = 0;
    while ti < num_tiles
        invariant
            0 <= ti <= num_tiles,
            entry_sz == dir_width.entry_bytes_spec(),
            1 <= entry_sz <= 4,
            (payload_offset as nat) + (num_tiles as nat) * (entry_sz as nat) == data_start as nat,
            data_start <= cur <= encoded@.len(),
            slices@.len() == ti,
            forall|k: int| #![trigger slices@[k]] 0 <= k < ti ==>
                slices@[k].0 + slices@[k].1 <= encoded@.len(),
            init_d
                == parse_subchunk_dir_loop_spec(
                    encoded@,
                    payload_offset,
                    dir_width,
                    num_tiles,
                    ti as nat,
                    cur,
                    slices@,
                ),
            init_d
                == parse_subchunk_dir_loop_spec(
                    encoded@,
                    payload_offset,
                    dir_width,
                    num_tiles,
                    0,
                    data_start,
                    Seq::empty(),
                ),
        decreases num_tiles - ti,
    {
        let ghost pre_s = slices@;
        let ghost pre_c = cur;
        proof {
            assert(((ti as nat) + 1) * (entry_sz as nat) <= (num_tiles as nat) * (entry_sz as nat))
                by (nonlinear_arith)
                requires ti < num_tiles, entry_sz >= 1;
        }
        let len = read_rev0_dir_entry_len(encoded, payload_offset, dir_width, ti, entry_sz);
        if len == 0 {
            proof {
                assert(parse_subchunk_dir_loop_spec(
                    encoded@, payload_offset, dir_width, num_tiles, ti as nat, pre_c, pre_s,
                ).is_none()) by { reveal(parse_subchunk_dir_loop_spec); };
            }
            return Err(LpcodecError::InvalidHeader("zero-length subchunk entry"));
        }
        let next = match cur.checked_add(len) {
            Some(v) => v,
            None => {
                proof {
                    assert(parse_subchunk_dir_loop_spec(
                        encoded@, payload_offset, dir_width, num_tiles, ti as nat, pre_c, pre_s,
                    ).is_none()) by { reveal(parse_subchunk_dir_loop_spec); };
                }
                return Err(LpcodecError::TruncatedInput);
            }
        };
        if next > encoded.len() {
            proof {
                assert(parse_subchunk_dir_loop_spec(
                    encoded@, payload_offset, dir_width, num_tiles, ti as nat, pre_c, pre_s,
                ).is_none()) by { reveal(parse_subchunk_dir_loop_spec); };
            }
            return Err(LpcodecError::TruncatedInput);
        }
        slices.push((cur, len));
        cur = next;
        proof {
            assert(slices@ =~= pre_s.push((pre_c, len)));
            assert(parse_subchunk_dir_loop_spec(
                encoded@, payload_offset, dir_width, num_tiles, ti as nat, pre_c, pre_s,
            ) == parse_subchunk_dir_loop_spec(
                encoded@, payload_offset, dir_width, num_tiles, (ti + 1) as nat, cur, slices@,
            )) by { reveal(parse_subchunk_dir_loop_spec); };
        }
        ti += 1;
    }
    proof {
        assert(parse_subchunk_dir_loop_spec(
            encoded@, payload_offset, dir_width, num_tiles, num_tiles as nat, cur, slices@,
        ) == Some((slices@, cur))) by { reveal(parse_subchunk_dir_loop_spec); };
    }
    Ok((slices, cur))
}

pub(crate) fn parse_subchunk_directory_rev0(
    encoded: &[u8],
    payload_offset: usize,
    dir_width: DirWidth,
    num_tiles: usize,
) -> (res: Result<Vec<(usize, usize)>, LpcodecError>)
    ensures
        match res {
            Ok(slices) => {
                slices@.len() == num_tiles
                && (forall|ti: int| #![trigger slices@[ti]] 0 <= ti < num_tiles ==>
                    slices@[ti].0 + slices@[ti].1 <= encoded@.len())
                && parse_subchunk_directory_rev0_spec(
                    encoded@,
                    payload_offset,
                    dir_width,
                    num_tiles,
                ) == Some(slices@)
            }
            Err(_) => {
                parse_subchunk_directory_rev0_spec(
                    encoded@,
                    payload_offset,
                    dir_width,
                    num_tiles,
                ).is_none()
            }
        },
{
    proof { reveal(parse_subchunk_directory_rev0_spec); }
    if num_tiles == 0 {
        if payload_offset != encoded.len() {
            return Err(LpcodecError::InvalidHeader("trailing bytes on empty chunk"));
        }
        let v: Vec<(usize, usize)> = Vec::new();
        proof { assert(v@ =~= Seq::empty()); }
        return Ok(v);
    }
    if num_tiles == 1 {
        if payload_offset >= encoded.len() {
            return Err(LpcodecError::TruncatedInput);
        }
        let mut v: Vec<(usize, usize)> = Vec::with_capacity(1);
        v.push((payload_offset, encoded.len() - payload_offset));
        proof {
            assert(v@ =~= seq![(payload_offset, (encoded@.len() - (payload_offset as int)) as usize)]);
        }
        return Ok(v);
    }

    let entry_sz = dir_width.entry_bytes();
    let dir_bytes = match num_tiles.checked_mul(entry_sz) {
        Some(v) => v,
        None => return Err(LpcodecError::InvalidHeader("directory byte overflow")),
    };
    let data_start = match payload_offset.checked_add(dir_bytes) {
        Some(v) => v,
        None => return Err(LpcodecError::InvalidHeader("directory offset overflow")),
    };
    if data_start > encoded.len() {
        return Err(LpcodecError::TruncatedInput);
    }

    let dl = parse_subchunk_dir_loop_exec(encoded, payload_offset, dir_width, num_tiles, data_start)?;
    let slices = dl.0;
    let cur = dl.1;
    if cur != encoded.len() {
        return Err(LpcodecError::InvalidHeader(
            "trailing bytes after subchunk directory payload",
        ));
    }
    Ok(slices)
}

fn clone_usize_vec_rev0(src: &[usize]) -> (out: Vec<usize>)
    ensures
        out@ == src@,
{
    let n = src.len();
    let mut out: Vec<usize> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == src@.len(),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> #[trigger] out@[k] == src@[k],
        decreases n - i,
    {
        out.push(src[i]);
        i += 1;
    }
    proof { assert(out@ =~= src@); }
    out
}

#[verifier::opaque]
pub open spec fn read_sc_dims_loop_spec(
    bb: Seq<nat>,
    pos: int,
    ndim: usize,
    has_zero_dim: bool,
    c: nat,
    acc: Seq<usize>,
) -> Option<(Seq<usize>, int)>
    decreases (ndim as nat) - c,
{
    if c >= ndim as nat {
        Some((acc, pos))
    } else {
        match decode_unsigned_subexp_spec(bb, pos, 8, 32) {
            None => None,
            Some((s_m1_64, p1)) => {
                let s_m1_nat = s_m1_64 as nat;
                if s_m1_nat > usize::MAX as nat {
                    None
                } else if has_zero_dim && s_m1_nat == 0 {
                    read_sc_dims_loop_spec(bb, p1, ndim, has_zero_dim, c + 1, acc.push(0usize))
                } else if s_m1_nat + 1 > usize::MAX as nat {
                    None
                } else {
                    read_sc_dims_loop_spec(
                        bb,
                        p1,
                        ndim,
                        has_zero_dim,
                        c + 1,
                        acc.push((s_m1_nat + 1) as usize),
                    )
                }
            }
        }
    }
}

fn read_sc_dims_loop_exec(
    reader: &mut BitReader<'_>,
    ndim: usize,
    has_zero_dim: bool,
) -> (res: Result<Vec<usize>, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(sc) => {
                sc@.len() == ndim
                && (!has_zero_dim ==> forall|k: int| 0 <= k < ndim ==> #[trigger] sc@[k] >= 1)
                && read_sc_dims_loop_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    ndim,
                    has_zero_dim,
                    0,
                    Seq::empty(),
                ) == Some((sc@, final(reader).pos() as int))
            }
            Err(_) => {
                read_sc_dims_loop_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    ndim,
                    has_zero_dim,
                    0,
                    Seq::empty(),
                ).is_none()
            }
        },
{
    let ghost bb = bytes_bits(old(reader).data_spec());
    let ghost p0 = old(reader).pos() as int;
    let ghost init_s = read_sc_dims_loop_spec(bb, p0, ndim, has_zero_dim, 0, Seq::empty());
    let mut sc_shape: Vec<usize> = Vec::with_capacity(ndim);
    proof { assert(sc_shape@ =~= Seq::empty()); }
    let mut c: usize = 0;
    while c < ndim
        invariant
            0 <= c <= ndim,
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            p0 == old(reader).pos() as int,
            sc_shape@.len() == c,
            !has_zero_dim ==> forall|k: int| 0 <= k < c ==> #[trigger] sc_shape@[k] >= 1,
            init_s
                == read_sc_dims_loop_spec(
                    bb,
                    reader.pos() as int,
                    ndim,
                    has_zero_dim,
                    c as nat,
                    sc_shape@,
                ),
            init_s == read_sc_dims_loop_spec(bb, p0, ndim, has_zero_dim, 0, Seq::empty()),
        decreases ndim - c,
    {
        let ghost pre_sc = sc_shape@;
        let ghost pi = reader.pos() as int;
        let s_m1_64 = match read_unsigned_subexp(reader, 8, 32) {
            Ok(v) => v,
            Err(e) => {
                proof {
                    assert(read_sc_dims_loop_spec(bb, pi, ndim, has_zero_dim, c as nat, pre_sc).is_none())
                        by { reveal(read_sc_dims_loop_spec); };
                }
                return Err(e);
            }
        };
        proof {
            lemma_pow2_eq_u64_shift(32);
            assert((1u64 << 32u32) == 0x1_0000_0000u64) by (bit_vector);
        }
        if (s_m1_64 as u128) > (usize::MAX as u128) {
            proof {
                assert(read_sc_dims_loop_spec(bb, pi, ndim, has_zero_dim, c as nat, pre_sc).is_none())
                    by { reveal(read_sc_dims_loop_spec); };
            }
            return Err(LpcodecError::InvalidHeader("subchunk dim exceeds usize"));
        }
        let s_m1 = s_m1_64 as usize;
        let s: usize = if has_zero_dim && s_m1 == 0 {
            0usize
        } else {
            match s_m1.checked_add(1) {
                Some(v) => v,
                None => {
                    proof {
                        assert(read_sc_dims_loop_spec(bb, pi, ndim, has_zero_dim, c as nat, pre_sc).is_none())
                            by { reveal(read_sc_dims_loop_spec); };
                    }
                    return Err(LpcodecError::InvalidHeader("subchunk dim overflow"));
                }
            }
        };
        sc_shape.push(s);
        proof {
            assert(sc_shape@ =~= pre_sc.push(s));
            assert(read_sc_dims_loop_spec(bb, pi, ndim, has_zero_dim, c as nat, pre_sc)
                == read_sc_dims_loop_spec(
                    bb,
                    reader.pos() as int,
                    ndim,
                    has_zero_dim,
                    (c + 1) as nat,
                    sc_shape@,
                )) by { reveal(read_sc_dims_loop_spec); };
        }
        c += 1;
    }
    proof {
        assert(read_sc_dims_loop_spec(bb, reader.pos() as int, ndim, has_zero_dim, ndim as nat, sc_shape@)
            == Some((sc_shape@, reader.pos() as int)))
            by { reveal(read_sc_dims_loop_spec); };
    }
    Ok(sc_shape)
}

#[verifier::opaque]
pub open spec fn read_4bit_usizes_loop_spec(
    bb: Seq<nat>,
    pos: int,
    cnt: usize,
    i: nat,
    acc: Seq<usize>,
) -> Option<(Seq<usize>, int)>
    decreases (cnt as nat) - i,
{
    if i >= cnt as nat {
        Some((acc, pos))
    } else if pos < 0 || pos + 4 > bb.len() {
        None
    } else {
        let v = wbits(bb, pos, 4nat) as usize;
        read_4bit_usizes_loop_spec(bb, pos + 4, cnt, i + 1, acc.push(v))
    }
}

fn read_4bit_usizes_exec(
    reader: &mut BitReader<'_>,
    cnt: usize,
) -> (res: Result<Vec<usize>, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(v) => {
                v@.len() == cnt
                && read_4bit_usizes_loop_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    cnt,
                    0,
                    Seq::empty(),
                ) == Some((v@, final(reader).pos() as int))
            }
            Err(_) => {
                read_4bit_usizes_loop_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    cnt,
                    0,
                    Seq::empty(),
                ).is_none()
            }
        },
{
    proof { lemma_bytes_bits(reader.data_spec()); }
    let ghost bb = bytes_bits(old(reader).data_spec());
    let ghost p0 = old(reader).pos() as int;
    let ghost init_r = read_4bit_usizes_loop_spec(bb, p0, cnt, 0, Seq::empty());
    let mut out: Vec<usize> = Vec::with_capacity(cnt);
    proof { assert(out@ =~= Seq::empty()); }
    let mut i: usize = 0;
    while i < cnt
        invariant
            0 <= i <= cnt,
            reader.wf(),
            reader.data_spec() == old(reader).data_spec(),
            bb == bytes_bits(old(reader).data_spec()),
            bb.len() == 8 * old(reader).data_spec().len(),
            crate::bitstream::is_bits(bb),
            p0 == old(reader).pos() as int,
            out@.len() == i,
            init_r == read_4bit_usizes_loop_spec(bb, reader.pos() as int, cnt, i as nat, out@),
            init_r == read_4bit_usizes_loop_spec(bb, p0, cnt, 0, Seq::empty()),
        decreases cnt - i,
    {
        let ghost pre_o = out@;
        let ghost pi = reader.pos() as int;
        let u = match reader.read_bits(4) {
            Ok(v) => v,
            Err(e) => {
                proof {
                    assert(read_4bit_usizes_loop_spec(bb, pi, cnt, i as nat, pre_o).is_none())
                        by { reveal(read_4bit_usizes_loop_spec); };
                }
                return Err(e);
            }
        };
        proof {
            lemma_wbits_bound(bb, pi, 4);
            lemma_pow2_eq_u64_shift(4);
            assert((1u64 << 4u32) == 16u64) by (bit_vector);
        }
        let vu = u as usize;
        out.push(vu);
        proof {
            assert(out@ =~= pre_o.push(vu));
            assert(read_4bit_usizes_loop_spec(bb, pi, cnt, i as nat, pre_o)
                == read_4bit_usizes_loop_spec(
                    bb,
                    reader.pos() as int,
                    cnt,
                    (i + 1) as nat,
                    out@,
                )) by { reveal(read_4bit_usizes_loop_spec); };
        }
        i += 1;
    }
    proof {
        assert(read_4bit_usizes_loop_spec(bb, reader.pos() as int, cnt, cnt as nat, out@)
            == Some((out@, reader.pos() as int)))
            by { reveal(read_4bit_usizes_loop_spec); };
    }
    Ok(out)
}

pub open spec fn valid_dim_plan_seqs_spec(
    perm: Seq<usize>,
    groups: Seq<usize>,
    ndim: usize,
) -> bool {
    perm.len() == ndim
        && is_valid_perm(perm, ndim as nat)
        && (ndim == 0 ==> groups.len() == 0)
        && (forall|i: int| 0 <= i < groups.len() ==> #[trigger] groups[i] >= 1)
        && crate::order::groups_sum(groups, 0) == (ndim as nat)
}

#[verifier::opaque]
pub open spec fn decode_rev0_plan_spec(
    bb: Seq<nat>,
    pos: int,
    ndim: usize,
) -> Option<(Seq<usize>, Seq<usize>, int)> {
    let id_perm = Seq::new(ndim as nat, |i: int| i as usize);
    let id_groups = Seq::new(ndim as nat, |_i: int| 1usize);
    if ndim < 2 {
        Some((id_perm, id_groups, pos))
    } else if pos < 0 || pos + 1 > bb.len() {
        None
    } else if bb[pos] != 0 {
        Some((id_perm, id_groups, pos + 1))
    } else {
        match read_4bit_usizes_loop_spec(bb, pos + 1, ndim, 0, Seq::empty()) {
            None => None,
            Some((perm, p1)) => {
                if p1 < 0 || p1 + 4 > bb.len() {
                    None
                } else {
                    let ng = wbits(bb, p1, 4nat) as usize;
                    match read_4bit_usizes_loop_spec(bb, p1 + 4, ng, 0, Seq::empty()) {
                        None => None,
                        Some((groups, p2)) => {
                            if !valid_dim_plan_seqs_spec(perm, groups, ndim) {
                                None
                            } else {
                                Some((perm, groups, p2))
                            }
                        }
                    }
                }
            }
        }
    }
}

fn read_rev0_plan_exec(
    reader: &mut BitReader<'_>,
    ndim: usize,
) -> (res: Result<DimPlan, LpcodecError>)
    requires
        old(reader).wf(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(pl) => {
                pl.wf(ndim as nat)
                && decode_rev0_plan_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    ndim,
                ) == Some((pl.perm_spec(), pl.groups_spec(), final(reader).pos() as int))
            }
            Err(_) => {
                decode_rev0_plan_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    ndim,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_rev0_plan_spec);
        lemma_bytes_bits(reader.data_spec());
    }
    let ghost bb = bytes_bits(old(reader).data_spec());
    if ndim < 2 {
        return Ok(DimPlan::identity_verified(ndim));
    }
    if reader.read_bit()? {
        return Ok(DimPlan::identity_verified(ndim));
    }
    let perm = read_4bit_usizes_exec(reader, ndim)?;
    let ghost p_ng = reader.pos() as int;
    let ng_u64 = reader.read_bits(4)?;
    proof {
        lemma_wbits_bound(bb, p_ng, 4);
        lemma_pow2_eq_u64_shift(4);
        assert((1u64 << 4u32) == 16u64) by (bit_vector);
    }
    let num_groups = ng_u64 as usize;
    let groups = read_4bit_usizes_exec(reader, num_groups)?;
    let pl = DimPlan::new(perm, groups)?;
    Ok(pl)
}

#[verifier::opaque]
pub open spec fn has_zero_usize_loop_spec(shape: Seq<usize>, i: nat) -> bool
    decreases shape.len() - i,
{
    if i >= shape.len() {
        false
    } else if shape[i as int] == 0 {
        true
    } else {
        has_zero_usize_loop_spec(shape, i + 1)
    }
}

fn has_zero_usize_exec(shape: &[usize]) -> (hz: bool)
    ensures
        hz == has_zero_usize_loop_spec(shape@, 0),
        !hz <==> (forall|k: int| 0 <= k < shape@.len() ==> #[trigger] shape@[k] >= 1),
{
    let n = shape.len();
    let ghost init_h = has_zero_usize_loop_spec(shape@, 0);
    let mut hz = false;
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == shape@.len(),
            !hz ==> forall|k: int| 0 <= k < i ==> #[trigger] shape@[k] >= 1,
            hz ==> exists|k: int| 0 <= k < i && shape@[k] == 0,
            init_h == (hz || has_zero_usize_loop_spec(shape@, i as nat)),
            init_h == has_zero_usize_loop_spec(shape@, 0),
        decreases n - i,
    {
        let ghost pre_h = hz;
        let v = shape[i];
        if v == 0 {
            hz = true;
        }
        proof {
            assert(has_zero_usize_loop_spec(shape@, i as nat)
                == ((v == 0) || has_zero_usize_loop_spec(shape@, (i + 1) as nat)))
                by { reveal(has_zero_usize_loop_spec); };
            assert((pre_h || has_zero_usize_loop_spec(shape@, i as nat))
                == (hz || has_zero_usize_loop_spec(shape@, (i + 1) as nat)));
        }
        i += 1;
    }
    proof {
        assert(!has_zero_usize_loop_spec(shape@, n as nat)) by { reveal(has_zero_usize_loop_spec); };
    }
    hz
}

pub struct Rev0NodataLossyFlags {
    pub nodata_kind: u64,
    pub nodata_bits_wire: u64,
    pub nodata: NodataValue,
    pub lossy_enabled: bool,
    pub lossy_is_exact: bool,
    pub chunk_key: Option<[u32; 4]>,
    pub allow_lossy_bg: bool,
    pub valid_range: ResolvedValidRange,
    pub chunk_int_mult: Option<u64>,
}

pub open spec fn decode_chunk_int_mult_opt_spec(
    bb: Seq<nat>,
    pos: int,
    dtype: Rev0Dtype,
) -> Option<(Option<u64>, int)> {
    if !dtype.is_float_spec() {
        if pos < 0 || pos + 1 > bb.len() {
            None
        } else if bb[pos] != 0 {
            match decode_unsigned_subexp_spec(bb, pos + 1, 4, 64) {
                None => None,
                Some((m_off, p2)) => {
                    let cm_nat: nat = (m_off as nat) + 2;
                    if cm_nat > u64::MAX as nat {
                        None
                    } else {
                        Some((Some(cm_nat as u64), p2))
                    }
                }
            }
        } else {
            Some((None, pos + 1))
        }
    } else {
        Some((None, pos))
    }
}

#[verifier::opaque]
pub open spec fn decode_rev0_nodata_and_lossy_flags_spec(
    bb: Seq<nat>,
    p0: int,
    dtype: Rev0Dtype,
    allow_lossy_spec: bool,
) -> Option<(Rev0NodataLossyFlags, int)> {
    if p0 < 0 || p0 + 2 > bb.len() {
        None
    } else {
        let nodata_kind = wbits(bb, p0, 2nat) as u64;
        let w = dtype.bit_width_spec();
        let wm = dtype.width_mask_spec();
        let nd_opt: Option<(NodataValue, u64, int)> = if nodata_kind == 0 {
            Some((NodataValue::None, 0u64, p0 + 2))
        } else if nodata_kind == 1 {
            if p0 + 2 + (w as int) > bb.len() {
                None
            } else {
                let b = (wbits(bb, p0 + 2, w as nat) as u64) & wm;
                Some((NodataValue::Bits(b), b, p0 + 2 + (w as int)))
            }
        } else if nodata_kind == 2 {
            if !dtype.is_float_spec() {
                None
            } else {
                Some((NodataValue::FloatNaN, 0u64, p0 + 2))
            }
        } else {
            None
        };
        match nd_opt {
            None => None,
            Some((nodata, nodata_bits_wire, p1)) => {
                if p1 < 0 || p1 + 1 > bb.len() {
                    None
                } else {
                    let lossy_enabled = bb[p1] != 0;
                    if lossy_enabled && !allow_lossy_spec {
                        None
                    } else {
                        let vr_none = ResolvedValidRange {
                            min_raw: None,
                            max_raw: None,
                        };
                        let lm_opt: Option<(
                            Option<[u32; 4]>,
                            bool,
                            ResolvedValidRange,
                            bool,
                            Option<u64>,
                            int,
                        )> = if lossy_enabled {
                            let kv_opt: Option<(Option<[u32; 4]>, bool, ResolvedValidRange, int)> =
                                if p1 + 2 > bb.len() {
                                    None
                                } else if bb[p1 + 1] != 0 {
                                    if p1 + 131 > bb.len() {
                                        None
                                    } else {
                                        let k0 = wbits(bb, p1 + 2, 32nat) as u32;
                                        let k1 = wbits(bb, p1 + 34, 32nat) as u32;
                                        let k2 = wbits(bb, p1 + 66, 32nat) as u32;
                                        let k3 = wbits(bb, p1 + 98, 32nat) as u32;
                                        let abg = bb[p1 + 130] != 0;
                                        match decode_valid_range_spec(bb, p1 + 131, dtype) {
                                            Some((vr, p_vr)) => {
                                                Some((Some([k0, k1, k2, k3]), abg, vr, p_vr))
                                            }
                                            None => None,
                                        }
                                    }
                                } else {
                                    match decode_valid_range_spec(bb, p1 + 2, dtype) {
                                        Some((vr, p_vr)) => Some((None, true, vr, p_vr)),
                                        None => None,
                                    }
                                };
                            match kv_opt {
                                None => None,
                                Some((ck, abg, vr, p_vr)) => {
                                    if p_vr < 0 || p_vr + 1 > bb.len() {
                                        None
                                    } else {
                                        let lossy_is_exact = bb[p_vr] != 0;
                                        if lossy_is_exact {
                                            match decode_chunk_int_mult_opt_spec(
                                                bb,
                                                p_vr + 1,
                                                dtype,
                                            ) {
                                                Some((cm, p2)) => {
                                                    Some((ck, abg, vr, true, cm, p2))
                                                }
                                                None => None,
                                            }
                                        } else {
                                            Some((ck, abg, vr, false, None, p_vr + 1))
                                        }
                                    }
                                }
                            }
                        } else {
                            match decode_chunk_int_mult_opt_spec(bb, p1 + 1, dtype) {
                                Some((cm, p2)) => Some((None, false, vr_none, false, cm, p2)),
                                None => None,
                            }
                        };
                        match lm_opt {
                            None => None,
                            Some((
                                chunk_key,
                                allow_lossy_bg,
                                valid_range,
                                lossy_is_exact,
                                chunk_int_mult,
                                p2,
                            )) => {
                                Some((
                                    Rev0NodataLossyFlags {
                                        nodata_kind,
                                        nodata_bits_wire,
                                        nodata,
                                        lossy_enabled,
                                        lossy_is_exact,
                                        chunk_key,
                                        allow_lossy_bg,
                                        valid_range,
                                        chunk_int_mult,
                                    },
                                    p2,
                                ))
                            }
                        }
                    }
                }
            }
        }
    }
}

proof fn lemma_rev0_base_dtype_width_mask_eq(dtype: Rev0Dtype)
    ensures
        match dtype.to_base_dtype_spec() {
            Some(bdt) => {
                bdt.width_mask_spec() == dtype.width_mask_spec()
                && bdt.is_float_spec() == dtype.is_float_spec()
            }
            None => true,
        },
{
    assert(sub(1u64 << 8u32, 1u64) == 0xFFu64) by (bit_vector);
    assert(sub(1u64 << 16u32, 1u64) == 0xFFFFu64) by (bit_vector);
    assert(sub(1u64 << 32u32, 1u64) == 0xFFFF_FFFFu64) by (bit_vector);
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(60))]
fn read_rev0_nodata_and_lossy_flags_exec(
    reader: &mut BitReader<'_>,
    dtype: Rev0Dtype,
    allow_lossy_spec: bool,
) -> (res: Result<Rev0NodataLossyFlags, LpcodecError>)
    requires
        old(reader).wf(),
        dtype.is_canonical_spec(),
    ensures
        final(reader).wf(),
        final(reader).data_spec() == old(reader).data_spec(),
        match res {
            Ok(fl) => {
                fl.valid_range.wf(dtype)
                && (!allow_lossy_spec ==> !fl.lossy_enabled)
                && (match dtype.to_base_dtype_spec() {
                    Some(bdt) => fl.nodata.wf_for_dtype_spec(bdt),
                    None => !matches!(fl.nodata, NodataValue::FloatNaN),
                })
                && decode_rev0_nodata_and_lossy_flags_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    dtype,
                    allow_lossy_spec,
                ) == Some((fl, final(reader).pos() as int))
            }
            Err(_) => {
                decode_rev0_nodata_and_lossy_flags_spec(
                    bytes_bits(old(reader).data_spec()),
                    old(reader).pos() as int,
                    dtype,
                    allow_lossy_spec,
                ).is_none()
            }
        },
{
    proof {
        reveal(decode_rev0_nodata_and_lossy_flags_spec);
        lemma_bytes_bits(reader.data_spec());
        lemma_rev0_base_dtype_width_mask_eq(dtype);
    }
    let ghost bb = bytes_bits(old(reader).data_spec());
    let ghost p0 = reader.pos() as int;
    let nodata_kind = reader.read_bits(2)?;
    proof {
        lemma_wbits_bound(bb, p0, 2);
        lemma_pow2_eq_u64_shift(2);
        assert((1u64 << 2u32) == 4u64) by (bit_vector);
    }
    let mut nodata_bits_wire: u64 = 0u64;
    let nodata: NodataValue = if nodata_kind == 0 {
        NodataValue::None
    } else if nodata_kind == 1 {
        let raw_nd = reader.read_bits(dtype.bit_width())?;
        let wm = dtype.width_mask();
        let b = raw_nd & wm;
        proof { assert(((raw_nd & wm) & wm) == (raw_nd & wm)) by (bit_vector); }
        nodata_bits_wire = b;
        NodataValue::Bits(b)
    } else if nodata_kind == 2 {
        if !dtype.is_float() {
            return Err(LpcodecError::InvalidHeader(
                "FloatNaN nodata requires float dtype",
            ));
        }
        NodataValue::FloatNaN
    } else {
        return Err(LpcodecError::InvalidHeader("invalid nodata kind"));
    };

    let lossy_enabled = reader.read_bit()?;
    if lossy_enabled && !allow_lossy_spec {
        return Err(LpcodecError::InvalidHeader(
            "nested SmoothKnot packet cannot enable lossy mode",
        ));
    }

    let mut chunk_key: Option<[u32; 4]> = None;
    let mut allow_lossy_bg = false;
    let mut valid_range = ResolvedValidRange {
        min_raw: None,
        max_raw: None,
    };
    proof { assert(valid_range.wf(dtype)); }
    let mut lossy_is_exact = false;
    let mut chunk_int_mult: Option<u64> = None;

    if lossy_enabled {
        if reader.read_bit()? {
            let ghost pk0 = reader.pos() as int;
            let k0_64 = reader.read_bits(32)?;
            let ghost pk1 = reader.pos() as int;
            let k1_64 = reader.read_bits(32)?;
            let ghost pk2 = reader.pos() as int;
            let k2_64 = reader.read_bits(32)?;
            let ghost pk3 = reader.pos() as int;
            let k3_64 = reader.read_bits(32)?;
            proof {
                lemma_wbits_bound(bb, pk0, 32);
                lemma_wbits_bound(bb, pk1, 32);
                lemma_wbits_bound(bb, pk2, 32);
                lemma_wbits_bound(bb, pk3, 32);
                lemma_pow2_eq_u64_shift(32);
                assert((1u64 << 32u32) == 0x1_0000_0000u64) by (bit_vector);
            }
            allow_lossy_bg = reader.read_bit()?;
            chunk_key = Some([k0_64 as u32, k1_64 as u32, k2_64 as u32, k3_64 as u32]);
        } else {
            allow_lossy_bg = true;
        }
        valid_range = read_valid_range(reader, dtype)?;
        lossy_is_exact = reader.read_bit()?;
        if lossy_is_exact && !dtype.is_float() {
            if reader.read_bit()? {
                let m_off = read_unsigned_subexp(reader, 4, 64)?;
                let cm = match m_off.checked_add(2) {
                    Some(v) => v,
                    None => return Err(LpcodecError::InvalidHeader("chunk int_mult overflow")),
                };
                chunk_int_mult = Some(cm);
            }
        }
    } else if !dtype.is_float() {
        if reader.read_bit()? {
            let m_off = read_unsigned_subexp(reader, 4, 64)?;
            let cm = match m_off.checked_add(2) {
                Some(v) => v,
                None => return Err(LpcodecError::InvalidHeader("chunk int_mult overflow")),
            };
            chunk_int_mult = Some(cm);
        }
    }

    Ok(Rev0NodataLossyFlags {
        nodata_kind,
        nodata_bits_wire,
        nodata,
        lossy_enabled,
        lossy_is_exact,
        chunk_key,
        allow_lossy_bg,
        valid_range,
        chunk_int_mult,
    })
}

#[verifier::opaque]
pub open spec fn parse_chunk_header_base_rev0_spec(
    encoded: Seq<u8>,
    max_elements: usize,
    allow_lossy_spec: bool,
) -> Option<(Rev0ChunkHeaderSpec, Option<usize>)> {
    if encoded.len() > (usize::MAX / 8) as nat
        || encoded.len() < 8
        || !(encoded.subrange(0, 8) =~= REV0_MAGIC@)
    {
        None
    } else {
        let bb = bytes_bits(encoded);
        match decode_dtype_header_spec(bb, 64) {
            None => None,
            Some((dtype, p_dt)) => {
                if p_dt < 0 || p_dt + 6 > bb.len() {
                    None
                } else {
                    let ndim = wbits(bb, p_dt, 4nat) as usize;
                    let chunk_is_raw = bb[p_dt + 4] != 0;
                    let has_ext = bb[p_dt + 5] != 0;
                    if ndim > 15 || has_ext {
                        None
                    } else if chunk_is_raw {
                        match decode_rev0_dims_spec(bb, p_dt + 6, ndim as nat) {
                            None => None,
                            Some((shape, p_dims)) => {
                                let ne_nat = shape_prod_spec(shape, shape.len() as int);
                                if ne_nat > usize::MAX as nat
                                    || ne_nat > (max_elements as nat)
                                    || !align_zero_padded_spec(bb, p_dims)
                                {
                                    None
                                } else {
                                    let payload_offset = (((p_dims as nat) + 7) / 8) as usize;
                                    let id_perm = Seq::new(ndim as nat, |i: int| i as usize);
                                    let id_groups = Seq::new(ndim as nat, |_i: int| 1usize);
                                    Some((
                                        Rev0ChunkHeaderSpec {
                                            tile: Rev0TileHdrSpec {
                                                dtype,
                                                ndim,
                                                chunk_is_raw: true,
                                                nodata: NodataValue::None,
                                                allow_lossy_bg: false,
                                                chunk_int_mult: None,
                                                chunk_key: None,
                                                valid_range: ResolvedValidRange {
                                                    min_raw: None,
                                                    max_raw: None,
                                                },
                                                perm: id_perm,
                                                groups: id_groups,
                                                lossy_spec: None,
                                                cat_dict: None,
                                            },
                                            lossy_enabled: false,
                                            shape,
                                            num_elems: ne_nat as usize,
                                            sc_shape: shape,
                                            dir_width: DirWidth::U16,
                                            payload_offset,
                                        },
                                        None,
                                    ))
                                }
                            }
                        }
                    } else {
                        match decode_rev0_nodata_and_lossy_flags_spec(
                            bb,
                            p_dt + 6,
                            dtype,
                            allow_lossy_spec,
                        ) {
                            None => None,
                            Some((fl, p2)) => match decode_rev0_dims_spec(bb, p2, ndim as nat) {
                                None => None,
                                Some((shape, p3)) => {
                                    let ne_nat = shape_prod_spec(shape, shape.len() as int);
                                    if ne_nat > usize::MAX as nat
                                        || ne_nat > (max_elements as nat)
                                    {
                                        None
                                    } else if p3 < 0 || p3 + 1 > bb.len() {
                                        None
                                    } else {
                                        let num_elems = ne_nat as usize;
                                        let has_zero_dim = has_zero_usize_loop_spec(shape, 0);
                                        let single_tile = bb[p3] != 0;
                                        let sc_opt: Option<(Seq<usize>, int)> = if single_tile {
                                            Some((shape, p3 + 1))
                                        } else {
                                            read_sc_dims_loop_spec(
                                                bb,
                                                p3 + 1,
                                                ndim,
                                                has_zero_dim,
                                                0,
                                                Seq::empty(),
                                            )
                                        };
                                        match sc_opt {
                                            None => None,
                                            Some((sc_shape, p4)) => {
                                                match decode_rev0_plan_spec(bb, p4, ndim) {
                                                    None => None,
                                                    Some((perm, groups, p5)) => {
                                                        match count_grid_tiles_checked_spec(
                                                            shape, sc_shape,
                                                        ) {
                                                            None => None,
                                                            Some((_tc, num_tiles)) => {
                                                                let ls_opt: Option<(
                                                                    Option<Rev0LossySpecView>,
                                                                    Option<usize>,
                                                                    int,
                                                                )> = if fl.lossy_enabled && !fl.lossy_is_exact {
                                                                    match decode_lossy_spec_header_meta_spec(
                                                                        bb, p5, dtype, shape,
                                                                    ) {
                                                                        Some((sp, kl, p6)) => {
                                                                            Some((Some(sp), kl, p6))
                                                                        }
                                                                        None => None,
                                                                    }
                                                                } else {
                                                                    Some((None, None, p5))
                                                                };
                                                                match ls_opt {
                                                                    None => None,
                                                                    Some((
                                                                        lossy_spec,
                                                                        knot_pkt_len,
                                                                        p6,
                                                                    )) => {
                                                                        match decode_cat_dict_opt_spec(
                                                                            bb,
                                                                            p6,
                                                                            dtype,
                                                                            fl.nodata_kind,
                                                                            fl.nodata_bits_wire,
                                                                        ) {
                                                                            None => None,
                                                                            Some((cat_dict, p7)) => {
                                                                                let dw_opt: Option<(
                                                                                    DirWidth,
                                                                                    int,
                                                                                )> = if num_tiles >= 2
                                                                                {
                                                                                    decode_dir_width_spec(
                                                                                        bb, p7,
                                                                                    )
                                                                                } else {
                                                                                    Some((
                                                                                        DirWidth::U16,
                                                                                        p7,
                                                                                    ))
                                                                                };
                                                                                match dw_opt {
                                                                                    None => None,
                                                                                    Some((
                                                                                        dir_width,
                                                                                        p8,
                                                                                    )) => {
                                                                                        if !align_zero_padded_spec(bb, p8) {
                                                                                            None
                                                                                        } else {
                                                                                            let payload_offset = (((p8 as nat) + 7) / 8) as usize;
                                                                                            Some((
                                                                                                Rev0ChunkHeaderSpec {
                                                                                                    tile: Rev0TileHdrSpec {
                                                                                                        dtype,
                                                                                                        ndim,
                                                                                                        chunk_is_raw: false,
                                                                                                        nodata: fl.nodata,
                                                                                                        allow_lossy_bg: fl.allow_lossy_bg,
                                                                                                        chunk_int_mult: fl.chunk_int_mult,
                                                                                                        chunk_key: fl.chunk_key,
                                                                                                        valid_range: fl.valid_range,
                                                                                                        perm,
                                                                                                        groups,
                                                                                                        lossy_spec,
                                                                                                        cat_dict,
                                                                                                    },
                                                                                                    lossy_enabled: fl.lossy_enabled,
                                                                                                    shape,
                                                                                                    num_elems,
                                                                                                    sc_shape,
                                                                                                    dir_width,
                                                                                                    payload_offset,
                                                                                                },
                                                                                                knot_pkt_len,
                                                                                            ))
                                                                                        }
                                                                                    }
                                                                                }
                                                                            }
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            },
                        }
                    }
                }
            }
        }
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(100))]
pub(crate) fn parse_chunk_header_base_rev0(
    encoded: &[u8],
    max_elements: usize,
    allow_lossy_spec: bool,
) -> (res: Result<(Rev0ChunkHeader, Option<usize>), LpcodecError>)
    ensures
        match res {
            Ok((hdr, klen)) => {
                hdr.wf()
                && hdr.num_elems <= max_elements
                && hdr.payload_offset <= encoded@.len()
                && (!allow_lossy_spec ==> !hdr.lossy_enabled && klen.is_none())
                && parse_chunk_header_base_rev0_spec(encoded@, max_elements, allow_lossy_spec)
                    == Some((hdr.spec_view(), klen))
            }
            Err(_) => {
                parse_chunk_header_base_rev0_spec(encoded@, max_elements, allow_lossy_spec).is_none()
            }
        },
{
    proof { reveal(parse_chunk_header_base_rev0_spec); }
    if encoded.len() > (usize::MAX / 8) {
        return Err(LpcodecError::InvalidHeader("chunk exceeds bit-index limit"));
    }
    let ghost bb = bytes_bits(encoded@);
    proof { lemma_bytes_bits(encoded@); }
    let mut reader = BitReader::new(encoded);
    let magic = reader.read_aligned_bytes(8)?;
    if magic[0] != REV0_MAGIC[0]
        || magic[1] != REV0_MAGIC[1]
        || magic[2] != REV0_MAGIC[2]
        || magic[3] != REV0_MAGIC[3]
        || magic[4] != REV0_MAGIC[4]
        || magic[5] != REV0_MAGIC[5]
        || magic[6] != REV0_MAGIC[6]
        || magic[7] != REV0_MAGIC[7]
    {
        proof {
            if encoded@.subrange(0, 8) =~= REV0_MAGIC@ {
                assert forall|k: int| 0 <= k < 8 implies magic@[k] == REV0_MAGIC@[k] by {
                    assert(magic@[k] == encoded@.subrange(0, 8)[k]);
                };
                assert(false);
            }
        }
        return Err(bad_magic_header_error(magic));
    }
    proof { assert(encoded@.subrange(0, 8) =~= REV0_MAGIC@); }

    let dtype = match read_dtype_header(&mut reader) {
        Ok(dt) => dt,
        Err(e) => {
            if encoded.len() >= 16
                && encoded[8] == 0xFF
                && encoded[9] == b'F'
                && encoded[10] == b'R'
                && encoded[11] == b'M'
                && encoded[12] == 0
                && encoded[13] == 0
                && encoded[14] == 0
                && encoded[15] == 0
            {
                return Err(LpcodecError::InvalidHeader(
                    "dithered streaming frame at frame_index > 0 must be concatenated via mux_subchunk_frames before decoding",
                ));
            }
            return Err(e);
        }
    };
    let ghost p_dt = reader.pos() as int;
    let ndim_u64 = reader.read_bits(4)?;
    proof {
        lemma_wbits_bound(bb, p_dt, 4);
        lemma_pow2_eq_u64_shift(4);
        assert((1u64 << 4u32) == 16u64) by (bit_vector);
    }
    let ndim = ndim_u64 as usize;
    let chunk_is_raw = reader.read_bit()?;
    let has_ext = reader.read_bit()?;
    if ndim > 15 {
        return Err(LpcodecError::InvalidHeader("ndim exceeds 15"));
    }
    if has_ext {
        return Err(LpcodecError::UnsupportedExtension);
    }

    if chunk_is_raw {
        let shape = read_rev0_dims_verified(&mut reader, ndim)?;
        let num_elems = checked_shape_product_rev0(shape.as_slice())?;
        if num_elems > max_elements {
            return Err(LpcodecError::ElementLimitExceeded {
                requested: num_elems,
                limit: max_elements,
            });
        }
        let payload_offset = reader.align_to_byte_offset()?;
        let sc_shape = clone_usize_vec_rev0(shape.as_slice());
        let plan = DimPlan::identity_verified(ndim);
        let vr_none = ResolvedValidRange {
            min_raw: None,
            max_raw: None,
        };
        proof {
            assert(vr_none.wf(dtype));
            if num_elems > 0 {
                crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape@, shape@.len() as int);
            }
        }
        return Ok((
            Rev0ChunkHeader {
                tile: Rev0TileHdr {
                    dtype,
                    ndim,
                    chunk_is_raw: true,
                    nodata: NodataValue::None,
                    allow_lossy_bg: false,
                    chunk_int_mult: None,
                    chunk_key: None,
                    valid_range: vr_none,
                    plan,
                    lossy_spec: None,
                    cat_dict: None,
                },
                lossy_enabled: false,
                shape,
                num_elems,
                sc_shape,
                dir_width: DirWidth::U16,
                payload_offset,
            },
            None,
        ));
    }

    let fl = read_rev0_nodata_and_lossy_flags_exec(&mut reader, dtype, allow_lossy_spec)?;
    let nodata_kind = fl.nodata_kind;
    let nodata_bits_wire = fl.nodata_bits_wire;
    let nodata = fl.nodata;
    let lossy_enabled = fl.lossy_enabled;
    let lossy_is_exact = fl.lossy_is_exact;
    let chunk_key = fl.chunk_key;
    let allow_lossy_bg = fl.allow_lossy_bg;
    let valid_range = fl.valid_range;
    let chunk_int_mult = fl.chunk_int_mult;

    let shape = read_rev0_dims_verified(&mut reader, ndim)?;
    let num_elems = checked_shape_product_rev0(shape.as_slice())?;
    if num_elems > max_elements {
        return Err(LpcodecError::ElementLimitExceeded {
            requested: num_elems,
            limit: max_elements,
        });
    }

    let has_zero_dim = has_zero_usize_exec(shape.as_slice());
    let single_tile = reader.read_bit()?;
    let sc_shape: Vec<usize> = if single_tile {
        clone_usize_vec_rev0(shape.as_slice())
    } else {
        read_sc_dims_loop_exec(&mut reader, ndim, has_zero_dim)?
    };
    proof {
        if num_elems > 0 {
            crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape@, shape@.len() as int);
            assert(!has_zero_dim);
        }
    }

    let plan = read_rev0_plan_exec(&mut reader, ndim)?;
    let cg_pair = count_grid_tiles_checked(shape.as_slice(), sc_shape.as_slice())?;
    let num_tiles = cg_pair.1;

    let lossy_spec: Option<Rev0LossySpec>;
    let knot_pkt_len: Option<usize>;
    if lossy_enabled && !lossy_is_exact {
        let ls_pair = read_lossy_spec_header_meta(&mut reader, dtype, shape.as_slice())?;
        lossy_spec = Some(ls_pair.0);
        knot_pkt_len = ls_pair.1;
    } else {
        lossy_spec = None;
        knot_pkt_len = None;
    }
    let cat_dict = Rev0CategoricalDict::read_opt(&mut reader, dtype, nodata_kind, nodata_bits_wire)?;
    let dir_width = if num_tiles >= 2 {
        read_dir_width(&mut reader)?
    } else {
        DirWidth::U16
    };
    let payload_offset = reader.align_to_byte_offset()?;

    Ok((
        Rev0ChunkHeader {
            tile: Rev0TileHdr {
                dtype,
                ndim,
                chunk_is_raw: false,
                nodata,
                allow_lossy_bg,
                chunk_int_mult,
                chunk_key,
                valid_range,
                plan,
                lossy_spec,
                cat_dict,
            },
            lossy_enabled,
            shape,
            num_elems,
            sc_shape,
            dir_width,
            payload_offset,
        },
        knot_pkt_len,
    ))
}

#[verifier::opaque]
pub open spec fn pack_raw_u64_bits_loop_spec(
    raw_elems: Seq<u64>,
    wm: u64,
    w: u32,
    i: nat,
    acc: Seq<nat>,
) -> Seq<nat>
    decreases raw_elems.len() - i,
{
    if i >= raw_elems.len() {
        acc
    } else {
        pack_raw_u64_bits_loop_spec(
            raw_elems,
            wm,
            w,
            i + 1,
            acc + bits_of((raw_elems[i as int] & wm) as nat, w as nat),
        )
    }
}

pub open spec fn bits_to_padded_bytes_spec(w_bits: Seq<nat>) -> Seq<u8> {
    let pad: nat = if w_bits.len() % 8 == 0 {
        0
    } else {
        (8 - w_bits.len() % 8) as nat
    };
    let padded = w_bits + crate::bitstream::zeros_seq(pad);
    let nb: nat = (w_bits.len() + 7) / 8;
    Seq::new(nb, |bi: int| wbits(padded, 8 * bi, 8nat) as u8)
}

#[verifier::opaque]
pub open spec fn pack_raw_u64_array_rev0_spec(
    raw_elems: Seq<u64>,
    dt: Rev0Dtype,
) -> Option<Seq<u8>> {
    let exp_nat = packed_byte_len_spec(dt, raw_elems.len());
    if exp_nat > usize::MAX as nat {
        None
    } else {
        match dt.to_base_dtype_spec() {
            Some(bdt) => Some(crate::tile_proof::u64_elems_to_le_bytes_spec(raw_elems, bdt)),
            None => {
                let w = dt.bit_width_spec();
                let wm = dt.width_mask_spec();
                let w_bits = pack_raw_u64_bits_loop_spec(raw_elems, wm, w, 0, Seq::empty());
                Some(bits_to_padded_bytes_spec(w_bits))
            }
        }
    }
}

pub(crate) fn pack_raw_u64_array_rev0(
    raw_elems: &[u64],
    dt: Rev0Dtype,
) -> (res: Result<Vec<u8>, LpcodecError>)
    requires
        dt.is_canonical_spec(),
    ensures
        match res {
            Ok(bytes) => {
                bytes@.len() as nat == packed_byte_len_spec(dt, raw_elems@.len())
                && pack_raw_u64_array_rev0_spec(raw_elems@, dt) == Some(bytes@)
            }
            Err(_) => pack_raw_u64_array_rev0_spec(raw_elems@, dt).is_none(),
        },
{
    proof { reveal(pack_raw_u64_array_rev0_spec); }
    let n = raw_elems.len();
    let expected_bytes = match packed_byte_len_checked(dt, n) {
        Some(v) => v,
        None => return Err(LpcodecError::InvalidHeader("packed byte length overflow")),
    };
    if let Some(bdt) = dt.to_base_dtype() {
        proof {
            let bw_nat = bdt.byte_width_spec() as nat;
            let w_nat = dt.bit_width_spec() as nat;
            assert(w_nat == 8 * bw_nat);
            let nb: nat = (n as nat) * bw_nat;
            assert((n as nat) * w_nat == 8 * nb) by (nonlinear_arith)
                requires w_nat == 8 * bw_nat, nb == (n as nat) * bw_nat;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                ((n as nat) * w_nat + 7) as int,
                8,
                nb as int,
                7,
            );
            assert(expected_bytes as nat == nb);
        }
        let out = crate::tile_proof::pack_u64_to_le_bytes(raw_elems, bdt);
        proof {
            crate::tile_proof::lemma_u64_elems_to_le_bytes_len(raw_elems@, bdt);
        }
        return Ok(out);
    }

    let w = dt.bit_width();
    let wm = dt.width_mask();
    let mut bw = BitWriter::new();
    let ghost init_b = pack_raw_u64_bits_loop_spec(raw_elems@, wm, w, 0, Seq::empty());
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == raw_elems@.len(),
            bw.wf(),
            1 <= w <= 63,
            w == dt.bit_width_spec(),
            wm == dt.width_mask_spec(),
            bw.bits().len() == (i as nat) * (w as nat),
            init_b == pack_raw_u64_bits_loop_spec(raw_elems@, wm, w, i as nat, bw.bits()),
            init_b == pack_raw_u64_bits_loop_spec(raw_elems@, wm, w, 0, Seq::empty()),
        decreases n - i,
    {
        let ghost pre_b = bw.bits();
        let raw_i = raw_elems[i];
        let val = raw_i & wm;
        bw.write_bits(val, w);
        proof {
            lemma_pow2_eq_u64_shift(w);
            assert(((raw_i & wm) & (((1u64 << w) - 1) as u64)) == (raw_i & wm))
                by (bit_vector)
                requires wm == sub(1u64 << w, 1u64), 1u32 <= w <= 63u32;
            crate::bitstream::lemma_bits_of(val as nat, w as nat);
            assert(bw.bits() =~= pre_b + bits_of(val as nat, w as nat));
            assert(((i as nat) + 1) * (w as nat) == (i as nat) * (w as nat) + (w as nat))
                by (nonlinear_arith);
            assert(pack_raw_u64_bits_loop_spec(raw_elems@, wm, w, i as nat, pre_b)
                == pack_raw_u64_bits_loop_spec(raw_elems@, wm, w, (i + 1) as nat, bw.bits()))
                by { reveal(pack_raw_u64_bits_loop_spec); };
        }
        i += 1;
    }
    let ghost w_bits = bw.bits();
    let bytes = bw.finish();
    proof {
        assert(pack_raw_u64_bits_loop_spec(raw_elems@, wm, w, n as nat, w_bits) == w_bits)
            by { reveal(pack_raw_u64_bits_loop_spec); };
        assert(w_bits.len() == (n as nat) * (w as nat));
        assert(bytes@.len() == expected_bytes);
        lemma_bytes_bits(bytes@);
        let pad: nat = if w_bits.len() % 8 == 0 {
            0
        } else {
            (8 - w_bits.len() % 8) as nat
        };
        let padded = w_bits + crate::bitstream::zeros_seq(pad);
        assert(bytes_bits(bytes@) =~= padded);
        assert forall|bi: int| 0 <= bi < bytes@.len() implies
            #[trigger] bytes@[bi] == bits_to_padded_bytes_spec(w_bits)[bi]
        by {
            assert(wbits(bytes_bits(bytes@), 8 * bi, 8nat) == bytes@[bi] as nat);
            assert(wbits(padded, 8 * bi, 8nat) == wbits(bytes_bits(bytes@), 8 * bi, 8nat));
        };
        assert(bytes@ =~= bits_to_padded_bytes_spec(w_bits));
    }
    Ok(bytes)
}

#[verifier::opaque]
pub open spec fn scatter_one_tile_loop_spec(
    tile_raw: Seq<u64>,
    origin: Seq<usize>,
    clipped: Seq<usize>,
    clip_strides: Seq<usize>,
    full_strides: Seq<usize>,
    n_total: usize,
    li: nat,
    n_tile: usize,
    flat: Seq<u64>,
) -> Option<Seq<u64>>
    decreases (n_tile as nat) - li,
{
    if li >= n_tile as nat {
        Some(flat)
    } else {
        match compute_elem_global_idx_rev0_spec(
            li as usize,
            origin,
            clipped,
            clip_strides,
            full_strides,
        ) {
            None => None,
            Some(g_off) => {
                if g_off >= n_total {
                    None
                } else {
                    scatter_one_tile_loop_spec(
                        tile_raw,
                        origin,
                        clipped,
                        clip_strides,
                        full_strides,
                        n_total,
                        li + 1,
                        n_tile,
                        flat.update(g_off as int, tile_raw[li as int]),
                    )
                }
            }
        }
    }
}

fn scatter_one_tile_loop_exec(
    tile_raw: &[u64],
    origin: &[usize],
    clipped: &[usize],
    clip_strides: &[usize],
    full_strides: &[usize],
    n_total: usize,
    flat_raw: &mut Vec<u64>,
) -> (res: Result<(), LpcodecError>)
    requires
        old(flat_raw)@.len() == n_total,
        origin@.len() == clipped@.len(),
        clip_strides@.len() == clipped@.len(),
        full_strides@.len() == clipped@.len(),
        forall|k: int| #![trigger clip_strides@[k]] 0 <= k < clipped@.len() ==> clip_strides@[k] >= 1,
    ensures
        final(flat_raw)@.len() == n_total,
        match res {
            Ok(()) => {
                scatter_one_tile_loop_spec(
                    tile_raw@,
                    origin@,
                    clipped@,
                    clip_strides@,
                    full_strides@,
                    n_total,
                    0,
                    tile_raw@.len() as usize,
                    old(flat_raw)@,
                ) == Some(final(flat_raw)@)
            }
            Err(_) => {
                scatter_one_tile_loop_spec(
                    tile_raw@,
                    origin@,
                    clipped@,
                    clip_strides@,
                    full_strides@,
                    n_total,
                    0,
                    tile_raw@.len() as usize,
                    old(flat_raw)@,
                ).is_none()
            }
        },
{
    let n_tile = tile_raw.len();
    let ghost init_s = scatter_one_tile_loop_spec(
        tile_raw@,
        origin@,
        clipped@,
        clip_strides@,
        full_strides@,
        n_total,
        0,
        n_tile,
        old(flat_raw)@,
    );
    let mut li: usize = 0;
    while li < n_tile
        invariant
            0 <= li <= n_tile,
            n_tile == tile_raw@.len(),
            flat_raw@.len() == n_total,
            origin@.len() == clipped@.len(),
            clip_strides@.len() == clipped@.len(),
            full_strides@.len() == clipped@.len(),
            forall|k: int| #![trigger clip_strides@[k]] 0 <= k < clipped@.len() ==> clip_strides@[k] >= 1,
            init_s
                == scatter_one_tile_loop_spec(
                    tile_raw@,
                    origin@,
                    clipped@,
                    clip_strides@,
                    full_strides@,
                    n_total,
                    li as nat,
                    n_tile,
                    flat_raw@,
                ),
            init_s
                == scatter_one_tile_loop_spec(
                    tile_raw@,
                    origin@,
                    clipped@,
                    clip_strides@,
                    full_strides@,
                    n_total,
                    0,
                    n_tile,
                    old(flat_raw)@,
                ),
        decreases n_tile - li,
    {
        let ghost pre_f = flat_raw@;
        let g_off = match compute_elem_global_idx_rev0(
            li,
            origin,
            clipped,
            clip_strides,
            full_strides,
        ) {
            Ok(g) => g,
            Err(e) => {
                proof {
                    assert(scatter_one_tile_loop_spec(
                        tile_raw@, origin@, clipped@, clip_strides@, full_strides@, n_total,
                        li as nat, n_tile, pre_f,
                    ).is_none()) by { reveal(scatter_one_tile_loop_spec); };
                }
                return Err(e);
            }
        };
        if g_off >= n_total {
            proof {
                assert(scatter_one_tile_loop_spec(
                    tile_raw@, origin@, clipped@, clip_strides@, full_strides@, n_total,
                    li as nat, n_tile, pre_f,
                ).is_none()) by { reveal(scatter_one_tile_loop_spec); };
            }
            return Err(LpcodecError::InvalidHeader("scatter flat index out of bounds"));
        }
        flat_raw.set(g_off, tile_raw[li]);
        proof {
            assert(scatter_one_tile_loop_spec(
                tile_raw@, origin@, clipped@, clip_strides@, full_strides@, n_total,
                li as nat, n_tile, pre_f,
            ) == scatter_one_tile_loop_spec(
                tile_raw@, origin@, clipped@, clip_strides@, full_strides@, n_total,
                (li + 1) as nat, n_tile, flat_raw@,
            )) by { reveal(scatter_one_tile_loop_spec); };
        }
        li += 1;
    }
    proof {
        assert(scatter_one_tile_loop_spec(
            tile_raw@, origin@, clipped@, clip_strides@, full_strides@, n_total,
            n_tile as nat, n_tile, flat_raw@,
        ) == Some(flat_raw@)) by { reveal(scatter_one_tile_loop_spec); };
    }
    Ok(())
}

#[verifier::opaque]
pub open spec fn decode_tiles_scatter_loop_spec(
    encoded: Seq<u8>,
    dir: Seq<(usize, usize)>,
    shape: Seq<usize>,
    sc_shape: Seq<usize>,
    tile_counts: Seq<usize>,
    full_strides: Seq<usize>,
    tile_hdr: Rev0TileHdrSpec,
    n_total: usize,
    ti: nat,
    num_tiles: usize,
    flat: Seq<u64>,
) -> Option<Seq<u64>>
    decreases (num_tiles as nat) - ti,
{
    if ti >= num_tiles as nat {
        Some(flat)
    } else {
        let pair = dir[ti as int];
        let off = pair.0;
        let len = pair.1;
        let slice_end_nat: nat = (off as nat) + (len as nat);
        if slice_end_nat > encoded.len() {
            None
        } else {
            let sc_slice = encoded.subrange(off as int, slice_end_nat as int);
            match tile_coords_at_rev0_spec(shape, sc_shape, tile_counts, ti as usize) {
                None => None,
                Some((origin, clipped)) => {
                    match spec_decode_one_subchunk_rev0(
                        sc_slice,
                        origin,
                        clipped,
                        full_strides,
                        tile_hdr,
                    ) {
                        None => None,
                        Some(tile_raw) => {
                            let n_tile = tile_raw.len() as usize;
                            let next_flat_opt: Option<Seq<u64>> = if tile_hdr.ndim == 0 {
                                if n_tile != 1 || n_total != 1 {
                                    None
                                } else {
                                    Some(flat.update(0, tile_raw[0]))
                                }
                            } else if n_tile > 0 {
                                match compute_positive_strides_rev0_spec(clipped, n_tile) {
                                    None => None,
                                    Some(clip_strides) => scatter_one_tile_loop_spec(
                                        tile_raw,
                                        origin,
                                        clipped,
                                        clip_strides,
                                        full_strides,
                                        n_total,
                                        0,
                                        n_tile,
                                        flat,
                                    ),
                                }
                            } else {
                                Some(flat)
                            };
                            match next_flat_opt {
                                None => None,
                                Some(next_flat) => decode_tiles_scatter_loop_spec(
                                    encoded,
                                    dir,
                                    shape,
                                    sc_shape,
                                    tile_counts,
                                    full_strides,
                                    tile_hdr,
                                    n_total,
                                    ti + 1,
                                    num_tiles,
                                    next_flat,
                                ),
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
fn decode_tiles_scatter_loop_exec(
    encoded: &[u8],
    dir: &[(usize, usize)],
    shape: &[usize],
    sc_shape: &[usize],
    tile_counts: &[usize],
    full_strides: &[usize],
    tile_hdr: &Rev0TileHdr,
    n_total: usize,
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        tile_hdr.wf(),
        shape@.len() == tile_hdr.ndim,
        sc_shape@.len() == tile_hdr.ndim,
        tile_counts@.len() == tile_hdr.ndim,
        full_strides@.len() == tile_hdr.ndim,
        forall|k: int| #![trigger dir@[k]] 0 <= k < dir@.len() ==> dir@[k].0 + dir@[k].1 <= encoded@.len(),
    ensures
        match res {
            Ok(flat) => {
                flat@.len() == n_total
                && decode_tiles_scatter_loop_spec(
                    encoded@,
                    dir@,
                    shape@,
                    sc_shape@,
                    tile_counts@,
                    full_strides@,
                    tile_hdr.spec_view(),
                    n_total,
                    0,
                    dir@.len() as usize,
                    Seq::new(n_total as nat, |_i: int| 0u64),
                ) == Some(flat@)
            }
            Err(_) => {
                decode_tiles_scatter_loop_spec(
                    encoded@,
                    dir@,
                    shape@,
                    sc_shape@,
                    tile_counts@,
                    full_strides@,
                    tile_hdr.spec_view(),
                    n_total,
                    0,
                    dir@.len() as usize,
                    Seq::new(n_total as nat, |_i: int| 0u64),
                ).is_none()
            }
        },
{
    let _enc_len = encoded.len();
    let num_tiles = dir.len();
    let ndim = tile_hdr.ndim;
    let mut flat_raw = crate::decoder::make_u64_vec(n_total, 0u64);
    let ghost init_t = decode_tiles_scatter_loop_spec(
        encoded@,
        dir@,
        shape@,
        sc_shape@,
        tile_counts@,
        full_strides@,
        tile_hdr.spec_view(),
        n_total,
        0,
        num_tiles,
        Seq::new(n_total as nat, |_i: int| 0u64),
    );
    let mut ti: usize = 0;
    while ti < num_tiles
        invariant
            0 <= ti <= num_tiles,
            num_tiles == dir@.len(),
            encoded@.len() <= usize::MAX,
            tile_hdr.wf(),
            ndim == tile_hdr.ndim,
            shape@.len() == ndim,
            sc_shape@.len() == ndim,
            tile_counts@.len() == ndim,
            full_strides@.len() == ndim,
            forall|k: int| #![trigger dir@[k]] 0 <= k < num_tiles ==> dir@[k].0 + dir@[k].1 <= encoded@.len(),
            flat_raw@.len() == n_total,
            init_t
                == decode_tiles_scatter_loop_spec(
                    encoded@,
                    dir@,
                    shape@,
                    sc_shape@,
                    tile_counts@,
                    full_strides@,
                    tile_hdr.spec_view(),
                    n_total,
                    ti as nat,
                    num_tiles,
                    flat_raw@,
                ),
            init_t
                == decode_tiles_scatter_loop_spec(
                    encoded@,
                    dir@,
                    shape@,
                    sc_shape@,
                    tile_counts@,
                    full_strides@,
                    tile_hdr.spec_view(),
                    n_total,
                    0,
                    num_tiles,
                    Seq::new(n_total as nat, |_i: int| 0u64),
                ),
        decreases num_tiles - ti,
    {
        let ghost pre_f = flat_raw@;
        let pair = dir[ti];
        let off = pair.0;
        let len = pair.1;
        proof {
            let _ = dir@[ti as int];
            assert((off as nat) + (len as nat) <= encoded@.len());
        }
        let slice_end = off + len;
        let sc_slice = &encoded[off..slice_end];
        proof { assert(sc_slice@ =~= encoded@.subrange(off as int, slice_end as int)); }
        let tc_pair = match tile_coords_at_rev0(shape, sc_shape, tile_counts, ti) {
            Ok(v) => v,
            Err(e) => {
                proof {
                    assert(decode_tiles_scatter_loop_spec(
                        encoded@, dir@, shape@, sc_shape@, tile_counts@, full_strides@,
                        tile_hdr.spec_view(), n_total, ti as nat, num_tiles, pre_f,
                    ).is_none()) by { reveal(decode_tiles_scatter_loop_spec); };
                }
                return Err(e);
            }
        };
        let origin = tc_pair.0;
        let clipped = tc_pair.1;
        let tile_raw = match decode_one_subchunk_rev0(
            sc_slice,
            origin.as_slice(),
            clipped.as_slice(),
            full_strides,
            tile_hdr,
        ) {
            Ok(v) => v,
            Err(e) => {
                proof {
                    assert(decode_tiles_scatter_loop_spec(
                        encoded@, dir@, shape@, sc_shape@, tile_counts@, full_strides@,
                        tile_hdr.spec_view(), n_total, ti as nat, num_tiles, pre_f,
                    ).is_none()) by { reveal(decode_tiles_scatter_loop_spec); };
                }
                return Err(e);
            }
        };
        let n_tile = tile_raw.len();
        if ndim == 0 {
            if n_tile != 1 || n_total != 1 {
                proof {
                    assert(decode_tiles_scatter_loop_spec(
                        encoded@, dir@, shape@, sc_shape@, tile_counts@, full_strides@,
                        tile_hdr.spec_view(), n_total, ti as nat, num_tiles, pre_f,
                    ).is_none()) by { reveal(decode_tiles_scatter_loop_spec); };
                }
                return Err(LpcodecError::InvalidHeader("0D tile size mismatch"));
            }
            flat_raw.set(0, tile_raw[0]);
        } else if n_tile > 0 {
            let clip_strides = match compute_positive_strides_rev0(clipped.as_slice(), n_tile) {
                Ok(v) => v,
                Err(e) => {
                    proof {
                        assert(decode_tiles_scatter_loop_spec(
                            encoded@, dir@, shape@, sc_shape@, tile_counts@, full_strides@,
                            tile_hdr.spec_view(), n_total, ti as nat, num_tiles, pre_f,
                        ).is_none()) by { reveal(decode_tiles_scatter_loop_spec); };
                    }
                    return Err(e);
                }
            };
            match scatter_one_tile_loop_exec(
                tile_raw.as_slice(),
                origin.as_slice(),
                clipped.as_slice(),
                clip_strides.as_slice(),
                full_strides,
                n_total,
                &mut flat_raw,
            ) {
                Ok(()) => {}
                Err(e) => {
                    proof {
                        assert(decode_tiles_scatter_loop_spec(
                            encoded@, dir@, shape@, sc_shape@, tile_counts@, full_strides@,
                            tile_hdr.spec_view(), n_total, ti as nat, num_tiles, pre_f,
                        ).is_none()) by { reveal(decode_tiles_scatter_loop_spec); };
                    }
                    return Err(e);
                }
            }
        }
        proof {
            assert(decode_tiles_scatter_loop_spec(
                encoded@, dir@, shape@, sc_shape@, tile_counts@, full_strides@,
                tile_hdr.spec_view(), n_total, ti as nat, num_tiles, pre_f,
            ) == decode_tiles_scatter_loop_spec(
                encoded@, dir@, shape@, sc_shape@, tile_counts@, full_strides@,
                tile_hdr.spec_view(), n_total, (ti + 1) as nat, num_tiles, flat_raw@,
            )) by { reveal(decode_tiles_scatter_loop_spec); };
        }
        ti += 1;
    }
    proof {
        assert(decode_tiles_scatter_loop_spec(
            encoded@, dir@, shape@, sc_shape@, tile_counts@, full_strides@,
            tile_hdr.spec_view(), n_total, num_tiles as nat, num_tiles, flat_raw@,
        ) == Some(flat_raw@)) by { reveal(decode_tiles_scatter_loop_spec); };
    }
    Ok(flat_raw)
}

#[verifier::opaque]
pub open spec fn decode_from_ready_header_rev0_spec(
    encoded: Seq<u8>,
    hdr: Rev0ChunkHeaderSpec,
) -> Option<(Rev0Dtype, Seq<usize>, Seq<u8>)> {
    let total_bytes_nat = packed_byte_len_spec(hdr.tile.dtype, hdr.num_elems as nat);
    if total_bytes_nat > usize::MAX as nat || total_bytes_nat > (isize::MAX as usize) as nat {
        None
    } else if hdr.tile.chunk_is_raw {
        let total_bytes = total_bytes_nat as usize;
        let end_nat: nat = (hdr.payload_offset as nat) + (total_bytes as nat);
        if end_nat != encoded.len() {
            None
        } else {
            let raw_payload = encoded.subrange(hdr.payload_offset as int, encoded.len() as int);
            if !packed_padding_zero_spec(raw_payload, hdr.tile.dtype, hdr.num_elems as nat) {
                None
            } else {
                Some((hdr.tile.dtype, hdr.shape, raw_payload))
            }
        }
    } else if hdr.num_elems == 0 {
        if (hdr.payload_offset as int) != encoded.len() {
            None
        } else {
            Some((hdr.tile.dtype, hdr.shape, Seq::empty()))
        }
    } else {
        match count_grid_tiles_checked_spec(hdr.shape, hdr.sc_shape) {
            None => None,
            Some((tile_counts, num_tiles)) => {
                match parse_subchunk_directory_rev0_spec(
                    encoded,
                    hdr.payload_offset,
                    hdr.dir_width,
                    num_tiles,
                ) {
                    None => None,
                    Some(dir) => {
                        let full_strides = Seq::new(hdr.shape.len(), |i: int| {
                            shape_suffix_prod(hdr.shape, i + 1) as usize
                        });
                        match decode_tiles_scatter_loop_spec(
                            encoded,
                            dir,
                            hdr.shape,
                            hdr.sc_shape,
                            tile_counts,
                            full_strides,
                            hdr.tile,
                            hdr.num_elems,
                            0,
                            num_tiles,
                            Seq::new(hdr.num_elems as nat, |_i: int| 0u64),
                        ) {
                            None => None,
                            Some(flat_raw) => match pack_raw_u64_array_rev0_spec(
                                flat_raw,
                                hdr.tile.dtype,
                            ) {
                                Some(data) => Some((hdr.tile.dtype, hdr.shape, data)),
                                None => None,
                            },
                        }
                    }
                }
            }
        }
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
fn decode_from_ready_header_rev0(
    encoded: &[u8],
    hdr: &Rev0ChunkHeader,
) -> (res: Result<Rev0DecodedArray, LpcodecError>)
    requires
        hdr.wf(),
    ensures
        match res {
            Ok(arr) => {
                arr.data@.len() <= isize::MAX as usize
                && arr.data@.len() as nat == packed_byte_len_spec(arr.dtype, hdr.num_elems as nat)
                && decode_from_ready_header_rev0_spec(encoded@, hdr.spec_view())
                    == Some((arr.dtype, arr.shape@, arr.data@))
            }
            Err(_) => decode_from_ready_header_rev0_spec(encoded@, hdr.spec_view()).is_none(),
        },
{
    proof { reveal(decode_from_ready_header_rev0_spec); }
    let dt = hdr.tile.dtype;
    let total_bytes = match packed_byte_len_checked(dt, hdr.num_elems) {
        Some(v) => v,
        None => return Err(LpcodecError::InvalidHeader("output byte count overflow")),
    };
    if total_bytes > (isize::MAX as usize) {
        return Err(LpcodecError::InvalidHeader("output exceeds isize::MAX"));
    }

    if hdr.tile.chunk_is_raw {
        let end = match hdr.payload_offset.checked_add(total_bytes) {
            Some(v) => v,
            None => return Err(LpcodecError::TruncatedInput),
        };
        if end != encoded.len() {
            return Err(if end > encoded.len() {
                LpcodecError::TruncatedInput
            } else {
                LpcodecError::InvalidHeader("trailing bytes in raw chunk")
            });
        }
        let raw_payload = &encoded[hdr.payload_offset..end];
        proof {
            assert(raw_payload@ =~= encoded@.subrange(hdr.payload_offset as int, encoded@.len() as int));
        }
        verify_packed_padding_zero(raw_payload, dt, hdr.num_elems)?;
        let mut out: Vec<u8> = Vec::with_capacity(total_bytes);
        let mut bi: usize = 0;
        while bi < total_bytes
            invariant
                0 <= bi <= total_bytes,
                raw_payload@.len() == total_bytes,
                out@.len() == bi,
                forall|k: int| 0 <= k < bi ==> #[trigger] out@[k] == raw_payload@[k],
            decreases total_bytes - bi,
        {
            out.push(raw_payload[bi]);
            bi += 1;
        }
        proof { assert(out@ =~= raw_payload@); }
        let sh = clone_usize_vec_rev0(hdr.shape.as_slice());
        return Ok(Rev0DecodedArray {
            dtype: dt,
            shape: sh,
            data: out,
        });
    }

    if hdr.num_elems == 0 {
        if hdr.payload_offset != encoded.len() {
            return Err(LpcodecError::InvalidHeader("trailing bytes on empty chunk"));
        }
        let empty: Vec<u8> = Vec::new();
        proof {
            assert(empty@ =~= Seq::empty());
            assert(0nat * (dt.bit_width_spec() as nat) == 0nat) by (nonlinear_arith);
            assert(packed_byte_len_spec(dt, 0nat) == 0nat);
        }
        let sh = clone_usize_vec_rev0(hdr.shape.as_slice());
        return Ok(Rev0DecodedArray {
            dtype: dt,
            shape: sh,
            data: empty,
        });
    }

    let cg = count_grid_tiles_checked(hdr.shape.as_slice(), hdr.sc_shape.as_slice())?;
    let tile_counts = cg.0;
    let num_tiles = cg.1;
    let dir = parse_subchunk_directory_rev0(encoded, hdr.payload_offset, hdr.dir_width, num_tiles)?;
    proof {
        crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(hdr.shape@, hdr.shape@.len() as int);
        crate::order::lemma_shape_prod_eq_suffix_prod(hdr.shape@);
    }
    let full_strides = compute_strides_checked(hdr.shape.as_slice()).unwrap();
    proof {
        assert(full_strides@ =~= Seq::new(hdr.shape@.len(), |i: int| {
            shape_suffix_prod(hdr.shape@, i + 1) as usize
        }));
    }
    let flat_raw = decode_tiles_scatter_loop_exec(
        encoded,
        dir.as_slice(),
        hdr.shape.as_slice(),
        hdr.sc_shape.as_slice(),
        tile_counts.as_slice(),
        full_strides.as_slice(),
        &hdr.tile,
        hdr.num_elems,
    )?;
    let packed_data = pack_raw_u64_array_rev0(flat_raw.as_slice(), dt)?;
    let sh = clone_usize_vec_rev0(hdr.shape.as_slice());
    Ok(Rev0DecodedArray {
        dtype: dt,
        shape: sh,
        data: packed_data,
    })
}

#[verifier::opaque]
pub open spec fn decode_lossless_u8_knot_packet_rev0_spec(
    knot_pkt: Seq<u8>,
    expected_knots: usize,
) -> Option<Seq<u8>> {
    match parse_chunk_header_base_rev0_spec(knot_pkt, expected_knots, false) {
        None => None,
        Some((hdr, klen)) => {
            if !matches!(hdr.tile.dtype, Rev0Dtype::U8) || hdr.lossy_enabled || klen.is_some() {
                None
            } else {
                match decode_from_ready_header_rev0_spec(knot_pkt, hdr) {
                    None => None,
                    Some((_dt, _sh, data)) => {
                        if data.len() != (expected_knots as nat) {
                            None
                        } else {
                            Some(data)
                        }
                    }
                }
            }
        }
    }
}

/// Non-recursive 2nd-level decoder for lossless `U8` `SmoothKnot` knot packets (`allow_lossy_spec = false`).
fn decode_lossless_u8_knot_packet_rev0(
    knot_pkt: &[u8],
    expected_knots: usize,
) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        match res {
            Ok(knots) => {
                knots@.len() == expected_knots
                && decode_lossless_u8_knot_packet_rev0_spec(knot_pkt@, expected_knots)
                    == Some(knots@)
            }
            Err(_) => decode_lossless_u8_knot_packet_rev0_spec(knot_pkt@, expected_knots).is_none(),
        },
{
    proof { reveal(decode_lossless_u8_knot_packet_rev0_spec); }
    let hb = parse_chunk_header_base_rev0(knot_pkt, expected_knots, false)?;
    let hdr = hb.0;
    let klen = hb.1;
    if !matches!(hdr.tile.dtype, Rev0Dtype::U8) || hdr.lossy_enabled || klen.is_some() {
        return Err(LpcodecError::InvalidHeader(
            "SmoothKnot packet must be lossless U8 LPCodec2 chunk",
        ));
    }
    let dec = decode_from_ready_header_rev0(knot_pkt, &hdr)?;
    if dec.data.len() != expected_knots {
        return Err(LpcodecError::InvalidHeader("SmoothKnot decoded knot count mismatch"));
    }
    Ok(dec.data)
}

#[verifier::opaque]
pub open spec fn parse_ready_header_rev0_spec(
    encoded: Seq<u8>,
    max_elements: usize,
) -> Option<Rev0ChunkHeaderSpec> {
    match parse_chunk_header_base_rev0_spec(encoded, max_elements, true) {
        None => None,
        Some((hdr, knot_pkt_len_opt)) => match knot_pkt_len_opt {
            None => Some(hdr),
            Some(klen) => {
                let knot_end_nat: nat = (hdr.payload_offset as nat) + (klen as nat);
                if knot_end_nat > usize::MAX as nat || knot_end_nat > encoded.len() {
                    None
                } else {
                    let knot_slice =
                        encoded.subrange(hdr.payload_offset as int, knot_end_nat as int);
                    let max_k_nat: nat = if (max_elements as nat) + 65536nat > usize::MAX as nat {
                        usize::MAX as nat
                    } else {
                        (max_elements as nat) + 65536nat
                    };
                    let next_spec_opt: Option<Option<Rev0LossySpecView>> = match hdr.tile.lossy_spec
                    {
                        Some(Rev0LossySpecView::SmoothKnotInt {
                            axis_modes,
                            knot_shape,
                            base_half,
                            ..
                        }) => {
                            let nk_nat = shape_prod_spec(knot_shape, knot_shape.len() as int);
                            if nk_nat > usize::MAX as nat || nk_nat > max_k_nat {
                                None
                            } else {
                                match decode_lossless_u8_knot_packet_rev0_spec(
                                    knot_slice,
                                    nk_nat as usize,
                                ) {
                                    Some(knots) => Some(Some(Rev0LossySpecView::SmoothKnotInt {
                                        axis_modes,
                                        knot_shape,
                                        knots,
                                        base_half,
                                    })),
                                    None => None,
                                }
                            }
                        }
                        Some(Rev0LossySpecView::SmoothKnotFloat {
                            axis_modes,
                            knot_shape,
                            base_sbits,
                            b_bits,
                            ..
                        }) => {
                            let nk_nat = shape_prod_spec(knot_shape, knot_shape.len() as int);
                            if nk_nat > usize::MAX as nat || nk_nat > max_k_nat {
                                None
                            } else {
                                match decode_lossless_u8_knot_packet_rev0_spec(
                                    knot_slice,
                                    nk_nat as usize,
                                ) {
                                    Some(knots) => Some(Some(Rev0LossySpecView::SmoothKnotFloat {
                                        axis_modes,
                                        knot_shape,
                                        knots,
                                        base_sbits,
                                        b_bits,
                                    })),
                                    None => None,
                                }
                            }
                        }
                        other => Some(other),
                    };
                    match next_spec_opt {
                        None => None,
                        Some(next_spec) => Some(Rev0ChunkHeaderSpec {
                            tile: Rev0TileHdrSpec {
                                lossy_spec: next_spec,
                                ..hdr.tile
                            },
                            payload_offset: knot_end_nat as usize,
                            ..hdr
                        }),
                    }
                }
            }
        },
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(80))]
pub(crate) fn parse_ready_header_rev0(
    encoded: &[u8],
    max_elements: usize,
) -> (res: Result<Rev0ChunkHeader, LpcodecError>)
    ensures
        match res {
            Ok(hdr) => {
                hdr.wf()
                && hdr.num_elems <= max_elements
                && hdr.payload_offset <= encoded@.len()
                && parse_ready_header_rev0_spec(encoded@, max_elements) == Some(hdr.spec_view())
            }
            Err(_) => parse_ready_header_rev0_spec(encoded@, max_elements).is_none(),
        },
{
    proof { reveal(parse_ready_header_rev0_spec); }
    let hb = parse_chunk_header_base_rev0(encoded, max_elements, true)?;
    let mut hdr = hb.0;
    let knot_pkt_len_opt = hb.1;
    if let Some(klen) = knot_pkt_len_opt {
        let knot_end = match hdr.payload_offset.checked_add(klen) {
            Some(v) => v,
            None => return Err(LpcodecError::InvalidHeader("knot packet offset overflow")),
        };
        if knot_end > encoded.len() {
            return Err(LpcodecError::TruncatedInput);
        }
        let knot_slice = &encoded[hdr.payload_offset..knot_end];
        proof {
            assert(knot_slice@ =~= encoded@.subrange(hdr.payload_offset as int, knot_end as int));
        }
        let max_k: usize = if max_elements > usize::MAX - 65536 {
            usize::MAX
        } else {
            max_elements + 65536
        };
        let cur_ls = hdr.tile.lossy_spec.take();
        let next_spec: Option<Rev0LossySpec> = match cur_ls {
            Some(Rev0LossySpec::SmoothKnotInt {
                axis_modes,
                knot_shape,
                base_half,
                ..
            }) => {
                let n_knots = checked_shape_product_rev0(knot_shape.as_slice())?;
                if n_knots > max_k {
                    return Err(LpcodecError::InvalidHeader("SmoothKnot grid exceeds limit"));
                }
                let knots = decode_lossless_u8_knot_packet_rev0(knot_slice, n_knots)?;
                Some(Rev0LossySpec::SmoothKnotInt {
                    axis_modes,
                    knot_shape,
                    knots,
                    base_half,
                })
            }
            Some(Rev0LossySpec::SmoothKnotFloat {
                axis_modes,
                knot_shape,
                base_sbits,
                b_bits,
                ..
            }) => {
                let n_knots = checked_shape_product_rev0(knot_shape.as_slice())?;
                if n_knots > max_k {
                    return Err(LpcodecError::InvalidHeader("SmoothKnot grid exceeds limit"));
                }
                let knots = decode_lossless_u8_knot_packet_rev0(knot_slice, n_knots)?;
                Some(Rev0LossySpec::SmoothKnotFloat {
                    axis_modes,
                    knot_shape,
                    knots,
                    base_sbits,
                    b_bits,
                })
            }
            other => other,
        };
        hdr.tile.lossy_spec = next_spec;
        hdr.payload_offset = knot_end;
    }
    Ok(hdr)
}

/// Complete, pure, total, FPU-free mathematical specification of `decode_array_rev0`.
#[verifier::opaque]
pub open spec fn spec_decode_array_rev0(
    encoded: Seq<u8>,
    max_elements: usize,
) -> Option<(Rev0Dtype, Seq<usize>, Seq<u8>)> {
    match parse_ready_header_rev0_spec(encoded, max_elements) {
        None => None,
        Some(hdr) => decode_from_ready_header_rev0_spec(encoded, hdr),
    }
}

/// Public zero-precondition `"LPCodec2"` chunk decoder supporting all `1..=64`-bit integer
/// and standard float dtypes.
///
/// Formally verified total, panic-free, overflow-free, 100% integer-only, **sound, AND complete**
/// (`Ok <=> Some`, `Err <=> None`) against `spec_decode_array_rev0`!
pub fn decode_array_rev0(
    encoded: &[u8],
    max_elements: usize,
) -> (res: Result<Rev0DecodedArray, LpcodecError>)
    ensures
        match res {
            Ok(arr) => {
                arr.data@.len() <= isize::MAX as usize
                && spec_decode_array_rev0(encoded@, max_elements)
                    == Some((arr.dtype, arr.shape@, arr.data@))
            }
            Err(_) => spec_decode_array_rev0(encoded@, max_elements).is_none(),
        },
{
    proof { reveal(spec_decode_array_rev0); }
    let hdr = parse_ready_header_rev0(encoded, max_elements)?;
    decode_from_ready_header_rev0(encoded, &hdr)
}

// =========================================================================
// Pure Spec Properties, Monotonicity & Prefix-Agreement Lemmas
// =========================================================================

proof fn lemma_wbits_prefix_agree(bb_p: Seq<nat>, bb_e: Seq<nat>, p: int, n: nat)
    requires
        0 <= p,
        p + (n as int) <= bb_p.len(),
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
    ensures
        wbits(bb_e, p, n) == wbits(bb_p, p, n),
{
    lemma_wbits_subrange(bb_e, 0, bb_p.len() as int, p, n);
}

proof fn lemma_read_unary_prefix_agree(bb_p: Seq<nat>, bb_e: Seq<nat>, p: int, max_ones: u32)
    requires
        0 <= p <= bb_p.len(),
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
        read_unary_spec(bb_p, p, max_ones).is_some(),
    ensures
        read_unary_spec(bb_e, p, max_ones) == read_unary_spec(bb_p, p, max_ones),
        read_unary_spec(bb_p, p, max_ones).unwrap().1 >= p,
        read_unary_spec(bb_p, p, max_ones).unwrap().1 <= bb_p.len(),
        read_unary_spec(bb_p, p, max_ones).unwrap().0 <= max_ones,
    decreases max_ones,
{
    if max_ones > 0 {
        assert(p < bb_p.len());
        assert(bb_e[p] == bb_p[p]);
        if bb_p[p] != 0 {
            lemma_read_unary_prefix_agree(bb_p, bb_e, p + 1, (max_ones - 1) as u32);
        }
    }
}

proof fn lemma_unsigned_subexp_prefix_agree(
    bb_p: Seq<nat>,
    bb_e: Seq<nat>,
    p: int,
    k: u32,
    width: u32,
)
    requires
        0 <= p <= bb_p.len(),
        k < width <= 64,
        crate::bitstream::is_bits(bb_p),
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
        decode_unsigned_subexp_spec(bb_p, p, k, width).is_some(),
    ensures
        decode_unsigned_subexp_spec(bb_e, p, k, width)
            == decode_unsigned_subexp_spec(bb_p, p, k, width),
        decode_unsigned_subexp_spec(bb_p, p, k, width).unwrap().1 >= p,
        decode_unsigned_subexp_spec(bb_p, p, k, width).unwrap().1 <= bb_p.len(),
        width < 64 ==> decode_unsigned_subexp_spec(bb_p, p, k, width).unwrap().0 < (1u64 << width),
{
    lemma_read_unary_prefix_agree(bb_p, bb_e, p, (width - k) as u32);
    let up = read_unary_spec(bb_p, p, (width - k) as u32).unwrap();
    let u = up.0;
    let p1 = up.1;
    if u == 0 {
        lemma_wbits_prefix_agree(bb_p, bb_e, p1, k as nat);
        if width < 64 {
            lemma_wbits_bound(bb_p, p1, k as nat);
            lemma_pow2_eq_u64_shift(k);
            lemma_pow2_eq_u64_shift(width);
            let rw = wbits(bb_p, p1, k as nat) as u64;
            assert(rw < (1u64 << width)) by (bit_vector)
                requires k < width < 64u32, rw < (1u64 << k);
        }
    } else {
        let d: u32 = (k + u) as u32;
        lemma_wbits_prefix_agree(bb_p, bb_e, p1, (d - 1) as nat);
        if width < 64 {
            lemma_wbits_bound(bb_p, p1, (d - 1) as nat);
            lemma_pow2_eq_u64_shift((d - 1) as u32);
            lemma_pow2_eq_u64_shift(width);
            let low = wbits(bb_p, p1, (d - 1) as nat) as u64;
            let dm1: u32 = (d - 1) as u32;
            assert(((1u64 << dm1) | low) < (1u64 << width)) by (bit_vector)
                requires dm1 < width, width < 64u32, low < (1u64 << dm1);
        }
    }
}

proof fn lemma_signed_subexp_prefix_agree(
    bb_p: Seq<nat>,
    bb_e: Seq<nat>,
    p: int,
    k: u32,
    width: u32,
)
    requires
        0 <= p <= bb_p.len(),
        k < width <= 64,
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
        decode_signed_subexp_spec(bb_p, p, k, width).is_some(),
    ensures
        decode_signed_subexp_spec(bb_e, p, k, width)
            == decode_signed_subexp_spec(bb_p, p, k, width),
        decode_signed_subexp_spec(bb_p, p, k, width).unwrap().1 >= p,
        decode_signed_subexp_spec(bb_p, p, k, width).unwrap().1 <= bb_p.len(),
{
    lemma_read_unary_prefix_agree(bb_p, bb_e, p, (width - k) as u32);
    let up = read_unary_spec(bb_p, p, (width - k) as u32).unwrap();
    let u = up.0;
    let p1 = up.1;
    if u == 0 {
        if k > 0 {
            lemma_wbits_prefix_agree(bb_p, bb_e, p1, k as nat);
        }
    } else {
        let d: u32 = (k + u) as u32;
        if d > 1 {
            lemma_wbits_prefix_agree(bb_p, bb_e, p1, (d - 1) as nat);
        }
    }
}

proof fn lemma_dtype_header_prefix_agree(bb_p: Seq<nat>, bb_e: Seq<nat>, p: int)
    requires
        0 <= p <= bb_p.len(),
        crate::bitstream::is_bits(bb_p),
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
        decode_dtype_header_spec(bb_p, p).is_some(),
    ensures
        decode_dtype_header_spec(bb_e, p) == decode_dtype_header_spec(bb_p, p),
        decode_dtype_header_spec(bb_p, p).unwrap().0.is_canonical_spec(),
        decode_dtype_header_spec(bb_p, p).unwrap().1 >= p,
        decode_dtype_header_spec(bb_p, p).unwrap().1 <= bb_p.len(),
{
    lemma_wbits_prefix_agree(bb_p, bb_e, p, 4);
    let id = wbits(bb_p, p, 4) as u8;
    if id == 12 || id == 13 {
        lemma_wbits_prefix_agree(bb_p, bb_e, p + 4, 6);
        lemma_wbits_bound(bb_p, p + 4, 6);
        lemma_pow2_eq_u64_shift(6);
        assert((1u64 << 6u32) == 64u64) by (bit_vector);
    }
}

proof fn lemma_valid_range_prefix_agree(
    bb_p: Seq<nat>,
    bb_e: Seq<nat>,
    p: int,
    dt: Rev0Dtype,
)
    requires
        0 <= p <= bb_p.len(),
        dt.is_canonical_spec(),
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
        decode_valid_range_spec(bb_p, p, dt).is_some(),
    ensures
        decode_valid_range_spec(bb_e, p, dt) == decode_valid_range_spec(bb_p, p, dt),
        decode_valid_range_spec(bb_p, p, dt).unwrap().0.wf(dt),
        decode_valid_range_spec(bb_p, p, dt).unwrap().1 >= p,
        decode_valid_range_spec(bb_p, p, dt).unwrap().1 <= bb_p.len(),
{
    assert(bb_e[p] == bb_p[p]);
    let wm = dt.width_mask_spec();
    if bb_p[p] != 0 {
        lemma_wbits_prefix_agree(bb_p, bb_e, p + 1, 2);
        let mask = wbits(bb_p, p + 1, 2) as u64;
        let w = dt.bit_width_spec() as nat;
        if mask == 1 || mask == 2 {
            lemma_wbits_prefix_agree(bb_p, bb_e, p + 3, w);
            let x = wbits(bb_p, p + 3, w) as u64;
            assert(((x & wm) & wm) == (x & wm)) by (bit_vector);
        } else if mask != 0 {
            lemma_wbits_prefix_agree(bb_p, bb_e, p + 3, w);
            lemma_wbits_prefix_agree(bb_p, bb_e, p + 3 + (w as int), w);
            let lo = wbits(bb_p, p + 3, w) as u64;
            let hi = wbits(bb_p, p + 3 + (w as int), w) as u64;
            assert(((lo & wm) & wm) == (lo & wm)) by (bit_vector);
            assert(((hi & wm) & wm) == (hi & wm)) by (bit_vector);
        }
    }
}

proof fn lemma_nodata_and_lossy_flags_prefix_agree(
    bb_p: Seq<nat>,
    bb_e: Seq<nat>,
    p0: int,
    dt: Rev0Dtype,
    allow_lossy_spec: bool,
)
    requires
        0 <= p0 <= bb_p.len(),
        crate::bitstream::is_bits(bb_p),
        dt.is_canonical_spec(),
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
        decode_rev0_nodata_and_lossy_flags_spec(bb_p, p0, dt, allow_lossy_spec).is_some(),
    ensures
        decode_rev0_nodata_and_lossy_flags_spec(bb_e, p0, dt, allow_lossy_spec)
            == decode_rev0_nodata_and_lossy_flags_spec(bb_p, p0, dt, allow_lossy_spec),
        ({
            let pair = decode_rev0_nodata_and_lossy_flags_spec(bb_p, p0, dt, allow_lossy_spec).unwrap();
            let fl = pair.0;
            fl.valid_range.wf(dt)
            && (match dt.to_base_dtype_spec() {
                Some(bdt) => fl.nodata.wf_for_dtype_spec(bdt),
                None => !matches!(fl.nodata, NodataValue::FloatNaN),
            })
            && pair.1 >= p0
            && pair.1 <= bb_p.len()
        }),
{
    reveal(decode_rev0_nodata_and_lossy_flags_spec);
    lemma_rev0_base_dtype_width_mask_eq(dt);
    lemma_wbits_prefix_agree(bb_p, bb_e, p0, 2);
    let nk = wbits(bb_p, p0, 2) as u64;
    let w = dt.bit_width_spec();
    let wm = dt.width_mask_spec();
    let p1: int = if nk == 1 {
        lemma_wbits_prefix_agree(bb_p, bb_e, p0 + 2, w as nat);
        let x = wbits(bb_p, p0 + 2, w as nat) as u64;
        assert(((x & wm) & wm) == (x & wm)) by (bit_vector);
        p0 + 2 + (w as int)
    } else {
        p0 + 2
    };
    assert(bb_e[p1] == bb_p[p1]);
    let lossy_enabled = bb_p[p1] != 0;
    let vr_none = ResolvedValidRange { min_raw: None, max_raw: None };
    assert(vr_none.wf(dt));
    if lossy_enabled {
        assert(bb_e[p1 + 1] == bb_p[p1 + 1]);
        let p_vr = if bb_p[p1 + 1] != 0 {
            lemma_wbits_prefix_agree(bb_p, bb_e, p1 + 2, 32);
            lemma_wbits_prefix_agree(bb_p, bb_e, p1 + 34, 32);
            lemma_wbits_prefix_agree(bb_p, bb_e, p1 + 66, 32);
            lemma_wbits_prefix_agree(bb_p, bb_e, p1 + 98, 32);
            assert(bb_e[p1 + 130] == bb_p[p1 + 130]);
            lemma_valid_range_prefix_agree(bb_p, bb_e, p1 + 131, dt);
            decode_valid_range_spec(bb_p, p1 + 131, dt).unwrap().1
        } else {
            lemma_valid_range_prefix_agree(bb_p, bb_e, p1 + 2, dt);
            decode_valid_range_spec(bb_p, p1 + 2, dt).unwrap().1
        };
        assert(bb_e[p_vr] == bb_p[p_vr]);
        if bb_p[p_vr] != 0 && !dt.is_float_spec() {
            assert(bb_e[p_vr + 1] == bb_p[p_vr + 1]);
            if bb_p[p_vr + 1] != 0 {
                lemma_unsigned_subexp_prefix_agree(bb_p, bb_e, p_vr + 2, 4, 64);
            }
        }
    } else if !dt.is_float_spec() {
        assert(bb_e[p1 + 1] == bb_p[p1 + 1]);
        if bb_p[p1 + 1] != 0 {
            lemma_unsigned_subexp_prefix_agree(bb_p, bb_e, p1 + 2, 4, 64);
        }
    }
}

proof fn lemma_rev0_dims_prefix_agree(bb_p: Seq<nat>, bb_e: Seq<nat>, pos: int, rem: nat)
    requires
        0 <= pos <= bb_p.len(),
        crate::bitstream::is_bits(bb_p),
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
        decode_rev0_dims_spec(bb_p, pos, rem).is_some(),
    ensures
        decode_rev0_dims_spec(bb_e, pos, rem) == decode_rev0_dims_spec(bb_p, pos, rem),
        decode_rev0_dims_spec(bb_p, pos, rem).unwrap().0.len() == rem,
        forall|d: int| 0 <= d < rem as int ==>
            #[trigger] decode_rev0_dims_spec(bb_p, pos, rem).unwrap().0[d] <= u32::MAX as usize,
        decode_rev0_dims_spec(bb_p, pos, rem).unwrap().1 >= pos,
        decode_rev0_dims_spec(bb_p, pos, rem).unwrap().1 <= bb_p.len(),
    decreases rem,
{
    if rem > 0 {
        lemma_unsigned_subexp_prefix_agree(bb_p, bb_e, pos, 10, 32);
        let vp = decode_unsigned_subexp_spec(bb_p, pos, 10, 32).unwrap();
        let v = vp.0;
        let p1 = vp.1;
        lemma_rev0_dims_prefix_agree(bb_p, bb_e, p1, (rem - 1) as nat);
        let tail = decode_rev0_dims_spec(bb_p, p1, (rem - 1) as nat).unwrap().0;
        let full = seq![v as usize] + tail;
        assert forall|d: int| 0 <= d < rem as int implies #[trigger] full[d] <= u32::MAX as usize by {
            if d == 0 {
                assert(full[0] == v as usize);
            } else {
                assert(full[d] == tail[d - 1]);
            }
        };
    }
}

proof fn lemma_sc_dims_prefix_agree(
    bb_p: Seq<nat>,
    bb_e: Seq<nat>,
    pos: int,
    ndim: usize,
    has_zero_dim: bool,
    c: nat,
    acc: Seq<usize>,
)
    requires
        0 <= pos <= bb_p.len(),
        crate::bitstream::is_bits(bb_p),
        c <= ndim as nat,
        acc.len() == c,
        (!has_zero_dim ==> forall|k: int| 0 <= k < acc.len() ==> #[trigger] acc[k] >= 1),
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
        read_sc_dims_loop_spec(bb_p, pos, ndim, has_zero_dim, c, acc).is_some(),
    ensures
        read_sc_dims_loop_spec(bb_e, pos, ndim, has_zero_dim, c, acc)
            == read_sc_dims_loop_spec(bb_p, pos, ndim, has_zero_dim, c, acc),
        ({
            let pair = read_sc_dims_loop_spec(bb_p, pos, ndim, has_zero_dim, c, acc).unwrap();
            pair.0.len() == ndim
            && (!has_zero_dim ==> forall|k: int| 0 <= k < pair.0.len() ==> #[trigger] pair.0[k] >= 1)
            && pair.1 >= pos
            && pair.1 <= bb_p.len()
        }),
    decreases (ndim as nat) - c,
{
    reveal(read_sc_dims_loop_spec);
    if c < ndim as nat {
        lemma_unsigned_subexp_prefix_agree(bb_p, bb_e, pos, 8, 32);
        let vp = decode_unsigned_subexp_spec(bb_p, pos, 8, 32).unwrap();
        let v = vp.0;
        let p1 = vp.1;
        let s: usize = if has_zero_dim && (v as nat) == 0 {
            0usize
        } else {
            ((v as nat) + 1) as usize
        };
        let next_acc = acc.push(s);
        if !has_zero_dim {
            assert forall|k: int| 0 <= k < next_acc.len() implies #[trigger] next_acc[k] >= 1 by {
                if k < acc.len() {
                    assert(next_acc[k] == acc[k]);
                } else {
                    assert(next_acc[k] == s && s >= 1);
                }
            };
        }
        lemma_sc_dims_prefix_agree(bb_p, bb_e, p1, ndim, has_zero_dim, c + 1, next_acc);
    }
}

proof fn lemma_read_4bit_usizes_prefix_agree(
    bb_p: Seq<nat>,
    bb_e: Seq<nat>,
    pos: int,
    cnt: usize,
    i: nat,
    acc: Seq<usize>,
)
    requires
        0 <= pos <= bb_p.len(),
        i <= cnt as nat,
        acc.len() == i,
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
        read_4bit_usizes_loop_spec(bb_p, pos, cnt, i, acc).is_some(),
    ensures
        read_4bit_usizes_loop_spec(bb_e, pos, cnt, i, acc)
            == read_4bit_usizes_loop_spec(bb_p, pos, cnt, i, acc),
        read_4bit_usizes_loop_spec(bb_p, pos, cnt, i, acc).unwrap().0.len() == cnt,
        read_4bit_usizes_loop_spec(bb_p, pos, cnt, i, acc).unwrap().1 >= pos,
        read_4bit_usizes_loop_spec(bb_p, pos, cnt, i, acc).unwrap().1 <= bb_p.len(),
    decreases (cnt as nat) - i,
{
    reveal(read_4bit_usizes_loop_spec);
    if i < cnt as nat {
        lemma_wbits_prefix_agree(bb_p, bb_e, pos, 4);
        let v = wbits(bb_p, pos, 4nat) as usize;
        lemma_read_4bit_usizes_prefix_agree(bb_p, bb_e, pos + 4, cnt, i + 1, acc.push(v));
    }
}

proof fn lemma_groups_sum_ones(g: Seq<usize>, idx: int)
    requires
        0 <= idx <= g.len(),
        forall|k: int| idx <= k < g.len() ==> #[trigger] g[k] == 1usize,
    ensures
        crate::order::groups_sum(g, idx) == (g.len() - idx) as nat,
    decreases g.len() - idx,
{
    if idx < g.len() {
        assert(g[idx] == 1usize);
        lemma_groups_sum_ones(g, idx + 1);
    }
}

proof fn lemma_identity_plan_seqs_wf(ndim: usize)
    requires
        ndim <= 15,
    ensures
        valid_dim_plan_seqs_spec(
            Seq::new(ndim as nat, |i: int| i as usize),
            Seq::new(ndim as nat, |_i: int| 1usize),
            ndim,
        ),
{
    let id_perm = Seq::new(ndim as nat, |i: int| i as usize);
    let id_groups = Seq::new(ndim as nat, |_i: int| 1usize);
    assert(is_valid_perm(id_perm, ndim as nat));
    lemma_groups_sum_ones(id_groups, 0);
}

proof fn lemma_rev0_plan_prefix_agree(bb_p: Seq<nat>, bb_e: Seq<nat>, pos: int, ndim: usize)
    requires
        0 <= pos <= bb_p.len(),
        ndim <= 15,
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
        decode_rev0_plan_spec(bb_p, pos, ndim).is_some(),
    ensures
        decode_rev0_plan_spec(bb_e, pos, ndim) == decode_rev0_plan_spec(bb_p, pos, ndim),
        ({
            let tr = decode_rev0_plan_spec(bb_p, pos, ndim).unwrap();
            valid_dim_plan_seqs_spec(tr.0, tr.1, ndim)
            && tr.2 >= pos
            && tr.2 <= bb_p.len()
        }),
{
    reveal(decode_rev0_plan_spec);
    lemma_identity_plan_seqs_wf(ndim);
    if ndim >= 2 {
        assert(bb_e[pos] == bb_p[pos]);
        if bb_p[pos] == 0 {
            lemma_read_4bit_usizes_prefix_agree(bb_p, bb_e, pos + 1, ndim, 0, Seq::empty());
            let p1 = read_4bit_usizes_loop_spec(bb_p, pos + 1, ndim, 0, Seq::empty()).unwrap().1;
            lemma_wbits_prefix_agree(bb_p, bb_e, p1, 4);
            let ng = wbits(bb_p, p1, 4nat) as usize;
            lemma_read_4bit_usizes_prefix_agree(bb_p, bb_e, p1 + 4, ng, 0, Seq::empty());
        }
    }
}

proof fn lemma_exact_slices_int_prefix_agree(
    bb_p: Seq<nat>,
    bb_e: Seq<nat>,
    pos: int,
    dt: Rev0Dtype,
    idx: nat,
    c_len: usize,
    prev: i64,
    acc: Seq<u64>,
)
    requires
        0 <= pos <= bb_p.len(),
        idx <= c_len as nat,
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
        decode_exact_slices_int_loop_spec(bb_p, pos, dt, idx, c_len, prev, acc).is_some(),
    ensures
        decode_exact_slices_int_loop_spec(bb_e, pos, dt, idx, c_len, prev, acc)
            == decode_exact_slices_int_loop_spec(bb_p, pos, dt, idx, c_len, prev, acc),
        decode_exact_slices_int_loop_spec(bb_p, pos, dt, idx, c_len, prev, acc).unwrap().1 >= pos,
        decode_exact_slices_int_loop_spec(bb_p, pos, dt, idx, c_len, prev, acc).unwrap().1
            <= bb_p.len(),
    decreases (c_len as nat) - idx,
{
    reveal(decode_exact_slices_int_loop_spec);
    if idx < c_len as nat {
        assert(bb_e[pos] == bb_p[pos]);
        let changed = bb_p[pos] != 0;
        let (kh, p_next) = if !changed {
            (prev, pos + 1)
        } else {
            lemma_signed_subexp_prefix_agree(bb_p, bb_e, pos + 1, 2, 64);
            let dp = decode_signed_subexp_spec(bb_p, pos + 1, 2, 64).unwrap();
            (((prev as int) + (dp.0 as int)) as i64, dp.1)
        };
        let st = crate::rev0_step_map::k_half_to_step_rev0_spec(dt, kh as u64).unwrap();
        lemma_exact_slices_int_prefix_agree(
            bb_p, bb_e, p_next, dt, idx + 1, c_len, kh, acc.push(st),
        );
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(40))]
proof fn lemma_exact_slices_float_prefix_agree(
    bb_p: Seq<nat>,
    bb_e: Seq<nat>,
    pos: int,
    dt: Rev0Dtype,
    all_some: bool,
    uniform_b: bool,
    common_b: u32,
    idx: nat,
    c_len: usize,
    prev_sb: Option<u64>,
    acc: Seq<Option<(u64, u32)>>,
)
    requires
        0 <= pos <= bb_p.len(),
        dt.is_canonical_spec(),
        idx <= c_len as nat,
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
        decode_exact_slices_float_loop_spec(
            bb_p, pos, dt, all_some, uniform_b, common_b, idx, c_len, prev_sb, acc,
        ).is_some(),
    ensures
        decode_exact_slices_float_loop_spec(
            bb_e, pos, dt, all_some, uniform_b, common_b, idx, c_len, prev_sb, acc,
        ) == decode_exact_slices_float_loop_spec(
            bb_p, pos, dt, all_some, uniform_b, common_b, idx, c_len, prev_sb, acc,
        ),
        decode_exact_slices_float_loop_spec(
            bb_p, pos, dt, all_some, uniform_b, common_b, idx, c_len, prev_sb, acc,
        ).unwrap().1 >= pos,
        decode_exact_slices_float_loop_spec(
            bb_p, pos, dt, all_some, uniform_b, common_b, idx, c_len, prev_sb, acc,
        ).unwrap().1 <= bb_p.len(),
    decreases (c_len as nat) - idx,
{
    reveal(decode_exact_slices_float_loop_spec);
    if idx < c_len as nat {
        let (is_pres, p1) = if all_some {
            (true, pos)
        } else {
            assert(bb_e[pos] == bb_p[pos]);
            (bb_p[pos] != 0, pos + 1)
        };
        if !is_pres {
            lemma_exact_slices_float_prefix_agree(
                bb_p, bb_e, p1, dt, all_some, uniform_b, common_b, idx + 1, c_len, prev_sb,
                acc.push(None),
            );
        } else {
            let bw = dt.bit_width_spec() as nat;
            let wm = dt.width_mask_spec();
            let (sb, p_sb) = match prev_sb {
                None => {
                    lemma_wbits_prefix_agree(bb_p, bb_e, p1, bw);
                    ((wbits(bb_p, p1, bw) as u64) & wm, p1 + (bw as int))
                }
                Some(ps) => {
                    assert(bb_e[p1] == bb_p[p1]);
                    if bb_p[p1] == 0 {
                        (ps, p1 + 1)
                    } else {
                        lemma_signed_subexp_prefix_agree(bb_p, bb_e, p1 + 1, 4, 64);
                        let dp = decode_signed_subexp_spec(bb_p, p1 + 1, 4, 64).unwrap();
                        (ps.wrapping_add(dp.0 as u64) & wm, dp.1)
                    }
                }
            };
            if uniform_b {
                lemma_exact_slices_float_prefix_agree(
                    bb_p, bb_e, p_sb, dt, all_some, uniform_b, common_b, idx + 1, c_len,
                    Some(sb), acc.push(Some((sb, common_b))),
                );
            } else {
                lemma_wbits_prefix_agree(bb_p, bb_e, p_sb, 4);
                let bm1 = wbits(bb_p, p_sb, 4) as u32;
                lemma_exact_slices_float_prefix_agree(
                    bb_p, bb_e, p_sb + 4, dt, all_some, uniform_b, common_b, idx + 1, c_len,
                    Some(sb), acc.push(Some((sb, (bm1 + 1) as u32))),
                );
            }
        }
    }
}

proof fn lemma_smooth_knot_axes_prefix_agree(
    bb_p: Seq<nat>,
    bb_e: Seq<nat>,
    pos: int,
    shape: Seq<usize>,
    d: nat,
    total_knots: usize,
    modes: Seq<AxisKnotMode>,
    kshape: Seq<usize>,
)
    requires
        0 <= pos <= bb_p.len(),
        d <= shape.len(),
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
        decode_smooth_knot_axes_loop_spec(bb_p, pos, shape, d, total_knots, modes, kshape)
            .is_some(),
    ensures
        decode_smooth_knot_axes_loop_spec(bb_e, pos, shape, d, total_knots, modes, kshape)
            == decode_smooth_knot_axes_loop_spec(bb_p, pos, shape, d, total_knots, modes, kshape),
        decode_smooth_knot_axes_loop_spec(bb_p, pos, shape, d, total_knots, modes, kshape)
            .unwrap().2 >= pos,
        decode_smooth_knot_axes_loop_spec(bb_p, pos, shape, d, total_knots, modes, kshape)
            .unwrap().2 <= bb_p.len(),
    decreases shape.len() - d,
{
    reveal(decode_smooth_knot_axes_loop_spec);
    if d < shape.len() {
        lemma_wbits_prefix_agree(bb_p, bb_e, pos, 2);
        let am_raw = wbits(bb_p, pos, 2) as u64;
        let am = AxisKnotMode::from_u64_spec(am_raw).unwrap();
        let kl = am.knot_len_spec(shape[d as int]);
        let prod = ((total_knots as nat) * (kl as nat)) as usize;
        lemma_smooth_knot_axes_prefix_agree(
            bb_p, bb_e, pos + 2, shape, d + 1, prod, modes.push(am), kshape.push(kl),
        );
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(40))]
proof fn lemma_lossy_spec_header_meta_prefix_agree(
    bb_p: Seq<nat>,
    bb_e: Seq<nat>,
    pos: int,
    dt: Rev0Dtype,
    shape: Seq<usize>,
)
    requires
        0 <= pos <= bb_p.len(),
        crate::bitstream::is_bits(bb_p),
        dt.is_canonical_spec(),
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
        decode_lossy_spec_header_meta_spec(bb_p, pos, dt, shape).is_some(),
    ensures
        decode_lossy_spec_header_meta_spec(bb_e, pos, dt, shape)
            == decode_lossy_spec_header_meta_spec(bb_p, pos, dt, shape),
        decode_lossy_spec_header_meta_spec(bb_p, pos, dt, shape).unwrap().2 >= pos,
        decode_lossy_spec_header_meta_spec(bb_p, pos, dt, shape).unwrap().2 <= bb_p.len(),
{
    reveal(decode_lossy_spec_header_meta_spec);
    lemma_wbits_prefix_agree(bb_p, bb_e, pos, 3);
    let tag = wbits(bb_p, pos, 3) as u64;
    let p0 = pos + 3;
    let bw = dt.bit_width_spec() as nat;
    if tag == 0 {
        lemma_unsigned_subexp_prefix_agree(bb_p, bb_e, p0, 2, 63);
    } else if tag == 1 {
        lemma_wbits_prefix_agree(bb_p, bb_e, p0, bw);
        lemma_wbits_prefix_agree(bb_p, bb_e, p0 + (bw as int), 4);
    } else if tag == 2 {
        lemma_wbits_prefix_agree(bb_p, bb_e, p0, 6);
        assert(bb_e[p0 + 6] == bb_p[p0 + 6]);
    } else if tag == 3 {
        lemma_wbits_prefix_agree(bb_p, bb_e, p0, bw);
        lemma_wbits_prefix_agree(bb_p, bb_e, p0 + (bw as int), 4);
        lemma_wbits_prefix_agree(bb_p, bb_e, p0 + (bw as int) + 4, 6);
        lemma_unsigned_subexp_prefix_agree(bb_p, bb_e, p0 + (bw as int) + 10, 8, 44);
    } else if tag == 4 {
        lemma_wbits_prefix_agree(bb_p, bb_e, p0, 4);
        let axis = wbits(bb_p, p0, 4) as usize;
        let c_len = shape[axis as int];
        if c_len > 0 {
            lemma_signed_subexp_prefix_agree(bb_p, bb_e, p0 + 4, 2, 63);
            let kp = decode_signed_subexp_spec(bb_p, p0 + 4, 2, 63).unwrap();
            let st0 = crate::rev0_step_map::k_half_to_step_rev0_spec(dt, kp.0 as u64).unwrap();
            lemma_exact_slices_int_prefix_agree(
                bb_p, bb_e, kp.1, dt, 1nat, c_len, kp.0, seq![st0],
            );
        }
    } else if tag == 5 {
        lemma_wbits_prefix_agree(bb_p, bb_e, p0, 4);
        let axis = wbits(bb_p, p0, 4) as usize;
        let c_len = shape[axis as int];
        assert(bb_e[p0 + 4] == bb_p[p0 + 4]);
        assert(bb_e[p0 + 5] == bb_p[p0 + 5]);
        let all_some = bb_p[p0 + 4] != 0;
        let uniform_b = bb_p[p0 + 5] != 0;
        let (common_b, p_loop) = if uniform_b {
            lemma_wbits_prefix_agree(bb_p, bb_e, p0 + 6, 4);
            (((wbits(bb_p, p0 + 6, 4) as u32) + 1) as u32, p0 + 10)
        } else {
            (12u32, p0 + 6)
        };
        lemma_exact_slices_float_prefix_agree(
            bb_p, bb_e, p_loop, dt, all_some, uniform_b, common_b, 0nat, c_len, None, Seq::empty(),
        );
    } else if tag == 6 {
        lemma_smooth_knot_axes_prefix_agree(
            bb_p, bb_e, p0, shape, 0nat, 1usize, Seq::empty(), Seq::empty(),
        );
        let p_ax = decode_smooth_knot_axes_loop_spec(
            bb_p, p0, shape, 0nat, 1usize, Seq::empty(), Seq::empty(),
        ).unwrap().2;
        assert(bb_e[p_ax] == bb_p[p_ax]);
        let p_pkt = if bb_p[p_ax] != 0 {
            p_ax + 1
        } else {
            lemma_unsigned_subexp_prefix_agree(bb_p, bb_e, p_ax + 1, 4, 56);
            decode_unsigned_subexp_spec(bb_p, p_ax + 1, 4, 56).unwrap().1
        };
        lemma_unsigned_subexp_prefix_agree(bb_p, bb_e, p_pkt, 6, 28);
    } else {
        lemma_wbits_bound(bb_p, pos, 3);
        lemma_pow2_eq_u64_shift(3);
        assert((1u64 << 3u32) == 8u64) by (bit_vector);
        lemma_smooth_knot_axes_prefix_agree(
            bb_p, bb_e, p0, shape, 0nat, 1usize, Seq::empty(), Seq::empty(),
        );
        let p_ax = decode_smooth_knot_axes_loop_spec(
            bb_p, p0, shape, 0nat, 1usize, Seq::empty(), Seq::empty(),
        ).unwrap().2;
        lemma_wbits_prefix_agree(bb_p, bb_e, p_ax, bw);
        lemma_wbits_prefix_agree(bb_p, bb_e, p_ax + (bw as int), 4);
        lemma_unsigned_subexp_prefix_agree(bb_p, bb_e, p_ax + (bw as int) + 4, 6, 28);
    }
}

proof fn lemma_cat_dict_syms_prefix_agree(
    bb_p: Seq<nat>,
    bb_e: Seq<nat>,
    pos: int,
    dt: Rev0Dtype,
    nodata_kind: u64,
    nodata_bits: u64,
    idx: nat,
    len: usize,
    acc: Seq<u64>,
)
    requires
        0 <= pos <= bb_p.len(),
        dt.is_canonical_spec(),
        idx <= len as nat,
        acc.len() == idx,
        (forall|i: int| 0 <= i < acc.len() ==> (#[trigger] acc[i] & dt.width_mask_spec()) == acc[i]),
        (forall|i: int, j: int| 0 <= i < j < acc.len() ==> acc[i] != acc[j]),
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
        decode_cat_dict_syms_loop_spec(bb_p, pos, dt, nodata_kind, nodata_bits, idx, len, acc)
            .is_some(),
    ensures
        decode_cat_dict_syms_loop_spec(bb_e, pos, dt, nodata_kind, nodata_bits, idx, len, acc)
            == decode_cat_dict_syms_loop_spec(
                bb_p, pos, dt, nodata_kind, nodata_bits, idx, len, acc,
            ),
        ({
            let pair = decode_cat_dict_syms_loop_spec(
                bb_p, pos, dt, nodata_kind, nodata_bits, idx, len, acc,
            ).unwrap();
            pair.0.len() == len
            && (forall|i: int| 0 <= i < pair.0.len() ==>
                (#[trigger] pair.0[i] & dt.width_mask_spec()) == pair.0[i])
            && (forall|i: int, j: int| 0 <= i < j < pair.0.len() ==> pair.0[i] != pair.0[j])
            && pair.1 >= pos
            && pair.1 <= bb_p.len()
        }),
    decreases (len as nat) - idx,
{
    reveal(decode_cat_dict_syms_loop_spec);
    if idx < len as nat {
        let w = dt.bit_width_spec() as nat;
        let wm = dt.width_mask_spec();
        lemma_wbits_prefix_agree(bb_p, bb_e, pos, w);
        let x = wbits(bb_p, pos, w) as u64;
        assert(((x & wm) & wm) == (x & wm)) by (bit_vector);
        let sym = x & wm;
        assert(!acc.contains(sym));
        let next_acc = acc.push(sym);
        assert forall|i: int| 0 <= i < next_acc.len() implies
            (#[trigger] next_acc[i] & wm) == next_acc[i]
        by {
            if i < acc.len() {
                assert(next_acc[i] == acc[i]);
            }
        };
        assert forall|i: int, j: int| 0 <= i < j < next_acc.len() implies
            next_acc[i] != next_acc[j]
        by {
            if j < acc.len() {
                assert(next_acc[i] == acc[i] && next_acc[j] == acc[j]);
            } else {
                assert(next_acc[j] == sym && next_acc[i] == acc[i]);
                if acc[i] == sym {
                    assert(acc.contains(sym));
                }
            }
        };
        lemma_cat_dict_syms_prefix_agree(
            bb_p, bb_e, pos + (w as int), dt, nodata_kind, nodata_bits, idx + 1, len, next_acc,
        );
    }
}

proof fn lemma_cat_dict_opt_prefix_agree(
    bb_p: Seq<nat>,
    bb_e: Seq<nat>,
    pos: int,
    dt: Rev0Dtype,
    nodata_kind: u64,
    nodata_bits: u64,
)
    requires
        0 <= pos <= bb_p.len(),
        crate::bitstream::is_bits(bb_p),
        dt.is_canonical_spec(),
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
        decode_cat_dict_opt_spec(bb_p, pos, dt, nodata_kind, nodata_bits).is_some(),
    ensures
        decode_cat_dict_opt_spec(bb_e, pos, dt, nodata_kind, nodata_bits)
            == decode_cat_dict_opt_spec(bb_p, pos, dt, nodata_kind, nodata_bits),
        ({
            let pair = decode_cat_dict_opt_spec(bb_p, pos, dt, nodata_kind, nodata_bits).unwrap();
            (match pair.0 {
                Some(cd) => {
                    1 <= cd.symbols.len() <= 4096
                    && (!cd.is_semantic_protected ==> cd.symbols.len() >= 2)
                    && (forall|i: int| 0 <= i < cd.symbols.len() ==>
                        (#[trigger] cd.symbols[i] & dt.width_mask_spec()) == cd.symbols[i])
                    && (forall|i: int, j: int|
                        0 <= i < j < cd.symbols.len() ==> cd.symbols[i] != cd.symbols[j])
                }
                None => true,
            })
            && pair.1 >= pos
            && pair.1 <= bb_p.len()
        }),
{
    reveal(decode_cat_dict_opt_spec);
    assert(bb_e[pos] == bb_p[pos]);
    if bb_p[pos] != 0 {
        assert(bb_e[pos + 1] == bb_p[pos + 1]);
        lemma_unsigned_subexp_prefix_agree(bb_p, bb_e, pos + 2, 4, 16);
        let lp = decode_unsigned_subexp_spec(bb_p, pos + 2, 4, 16).unwrap();
        assert((1u64 << 16u32) == 65536u64) by (bit_vector);
        assert(lp.0 < 65536u64);
        let len: usize = ((lp.0 as usize) + 1) as usize;
        assert(len >= 1usize);
        lemma_cat_dict_syms_prefix_agree(
            bb_p, bb_e, lp.1, dt, nodata_kind, nodata_bits, 0nat, len, Seq::empty(),
        );
    }
}

proof fn lemma_align_zero_padded_prefix_bb(bb_p: Seq<nat>, bb_e: Seq<nat>, pos: int)
    requires
        0 <= pos,
        bb_p.len() % 8 == 0,
        bb_p.len() <= bb_e.len(),
        bb_e.subrange(0, bb_p.len() as int) =~= bb_p,
        align_zero_padded_spec(bb_p, pos),
    ensures
        align_zero_padded_spec(bb_e, pos),
        (((pos as nat) + 7) / 8) * 8 <= bb_p.len(),
{
    let rem = pos % 8;
    if rem == 0 {
        assert(pos <= bb_p.len());
        assert((((pos as nat) + 7) / 8) * 8 == pos as nat) by (nonlinear_arith)
            requires pos >= 0, pos % 8 == 0;
    } else {
        let pad: nat = (8 - rem) as nat;
        assert(pos + (pad as int) <= bb_p.len());
        lemma_wbits_prefix_agree(bb_p, bb_e, pos, pad);
        assert((((pos as nat) + 7) / 8) * 8 == (pos as nat) + pad) by (nonlinear_arith)
            requires pos >= 0, rem == pos % 8, 1 <= rem < 8, pad == (8 - rem) as nat;
    }
}

proof fn lemma_has_zero_usize_loop_false(s: Seq<usize>, idx: nat)
    requires
        idx <= s.len(),
        forall|k: int| idx as int <= k < s.len() ==> #[trigger] s[k] >= 1,
    ensures
        !has_zero_usize_loop_spec(s, idx),
    decreases s.len() - idx,
{
    reveal(has_zero_usize_loop_spec);
    if idx < s.len() {
        assert(s[idx as int] >= 1);
        lemma_has_zero_usize_loop_false(s, idx + 1);
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(60))]
pub(crate) proof fn lemma_parse_ready_header_rev0_prefix_agree(
    prefix: Seq<u8>,
    encoded: Seq<u8>,
    max_elements: usize,
)
    requires
        prefix.len() <= encoded.len(),
        encoded.len() <= (usize::MAX / 8) as nat,
        encoded.subrange(0, prefix.len() as int) =~= prefix,
        parse_ready_header_rev0_spec(prefix, max_elements).is_some(),
    ensures
        parse_ready_header_rev0_spec(encoded, max_elements)
            == parse_ready_header_rev0_spec(prefix, max_elements),
{
    reveal(parse_ready_header_rev0_spec);
    reveal(parse_chunk_header_base_rev0_spec);
    let tail = encoded.subrange(prefix.len() as int, encoded.len() as int);
    assert(encoded =~= prefix + tail);
    lemma_bytes_bits_concat(prefix, tail);
    let bb_p = bytes_bits(prefix);
    let bb_e = bytes_bits(encoded);
    lemma_bytes_bits(prefix);
    lemma_bytes_bits(encoded);
    assert(bb_e.subrange(0, bb_p.len() as int) =~= bb_p);
    assert(encoded.subrange(0, 8) =~= prefix.subrange(0, 8));

    lemma_dtype_header_prefix_agree(bb_p, bb_e, 64);
    let dtp = decode_dtype_header_spec(bb_p, 64).unwrap();
    let dtype = dtp.0;
    let p_dt = dtp.1;
    lemma_wbits_prefix_agree(bb_p, bb_e, p_dt, 4);
    assert(bb_e[p_dt + 4] == bb_p[p_dt + 4]);
    assert(bb_e[p_dt + 5] == bb_p[p_dt + 5]);
    let ndim = wbits(bb_p, p_dt, 4nat) as usize;
    let chunk_is_raw = bb_p[p_dt + 4] != 0;
    if chunk_is_raw {
        lemma_rev0_dims_prefix_agree(bb_p, bb_e, p_dt + 6, ndim as nat);
        let p_dims = decode_rev0_dims_spec(bb_p, p_dt + 6, ndim as nat).unwrap().1;
        lemma_align_zero_padded_prefix_bb(bb_p, bb_e, p_dims);
    } else {
        lemma_nodata_and_lossy_flags_prefix_agree(bb_p, bb_e, p_dt + 6, dtype, true);
        let flp = decode_rev0_nodata_and_lossy_flags_spec(bb_p, p_dt + 6, dtype, true).unwrap();
        let fl = flp.0;
        let p2 = flp.1;
        lemma_rev0_dims_prefix_agree(bb_p, bb_e, p2, ndim as nat);
        let shp = decode_rev0_dims_spec(bb_p, p2, ndim as nat).unwrap();
        let shape = shp.0;
        let p3 = shp.1;
        assert(bb_e[p3] == bb_p[p3]);
        let has_zero_dim = has_zero_usize_loop_spec(shape, 0);
        let single_tile = bb_p[p3] != 0;
        let (sc_shape, p4) = if single_tile {
            (shape, p3 + 1)
        } else {
            lemma_sc_dims_prefix_agree(bb_p, bb_e, p3 + 1, ndim, has_zero_dim, 0, Seq::empty());
            read_sc_dims_loop_spec(bb_p, p3 + 1, ndim, has_zero_dim, 0, Seq::empty()).unwrap()
        };
        lemma_rev0_plan_prefix_agree(bb_p, bb_e, p4, ndim);
        let p5 = decode_rev0_plan_spec(bb_p, p4, ndim).unwrap().2;
        let num_tiles = count_grid_tiles_checked_spec(shape, sc_shape).unwrap().1;
        let p6 = if fl.lossy_enabled && !fl.lossy_is_exact {
            lemma_lossy_spec_header_meta_prefix_agree(bb_p, bb_e, p5, dtype, shape);
            decode_lossy_spec_header_meta_spec(bb_p, p5, dtype, shape).unwrap().2
        } else {
            p5
        };
        lemma_cat_dict_opt_prefix_agree(
            bb_p, bb_e, p6, dtype, fl.nodata_kind, fl.nodata_bits_wire,
        );
        let p7 = decode_cat_dict_opt_spec(
            bb_p, p6, dtype, fl.nodata_kind, fl.nodata_bits_wire,
        ).unwrap().1;
        let p8 = if num_tiles >= 2 {
            assert(bb_e[p7] == bb_p[p7]);
            if bb_p[p7] != 0 {
                assert(bb_e[p7 + 1] == bb_p[p7 + 1]);
            }
            decode_dir_width_spec(bb_p, p7).unwrap().1
        } else {
            p7
        };
        lemma_align_zero_padded_prefix_bb(bb_p, bb_e, p8);
    }

    let base_res = parse_chunk_header_base_rev0_spec(prefix, max_elements, true).unwrap();
    assert(parse_chunk_header_base_rev0_spec(encoded, max_elements, true) == Some(base_res));
    if let Some(klen) = base_res.1 {
        let poff = base_res.0.payload_offset as int;
        let kend = poff + (klen as int);
        assert(kend <= prefix.len());
        assert(encoded.subrange(poff, kend) =~= prefix.subrange(poff, kend));
    }
}

#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(60))]
pub(crate) proof fn lemma_parse_ready_header_rev0_props(
    encoded: Seq<u8>,
    max_elements: usize,
    hdr: Rev0ChunkHeaderSpec,
)
    requires
        parse_ready_header_rev0_spec(encoded, max_elements) == Some(hdr),
    ensures
        hdr.wf(),
        hdr.num_elems <= max_elements,
        hdr.payload_offset <= encoded.len(),
        encoded.len() <= (usize::MAX / 8) as nat,
        forall|d: int| 0 <= d < hdr.shape.len() ==> #[trigger] hdr.shape[d] <= u32::MAX as usize,
        hdr.tile.chunk_is_raw ==> hdr.sc_shape == hdr.shape,
{
    reveal(parse_ready_header_rev0_spec);
    reveal(parse_chunk_header_base_rev0_spec);
    let bb = bytes_bits(encoded);
    lemma_bytes_bits(encoded);
    lemma_dtype_header_prefix_agree(bb, bb, 64);
    let dtp = decode_dtype_header_spec(bb, 64).unwrap();
    let dtype = dtp.0;
    let p_dt = dtp.1;
    crate::bitstream::lemma_wbits_bound(bb, p_dt, 4);
    vstd::arithmetic::power2::lemma2_to64();
    let ndim = wbits(bb, p_dt, 4nat) as usize;
    let chunk_is_raw = bb[p_dt + 4] != 0;
    if chunk_is_raw {
        lemma_rev0_dims_prefix_agree(bb, bb, p_dt + 6, ndim as nat);
        let shp = decode_rev0_dims_spec(bb, p_dt + 6, ndim as nat).unwrap();
        let shape = shp.0;
        let p_dims = shp.1;
        lemma_align_zero_padded_prefix_bb(bb, bb, p_dims);
        lemma_identity_plan_seqs_wf(ndim);
        let vr_none = ResolvedValidRange { min_raw: None, max_raw: None };
        assert(vr_none.wf(dtype));
        if shape_prod_spec(shape, shape.len() as int) > 0 {
            crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape, shape.len() as int);
        }
    } else {
        lemma_nodata_and_lossy_flags_prefix_agree(bb, bb, p_dt + 6, dtype, true);
        let flp = decode_rev0_nodata_and_lossy_flags_spec(bb, p_dt + 6, dtype, true).unwrap();
        let fl = flp.0;
        let p2 = flp.1;
        lemma_rev0_dims_prefix_agree(bb, bb, p2, ndim as nat);
        let shp = decode_rev0_dims_spec(bb, p2, ndim as nat).unwrap();
        let shape = shp.0;
        let p3 = shp.1;
        let has_zero_dim = has_zero_usize_loop_spec(shape, 0);
        if shape_prod_spec(shape, shape.len() as int) > 0 {
            crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape, shape.len() as int);
            lemma_has_zero_usize_loop_false(shape, 0);
        }
        let single_tile = bb[p3] != 0;
        let (sc_shape, p4) = if single_tile {
            (shape, p3 + 1)
        } else {
            lemma_sc_dims_prefix_agree(bb, bb, p3 + 1, ndim, has_zero_dim, 0, Seq::empty());
            read_sc_dims_loop_spec(bb, p3 + 1, ndim, has_zero_dim, 0, Seq::empty()).unwrap()
        };
        lemma_rev0_plan_prefix_agree(bb, bb, p4, ndim);
        let p5 = decode_rev0_plan_spec(bb, p4, ndim).unwrap().2;
        let num_tiles = count_grid_tiles_checked_spec(shape, sc_shape).unwrap().1;
        let p6 = if fl.lossy_enabled && !fl.lossy_is_exact {
            lemma_lossy_spec_header_meta_prefix_agree(bb, bb, p5, dtype, shape);
            decode_lossy_spec_header_meta_spec(bb, p5, dtype, shape).unwrap().2
        } else {
            p5
        };
        lemma_cat_dict_opt_prefix_agree(
            bb, bb, p6, dtype, fl.nodata_kind, fl.nodata_bits_wire,
        );
        let p7 = decode_cat_dict_opt_spec(
            bb, p6, dtype, fl.nodata_kind, fl.nodata_bits_wire,
        ).unwrap().1;
        let p8 = if num_tiles >= 2 {
            decode_dir_width_spec(bb, p7).unwrap().1
        } else {
            p7
        };
        lemma_align_zero_padded_prefix_bb(bb, bb, p8);
    }
}

pub(crate) proof fn lemma_parse_ready_header_rev0_max_elems_monotone(
    encoded: Seq<u8>,
    m1: usize,
    m2: usize,
)
    requires
        m1 <= m2,
        parse_ready_header_rev0_spec(encoded, m1).is_some(),
    ensures
        parse_ready_header_rev0_spec(encoded, m2) == parse_ready_header_rev0_spec(encoded, m1),
{
    reveal(parse_ready_header_rev0_spec);
    reveal(parse_chunk_header_base_rev0_spec);
}

} // verus!
