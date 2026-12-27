//! Chunk-global `Threefry-4x32-12` counter-based RNG (Salmon et al., SC 2011),
//! data-independent CSPRNG chunk keying, unclipped 16-bit FPU-free subtractive dithering,
//! decoupled finite-outlier passthrough (`pt_words`), and closed-loop `Q8` N-D product
//! dither-conditioned prediction for `LPCodecD`.

use crate::bitstream::{BitReader, BitWriter};
use crate::dtype::{
    Dtype, NodataValue, f64_to_raw_float_rne, int_raw_to_signed, int_signed_to_raw,
    raw_float_is_finite, raw_float_to_f64,
};
use crate::error::LpcodecError;
use crate::float_map::{mantissa_bits, soft_ieee_mul_i64};
use crate::mask::{MaskCoding, decode_mask, encode_mask};
use crate::nd::{Effort, channel_hdr_bit_cost, read_channel_refs, write_channel_refs};
use crate::ols::{Ar1Gram, Ar2Gram};
use crate::order::{ permute_slice, unpermute_slice };
use crate::predictor::{Ar2Coefs, StartupMode, sanitize_ar2, stepdown_ar2_for_mode};
use crate::quant::{
    Tolerance, canonicalize_float_zero_raw, float_abs_elem_within_bound,
    int_odd_step_for_max_error,
};
use crate::subexp::{
    DualEntropyHist, best_signed_subexp_k, best_unsigned_subexp_k, k_header_bits, read_rice_esc,
    read_signed_subexp, read_unsigned_subexp, signed_bit_depth, unsigned_bit_depth, write_rice_esc,
    write_signed_subexp, write_unsigned_subexp,
};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Predictor Wiener attenuation strategy for Track B ablations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DitherWienerMode {
    /// Default: direct OLS on known dither-subtracted `y_tilde = x + E`
    /// (which automatically equals `(R_X + sigma_E^2 I)^{-1} r_X` with `0` extra wire bits).
    #[default]
    DirectNoisyOls = 0,
    /// Subtract quantization variance `256^2 / 12` from lag-0 diagonal to recover unattenuated clean `Q4` `AR(2)`.
    CleanOlsUnattenuated = 1,
    /// Fit clean `Q4` `AR(2)` and apply symmetric integer SNR attenuation from `(c1, c2)` + residual scale `k` (`0` wire bits).
    DecoderDerivedCleanQ4PlusK = 2,
}

/// Lossy trailing-axis inter-band `ChannelRef` policy for Track D ablations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LossyChannelMode {
    /// Production default: keep `dither_cond` predictor enum minimal (`Zero / Ar2 / Ema`, `0` lossy `ChannelRef` wire bits),
    /// using `PerSliceK` + `PerSliceDC` for heterogeneous bands.
    #[default]
    DefaultNoLossyChRef = 0,
    /// Research candidate: enable trailing-axis in-loop `ChannelRef` (`0 <= ref_c < c`) + `elem_scale` slice DC inside `dither_cond`.
    ResearchLossyChRef = 1,
    AdjacentOnly = 2,
    Off = 3,
}

/// Process-wide atomic research override options (visible across scoped worker threads) for Track B,
/// Track D, and leave-one-out ablations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DitherResearchOpts {
    pub pass0_only_cascade: bool,
    pub wiener_mode: DitherWienerMode,
    pub disable_stage2_search: bool,
    pub disable_ema: bool,
    pub disable_pipe: bool,
    pub lossy_channel_mode: LossyChannelMode,
}

impl DitherResearchOpts {
    fn pack(self) -> u32 {
        let mut v = 0u32;
        if self.pass0_only_cascade {
            v |= 1 << 0;
        }
        if self.disable_stage2_search {
            v |= 1 << 1;
        }
        if self.disable_ema {
            v |= 1 << 2;
        }
        if self.disable_pipe {
            v |= 1 << 3;
        }
        v |= (self.wiener_mode as u32) << 4;
        v |= (self.lossy_channel_mode as u32) << 8;
        v
    }

    fn unpack(v: u32) -> Self {
        let wiener_mode = match (v >> 4) & 3 {
            1 => DitherWienerMode::CleanOlsUnattenuated,
            2 => DitherWienerMode::DecoderDerivedCleanQ4PlusK,
            _ => DitherWienerMode::DirectNoisyOls,
        };
        let lossy_channel_mode = match (v >> 8) & 3 {
            1 => LossyChannelMode::ResearchLossyChRef,
            2 => LossyChannelMode::AdjacentOnly,
            3 => LossyChannelMode::Off,
            _ => LossyChannelMode::DefaultNoLossyChRef,
        };
        Self {
            pass0_only_cascade: (v & (1 << 0)) != 0,
            disable_stage2_search: (v & (1 << 1)) != 0,
            disable_ema: (v & (1 << 2)) != 0,
            disable_pipe: (v & (1 << 3)) != 0,
            wiener_mode,
            lossy_channel_mode,
        }
    }
}

static DITHER_RESEARCH_PACKED: AtomicU32 = AtomicU32::new(0);

#[inline]
pub fn current_dither_research_opts() -> DitherResearchOpts {
    DitherResearchOpts::unpack(DITHER_RESEARCH_PACKED.load(Ordering::Relaxed))
}

/// Execute `f` under temporary `DitherResearchOpts` (visible across worker threads; restored on return).
pub fn with_dither_research_opts<R>(opts: DitherResearchOpts, f: impl FnOnce() -> R) -> R {
    struct Guard(u32);
    impl Drop for Guard {
        fn drop(&mut self) {
            DITHER_RESEARCH_PACKED.store(self.0, Ordering::SeqCst);
        }
    }
    let prev = DITHER_RESEARCH_PACKED.swap(opts.pack(), Ordering::SeqCst);
    let _g = Guard(prev);
    f()
}

/// Accumulated diagnostic comparison of `LPCodecD` (`PIPE`/dense/sparse) residual coding against
/// causal 16-bucket Krichevsky–Trofimov (`KT`) adaptive range coding and oracle conditional entropy.
#[derive(Debug, Clone, Copy, Default)]
pub struct PipeEntropyAudit {
    pub subchunks: u64,
    pub valid_elems: u64,
    pub pipe_chosen_tiles: u64,
    pub kt_won_tiles: u64,
    pub actual_payload_bits: u64,
    pub actual_res_bits: u64,
    /// Exact 1-bit-gated hybrid (`min(LPCodecD_res, KT_Rng16) + 1` bit per coarse tile).
    pub gated_kt_res_bits: f64,
    /// Unreachable 1-bit-gated oracle 16-bucket conditional Shannon entropy `min(LPCodecD_res, Oracle_Cond16)`.
    pub gated_oracle_res_bits: f64,
    /// Unconditioned per-tile scalar Shannon entropy `H(R)`.
    pub uncond_shannon_res_bits: f64,
}

static PIPE_AUDIT_ENABLED: AtomicBool = AtomicBool::new(false);
static PIPE_AUDIT_ACC: Mutex<PipeEntropyAudit> = Mutex::new(PipeEntropyAudit {
    subchunks: 0,
    valid_elems: 0,
    pipe_chosen_tiles: 0,
    kt_won_tiles: 0,
    actual_payload_bits: 0,
    actual_res_bits: 0,
    gated_kt_res_bits: 0.0,
    gated_oracle_res_bits: 0.0,
    uncond_shannon_res_bits: 0.0,
});

/// Run `f` while accumulating exact per-tile `PIPE` vs. 16-bucket range-coding conditional entropy bounds.
pub fn with_pipe_entropy_audit<R>(f: impl FnOnce() -> R) -> (R, PipeEntropyAudit) {
    if let Ok(mut g) = PIPE_AUDIT_ACC.lock() {
        *g = PipeEntropyAudit::default();
    }
    PIPE_AUDIT_ENABLED.store(true, Ordering::SeqCst);
    let out = f();
    PIPE_AUDIT_ENABLED.store(false, Ordering::SeqCst);
    let audit = PIPE_AUDIT_ACC.lock().map(|g| *g).unwrap_or_default();
    (out, audit)
}

#[derive(Clone, Copy, Default)]
struct PipeTileAudit {
    valid_elems: u64,
    chose_pipe: bool,
    kt_won: bool,
    payload_bits: u64,
    res_bits: u64,
    gated_kt_bits: f64,
    gated_oracle_bits: f64,
    uncond_bits: f64,
}

fn compute_tile_pipe_audit(
    res: &[i64],
    d_bound: &[u8],
    flip_neg: &[bool],
    fg_valid: &[bool],
    eff_w: u32,
    payload_bits: u64,
    hdr_bits: u64,
    chose_pipe: bool,
) -> PipeTileAudit {
    // 9-symbol alphabet per bucket: `r_ori in -3..=4` mapped to `0..=7`, plus `8 = escape` (paying optimal Subexp tail).
    const ALPHA: usize = 9;
    let mut bucket_cnt = [[0u64; ALPHA]; 16];
    let mut bucket_tot = [0u64; 16];
    let mut esc_dcnt = [0u64; 65];
    let mut n_esc = 0u64;
    let mut uncond_map = std::collections::BTreeMap::<i64, u64>::new();
    let mut valid_elems = 0u64;
    let mut kt_bits = 0.0f64;

    for i in 0..res.len() {
        if !fg_valid[i] {
            continue;
        }
        valid_elems += 1;
        let r = res[i];
        *uncond_map.entry(r).or_insert(0) += 1;
        let b = (d_bound[i].min(127) >> 3) as usize;
        let r_ori = if flip_neg[i] { r.wrapping_neg() } else { r };
        let sym = if (-3..=4).contains(&r_ori) {
            (r_ori + 3) as usize
        } else {
            esc_dcnt[signed_bit_depth(r_ori).min(eff_w) as usize] += 1;
            n_esc += 1;
            8usize
        };
        let num = (bucket_cnt[b][sym] as f64) + 0.5;
        let den = (bucket_tot[b] as f64) + (ALPHA as f64) * 0.5;
        kt_bits -= (num / den).log2();
        bucket_cnt[b][sym] += 1;
        bucket_tot[b] += 1;
    }

    let escape_extra_bits = if n_esc > 0 {
        let (_, eb) = best_signed_subexp_k(&esc_dcnt, eff_w, 0);
        (k_header_bits(eff_w, 0) as f64) + (eb as f64)
    } else {
        0.0
    };

    if valid_elems > 0 {
        kt_bits += 16.0 + escape_extra_bits; // 2-byte range-coder state flush + escape suffixes
    }

    let mut oracle_cond = escape_extra_bits;
    for b in 0..16 {
        let tot = bucket_tot[b];
        if tot == 0 {
            continue;
        }
        let tf = tot as f64;
        for s in 0..ALPHA {
            let c = bucket_cnt[b][s];
            if c > 0 {
                let cf = c as f64;
                oracle_cond -= cf * (cf / tf).log2();
            }
        }
    }

    let mut uncond_b = 0.0f64;
    if valid_elems > 0 {
        let vf = valid_elems as f64;
        for &c in uncond_map.values() {
            let cf = c as f64;
            uncond_b -= cf * (cf / vf).log2();
        }
    }

    let res_bits = payload_bits.saturating_sub(hdr_bits);
    let gate_bit = if eff_w <= 5 && valid_elems >= 32 { 1.0 } else { 0.0 };
    let (gated_kt_bits, kt_won) = if gate_bit > 0.0 && (kt_bits + 1.0) < (res_bits as f64) {
        (kt_bits + 1.0, true)
    } else {
        ((res_bits as f64) + gate_bit, false)
    };
    let gated_oracle_bits = (res_bits as f64).min(oracle_cond);

    PipeTileAudit {
        valid_elems,
        chose_pipe,
        kt_won,
        payload_bits,
        res_bits,
        gated_kt_bits,
        gated_oracle_bits,
        uncond_bits: uncond_b,
    }
}

const DOMAIN_CHUNK_COORD: u32 = 0x4C50_4332; // "LPC2"
const MAX_FLOAT_ABS_Q: i64 = 1i64 << 44;

/// Pseudorandom subtractive dithering configuration for bounded-error (`Tolerance`) modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DitherMode {
    /// Disable subtractive dithering (deterministic uniform / mantissa rounding).
    None,
    /// Default: 128-bit `Threefry-4x32-12` subtractive dithering on `Absolute` / `AbsAndRel`
    /// tolerances, seeded via OS CSPRNG + atomic chunk nonce (**strictly independent of `data`**).
    #[default]
    Auto,
    /// Deterministic 128-bit chunk key `[u32; 4]` on `Absolute` / `AbsAndRel` tolerances.
    Seeded([u32; 4]),
    /// Enable `Auto` 128-bit subtractive dithering on `Absolute`, `AbsAndRel`, and `Relative*`.
    AutoWithRelative,
    /// Deterministic 128-bit chunk key `[u32; 4]` on `Absolute`, `AbsAndRel`, and `Relative*`.
    SeededWithRelative([u32; 4]),
}

impl DitherMode {
    #[inline]
    pub const fn seeded_u128(seed: u128) -> Self {
        Self::Seeded([
            seed as u32,
            (seed >> 32) as u32,
            (seed >> 64) as u32,
            (seed >> 96) as u32,
        ])
    }

    #[inline]
    pub const fn key_u128_to_words(seed: u128) -> [u32; 4] {
        [
            seed as u32,
            (seed >> 32) as u32,
            (seed >> 64) as u32,
            (seed >> 96) as u32,
        ]
    }

    #[inline]
    pub const fn words_to_key_u128(w: [u32; 4]) -> u128 {
        (w[0] as u128)
            | ((w[1] as u128) << 32)
            | ((w[2] as u128) << 64)
            | ((w[3] as u128) << 96)
    }

    /// Resolve an active 128-bit `chunk_key` if subtractive dithering applies to `(dtype, tol)`.
    pub fn resolve_chunk_key(self, dtype: Dtype, tol: Tolerance, has_map: bool) -> Option<[u32; 4]> {
        let wants_abs = has_map
            || match tol {
                Tolerance::Absolute { max_error } => {
                    if dtype.is_float() {
                        max_error > 0.0 && max_error.is_finite()
                    } else {
                        int_odd_step_for_max_error(max_error, dtype) >= 3
                    }
                }
                Tolerance::AbsAndRel { max_abs_error, keepbits } => {
                    dtype.is_float()
                        && ((max_abs_error > 0.0 && max_abs_error.is_finite())
                            || keepbits < dtype.mantissa_bits())
                }
                _ => false,
            };
        let wants_rel = dtype.is_float()
            && match tol {
                Tolerance::Relative { keepbits } | Tolerance::RelativeUnsignedZero { keepbits } => {
                    keepbits < dtype.mantissa_bits()
                }
                _ => false,
            };
        match self {
            Self::None => None,
            Self::Auto => wants_abs.then(auto_chunk_key_independent),
            Self::Seeded(k) => wants_abs.then_some(k),
            Self::AutoWithRelative => (wants_abs || wants_rel).then(auto_chunk_key_independent),
            Self::SeededWithRelative(k) => (wants_abs || wants_rel).then_some(k),
        }
    }
}

fn try_read_dev_urandom_16() -> Option<[u32; 4]> {
    use std::fs::File;
    use std::io::Read;
    use std::sync::OnceLock;

    static HAS_DEV_URANDOM: OnceLock<bool> = OnceLock::new();
    if !*HAS_DEV_URANDOM.get_or_init(|| File::open("/dev/urandom").is_ok()) {
        return None;
    }
    let mut f = File::open("/dev/urandom").ok()?;
    let mut buf = [0u8; 16];
    f.read_exact(&mut buf).ok()?;
    Some([
        u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
        u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
        u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
        u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
    ])
}

fn current_pid_safe() -> u32 {
    use std::sync::OnceLock;

    static CAN_GET_PID: OnceLock<bool> = OnceLock::new();
    if *CAN_GET_PID.get_or_init(|| std::panic::catch_unwind(std::process::id).is_ok()) {
        std::process::id()
    } else {
        0
    }
}

fn fallback_seed_for_pid(pid: u32, nonce: u64) -> [u32; 4] {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};

    static FALLBACK_PID_TAG: AtomicU64 = AtomicU64::new(0);
    static FALLBACK_KEY_LO: AtomicU64 = AtomicU64::new(0);
    static FALLBACK_KEY_HI: AtomicU64 = AtomicU64::new(0);

    let tag = (pid as u64) | (1u64 << 63);
    let (lo, hi) = if FALLBACK_PID_TAG.load(Ordering::Acquire) == tag {
        (
            FALLBACK_KEY_LO.load(Ordering::Relaxed),
            FALLBACK_KEY_HI.load(Ordering::Relaxed),
        )
    } else {
        let spawned = std::thread::Builder::new()
            .spawn(|| {
                let mut h0 = RandomState::new().build_hasher();
                h0.write_u64(0x517C_C1B7_2722_0A95);
                let mut h1 = RandomState::new().build_hasher();
                h1.write_u64(0x9E37_79B9_7F4A_7C15);
                (h0.finish(), h1.finish())
            })
            .ok()
            .and_then(|jh| jh.join().ok());
        let (lo, hi) = match spawned {
            Some(pair) => pair,
            None => {
                let stack_addr = std::ptr::from_ref(&tag) as usize as u64;
                let mut h0 = RandomState::new().build_hasher();
                h0.write_u64(0x517C_C1B7_2722_0A95 ^ stack_addr ^ nonce);
                let mut h1 = RandomState::new().build_hasher();
                h1.write_u64(
                    0x9E37_79B9_7F4A_7C15 ^ stack_addr.rotate_left(17) ^ nonce.rotate_left(31),
                );
                (h0.finish(), h1.finish())
            }
        };
        FALLBACK_KEY_LO.store(lo, Ordering::Relaxed);
        FALLBACK_KEY_HI.store(hi, Ordering::Relaxed);
        FALLBACK_PID_TAG.store(tag, Ordering::Release);
        (lo, hi)
    };
    [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32]
}

/// Generate a fork-safe, data-independent 128-bit `chunk_key` from the OS CSPRNG
/// (required by Schuchman's theorem / Crypto-Lemma).
pub fn auto_chunk_key_independent() -> [u32; 4] {
    use std::sync::atomic::{AtomicU64, Ordering};

    const AUX_KEY: [u32; 4] = [0x243F_6A88, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344];
    const DOMAIN_DITHER: u32 = 0x4449_5448;
    static CHUNK_NONCE: AtomicU64 = AtomicU64::new(1);

    let nonce = CHUNK_NONCE.fetch_add(1, Ordering::Relaxed);
    let pid = current_pid_safe();
    let ctr = [nonce as u32, (nonce >> 32) as u32, pid, DOMAIN_DITHER];

    if let Some(os_words) = try_read_dev_urandom_16() {
        let mask = threefry4x32_12(AUX_KEY, ctr);
        [
            os_words[0] ^ mask[0],
            os_words[1] ^ mask[1],
            os_words[2] ^ mask[2],
            os_words[3] ^ mask[3],
        ]
    } else {
        let base = fallback_seed_for_pid(pid, nonce);
        threefry4x32_12(base, ctr)
    }
}

/// Deterministically derive a unique 128-bit `chunk_key` from `(dataset_seed, chunk_coords)`
/// via domain-separated `Threefry-4x32-12` folding (reproducible across distributed Zarr workers).
pub fn derive_chunk_key(dataset_seed: u128, chunk_coords: &[u64]) -> u128 {
    let mut state = threefry4x32_12(
        DitherMode::key_u128_to_words(dataset_seed),
        [chunk_coords.len() as u32, 0, DOMAIN_CHUNK_COORD, 0],
    );
    for (d, &c) in chunk_coords.iter().enumerate() {
        state = threefry4x32_12(
            state,
            [
                c as u32,
                (c >> 32) as u32,
                DOMAIN_CHUNK_COORD,
                (d as u32).wrapping_add(1),
            ],
        );
    }
    DitherMode::words_to_key_u128(state)
}

/// Domain-separated sub-chunk key derivation for deterministic per-tile reader-side `Stochastic` rounding.
#[inline]
pub fn derive_subchunk_key(seed: [u32; 4], tile_id: u64) -> [u32; 4] {
    threefry4x32_12(
        seed,
        [
            tile_id as u32,
            (tile_id >> 32) as u32,
            0x5355_4243,
            0x484E_4B31,
        ],
    )
}

/// Official Random123 `Threefry-4x32-12` bijection (Salmon et al., SC 2011).
#[inline]
pub fn threefry4x32_12(key: [u32; 4], ctr: [u32; 4]) -> [u32; 4] {
    let ks0 = key[0];
    let ks1 = key[1];
    let ks2 = key[2];
    let ks3 = key[3];
    let ks4 = ks0 ^ ks1 ^ ks2 ^ ks3 ^ 0x1BD1_1BDAu32;

    let mut x0 = ctr[0].wrapping_add(ks0);
    let mut x1 = ctr[1].wrapping_add(ks1);
    let mut x2 = ctr[2].wrapping_add(ks2);
    let mut x3 = ctr[3].wrapping_add(ks3);

    // Rounds 0..3
    x0 = x0.wrapping_add(x1); x1 = x1.rotate_left(10) ^ x0;
    x2 = x2.wrapping_add(x3); x3 = x3.rotate_left(26) ^ x2;
    x0 = x0.wrapping_add(x3); x3 = x3.rotate_left(11) ^ x0;
    x2 = x2.wrapping_add(x1); x1 = x1.rotate_left(21) ^ x2;
    x0 = x0.wrapping_add(x1); x1 = x1.rotate_left(13) ^ x0;
    x2 = x2.wrapping_add(x3); x3 = x3.rotate_left(27) ^ x2;
    x0 = x0.wrapping_add(x3); x3 = x3.rotate_left(23) ^ x0;
    x2 = x2.wrapping_add(x1); x1 = x1.rotate_left(5) ^ x2;
    x0 = x0.wrapping_add(ks1);
    x1 = x1.wrapping_add(ks2);
    x2 = x2.wrapping_add(ks3);
    x3 = x3.wrapping_add(ks4).wrapping_add(1);

    // Rounds 4..7
    x0 = x0.wrapping_add(x1); x1 = x1.rotate_left(6) ^ x0;
    x2 = x2.wrapping_add(x3); x3 = x3.rotate_left(20) ^ x2;
    x0 = x0.wrapping_add(x3); x3 = x3.rotate_left(17) ^ x0;
    x2 = x2.wrapping_add(x1); x1 = x1.rotate_left(11) ^ x2;
    x0 = x0.wrapping_add(x1); x1 = x1.rotate_left(25) ^ x0;
    x2 = x2.wrapping_add(x3); x3 = x3.rotate_left(10) ^ x2;
    x0 = x0.wrapping_add(x3); x3 = x3.rotate_left(18) ^ x0;
    x2 = x2.wrapping_add(x1); x1 = x1.rotate_left(20) ^ x2;
    x0 = x0.wrapping_add(ks2);
    x1 = x1.wrapping_add(ks3);
    x2 = x2.wrapping_add(ks4);
    x3 = x3.wrapping_add(ks0).wrapping_add(2);

    // Rounds 8..11
    x0 = x0.wrapping_add(x1); x1 = x1.rotate_left(10) ^ x0;
    x2 = x2.wrapping_add(x3); x3 = x3.rotate_left(26) ^ x2;
    x0 = x0.wrapping_add(x3); x3 = x3.rotate_left(11) ^ x0;
    x2 = x2.wrapping_add(x1); x1 = x1.rotate_left(21) ^ x2;
    x0 = x0.wrapping_add(x1); x1 = x1.rotate_left(13) ^ x0;
    x2 = x2.wrapping_add(x3); x3 = x3.rotate_left(27) ^ x2;
    x0 = x0.wrapping_add(x3); x3 = x3.rotate_left(23) ^ x0;
    x2 = x2.wrapping_add(x1); x1 = x1.rotate_left(5) ^ x2;
    x0 = x0.wrapping_add(ks3);
    x1 = x1.wrapping_add(ks4);
    x2 = x2.wrapping_add(ks0);
    x3 = x3.wrapping_add(ks1).wrapping_add(3);

    [x0, x1, x2, x3]
}

/// Evaluate the 64-bit dither word at **chunk-global** raster index `global_idx`.
#[inline]
pub fn dither_u64_at(chunk_key: [u32; 4], global_idx: u64) -> u64 {
    let blk = global_idx >> 1;
    let out = threefry4x32_12(chunk_key, [blk as u32, (blk >> 32) as u32, 0, 0]);
    if (global_idx & 1) == 0 {
        (out[0] as u64) | ((out[1] as u64) << 32)
    } else {
        (out[2] as u64) | ((out[3] as u64) << 32)
    }
}

#[inline]
fn mix_x8(a: &mut [u32; 8], b: &mut [u32; 8], r: u32) {
    for l in 0..8 {
        a[l] = a[l].wrapping_add(b[l]);
        b[l] = b[l].rotate_left(r) ^ a[l];
    }
}

#[inline]
fn add_key_x8(a: &mut [u32; 8], k: u32) {
    for slot in a.iter_mut() {
        *slot = slot.wrapping_add(k);
    }
}

/// 8-lane SIMD-vectorizable `Threefry-4x32-12` batch (`16` contiguous `u64` draws starting at even `base_idx`).
#[inline]
pub fn dither_u64_x16(chunk_key: [u32; 4], base_idx: u64) -> [u64; 16] {
    debug_assert_eq!(base_idx & 1, 0);
    let ks0 = chunk_key[0];
    let ks1 = chunk_key[1];
    let ks2 = chunk_key[2];
    let ks3 = chunk_key[3];
    let ks4 = ks0 ^ ks1 ^ ks2 ^ ks3 ^ 0x1BD1_1BDAu32;

    let blk0 = base_idx >> 1;
    let mut x0 = [0u32; 8];
    let mut x1 = [0u32; 8];
    let mut x2 = [ks2; 8];
    let mut x3 = [ks3; 8];
    for l in 0..8 {
        let b = blk0.wrapping_add(l as u64);
        x0[l] = (b as u32).wrapping_add(ks0);
        x1[l] = ((b >> 32) as u32).wrapping_add(ks1);
    }

    mix_x8(&mut x0, &mut x1, 10); mix_x8(&mut x2, &mut x3, 26);
    mix_x8(&mut x0, &mut x3, 11); mix_x8(&mut x2, &mut x1, 21);
    mix_x8(&mut x0, &mut x1, 13); mix_x8(&mut x2, &mut x3, 27);
    mix_x8(&mut x0, &mut x3, 23); mix_x8(&mut x2, &mut x1, 5);
    add_key_x8(&mut x0, ks1); add_key_x8(&mut x1, ks2);
    add_key_x8(&mut x2, ks3); add_key_x8(&mut x3, ks4); add_key_x8(&mut x3, 1);

    mix_x8(&mut x0, &mut x1, 6);  mix_x8(&mut x2, &mut x3, 20);
    mix_x8(&mut x0, &mut x3, 17); mix_x8(&mut x2, &mut x1, 11);
    mix_x8(&mut x0, &mut x1, 25); mix_x8(&mut x2, &mut x3, 10);
    mix_x8(&mut x0, &mut x3, 18); mix_x8(&mut x2, &mut x1, 20);
    add_key_x8(&mut x0, ks2); add_key_x8(&mut x1, ks3);
    add_key_x8(&mut x2, ks4); add_key_x8(&mut x3, ks0); add_key_x8(&mut x3, 2);

    mix_x8(&mut x0, &mut x1, 10); mix_x8(&mut x2, &mut x3, 26);
    mix_x8(&mut x0, &mut x3, 11); mix_x8(&mut x2, &mut x1, 21);
    mix_x8(&mut x0, &mut x1, 13); mix_x8(&mut x2, &mut x3, 27);
    mix_x8(&mut x0, &mut x3, 23); mix_x8(&mut x2, &mut x1, 5);
    add_key_x8(&mut x0, ks3); add_key_x8(&mut x1, ks4);
    add_key_x8(&mut x2, ks0); add_key_x8(&mut x3, ks1); add_key_x8(&mut x3, 3);

    let mut out = [0u64; 16];
    for l in 0..8 {
        out[2 * l] = (x0[l] as u64) | ((x1[l] as u64) << 32);
        out[2 * l + 1] = (x2[l] as u64) | ((x3[l] as u64) << 32);
    }
    out
}

#[inline]
fn fill_contiguous_r64(chunk_key: [u32; 4], mut g_idx: u64, dst: &mut [u64]) {
    let mut pos = 0usize;
    let n = dst.len();
    if pos < n && (g_idx & 1) == 1 {
        dst[pos] = dither_u64_at(chunk_key, g_idx);
        pos += 1;
        g_idx += 1;
    }
    while pos + 16 <= n {
        let batch = dither_u64_x16(chunk_key, g_idx);
        dst[pos..pos + 16].copy_from_slice(&batch);
        pos += 16;
        g_idx += 16;
    }
    while pos < n {
        dst[pos] = dither_u64_at(chunk_key, g_idx);
        pos += 1;
        g_idx += 1;
    }
}

/// Fill a sub-chunk's unpermuted `r64` buffer using **chunk-global** raster coordinates `I_global`.
///
/// Guarantees that every pixel `(g_0, ..., g_{n-1})` receives the exact same pseudorandom draw
/// regardless of `subchunk_shape`, `dim_order`, thread count, or partial-box subset.
pub fn fill_subchunk_global_r64(
    chunk_key: [u32; 4],
    full_strides: &[usize],
    origin: &[usize],
    sc_shape: &[usize],
) -> Vec<u64> {
    let ndim = sc_shape.len();
    if ndim == 0 {
        return vec![dither_u64_at(chunk_key, 0)];
    }
    let n: usize = sc_shape.iter().product();
    let mut out = vec![0u64; n];
    if n == 0 {
        return out;
    }

    let mut base_global: u64 = 0;
    for d in 0..ndim {
        base_global += (origin[d] as u64) * (full_strides[d] as u64);
    }

    let inner_len = sc_shape[ndim - 1];
    let inner_stride = full_strides[ndim - 1];
    if ndim == 1 && inner_stride == 1 {
        fill_contiguous_r64(chunk_key, base_global, &mut out);
        return out;
    }

    let outer_dims = &sc_shape[..ndim - 1];
    let outer_count = n / inner_len;
    let mut coord = vec![0usize; ndim - 1];
    let mut cur_row_global = base_global;

    for row in 0..outer_count {
        let dst_row = &mut out[row * inner_len..(row + 1) * inner_len];
        if inner_stride == 1 {
            fill_contiguous_r64(chunk_key, cur_row_global, dst_row);
        } else {
            for j in 0..inner_len {
                dst_row[j] = dither_u64_at(chunk_key, cur_row_global + (j * inner_stride) as u64);
            }
        }
        for d in (0..outer_dims.len()).rev() {
            coord[d] += 1;
            cur_row_global += full_strides[d] as u64;
            if coord[d] < outer_dims[d] {
                break;
            }
            cur_row_global -= (coord[d] * full_strides[d]) as u64;
            coord[d] = 0;
        }
    }
    out
}

/// Branchless odd-step integer dither in `[-k, +k]` (`step = 2k + 1 >= 3`).
#[inline]
pub fn dither_int_mulhi64(r64: u64, step: u64) -> i64 {
    let u = (((r64 as u128) * (step as u128)) >> 64) as u64;
    let half = step / 2;
    if u >= half {
        (u - half) as i64
    } else {
        -((half - u) as i64)
    }
}

/// Zero-mean dyadic odd numerator `2*d + 1 - 2^b_bits` in `[-(2^b - 1), +(2^b - 1)]` for `1 <= b_bits <= 16`.
#[inline]
pub fn dither_dyadic_odd(r64: u64, b_bits: u32) -> i64 {
    debug_assert!((1..=16).contains(&b_bits));
    let two_b = 1u64 << b_bits;
    let d = (r64 & (two_b - 1)) as i64;
    2 * d + 1 - (two_b as i64)
}

/// Unclipped signed `i128` reconstruction of integer odd-step subtractive dither (`E_U[v | x] = x`
/// across the entire `[T_min, T_max]` range including rails when widened to a larger `out_dtype`).
#[inline(always)]
pub fn int_dither_recon_wide(dtype: Dtype, q: i64, step: u64, d: i64) -> i128 {
    let w = dtype.bit_width();
    if w <= 60 && step >= 1 && step <= (1u64 << 60) {
        let s = step as i64;
        if dtype.is_unsigned_int() {
            let max_u = dtype.width_mask();
            let max_qu = (max_u + step / 2) / step;
            let mid = (max_qu / 2) as i64;
            let qu = q.saturating_add(mid).clamp(-2, (max_qu as i64) + 2);
            return (qu as i128) * (s as i128) - (d as i128);
        } else {
            let half = 1u64 << (w - 1);
            let q_cap = ((half / step) as i64) + 2;
            let qc = q.clamp(-q_cap, q_cap);
            return (qc as i128) * (s as i128) - (d as i128);
        }
    }
    let s = step as i128;
    if dtype.is_unsigned_int() {
        let max_u = dtype.width_mask() as u128;
        let max_qu = (max_u + (step as u128) / 2) / (step as u128);
        let mid = (max_qu / 2) as i128;
        let qu = ((q as i128) + mid).clamp(-2, (max_qu as i128) + 2);
        qu * s - (d as i128)
    } else {
        let half: i128 = 1i128 << (w - 1);
        let q_cap = (half / s) + 2;
        let qc = (q as i128).clamp(-q_cap, q_cap);
        qc * s - (d as i128)
    }
}

/// Clamped native-`dtype` integer odd-step subtractive dither reconstruction (`1 <= W <= 64`).
#[inline(always)]
pub fn int_dither_recon(dtype: Dtype, q: i64, step: u64, d: i64) -> u64 {
    if step <= 1 {
        return int_signed_to_raw(dtype, q);
    }
    let w = dtype.bit_width();
    if w <= 32 && step <= (1u64 << 32) {
        let s = step as i64;
        if dtype.is_unsigned_int() {
            let max_u = dtype.width_mask();
            let max_qu = (max_u + step / 2) / step;
            let mid = (max_qu / 2) as i64;
            let qu = q.saturating_add(mid).clamp(-2, (max_qu as i64) + 2);
            let v = qu.saturating_mul(s).saturating_sub(d);
            return v.clamp(0, max_u as i64) as u64;
        } else {
            let half = 1i64 << (w - 1);
            let q_cap = (((half as u64) / step) as i64) + 2;
            let qc = q.clamp(-q_cap, q_cap);
            let v = qc.saturating_mul(s).saturating_sub(d);
            return int_signed_to_raw(dtype, v.clamp(-half, half - 1));
        }
    }
    let v = int_dither_recon_wide(dtype, q, step, d);
    if dtype.is_unsigned_int() {
        let max_u = dtype.width_mask() as i128;
        v.clamp(0, max_u) as u64
    } else {
        let half: i128 = 1i128 << (w - 1);
        let clamped = v.clamp(-half, half - 1) as i64;
        int_signed_to_raw(dtype, clamped)
    }
}

/// Quantize a single integer `raw` at odd `step >= 3` with dither `d in [-step/2, +step/2]`,
/// allowing unclipped rail codes (`q = -1` at `0` or `max_qu + 1` at `U_max`) so wide-type
/// decoding stays unbiased at boundaries while native-type clamping holds `|x_hat - x| <= step / 2`.
#[inline(always)]
pub fn quantize_int_odd_step(dtype: Dtype, raw: u64, step: u64, d: i64) -> i64 {
    if step <= 1 {
        return int_raw_to_signed(dtype, raw);
    }
    let w = dtype.bit_width();
    if w <= 60 && step <= (1u64 << 60) {
        let s = step as i64;
        let half = s >> 1;
        if dtype.is_unsigned_int() {
            let max_u = dtype.width_mask();
            let max_qu = (max_u + step / 2) / step;
            let mid = (max_qu / 2) as i64;
            let shifted = ((raw & max_u) as i64) + d;
            let qu = if shifted >= 0 {
                (shifted + half) / s
            } else {
                -((-shifted + half) / s)
            };
            return qu - mid;
        } else {
            let x = int_raw_to_signed(dtype, raw) + d;
            return if x >= 0 {
                (x + half) / s
            } else {
                -((-x + half) / s)
            };
        }
    }
    let s = step as i128;
    if dtype.is_unsigned_int() {
        let max_u = dtype.width_mask() as u128;
        let max_qu = (max_u + (step as u128) / 2) / (step as u128);
        let mid = (max_qu / 2) as i128;
        let shifted = ((raw & dtype.width_mask()) as i128) + (d as i128);
        let qu = round_div_odd_i128(shifted, s);
        (qu - mid) as i64
    } else {
        let x = int_raw_to_signed(dtype, raw) as i128;
        round_div_odd_i128(x + (d as i128), s) as i64
    }
}

#[inline]
fn round_div_odd_i128(num: i128, odd_step: i128) -> i128 {
    let half = odd_step / 2;
    if num >= 0 {
        (num + half) / odd_step
    } else {
        -((-num + half) / odd_step)
    }
}

/// FPU-free reconstruction of float `Absolute` subtractive dither (`1 <= b_bits <= 16`).
#[inline]
pub fn float_abs_dither_recon(
    dtype: Dtype,
    q: i64,
    scale_sub_bits: u64,
    b_bits: u32,
    r64: u64,
) -> u64 {
    let qc = q.clamp(-MAX_FLOAT_ABS_Q, MAX_FLOAT_ABS_Q);
    let u_odd = dither_dyadic_odd(r64, b_bits);
    let num = (qc << (b_bits + 1)) - u_odd;
    soft_ieee_mul_i64(num, scale_sub_bits, dtype)
}

/// Select `(scale_sub_bits, b_bits, step_f64)` in `dtype` so `step = 2^{b_bits + 1} * scale_sub <= 2 * max_error`
/// with normal finite `scale_sub_bits` and up to `b_bits = 16` (`65,536` dyadic dither levels).
pub fn select_float_dither_scale(dtype: Dtype, max_error: f64) -> Option<(u64, u32, f64)> {
    if !dtype.is_float() || !(max_error > 0.0) || !max_error.is_finite() {
        return None;
    }
    let m = mantissa_bits(dtype);
    let exp_mask = (1u64 << dtype.exp_bits()) - 1;
    // Leave conservative 2 ULP safety margin in target float precision so RNE rounding stays strictly <= max_error.
    let ulp_safety = 1.0 - 4.0 * 2.0_f64.powi(-(m as i32));
    let target_step = (2.0 * max_error * ulp_safety).max(0.0);
    if !(target_step > 0.0) || !target_step.is_finite() {
        return None;
    }

    let max_b = match dtype {
        Dtype::F16 | Dtype::BF16 => 10u32,
        Dtype::F32 | Dtype::F64 => 16u32,
        _ => return None,
    };
    for b_bits in (1..=max_b).rev() {
        let denom = (1u64 << (b_bits + 1)) as f64;
        let cand_sub = target_step / denom;
        let mut sbits = f64_to_raw_float_rne(dtype, cand_sub);
        let se = (sbits >> m) & exp_mask;
        if se == 0 || se >= exp_mask {
            continue;
        }
        // Step down by 1 target ULP if RNE rounded upward past `cand_sub`.
        if raw_float_to_f64(dtype, sbits) > cand_sub {
            sbits -= 1;
            let se2 = (sbits >> m) & exp_mask;
            if se2 == 0 || se2 >= exp_mask {
                continue;
            }
        }
        let sub_val = raw_float_to_f64(dtype, sbits);
        let step = sub_val * denom;
        if step > 0.0 && step <= 2.0 * max_error {
            return Some((sbits, b_bits, step));
        }
    }
    None
}

/// FPU-free reconstruction of float `Relative` significand subtractive dither.
#[inline]
pub fn float_rel_dither_recon(
    dtype: Dtype,
    nodata: NodataValue,
    wire_raw: u64,
    drop_dith: u32,
    r64: u64,
) -> u64 {
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let exp_mask = (1u64 << dtype.exp_bits()) - 1;
    let mant_mask = (1u64 << m) - 1;
    let raw_c = wire_raw & dtype.width_mask();
    if nodata.is_nodata_raw(dtype, raw_c) || drop_dith == 0 || drop_dith > m {
        return raw_c;
    }
    let exp = (raw_c >> m) & exp_mask;
    if exp < 2 || exp + 1 >= exp_mask {
        return raw_c;
    }
    let sign = raw_c & (1u64 << (w - 1));
    let w_mant = raw_c & mant_mask;
    let d = r64 & ((1u64 << drop_dith) - 1);
    let half = 1u64 << (drop_dith - 1);
    let tie_b = (r64 >> 56) & 1;
    let s_wire = (1u64 << m) + w_mant;
    let s_hat = s_wire + half - (d + tie_b);
    if s_hat < (1u64 << m) {
        let s_prev = (s_hat - (1u64 << (m - 1))) << 1;
        sign | ((exp - 1) << m) | (s_prev & mant_mask)
    } else if s_hat >= (1u64 << (m + 1)) {
        if exp + 2 >= exp_mask {
            sign | ((exp_mask - 1) << m) | mant_mask
        } else {
            sign | ((exp + 1) << m) | ((s_hat >> 1) & mant_mask)
        }
    } else {
        sign | (exp << m) | (s_hat & mant_mask)
    }
}

/// Quantize a normal float `raw` for `float_rel_dither_recon` (`k_wire = m - drop_dith`)
/// matching `float_rel_dither_pure_elem_spec` & `lemma_float_rel_dither_step_ok` 100% bit-for-bit.
#[inline]
pub fn quantize_float_rel_dither(
    dtype: Dtype,
    nodata: NodataValue,
    raw0: u64,
    k_wire: u32,
    unsigned_zero: bool,
    r64: u64,
) -> u64 {
    let raw = if !nodata.is_nodata_raw(dtype, raw0) && unsigned_zero {
        canonicalize_float_zero_raw(dtype, raw0)
    } else {
        raw0 & dtype.width_mask()
    };
    let m = mantissa_bits(dtype);
    if nodata.is_nodata_raw(dtype, raw) || k_wire < 2 || k_wire >= m {
        return raw;
    }
    let drop = m - k_wire;
    let exp_mask = (1u64 << dtype.exp_bits()) - 1;
    let exp0 = (raw >> m) & exp_mask;
    if exp0 < 2 || exp0 + 1 >= exp_mask {
        return raw;
    }
    let w = dtype.bit_width();
    let mant_mask = (1u64 << m) - 1;
    let d = r64 & ((1u64 << drop) - 1);
    let sign = raw & (1u64 << (w - 1));
    let mant0 = raw & mant_mask;
    let q_raw_loc = (mant0 + d) >> drop;
    let wire_r = if q_raw_loc >= (1u64 << k_wire) {
        if exp0 + 2 < exp_mask {
            sign | ((exp0 + 1) << m)
        } else {
            sign | (exp0 << m) | (((1u64 << k_wire) - 1) << drop)
        }
    } else {
        sign | (exp0 << m) | (q_raw_loc << drop)
    };
    if nodata.is_nodata_raw(dtype, wire_r) {
        raw
    } else {
        wire_r
    }
}

// =========================================================================
// Closed-Loop `Q8` Single-Pass N-D Tensor-Product Dither-Conditioned Codec
// (Track B: `AR(2)` + Shift-Add `EMA(1..3)` + Stage-2 Bit-Count Polish;
//  Track C: Zero-Table `PIPE` 3-Band Dither-Distance RLC + Sign Orientation;
//  Track A: Common-Scale `64`-Element Micro-Block Step Support)
// =========================================================================

const PIPE_RUN_WIDTH: u32 = 20;
const MAX_DITHER_CH_SLICES: usize = 32;

/// Fixed-capacity `Copy` reference-band descriptor (`c_len <= 32`, `refs[c - 1] = (ref_c, g)` in `Q4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DitherChannelRefs {
    pub len: u8,
    pub refs: [(u8, i8); 31],
}

impl DitherChannelRefs {
    pub fn from_pairs(pairs: &[(usize, i32)]) -> Option<Self> {
        if pairs.is_empty() || pairs.len() > 31 || pairs.iter().all(|&(_, g)| g == 0) {
            return None;
        }
        let mut refs = [(0u8, 0i8); 31];
        for (i, &(rc, g)) in pairs.iter().enumerate() {
            refs[i] = (rc as u8, g.clamp(-63, 63) as i8);
        }
        Some(Self {
            len: pairs.len() as u8,
            refs,
        })
    }

    pub fn to_pairs(self) -> Vec<(usize, i32)> {
        (0..self.len as usize)
            .map(|i| {
                let (rc, g) = self.refs[i];
                (rc as usize, g as i32)
            })
            .collect()
    }
}

/// Per-axis closed-loop dither-conditioned predictor mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DitherAxisPred {
    #[default]
    Zero,
    /// Stabilized `Q4` 2-tap `AR(2)` with `StepDownLut31B` 1-lag boundary startup.
    Ar2(Ar2Coefs),
    /// 1-register shift-add `IMA(1,1)` / steady-state Kalman exponential moving average
    /// (`m_shift in 1..=3`, smoothing window `~3..15` noisy samples with `0` multiplies).
    Ema(u8),
    /// Trailing-axis (`a == m - 1`, `2 <= c_len <= 32`) reference-band prediction `s[c] - g[c]*s[ref_c]`.
    ChannelRef(DitherChannelRefs),
}

#[derive(Clone, Copy)]
struct DcLookup<'a> {
    scalar: i64,
    slice_dcs: &'a [i64],
    slice_inner: usize,
}

impl<'a> DcLookup<'a> {
    #[inline(always)]
    fn at(self, idx: usize) -> i64 {
        if self.slice_dcs.is_empty() {
            self.scalar
        } else if self.slice_inner == 1 {
            self.slice_dcs[idx % self.slice_dcs.len()]
        } else {
            self.slice_dcs[(idx / self.slice_inner) % self.slice_dcs.len()]
        }
    }
}

/// Scale model mapping quantized indices `q[i]` to common physical `Q8` predictor units and back.
#[derive(Clone, Copy)]
enum DitherScaleModel<'a> {
    /// Uniform or per-band `Q8` grid (`y_tilde = (q << 8) - u_q8`).
    UniformQ8,
    /// Per-element float `Q4` (`1/16`-octave) step levels `q4_levels[i] in 0..=255`
    /// (`sbits(L) = base_sbits + (L << (m - 4))`, `r0 = (base_sbits >> (m - 4)) & 15`).
    FloatQ4PerElem {
        q4_levels: &'a [u8],
        r0: u8,
        fine_dc: DcLookup<'a>,
    },
    /// Per-element integer odd steps `steps[i] >= 1` (`d_vec[i]` integer dither).
    IntStepPerElem {
        dtype: Dtype,
        steps: &'a [u64],
        d_vec: &'a [i64],
        x_dc: DcLookup<'a>,
    },
}

/// Public per-element scale descriptor for chunk-global `SmoothKnot` / `PerSlice` dither-conditioned coding.
#[derive(Clone, Copy)]
pub enum DitherElemScale<'a> {
    FloatQ4 {
        q4_levels: &'a [u8],
        r0: u8,
    },
    IntStep {
        dtype: Dtype,
        steps: &'a [u64],
        d_vec: &'a [i64],
    },
}

const INV_16_PLUS_R_Q24: [i128; 16] = {
    let mut lut = [0i128; 16];
    let mut r = 0usize;
    while r < 16 {
        let den = (16 + r) as u64;
        lut[r] = (((1u64 << 28) + (den / 2)) / den) as i128;
        r += 1;
    }
    lut
};

struct DitherCondWorkspace {
    stages: Vec<i64>,
    res: Vec<i64>,
    d_bound: Vec<u8>,
    flip_neg: Vec<bool>,
    row_outer_sum: Vec<i64>,
    row_cur: Vec<i64>,
    row_sp: Vec<i64>,
}

impl DitherCondWorkspace {
    fn new(n: usize, eff_shape: &[usize]) -> Self {
        let ndim = eff_shape.len();
        let outer_m = ndim.saturating_sub(1);
        let row_len = eff_shape.last().copied().unwrap_or(1).max(1);
        Self {
            stages: vec![0i64; n * outer_m],
            res: vec![0i64; n],
            d_bound: vec![128u8; n],
            flip_neg: vec![false; n],
            row_outer_sum: vec![0i64; row_len],
            row_cur: vec![0i64; row_len],
            row_sp: vec![0i64; row_len * outer_m.max(1)],
        }
    }
}

#[inline(always)]
fn eval_q4_pair_fast(s1: i64, s2: i64, c1: i32, c2: i32) -> i64 {
    if s1.unsigned_abs() < (1u64 << 52) && s2.unsigned_abs() < (1u64 << 52) {
        ((c1 as i64) * s1 + (c2 as i64) * s2 + 8) >> 4
    } else {
        (((c1 as i128) * (s1 as i128) + (c2 as i128) * (s2 as i128) + 8) >> 4)
            .clamp(i64::MIN as i128, i64::MAX as i128) as i64
    }
}

#[inline(always)]
fn eval_q4_1lag_fast(s1: i64, a1: i32) -> i64 {
    if s1.unsigned_abs() < (1u64 << 52) {
        ((a1 as i64) * s1 + 8) >> 4
    } else {
        (((a1 as i128) * (s1 as i128) + 8) >> 4) as i64
    }
}

#[inline(always)]
fn eval_axis_q4_at(
    stage: &[i64],
    valid: &[bool],
    idx: usize,
    coord_a: usize,
    stride_a: usize,
    coefs: Ar2Coefs,
    a1: i32,
) -> i64 {
    if coord_a >= 2 && valid[idx - stride_a] && valid[idx - 2 * stride_a] {
        if coefs.c1 == 0 && coefs.c2 == 0 {
            0
        } else {
            eval_q4_pair_fast(
                stage[idx - stride_a],
                stage[idx - 2 * stride_a],
                coefs.c1,
                coefs.c2,
            )
        }
    } else if coord_a >= 1 && valid[idx - stride_a] {
        if a1 == 0 {
            0
        } else {
            eval_q4_1lag_fast(stage[idx - stride_a], a1)
        }
    } else {
        0
    }
}

#[inline]
fn int_microblock_recon_math(dtype: Dtype, qi: i64, step: u64, d: i64) -> i64 {
    if step <= 1 {
        if dtype.is_unsigned_int() {
            int_signed_to_raw(dtype, qi) as i64
        } else {
            qi
        }
    } else {
        let r = int_dither_recon(dtype, qi, step, d);
        if dtype.is_unsigned_int() {
            r as i64
        } else {
            int_raw_to_signed(dtype, r)
        }
    }
}

#[inline(always)]
fn int_microblock_predict_q(
    dtype: Dtype,
    y_hat_q8: i64,
    x_dc: i64,
    step: u64,
    d: i64,
) -> (i64, u8, bool) {
    let w = dtype.bit_width();
    if w <= 48 && step <= (1u64 << 48) {
        let x_cont_q8 = x_dc.saturating_mul(256).saturating_add(y_hat_q8);
        let (dom_lo, dom_hi) = if dtype.is_unsigned_int() {
            (0i64, dtype.width_mask() as i64)
        } else {
            let half = 1i64 << (w - 1);
            (-half, half - 1)
        };
        let x_hat = (x_cont_q8.saturating_add(128) >> 8).clamp(dom_lo, dom_hi);
        let raw_pred = if dtype.is_unsigned_int() {
            x_hat as u64
        } else {
            int_signed_to_raw(dtype, x_hat)
        };
        let q_hat = quantize_int_odd_step(dtype, raw_pred, step, d);
        if step <= 1 {
            return (q_hat, 128, false);
        }
        let center_math = int_dither_recon_wide(dtype, q_hat, step, d) as i64;
        let diff_q8 = x_cont_q8.saturating_sub(center_math.saturating_mul(256));
        let f_q8 = (diff_q8 / (step as i64)).clamp(-128, 127);
        let d_b = (128 - f_q8.abs()) as u8;
        return (q_hat, d_b, f_q8 < 0);
    }
    let x_cont_q8 = (x_dc as i128) * 256 + (y_hat_q8 as i128);
    let (dom_lo, dom_hi): (i128, i128) = if dtype.is_unsigned_int() {
        (0, dtype.width_mask() as i128)
    } else {
        let half = 1i128 << (w - 1);
        (-half, half - 1)
    };
    let x_hat = ((x_cont_q8 + 128) >> 8).clamp(dom_lo, dom_hi);
    let raw_pred = if dtype.is_unsigned_int() {
        x_hat as u64
    } else {
        int_signed_to_raw(dtype, x_hat as i64)
    };
    let q_hat = quantize_int_odd_step(dtype, raw_pred, step, d);
    if step <= 1 {
        return (q_hat, 128, false);
    }
    let center_math = int_dither_recon_wide(dtype, q_hat, step, d);
    let diff_q8 = x_cont_q8 - center_math * 256;
    let f_q8 = (diff_q8 / (step as i128)).clamp(-128, 127) as i64;
    let d_b = (128 - f_q8.abs()) as u8;
    (q_hat, d_b, f_q8 < 0)
}

#[inline]
fn eval_scale_predict_q(
    scale: DitherScaleModel<'_>,
    idx: usize,
    y_hat_q8: i64,
    u_q8_i: i64,
) -> (i64, u8, bool) {
    match scale {
        DitherScaleModel::UniformQ8 => {
            let s_q8 = y_hat_q8.saturating_add(u_q8_i);
            let q_hat = s_q8.saturating_add(128) >> 8;
            let f_q8 = (s_q8 - (q_hat << 8)).clamp(-128, 127);
            ((q_hat), (128 - f_q8.abs()) as u8, f_q8 < 0)
        }
        DitherScaleModel::FloatQ4PerElem {
            q4_levels,
            r0,
            fine_dc,
        } => {
            let u = (r0 as u32) + (q4_levels[idx] as u32);
            let k = u >> 4;
            let r = (u & 15) as usize;
            let f_dc = fine_dc.at(idx);
            let fine_q8 = (f_dc as i128) * 256 + (y_hat_q8 as i128);
            let sh = 24 + k;
            let half = 1i128 << (sh - 1);
            let inv = INV_16_PLUS_R_Q24[r];
            let y_loc = if fine_q8 >= 0 {
                (fine_q8 * inv + half) >> sh
            } else {
                -((-fine_q8 * inv + half) >> sh)
            }
            .clamp(i64::MIN as i128 / 2, i64::MAX as i128 / 2) as i64;
            let s_q8 = y_loc.saturating_add(u_q8_i);
            let q_hat = s_q8.saturating_add(128) >> 8;
            let f_q8 = (s_q8 - (q_hat << 8)).clamp(-128, 127);
            (q_hat, (128 - f_q8.abs()) as u8, f_q8 < 0)
        }
        DitherScaleModel::IntStepPerElem {
            dtype,
            steps,
            d_vec,
            x_dc,
        } => int_microblock_predict_q(dtype, y_hat_q8, x_dc.at(idx), steps[idx], d_vec[idx]),
    }
}

#[inline]
fn eval_scale_recon_y_q8(scale: DitherScaleModel<'_>, idx: usize, qi: i64, u_q8_i: i64) -> i64 {
    match scale {
        DitherScaleModel::UniformQ8 => qi.saturating_mul(256).saturating_sub(u_q8_i),
        DitherScaleModel::FloatQ4PerElem {
            q4_levels,
            r0,
            fine_dc,
        } => {
            let u = (r0 as u32) + (q4_levels[idx] as u32);
            let k = u >> 4;
            let r = (u & 15) as i128;
            let f_dc = fine_dc.at(idx);
            let loc_q8 = ((qi as i128) * 256) - (u_q8_i as i128);
            let fine_q8 = (((loc_q8 * (16 + r)) << k) >> 4) - (f_dc as i128) * 256;
            fine_q8.clamp(i64::MIN as i128 / 2, i64::MAX as i128 / 2) as i64
        }
        DitherScaleModel::IntStepPerElem {
            dtype,
            steps,
            d_vec,
            x_dc,
        } => {
            let xm = int_microblock_recon_math(dtype, qi, steps[idx], d_vec[idx]);
            xm.saturating_sub(x_dc.at(idx)).saturating_mul(256)
        }
    }
}

#[inline]
fn sanitize_dither_ar2_q4(c1: i32, c2: i32) -> Ar2Coefs {
    if (-16..=0).contains(&c2) && c1 + c2 == 16 {
        return Ar2Coefs { c1, c2 };
    }
    if c2 <= 0 && c1 + c2 > 15 {
        let cc2 = c2.clamp(-16, 0);
        return Ar2Coefs {
            c1: 16 - cc2,
            c2: cc2,
        };
    }
    sanitize_ar2(c1, c2, 4)
}

#[inline]
fn stepdown_dither_ar2_q4(coefs: Ar2Coefs) -> i32 {
    if coefs.c2 <= 0 && coefs.c1 + coefs.c2 == 16 {
        return 16;
    }
    stepdown_ar2_for_mode(coefs, 4, StartupMode::StepDownLut31B)
}

/// Fit stabilized `Q4` axis predictors `(c1[a], c2[a])` on the exact `Q8` dither-subtracted
/// trajectory `y_tilde[i]`, plus optional trailing-axis `DitherChannelRefs` candidate.
fn fit_nd_product_q4_coefs(
    y_tilde: &[i64],
    valid: &[bool],
    eff_shape: &[usize],
    wiener_mode: DitherWienerMode,
    lossy_ch_mode: LossyChannelMode,
) -> (Vec<DitherAxisPred>, Option<DitherChannelRefs>) {
    let m = eff_shape.len();
    let n = y_tilde.len();
    let mut stage = y_tilde.to_vec();
    let mut next_stage = vec![0i64; n];
    let mut out_preds = Vec::with_capacity(m);
    let mut trailing_ch_cand: Option<DitherChannelRefs> = None;
    let all_valid = valid.iter().all(|&v| v);

    let strides = compute_axis_strides(eff_shape);
    // Quantization error variance in `Q8^2` units (`256^2 / 12 = 5461.33`):
    let mut cur_noise_var = (256.0 * 256.0) / 12.0;

    for a in 0..m {
        let axis_len = eff_shape[a];
        if axis_len < 2 {
            out_preds.push(DitherAxisPred::Zero);
            continue;
        }
        if a + 1 == m
            && m >= 2
            && (2..=MAX_DITHER_CH_SLICES).contains(&axis_len)
            && matches!(
                lossy_ch_mode,
                LossyChannelMode::ResearchLossyChRef | LossyChannelMode::AdjacentOnly
            )
        {
            trailing_ch_cand = fit_dither_channel_refs(
                &stage,
                valid,
                axis_len,
                matches!(lossy_ch_mode, LossyChannelMode::AdjacentOnly),
            );
        }

        let inner = strides[a];
        let block = axis_len * inner;
        let outer = n / block;

        let mut gram = Ar2Gram::new();
        let mut g1 = Ar1Gram::new();
        if all_valid && axis_len >= 3 {
            for o in 0..outer {
                gram.push_block_all_valid(&stage, o * block, axis_len, inner, false);
            }
        } else {
            let mut fvals = vec![0i64; axis_len];
            let mut fvalid = vec![false; axis_len];
            for o in 0..outer {
                let base = o * block;
                for j in 0..inner {
                    for t in 0..axis_len {
                        let idx = base + t * inner + j;
                        fvals[t] = stage[idx];
                        fvalid[t] = valid[idx];
                    }
                    if axis_len >= 3 {
                        gram.push_fiber(&fvals, &fvalid, true);
                    } else {
                        g1.push_fiber_all_pairs(&fvals, &fvalid);
                    }
                }
            }
        }
        let raw_c = if axis_len >= 3 && gram.count() >= 2 {
            match wiener_mode {
                DitherWienerMode::DirectNoisyOls => gram.solve(4),
                DitherWienerMode::CleanOlsUnattenuated => gram.solve_debiased(4, cur_noise_var),
                DitherWienerMode::DecoderDerivedCleanQ4PlusK => {
                    let clean = gram.solve_debiased(4, cur_noise_var);
                    // Estimate integer residual scale `k` (`2^{2k}` in `Q0` = `256^2 * 2^{2k}` in `Q8`)
                    // and apply deterministic integer SNR attenuation `alpha_q8 = sig_x^2 / (sig_x^2 + sig_e^2)`:
                    let m2 = gram.mean_second_moment();
                    let sig_x2 = (m2 - cur_noise_var).max(0.0);
                    // Quantize SNR to 4-bit `k`-step integer table (emulating 0-byte decoder derivation from `k` + `(c1, c2)`):
                    let k_est = if sig_x2 <= cur_noise_var * 0.25 {
                        0u32
                    } else {
                        ((sig_x2 / cur_noise_var).log2() * 0.5).round().clamp(0.0, 12.0) as u32
                    };
                    let num = 1i32 << (2 * k_est).min(24);
                    let den = num + 1;
                    Ar2Coefs {
                        c1: ((clean.c1 * num + den / 2) / den).clamp(-31, 31),
                        c2: ((clean.c2 * num + den / 2) / den).clamp(-16, 15),
                    }
                }
            }
        } else if g1.count() >= 2 {
            Ar2Coefs {
                c1: g1.solve(4, false).clamp(-15, 15),
                c2: 0,
            }
        } else {
            Ar2Coefs::default()
        };
        let coefs = sanitize_dither_ar2_q4(raw_c.c1, raw_c.c2);
        let a1 = stepdown_dither_ar2_q4(coefs);
        out_preds.push(if coefs.c1 == 0 && coefs.c2 == 0 {
            DitherAxisPred::Zero
        } else {
            DitherAxisPred::Ar2(coefs)
        });
        let gain_amp = 1.0
            + ((coefs.c1 as f64) / 16.0).powi(2)
            + ((coefs.c2 as f64) / 16.0).powi(2);
        cur_noise_var *= gain_amp;

        if a + 1 < m {
            if all_valid {
                for o in 0..outer {
                    let base = o * block;
                    next_stage[base..base + inner].copy_from_slice(&stage[base..base + inner]);
                    if axis_len >= 2 {
                        for j in 0..inner {
                            let idx = base + inner + j;
                            let pred = eval_q4_1lag_fast(stage[base + j], a1);
                            next_stage[idx] = stage[idx].saturating_sub(pred);
                        }
                    }
                    for t in 2..axis_len {
                        let r2 = &stage[base + (t - 2) * inner..base + (t - 1) * inner];
                        let r1 = &stage[base + (t - 1) * inner..base + t * inner];
                        let r0 = &stage[base + t * inner..base + (t + 1) * inner];
                        let dst = &mut next_stage[base + t * inner..base + (t + 1) * inner];
                        for j in 0..inner {
                            dst[j] = r0[j].saturating_sub(eval_q4_pair_fast(
                                r1[j], r2[j], coefs.c1, coefs.c2,
                            ));
                        }
                    }
                }
            } else {
                for o in 0..outer {
                    let base = o * block;
                    for t in 0..axis_len {
                        for j in 0..inner {
                            let idx = base + t * inner + j;
                            if valid[idx] {
                                let pred = eval_axis_q4_at(&stage, valid, idx, t, inner, coefs, a1);
                                next_stage[idx] = stage[idx].saturating_sub(pred);
                            } else {
                                next_stage[idx] = 0;
                            }
                        }
                    }
                }
            }
            core::mem::swap(&mut stage, &mut next_stage);
        }
    }
    (out_preds, trailing_ch_cand)
}

/// Fit trailing-axis (`a == m - 1`, `2 <= c_len <= 32`) reference-band `Q4` gains on spatial innovations `stage`.
fn fit_dither_channel_refs(
    stage: &[i64],
    valid: &[bool],
    c_len: usize,
    adj_only: bool,
) -> Option<DitherChannelRefs> {
    let outer = stage.len() / c_len;
    if outer < 4 {
        return None;
    }
    let mut diag = [0.0f64; MAX_DITHER_CH_SLICES];
    let mut cross = [0.0f64; MAX_DITHER_CH_SLICES * MAX_DITHER_CH_SLICES];
    let mut pair_cnt = [0u64; MAX_DITHER_CH_SLICES * MAX_DITHER_CH_SLICES];
    let mut diag_pair = [0.0f64; MAX_DITHER_CH_SLICES * MAX_DITHER_CH_SLICES];

    let all_valid = valid.iter().all(|&v| v);
    if all_valid {
        for o in 0..outer {
            let row = &stage[o * c_len..(o + 1) * c_len];
            let mut vf = [0.0f64; MAX_DITHER_CH_SLICES];
            for c in 0..c_len {
                let x = row[c] as f64;
                vf[c] = x;
                diag[c] += x * x;
            }
            for r in 0..c_len {
                let xr = vf[r];
                let r_off = r * MAX_DITHER_CH_SLICES;
                for c in (r + 1)..c_len {
                    cross[r_off + c] += xr * vf[c];
                }
            }
        }
        let mut pairs = Vec::with_capacity(c_len - 1);
        for c in 1..c_len {
            let eval_pair = |r: usize| -> (i32, f64) {
                let xx = diag[r];
                let yy = diag[c];
                let xy = cross[r * MAX_DITHER_CH_SLICES + c];
                if !(xx > 0.0) || !xx.is_finite() {
                    return (0, 0.0);
                }
                let ratio = (xy / xx) * 16.0;
                let g = if !ratio.is_finite() {
                    0
                } else {
                    ratio.round().clamp(-63.0, 63.0) as i32
                };
                let r2 = if yy > 0.0 && yy.is_finite() {
                    ((xy * xy) / (xx * yy)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (g, r2)
            };
            let (mut best_g, mut best_r2) = eval_pair(c - 1);
            let mut best_rc = c - 1;
            if !adj_only {
                for r in 0..(c - 1) {
                    let (gr, r2r) = eval_pair(r);
                    if gr != 0 && r2r > best_r2 + 0.03 {
                        best_rc = r;
                        best_g = gr;
                        best_r2 = r2r;
                    }
                }
            }
            if best_r2 < 0.04 {
                best_g = 0;
                best_rc = c - 1;
            }
            pairs.push((best_rc, best_g));
        }
        return DitherChannelRefs::from_pairs(&pairs);
    }

    for o in 0..outer {
        let base = o * c_len;
        for r in 0..c_len {
            if !valid[base + r] {
                continue;
            }
            let xr = stage[base + r] as f64;
            let r_off = r * MAX_DITHER_CH_SLICES;
            for c in (r + 1)..c_len {
                if valid[base + c] {
                    let xc = stage[base + c] as f64;
                    diag_pair[r_off + c] += xr * xr;
                    diag[c] += xc * xc;
                    cross[r_off + c] += xr * xc;
                    pair_cnt[r_off + c] += 1;
                }
            }
        }
    }
    let mut pairs = Vec::with_capacity(c_len - 1);
    for c in 1..c_len {
        let eval_pair = |r: usize| -> (i32, f64) {
            let idx = r * MAX_DITHER_CH_SLICES + c;
            let xx = diag_pair[idx];
            let xy = cross[idx];
            if pair_cnt[idx] < 4 || !(xx > 0.0) || !xx.is_finite() {
                return (0, 0.0);
            }
            let ratio = (xy / xx) * 16.0;
            let g = if !ratio.is_finite() {
                0
            } else {
                ratio.round().clamp(-63.0, 63.0) as i32
            };
            let yy = diag[c].max(1.0);
            let r2 = ((xy * xy) / (xx * yy)).clamp(0.0, 1.0);
            (g, r2)
        };
        let (mut best_g, mut best_r2) = eval_pair(c - 1);
        let mut best_rc = c - 1;
        if !adj_only {
            for r in 0..(c - 1) {
                let (gr, r2r) = eval_pair(r);
                if gr != 0 && r2r > best_r2 + 0.03 {
                    best_rc = r;
                    best_g = gr;
                    best_r2 = r2r;
                }
            }
        }
        if best_r2 < 0.04 {
            best_g = 0;
            best_rc = c - 1;
        }
        pairs.push((best_rc, best_g));
    }
    DitherChannelRefs::from_pairs(&pairs)
}

/// Forward closed-loop `Q8` single-pass N-D product residual computation into reusable `ws`.
fn forward_dither_cond_ws(
    q_vals: &[i64],
    u_q8: &[i64],
    valid: &[bool],
    eff_shape: &[usize],
    preds: &[DitherAxisPred],
    scale: DitherScaleModel<'_>,
    all_valid: bool,
    ws: &mut DitherCondWorkspace,
) {
    let n = q_vals.len();
    let m = eff_shape.len();
    if m == 0 || n == 0 {
        ws.res.copy_from_slice(q_vals);
        return;
    }

    let strides = compute_axis_strides(eff_shape);
    let mut a1s = [0i32; 16];
    for (a, &pr) in preds.iter().enumerate() {
        if let DitherAxisPred::Ar2(c) = pr {
            a1s[a] = stepdown_dither_ar2_q4(c);
        }
    }

    // Row-batched outer stages + register-resident inner loop (all `scale` models; per-row fast path when `!all_valid`):
    let row_len = eff_shape[m - 1];
    let outer_rows = n / row_len;
    let outer_m = m - 1;
    let last_pred = preds[m - 1];
    let last_a1 = a1s[m - 1];
    let is_uniform = matches!(scale, DitherScaleModel::UniformQ8);
    let mut outer_coord = [0usize; 16];

    for r_idx in 0..outer_rows {
        let row_base = r_idx * row_len;
        let mut row_fast = all_valid;
        if !row_fast && valid[row_base] && valid[row_base..row_base + row_len].iter().all(|&v| v) {
            let mut lags_ok = true;
            for a in 0..outer_m {
                let ca = outer_coord[a];
                if eff_shape[a] < 2 || ca == 0 || preds[a] == DitherAxisPred::Zero {
                    continue;
                }
                let st_a = strides[a];
                if !valid[row_base - st_a..row_base - st_a + row_len].iter().all(|&v| v) {
                    lags_ok = false;
                    break;
                }
                if ca >= 2
                    && matches!(preds[a], DitherAxisPred::Ar2(_))
                    && !valid[row_base - 2 * st_a..row_base - 2 * st_a + row_len]
                        .iter()
                        .all(|&v| v)
                {
                    lags_ok = false;
                    break;
                }
            }
            row_fast = lags_ok;
        }

        if row_fast {
            ws.row_outer_sum[..row_len].fill(0);

            for a in 0..outer_m {
                let ca = outer_coord[a];
                let sp_a = &mut ws.row_sp[a * row_len..(a + 1) * row_len];
                if eff_shape[a] < 2 || ca == 0 || preds[a] == DitherAxisPred::Zero {
                    sp_a.fill(0);
                    continue;
                }
                let a_off = a * n;
                let st_a = strides[a];
                match preds[a] {
                    DitherAxisPred::Zero | DitherAxisPred::ChannelRef(_) => sp_a.fill(0),
                    DitherAxisPred::Ema(_) => {
                        let prev =
                            &ws.stages[a_off + row_base - st_a..a_off + row_base - st_a + row_len];
                        for c in 0..row_len {
                            let p = prev[c];
                            sp_a[c] = p;
                            ws.row_outer_sum[c] = ws.row_outer_sum[c].saturating_add(p);
                        }
                    }
                    DitherAxisPred::Ar2(coefs) => {
                        if ca == 1 {
                            let a1 = a1s[a];
                            if a1 == 0 {
                                sp_a.fill(0);
                            } else {
                                let s1 = &ws.stages
                                    [a_off + row_base - st_a..a_off + row_base - st_a + row_len];
                                for c in 0..row_len {
                                    let p = eval_q4_1lag_fast(s1[c], a1);
                                    sp_a[c] = p;
                                    ws.row_outer_sum[c] = ws.row_outer_sum[c].saturating_add(p);
                                }
                            }
                        } else if coefs.c1 == 0 && coefs.c2 == 0 {
                            sp_a.fill(0);
                        } else {
                            let s1 = &ws.stages
                                [a_off + row_base - st_a..a_off + row_base - st_a + row_len];
                            let s2 = &ws.stages[a_off + row_base - 2 * st_a
                                ..a_off + row_base - 2 * st_a + row_len];
                            for c in 0..row_len {
                                let p = eval_q4_pair_fast(s1[c], s2[c], coefs.c1, coefs.c2);
                                sp_a[c] = p;
                                ws.row_outer_sum[c] = ws.row_outer_sum[c].saturating_add(p);
                            }
                        }
                    }
                }
            }

            let mut last_s1 = 0i64;
            let mut last_s2 = 0i64;
            let mut pix_innov = [0i64; MAX_DITHER_CH_SLICES];
            if is_uniform {
                for c in 0..row_len {
                    let idx = row_base + c;
                    let out_s = ws.row_outer_sum[c];
                    let p_last = if row_len < 2 {
                        0
                    } else {
                        match last_pred {
                            DitherAxisPred::Zero => 0,
                            DitherAxisPred::Ema(_) => if c >= 1 { last_s1 } else { 0 },
                            DitherAxisPred::ChannelRef(cr) => {
                                if c >= 1 && c <= MAX_DITHER_CH_SLICES {
                                    let (rc, g) = cr.refs[c - 1];
                                    if g != 0 {
                                        eval_q4_1lag_fast(pix_innov[rc as usize], g as i32)
                                    } else {
                                        0
                                    }
                                } else {
                                    0
                                }
                            }
                            DitherAxisPred::Ar2(lc) => {
                                if c >= 2 {
                                    eval_q4_pair_fast(last_s1, last_s2, lc.c1, lc.c2)
                                } else if c == 1 {
                                    eval_q4_1lag_fast(last_s1, last_a1)
                                } else {
                                    0
                                }
                            }
                        }
                    };
                    let s_q8 = out_s.saturating_add(p_last).saturating_add(u_q8[idx]);
                    let q_hat = s_q8.saturating_add(128) >> 8;
                    let f_q8 = (s_q8 - (q_hat << 8)).clamp(-128, 127);
                    let qi = q_vals[idx];
                    ws.res[idx] = qi.wrapping_sub(q_hat);
                    ws.d_bound[idx] = (128 - f_q8.abs()) as u8;
                    ws.flip_neg[idx] = f_q8 < 0;

                    let cur0 = (qi << 8).saturating_sub(u_q8[idx]);
                    ws.row_cur[c] = cur0;
                    let cur_last = cur0.saturating_sub(out_s);
                    if c < MAX_DITHER_CH_SLICES {
                        pix_innov[c] = cur_last;
                    }
                    let next_s1 = match last_pred {
                        DitherAxisPred::Ema(m_sh) if c >= 1 => {
                            let round_half = 1i64 << (m_sh - 1);
                            last_s1.saturating_add(
                                cur_last.saturating_sub(last_s1).saturating_add(round_half) >> m_sh,
                            )
                        }
                        _ => cur_last,
                    };
                    last_s2 = last_s1;
                    last_s1 = next_s1;
                }
            } else {
                for c in 0..row_len {
                    let idx = row_base + c;
                    let out_s = ws.row_outer_sum[c];
                    let p_last = if row_len < 2 {
                        0
                    } else {
                        match last_pred {
                            DitherAxisPred::Zero => 0,
                            DitherAxisPred::Ema(_) => if c >= 1 { last_s1 } else { 0 },
                            DitherAxisPred::ChannelRef(cr) => {
                                if c >= 1 && c <= MAX_DITHER_CH_SLICES {
                                    let (rc, g) = cr.refs[c - 1];
                                    if g != 0 {
                                        eval_q4_1lag_fast(pix_innov[rc as usize], g as i32)
                                    } else {
                                        0
                                    }
                                } else {
                                    0
                                }
                            }
                            DitherAxisPred::Ar2(lc) => {
                                if c >= 2 {
                                    eval_q4_pair_fast(last_s1, last_s2, lc.c1, lc.c2)
                                } else if c == 1 {
                                    eval_q4_1lag_fast(last_s1, last_a1)
                                } else {
                                    0
                                }
                            }
                        }
                    };
                    let y_hat_q8 = out_s.saturating_add(p_last);
                    let (q_hat, d_b, fn_b) = eval_scale_predict_q(scale, idx, y_hat_q8, u_q8[idx]);
                    let qi = q_vals[idx];
                    ws.res[idx] = qi.wrapping_sub(q_hat);
                    ws.d_bound[idx] = d_b;
                    ws.flip_neg[idx] = fn_b;

                    let cur0 = eval_scale_recon_y_q8(scale, idx, qi, u_q8[idx]);
                    ws.row_cur[c] = cur0;
                    let cur_last = cur0.saturating_sub(out_s);
                    if c < MAX_DITHER_CH_SLICES {
                        pix_innov[c] = cur_last;
                    }
                    let next_s1 = match last_pred {
                        DitherAxisPred::Ema(m_sh) if c >= 1 => {
                            let round_half = 1i64 << (m_sh - 1);
                            last_s1.saturating_add(
                                cur_last.saturating_sub(last_s1).saturating_add(round_half) >> m_sh,
                            )
                        }
                        _ => cur_last,
                    };
                    last_s2 = last_s1;
                    last_s1 = next_s1;
                }
            }

            for a in 0..outer_m {
                let a_off = a * n + row_base;
                let sp_a = &ws.row_sp[a * row_len..(a + 1) * row_len];
                match preds[a] {
                    DitherAxisPred::Ema(m_sh) if outer_coord[a] >= 1 => {
                        let round_half = 1i64 << (m_sh - 1);
                        let dst = &mut ws.stages[a_off..a_off + row_len];
                        for c in 0..row_len {
                            let prev_s = sp_a[c];
                            dst[c] = prev_s.saturating_add(
                                ws.row_cur[c].saturating_sub(prev_s).saturating_add(round_half)
                                    >> m_sh,
                            );
                        }
                    }
                    _ => {
                        ws.stages[a_off..a_off + row_len].copy_from_slice(&ws.row_cur[..row_len]);
                    }
                }
                if a + 1 < outer_m {
                    for c in 0..row_len {
                        ws.row_cur[c] = ws.row_cur[c].saturating_sub(sp_a[c]);
                    }
                }
            }
        } else {
            let mut last_s1 = 0i64;
            let mut last_s2 = 0i64;
            let mut last_v1 = false;
            let mut last_v2 = false;
            let mut pix_innov = [0i64; MAX_DITHER_CH_SLICES];
            let mut pix_valid = [false; MAX_DITHER_CH_SLICES];
            for c in 0..row_len {
                let idx = row_base + c;
                if valid[idx] {
                    let mut out_s = 0i64;
                    let mut stage_preds = [0i64; 16];
                    for a in 0..outer_m {
                        let p_a = if eff_shape[a] < 2 {
                            0
                        } else {
                            let a_off = a * n;
                            match preds[a] {
                                DitherAxisPred::Zero | DitherAxisPred::ChannelRef(_) => 0,
                                DitherAxisPred::Ar2(coef) => eval_axis_q4_at(
                                    &ws.stages[a_off..a_off + n],
                                    valid,
                                    idx,
                                    outer_coord[a],
                                    strides[a],
                                    coef,
                                    a1s[a],
                                ),
                                DitherAxisPred::Ema(_) => {
                                    if outer_coord[a] >= 1 && valid[idx - strides[a]] {
                                        ws.stages[a_off + idx - strides[a]]
                                    } else {
                                        0
                                    }
                                }
                            }
                        };
                        stage_preds[a] = p_a;
                        out_s = out_s.saturating_add(p_a);
                    }
                    let p_last = if row_len < 2 {
                        0
                    } else {
                        match last_pred {
                            DitherAxisPred::Zero => 0,
                            DitherAxisPred::Ema(_) => if last_v1 { last_s1 } else { 0 },
                            DitherAxisPred::ChannelRef(cr) => {
                                if c >= 1 && c <= MAX_DITHER_CH_SLICES {
                                    let (rc, g) = cr.refs[c - 1];
                                    if pix_valid[rc as usize] && g != 0 {
                                        eval_q4_1lag_fast(pix_innov[rc as usize], g as i32)
                                    } else {
                                        0
                                    }
                                } else {
                                    0
                                }
                            }
                            DitherAxisPred::Ar2(lc) => {
                                if last_v1 && last_v2 {
                                    eval_q4_pair_fast(last_s1, last_s2, lc.c1, lc.c2)
                                } else if last_v1 {
                                    eval_q4_1lag_fast(last_s1, last_a1)
                                } else {
                                    0
                                }
                            }
                        }
                    };
                    let y_hat_q8 = out_s.saturating_add(p_last);
                    let (q_hat, d_b, fn_b) = eval_scale_predict_q(scale, idx, y_hat_q8, u_q8[idx]);
                    ws.res[idx] = q_vals[idx].wrapping_sub(q_hat);
                    ws.d_bound[idx] = d_b;
                    ws.flip_neg[idx] = fn_b;

                    let mut cur_r = eval_scale_recon_y_q8(scale, idx, q_vals[idx], u_q8[idx]);
                    for a in 0..outer_m {
                        let a_off = a * n;
                        ws.stages[a_off + idx] = match preds[a] {
                            DitherAxisPred::Ema(m_sh)
                                if outer_coord[a] >= 1 && valid[idx - strides[a]] =>
                            {
                                let prev_s = stage_preds[a];
                                let round_half = 1i64 << (m_sh - 1);
                                prev_s.saturating_add(
                                    cur_r.saturating_sub(prev_s).saturating_add(round_half) >> m_sh,
                                )
                            }
                            _ => cur_r,
                        };
                        cur_r = cur_r.saturating_sub(stage_preds[a]);
                    }
                    if c < MAX_DITHER_CH_SLICES {
                        pix_innov[c] = cur_r;
                        pix_valid[c] = true;
                    }
                    let next_s1 = match last_pred {
                        DitherAxisPred::Ema(m_sh) if last_v1 => {
                            let round_half = 1i64 << (m_sh - 1);
                            last_s1.saturating_add(
                                cur_r.saturating_sub(last_s1).saturating_add(round_half) >> m_sh,
                            )
                        }
                        _ => cur_r,
                    };
                    last_s2 = last_s1;
                    last_s1 = next_s1;
                    last_v2 = last_v1;
                    last_v1 = true;
                } else {
                    ws.res[idx] = 0;
                    ws.d_bound[idx] = 128;
                    ws.flip_neg[idx] = false;
                    for a in 0..outer_m {
                        ws.stages[a * n + idx] = 0;
                    }
                    last_s2 = last_s1;
                    last_s1 = 0;
                    last_v2 = last_v1;
                    last_v1 = false;
                }
            }
        }

        for a in (0..outer_m).rev() {
            outer_coord[a] += 1;
            if outer_coord[a] < eff_shape[a] {
                break;
            }
            outer_coord[a] = 0;
        }
    }
}

/// Public exact integer inverse of `forward_dither_cond_ws` for `AR(2)` coefficients (`UniformQ8`).
pub fn inverse_dither_cond_residuals(
    residuals: &[i64],
    u_q8: &[i64],
    valid: &[bool],
    eff_shape: &[usize],
    coefs: &[Ar2Coefs],
) -> Vec<i64> {
    let preds: Vec<DitherAxisPred> = coefs
        .iter()
        .map(|&c| {
            if c.c1 == 0 && c.c2 == 0 {
                DitherAxisPred::Zero
            } else {
                DitherAxisPred::Ar2(c)
            }
        })
        .collect();
    inverse_dither_cond_with_preds(
        u_q8,
        valid,
        eff_shape,
        &preds,
        DitherScaleModel::UniformQ8,
        |idx, _, _| Ok(residuals[idx]),
    )
    .unwrap_or_default()
}

fn inverse_dither_cond_with_preds(
    u_q8: &[i64],
    valid: &[bool],
    eff_shape: &[usize],
    preds: &[DitherAxisPred],
    scale: DitherScaleModel<'_>,
    mut next_residual: impl FnMut(usize, u8, bool) -> Result<i64, LpcodecError>,
) -> Result<Vec<i64>, LpcodecError> {
    let n = u_q8.len();
    let m = eff_shape.len();
    if m == 0 || n == 0 {
        let mut out = vec![0i64; n];
        for (idx, v) in out.iter_mut().enumerate() {
            if valid[idx] {
                *v = next_residual(idx, 128, false)?;
            }
        }
        return Ok(out);
    }

    let strides = compute_axis_strides(eff_shape);
    let mut a1s = [0i32; 16];
    for (a, &pr) in preds.iter().enumerate() {
        if let DitherAxisPred::Ar2(c) = pr {
            a1s[a] = stepdown_dither_ar2_q4(c);
        }
    }
    let mut q_vals = vec![0i64; n];

    // Fast unit-stride row-batched outer stages + register-resident inner loop on `all_valid` (all `scale` models):
    if valid.iter().all(|&v| v) {
        let row_len = eff_shape[m - 1];
        let outer_rows = n / row_len;
        let outer_m = m - 1;
        let last_pred = preds[m - 1];
        let last_a1 = a1s[m - 1];
        let is_uniform = matches!(scale, DitherScaleModel::UniformQ8);
        let mut stages = vec![0i64; n * outer_m];
        let mut row_outer_sum = vec![0i64; row_len];
        let mut row_cur = vec![0i64; row_len];
        let mut row_sp = vec![0i64; row_len * outer_m.max(1)];
        let mut outer_coord = [0usize; 16];

        for r_idx in 0..outer_rows {
            let row_base = r_idx * row_len;
            row_outer_sum.fill(0);

            for a in 0..outer_m {
                let ca = outer_coord[a];
                let sp_a = &mut row_sp[a * row_len..(a + 1) * row_len];
                if eff_shape[a] < 2 || ca == 0 || preds[a] == DitherAxisPred::Zero {
                    sp_a.fill(0);
                    continue;
                }
                let a_off = a * n;
                let st_a = strides[a];
                match preds[a] {
                    DitherAxisPred::Zero | DitherAxisPred::ChannelRef(_) => sp_a.fill(0),
                    DitherAxisPred::Ema(_) => {
                        let prev =
                            &stages[a_off + row_base - st_a..a_off + row_base - st_a + row_len];
                        for c in 0..row_len {
                            let p = prev[c];
                            sp_a[c] = p;
                            row_outer_sum[c] = row_outer_sum[c].saturating_add(p);
                        }
                    }
                    DitherAxisPred::Ar2(coefs) => {
                        if ca == 1 {
                            let a1 = a1s[a];
                            if a1 == 0 {
                                sp_a.fill(0);
                            } else {
                                let s1 = &stages
                                    [a_off + row_base - st_a..a_off + row_base - st_a + row_len];
                                for c in 0..row_len {
                                    let p = eval_q4_1lag_fast(s1[c], a1);
                                    sp_a[c] = p;
                                    row_outer_sum[c] = row_outer_sum[c].saturating_add(p);
                                }
                            }
                        } else if coefs.c1 == 0 && coefs.c2 == 0 {
                            sp_a.fill(0);
                        } else {
                            let s1 = &stages
                                [a_off + row_base - st_a..a_off + row_base - st_a + row_len];
                            let s2 = &stages[a_off + row_base - 2 * st_a
                                ..a_off + row_base - 2 * st_a + row_len];
                            for c in 0..row_len {
                                let p = eval_q4_pair_fast(s1[c], s2[c], coefs.c1, coefs.c2);
                                sp_a[c] = p;
                                row_outer_sum[c] = row_outer_sum[c].saturating_add(p);
                            }
                        }
                    }
                }
            }

            let mut last_s1 = 0i64;
            let mut last_s2 = 0i64;
            let mut pix_innov = [0i64; MAX_DITHER_CH_SLICES];
            for c in 0..row_len {
                let idx = row_base + c;
                let out_s = row_outer_sum[c];
                let p_last = if row_len < 2 {
                    0
                } else {
                    match last_pred {
                        DitherAxisPred::Zero => 0,
                        DitherAxisPred::Ema(_) => if c >= 1 { last_s1 } else { 0 },
                        DitherAxisPred::ChannelRef(cr) => {
                            if c >= 1 && c <= MAX_DITHER_CH_SLICES {
                                let (rc, g) = cr.refs[c - 1];
                                if g != 0 {
                                    eval_q4_1lag_fast(pix_innov[rc as usize], g as i32)
                                } else {
                                    0
                                }
                            } else {
                                0
                            }
                        }
                        DitherAxisPred::Ar2(lc) => {
                            if c >= 2 {
                                eval_q4_pair_fast(last_s1, last_s2, lc.c1, lc.c2)
                            } else if c == 1 {
                                eval_q4_1lag_fast(last_s1, last_a1)
                            } else {
                                0
                            }
                        }
                    }
                };
                let (qi, cur0) = if is_uniform {
                    let s_q8 = out_s.saturating_add(p_last).saturating_add(u_q8[idx]);
                    let q_hat = s_q8.saturating_add(128) >> 8;
                    let f_q8 = (s_q8 - (q_hat << 8)).clamp(-128, 127);
                    let r_i = next_residual(idx, (128 - f_q8.abs()) as u8, f_q8 < 0)?;
                    let qi = q_hat.wrapping_add(r_i);
                    (qi, qi.saturating_mul(256).saturating_sub(u_q8[idx]))
                } else {
                    let y_hat_q8 = out_s.saturating_add(p_last);
                    let (q_hat, d_b, fn_b) = eval_scale_predict_q(scale, idx, y_hat_q8, u_q8[idx]);
                    let r_i = next_residual(idx, d_b, fn_b)?;
                    let qi = q_hat.wrapping_add(r_i);
                    (qi, eval_scale_recon_y_q8(scale, idx, qi, u_q8[idx]))
                };
                q_vals[idx] = qi;
                row_cur[c] = cur0;
                let cur_last = cur0.saturating_sub(out_s);
                if c < MAX_DITHER_CH_SLICES {
                    pix_innov[c] = cur_last;
                }
                let next_s1 = match last_pred {
                    DitherAxisPred::Ema(m_sh) if c >= 1 => {
                        let round_half = 1i64 << (m_sh - 1);
                        last_s1.saturating_add(
                            cur_last.saturating_sub(last_s1).saturating_add(round_half) >> m_sh,
                        )
                    }
                    _ => cur_last,
                };
                last_s2 = last_s1;
                last_s1 = next_s1;
            }

            for a in 0..outer_m {
                let a_off = a * n + row_base;
                let sp_a = &row_sp[a * row_len..(a + 1) * row_len];
                match preds[a] {
                    DitherAxisPred::Ema(m_sh) if outer_coord[a] >= 1 => {
                        let round_half = 1i64 << (m_sh - 1);
                        let dst = &mut stages[a_off..a_off + row_len];
                        for c in 0..row_len {
                            let prev_s = sp_a[c];
                            dst[c] = prev_s.saturating_add(
                                row_cur[c].saturating_sub(prev_s).saturating_add(round_half)
                                    >> m_sh,
                            );
                        }
                    }
                    _ => {
                        stages[a_off..a_off + row_len].copy_from_slice(&row_cur[..row_len]);
                    }
                }
                if a + 1 < outer_m {
                    for c in 0..row_len {
                        row_cur[c] = row_cur[c].saturating_sub(sp_a[c]);
                    }
                }
            }

            for a in (0..outer_m).rev() {
                outer_coord[a] += 1;
                if outer_coord[a] < eff_shape[a] {
                    break;
                }
                outer_coord[a] = 0;
            }
        }
        return Ok(q_vals);
    }

    let mut stages = vec![0i64; n * m];

    let mut coord = [0usize; 16];

    for idx in 0..n {
        if valid[idx] {
            let mut y_hat_q8 = 0i64;
            let mut stage_preds = [0i64; 16];
            for a in 0..m {
                let a_off = a * n;
                let p_a = if eff_shape[a] < 2 {
                    0
                } else {
                    match preds[a] {
                        DitherAxisPred::Zero => 0,
                        DitherAxisPred::Ar2(c) => eval_axis_q4_at(
                            &stages[a_off..a_off + n],
                            valid,
                            idx,
                            coord[a],
                            strides[a],
                            c,
                            a1s[a],
                        ),
                        DitherAxisPred::Ema(_) => {
                            if coord[a] >= 1 && valid[idx - strides[a]] {
                                stages[a_off + idx - strides[a]]
                            } else {
                                0
                            }
                        }
                        DitherAxisPred::ChannelRef(cr) => {
                            let c_pos = coord[a];
                            if a + 1 == m && c_pos >= 1 && c_pos <= MAX_DITHER_CH_SLICES {
                                let (rc, g) = cr.refs[c_pos - 1];
                                let ref_idx = idx - c_pos + (rc as usize);
                                if valid[ref_idx] && g != 0 {
                                    eval_q4_1lag_fast(stages[a_off + ref_idx], g as i32)
                                } else {
                                    0
                                }
                            } else {
                                0
                            }
                        }
                    }
                };
                stage_preds[a] = p_a;
                y_hat_q8 = y_hat_q8.saturating_add(p_a);
            }
            let (q_hat, d_b, fn_b) = eval_scale_predict_q(scale, idx, y_hat_q8, u_q8[idx]);
            let r_i = next_residual(idx, d_b, fn_b)?;
            let qi = q_hat.wrapping_add(r_i);
            q_vals[idx] = qi;

            let mut cur_r = eval_scale_recon_y_q8(scale, idx, qi, u_q8[idx]);
            for a in 0..m {
                let a_off = a * n;
                stages[a_off + idx] = match preds[a] {
                    DitherAxisPred::Ema(m_sh) if coord[a] >= 1 && valid[idx - strides[a]] => {
                        let prev_s = stage_preds[a];
                        let round_half = 1i64 << (m_sh - 1);
                        prev_s.saturating_add(
                            cur_r.saturating_sub(prev_s).saturating_add(round_half) >> m_sh,
                        )
                    }
                    _ => cur_r,
                };
                if a + 1 < m {
                    cur_r = cur_r.saturating_sub(stage_preds[a]);
                }
            }
        }
        for a in (0..m).rev() {
            coord[a] += 1;
            if coord[a] < eff_shape[a] {
                break;
            }
            coord[a] = 0;
        }
    }
    Ok(q_vals)
}

fn compute_axis_strides(shape: &[usize]) -> Vec<usize> {
    let m = shape.len();
    let mut strides = vec![1usize; m];
    for a in (0..m.saturating_sub(1)).rev() {
        strides[a] = strides[a + 1] * shape[a + 1];
    }
    strides
}

#[inline]
fn pipe_band_index(d_bound: u8) -> usize {
    if d_bound <= 8 {
        0
    } else if d_bound <= 32 {
        1
    } else {
        2
    }
}

#[inline]
fn dither_ar2_c1_width(c2: i32) -> u32 {
    (33 - ((15 - c2) as u32).leading_zeros()).clamp(2, 6)
}

#[inline]
fn dither_ar2_q4_bit_cost(c: Ar2Coefs) -> u64 {
    let dc2 = signed_bit_depth(c.c2 as i64).min(5);
    let b2 = crate::subexp::signed_subexp_len(dc2, 3, 5) as u64;
    if c.c2 == 15 || c.c2 == -16 {
        b2
    } else {
        let w1 = dither_ar2_c1_width(c.c2);
        let k1 = (w1 - 1).min(4);
        let d1 = signed_bit_depth((c.c1 - 1) as i64).min(w1);
        b2 + (crate::subexp::signed_subexp_len(d1, k1, w1) as u64)
    }
}

#[inline]
fn write_dither_ar2_q4(writer: &mut BitWriter, c: Ar2Coefs) {
    write_signed_subexp(writer, c.c2 as i64, 3, 5);
    if c.c2 == 15 {
        debug_assert_eq!(c.c1, 0);
    } else if c.c2 == -16 {
        debug_assert_eq!(c.c1, 32);
    } else {
        let w1 = dither_ar2_c1_width(c.c2);
        let k1 = (w1 - 1).min(4);
        write_signed_subexp(writer, (c.c1 - 1) as i64, k1, w1);
    }
}

#[inline]
fn read_dither_ar2_q4(reader: &mut BitReader<'_>) -> Result<Ar2Coefs, LpcodecError> {
    let c2 = read_signed_subexp(reader, 3, 5)? as i32;
    let c1 = if c2 == 15 {
        0
    } else if c2 == -16 {
        32
    } else {
        let w1 = dither_ar2_c1_width(c2);
        let k1 = (w1 - 1).min(4);
        (read_signed_subexp(reader, k1, w1)? as i32) + 1
    };
    let s = sanitize_dither_ar2_q4(c1, c2);
    if s.c1 != c1 || s.c2 != c2 {
        return Err(LpcodecError::InvalidHeader(
            "unstable dither-conditioned Q4 coefs",
        ));
    }
    Ok(s)
}

#[inline]
fn can_dither_perslice_dc(eff_shape: &[usize], n: usize) -> bool {
    eff_shape.len() >= 2
        && eff_shape
            .iter()
            .any(|&l| (2..=256).contains(&l) && n / l >= 32)
}

#[inline]
fn can_dither_perslice_rmode(eff_shape: &[usize], n: usize) -> bool {
    eff_shape.len() >= 2
        && eff_shape
            .iter()
            .any(|&l| (2..=256).contains(&l) && n / l >= 16)
}

#[inline]
fn write_dither_scalar_dc(writer: &mut BitWriter, v: i64) {
    if v == 0 {
        writer.write_bit(false);
    } else {
        writer.write_bit(true);
        let sv = if v > 0 { v - 1 } else { v };
        write_signed_subexp(writer, sv, 4, 64);
    }
}

#[inline]
fn read_dither_scalar_dc(reader: &mut BitReader<'_>) -> Result<i64, LpcodecError> {
    if !reader.read_bit()? {
        Ok(0)
    } else {
        let sv = read_signed_subexp(reader, 4, 64)?;
        if sv >= 0 {
            sv.checked_add(1)
                .ok_or(LpcodecError::InvalidHeader("scalar_dc overflow"))
        } else {
            Ok(sv)
        }
    }
}

#[inline]
fn write_dither_eff_w(writer: &mut BitWriter, eff_w: u32) {
    write_unsigned_subexp(writer, (eff_w - 2) as u64, 2, 6);
}

#[inline]
fn read_dither_eff_w(reader: &mut BitReader<'_>) -> Result<u32, LpcodecError> {
    let ew = (read_unsigned_subexp(reader, 2, 6)? as u32) + 2;
    if ew > 64 {
        return Err(LpcodecError::InvalidHeader("invalid dither residual width"));
    }
    Ok(ew)
}

#[inline]
fn pipe_len_k_for_n(n: usize) -> u32 {
    (usize::BITS - 1 - n.max(1).leading_zeros())
        .saturating_sub(2)
        .clamp(3, 12)
}

#[inline]
fn write_pipe_band_len(writer: &mut BitWriter, bit_len: usize, k_len: u32) {
    if bit_len == 0 {
        writer.write_bit(false);
    } else {
        writer.write_bit(true);
        write_unsigned_subexp(writer, (bit_len - 1) as u64, k_len, 28);
    }
}

#[inline]
fn read_pipe_band_len(reader: &mut BitReader<'_>, k_len: u32) -> Result<usize, LpcodecError> {
    if !reader.read_bit()? {
        Ok(0)
    } else {
        let m1 = read_unsigned_subexp(reader, k_len, 28)? as usize;
        m1.checked_add(1)
            .ok_or(LpcodecError::InvalidHeader("PIPE band bit_len overflow"))
    }
}

/// Encode one `PIPE` distance-band sequence of boundary-oriented residuals (`+1` dominant).
/// Returns an empty `BitWriter` (`0` bits!) when all residuals in this band are zero.
fn encode_pipe_band_stream(vals: &[i64], orig_vals: &[i64], eff_w: u32, k_hdr: u32) -> BitWriter {
    if vals.is_empty() || vals.iter().all(|&v| v == 0) {
        return BitWriter::new();
    }

    // Candidate A: Run-length sparse (`is_rlc = true`):
    // `num_nz - 1` (`Subexp(3, 24)`) + `k_run` (`5` bits) + `all_plus_one` (`1` bit) + runs & nonzeros.
    let mut runs_and_nz: Vec<(u64, i64)> = Vec::new();
    let mut cur_run = 0u64;
    let mut all_plus_one = true;
    let max_run = (1u64 << PIPE_RUN_WIDTH) - 1;
    let mut rlc_valid = true;
    for &v in vals {
        if v == 0 {
            cur_run += 1;
        } else {
            if cur_run > max_run {
                rlc_valid = false;
                break;
            }
            if v != 1 {
                all_plus_one = false;
            }
            runs_and_nz.push((cur_run, v));
            cur_run = 0;
        }
    }

    let mut best_w: Option<BitWriter> = None;
    if rlc_valid && !runs_and_nz.is_empty() {
        let mut rcnt = [0u64; (PIPE_RUN_WIDTH as usize) + 1];
        let mut mcnt = [0u64; 65];
        for &(rn, v) in &runs_and_nz {
            rcnt[unsigned_bit_depth(rn).min(PIPE_RUN_WIDTH) as usize] += 1;
            if !all_plus_one {
                let ev = if v > 0 { v - 1 } else { v };
                mcnt[signed_bit_depth(ev).min(eff_w) as usize] += 1;
            }
        }
        let (k_run, _) = best_unsigned_subexp_k(&rcnt, PIPE_RUN_WIDTH, 0);
        let (k_mag, _) = if all_plus_one {
            (0, 0)
        } else {
            best_signed_subexp_k(&mcnt, eff_w, 0)
        };
        let mut wr = BitWriter::new();
        wr.write_bit(true); // is_rlc = 1
        write_unsigned_subexp(&mut wr, (runs_and_nz.len() - 1) as u64, 3, 24);
        write_unsigned_subexp(&mut wr, k_run as u64, 2, 5);
        wr.write_bit(all_plus_one);
        if !all_plus_one {
            wr.write_bits(k_mag as u64, k_hdr);
        }
        for &(rn, v) in &runs_and_nz {
            write_unsigned_subexp(&mut wr, rn, k_run, PIPE_RUN_WIDTH);
            if !all_plus_one {
                let ev = if v > 0 { v - 1 } else { v };
                write_signed_subexp(&mut wr, ev, k_mag, eff_w);
            }
        }
        best_w = Some(wr);
    }

    // Candidate B: Dense (`is_rlc = false`), choosing between oriented (`vals`) and unoriented (`orig_vals`).
    for (orient, src) in [(true, vals), (false, orig_vals)] {
        let mut hist = DualEntropyHist::new(eff_w);
        for &v in src {
            hist.push(v);
        }
        let ((sk, sb), (rk, rb)) = hist.solve_both(0);
        let (use_r, kd) = if rb < sb { (true, rk) } else { (false, sk) };
        let mut wd = BitWriter::new();
        wd.write_bit(false); // is_rlc = 0
        wd.write_bit(orient);
        wd.write_bit(use_r);
        wd.write_bits(kd as u64, k_hdr);
        for &v in src {
            if use_r {
                write_rice_esc(&mut wd, v, kd, eff_w);
            } else {
                write_signed_subexp(&mut wd, v, kd, eff_w);
            }
        }
        if best_w.as_ref().is_none_or(|b| wd.bit_len() < b.bit_len()) {
            best_w = Some(wd);
        }
    }

    best_w.unwrap_or_default()
}

fn extract_substream_bytes(
    reader: &mut BitReader<'_>,
    bit_len: usize,
) -> Result<Vec<u8>, LpcodecError> {
    if bit_len == 0 {
        return Ok(Vec::new());
    }
    if bit_len > reader.bits_remaining() {
        return Err(LpcodecError::TruncatedInput);
    }
    let mut bw = BitWriter::with_capacity_bytes(bit_len.div_ceil(8));
    let mut rem = bit_len;
    while rem >= 32 {
        bw.write_bits(reader.read_bits(32)?, 32);
        rem -= 32;
    }
    if rem > 0 {
        bw.write_bits(reader.read_bits(rem as u32)?, rem as u32);
    }
    Ok(bw.finish())
}

enum PipeBandDecoder<'a> {
    AllZero,
    Rlc {
        reader: BitReader<'a>,
        bit_limit: usize,
        hdr_bits: usize,
        rem_after_pending: usize,
        zero_rem: u64,
        has_pending: bool,
        pending_nz: i64,
        k_run: u32,
        all_plus_one: bool,
        k_mag: u32,
        eff_w: u32,
    },
    Dense {
        reader: BitReader<'a>,
        bit_limit: usize,
        hdr_bits: usize,
        orient: bool,
        use_rice: bool,
        k_dense: u32,
        eff_w: u32,
    },
}

impl<'a> PipeBandDecoder<'a> {
    fn hdr_bits(&self) -> usize {
        match self {
            Self::AllZero => 0,
            Self::Rlc { hdr_bits, .. } | Self::Dense { hdr_bits, .. } => *hdr_bits,
        }
    }

    fn new(slice: &'a [u8], bit_limit: usize, eff_w: u32, k_hdr: u32) -> Result<Self, LpcodecError> {
        if bit_limit == 0 {
            return Ok(Self::AllZero);
        }
        let mut reader = BitReader::new(slice);
        let is_rlc = reader.read_bit()?;
        if is_rlc {
            let num_nz_m1 = read_unsigned_subexp(&mut reader, 3, 24)? as usize;
            let k_run = read_unsigned_subexp(&mut reader, 2, 5)? as u32;
            if k_run >= PIPE_RUN_WIDTH {
                return Err(LpcodecError::InvalidHeader("pipe k_run out of range"));
            }
            let all_plus_one = reader.read_bit()?;
            let k_mag = if all_plus_one {
                0
            } else {
                let km = reader.read_bits(k_hdr)? as u32;
                if km >= eff_w {
                    return Err(LpcodecError::InvalidHeader("pipe k_mag out of range"));
                }
                km
            };
            let hdr_bits = reader.bits_read();
            let first_run = read_unsigned_subexp(&mut reader, k_run, PIPE_RUN_WIDTH)?;
            let first_val = if all_plus_one {
                1
            } else {
                let ev = read_signed_subexp(&mut reader, k_mag, eff_w)?;
                if ev >= 0 {
                    ev.checked_add(1)
                        .ok_or(LpcodecError::InvalidHeader("pipe nonzero overflow"))?
                } else {
                    ev
                }
            };
            if reader.bits_read() > bit_limit {
                return Err(LpcodecError::TruncatedInput);
            }
            Ok(Self::Rlc {
                reader,
                bit_limit,
                hdr_bits,
                rem_after_pending: num_nz_m1,
                zero_rem: first_run,
                has_pending: true,
                pending_nz: first_val,
                k_run,
                all_plus_one,
                k_mag,
                eff_w,
            })
        } else {
            let orient = reader.read_bit()?;
            let use_rice = reader.read_bit()?;
            let k_dense = reader.read_bits(k_hdr)? as u32;
            if k_dense >= eff_w {
                return Err(LpcodecError::InvalidHeader("pipe k_dense out of range"));
            }
            let hdr_bits = reader.bits_read();
            if hdr_bits > bit_limit {
                return Err(LpcodecError::TruncatedInput);
            }
            Ok(Self::Dense {
                reader,
                bit_limit,
                hdr_bits,
                orient,
                use_rice,
                k_dense,
                eff_w,
            })
        }
    }

    #[inline]
    fn next_residual(&mut self, flip_neg: bool) -> Result<i64, LpcodecError> {
        match self {
            Self::AllZero => Ok(0),
            Self::Rlc {
                reader,
                bit_limit,
                rem_after_pending,
                zero_rem,
                has_pending,
                pending_nz,
                k_run,
                all_plus_one,
                k_mag,
                eff_w,
                ..
            } => {
                if !*has_pending {
                    return Ok(0);
                }
                if *zero_rem > 0 {
                    *zero_rem -= 1;
                    return Ok(0);
                }
                let v_ori = *pending_nz;
                if *rem_after_pending > 0 {
                    *rem_after_pending -= 1;
                    *zero_rem = read_unsigned_subexp(reader, *k_run, PIPE_RUN_WIDTH)?;
                    *pending_nz = if *all_plus_one {
                        1
                    } else {
                        let ev = read_signed_subexp(reader, *k_mag, *eff_w)?;
                        if ev >= 0 {
                            ev.checked_add(1)
                                .ok_or(LpcodecError::InvalidHeader("pipe nonzero overflow"))?
                        } else {
                            ev
                        }
                    };
                    if reader.bits_read() > *bit_limit {
                        return Err(LpcodecError::TruncatedInput);
                    }
                } else {
                    *has_pending = false;
                }
                Ok(if flip_neg {
                    v_ori.wrapping_neg()
                } else {
                    v_ori
                })
            }
            Self::Dense {
                reader,
                bit_limit,
                orient,
                use_rice,
                k_dense,
                eff_w,
                ..
            } => {
                let v = if *use_rice {
                    read_rice_esc(reader, *k_dense, *eff_w)?
                } else {
                    read_signed_subexp(reader, *k_dense, *eff_w)?
                };
                if reader.bits_read() > *bit_limit {
                    return Err(LpcodecError::TruncatedInput);
                }
                Ok(if *orient && flip_neg {
                    v.wrapping_neg()
                } else {
                    v
                })
            }
        }
    }

    fn finish_exact(self) -> Result<(), LpcodecError> {
        match self {
            Self::AllZero => Ok(()),
            Self::Rlc {
                reader,
                bit_limit,
                rem_after_pending,
                zero_rem,
                has_pending,
                ..
            } => {
                if has_pending || rem_after_pending != 0 || zero_rem != 0 {
                    return Err(LpcodecError::InvalidHeader(
                        "unconsumed non-zero symbols in PIPE band stream",
                    ));
                }
                if reader.bits_read() != bit_limit {
                    return Err(LpcodecError::InvalidHeader(
                        "trailing bits in PIPE RLC band stream",
                    ));
                }
                Ok(())
            }
            Self::Dense {
                reader, bit_limit, ..
            } => {
                if reader.bits_read() != bit_limit {
                    return Err(LpcodecError::InvalidHeader(
                        "trailing bits in PIPE dense band stream",
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Exact fast zero-allocation bit-cost evaluator used during Stage-2 predictor selection.
fn price_dither_candidate(
    ws: &DitherCondWorkspace,
    fg_valid: &[bool],
    all_valid: bool,
    preds: &[DitherAxisPred],
    disable_pipe: bool,
) -> (u64, u32) {
    let has_ext = preds
        .iter()
        .any(|p| matches!(p, DitherAxisPred::Ema(_) | DitherAxisPred::ChannelRef(_)));
    let research_ch = matches!(
        current_dither_research_opts().lossy_channel_mode,
        LossyChannelMode::ResearchLossyChRef | LossyChannelMode::AdjacentOnly
    );
    let m = preds.len();
    let mut hdr_bits = 10u64;
    for (a, &p) in preds.iter().enumerate() {
        hdr_bits += match p {
            DitherAxisPred::Zero => 1,
            DitherAxisPred::Ar2(c) => {
                (if has_ext { 2 } else { 1 }) + dither_ar2_q4_bit_cost(c)
            }
            DitherAxisPred::Ema(_) => {
                if research_ch && a + 1 == m && m >= 2 {
                    5
                } else {
                    4
                }
            }
            DitherAxisPred::ChannelRef(cr) => {
                let pairs = cr.to_pairs();
                3 + channel_hdr_bit_cost(&pairs, (cr.len as usize) + 1, 4)
            }
        };
    }

    let mut max_d = 0u32;
    let mut n_val = 0usize;
    let mut n_zero = 0usize;
    let mut tau = 0u8;
    if all_valid {
        n_val = ws.res.len();
        for i in 0..n_val {
            let v = ws.res[i];
            if v == 0 {
                n_zero += 1;
            } else {
                max_d = max_d.max(signed_bit_depth(v));
                tau = tau.max(ws.d_bound[i]);
            }
        }
    } else {
        for (i, &ok) in fg_valid.iter().enumerate() {
            if ok {
                n_val += 1;
                let v = ws.res[i];
                if v == 0 {
                    n_zero += 1;
                } else {
                    max_d = max_d.max(signed_bit_depth(v));
                    tau = tau.max(ws.d_bound[i]);
                }
            }
        }
    }
    if n_val == 0 || n_zero == n_val {
        return (hdr_bits + 2, 0);
    }
    let eff_w = (max_d + 1).clamp(2, 64);
    let mut hist = DualEntropyHist::new(eff_w);
    if all_valid {
        for &v in &ws.res {
            hist.push(v);
        }
    } else {
        for (i, &ok) in fg_valid.iter().enumerate() {
            if ok {
                hist.push(ws.res[i]);
            }
        }
    }
    let ((_, sb), (_, rb)) = hist.solve_both(0);
    let mut best = hdr_bits + 8 + sb.min(rb);

    if n_zero * 2 > n_val && n_val >= 16 {
        let mut cnt = [0u64; 65];
        let mut runs = 1u64;
        let mut prev_nz = false;
        for (i, &ok) in fg_valid.iter().enumerate() {
            let is_nz = ok && ws.res[i] != 0;
            if is_nz != prev_nz {
                runs += 1;
                prev_nz = is_nz;
            }
            if is_nz {
                let v = ws.res[i];
                let ev = if v > 0 { v - 1 } else { v };
                cnt[signed_bit_depth(ev).min(eff_w) as usize] += 1;
            }
        }
        let avg_run = (ws.res.len() as u64) / runs.max(1);
        let mask_est = 16 + runs * ((unsigned_bit_depth(avg_run) + 1) as u64);
        let (_, nz_b) = best_signed_subexp_k(&cnt, eff_w, 0);
        best = best.min(hdr_bits + 11 + mask_est.min(ws.res.len() as u64) + nz_b);
    }

    if !disable_pipe && n_val >= 32 && (tau < 120 || n_zero * 5 > n_val * 2) {
        let mut b_hists = [
            DualEntropyHist::new(eff_w),
            DualEntropyHist::new(eff_w),
            DualEntropyHist::new(eff_w),
        ];
        let mut b_nz = [0u64; 3];
        let mut b_all_p1 = [true; 3];
        let mut b_mcnt = [[0u64; 65]; 3];
        for (i, &ok) in fg_valid.iter().enumerate() {
            if ok {
                let db = ws.d_bound[i];
                if db <= tau {
                    let bi = pipe_band_index(db);
                    let r = ws.res[i];
                    let r_ori = if ws.flip_neg[i] { r.wrapping_neg() } else { r };
                    b_hists[bi].push(r_ori);
                    if r_ori != 0 {
                        b_nz[bi] += 1;
                        if r_ori != 1 {
                            b_all_p1[bi] = false;
                        }
                        let ev = if r_ori > 0 { r_ori - 1 } else { r_ori };
                        b_mcnt[bi][signed_bit_depth(ev).min(eff_w) as usize] += 1;
                    }
                }
            }
        }
        let mut pipe_est = hdr_bits + 34;
        for bi in 0..3 {
            let tot = b_hists[bi].total();
            let nz = b_nz[bi];
            if nz == 0 {
                continue;
            }
            let ((_, b_sb), (_, b_rb)) = b_hists[bi].solve_both(0);
            let dense_b = 8 + b_sb.min(b_rb);
            let avg_run = (tot - nz) / nz;
            let run_b = (unsigned_bit_depth(avg_run) + 1) as u64;
            let mag_b = if b_all_p1[bi] {
                0
            } else {
                best_signed_subexp_k(&b_mcnt[bi], eff_w, 0).1
            };
            let rlc_b = 18 + nz * run_b + mag_b;
            pipe_est += dense_b.min(rlc_b);
        }
        best = best.min(pipe_est);
    }

    (best, max_d)
}

fn encode_dither_cond_core(
    q_perm: &[i64],
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    mask_coding: MaskCoding,
    dc_axis: Option<usize>,
    effort: Effort,
    elem_scale: Option<DitherElemScale<'_>>,
) -> (BitWriter, Option<PipeTileAudit>) {
    let mut writer = BitWriter::new();
    let n = q_perm.len();
    let m = eff_shape.len();
    let strides = compute_axis_strides(eff_shape);

    // Determine DC centering:
    // - For `elem_scale`: compute scalar `dc` or per-slice physical `slice_dcs` in common fine units
    //   so multi-band arrays (`GOES-18`, `Sentinel-2`, `HLS`) never leak cross-band DC jumps!
    // - For `UniformQ8`: compute scalar `q_dc` or per-slice `slice_dcs`.
    let opts = current_dither_research_opts();
    let mut elem_slice_dcs: Vec<i64> = Vec::new();
    let (q_centered, scalar_dc, slice_dcs, elem_dc_inner): (Vec<i64>, i64, Vec<i64>, usize) =
        if let Some(es) = elem_scale {
            match es {
                DitherElemScale::FloatQ4 { q4_levels, r0 } => {
                    if let Some(ax) = dc_axis {
                        let c_len = eff_shape[ax];
                        let inner = strides[ax];
                        let mut sums = vec![0i128; c_len];
                        let mut cnts = vec![0i128; c_len];
                        for i in 0..n {
                            if fg_valid[i] {
                                let c = (i / inner) % c_len;
                                let u = (r0 as u32) + (q4_levels[i] as u32);
                                let k = u >> 4;
                                let r = (u & 15) as i128;
                                let loc_q8 = ((q_perm[i] as i128) * 256) - (u_q8_perm[i] as i128);
                                sums[c] += (((loc_q8 * (16 + r)) << k) >> 4) >> 8;
                                cnts[c] += 1;
                            }
                        }
                        let mut dcs = vec![0i64; c_len];
                        let mut prev = 0i64;
                        for c in 0..c_len {
                            if cnts[c] > 0 {
                                prev = (sums[c] / cnts[c])
                                    .clamp(i64::MIN as i128 / 512, i64::MAX as i128 / 512)
                                    as i64;
                            }
                            dcs[c] = prev;
                        }
                        elem_slice_dcs = dcs.clone();
                        (q_perm.to_vec(), 0, dcs, inner)
                    } else {
                        let mut sum_f: i128 = 0;
                        let mut cnt_f: i128 = 0;
                        for i in 0..n {
                            if fg_valid[i] {
                                let u = (r0 as u32) + (q4_levels[i] as u32);
                                let k = u >> 4;
                                let r = (u & 15) as i128;
                                let loc_q8 = ((q_perm[i] as i128) * 256) - (u_q8_perm[i] as i128);
                                sum_f += (((loc_q8 * (16 + r)) << k) >> 4) >> 8;
                                cnt_f += 1;
                            }
                        }
                        let fine_dc = if cnt_f > 0 {
                            (sum_f / cnt_f).clamp(i64::MIN as i128 / 512, i64::MAX as i128 / 512)
                                as i64
                        } else {
                            0
                        };
                        (q_perm.to_vec(), fine_dc, Vec::new(), 1)
                    }
                }
                DitherElemScale::IntStep {
                    dtype: dt,
                    steps,
                    d_vec,
                } => {
                    if let Some(ax) = dc_axis {
                        let c_len = eff_shape[ax];
                        let inner = strides[ax];
                        let mut sums = vec![0i128; c_len];
                        let mut cnts = vec![0i128; c_len];
                        for i in 0..n {
                            if fg_valid[i] {
                                let c = (i / inner) % c_len;
                                sums[c] += int_microblock_recon_math(
                                    dt, q_perm[i], steps[i], d_vec[i],
                                ) as i128;
                                cnts[c] += 1;
                            }
                        }
                        let mut dcs = vec![0i64; c_len];
                        let mut prev = 0i64;
                        for c in 0..c_len {
                            if cnts[c] > 0 {
                                prev = (sums[c] / cnts[c])
                                    .clamp(i64::MIN as i128 + 1, i64::MAX as i128)
                                    as i64;
                            }
                            dcs[c] = prev;
                        }
                        elem_slice_dcs = dcs.clone();
                        (q_perm.to_vec(), 0, dcs, inner)
                    } else {
                        let mut sum_x: i128 = 0;
                        let mut cnt_x: i128 = 0;
                        for i in 0..n {
                            if fg_valid[i] {
                                sum_x += int_microblock_recon_math(
                                    dt, q_perm[i], steps[i], d_vec[i],
                                ) as i128;
                                cnt_x += 1;
                            }
                        }
                        let x_dc = if cnt_x > 0 {
                            (sum_x / cnt_x).clamp(i64::MIN as i128 + 1, i64::MAX as i128) as i64
                        } else {
                            0
                        };
                        (q_perm.to_vec(), x_dc, Vec::new(), 1)
                    }
                }
            }
        } else if let Some(ax) = dc_axis {
            let c_len = eff_shape[ax];
            let inner = strides[ax];
            let mut sums = vec![0i128; c_len];
            let mut cnts = vec![0i128; c_len];
            for i in 0..n {
                if fg_valid[i] {
                    let c = (i / inner) % c_len;
                    sums[c] += q_perm[i] as i128;
                    cnts[c] += 1;
                }
            }
            let mut dcs = vec![0i64; c_len];
            let mut prev = 0i64;
            for c in 0..c_len {
                if cnts[c] > 0 {
                    prev = (sums[c] / cnts[c]).clamp(i64::MIN as i128 + 1, i64::MAX as i128) as i64;
                }
                dcs[c] = prev;
            }
            let qc: Vec<i64> = (0..n)
                .map(|i| {
                    if fg_valid[i] {
                        let c = (i / inner) % c_len;
                        q_perm[i].wrapping_sub(dcs[c])
                    } else {
                        0
                    }
                })
                .collect();
            (qc, 0, dcs, 1)
        } else {
            let mut sum_q: i128 = 0;
            let mut cnt_q: i128 = 0;
            for (&q, &ok) in q_perm.iter().zip(fg_valid.iter()) {
                if ok {
                    sum_q += q as i128;
                    cnt_q += 1;
                }
            }
            let q_dc: i64 = if cnt_q > 0 {
                (sum_q / cnt_q).clamp(i64::MIN as i128 + 1, i64::MAX as i128) as i64
            } else {
                0
            };
            let qc: Vec<i64> = q_perm
                .iter()
                .zip(fg_valid.iter())
                .map(|(&q, &ok)| if ok { q.wrapping_sub(q_dc) } else { 0 })
                .collect();
            (qc, q_dc, Vec::new(), 1)
        };

    let dc_lookup = DcLookup {
        scalar: scalar_dc,
        slice_dcs: &elem_slice_dcs,
        slice_inner: elem_dc_inner,
    };
    let scale = match elem_scale {
        Some(DitherElemScale::FloatQ4 { q4_levels, r0 }) => DitherScaleModel::FloatQ4PerElem {
            q4_levels,
            r0,
            fine_dc: dc_lookup,
        },
        Some(DitherElemScale::IntStep {
            dtype: dt,
            steps,
            d_vec,
        }) => DitherScaleModel::IntStepPerElem {
            dtype: dt,
            steps,
            d_vec,
            x_dc: dc_lookup,
        },
        None => DitherScaleModel::UniformQ8,
    };

    let y_tilde: Vec<i64> = (0..n)
        .map(|i| {
            if fg_valid[i] {
                eval_scale_recon_y_q8(scale, i, q_centered[i], u_q8_perm[i])
            } else {
                0
            }
        })
        .collect();
    let (mut best_preds, trailing_ch_cand) = fit_nd_product_q4_coefs(
        &y_tilde,
        fg_valid,
        eff_shape,
        opts.wiener_mode,
        opts.lossy_channel_mode,
    );
    if opts.pass0_only_cascade && m >= 2 {
        for p in &mut best_preds[..m - 1] {
            *p = DitherAxisPred::Zero;
        }
        if matches!(best_preds[m - 1], DitherAxisPred::ChannelRef(_)) {
            best_preds[m - 1] = DitherAxisPred::Zero;
        }
    }
    let all_valid = fg_valid.iter().all(|&v| v);

    let mut ws = DitherCondWorkspace::new(n, eff_shape);
    let mut best_ws = DitherCondWorkspace::new(n, eff_shape);
    forward_dither_cond_ws(
        &q_centered,
        u_q8_perm,
        fg_valid,
        eff_shape,
        &best_preds,
        scale,
        all_valid,
        &mut best_ws,
    );
    let disable_pipe_eff = opts.disable_pipe || opts.pass0_only_cascade;
    let (mut best_proxy, init_max_d) =
        price_dither_candidate(&best_ws, fg_valid, all_valid, &best_preds, disable_pipe_eff);

    let init_preds = best_preds.clone();
    let eval_cand = |cand: Vec<DitherAxisPred>,
                     best_p: &mut Vec<DitherAxisPred>,
                     best_pr: &mut u64,
                     b_ws: &mut DitherCondWorkspace,
                     tmp_ws: &mut DitherCondWorkspace| {
        if cand == *best_p {
            return;
        }
        forward_dither_cond_ws(
            &q_centered,
            u_q8_perm,
            fg_valid,
            eff_shape,
            &cand,
            scale,
            all_valid,
            tmp_ws,
        );
        let (cost, _) =
            price_dither_candidate(tmp_ws, fg_valid, all_valid, &cand, disable_pipe_eff);
        let wins = if cand.iter().all(|&p| p == DitherAxisPred::Zero) {
            cost <= *best_pr
        } else {
            cost < *best_pr
        };
        if wins {
            *best_p = cand;
            *best_pr = cost;
            core::mem::swap(b_ws, tmp_ws);
        }
    };

    // Track D: evaluate trailing-axis (`a == m - 1`) in-loop `ChannelRef` candidate if non-zero!
    if !opts.pass0_only_cascade
        && effort != Effort::Fast
        && let Some(cr) = trailing_ch_cand
    {
        let mut ch_cand = init_preds.clone();
        ch_cand[m - 1] = DitherAxisPred::ChannelRef(cr);
        eval_cand(
            ch_cand,
            &mut best_preds,
            &mut best_proxy,
            &mut best_ws,
            &mut ws,
        );
    }

    // Stage 2 (Track B): compare against Zero, attenuated `AR(2)/2`, shift-add `EMA(2)` (`α=1/4`,
    // gated to coarse steps `init_max_d <= 5`), and `c1 ± 1` discrete bit-count polish.
    if !opts.disable_stage2_search && init_preds.iter().any(|&p| p != DitherAxisPred::Zero) {
        eval_cand(
            vec![DitherAxisPred::Zero; m],
            &mut best_preds,
            &mut best_proxy,
            &mut best_ws,
            &mut ws,
        );
        if init_max_d <= 6 {
            let half_preds: Vec<DitherAxisPred> = init_preds
                .iter()
                .map(|&p| match p {
                    DitherAxisPred::Ar2(c) => {
                        let hc =
                            sanitize_ar2((c.c1 + (c.c1 >> 31)) / 2, (c.c2 + (c.c2 >> 31)) / 2, 4);
                        if hc.c1 == 0 && hc.c2 == 0 {
                            DitherAxisPred::Zero
                        } else {
                            DitherAxisPred::Ar2(hc)
                        }
                    }
                    other => other,
                })
                .collect();
            eval_cand(
                half_preds,
                &mut best_preds,
                &mut best_proxy,
                &mut best_ws,
                &mut ws,
            );
        }
    }

    // Test shift-add `EMA(2)` (`α = 1/4`, 7-sample smoothing) on coarse/moderate SNR tiles (`init_max_d <= 5`):
    if !opts.disable_ema
        && !opts.disable_stage2_search
        && effort != Effort::Fast
        && init_max_d <= 5
        && eff_shape.iter().any(|&l| l >= 4)
    {
        let ema2_preds: Vec<DitherAxisPred> = eff_shape
            .iter()
            .zip(init_preds.iter())
            .map(|(&l, &cur)| {
                if l >= 4 && cur != DitherAxisPred::Zero {
                    DitherAxisPred::Ema(2)
                } else {
                    cur
                }
            })
            .collect();
        eval_cand(
            ema2_preds,
            &mut best_preds,
            &mut best_proxy,
            &mut best_ws,
            &mut ws,
        );

        // If `EMA(2)` won, also check `EMA(1)` (`α = 1/2`) and `EMA(3)` (`α = 1/8`):
        if best_preds.contains(&DitherAxisPred::Ema(2)) {
            let snap = best_preds.clone();
            for m_sh in [1u8, 3u8] {
                let ema_m: Vec<DitherAxisPred> = snap
                    .iter()
                    .map(|&p| {
                        if p == DitherAxisPred::Ema(2) {
                            DitherAxisPred::Ema(m_sh)
                        } else {
                            p
                        }
                    })
                    .collect();
                eval_cand(
                    ema_m,
                    &mut best_preds,
                    &mut best_proxy,
                    &mut best_ws,
                    &mut ws,
                );
            }
        }
    }

    // On variable-step `SmoothKnot` tiles (or `Effort::Best`), test exact unit-sum trend cancellation
    // `(16, 0)`, `(24, -8)`, and `(32, -16)` (`(1 - z^{-1})^2`, zero DC/ramp leak in physical `Q8` units):
    if !opts.disable_stage2_search
        && !opts.pass0_only_cascade
        && ((elem_scale.is_some() && effort != Effort::Fast) || effort == Effort::Best)
        && init_max_d >= 7
    {
        let trend_ax = eff_shape
            .iter()
            .enumerate()
            .filter(|&(a, &l)| {
                l >= 4 && matches!(best_preds[a], DitherAxisPred::Ar2(c) if c.c1 + c.c2 >= 14)
            })
            .max_by_key(|&(_, &l)| l)
            .map(|(a, _)| a);
        if let Some(t_ax) = trend_ax {
            let base_p = best_preds.clone();
            for &(tc1, tc2) in &[(16i32, 0i32), (24i32, -8i32), (32i32, -16i32)] {
                let nc = sanitize_dither_ar2_q4(tc1, tc2);
                let mut cand = base_p.clone();
                cand[t_ax] = DitherAxisPred::Ar2(nc);
                eval_cand(
                    cand,
                    &mut best_preds,
                    &mut best_proxy,
                    &mut best_ws,
                    &mut ws,
                );
            }
        }
    }

    // Coordinate `c1 ± 1` bit-count polish on the longest `Ar2` axis (exhaustive under `Best`, or small tiles `n <= 4096` under `Default`):
    if !opts.disable_stage2_search
        && (effort == Effort::Best || (effort == Effort::Default && n <= 4096))
    {
        let dom_opt = eff_shape
            .iter()
            .enumerate()
            .filter(|&(a, &l)| l >= 4 && matches!(best_preds[a], DitherAxisPred::Ar2(_)))
            .max_by_key(|&(_, &l)| l)
            .map(|(a, _)| (a, best_preds[a]));
        if let Some((dom_ax, DitherAxisPred::Ar2(dom_c))) = dom_opt {
            let base_p = best_preds.clone();
            for dc1 in [-1i32, 1i32] {
                let nc = sanitize_dither_ar2_q4(dom_c.c1 + dc1, dom_c.c2);
                if nc != dom_c {
                    let mut cand = base_p.clone();
                    cand[dom_ax] = if nc.c1 == 0 && nc.c2 == 0 {
                        DitherAxisPred::Zero
                    } else {
                        DitherAxisPred::Ar2(nc)
                    };
                    eval_cand(
                        cand,
                        &mut best_preds,
                        &mut best_proxy,
                        &mut best_ws,
                        &mut ws,
                    );
                }
            }
        }
    }

    // Optional Track B ablation: after Pass-0-only `Q8` dither conditioning, run integer `Q4`
    // `AR(2)` cascade passes along outer axes `0..m-1` on the Pass-0 integer residuals `best_ws.res`!
    let mut pass0_outer_coefs: Vec<Ar2Coefs> = Vec::new();
    if opts.pass0_only_cascade && m >= 2 {
        let mut stage_r = best_ws.res.clone();
        let mut next_r = vec![0i64; n];
        for a in 0..(m - 1) {
            let axis_len = eff_shape[a];
            if axis_len < 2 {
                pass0_outer_coefs.push(Ar2Coefs::default());
                continue;
            }
            let inner = strides[a];
            let block = axis_len * inner;
            let outer = n / block;
            let mut gram = Ar2Gram::new();
            let mut g1 = Ar1Gram::new();
            if all_valid && axis_len >= 3 {
                for o in 0..outer {
                    gram.push_block_all_valid(&stage_r, o * block, axis_len, inner, false);
                }
            } else {
                let mut fvals = vec![0i64; axis_len];
                let mut fvalid = vec![false; axis_len];
                for o in 0..outer {
                    let base = o * block;
                    for j in 0..inner {
                        for t in 0..axis_len {
                            let idx = base + t * inner + j;
                            fvals[t] = stage_r[idx];
                            fvalid[t] = fg_valid[idx];
                        }
                        if axis_len >= 3 {
                            gram.push_fiber(&fvals, &fvalid, true);
                        } else {
                            g1.push_fiber_all_pairs(&fvals, &fvalid);
                        }
                    }
                }
            }
            let raw_c = if axis_len >= 3 && gram.count() >= 2 {
                gram.solve(4)
            } else if g1.count() >= 2 {
                Ar2Coefs {
                    c1: g1.solve(4, false).clamp(-15, 15),
                    c2: 0,
                }
            } else {
                Ar2Coefs::default()
            };
            let coefs = sanitize_dither_ar2_q4(raw_c.c1, raw_c.c2);
            let a1 = stepdown_dither_ar2_q4(coefs);
            pass0_outer_coefs.push(coefs);
            if coefs.c1 != 0 || coefs.c2 != 0 {
                for o in 0..outer {
                    let base = o * block;
                    for t in 0..axis_len {
                        for j in 0..inner {
                            let idx = base + t * inner + j;
                            if fg_valid[idx] {
                                let pred =
                                    eval_axis_q4_at(&stage_r, fg_valid, idx, t, inner, coefs, a1);
                                next_r[idx] = stage_r[idx].wrapping_sub(pred);
                            } else {
                                next_r[idx] = 0;
                            }
                        }
                    }
                }
                core::mem::swap(&mut stage_r, &mut next_r);
            }
        }
        best_ws.res = stage_r;
    }

    // 1. Emit DC header (`can_dither_perslice_dc` gates the 1-bit `dc_is_perslice` flag off on 1D/small tiles!).
    let can_ps_dc = can_dither_perslice_dc(eff_shape, n);
    if let Some(ax) = dc_axis
        && !slice_dcs.is_empty()
    {
        debug_assert!(can_ps_dc);
        writer.write_bit(true);
        writer.write_bits(ax as u64, 4);
        write_dither_scalar_dc(&mut writer, slice_dcs[0]);
        for c in 1..slice_dcs.len() {
            let dq = slice_dcs[c].saturating_sub(slice_dcs[c - 1]);
            write_signed_subexp(&mut writer, dq, 2, 64);
        }
    } else {
        if can_ps_dc {
            writer.write_bit(false);
        }
        write_dither_scalar_dc(&mut writer, scalar_dc);
    }

    if opts.pass0_only_cascade && m >= 2 {
        for (a, &ax_len) in eff_shape[..m - 1].iter().enumerate() {
            if ax_len >= 2 {
                let c = pass0_outer_coefs[a];
                if c.c1 == 0 && c.c2 == 0 {
                    writer.write_bit(false);
                } else {
                    writer.write_bit(true);
                    write_dither_ar2_q4(&mut writer, c);
                }
            }
        }
    }

    // 2. Emit per-axis predictors (`axis_len >= 2` only), gated by 1-bit `has_any_ext`:
    let research_ch = matches!(
        opts.lossy_channel_mode,
        LossyChannelMode::ResearchLossyChRef | LossyChannelMode::AdjacentOnly
    );
    let has_any_ext = best_preds
        .iter()
        .any(|p| matches!(p, DitherAxisPred::Ema(_) | DitherAxisPred::ChannelRef(_)));
    writer.write_bit(has_any_ext);
    for (a, &ax_len) in eff_shape.iter().enumerate() {
        if ax_len >= 2 {
            let can_ch =
                research_ch && a + 1 == m && m >= 2 && (2..=MAX_DITHER_CH_SLICES).contains(&ax_len);
            match best_preds[a] {
                DitherAxisPred::Zero => writer.write_bit(false),
                DitherAxisPred::Ar2(c) => {
                    writer.write_bit(true);
                    if has_any_ext {
                        writer.write_bit(false);
                    }
                    write_dither_ar2_q4(&mut writer, c);
                }
                DitherAxisPred::Ema(m_sh) => {
                    writer.write_bit(true);
                    writer.write_bit(true);
                    if can_ch {
                        writer.write_bit(false);
                    }
                    writer.write_bits((m_sh - 1) as u64, 2);
                }
                DitherAxisPred::ChannelRef(cr) => {
                    debug_assert!(can_ch);
                    writer.write_bit(true);
                    writer.write_bit(true);
                    writer.write_bit(true);
                    let pairs = cr.to_pairs();
                    write_channel_refs(&mut writer, &pairs, ax_len, 4);
                }
            }
        }
    }

    let best_res = &best_ws.res;
    let max_d = best_res
        .iter()
        .zip(fg_valid.iter())
        .filter(|&(_, &ok)| ok)
        .map(|(&v, _)| signed_bit_depth(v))
        .max()
        .unwrap_or(0);
    let eff_w = (max_d + 1).clamp(2, 64);
    let hdr_prefix_bits = writer.bit_len() as u64;
    let mut chose_pipe = false;
    let can_ps_rmode = can_dither_perslice_rmode(eff_shape, n);

    let mut n_val = 0usize;
    let mut n_zero = 0usize;
    let mut hist = DualEntropyHist::new(eff_w);
    let mut tau_max = 0u8;
    for (i, &ok) in fg_valid.iter().enumerate() {
        if ok {
            let v = best_res[i];
            n_val += 1;
            if v == 0 {
                n_zero += 1;
            } else {
                tau_max = tau_max.max(best_ws.d_bound[i]);
            }
            hist.push(v);
        }
    }

    if n_val == 0 || n_zero == n_val {
        // Conditional `AllZero` prefix: `1111` (4b) when `can_ps_rmode`, `111` (3b) otherwise — ZERO `eff_w` bits!
        writer.write_bit(true);
        writer.write_bit(true);
        writer.write_bit(true);
        if can_ps_rmode {
            writer.write_bit(true);
        }
        let audit = if PIPE_AUDIT_ENABLED.load(Ordering::Relaxed) {
            Some(compute_tile_pipe_audit(
                best_res,
                &best_ws.d_bound,
                &best_ws.flip_neg,
                fg_valid,
                eff_w,
                writer.bit_len() as u64,
                hdr_prefix_bits,
                false,
            ))
        } else {
            None
        };
        return (writer, audit);
    }

    let k_hdr = k_header_bits(eff_w, 0);
    let ((sk, sb), (rk, rb)) = hist.solve_both(0);
    let (use_rice_dense, k_dense) = if rb < sb { (true, rk) } else { (false, sk) };

    // Build Candidate `Dense` (`0` = 1-bit prefix + `use_rice` + `eff_w` + `k_dense`):
    let mut w_dense = writer.clone();
    w_dense.write_bit(false);
    w_dense.write_bit(use_rice_dense);
    write_dither_eff_w(&mut w_dense, eff_w);
    w_dense.write_bits(k_dense as u64, k_hdr);
    for (&v, &ok) in best_res.iter().zip(fg_valid.iter()) {
        if ok {
            if use_rice_dense {
                write_rice_esc(&mut w_dense, v, k_dense, eff_w);
            } else {
                write_signed_subexp(&mut w_dense, v, k_dense, eff_w);
            }
        }
    }
    let mut best_out = w_dense;

    // Candidate `SparseMask` (`1110` when `can_ps_rmode`, `110` otherwise):
    if n_zero * 2 > n_val && n_val >= 16 {
        let nz_mask: Vec<bool> = best_res
            .iter()
            .zip(fg_valid.iter())
            .map(|(&v, &ok)| ok && v != 0)
            .collect();
        let mut cnt = [0u64; 65];
        for (&v, &is_nz) in best_res.iter().zip(nz_mask.iter()) {
            if is_nz {
                let ev = if v > 0 { v - 1 } else { v };
                cnt[signed_bit_depth(ev).min(eff_w) as usize] += 1;
            }
        }
        let (k_nz, _) = best_signed_subexp_k(&cnt, eff_w, 0);
        let mut w_sp = writer.clone();
        w_sp.write_bit(true);
        w_sp.write_bit(true);
        if can_ps_rmode {
            w_sp.write_bit(true);
            w_sp.write_bit(false);
        } else {
            w_sp.write_bit(false);
        }
        write_dither_eff_w(&mut w_sp, eff_w);
        encode_mask(&mut w_sp, &nz_mask, eff_shape, mask_coding);
        w_sp.write_bits(k_nz as u64, k_hdr);
        for (&v, &is_nz) in best_res.iter().zip(nz_mask.iter()) {
            if is_nz {
                let ev = if v > 0 { v - 1 } else { v };
                write_signed_subexp(&mut w_sp, ev, k_nz, eff_w);
            }
        }
        if w_sp.bit_len() < best_out.bit_len() {
            best_out = w_sp;
        }
    }

    // Candidate `PIPE` (`10` = 2-bit prefix + `pipe_eff_w` + `tau` + 3 band lengths + 3 bands):
    if !disable_pipe_eff && n_val >= 32 && (tau_max < 120 || n_zero * 5 > n_val * 2) {
        let mut band_ori = [Vec::new(), Vec::new(), Vec::new()];
        let mut band_raw = [Vec::new(), Vec::new(), Vec::new()];
        let mut max_ori_d = 0u32;
        for i in 0..n {
            if fg_valid[i] {
                let db = best_ws.d_bound[i];
                if db <= tau_max {
                    let bi = pipe_band_index(db);
                    let r = best_res[i];
                    let r_ori = if best_ws.flip_neg[i] {
                        r.wrapping_neg()
                    } else {
                        r
                    };
                    max_ori_d = max_ori_d.max(signed_bit_depth(r_ori));
                    band_ori[bi].push(r_ori);
                    band_raw[bi].push(r);
                }
            }
        }
        let pipe_eff_w = eff_w.max((max_ori_d + 1).clamp(2, 64));
        let pipe_khdr = k_header_bits(pipe_eff_w, 0);
        let b0 = encode_pipe_band_stream(&band_ori[0], &band_raw[0], pipe_eff_w, pipe_khdr);
        let b1 = encode_pipe_band_stream(&band_ori[1], &band_raw[1], pipe_eff_w, pipe_khdr);
        let b2 = encode_pipe_band_stream(&band_ori[2], &band_raw[2], pipe_eff_w, pipe_khdr);

        let mut w_pipe = writer.clone();
        w_pipe.write_bit(true);
        w_pipe.write_bit(false);
        write_dither_eff_w(&mut w_pipe, pipe_eff_w);
        if tau_max >= 128 {
            w_pipe.write_bit(false);
        } else {
            w_pipe.write_bit(true);
            w_pipe.write_bits(tau_max as u64, 7);
        }
        let k_plen = pipe_len_k_for_n(n);
        write_pipe_band_len(&mut w_pipe, b0.bit_len(), k_plen);
        write_pipe_band_len(&mut w_pipe, b1.bit_len(), k_plen);
        write_pipe_band_len(&mut w_pipe, b2.bit_len(), k_plen);
        w_pipe.append_bitwriter(&b0);
        w_pipe.append_bitwriter(&b1);
        w_pipe.append_bitwriter(&b2);
        if w_pipe.bit_len() < best_out.bit_len() {
            best_out = w_pipe;
            chose_pipe = true;
        }
    }

    // Candidate `PerSliceK` (`110` = 3-bit prefix when `can_ps_rmode`, `eff_w >= 3`):
    if !matches!(opts.lossy_channel_mode, LossyChannelMode::Off)
        && can_ps_rmode
        && eff_w >= 3
        && k_hdr > 0
    {
        let mut cand_axes = Vec::with_capacity(3);
        if let Some(ax) = dc_axis {
            cand_axes.push(ax);
        }
        for ax in [0usize, eff_shape.len() - 1] {
            if !cand_axes.contains(&ax) {
                cand_axes.push(ax);
            }
        }
        let dk_w = (k_hdr + 1).max(2);
        let ew_bits = crate::subexp::unsigned_subexp_len(
            crate::subexp::unsigned_bit_depth((eff_w - 2) as u64).min(6),
            2,
            6,
        ) as u64;
        let mut best_ps: Option<(usize, bool, Vec<u32>, u64)> = None;
        for ax in cand_axes {
            let c_len = eff_shape[ax];
            if !(2..=256).contains(&c_len) || n / c_len < 16 {
                continue;
            }
            let inner = strides[ax];
            let outer = n / (c_len * inner);
            let mut sub_ks = vec![0u32; c_len];
            let mut rice_ks = vec![0u32; c_len];
            let mut sub_body = 0u64;
            let mut rice_body = 0u64;
            let mut s_hist = DualEntropyHist::new(eff_w);
            let mut prev_sk = 0u32;
            let mut prev_rk = 0u32;
            for c in 0..c_len {
                s_hist.reset(eff_w);
                for o in 0..outer {
                    let base = o * c_len * inner + c * inner;
                    for j in 0..inner {
                        let idx = base + j;
                        if fg_valid[idx] {
                            s_hist.push(best_res[idx]);
                        }
                    }
                }
                if s_hist.total() > 0 {
                    let ((ck_s, cb_s), (ck_r, cb_r)) = s_hist.solve_both(0);
                    sub_ks[c] = ck_s;
                    rice_ks[c] = ck_r;
                    prev_sk = ck_s;
                    prev_rk = ck_r;
                    sub_body += cb_s;
                    rice_body += cb_r;
                } else {
                    sub_ks[c] = prev_sk;
                    rice_ks[c] = prev_rk;
                }
            }
            for (is_r, ks, body) in [(false, sub_ks, sub_body), (true, rice_ks, rice_body)] {
                let mut hdr_b = 3u64 + ew_bits + 4u64 + 1u64 + (k_hdr as u64);
                for c in 1..c_len {
                    let dk = (ks[c] as i64) - (ks[c - 1] as i64);
                    if dk == 0 {
                        hdr_b += 1;
                    } else {
                        let d = signed_bit_depth(dk).min(dk_w);
                        hdr_b += 1 + (crate::subexp::signed_subexp_len(d, 1, dk_w) as u64);
                    }
                }
                let tot = hdr_b + body;
                if best_ps.as_ref().is_none_or(|b| tot < b.3) {
                    best_ps = Some((ax, is_r, ks, tot));
                }
            }
        }
        if let Some((ax, is_r, ks, tot)) = best_ps
            && (writer.bit_len() as u64 + tot) < (best_out.bit_len() as u64)
        {
            let c_len = eff_shape[ax];
            let inner = strides[ax];
            let dk_w = (k_hdr + 1).max(2);
            let mut w_ps = writer;
            w_ps.write_bit(true);
            w_ps.write_bit(true);
            w_ps.write_bit(false);
            write_dither_eff_w(&mut w_ps, eff_w);
            w_ps.write_bits(ax as u64, 4);
            w_ps.write_bit(is_r);
            w_ps.write_bits(ks[0] as u64, k_hdr);
            for c in 1..c_len {
                let dk = (ks[c] as i64) - (ks[c - 1] as i64);
                if dk == 0 {
                    w_ps.write_bit(false);
                } else {
                    w_ps.write_bit(true);
                    write_signed_subexp(&mut w_ps, dk, 1, dk_w);
                }
            }
            for i in 0..n {
                if fg_valid[i] {
                    let kc = ks[(i / inner) % c_len];
                    if is_r {
                        write_rice_esc(&mut w_ps, best_res[i], kc, eff_w);
                    } else {
                        write_signed_subexp(&mut w_ps, best_res[i], kc, eff_w);
                    }
                }
            }
            if w_ps.bit_len() < best_out.bit_len() {
                best_out = w_ps;
                chose_pipe = false;
            }
        }
    }

    let audit = if PIPE_AUDIT_ENABLED.load(Ordering::Relaxed) {
        Some(compute_tile_pipe_audit(
            best_res,
            &best_ws.d_bound,
            &best_ws.flip_neg,
            fg_valid,
            eff_w,
            best_out.bit_len() as u64,
            hdr_prefix_bits,
            chose_pipe,
        ))
    } else {
        None
    };

    (best_out, audit)
}

/// Encode a dither-conditioned integer lattice `(q_perm, u_q8_perm, fg_valid)` into `writer`.
pub fn encode_dither_cond_payload(
    writer: &mut BitWriter,
    q_perm: &[i64],
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    mask_coding: MaskCoding,
) {
    encode_dither_cond_payload_with_effort(
        writer,
        q_perm,
        u_q8_perm,
        fg_valid,
        eff_shape,
        mask_coding,
        Effort::Default,
    );
}

/// Encode a dither-conditioned integer lattice with explicit `effort` preset.
pub fn encode_dither_cond_payload_with_effort(
    writer: &mut BitWriter,
    q_perm: &[i64],
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    mask_coding: MaskCoding,
    effort: Effort,
) {
    encode_dither_cond_payload_scaled_ext(
        writer,
        q_perm,
        u_q8_perm,
        fg_valid,
        eff_shape,
        mask_coding,
        effort,
        None,
    );
}

/// Encode a dither-conditioned integer lattice with per-element `SmoothKnot` step scaling.
#[allow(clippy::too_many_arguments)]
pub fn encode_dither_cond_payload_elem_scale(
    writer: &mut BitWriter,
    q_perm: &[i64],
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    mask_coding: MaskCoding,
    effort: Effort,
    elem_scale: DitherElemScale<'_>,
) {
    encode_dither_cond_payload_scaled_ext(
        writer,
        q_perm,
        u_q8_perm,
        fg_valid,
        eff_shape,
        mask_coding,
        effort,
        Some(elem_scale),
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_dither_cond_payload_scaled_ext(
    writer: &mut BitWriter,
    q_perm: &[i64],
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    mask_coding: MaskCoding,
    effort: Effort,
    elem_scale: Option<DitherElemScale<'_>>,
) {
    let n = q_perm.len();
    let (mut best_w, mut best_audit) = encode_dither_cond_core(
        q_perm,
        u_q8_perm,
        fg_valid,
        eff_shape,
        mask_coding,
        None,
        effort,
        elem_scale,
    );

    // Check if slices along any heterogeneous axis (`2 <= len <= 256`, `n / len >= 32`) have
    // materially different DC offsets (`UniformQ8` or per-band `elem_scale`).
    let opts = current_dither_research_opts();
    let research_ch = matches!(
        opts.lossy_channel_mode,
        LossyChannelMode::ResearchLossyChRef | LossyChannelMode::AdjacentOnly
    );
    let allow_slice_dc = effort != Effort::Fast
        && !matches!(opts.lossy_channel_mode, LossyChannelMode::Off)
        && (elem_scale.is_none() || research_ch);
    if allow_slice_dc && eff_shape.len() >= 2 {
        let strides = compute_axis_strides(eff_shape);
        let mut best_dc_ax: Option<(usize, i64)> = None;
        for (ax, &c_len) in eff_shape.iter().enumerate() {
            if !(2..=256).contains(&c_len) || n / c_len < 32 {
                continue;
            }
            if elem_scale.is_some() && ax + 1 != eff_shape.len() {
                continue;
            }
            let inner = strides[ax];
            let outer = n / (c_len * inner);
            let mut prev_m: Option<i64> = None;
            let mut max_adj_jump = 0i64;
            for c in 0..c_len {
                let mut s = 0i128;
                let mut cnt = 0i128;
                for o in 0..outer {
                    let base = o * c_len * inner + c * inner;
                    for j in 0..inner {
                        let idx = base + j;
                        if fg_valid[idx] {
                            let val = match elem_scale {
                                None => q_perm[idx] as i128,
                                Some(DitherElemScale::FloatQ4 { q4_levels, r0 }) => {
                                    let u = (r0 as u32) + (q4_levels[idx] as u32);
                                    let k = u >> 4;
                                    let r = (u & 15) as i128;
                                    let loc_q8 =
                                        ((q_perm[idx] as i128) * 256) - (u_q8_perm[idx] as i128);
                                    (((loc_q8 * (16 + r)) << k) >> 4) >> 8
                                }
                                Some(DitherElemScale::IntStep {
                                    dtype: dt,
                                    steps,
                                    d_vec,
                                }) => int_microblock_recon_math(
                                    dt,
                                    q_perm[idx],
                                    steps[idx],
                                    d_vec[idx],
                                ) as i128,
                            };
                            s += val;
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    let m = (s / cnt).clamp(i64::MIN as i128 + 1, i64::MAX as i128) as i64;
                    if let Some(pm) = prev_m {
                        max_adj_jump = max_adj_jump.max(m.saturating_sub(pm).abs());
                    }
                    prev_m = Some(m);
                }
            }
            if max_adj_jump >= 3 && best_dc_ax.is_none_or(|(_, bj)| max_adj_jump > bj) {
                best_dc_ax = Some((ax, max_adj_jump));
            }
        }
        if let Some((ax, _)) = best_dc_ax {
            let (cand_w, cand_audit) = encode_dither_cond_core(
                q_perm,
                u_q8_perm,
                fg_valid,
                eff_shape,
                mask_coding,
                Some(ax),
                effort,
                elem_scale,
            );
            if cand_w.bit_len() < best_w.bit_len() {
                best_w = cand_w;
                best_audit = cand_audit;
            }
        }
    }

    if let Some(a) = best_audit
        && let Ok(mut g) = PIPE_AUDIT_ACC.lock()
    {
        g.subchunks += 1;
        g.valid_elems += a.valid_elems;
        if a.chose_pipe {
            g.pipe_chosen_tiles += 1;
        }
        if a.kt_won {
            g.kt_won_tiles += 1;
        }
        g.actual_payload_bits += a.payload_bits;
        g.actual_res_bits += a.res_bits;
        g.gated_kt_res_bits += a.gated_kt_bits;
        g.gated_oracle_res_bits += a.gated_oracle_bits;
        g.uncond_shannon_res_bits += a.uncond_bits;
    }

    writer.append_bitwriter(&best_w);
}

/// Decode `encode_dither_cond_payload`, returning reconstructed `q_perm`.
pub fn decode_dither_cond_payload(
    reader: &mut BitReader<'_>,
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
) -> Result<Vec<i64>, LpcodecError> {
    decode_dither_cond_payload_scaled_ext(reader, u_q8_perm, fg_valid, eff_shape, None)
}

/// Decode `encode_dither_cond_payload_elem_scale` with per-element `SmoothKnot` step scaling.
pub fn decode_dither_cond_payload_elem_scale(
    reader: &mut BitReader<'_>,
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    elem_scale: DitherElemScale<'_>,
) -> Result<Vec<i64>, LpcodecError> {
    decode_dither_cond_payload_scaled_ext(reader, u_q8_perm, fg_valid, eff_shape, Some(elem_scale))
}

fn decode_dither_cond_payload_scaled_ext(
    reader: &mut BitReader<'_>,
    u_q8_perm: &[i64],
    fg_valid: &[bool],
    eff_shape: &[usize],
    elem_scale: Option<DitherElemScale<'_>>,
) -> Result<Vec<i64>, LpcodecError> {
    let n = u_q8_perm.len();
    let strides = compute_axis_strides(eff_shape);

    let opts = current_dither_research_opts();
    let m = eff_shape.len();
    let b_pred0 = reader.bits_read();
    let can_ps_dc = can_dither_perslice_dc(eff_shape, n);
    let dc_is_perslice = if can_ps_dc {
        reader.read_bit()?
    } else {
        false
    };
    let (scalar_dc, dc_slice_info): (i64, Option<(usize, Vec<i64>)>) = if dc_is_perslice {
        let ax = reader.read_bits(4)? as usize;
        if ax >= m || !(2..=256).contains(&eff_shape[ax]) {
            return Err(LpcodecError::InvalidHeader("invalid per-slice DC axis"));
        }
        let c_len = eff_shape[ax];
        let mut dcs = Vec::with_capacity(c_len);
        let dc0 = read_dither_scalar_dc(reader)?;
        crate::header_audit::with_audit_mut(|a| {
            a.dither_nd_dc_perslice_hist[1] += 1;
            a.dither_scalar_dc_depth_hist[signed_bit_depth(dc0).min(64) as usize] += 1;
        });
        dcs.push(dc0);
        for _ in 1..c_len {
            let dq = read_signed_subexp(reader, 2, 64)?;
            crate::header_audit::with_audit_mut(|a| {
                a.dither_dq_depth_hist[signed_bit_depth(dq).min(64) as usize] += 1;
            });
            let next_dc = dcs
                .last()
                .unwrap()
                .checked_add(dq)
                .ok_or(LpcodecError::InvalidHeader("per-slice DC overflow"))?;
            dcs.push(next_dc);
        }
        (0, Some((ax, dcs)))
    } else {
        let sdc = read_dither_scalar_dc(reader)?;
        crate::header_audit::with_audit_mut(|a| {
            if can_ps_dc {
                a.dither_nd_dc_perslice_hist[0] += 1;
            }
            a.dither_scalar_dc_depth_hist[signed_bit_depth(sdc).min(64) as usize] += 1;
        });
        (sdc, None)
    };

    let mut pass0_outer_coefs: Vec<Ar2Coefs> = Vec::new();
    if opts.pass0_only_cascade && m >= 2 {
        for &ax_len in &eff_shape[..m - 1] {
            if ax_len >= 2 {
                if reader.read_bit()? {
                    pass0_outer_coefs.push(read_dither_ar2_q4(reader)?);
                } else {
                    pass0_outer_coefs.push(Ar2Coefs::default());
                }
            } else {
                pass0_outer_coefs.push(Ar2Coefs::default());
            }
        }
    }

    let research_ch = matches!(
        opts.lossy_channel_mode,
        LossyChannelMode::ResearchLossyChRef | LossyChannelMode::AdjacentOnly
    );
    let has_any_ext = reader.read_bit()?;
    let mut preds = Vec::with_capacity(m);
    for (a, &ax_len) in eff_shape.iter().enumerate() {
        if ax_len >= 2 {
            let can_ch =
                research_ch && a + 1 == m && m >= 2 && (2..=MAX_DITHER_CH_SLICES).contains(&ax_len);
            let active = reader.read_bit()?;
            if active {
                let is_ext = if has_any_ext {
                    reader.read_bit()?
                } else {
                    false
                };
                if is_ext {
                    let is_ch = if can_ch { reader.read_bit()? } else { false };
                    if is_ch {
                        let pairs = read_channel_refs(reader, ax_len, 4)?;
                        let cr = DitherChannelRefs::from_pairs(&pairs).ok_or(
                            LpcodecError::InvalidHeader("all-zero dither channel_ref"),
                        )?;
                        preds.push(DitherAxisPred::ChannelRef(cr));
                    } else {
                        let m_sh = (reader.read_bits(2)? as u8) + 1;
                        if m_sh > 3 {
                            return Err(LpcodecError::InvalidHeader("invalid EMA shift"));
                        }
                        preds.push(DitherAxisPred::Ema(m_sh));
                    }
                } else {
                    preds.push(DitherAxisPred::Ar2(read_dither_ar2_q4(reader)?));
                }
            } else {
                preds.push(DitherAxisPred::Zero);
            }
        } else {
            preds.push(DitherAxisPred::Zero);
        }
    }

    let eff_w_pos0 = reader.bits_read();
    crate::header_audit::with_audit_mut(|a| {
        a.sc_pred_param_bits += (eff_w_pos0 - b_pred0) as u64;
        for (&p, &ax_len) in preds.iter().zip(eff_shape.iter()) {
            if ax_len < 2 {
                continue;
            }
            match p {
                DitherAxisPred::Zero => a.dither_axis_pred_kind_hist[0] += 1,
                DitherAxisPred::Ar2(c) => {
                    a.dither_axis_pred_kind_hist[1] += 1;
                    *a.dither_ar2_pairs.entry((c.c1, c.c2)).or_insert(0) += 1;
                }
                DitherAxisPred::Ema(m_sh) => {
                    a.dither_axis_pred_kind_hist[2] += 1;
                    a.dither_ema_shift_hist[(m_sh as usize).min(3)] += 1;
                }
                DitherAxisPred::ChannelRef(_) => a.dither_axis_pred_kind_hist[3] += 1,
            }
        }
    });

    let (elem_slice_ref, elem_inner): (&[i64], usize) = if elem_scale.is_some() {
        if let Some((ax, ref dcs)) = dc_slice_info {
            (dcs.as_slice(), strides[ax])
        } else {
            (&[], 1)
        }
    } else {
        (&[], 1)
    };
    let dc_lookup = DcLookup {
        scalar: scalar_dc,
        slice_dcs: elem_slice_ref,
        slice_inner: elem_inner,
    };
    let (scale, is_elem_scaled) = if let Some(es) = elem_scale {
        match es {
            DitherElemScale::FloatQ4 { q4_levels, r0 } => (
                DitherScaleModel::FloatQ4PerElem {
                    q4_levels,
                    r0,
                    fine_dc: dc_lookup,
                },
                true,
            ),
            DitherElemScale::IntStep {
                dtype: dt,
                steps,
                d_vec,
            } => (
                DitherScaleModel::IntStepPerElem {
                    dtype: dt,
                    steps,
                    d_vec,
                    x_dc: dc_lookup,
                },
                true,
            ),
        }
    } else {
        (DitherScaleModel::UniformQ8, false)
    };

    let can_ps_rmode = can_dither_perslice_rmode(eff_shape, n);
    // Decode conditional `r_mode` prefix:
    // `0` -> Dense (2); `10` -> PIPE;
    // when `can_ps_rmode`: `110` -> PerSlice (3), `1110` -> SparseMask (1), `1111` -> AllZero (0);
    // else: `110` -> SparseMask (1), `111` -> AllZero (0).
    let decoded_rmode: u8 = if !reader.read_bit()? {
        2 // Dense
    } else if !reader.read_bit()? {
        4 // PIPE
    } else if can_ps_rmode {
        if !reader.read_bit()? {
            3 // PerSlice
        } else if !reader.read_bit()? {
            1 // SparseMask
        } else {
            0 // AllZero
        }
    } else if !reader.read_bit()? {
        1 // SparseMask
    } else {
        0 // AllZero
    };

    let mut q_vals = if decoded_rmode == 4 {
        let pipe_eff_w = read_dither_eff_w(reader)?;
        let pipe_khdr = k_header_bits(pipe_eff_w, 0);
        let tau = if !reader.read_bit()? {
            128u8
        } else {
            reader.read_bits(7)? as u8
        };
        let k_plen = pipe_len_k_for_n(n);
        let blen_pos0 = reader.bits_read();
        let bit_len0 = read_pipe_band_len(reader, k_plen)?;
        let bit_len1 = read_pipe_band_len(reader, k_plen)?;
        let bit_len2 = read_pipe_band_len(reader, k_plen)?;
        let blen_pos1 = reader.bits_read();
        let s0 = extract_substream_bytes(reader, bit_len0)?;
        let s1 = extract_substream_bytes(reader, bit_len1)?;
        let s2 = extract_substream_bytes(reader, bit_len2)?;
        let dec0 = PipeBandDecoder::new(&s0, bit_len0, pipe_eff_w, pipe_khdr)?;
        let dec1 = PipeBandDecoder::new(&s1, bit_len1, pipe_eff_w, pipe_khdr)?;
        let dec2 = PipeBandDecoder::new(&s2, bit_len2, pipe_eff_w, pipe_khdr)?;
        let band_hdr_bits = (dec0.hdr_bits() + dec1.hdr_bits() + dec2.hdr_bits()) as u64;
        let total_band_bits = (bit_len0 + bit_len1 + bit_len2) as u64;
        crate::header_audit::with_audit_mut(|a| {
            a.dither_rmode_hist[2] += 1;
            a.dither_effw_nonzero_hist[pipe_eff_w.min(64) as usize] += 1;
            a.dither_pipe_tau_hist[tau as usize] += 1;
            let logn = (usize::BITS - 1 - n.max(1).leading_zeros()).min(19) as usize;
            for bl in [bit_len0, bit_len1, bit_len2] {
                let d = (64 - (bl as u64).leading_zeros()).min(29) as usize;
                a.dither_pipe_len_depth_by_logn[logn][d] += 1;
            }
            a.dither_pipe_len_bits_spent += (blen_pos1 - blen_pos0) as u64;
            a.sc_entropy_hdr_bits += ((blen_pos1 - eff_w_pos0) as u64) + band_hdr_bits;
            a.sc_payload_bits += total_band_bits.saturating_sub(band_hdr_bits);
        });
        let mut decs = [dec0, dec1, dec2];
        let qv = inverse_dither_cond_with_preds(
            u_q8_perm,
            fg_valid,
            eff_shape,
            &preds,
            scale,
            |_idx, d_b, fn_b| {
                if d_b > tau {
                    Ok(0)
                } else {
                    decs[pipe_band_index(d_b)].next_residual(fn_b)
                }
            },
        )?;
        let [d0, d1, d2] = decs;
        d0.finish_exact()?;
        d1.finish_exact()?;
        d2.finish_exact()?;
        qv
    } else {
        let mut res = vec![0i64; n];
        match decoded_rmode {
            0 => {
                crate::header_audit::with_audit_mut(|a| {
                    a.dither_rmode_hist[0] += 1;
                    a.sc_entropy_hdr_bits += (reader.bits_read() - eff_w_pos0) as u64;
                });
            }
            1 => {
                let eff_w = read_dither_eff_w(reader)?;
                let k_hdr = k_header_bits(eff_w, 0);
                let bm0 = reader.bits_read();
                let nz_mask = decode_mask(reader, n, eff_shape)?;
                let bm1 = reader.bits_read();
                if nz_mask.len() != n {
                    return Err(LpcodecError::InvalidHeader("sparse dither mask mismatch"));
                }
                let k_nz = reader.read_bits(k_hdr)? as u32;
                let bk1 = reader.bits_read();
                if k_nz >= eff_w {
                    return Err(LpcodecError::InvalidHeader("k_nz out of range"));
                }
                for i in 0..n {
                    if fg_valid[i] && nz_mask[i] {
                        let ev = read_signed_subexp(reader, k_nz, eff_w)?;
                        res[i] = if ev >= 0 {
                            ev.checked_add(1)
                                .ok_or(LpcodecError::InvalidHeader("nonzero residual overflow"))?
                        } else {
                            ev
                        };
                    }
                }
                crate::header_audit::with_audit_mut(|a| {
                    a.dither_rmode_hist[1] += 1;
                    a.dither_effw_nonzero_hist[eff_w.min(64) as usize] += 1;
                    a.sc_entropy_hdr_bits += ((bm0 - eff_w_pos0) + (bk1 - bm1)) as u64;
                    a.sc_mask_and_dict_bits += (bm1 - bm0) as u64;
                    a.sc_payload_bits += (reader.bits_read() - bk1) as u64;
                });
            }
            2 => {
                let use_rice = reader.read_bit()?;
                let eff_w = read_dither_eff_w(reader)?;
                let k_hdr = k_header_bits(eff_w, 0);
                let k_dense = reader.read_bits(k_hdr)? as u32;
                let bk1 = reader.bits_read();
                if k_dense >= eff_w {
                    return Err(LpcodecError::InvalidHeader("k_dense out of range"));
                }
                for i in 0..n {
                    if fg_valid[i] {
                        res[i] = if use_rice {
                            read_rice_esc(reader, k_dense, eff_w)?
                        } else {
                            read_signed_subexp(reader, k_dense, eff_w)?
                        };
                    }
                }
                crate::header_audit::with_audit_mut(|a| {
                    a.dither_rmode_hist[if use_rice { 4 } else { 3 }] += 1;
                    a.dither_effw_nonzero_hist[eff_w.min(64) as usize] += 1;
                    a.sc_entropy_hdr_bits += (bk1 - eff_w_pos0) as u64;
                    a.sc_payload_bits += (reader.bits_read() - bk1) as u64;
                });
            }
            3 => {
                let eff_w = read_dither_eff_w(reader)?;
                let k_hdr = k_header_bits(eff_w, 0);
                if k_hdr == 0 {
                    return Err(LpcodecError::InvalidHeader("per-slice k invalid at eff_w=2"));
                }
                let ax = reader.read_bits(4)? as usize;
                if ax >= eff_shape.len() || !(2..=256).contains(&eff_shape[ax]) {
                    return Err(LpcodecError::InvalidHeader("invalid per-slice k axis"));
                }
                let c_len = eff_shape[ax];
                let inner = strides[ax];
                let is_r = reader.read_bit()?;
                let dk_w = (k_hdr + 1).max(2);
                let k0 = reader.read_bits(k_hdr)? as u32;
                if k0 >= eff_w {
                    return Err(LpcodecError::InvalidHeader("per-slice k0 out of range"));
                }
                let mut ks = Vec::with_capacity(c_len);
                ks.push(k0);
                for c in 1..c_len {
                    let changed = reader.read_bit()?;
                    let kc = if !changed {
                        ks[c - 1]
                    } else {
                        let dk = read_signed_subexp(reader, 1, dk_w)?;
                        let nxt = (ks[c - 1] as i64) + dk;
                        if nxt < 0 || nxt >= (eff_w as i64) {
                            return Err(LpcodecError::InvalidHeader(
                                "per-slice k delta out of range",
                            ));
                        }
                        nxt as u32
                    };
                    ks.push(kc);
                }
                let bk1 = reader.bits_read();
                for i in 0..n {
                    if fg_valid[i] {
                        let kc = ks[(i / inner) % c_len];
                        res[i] = if is_r {
                            read_rice_esc(reader, kc, eff_w)?
                        } else {
                            read_signed_subexp(reader, kc, eff_w)?
                        };
                    }
                }
                crate::header_audit::with_audit_mut(|a| {
                    a.dither_rmode_hist[if is_r { 6 } else { 5 }] += 1;
                    a.dither_effw_nonzero_hist[eff_w.min(64) as usize] += 1;
                    a.sc_entropy_hdr_bits += (bk1 - eff_w_pos0) as u64;
                    a.sc_payload_bits += (reader.bits_read() - bk1) as u64;
                });
            }
            _ => unreachable!(),
        }
        if opts.pass0_only_cascade && m >= 2 {
            for a in (0..(m - 1)).rev() {
                let axis_len = eff_shape[a];
                let coefs = pass0_outer_coefs[a];
                if axis_len < 2 || (coefs.c1 == 0 && coefs.c2 == 0) {
                    continue;
                }
                let a1 = stepdown_dither_ar2_q4(coefs);
                let inner = strides[a];
                let block = axis_len * inner;
                let outer = n / block;
                for o in 0..outer {
                    let base = o * block;
                    for t in 0..axis_len {
                        for j in 0..inner {
                            let idx = base + t * inner + j;
                            if fg_valid[idx] {
                                let pred =
                                    eval_axis_q4_at(&res, fg_valid, idx, t, inner, coefs, a1);
                                res[idx] = res[idx].wrapping_add(pred);
                            } else {
                                res[idx] = 0;
                            }
                        }
                    }
                }
            }
        }
        inverse_dither_cond_with_preds(u_q8_perm, fg_valid, eff_shape, &preds, scale, |idx, _, _| {
            Ok(res[idx])
        })?
    };

    if !is_elem_scaled {
        if let Some((ax, dcs)) = dc_slice_info {
            let c_len = eff_shape[ax];
            let inner = strides[ax];
            for i in 0..n {
                if fg_valid[i] {
                    let c = (i / inner) % c_len;
                    q_vals[i] = q_vals[i].wrapping_add(dcs[c]);
                }
            }
        } else if scalar_dc != 0 {
            for (q, &ok) in q_vals.iter_mut().zip(fg_valid.iter()) {
                if ok {
                    *q = q.wrapping_add(scalar_dc);
                }
            }
        }
    }
    Ok(q_vals)
}

/// Quantize a float sub-chunk with `FloatAbs` subtractive dithering, returning
/// `(scale_sub_bits, b_bits, q_orig, u_q8_orig, outlier_mask_orig, pt_words_orig)`.
pub fn quantize_subchunk_float_abs(
    raw_orig: &[u64],
    nodata_valid_orig: &[bool],
    bg_raw: Option<u64>,
    r64_orig: Option<&[u64]>,
    dtype: Dtype,
    base_max_err: f64,
    elem_max_err: Option<&[f64]>,
) -> Option<(u64, u32, Vec<i64>, Vec<i64>, Vec<bool>, Vec<u64>)> {
    let (scale_sub_bits, b_bits, step) = select_float_dither_scale(dtype, base_max_err)?;
    let n = raw_orig.len();
    let mut q_orig = vec![0i64; n];
    let mut u_q8_orig = vec![0i64; n];
    let mut outlier_orig = vec![false; n];
    let mut pt_words = Vec::new();
    let two_b_f64 = (1u64 << b_bits) as f64;

    for i in 0..n {
        if !nodata_valid_orig[i] {
            continue;
        }
        let r0 = raw_orig[i] & dtype.width_mask();
        if bg_raw == Some(r0) {
            continue;
        }
        let max_e = elem_max_err.map_or(base_max_err, |m| m[i]);
        if !raw_float_is_finite(dtype, r0) || !(max_e > 0.0) || !max_e.is_finite() {
            outlier_orig[i] = true;
            pt_words.push(r0);
            continue;
        }
        let x = raw_float_to_f64(dtype, r0);
        let r64 = r64_orig.map_or(1u64 << (b_bits - 1), |arr| arr[i]);
        let u_odd = if r64_orig.is_some() {
            dither_dyadic_odd(r64, b_bits)
        } else {
            0
        };
        let u_unit = (u_odd as f64) / (2.0 * two_b_f64);
        let qf = (x / step + u_unit).round();
        if !qf.is_finite() || qf.abs() > (MAX_FLOAT_ABS_Q - 2) as f64 {
            outlier_orig[i] = true;
            pt_words.push(r0);
            continue;
        }
        let q0 = qf as i64;
        let mut chosen_q = None;
        for cand_q in [q0, q0 - 1, q0 + 1] {
            let r_hat = if r64_orig.is_some() {
                float_abs_dither_recon(dtype, cand_q, scale_sub_bits, b_bits, r64)
            } else {
                soft_ieee_mul_i64(cand_q << (b_bits + 1), scale_sub_bits, dtype)
            };
            if float_abs_elem_within_bound(dtype, r0, r_hat, max_e) {
                chosen_q = Some(cand_q);
                break;
            }
        }
        if let Some(qc) = chosen_q {
            q_orig[i] = qc;
            u_q8_orig[i] = (u_odd * 128) >> b_bits;
        } else {
            outlier_orig[i] = true;
            pt_words.push(r0);
        }
    }
    Some((
        scale_sub_bits,
        b_bits,
        q_orig,
        u_q8_orig,
        outlier_orig,
        pt_words,
    ))
}

/// Helper to permute `(q, u_q8, outlier, nodata_valid)` into `plan.perm` and unpermute on decode.
#[inline]
pub fn permute_bools(src: &[bool], shape: &[usize], perm: &[usize]) -> Vec<bool> {
    permute_slice(src, shape, perm)
}

#[inline]
pub fn unpermute_u64(src: &[u64], shape: &[usize], perm: &[usize]) -> Vec<u64> {
    unpermute_slice(src, shape, perm)
}
