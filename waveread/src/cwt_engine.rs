use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Instant;

use rayon::prelude::*;
use surfboard::cwt::Complex64;
use surfboard::seq::COMPLEMENT;

pub const MORLET_LIMIT: f64 = 8.0;

const NODES: [f64; 8] = [
    0.09501250983763744,
    0.2816035507792589,
    0.4580167776572274,
    0.6178762444026438,
    0.7554044083550030,
    0.8656312023878318,
    0.9445750230732324,
    0.9894009349916499,
];

const WEIGHTS: [f64; 8] = [
    0.1894506104550685,
    0.1826034150449236,
    0.1691565193950025,
    0.1495959888165767,
    0.1246289712555339,
    0.0951585116824928,
    0.0622535239386479,
    0.0271524594117541,
];

pub fn morlet_integral(lower: f64, upper: f64, w0: f64) -> Complex64 {
    let lower = lower.max(-MORLET_LIMIT);
    let upper = upper.min(MORLET_LIMIT);
    if lower >= upper {
        return Complex64::ZERO;
    }
    let squared = w0 * w0;
    let norm_squared =
        -(-squared).exp_m1() + 2.0 * (-0.75 * squared).exp() * (-0.25 * squared).exp_m1();
    let norm = 1.0 / (std::f64::consts::PI.sqrt() * norm_squared).sqrt();
    let correction = (-0.5 * squared).exp();
    let segments = ((upper - lower) * 2.0).ceil() as usize;
    let step = (upper - lower) / segments as f64;
    let half_step = step * 0.5;
    let mut sum_re = 0.0f64;
    let mut sum_im = 0.0f64;

    for segment in 0..segments {
        let middle = lower + (segment as f64 + 0.5) * step;
        for k in 0..8 {
            let delta = NODES[k] * half_step;
            let left = middle - delta;
            let right = middle + delta;
            let el = (-0.5 * left * left).exp();
            let er = (-0.5 * right * right).exp();
            let wl = w0 * left;
            let wr = w0 * right;
            let (sl, cl) = wl.sin_cos();
            let (sr, cr) = wr.sin_cos();
            let term_re = el * (cl - correction) + er * (cr - correction);
            let term_im = -el * sl - er * sr;
            let w = WEIGHTS[k] * half_step;
            sum_re += w * term_re;
            sum_im += w * term_im;
        }
    }

    Complex64 {
        re: norm * sum_re,
        im: norm * sum_im,
    }
}

pub fn build_kernel(period: f64, w0: f64, radius: Option<usize>) -> Vec<Complex64> {
    let dilation = period * w0 / (2.0 * std::f64::consts::PI);
    let mut natural = (MORLET_LIMIT * dilation + 0.5).ceil() as usize;
    if let Some(r) = radius {
        natural = natural.min(r);
    }
    let len = 2 * natural + 1;
    let sqrt_d = dilation.sqrt();
    let mut kernel = Vec::with_capacity(len);
    for tap in 0..len {
        let disp = tap as f64 - natural as f64;
        let val = morlet_integral((disp - 0.5) / dilation, (disp + 0.5) / dilation, w0);
        kernel.push(Complex64 {
            re: sqrt_d * val.re,
            im: sqrt_d * val.im,
        });
    }
    kernel
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleSpacing {
    Log,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MappingMode {
    All6EnergySum,
    Bp,
    LowIntron,
    Canonical(usize),
}

impl MappingMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::All6EnergySum => "All 6 mappings (Σ|W|²)",
            Self::Bp => "bp (A=1, C=i, G=-i, T=-1)",
            Self::LowIntron => "low-intron (A=i, C=-i, G=-1, T=1)",
            Self::Canonical(0) => "Map 0 (1, i, -1, -i)",
            Self::Canonical(1) => "Map 1 (1, i, -i, -1)",
            Self::Canonical(2) => "Map 2 (1, -1, i, -i)",
            Self::Canonical(3) => "Map 3 (1, -1, -i, i)",
            Self::Canonical(4) => "Map 4 (1, -i, i, -1)",
            Self::Canonical(_) => "Map 5 (1, -i, -1, i)",
        }
    }

    pub const ALL: [Self; 9] = [
        Self::All6EnergySum,
        Self::Bp,
        Self::LowIntron,
        Self::Canonical(0),
        Self::Canonical(1),
        Self::Canonical(2),
        Self::Canonical(3),
        Self::Canonical(4),
        Self::Canonical(5),
    ];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueMode {
    Magnitude,
    Power,
    LogPower,
}

impl ValueMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Magnitude => "Magnitude |W|",
            Self::Power => "Power |W|²",
            Self::LogPower => "Log1p Power ln(1+|W|²)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CwtStrand {
    Forward,
    ReverseComplement,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolMode {
    Mean,
    Max,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CwtParams {
    pub period_min: f64,
    pub period_max: f64,
    pub num_scales: usize,
    pub spacing: ScaleSpacing,
    pub w0: f64,
    pub max_radius: Option<usize>,
    pub mapping: MappingMode,
    pub value_mode: ValueMode,
    pub strand: CwtStrand,
    pub pooling: PoolMode,
}

impl Default for CwtParams {
    fn default() -> Self {
        Self {
            period_min: 2.0,
            period_max: 32.0,
            num_scales: 32,
            spacing: ScaleSpacing::Log,
            w0: 6.0,
            max_radius: Some(512),
            mapping: MappingMode::All6EnergySum,
            value_mode: ValueMode::Magnitude,
            strand: CwtStrand::Forward,
            pooling: PoolMode::Mean,
        }
    }
}

impl CwtParams {
    pub fn periods(&self) -> Vec<f64> {
        let n = self.num_scales.clamp(1, 256);
        let p_min = self.period_min.clamp(1.0, 4096.0);
        let p_max = self.period_max.max(p_min).clamp(1.0, 4096.0);
        if n == 1 || (p_max - p_min).abs() < 1e-9 {
            return vec![p_min];
        }
        (0..n)
            .map(|i| {
                let frac = i as f64 / (n - 1) as f64;
                match self.spacing {
                    ScaleSpacing::Linear => p_min + (p_max - p_min) * frac,
                    ScaleSpacing::Log => (p_min.ln() + (p_max.ln() - p_min.ln()) * frac).exp(),
                }
            })
            .collect()
    }

    fn kernel_key(&self) -> (u64, u64, usize, ScaleSpacing, u64, Option<usize>) {
        (
            self.period_min.to_bits(),
            self.period_max.to_bits(),
            self.num_scales,
            self.spacing,
            self.w0.to_bits(),
            self.max_radius,
        )
    }
}

struct CachedKernel {
    period: f64,
    radius: usize,
    rev_re: Vec<f64>,
    rev_im: Vec<f64>,
    orig: Vec<Complex64>,
}

struct KernelCache {
    key: (u64, u64, usize, ScaleSpacing, u64, Option<usize>),
    kernels: Vec<CachedKernel>,
}

impl KernelCache {
    fn build(params: &CwtParams) -> Self {
        let periods = params.periods();
        let kernels: Vec<CachedKernel> = periods
            .into_par_iter()
            .map(|period| {
                let k = build_kernel(period, params.w0, params.max_radius);
                let radius = k.len() / 2;
                let rev_re = k.iter().rev().map(|c| c.re).collect();
                let rev_im = k.iter().rev().map(|c| c.im).collect();
                CachedKernel {
                    period,
                    radius,
                    rev_re,
                    rev_im,
                    orig: k,
                }
            })
            .collect();
        Self {
            key: params.kernel_key(),
            kernels,
        }
    }
}

pub fn fft_radix2(buf: &mut [Complex64], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }

    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * 2.0 * std::f64::consts::PI / len as f64;
        let (w_sin, w_cos) = angle.sin_cos();
        let mut start = 0usize;
        while start < n {
            let mut wr = 1.0f64;
            let mut wi = 0.0f64;
            for k in 0..half {
                let u = buf[start + k];
                let v = buf[start + k + half];
                let tr = wr * v.re - wi * v.im;
                let ti = wr * v.im + wi * v.re;
                buf[start + k] = Complex64 {
                    re: u.re + tr,
                    im: u.im + ti,
                };
                buf[start + k + half] = Complex64 {
                    re: u.re - tr,
                    im: u.im - ti,
                };
                let next_wr = wr * w_cos - wi * w_sin;
                wi = wr * w_sin + wi * w_cos;
                wr = next_wr;
            }
            start += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / n as f64;
        for c in buf.iter_mut() {
            c.re *= inv_n;
            c.im *= inv_n;
        }
    }
}

#[inline]
fn eval_buckets_direct(
    codes: &[u8],
    pos0: i64,
    strand: CwtStrand,
    k: &CachedKernel,
) -> ([f64; 4], [f64; 4]) {
    let len = codes.len() as i64;
    let r = k.radius as i64;
    let mut re = [0.0f64; 5];
    let mut im = [0.0f64; 5];

    match strand {
        CwtStrand::Forward => {
            if pos0 >= r && pos0 + r < len {
                let start = (pos0 - r) as usize;
                let slice = &codes[start..start + k.rev_re.len()];
                for i in 0..slice.len() {
                    let b = unsafe { *slice.get_unchecked(i) } as usize;
                    re[b] += unsafe { *k.rev_re.get_unchecked(i) };
                    im[b] += unsafe { *k.rev_im.get_unchecked(i) };
                }
            } else {
                let base_start = pos0 - r;
                let lo = (-base_start).max(0) as usize;
                let hi = (len - base_start).min(k.rev_re.len() as i64).max(0) as usize;
                for i in lo..hi {
                    let idx = (base_start + i as i64) as usize;
                    let b = codes[idx] as usize;
                    re[b] += k.rev_re[i];
                    im[b] += k.rev_im[i];
                }
            }
        }
        CwtStrand::ReverseComplement => {
            let base_start = pos0 - r;
            let lo = (-base_start).max(0) as usize;
            let hi = (len - base_start).min(k.orig.len() as i64).max(0) as usize;
            for i in lo..hi {
                let idx = (base_start + i as i64) as usize;
                let b = COMPLEMENT[codes[idx] as usize] as usize;
                re[b] += k.orig[i].re;
                im[b] += k.orig[i].im;
            }
        }
    }

    ([re[0], re[1], re[2], re[3]], [im[0], im[1], im[2], im[3]])
}

#[inline]
fn combine_buckets(re: [f64; 4], im: [f64; 4], mapping: MappingMode, value_mode: ValueMode) -> f32 {
    let energy = match mapping {
        MappingMode::All6EnergySum => {
            let r0 = re[0] - im[1] - re[2] + im[3];
            let i0 = im[0] + re[1] - im[2] - re[3];
            let r1 = re[0] - im[1] + im[2] - re[3];
            let i1 = im[0] + re[1] - re[2] - im[3];
            let r2 = re[0] - re[1] - im[2] + im[3];
            let i2 = im[0] - im[1] + re[2] - re[3];
            let r3 = re[0] - re[1] + im[2] - im[3];
            let i3 = im[0] - im[1] - re[2] + re[3];
            let r4 = re[0] + im[1] - im[2] - re[3];
            let i4 = im[0] - re[1] + re[2] - im[3];
            let r5 = re[0] + im[1] - re[2] - im[3];
            let i5 = im[0] - re[1] - im[2] + re[3];
            (r0 * r0
                + i0 * i0
                + r1 * r1
                + i1 * i1
                + r2 * r2
                + i2 * i2
                + r3 * r3
                + i3 * i3
                + r4 * r4
                + i4 * i4
                + r5 * r5
                + i5 * i5)
                / 6.0
        }
        MappingMode::Bp => {
            let r = re[0] - im[1] + im[2] - re[3];
            let i = im[0] + re[1] - re[2] - im[3];
            r * r + i * i
        }
        MappingMode::LowIntron => {
            let r = -im[0] + im[1] - re[2] + re[3];
            let i = re[0] - re[1] - im[2] + im[3];
            r * r + i * i
        }
        MappingMode::Canonical(col) => {
            let (r, i) = match col {
                0 => (re[0] - im[1] - re[2] + im[3], im[0] + re[1] - im[2] - re[3]),
                1 => (re[0] - im[1] + im[2] - re[3], im[0] + re[1] - re[2] - im[3]),
                2 => (re[0] - re[1] - im[2] + im[3], im[0] - im[1] + re[2] - re[3]),
                3 => (re[0] - re[1] + im[2] - im[3], im[0] - im[1] - re[2] + re[3]),
                4 => (re[0] + im[1] - im[2] - re[3], im[0] - re[1] + re[2] - im[3]),
                _ => (re[0] + im[1] - re[2] - im[3], im[0] - re[1] - im[2] + re[3]),
            };
            r * r + i * i
        }
    };

    match value_mode {
        ValueMode::Magnitude => energy.sqrt() as f32,
        ValueMode::Power => energy as f32,
        ValueMode::LogPower => energy.ln_1p() as f32,
    }
}

fn compute_scale_row(
    codes: &[u8],
    view_start: f64,
    view_end: f64,
    width_px: usize,
    k: &CachedKernel,
    params: &CwtParams,
    is_preview: bool,
) -> Vec<f32> {
    let mut row = vec![0.0f32; width_px];
    if width_px == 0 || codes.is_empty() || view_end <= view_start {
        return row;
    }

    let span_bp = view_end - view_start;
    let bp_per_px = span_bp / width_px as f64;
    let win_start0 = (view_start.floor() as i64 - 1).max(0);
    let win_end0 = (view_end.ceil() as i64).min(codes.len() as i64);
    let win_len = (win_end0 - win_start0).max(0) as usize;

    let dense_limit = if is_preview { 4_096 } else { 16_384 };
    if win_len > 0 && win_len <= dense_limit {
        let per_base: Vec<f32> = if k.radius <= 64 {
            (0..win_len)
                .map(|i| {
                    let pos0 = win_start0 + i as i64;
                    let (re, im) = eval_buckets_direct(codes, pos0, params.strand, k);
                    combine_buckets(re, im, params.mapping, params.value_mode)
                })
                .collect()
        } else {
            eval_window_fft(codes, win_start0, win_len, k, params)
        };

        for col in 0..width_px {
            let c_start = view_start + col as f64 * bp_per_px;
            let c_end = c_start + bp_per_px;
            let lo =
                ((c_start.floor() as i64 - 1) - win_start0).clamp(0, win_len as i64 - 1) as usize;
            let hi = ((c_end.ceil() as i64 - 1) - win_start0).clamp(lo as i64, win_len as i64 - 1)
                as usize;
            if lo == hi {
                row[col] = per_base[lo];
            } else {
                match params.pooling {
                    PoolMode::Mean => {
                        let sum: f32 = per_base[lo..=hi].iter().sum();
                        row[col] = sum / (hi - lo + 1) as f32;
                    }
                    PoolMode::Max => {
                        row[col] = per_base[lo..=hi]
                            .iter()
                            .copied()
                            .fold(f32::NEG_INFINITY, f32::max);
                    }
                }
            }
        }
        return row;
    }

    let sub_samples = if is_preview { 1usize } else { 3usize };
    let seq_len = codes.len() as i64;
    for col in 0..width_px {
        let mut acc = match params.pooling {
            PoolMode::Mean => 0.0f32,
            PoolMode::Max => f32::NEG_INFINITY,
        };
        let mut cnt = 0usize;
        for s in 0..sub_samples {
            let frac = (s as f64 + 0.5) / sub_samples as f64;
            let bp = view_start + (col as f64 + frac) * bp_per_px;
            let pos0 = (bp.floor() as i64 - 1).clamp(0, seq_len - 1);
            let (re, im) = eval_buckets_direct(codes, pos0, params.strand, k);
            let val = combine_buckets(re, im, params.mapping, params.value_mode);
            match params.pooling {
                PoolMode::Mean => acc += val,
                PoolMode::Max => acc = acc.max(val),
            }
            cnt += 1;
        }
        row[col] = match params.pooling {
            PoolMode::Mean => {
                if cnt > 0 {
                    acc / cnt as f32
                } else {
                    0.0
                }
            }
            PoolMode::Max => {
                if cnt > 0 {
                    acc
                } else {
                    0.0
                }
            }
        };
    }
    row
}

fn eval_window_fft(
    codes: &[u8],
    win_start0: i64,
    win_len: usize,
    k: &CachedKernel,
    params: &CwtParams,
) -> Vec<f32> {
    let r = k.radius;
    let seg_start = win_start0 - r as i64;
    let seg_len = win_len + 2 * r;
    let n_fft = (seg_len + k.orig.len()).next_power_of_two();
    let seq_len = codes.len() as i64;

    let mut k_fft = vec![Complex64::ZERO; n_fft];
    match params.strand {
        CwtStrand::Forward => {
            for (i, &c) in k.orig.iter().enumerate() {
                k_fft[i] = c;
            }
        }
        CwtStrand::ReverseComplement => {
            for i in 0..k.orig.len() {
                k_fft[i] = Complex64 {
                    re: k.rev_re[i],
                    im: k.rev_im[i],
                };
            }
        }
    }
    fft_radix2(&mut k_fft, false);

    let mut conv_re = vec![[0.0f64; 4]; win_len];
    let mut conv_im = vec![[0.0f64; 4]; win_len];
    let mut sig = vec![Complex64::ZERO; n_fft];

    for base in 0u8..4u8 {
        sig.fill(Complex64::ZERO);
        for i in 0..seg_len {
            let g_idx = seg_start + i as i64;
            if g_idx >= 0 && g_idx < seq_len {
                let raw = codes[g_idx as usize];
                let oriented = match params.strand {
                    CwtStrand::Forward => raw,
                    CwtStrand::ReverseComplement => COMPLEMENT[raw as usize],
                };
                if oriented == base {
                    sig[i].re = 1.0;
                }
            }
        }
        fft_radix2(&mut sig, false);
        for i in 0..n_fft {
            let a = sig[i];
            let b = k_fft[i];
            sig[i] = Complex64 {
                re: a.re * b.re - a.im * b.im,
                im: a.re * b.im + a.im * b.re,
            };
        }
        fft_radix2(&mut sig, true);
        let b_idx = base as usize;
        for i in 0..win_len {
            let c = sig[i + 2 * r];
            conv_re[i][b_idx] = c.re;
            conv_im[i][b_idx] = c.im;
        }
    }

    (0..win_len)
        .map(|i| combine_buckets(conv_re[i], conv_im[i], params.mapping, params.value_mode))
        .collect()
}

pub struct RenderRequest {
    pub generation: u64,
    pub seqid: String,
    pub codes: Arc<Vec<u8>>,
    pub view_start: f64,
    pub view_end: f64,
    pub width_px: usize,
    pub params: CwtParams,
    pub is_preview: bool,
}

pub struct RenderResult {
    pub generation: u64,
    pub seqid: String,
    pub view_start: f64,
    pub view_end: f64,
    pub width_px: usize,
    pub height_scales: usize,
    pub periods: Vec<f64>,

    pub values: Vec<f32>,
    pub v_min: f32,
    pub v_max: f32,
    pub p01: f32,
    pub p99: f32,
    pub is_preview: bool,
    pub compute_ms: f32,
}

pub fn compute_cwt_grid(
    codes: &[u8],
    view_start: f64,
    view_end: f64,
    width_px: usize,
    params: &CwtParams,
    is_preview: bool,
    cancel_gen: Option<(&AtomicU64, u64)>,
) -> Option<RenderResult> {
    let cache = KernelCache::build(params);
    compute_cwt_grid_with_cache(
        codes,
        String::new(),
        view_start,
        view_end,
        width_px,
        params,
        is_preview,
        &cache,
        cancel_gen,
    )
}

#[allow(clippy::too_many_arguments)]
fn compute_cwt_grid_with_cache(
    codes: &[u8],
    seqid: String,
    view_start: f64,
    view_end: f64,
    width_px: usize,
    params: &CwtParams,
    is_preview: bool,
    cache: &KernelCache,
    cancel_gen: Option<(&AtomicU64, u64)>,
) -> Option<RenderResult> {
    let t0 = Instant::now();
    let height_scales = cache.kernels.len();
    let rows: Vec<Option<Vec<f32>>> = cache
        .kernels
        .par_iter()
        .map(|k| {
            if let Some((latest, generation)) = cancel_gen {
                if latest.load(Ordering::Relaxed) != generation {
                    return None;
                }
            }
            Some(compute_scale_row(
                codes, view_start, view_end, width_px, k, params, is_preview,
            ))
        })
        .collect();

    if rows.iter().any(|r| r.is_none()) {
        return None;
    }

    let mut values = Vec::with_capacity(height_scales * width_px);
    for r in rows {
        values.extend_from_slice(&r.unwrap());
    }

    let (v_min, v_max, p01, p99) = compute_stats(&values);
    let periods = cache.kernels.iter().map(|k| k.period).collect();
    let generation = cancel_gen.map(|(_, g)| g).unwrap_or(0);

    Some(RenderResult {
        generation,
        seqid,
        view_start,
        view_end,
        width_px,
        height_scales,
        periods,
        values,
        v_min,
        v_max,
        p01,
        p99,
        is_preview,
        compute_ms: t0.elapsed().as_secs_f32() * 1000.0,
    })
}

fn compute_stats(values: &[f32]) -> (f32, f32, f32, f32) {
    let mut finite: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return (0.0, 1.0, 0.0, 1.0);
    }
    finite.sort_unstable_by(|a, b| a.total_cmp(b));
    let n = finite.len();
    let v_min = finite[0];
    let v_max = finite[n - 1];
    let p01 = finite[(n as f64 * 0.01) as usize];
    let p99 = finite[((n as f64 * 0.99) as usize).min(n - 1)];
    (v_min, v_max, p01, p99)
}

pub struct CwtWorker {
    tx: mpsc::Sender<RenderRequest>,
    rx: mpsc::Receiver<RenderResult>,
    latest_gen: Arc<AtomicU64>,
}

impl CwtWorker {
    pub fn spawn(egui_ctx: eframe::egui::Context) -> Self {
        let (req_tx, req_rx) = mpsc::channel::<RenderRequest>();
        let (res_tx, res_rx) = mpsc::channel::<RenderResult>();
        let latest_gen = Arc::new(AtomicU64::new(0));
        let latest_for_thread = Arc::clone(&latest_gen);

        thread::spawn(move || {
            let mut cache: Option<KernelCache> = None;
            while let Ok(mut req) = req_rx.recv() {
                while let Ok(newer) = req_rx.try_recv() {
                    req = newer;
                }
                if latest_for_thread.load(Ordering::Relaxed) != req.generation {
                    continue;
                }

                let key = req.params.kernel_key();
                if cache.as_ref().map(|c| c.key) != Some(key) {
                    cache = Some(KernelCache::build(&req.params));
                }
                let Some(ref k_cache) = cache else {
                    continue;
                };

                if let Some(result) = compute_cwt_grid_with_cache(
                    &req.codes,
                    req.seqid,
                    req.view_start,
                    req.view_end,
                    req.width_px,
                    &req.params,
                    req.is_preview,
                    k_cache,
                    Some((&latest_for_thread, req.generation)),
                ) {
                    if res_tx.send(result).is_ok() {
                        egui_ctx.request_repaint();
                    }
                }
            }
        });

        Self {
            tx: req_tx,
            rx: res_rx,
            latest_gen,
        }
    }

    pub fn submit(&self, mut req: RenderRequest) -> u64 {
        let generation = self.latest_gen.fetch_add(1, Ordering::Relaxed) + 1;
        req.generation = generation;
        let _ = self.tx.send(req);
        generation
    }

    pub fn try_recv_latest(&self) -> Option<RenderResult> {
        let mut latest = None;
        while let Ok(res) = self.rx.try_recv() {
            latest = Some(res);
        }
        latest
    }
}
