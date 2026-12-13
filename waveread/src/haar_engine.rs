use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Instant;

use rayon::prelude::*;
pub use surfboard::haar::HaarComponent;
use surfboard::haar::{Complex64, MAPPINGS, build_haar_dwt_approx, build_haar_dwt_detail};
use surfboard::seq::COMPLEMENT;

pub fn build_haar_kernel(half_width: usize, component: HaarComponent) -> Vec<Complex64> {
    let hw = half_width.max(1);
    match component {
        HaarComponent::Detail => build_haar_dwt_detail(hw),
        HaarComponent::Approx => build_haar_dwt_approx(hw),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MappingMode {
    All6EnergySum,
    Canonical(usize),
}

impl MappingMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::All6EnergySum => "All 6 mappings (mean |W|²)",
            Self::Canonical(0) => "Map 0 (A=1, C=i, G=-1, T=-i)",
            Self::Canonical(1) => "Map 1 (A=1, C=i, G=-i, T=-1)",
            Self::Canonical(2) => "Map 2 (A=1, C=-1, G=i, T=-i)",
            Self::Canonical(3) => "Map 3 (A=1, C=-1, G=-i, T=i)",
            Self::Canonical(4) => "Map 4 (A=1, C=-i, G=i, T=-1)",
            Self::Canonical(_) => "Map 5 (A=1, C=-i, G=-1, T=i)",
        }
    }

    pub const ALL: [Self; 7] = [
        Self::All6EnergySum,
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
    Energy,
    Magnitude,
    LogPower,
    Phase,
}

impl ValueMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Energy => "Energy |W|²",
            Self::Magnitude => "Magnitude |W|",
            Self::LogPower => "Log1p Power ln(1+|W|²)",
            Self::Phase => "Phase arg(W)",
        }
    }

    pub const ALL: [Self; 4] = [Self::Energy, Self::Magnitude, Self::LogPower, Self::Phase];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HaarStrand {
    Forward,
    ReverseComplement,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolMode {
    Mean,
    Max,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HaarParams {
    pub levels: usize,
    pub component: HaarComponent,
    pub mapping: MappingMode,
    pub value_mode: ValueMode,
    pub strand: HaarStrand,
    pub pooling: PoolMode,
}

impl Default for HaarParams {
    fn default() -> Self {
        Self {
            levels: 6,
            component: HaarComponent::Detail,
            mapping: MappingMode::All6EnergySum,
            value_mode: ValueMode::Energy,
            strand: HaarStrand::Forward,
            pooling: PoolMode::Mean,
        }
    }
}

impl HaarParams {
    pub fn half_widths(&self) -> Vec<usize> {
        let levels = self.levels.clamp(1, 16);
        (0..levels).map(|j| 1usize << j).collect()
    }

    pub fn periods(&self) -> Vec<f64> {
        self.half_widths()
            .into_iter()
            .map(|h| (2 * h) as f64)
            .collect()
    }
}

#[inline]
fn count_bases_range(codes: &[u8], strand: HaarStrand, start: usize, len: usize) -> [f64; 4] {
    let n = codes.len();
    let mut cnt = [0.0f64; 4];
    if start >= n || len == 0 {
        return cnt;
    }
    let end = (start + len).min(n);
    match strand {
        HaarStrand::Forward => {
            for &b in &codes[start..end] {
                if (b as usize) < 4 {
                    cnt[b as usize] += 1.0;
                }
            }
        }
        HaarStrand::ReverseComplement => {
            for idx in start..end {
                let b = COMPLEMENT[codes[n - 1 - idx] as usize];
                if (b as usize) < 4 {
                    cnt[b as usize] += 1.0;
                }
            }
        }
    }
    cnt
}

#[inline]
fn eval_block_buckets(
    codes: &[u8],
    strand: HaarStrand,
    block_idx: usize,
    half_width: usize,
    component: HaarComponent,
) -> ([f64; 4], [f64; 4]) {
    let s = 2 * half_width;
    let q = (half_width / 2).max(1);
    let val = 1.0 / (4.0 * half_width as f64).sqrt();

    let a_start = block_idx * s;
    let b_start = q + block_idx * s;

    let mut re = [0.0f64; 4];
    let mut im = [0.0f64; 4];

    match component {
        HaarComponent::Approx => {
            let ca = count_bases_range(codes, strand, a_start, s);
            let cb = count_bases_range(codes, strand, b_start, s);
            for b in 0..4 {
                re[b] = ca[b] * val;
                im[b] = cb[b] * val;
            }
        }
        HaarComponent::Detail => {
            let ca_lo = count_bases_range(codes, strand, a_start, half_width);
            let ca_hi = count_bases_range(codes, strand, a_start + half_width, half_width);
            let cb_lo = count_bases_range(codes, strand, b_start, half_width);
            let cb_hi = count_bases_range(codes, strand, b_start + half_width, half_width);
            for b in 0..4 {
                re[b] = (ca_lo[b] - ca_hi[b]) * val;
                im[b] = (cb_lo[b] - cb_hi[b]) * val;
            }
        }
    }

    (re, im)
}

#[inline]
fn eval_mapping_complex(re: [f64; 4], im: [f64; 4], col: usize) -> (f64, f64) {
    let col = col.min(5);
    let mut w_re = 0.0f64;
    let mut w_im = 0.0f64;
    for b in 0..4 {
        let m = MAPPINGS[b][col];
        w_re += re[b] * m.re - im[b] * m.im;
        w_im += re[b] * m.im + im[b] * m.re;
    }
    (w_re, w_im)
}

#[inline]
fn combine_buckets(re: [f64; 4], im: [f64; 4], mapping: MappingMode, value_mode: ValueMode) -> f32 {
    if value_mode == ValueMode::Phase {
        let col = match mapping {
            MappingMode::Canonical(c) => c.min(5),
            MappingMode::All6EnergySum => 0,
        };
        let (w_re, w_im) = eval_mapping_complex(re, im, col);
        let energy = w_re * w_re + w_im * w_im;
        return if energy > 1e-12 {
            w_im.atan2(w_re) as f32
        } else {
            f32::NAN
        };
    }

    let energy = match mapping {
        MappingMode::All6EnergySum => {
            let mut sum = 0.0f64;
            for col in 0..6 {
                let (w_re, w_im) = eval_mapping_complex(re, im, col);
                sum += w_re * w_re + w_im * w_im;
            }
            sum / 6.0
        }
        MappingMode::Canonical(col) => {
            let (w_re, w_im) = eval_mapping_complex(re, im, col);
            w_re * w_re + w_im * w_im
        }
    };

    match value_mode {
        ValueMode::Energy => energy as f32,
        ValueMode::Magnitude => energy.sqrt() as f32,
        ValueMode::LogPower => energy.ln_1p() as f32,
        ValueMode::Phase => unreachable!(),
    }
}

#[inline]
fn eval_block_value(codes: &[u8], block_idx: usize, half_width: usize, params: &HaarParams) -> f32 {
    let (re, im) = eval_block_buckets(
        codes,
        params.strand,
        block_idx,
        half_width,
        params.component,
    );
    combine_buckets(re, im, params.mapping, params.value_mode)
}

#[inline]
fn oriented_pos(pos0: usize, seq_len: usize, strand: HaarStrand) -> usize {
    match strand {
        HaarStrand::Forward => pos0,
        HaarStrand::ReverseComplement => seq_len - 1 - pos0,
    }
}

fn compute_scale_row(
    codes: &[u8],
    view_start: f64,
    view_end: f64,
    width_px: usize,
    half_width: usize,
    params: &HaarParams,
    is_preview: bool,
) -> Vec<f32> {
    let mut row = vec![0.0f32; width_px];
    let n = codes.len();
    if width_px == 0 || n == 0 || view_end <= view_start {
        return row;
    }

    let s = 2 * half_width;
    let span_bp = view_end - view_start;
    let bp_per_px = span_bp / width_px as f64;
    let win_start0 = (view_start.floor() as i64 - 1).clamp(0, n as i64 - 1) as usize;
    let win_end0 = (view_end.ceil() as i64).clamp(win_start0 as i64 + 1, n as i64) as usize;
    let win_len = win_end0 - win_start0;

    let dense_limit = if is_preview { 16_384 } else { 65_536 };
    if win_len <= dense_limit {
        let o0 = oriented_pos(win_start0, n, params.strand);
        let o1 = oriented_pos(win_end0 - 1, n, params.strand);
        let k_min = o0.min(o1) / s;
        let k_max = o0.max(o1) / s;
        let block_vals: Vec<f32> = (k_min..=k_max)
            .map(|k| eval_block_value(codes, k, half_width, params))
            .collect();

        for (col, slot) in row.iter_mut().enumerate().take(width_px) {
            let c_start = view_start + col as f64 * bp_per_px;
            let c_end = c_start + bp_per_px;
            let lo =
                (c_start.floor() as i64 - 1).clamp(win_start0 as i64, win_end0 as i64 - 1) as usize;
            let hi = (c_end.ceil() as i64 - 2).clamp(lo as i64, win_end0 as i64 - 1) as usize;

            let mut acc = match params.pooling {
                PoolMode::Mean => 0.0f32,
                PoolMode::Max => f32::NEG_INFINITY,
            };
            let mut cnt = 0usize;
            for pos0 in lo..=hi {
                let k = oriented_pos(pos0, n, params.strand) / s;
                let v = block_vals[k - k_min];
                if v.is_finite() {
                    match params.pooling {
                        PoolMode::Mean => acc += v,
                        PoolMode::Max => acc = acc.max(v),
                    }
                    cnt += 1;
                }
            }
            *slot = if cnt > 0 {
                match params.pooling {
                    PoolMode::Mean => acc / cnt as f32,
                    PoolMode::Max => acc,
                }
            } else if params.value_mode == ValueMode::Phase {
                f32::NAN
            } else {
                0.0
            };
        }
        return row;
    }

    let sub_samples = if is_preview { 1usize } else { 3usize };
    let seq_len = n as i64;
    for (col, slot) in row.iter_mut().enumerate().take(width_px) {
        let mut acc = match params.pooling {
            PoolMode::Mean => 0.0f32,
            PoolMode::Max => f32::NEG_INFINITY,
        };
        let mut cnt = 0usize;
        for sample in 0..sub_samples {
            let frac = (sample as f64 + 0.5) / sub_samples as f64;
            let bp = view_start + (col as f64 + frac) * bp_per_px;
            let pos0 = (bp.floor() as i64 - 1).clamp(0, seq_len - 1) as usize;
            let k = oriented_pos(pos0, n, params.strand) / s;
            let v = eval_block_value(codes, k, half_width, params);
            if v.is_finite() {
                match params.pooling {
                    PoolMode::Mean => acc += v,
                    PoolMode::Max => acc = acc.max(v),
                }
                cnt += 1;
            }
        }
        *slot = if cnt > 0 {
            match params.pooling {
                PoolMode::Mean => acc / cnt as f32,
                PoolMode::Max => acc,
            }
        } else if params.value_mode == ValueMode::Phase {
            f32::NAN
        } else {
            0.0
        };
    }
    row
}

pub struct RenderRequest {
    pub generation: u64,
    pub seqid: String,
    pub codes: Arc<Vec<u8>>,
    pub view_start: f64,
    pub view_end: f64,
    pub width_px: usize,
    pub params: HaarParams,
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

pub fn compute_haar_grid(
    codes: &[u8],
    view_start: f64,
    view_end: f64,
    width_px: usize,
    params: &HaarParams,
    is_preview: bool,
    cancel_gen: Option<(&AtomicU64, u64)>,
) -> Option<RenderResult> {
    compute_haar_grid_for_seqid(
        codes,
        String::new(),
        view_start,
        view_end,
        width_px,
        params,
        is_preview,
        cancel_gen,
    )
}

#[allow(clippy::too_many_arguments)]
fn compute_haar_grid_for_seqid(
    codes: &[u8],
    seqid: String,
    view_start: f64,
    view_end: f64,
    width_px: usize,
    params: &HaarParams,
    is_preview: bool,
    cancel_gen: Option<(&AtomicU64, u64)>,
) -> Option<RenderResult> {
    let t0 = Instant::now();
    let half_widths = params.half_widths();
    let height_scales = half_widths.len();
    let rows: Vec<Option<Vec<f32>>> = half_widths
        .par_iter()
        .map(|&hw| {
            if let Some((latest, generation)) = cancel_gen
                && latest.load(Ordering::Relaxed) != generation
            {
                return None;
            }
            Some(compute_scale_row(
                codes, view_start, view_end, width_px, hw, params, is_preview,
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
    let periods = half_widths.iter().map(|&h| (2 * h) as f64).collect();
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

pub struct HaarWorker {
    tx: mpsc::Sender<RenderRequest>,
    rx: mpsc::Receiver<RenderResult>,
    latest_gen: Arc<AtomicU64>,
}

impl HaarWorker {
    pub fn spawn(egui_ctx: eframe::egui::Context) -> Self {
        let (req_tx, req_rx) = mpsc::channel::<RenderRequest>();
        let (res_tx, res_rx) = mpsc::channel::<RenderResult>();
        let latest_gen = Arc::new(AtomicU64::new(0));
        let latest_for_thread = Arc::clone(&latest_gen);

        thread::spawn(move || {
            while let Ok(mut req) = req_rx.recv() {
                while let Ok(newer) = req_rx.try_recv() {
                    req = newer;
                }
                if latest_for_thread.load(Ordering::Relaxed) != req.generation {
                    continue;
                }

                if let Some(result) = compute_haar_grid_for_seqid(
                    &req.codes,
                    req.seqid,
                    req.view_start,
                    req.view_end,
                    req.width_px,
                    &req.params,
                    req.is_preview,
                    Some((&latest_for_thread, req.generation)),
                ) && res_tx.send(result).is_ok()
                {
                    egui_ctx.request_repaint();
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
