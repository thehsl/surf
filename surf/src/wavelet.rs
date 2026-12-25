use std::f64::consts::PI;

use num_complex::Complex64;
use rayon::prelude::*;

use crate::mapping::{MappingMode, ortho_base};
use crate::seq::PackedSeq;

pub const DEFAULT_SCALES: [usize; 6] = [4, 8, 16, 32, 64, 128];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WindowFn {
    #[default]
    Boxcar,
    Hann,
}

impl WindowFn {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "boxcar" => Some(Self::Boxcar),
            "hann" => Some(Self::Hann),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Boxcar => "boxcar",
            Self::Hann => "hann",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaveletConfig {
    pub scales: Vec<usize>,
    pub hop: usize,
    pub window_fn: WindowFn,
    pub mapping: MappingMode,
}

impl Default for WaveletConfig {
    fn default() -> Self {
        let scales = DEFAULT_SCALES.to_vec();
        let hop = scales.iter().copied().max().unwrap_or(2) / 2;
        Self {
            scales,
            hop,
            window_fn: WindowFn::Boxcar,
            mapping: MappingMode::All,
        }
    }
}

impl WaveletConfig {
    #[inline]
    pub fn max_window(&self) -> usize {
        self.scales.iter().copied().max().unwrap_or(0)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.scales.is_empty() {
            return Err("scales must be non-empty".into());
        }
        for &w in &self.scales {
            if w < 2 {
                return Err(format!("scale must be >= 2: {w}"));
            }
            if matches!(self.window_fn, WindowFn::Hann) && w < 3 {
                return Err(format!("hann window requires scale >= 3: {w}"));
            }
        }
        if self.hop == 0 {
            return Err("hop size must be >= 1".into());
        }
        Ok(())
    }
}

pub fn one_cycle_wavelet(w: usize, window_fn: WindowFn) -> Result<Vec<Complex64>, String> {
    if w < 2 {
        return Err(format!("scale must be >= 2: {w}"));
    }
    let wf = w as f64;
    let center = (wf - 1.0) / 2.0;
    let mut win = Vec::with_capacity(w);
    let mut carrier = Vec::with_capacity(w);
    let mut win_sum = 0.0f64;
    let mut weighted_sum = Complex64::new(0.0, 0.0);
    for k in 0..w {
        let h = match window_fn {
            WindowFn::Boxcar => 1.0,
            WindowFn::Hann => 0.5 * (1.0 - (2.0 * PI * (k as f64) / (wf - 1.0)).cos()),
        };
        let n = k as f64 - center;
        let angle = -2.0 * PI * n / wf;
        let phi = Complex64::new(angle.cos(), angle.sin());
        win.push(h);
        carrier.push(phi);
        win_sum += h;
        weighted_sum += phi * h;
    }
    if win_sum <= 0.0 {
        return Err(format!(
            "window {} has zero sum at scale {w}",
            window_fn.as_str()
        ));
    }
    let mean = weighted_sum / win_sum;
    let mut psi = Vec::with_capacity(w);
    let mut norm_sq = 0.0f64;
    for k in 0..w {
        let v = (carrier[k] - mean) * win[k];
        norm_sq += v.norm_sqr();
        psi.push(v);
    }
    let norm = norm_sq.sqrt();
    if norm <= 0.0 {
        return Err(format!(
            "wavelet has zero norm at scale {w} for {}",
            window_fn.as_str()
        ));
    }
    for v in &mut psi {
        *v /= norm;
    }
    Ok(psi)
}

#[derive(Clone, Debug, PartialEq)]
pub struct CompressedSequence {
    pub seqid: String,
    pub bp_len: usize,
    pub window: usize,
    pub hop: usize,
    pub dim: usize,
    pub frames: Vec<f64>,
}

impl CompressedSequence {
    #[inline]
    pub fn num_frames(&self) -> usize {
        self.frames.len().checked_div(self.dim).unwrap_or(0)
    }

    #[inline]
    pub fn frame(&self, index: usize) -> &[f64] {
        let start = index * self.dim;
        &self.frames[start..start + self.dim]
    }

    #[inline]
    pub fn compression_ratio(&self) -> f64 {
        let n = self.num_frames();
        if n == 0 {
            0.0
        } else {
            self.bp_len as f64 / n as f64
        }
    }
}

pub trait GenomeCompressor: Sync {
    fn config(&self) -> &WaveletConfig;
    fn dim(&self) -> usize;
    fn compress_contig(&self, seqid: &str, seq: &PackedSeq, rev: bool) -> CompressedSequence;
}

struct ScaleKernel {
    offset: usize,
    psi_conj: Vec<Complex64>,
}

pub struct WaveletCompressor {
    cfg: WaveletConfig,
    max_window: usize,
    dim: usize,
    kernels: Vec<ScaleKernel>,
}

impl WaveletCompressor {
    pub fn new(cfg: WaveletConfig) -> Result<Self, String> {
        cfg.validate()?;
        let max_window = cfg.max_window();
        let mut kernels = Vec::with_capacity(cfg.scales.len());
        for &w in &cfg.scales {
            let psi = one_cycle_wavelet(w, cfg.window_fn)?;
            let psi_conj = psi.into_iter().map(|z| z.conj()).collect();
            let offset = (max_window - w) / 2;
            kernels.push(ScaleKernel { offset, psi_conj });
        }
        let dim = cfg.scales.len() * cfg.mapping.channels() * 2;
        Ok(Self {
            cfg,
            max_window,
            dim,
            kernels,
        })
    }

    #[inline]
    pub fn frame_count(&self, bp_len: usize) -> usize {
        if bp_len < self.max_window {
            0
        } else {
            (bp_len - self.max_window) / self.cfg.hop + 1
        }
    }

    pub fn transform_window(&self, seq: &PackedSeq, start_bp: usize, rev: bool, out: &mut [f64]) {
        assert_eq!(out.len(), self.dim);
        let mut off = 0usize;
        match self.cfg.mapping.as_complex() {
            None => {
                for kernel in &self.kernels {
                    let mut acc = [Complex64::new(0.0, 0.0); 3];
                    for (k, &w_conj) in kernel.psi_conj.iter().enumerate() {
                        let code =
                            seq.window_code(start_bp, self.max_window, kernel.offset + k, rev);
                        let base = ortho_base(code);
                        for ch in 0..3 {
                            acc[ch] += w_conj * base[ch];
                        }
                    }
                    for z in acc {
                        out[off] = z.re;
                        out[off + 1] = z.im;
                        off += 2;
                    }
                }
            }
            Some(mapping) => {
                for kernel in &self.kernels {
                    let mut acc = Complex64::new(0.0, 0.0);
                    for (k, &w_conj) in kernel.psi_conj.iter().enumerate() {
                        let code =
                            seq.window_code(start_bp, self.max_window, kernel.offset + k, rev);
                        acc += mapping.map_base(code) * w_conj;
                    }
                    out[off] = acc.re;
                    out[off + 1] = acc.im;
                    off += 2;
                }
            }
        }
    }
}

impl GenomeCompressor for WaveletCompressor {
    #[inline]
    fn config(&self) -> &WaveletConfig {
        &self.cfg
    }

    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn compress_contig(&self, seqid: &str, seq: &PackedSeq, rev: bool) -> CompressedSequence {
        let n_frames = self.frame_count(seq.len());
        let mut frames = vec![0.0f64; n_frames * self.dim];
        let hop = self.cfg.hop;
        frames
            .par_chunks_mut(self.dim)
            .enumerate()
            .for_each(|(idx, dst)| {
                self.transform_window(seq, idx * hop, rev, dst);
            });
        CompressedSequence {
            seqid: seqid.to_owned(),
            bp_len: seq.len(),
            window: self.max_window,
            hop,
            dim: self.dim,
            frames,
        }
    }
}
