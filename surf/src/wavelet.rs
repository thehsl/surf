use std::f64::consts::PI;

use num_complex::Complex64;
use rayon::prelude::*;

use crate::mapping::{MappingMode, ortho_base};
use crate::seq::{PackedSeq, Strand};
use crate::site::num_site_positions;

pub const DEFAULT_SCALES: [usize; 6] = [4, 5, 6, 16, 64, 256];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaveletConfig {
    pub scales: Vec<usize>,
    pub mapping: MappingMode,
}

impl Default for WaveletConfig {
    fn default() -> Self {
        Self {
            scales: DEFAULT_SCALES.to_vec(),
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
            if w < 3 {
                return Err(format!("scale must be >= 3: {w}"));
            }
        }
        Ok(())
    }
}

pub fn one_cycle_wavelet(w: usize) -> Result<Vec<Complex64>, String> {
    if w < 2 {
        return Err(format!("scale must be >= 2: {w}"));
    }
    let wf = w as f64;
    let center = (wf - 1.0) / 2.0;
    let mut carrier = Vec::with_capacity(w);
    let mut sum = Complex64::new(0.0, 0.0);
    for k in 0..w {
        let n = k as f64 - center;
        let angle = -2.0 * PI * n / wf;
        let phi = Complex64::new(angle.cos(), angle.sin());
        carrier.push(phi);
        sum += phi;
    }
    let mean = sum / wf;
    let mut psi = Vec::with_capacity(w);
    let mut norm_sq = 0.0f64;
    for phi in carrier {
        let v = phi - mean;
        norm_sq += v.norm_sqr();
        psi.push(v);
    }
    let norm = norm_sq.sqrt();
    if norm <= 0.0 {
        return Err(format!("wavelet has zero norm at scale {w}"));
    }
    for v in &mut psi {
        *v /= norm;
    }
    Ok(psi)
}

#[derive(Clone, Debug, PartialEq)]
pub struct SiteFeatures {
    pub dim: usize,
    pub values: Vec<f64>,
}

impl SiteFeatures {
    #[inline]
    pub fn num_sites(&self) -> usize {
        self.values.len().checked_div(self.dim).unwrap_or(0)
    }

    #[inline]
    pub fn site(&self, index: usize) -> &[f64] {
        let start = index * self.dim;
        &self.values[start..start + self.dim]
    }
}

pub trait FeatureExtractor: Sync {
    fn config(&self) -> &WaveletConfig;
    fn dim(&self) -> usize;
    fn extract_site(&self, seq: &PackedSeq, site_pos: usize, strand: Strand, out: &mut [f64]);
    fn extract_positions(
        &self,
        seq: &PackedSeq,
        strand: Strand,
        positions: &[usize],
    ) -> SiteFeatures;
    fn extract_strand(&self, seq: &PackedSeq, strand: Strand) -> SiteFeatures;
}

struct ScaleKernel {
    offset: usize,
    psi_conj: Vec<Complex64>,
}

pub struct WaveletExtractor {
    cfg: WaveletConfig,
    center: usize,
    dim: usize,
    kernels: Vec<ScaleKernel>,
}

impl WaveletExtractor {
    pub fn new(cfg: WaveletConfig) -> Result<Self, String> {
        cfg.validate()?;
        let max_window = cfg.max_window();
        let center = max_window / 2 - 1;
        let mut kernels = Vec::with_capacity(cfg.scales.len());
        for &w in &cfg.scales {
            let psi = one_cycle_wavelet(w)?;
            let psi_conj = psi.into_iter().map(|z| z.conj()).collect();
            let offset = (max_window - w) / 2;
            kernels.push(ScaleKernel { offset, psi_conj });
        }
        let dim = cfg.scales.len() * cfg.mapping.channels() * 2;
        Ok(Self {
            cfg,
            center,
            dim,
            kernels,
        })
    }
}

impl FeatureExtractor for WaveletExtractor {
    #[inline]
    fn config(&self) -> &WaveletConfig {
        &self.cfg
    }

    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn extract_site(&self, seq: &PackedSeq, site_pos: usize, strand: Strand, out: &mut [f64]) {
        assert_eq!(out.len(), self.dim);
        let mut off = 0usize;
        match self.cfg.mapping.as_complex() {
            None => {
                for kernel in &self.kernels {
                    let mut acc = [Complex64::new(0.0, 0.0); 3];
                    for (k, &w_conj) in kernel.psi_conj.iter().enumerate() {
                        let code =
                            seq.site_window_code(site_pos, self.center, kernel.offset + k, strand);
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
                            seq.site_window_code(site_pos, self.center, kernel.offset + k, strand);
                        acc += mapping.map_base(code) * w_conj;
                    }
                    out[off] = acc.re;
                    out[off + 1] = acc.im;
                    off += 2;
                }
            }
        }
    }

    fn extract_positions(
        &self,
        seq: &PackedSeq,
        strand: Strand,
        positions: &[usize],
    ) -> SiteFeatures {
        let mut values = vec![0.0f64; positions.len() * self.dim];
        values
            .par_chunks_mut(self.dim)
            .zip(positions.par_iter())
            .for_each(|(dst, &pos)| {
                self.extract_site(seq, pos, strand, dst);
            });
        SiteFeatures {
            dim: self.dim,
            values,
        }
    }

    fn extract_strand(&self, seq: &PackedSeq, strand: Strand) -> SiteFeatures {
        let n_sites = num_site_positions(seq.len());
        let mut values = vec![0.0f64; n_sites * self.dim];
        values
            .par_chunks_mut(self.dim)
            .enumerate()
            .for_each(|(pos, dst)| {
                self.extract_site(seq, pos, strand, dst);
            });
        SiteFeatures {
            dim: self.dim,
            values,
        }
    }
}
