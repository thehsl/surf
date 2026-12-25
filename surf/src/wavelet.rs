use std::f64::consts::PI;

use num_complex::Complex64;
use rayon::prelude::*;

use crate::mapping::{MappingMode, ortho_base};
use crate::seq::{PackedSeq, Strand, complement_code};
use crate::site::num_site_positions;

pub const DEFAULT_SCALES: [usize; 6] = [4, 5, 6, 16, 64, 256];

const STREAM_CHUNK_SIZE: usize = 16_384;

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
    fn extract_range(
        &self,
        seq: &PackedSeq,
        strand: Strand,
        start: usize,
        end: usize,
        out: &mut [f64],
    ) {
        let count = end.saturating_sub(start);
        assert_eq!(out.len(), count * self.dim());
        for (i, pos) in (start..end).enumerate() {
            let dst = &mut out[i * self.dim()..(i + 1) * self.dim()];
            self.extract_site(seq, pos, strand, dst);
        }
    }
    fn extract_positions(
        &self,
        seq: &PackedSeq,
        strand: Strand,
        positions: &[usize],
    ) -> SiteFeatures;
    fn extract_strand(&self, seq: &PackedSeq, strand: Strand) -> SiteFeatures;
}

struct ScaleKernel {
    w: usize,
    offset: usize,
    psi_conj: Vec<Complex64>,
    roots: Vec<Complex64>,
    base_phase: Complex64,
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
            let wf = w as f64;
            let omega = 2.0 * PI / wf;
            let roots: Vec<Complex64> = (0..w)
                .map(|r| {
                    let (s, c) = (omega * (r as f64)).sin_cos();
                    Complex64::new(c, s)
                })
                .collect();
            let (bs, bc) = (-omega * (wf - 1.0) / 2.0).sin_cos();
            let inv_sqrt_w = 1.0 / wf.sqrt();
            let base_phase = Complex64::new(bc * inv_sqrt_w, bs * inv_sqrt_w);
            kernels.push(ScaleKernel {
                w,
                offset,
                psi_conj,
                roots,
                base_phase,
            });
        }
        let dim = cfg.scales.len() * cfg.mapping.channels() * 2;
        Ok(Self {
            cfg,
            center,
            dim,
            kernels,
        })
    }

    fn extract_prefix_range(
        &self,
        seq: &PackedSeq,
        strand: Strand,
        start: usize,
        end: usize,
        out: &mut [f64],
    ) {
        let count = end.saturating_sub(start);
        if count == 0 {
            return;
        }
        let n = seq.len();
        let n_i = n as isize;
        let ch_stride = self.cfg.mapping.channels() * 2;

        for (scale_idx, kernel) in self.kernels.iter().enumerate() {
            let w = kernel.w;
            let w_i = w as isize;
            let left_shift = (self.center - kernel.offset) as isize;
            let feat_off = scale_idx * ch_stride;
            let roots = &kernel.roots;
            let base_phase = kernel.base_phase;

            let (u_min, u_max) = match strand {
                Strand::Plus => {
                    let lo = (start as isize - left_shift).max(0) as usize;
                    let hi = ((end as isize - 1 - left_shift + w_i).clamp(0, n_i)) as usize;
                    (lo, hi)
                }
                Strand::Minus => {
                    let lo = (start as isize + 1 + left_shift - w_i + 1).max(0) as usize;
                    let hi = ((end as isize + left_shift + 1).clamp(0, n_i)) as usize;
                    (lo, hi)
                }
            };
            let span_len = u_max.saturating_sub(u_min);
            let span_i = span_len as isize;

            let a_rel_init = match strand {
                Strand::Plus => start as isize - left_shift - u_min as isize,
                Strand::Minus => start as isize + 1 + left_shift - u_min as isize,
            };
            let mut phase_r = a_rel_init.rem_euclid(w_i) as usize;

            match self.cfg.mapping.as_complex() {
                None => {
                    let mut pref = vec![[Complex64::new(0.0, 0.0); 3]; span_len + 1];
                    let mut r = 0usize;
                    for j in 0..span_len {
                        let raw_code = seq.get(u_min + j);
                        let code = match strand {
                            Strand::Plus => raw_code,
                            Strand::Minus => complement_code(raw_code),
                        };
                        let base = ortho_base(code);
                        let root = match strand {
                            Strand::Plus => roots[r],
                            Strand::Minus => roots[r].conj(),
                        };
                        r += 1;
                        if r == w {
                            r = 0;
                        }
                        let prev = pref[j];
                        pref[j + 1] = [
                            Complex64::new(
                                prev[0].re + base[0] * root.re,
                                prev[0].im + base[0] * root.im,
                            ),
                            Complex64::new(
                                prev[1].re + base[1] * root.re,
                                prev[1].im + base[1] * root.im,
                            ),
                            Complex64::new(
                                prev[2].re + base[2] * root.re,
                                prev[2].im + base[2] * root.im,
                            ),
                        ];
                    }
                    for (i, pos) in (start..end).enumerate() {
                        let (a_loc, b_loc, phase) = match strand {
                            Strand::Plus => {
                                let a_rel = pos as isize - left_shift - u_min as isize;
                                let al = a_rel.clamp(0, span_i) as usize;
                                let bl = (a_rel + w_i).clamp(0, span_i) as usize;
                                (al, bl, base_phase * roots[phase_r].conj())
                            }
                            Strand::Minus => {
                                let a_rel = pos as isize + 1 + left_shift - u_min as isize;
                                let al = (a_rel - w_i + 1).clamp(0, span_i) as usize;
                                let bl = (a_rel + 1).clamp(0, span_i) as usize;
                                (al, bl, base_phase * roots[phase_r])
                            }
                        };
                        phase_r += 1;
                        if phase_r == w {
                            phase_r = 0;
                        }
                        let row = &mut out[i * self.dim + feat_off..i * self.dim + feat_off + 6];
                        for ch in 0..3 {
                            let diff = pref[b_loc][ch] - pref[a_loc][ch];
                            let z = diff * phase;
                            row[ch * 2] = z.re;
                            row[ch * 2 + 1] = z.im;
                        }
                    }
                }
                Some(mapping) => {
                    let mut pref = vec![Complex64::new(0.0, 0.0); span_len + 1];
                    let mut r = 0usize;
                    for j in 0..span_len {
                        let raw_code = seq.get(u_min + j);
                        let code = match strand {
                            Strand::Plus => raw_code,
                            Strand::Minus => complement_code(raw_code),
                        };
                        let root = match strand {
                            Strand::Plus => roots[r],
                            Strand::Minus => roots[r].conj(),
                        };
                        r += 1;
                        if r == w {
                            r = 0;
                        }
                        pref[j + 1] = pref[j] + mapping.map_base(code) * root;
                    }
                    for (i, pos) in (start..end).enumerate() {
                        let (a_loc, b_loc, phase) = match strand {
                            Strand::Plus => {
                                let a_rel = pos as isize - left_shift - u_min as isize;
                                let al = a_rel.clamp(0, span_i) as usize;
                                let bl = (a_rel + w_i).clamp(0, span_i) as usize;
                                (al, bl, base_phase * roots[phase_r].conj())
                            }
                            Strand::Minus => {
                                let a_rel = pos as isize + 1 + left_shift - u_min as isize;
                                let al = (a_rel - w_i + 1).clamp(0, span_i) as usize;
                                let bl = (a_rel + 1).clamp(0, span_i) as usize;
                                (al, bl, base_phase * roots[phase_r])
                            }
                        };
                        phase_r += 1;
                        if phase_r == w {
                            phase_r = 0;
                        }
                        let z = (pref[b_loc] - pref[a_loc]) * phase;
                        let base_idx = i * self.dim + feat_off;
                        out[base_idx] = z.re;
                        out[base_idx + 1] = z.im;
                    }
                }
            }
        }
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

    fn extract_range(
        &self,
        seq: &PackedSeq,
        strand: Strand,
        start: usize,
        end: usize,
        out: &mut [f64],
    ) {
        let count = end.saturating_sub(start);
        assert_eq!(out.len(), count * self.dim);
        self.extract_prefix_range(seq, strand, start, end, out);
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
        let chunk_elems = STREAM_CHUNK_SIZE * self.dim;
        values
            .par_chunks_mut(chunk_elems)
            .enumerate()
            .for_each(|(chunk_idx, dst)| {
                let start = chunk_idx * STREAM_CHUNK_SIZE;
                let end = (start + dst.len() / self.dim).min(n_sites);
                self.extract_range(seq, strand, start, end, dst);
            });
        SiteFeatures {
            dim: self.dim,
            values,
        }
    }
}
