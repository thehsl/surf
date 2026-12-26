use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::PI;

use num_complex::Complex64;
use rayon::prelude::*;

use crate::mapping::ComplexMapping;
use crate::seq::{PackedSeq, Strand};
use crate::site::num_site_positions;

pub const DEFAULT_SCALES: [usize; 8] = [3, 4, 5, 6, 16, 64, 256, 1024];
pub const DEFAULT_CYCLES: [usize; 3] = [0, 1, 2];
pub const DEFAULT_RECEIVE: usize = 1;

const CHUNK_SITES: usize = 2048;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaveletConfig {
    pub scales: Vec<usize>,
    pub cycles: Vec<usize>,
    pub mapping: ComplexMapping,
    pub receive: usize,
}

impl Default for WaveletConfig {
    fn default() -> Self {
        Self {
            scales: DEFAULT_SCALES.to_vec(),
            cycles: DEFAULT_CYCLES.to_vec(),
            mapping: ComplexMapping::Ws,
            receive: DEFAULT_RECEIVE,
        }
    }
}

impl WaveletConfig {
    #[inline]
    pub fn max_window(&self) -> usize {
        self.scales.iter().copied().max().unwrap_or(0)
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.valid_pairs().len() * 2 * self.receive
    }

    pub fn valid_pairs(&self) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        for &w in &self.scales {
            let max_m = w / 2;
            for &m in &self.cycles {
                if m <= max_m {
                    pairs.push((w, m));
                }
            }
        }
        pairs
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
        if self.cycles.is_empty() {
            return Err("cycles must be non-empty".into());
        }
        if self.valid_pairs().is_empty() {
            return Err("no valid (scale, cycle) pair satisfies cycle <= scale / 2".into());
        }
        if self.receive == 0 || self.receive.is_multiple_of(2) {
            return Err(format!(
                "receive must be a positive odd integer: {}",
                self.receive
            ));
        }
        Ok(())
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

pub fn cycle_wavelet(w: usize, cycles: usize) -> Result<Vec<Complex64>, String> {
    if w < 2 {
        return Err(format!("scale must be >= 2: {w}"));
    }
    if cycles > w / 2 {
        return Err(format!(
            "cycle {cycles} out of range 0..={} for scale {w}",
            w / 2
        ));
    }
    let wf = w as f64;
    if cycles == 0 {
        return Ok(vec![Complex64::new(1.0 / wf.sqrt(), 0.0); w]);
    }
    let mf = cycles as f64;
    let center = (wf - 1.0) / 2.0;
    let carrier: Vec<Complex64> = (0..w)
        .map(|k| {
            let angle = -2.0 * PI * mf * (k as f64 - center) / wf;
            Complex64::new(angle.cos(), angle.sin())
        })
        .collect();
    let mean = carrier.iter().copied().sum::<Complex64>() / wf;
    let mut psi: Vec<Complex64> = carrier.into_iter().map(|phi| phi - mean).collect();
    let norm = psi.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
    if norm <= 0.0 {
        return Err(format!(
            "wavelet has zero norm at scale {w}, cycle {cycles}"
        ));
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
    fn extract_chunk(
        &self,
        seq: &PackedSeq,
        start_site: usize,
        len: usize,
        strand: Strand,
        out: &mut [f64],
    ) {
        let dim = self.dim();
        assert_eq!(out.len(), len * dim);
        for r in 0..len {
            self.extract_site(
                seq,
                start_site + r,
                strand,
                &mut out[r * dim..(r + 1) * dim],
            );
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

struct KernelPlan {
    w: usize,
    left_shift: usize,
    col_off: usize,
    inv_sqrt_w: f64,
    twiddle: Vec<[f64; 2]>,
}

struct CarrierPlan {
    is_dc: bool,
    fwd: Vec<[f64; 2]>,
    kernels: Vec<KernelPlan>,
}

#[derive(Default)]
struct WaveletScratch {
    codes: Vec<u8>,
    pref: Vec<f64>,
}

thread_local! {
    static SCRATCH: RefCell<WaveletScratch> = RefCell::new(WaveletScratch::default());
}

struct ChunkSpan {
    start_site: usize,
    len: usize,
    strand: Strand,
    buf_lo: usize,
    buf_hi: usize,
}

impl ChunkSpan {
    #[inline]
    fn local_l0(&self, left_shift: usize) -> isize {
        match self.strand {
            Strand::Plus => self.start_site as isize - left_shift as isize - self.buf_lo as isize,
            Strand::Minus => {
                self.buf_hi as isize - 2 - self.start_site as isize - left_shift as isize
            }
        }
    }
}

pub struct WaveletExtractor {
    cfg: WaveletConfig,
    max_left_shift: usize,
    max_right_extend: usize,
    dim: usize,
    carriers: Vec<CarrierPlan>,
}

impl WaveletExtractor {
    pub fn new(cfg: WaveletConfig) -> Result<Self, String> {
        cfg.validate()?;
        let max_window = cfg.max_window();
        let center = max_window / 2 - 1;
        let stride = 2;
        let pairs = cfg.valid_pairs();
        let n_pairs = pairs.len();
        let mut carrier_map = HashMap::<(usize, usize), usize>::new();
        let mut carriers = Vec::<CarrierPlan>::new();
        let (mut max_left_shift, mut max_right_extend) = (0usize, 0usize);

        for (pair_idx, (w, m)) in pairs.into_iter().enumerate() {
            let offset = (max_window - w) / 2;
            let left_shift = center - offset;
            max_left_shift = max_left_shift.max(left_shift);
            max_right_extend = max_right_extend.max(w - 1 - left_shift);

            let is_dc = m == 0;
            let key = if is_dc {
                (0, 1)
            } else {
                let g = gcd(w, m);
                (m / g, w / g)
            };
            let c_idx = *carrier_map.entry(key).or_insert_with(|| {
                let (num, den) = key;
                let fwd = if is_dc {
                    vec![[1.0, 0.0]]
                } else {
                    (0..den)
                        .map(|r| {
                            let angle = 2.0 * PI * (num as f64) * (r as f64) / (den as f64);
                            [angle.cos(), angle.sin()]
                        })
                        .collect()
                };
                let idx = carriers.len();
                carriers.push(CarrierPlan {
                    is_dc,
                    fwd,
                    kernels: Vec::new(),
                });
                idx
            });
            let wf = w as f64;
            let inv_sqrt_w = 1.0 / wf.sqrt();
            let twiddle = if is_dc {
                Vec::new()
            } else {
                let c = (wf - 1.0) / 2.0;
                (0..w)
                    .map(|r| {
                        let angle = -2.0 * PI * (m as f64) * (r as f64 + c) / wf;
                        [angle.cos() * inv_sqrt_w, angle.sin() * inv_sqrt_w]
                    })
                    .collect()
            };
            carriers[c_idx].kernels.push(KernelPlan {
                w,
                left_shift,
                col_off: pair_idx * stride,
                inv_sqrt_w,
                twiddle,
            });
        }
        let reach = (cfg.receive / 2) * max_window;
        let dim = n_pairs * stride * cfg.receive;
        Ok(Self {
            cfg,
            max_left_shift: max_left_shift + reach,
            max_right_extend: max_right_extend + reach,
            dim,
            carriers,
        })
    }

    fn fill_chunk(&self, scratch: &mut WaveletScratch, span: &ChunkSpan, out: &mut [f64]) {
        let codes = &scratch.codes;
        let buf_len = codes.len();
        let buf_len_i = buf_len as isize;
        let dim = self.dim;
        let receive = self.cfg.receive;
        let barcode_dim = dim / receive;
        let half_receive_i = (receive / 2) as isize;
        let step_i = self.cfg.max_window() as isize;
        let pref = &mut scratch.pref;
        let pref_len = (buf_len + 1) * 2;

        for carrier in &self.carriers {
            pref.clear();
            pref.resize(pref_len, 0.0);
            let mut acc = [0.0f64; 2];
            let den = carrier.fwd.len();
            let mut phase = 0usize;
            for (u, &code) in codes.iter().enumerate() {
                if code < 4 {
                    let z = self.cfg.mapping.map_base(code);
                    if carrier.is_dc {
                        acc[0] += z.re;
                        acc[1] += z.im;
                    } else {
                        let f = carrier.fwd[phase];
                        acc[0] += z.re * f[0] - z.im * f[1];
                        acc[1] += z.re * f[1] + z.im * f[0];
                    }
                }
                let base_off = (u + 1) * 2;
                pref[base_off] = acc[0];
                pref[base_off + 1] = acc[1];
                if !carrier.is_dc {
                    phase += 1;
                    if phase == den {
                        phase = 0;
                    }
                }
            }
            for kp in &carrier.kernels {
                let w = kp.w;
                let w_i = w as isize;
                let base_local_l = span.local_l0(kp.left_shift);
                for tile in 0..receive {
                    let tile_shift = (tile as isize - half_receive_i) * step_i;
                    let col_off = tile * barcode_dim + kp.col_off;
                    let mut local_l = base_local_l + tile_shift;
                    let mut tw_idx = if carrier.is_dc {
                        0
                    } else {
                        local_l.rem_euclid(w_i) as usize
                    };
                    for r in 0..span.len {
                        let a_off = (local_l.clamp(0, buf_len_i) as usize) * 2;
                        let b_off = ((local_l + w_i).clamp(0, buf_len_i) as usize) * 2;
                        let tw = if carrier.is_dc {
                            [kp.inv_sqrt_w, 0.0]
                        } else {
                            kp.twiddle[tw_idx]
                        };
                        let out_off = r * dim + col_off;
                        let dr = pref[b_off] - pref[a_off];
                        let di = pref[b_off + 1] - pref[a_off + 1];
                        out[out_off] = dr * tw[0] - di * tw[1];
                        out[out_off + 1] = dr * tw[1] + di * tw[0];
                        match span.strand {
                            Strand::Plus => {
                                local_l += 1;
                                if !carrier.is_dc {
                                    tw_idx = if tw_idx + 1 == w { 0 } else { tw_idx + 1 };
                                }
                            }
                            Strand::Minus => {
                                local_l -= 1;
                                if !carrier.is_dc {
                                    tw_idx = if tw_idx == 0 { w - 1 } else { tw_idx - 1 };
                                }
                            }
                        }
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
        self.extract_chunk(seq, site_pos, 1, strand, out);
    }

    fn extract_chunk(
        &self,
        seq: &PackedSeq,
        start_site: usize,
        len: usize,
        strand: Strand,
        out: &mut [f64],
    ) {
        assert_eq!(out.len(), len * self.dim);
        if len == 0 {
            return;
        }
        let seq_len = seq.len();
        let (buf_lo, buf_hi) = match strand {
            Strand::Plus => (
                (start_site as isize - self.max_left_shift as isize).clamp(0, seq_len as isize)
                    as usize,
                (start_site + len + self.max_right_extend).min(seq_len),
            ),
            Strand::Minus => (
                (start_site as isize + 1 - self.max_right_extend as isize)
                    .clamp(0, seq_len as isize) as usize,
                (start_site + len + 1 + self.max_left_shift).min(seq_len),
            ),
        };
        let span = ChunkSpan {
            start_site,
            len,
            strand,
            buf_lo,
            buf_hi,
        };
        SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            match strand {
                Strand::Plus => seq.unpack_range(buf_lo, buf_hi, &mut scratch.codes),
                Strand::Minus => seq.unpack_revcomp_range(buf_lo, buf_hi, &mut scratch.codes),
            }
            self.fill_chunk(&mut scratch, &span, out);
        });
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
            .for_each(|(dst, &pos)| self.extract_site(seq, pos, strand, dst));
        SiteFeatures {
            dim: self.dim,
            values,
        }
    }

    fn extract_strand(&self, seq: &PackedSeq, strand: Strand) -> SiteFeatures {
        let n_sites = num_site_positions(seq.len());
        let mut values = vec![0.0f64; n_sites * self.dim];
        values
            .par_chunks_mut(CHUNK_SITES * self.dim)
            .enumerate()
            .for_each(|(chunk_idx, dst)| {
                self.extract_chunk(
                    seq,
                    chunk_idx * CHUNK_SITES,
                    dst.len() / self.dim,
                    strand,
                    dst,
                );
            });
        SiteFeatures {
            dim: self.dim,
            values,
        }
    }
}
