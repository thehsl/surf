use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

use crate::seq::{PackedSeq, Strand};

pub const DEFAULT_SCALES: [usize; 11] = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096];
pub const DEFAULT_CYCLES: [usize; 3] = [0, 1, 2];
pub const NUM_MAPPINGS: usize = 3;

#[inline]
pub const fn map_base(mapping: usize, code: u8) -> [f64; 2] {
    match (mapping, code) {
        (_, 0) => [1.0, 0.0],
        (0, 2) | (1, 2) | (2, 1) => [-1.0, 0.0],
        (0, 1) | (1, 3) | (2, 2) => [0.0, 1.0],
        (0, 3) | (1, 1) | (2, 3) => [0.0, -1.0],
        _ => [0.0, 0.0],
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaveletConfig {
    pub scales: Vec<usize>,
    pub cycles: Vec<usize>,
}

impl WaveletConfig {
    pub fn default_config() -> Self {
        Self {
            scales: DEFAULT_SCALES.to_vec(),
            cycles: DEFAULT_CYCLES.to_vec(),
        }
    }

    pub fn max_window(&self) -> usize {
        self.scales.iter().copied().max().unwrap_or(0)
    }

    pub fn valid_pairs(&self) -> Vec<(usize, usize)> {
        self.scales
            .iter()
            .flat_map(|&w| {
                self.cycles
                    .iter()
                    .copied()
                    .filter(move |&m| m <= w / 2)
                    .map(move |m| (w, m))
            })
            .collect()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.scales.is_empty() || self.cycles.is_empty() {
            return Err("scales and cycles must be non-empty".into());
        }
        if self.scales.iter().collect::<HashSet<_>>().len() != self.scales.len() {
            return Err("scales must not contain duplicates".into());
        }
        if self.cycles.iter().collect::<HashSet<_>>().len() != self.cycles.len() {
            return Err("cycles must not contain duplicates".into());
        }
        if let Some(&w) = self.scales.iter().find(|&&w| w < 3) {
            return Err(format!("scale must be >= 3: {w}"));
        }
        if self.valid_pairs().is_empty() {
            return Err("no valid (scale, cycle) pair satisfies cycle <= scale / 2".into());
        }
        Ok(())
    }
}

pub trait FeatureExtractor: Sync {
    fn config(&self) -> &WaveletConfig;
    fn dim(&self) -> usize;
    fn extract_chunk(
        &self,
        seq: &PackedSeq,
        start_site: usize,
        len: usize,
        strand: Strand,
        out: &mut [f64],
    );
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

pub struct WaveletExtractor {
    cfg: WaveletConfig,
    max_left_shift: usize,
    max_right_extend: usize,
    dim: usize,
    carriers: Vec<CarrierPlan>,
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

pub fn new_extractor(cfg: WaveletConfig) -> Result<WaveletExtractor, String> {
    cfg.validate()?;
    let pairs = cfg.valid_pairs();
    let n_pairs = pairs.len();
    let mut cmap = HashMap::<(usize, usize), usize>::new();
    let mut carriers = Vec::<CarrierPlan>::new();
    let (mut max_left_shift, mut max_right_extend) = (0usize, 0usize);

    for (pair_idx, (w, m)) in pairs.into_iter().enumerate() {
        let left_shift = (w - 1) / 2;
        max_left_shift = max_left_shift.max(left_shift);
        max_right_extend = max_right_extend.max(w - 1 - left_shift);
        let is_dc = m == 0;
        let key = if is_dc {
            (0, 1)
        } else {
            let g = gcd(w, m);
            (m / g, w / g)
        };
        let c_idx = *cmap.entry(key).or_insert_with(|| {
            let (num, den) = key;
            let fwd = if is_dc {
                vec![[1.0, 0.0]]
            } else {
                (0..den)
                    .map(|r| {
                        let a = 2.0 * PI * (num * r) as f64 / den as f64;
                        [a.cos(), a.sin()]
                    })
                    .collect()
            };
            carriers.push(CarrierPlan {
                is_dc,
                fwd,
                kernels: Vec::new(),
            });
            carriers.len() - 1
        });
        let wf = w as f64;
        let inv_sqrt_w = 1.0 / wf.sqrt();
        let twiddle = if is_dc {
            Vec::new()
        } else {
            let c = (wf - 1.0) / 2.0;
            (0..w)
                .map(|r| {
                    let a = -2.0 * PI * m as f64 * (r as f64 + c) / wf;
                    [a.cos() * inv_sqrt_w, a.sin() * inv_sqrt_w]
                })
                .collect()
        };
        carriers[c_idx].kernels.push(KernelPlan {
            w,
            left_shift,
            col_off: pair_idx * 2,
            inv_sqrt_w,
            twiddle,
        });
    }
    Ok(WaveletExtractor {
        cfg,
        max_left_shift,
        max_right_extend,
        dim: n_pairs * 2 * NUM_MAPPINGS,
        carriers,
    })
}

fn fill_chunk(
    ext: &WaveletExtractor,
    scratch: &mut WaveletScratch,
    span: (usize, usize, Strand, usize, usize),
    out: &mut [f64],
) {
    let (start_site, len, strand, buf_lo, buf_hi) = span;
    let codes = &scratch.codes;
    let buf_len_i = codes.len() as isize;
    let (dim, map_dim) = (ext.dim, ext.dim / NUM_MAPPINGS);
    let pref = &mut scratch.pref;
    let pref_len = (codes.len() + 1) * 2;

    for m_idx in 0..NUM_MAPPINGS {
        let map_off = m_idx * map_dim;
        for carrier in &ext.carriers {
            pref.clear();
            pref.resize(pref_len, 0.0);
            let (mut acc, den, mut phase) = ([0.0f64; 2], carrier.fwd.len(), 0usize);
            for (u, &code) in codes.iter().enumerate() {
                if code < 4 {
                    let z = map_base(m_idx, code);
                    if carrier.is_dc {
                        acc[0] += z[0];
                        acc[1] += z[1];
                    } else {
                        let f = carrier.fwd[phase];
                        acc[0] += z[0] * f[0] - z[1] * f[1];
                        acc[1] += z[0] * f[1] + z[1] * f[0];
                    }
                }
                let off = (u + 1) * 2;
                (pref[off], pref[off + 1]) = (acc[0], acc[1]);
                if !carrier.is_dc {
                    phase = (phase + 1) % den;
                }
            }
            for kp in &carrier.kernels {
                let (w, w_i) = (kp.w, kp.w as isize);
                let mut local_l = match strand {
                    Strand::Plus => start_site as isize - kp.left_shift as isize - buf_lo as isize,
                    Strand::Minus => {
                        buf_hi as isize - 2 - start_site as isize - kp.left_shift as isize
                    }
                };
                let mut tw_idx = if carrier.is_dc {
                    0
                } else {
                    local_l.rem_euclid(w_i) as usize
                };
                for r in 0..len {
                    let a_off = (local_l.clamp(0, buf_len_i) as usize) * 2;
                    let b_off = ((local_l + w_i).clamp(0, buf_len_i) as usize) * 2;
                    let tw = if carrier.is_dc {
                        [kp.inv_sqrt_w, 0.0]
                    } else {
                        kp.twiddle[tw_idx]
                    };
                    let o = r * dim + map_off + kp.col_off;
                    let (dr, di) = (pref[b_off] - pref[a_off], pref[b_off + 1] - pref[a_off + 1]);
                    out[o] = dr * tw[0] - di * tw[1];
                    out[o + 1] = dr * tw[1] + di * tw[0];
                    match strand {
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

impl FeatureExtractor for WaveletExtractor {
    fn config(&self) -> &WaveletConfig {
        &self.cfg
    }

    fn dim(&self) -> usize {
        self.dim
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
        SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            match strand {
                Strand::Plus => seq.unpack_range(buf_lo, buf_hi, &mut scratch.codes),
                Strand::Minus => seq.unpack_revcomp_range(buf_lo, buf_hi, &mut scratch.codes),
            }
            fill_chunk(
                self,
                &mut scratch,
                (start_site, len, strand, buf_lo, buf_hi),
                out,
            );
        });
    }
}
