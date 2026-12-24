use std::f64::consts::{FRAC_1_SQRT_2, TAU};

pub const DEFAULT_WAVELET_SIZES: &[usize] = &[2, 3, 4, 10, 100, 1000];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComplexMapping {
    Mk,
    Ws,
    Ry,
}

impl ComplexMapping {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.to_ascii_uppercase().as_str() {
            "MK" => Some(Self::Mk),
            "WS" => Some(Self::Ws),
            "RY" => Some(Self::Ry),
            _ => None,
        }
    }

    #[inline]
    pub const fn map_base(self, code: u8) -> [f64; 2] {
        match (self, code) {
            (_, 0) => [1.0, 0.0],
            (Self::Mk, 1) => [-1.0, 0.0],
            (Self::Mk, 2) => [0.0, 1.0],
            (Self::Mk, 3) => [0.0, -1.0],
            (Self::Ws, 1) => [0.0, -1.0],
            (Self::Ws, 2) => [0.0, 1.0],
            (Self::Ws, 3) => [-1.0, 0.0],
            (Self::Ry, 1) => [0.0, 1.0],
            (Self::Ry, 2) => [-1.0, 0.0],
            (Self::Ry, 3) => [0.0, -1.0],
            _ => [0.0, 0.0],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaveletConfig {
    pub sizes: Vec<usize>,
    pub mapping: Option<ComplexMapping>,
}

impl Default for WaveletConfig {
    fn default() -> Self {
        Self {
            sizes: DEFAULT_WAVELET_SIZES.to_vec(),
            mapping: None,
        }
    }
}

pub fn wavelet_kernel(n: usize) -> Vec<[f64; 2]> {
    assert!(n >= 2, "wavelet length must be >= 2");
    let half = (n / 2) as isize;
    let norm = 1.0 / (n as f64).sqrt();
    let step = -TAU / n as f64;
    (-half..n as isize - half)
        .map(|k| {
            let (s, c) = (step * k as f64).sin_cos();
            [c * norm, s * norm]
        })
        .collect()
}

pub struct WaveletBank {
    kernels: Vec<Vec<[f64; 2]>>,
    mapping: Option<ComplexMapping>,
    dim: usize,
}

impl WaveletBank {
    pub fn new(cfg: &WaveletConfig) -> Self {
        let kernels: Vec<_> = cfg.sizes.iter().map(|&n| wavelet_kernel(n)).collect();
        let dim = kernels.len() * if cfg.mapping.is_some() { 2 } else { 6 };
        Self {
            kernels,
            mapping: cfg.mapping,
            dim,
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn eval_at(&self, seq: &[u8], target: isize, excise: bool, out: &mut [f64]) {
        let skip = if excise { 2isize } else { 0isize };
        let stride = if self.mapping.is_some() { 2 } else { 6 };
        for (i, kernel) in self.kernels.iter().enumerate() {
            let half = (kernel.len() / 2) as isize;
            let dst = &mut out[i * stride..(i + 1) * stride];
            dst.fill(0.0);
            for (j, &[kr, ki]) in kernel.iter().enumerate() {
                let k = j as isize - half;
                let pos = target + k + if k >= 0 { skip } else { 0 };
                if pos < 0 || (pos as usize) >= seq.len() {
                    continue;
                }
                let code = seq[pos as usize];
                match self.mapping {
                    Some(m) => {
                        let [xr, xi] = m.map_base(code);
                        dst[0] += xr * kr - xi * ki;
                        dst[1] += xr * ki + xi * kr;
                    }
                    None => {
                        let u = match code {
                            0 => [FRAC_1_SQRT_2, 0.0, 0.5],
                            1 => [0.0, FRAC_1_SQRT_2, -0.5],
                            2 => [0.0, -FRAC_1_SQRT_2, -0.5],
                            3 => [-FRAC_1_SQRT_2, 0.0, 0.5],
                            _ => continue,
                        };
                        for c in 0..3 {
                            dst[c * 2] += u[c] * kr;
                            dst[c * 2 + 1] += u[c] * ki;
                        }
                    }
                }
            }
        }
    }

    #[inline]
    pub fn eval_site(&self, seq: &[u8], pos_1b: i64, out: &mut [f64]) {
        self.eval_at(seq, (pos_1b - 1) as isize, true, out);
    }
}
