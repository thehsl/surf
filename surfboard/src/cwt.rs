pub const PERIODS: &[f64] = &[2.0, 3.0];
pub const W0: f64 = 6.0;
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

#[derive(Clone, Copy, Debug, Default)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

impl Complex64 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
}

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

pub struct KernelEntry {
    pub radius: usize,
    pub rev_re: Vec<f64>,
    pub rev_im: Vec<f64>,
}

pub struct CwtKernels {
    pub kernels: Vec<KernelEntry>,
    pub max_radius: i64,
    pub channels: usize,
    pub n_kernels: usize,
    pub n_maps: usize,
    pub e_channels: usize,
    pub site_feat_dim: usize,
}

impl CwtKernels {
    pub fn new(periods: &[f64], w0: f64, radius: Option<usize>) -> Self {
        let mut kernels = Vec::with_capacity(periods.len());
        let mut max_radius = 0usize;
        for &period in periods {
            let k = build_kernel(period, w0, radius);
            let r = k.len() / 2;
            if r > max_radius {
                max_radius = r;
            }
            let rev_re: Vec<f64> = k.iter().rev().map(|c| c.re).collect();
            let rev_im: Vec<f64> = k.iter().rev().map(|c| c.im).collect();
            kernels.push(KernelEntry {
                radius: r,
                rev_re,
                rev_im,
            });
        }
        let n_kernels = kernels.len();
        let n_maps = 6;
        let channels = 12 * n_kernels;
        let e_channels = n_kernels * n_maps;

        let site_feat_dim = 30;
        Self {
            kernels,
            max_radius: max_radius as i64,
            channels,
            n_kernels,
            n_maps,
            e_channels,
            site_feat_dim,
        }
    }

    pub fn defaults() -> Self {
        Self::new(PERIODS, W0, None)
    }

    #[inline]
    fn eval_kernel(tx: &[u8], oriented: i64, k: &KernelEntry, out_12: &mut [f32]) {
        let len = tx.len() as i64;
        let r = k.radius as i64;
        let mut re = [0.0f64; 5];
        let mut im = [0.0f64; 5];

        if oriented >= r && oriented + r < len {
            let start = (oriented - r) as usize;
            let slice = &tx[start..start + k.rev_re.len()];
            for i in 0..slice.len() {
                let b = unsafe { *slice.get_unchecked(i) } as usize;
                re[b] += unsafe { *k.rev_re.get_unchecked(i) };
                im[b] += unsafe { *k.rev_im.get_unchecked(i) };
            }
        } else {
            let base_start = oriented - r;
            let lo = (-base_start).max(0) as usize;
            let hi = (len - base_start).min(k.rev_re.len() as i64).max(0) as usize;
            for i in lo..hi {
                let idx = (base_start + i as i64) as usize;
                let b = tx[idx] as usize;
                re[b] += k.rev_re[i];
                im[b] += k.rev_im[i];
            }
        }

        out_12[0] = (re[0] - im[1] - re[2] + im[3]) as f32;
        out_12[1] = (re[0] - im[1] + im[2] - re[3]) as f32;
        out_12[2] = (re[0] - re[1] - im[2] + im[3]) as f32;
        out_12[3] = (re[0] - re[1] + im[2] - im[3]) as f32;
        out_12[4] = (re[0] + im[1] - im[2] - re[3]) as f32;
        out_12[5] = (re[0] + im[1] - re[2] - im[3]) as f32;

        out_12[6] = (im[0] + re[1] - im[2] - re[3]) as f32;
        out_12[7] = (im[0] + re[1] - re[2] - im[3]) as f32;
        out_12[8] = (im[0] - im[1] + re[2] - re[3]) as f32;
        out_12[9] = (im[0] - im[1] - re[2] + re[3]) as f32;
        out_12[10] = (im[0] - re[1] + re[2] - im[3]) as f32;
        out_12[11] = (im[0] - re[1] - im[2] + re[3]) as f32;
    }

    #[inline]
    pub fn eval_pos(&self, tx: &[u8], oriented: i64, out_raw: &mut [f32]) {
        let len = tx.len() as i64;
        if oriented < -self.max_radius || oriented >= len + self.max_radius {
            out_raw.fill(0.0);
            return;
        }
        for (ki, k) in self.kernels.iter().enumerate() {
            Self::eval_kernel(tx, oriented, k, &mut out_raw[ki * 12..(ki + 1) * 12]);
        }
    }

    #[inline]
    pub fn eval_site_features_2bp(&self, tx: &[u8], tx_pos: i64, out: &mut [f32]) {
        debug_assert_eq!(self.n_kernels, 2);
        debug_assert_eq!(out.len(), 30);

        const MAPS: [usize; 3] = [0, 2, 4];
        let p = tx_pos - 1;
        let len = tx.len() as i64;
        let k2 = &self.kernels[0];
        let k3 = &self.kernels[1];

        let mut p2_0 = [0.0f32; 12];
        let mut p3_0 = [0.0f32; 12];

        let eval_one = |pos: i64, k: &KernelEntry, buf: &mut [f32; 12]| {
            if pos >= -self.max_radius && pos < len + self.max_radius {
                Self::eval_kernel(tx, pos, k, buf);
            }
        };

        eval_one(p, k2, &mut p2_0);
        eval_one(p, k3, &mut p3_0);

        for (i, &m) in MAPS.iter().enumerate() {
            let re2 = p2_0[m];
            let im2 = p2_0[6 + m];
            let re3 = p3_0[m];
            let im3 = p3_0[6 + m];
            let e2 = re2 * re2 + im2 * im2;
            let e3 = re3 * re3 + im3 * im3;
            let inv_a2 = if e2 > 1e-12 { 1.0 / e2.sqrt() } else { 0.0 };
            let inv_a3 = if e3 > 1e-12 { 1.0 / e3.sqrt() } else { 0.0 };

            out[i] = re2;
            out[3 + i] = im2;

            out[6 + i] = re3;
            out[9 + i] = im3;

            out[12 + i] = e2;
            out[15 + i] = e3;

            out[18 + i] = re2 * inv_a2;
            out[21 + i] = im2 * inv_a2;

            out[24 + i] = re3 * inv_a3;
            out[27 + i] = im3 * inv_a3;
        }
    }
}
