pub const HAAR_HALF_WIDTHS: &[usize] = &[1, 2, 4, 8, 16, 32];

#[derive(Clone, Copy, Debug, Default)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

impl Complex64 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
}

pub fn build_haar_dwt_wavelet(half_width: usize) -> Vec<Complex64> {
    let h = half_width as i64;
    let q = (half_width / 2).max(1) as i64;
    let radius = half_width + (q as usize) - 1;
    let r = radius as i64;
    let len = 2 * radius + 1;
    let val = 1.0 / (4.0 * half_width as f64).sqrt();
    (0..len)
        .map(|tap| {
            let u = r - tap as i64;
            let re = if u >= -h && u < 0 {
                val
            } else if u >= 0 && u < h {
                -val
            } else {
                0.0
            };
            let im = if u >= -h + q && u < q {
                val
            } else if u >= q && u < h + q {
                -val
            } else {
                0.0
            };
            Complex64 { re, im }
        })
        .collect()
}

pub fn build_haar_dwt_scaling(half_width: usize) -> Vec<Complex64> {
    let h = half_width as i64;
    let q = (half_width / 2).max(1) as i64;
    let radius = half_width + (q as usize) - 1;
    let r = radius as i64;
    let len = 2 * radius + 1;
    let val = 1.0 / (4.0 * half_width as f64).sqrt();
    (0..len)
        .map(|tap| {
            let u = r - tap as i64;
            let re = if u >= -h && u < h { val } else { 0.0 };
            let im = if u >= -h + q && u < h + q { val } else { 0.0 };
            Complex64 { re, im }
        })
        .collect()
}

pub struct KernelEntry {
    pub radius: usize,
    pub rev_re: Vec<f64>,
    pub rev_im: Vec<f64>,
}

pub struct CwtKernels {
    pub kernels: Vec<KernelEntry>,
    pub max_radius: i64,
    pub site_feat_dim: usize,
}

impl CwtKernels {
    pub fn new(haar_half_widths: &[usize]) -> Self {
        let mut kernels = Vec::with_capacity(2 * haar_half_widths.len());
        let mut max_radius = 0usize;
        let mut push_kernel = |k: Vec<Complex64>| {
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
        };
        for &hw in haar_half_widths {
            push_kernel(build_haar_dwt_wavelet(hw));
            push_kernel(build_haar_dwt_scaling(hw));
        }
        let site_feat_dim = 6 * kernels.len();
        Self {
            kernels,
            max_radius: max_radius as i64,
            site_feat_dim,
        }
    }

    pub fn defaults() -> Self {
        Self::new(HAAR_HALF_WIDTHS)
    }

    #[inline]
    fn eval_kernel_3maps(tx: &[u8], oriented: i64, k: &KernelEntry, out_6: &mut [f32]) {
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

        out_6[0] = (re[0] - im[1] - re[2] + im[3]) as f32;
        out_6[1] = (re[0] - re[1] - im[2] + im[3]) as f32;
        out_6[2] = (re[0] + im[1] - im[2] - re[3]) as f32;

        out_6[3] = (im[0] + re[1] - im[2] - re[3]) as f32;
        out_6[4] = (im[0] - im[1] + re[2] - re[3]) as f32;
        out_6[5] = (im[0] - re[1] + re[2] - im[3]) as f32;
    }

    #[inline]
    pub fn eval_site_features_2bp(&self, tx: &[u8], tx_pos: i64, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.site_feat_dim);

        let p = tx_pos - 1;
        let len = tx.len() as i64;
        if p < -self.max_radius || p >= len + self.max_radius {
            out.fill(0.0);
            return;
        }

        for (ki, k) in self.kernels.iter().enumerate() {
            Self::eval_kernel_3maps(tx, p, k, &mut out[ki * 6..(ki + 1) * 6]);
        }
    }
}
