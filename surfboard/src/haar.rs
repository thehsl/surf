use std::ops::{Add, Sub};

pub const HAAR_HALF_WIDTHS: &[usize] = &[1, 2, 4, 8, 16, 32];

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

impl Complex64 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

impl Add for Complex64 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl Sub for Complex64 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

pub const ROOTS: [Complex64; 4] = [
    Complex64::new(1.0, 0.0),
    Complex64::new(0.0, 1.0),
    Complex64::new(-1.0, 0.0),
    Complex64::new(0.0, -1.0),
];

pub const MAPPINGS: [[Complex64; 6]; 5] = [
    [ROOTS[0]; 6],
    [ROOTS[1], ROOTS[1], ROOTS[2], ROOTS[2], ROOTS[3], ROOTS[3]],
    [ROOTS[2], ROOTS[3], ROOTS[1], ROOTS[3], ROOTS[1], ROOTS[2]],
    [ROOTS[3], ROOTS[2], ROOTS[3], ROOTS[1], ROOTS[2], ROOTS[1]],
    [Complex64::ZERO; 6],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HaarComponent {
    Detail,
    Approx,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HaarMode {
    Energy,
    Phase,
}

pub fn build_haar_dwt_detail(half_width: usize) -> Vec<Complex64> {
    let h = half_width as i64;
    let q = (half_width / 2).max(1) as i64;
    let radius = half_width + (q as usize) - 1;
    let r = radius as i64;
    let len = 2 * radius + 1;
    let val = 1.0 / (4.0 * half_width as f64).sqrt();
    (0..len)
        .map(|tap| {
            let t = tap as i64 - r;
            let re = if t >= -h && t < 0 {
                val
            } else if t >= 0 && t < h {
                -val
            } else {
                0.0
            };
            let im = if t >= -h + q && t < q {
                val
            } else if t >= q && t < h + q {
                -val
            } else {
                0.0
            };
            Complex64 { re, im }
        })
        .collect()
}

pub fn build_haar_dwt_approx(half_width: usize) -> Vec<Complex64> {
    let h = half_width as i64;
    let q = (half_width / 2).max(1) as i64;
    let radius = half_width + (q as usize) - 1;
    let r = radius as i64;
    let len = 2 * radius + 1;
    let val = 1.0 / (4.0 * half_width as f64).sqrt();
    (0..len)
        .map(|tap| {
            let t = tap as i64 - r;
            let re = if t >= -h && t < h { val } else { 0.0 };
            let im = if t >= -h + q && t < h + q { val } else { 0.0 };
            Complex64 { re, im }
        })
        .collect()
}

pub fn haar_dwt_scalogram(
    signal: &[Complex64],
    half_widths: &[usize],
    component: HaarComponent,
    mode: HaarMode,
) -> Vec<f32> {
    let n = signal.len();
    let n_scales = half_widths.len();
    if n == 0 || n_scales == 0 {
        return Vec::new();
    }

    let max_s = half_widths.iter().map(|&h| 2 * h).max().unwrap_or(2);
    let n_base = n.div_ceil(max_s) * max_s;
    let mut sig = vec![Complex64::ZERO; n_base + max_s];
    sig[..n].copy_from_slice(signal);

    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let is_dyadic = half_widths
        .iter()
        .enumerate()
        .all(|(j, &h)| j < usize::BITS as usize && h == (1usize << j));

    let mut tree_a_app: Vec<Vec<Complex64>> = Vec::new();
    let mut tree_a_det: Vec<Vec<Complex64>> = Vec::new();
    if is_dyadic {
        tree_a_app.push(sig.clone());
        for _ in 0..n_scales {
            let cur = tree_a_app.last().unwrap();
            let half_len = cur.len() / 2;
            let mut app = Vec::with_capacity(half_len);
            let mut det = Vec::with_capacity(half_len);
            for k in 0..half_len {
                let even = cur[2 * k];
                let odd = cur[2 * k + 1];
                app.push(even.add(odd).scale(inv_s2));
                det.push(even.sub(odd).scale(inv_s2));
            }
            tree_a_app.push(app);
            tree_a_det.push(det);
        }
    }

    let mut out = vec![0.0f32; n * n_scales];
    for (j, &h) in half_widths.iter().enumerate() {
        let s = 2 * h;
        let q = (h / 2).max(1);
        let n_blocks = n_base / s;
        let val = 1.0 / (s as f64).sqrt();

        let mut ca = Vec::with_capacity(n_blocks);
        let mut cb = Vec::with_capacity(n_blocks);

        if is_dyadic {
            let src_a = match component {
                HaarComponent::Approx => &tree_a_app[j + 1][..n_blocks],
                HaarComponent::Detail => &tree_a_det[j][..n_blocks],
            };
            ca.extend_from_slice(src_a);

            if j == 0 {
                for k in 0..n_blocks {
                    let b_even = sig[1 + 2 * k];
                    let b_odd = sig[2 + 2 * k];
                    let c = match component {
                        HaarComponent::Approx => b_even.add(b_odd).scale(inv_s2),
                        HaarComponent::Detail => b_even.sub(b_odd).scale(inv_s2),
                    };
                    cb.push(c);
                }
            } else {
                let b0 = &tree_a_app[j - 1];
                for k in 0..n_blocks {
                    let b1_even = b0[1 + 4 * k].add(b0[2 + 4 * k]).scale(inv_s2);
                    let b1_odd = b0[3 + 4 * k].add(b0[4 + 4 * k]).scale(inv_s2);
                    let c = match component {
                        HaarComponent::Approx => b1_even.add(b1_odd).scale(inv_s2),
                        HaarComponent::Detail => b1_even.sub(b1_odd).scale(inv_s2),
                    };
                    cb.push(c);
                }
            }
        } else {
            for k in 0..n_blocks {
                let a0 = k * s;
                let b0 = q + k * s;
                let (mut a_lo, mut a_hi) = (Complex64::ZERO, Complex64::ZERO);
                let (mut b_lo, mut b_hi) = (Complex64::ZERO, Complex64::ZERO);
                for off in 0..h {
                    a_lo = a_lo.add(sig[a0 + off]);
                    a_hi = a_hi.add(sig[a0 + h + off]);
                    b_lo = b_lo.add(sig[b0 + off]);
                    b_hi = b_hi.add(sig[b0 + h + off]);
                }
                match component {
                    HaarComponent::Approx => {
                        ca.push(a_lo.add(a_hi).scale(val));
                        cb.push(b_lo.add(b_hi).scale(val));
                    }
                    HaarComponent::Detail => {
                        ca.push(a_lo.sub(a_hi).scale(val));
                        cb.push(b_lo.sub(b_hi).scale(val));
                    }
                }
            }
        }

        for k in 0..n_blocks {
            let a = ca[k];
            let b = cb[k];
            let w_re = (a.re - b.im) * inv_s2;
            let w_im = (a.im + b.re) * inv_s2;
            let energy_dec = w_re * w_re + w_im * w_im;
            let val_dec = match mode {
                HaarMode::Energy => energy_dec as f32,
                HaarMode::Phase => {
                    if energy_dec > 1e-12 {
                        w_im.atan2(w_re) as f32
                    } else {
                        f32::NAN
                    }
                }
            };
            let start = k * s;
            let end = (start + s).min(n);
            for pos in start..end {
                out[pos * n_scales + j] = val_dec;
            }
        }
    }

    out
}

pub struct KernelEntry {
    pub radius: usize,
    pub re: Vec<f64>,
    pub im: Vec<f64>,
}

pub struct HaarKernels {
    pub kernels: Vec<KernelEntry>,
    pub max_radius: i64,
    pub site_feat_dim: usize,
}

impl HaarKernels {
    pub fn new(haar_half_widths: &[usize]) -> Self {
        let mut kernels = Vec::with_capacity(2 * haar_half_widths.len());
        let mut max_radius = 0usize;
        let mut push_kernel = |k: Vec<Complex64>| {
            let r = k.len() / 2;
            if r > max_radius {
                max_radius = r;
            }
            let re: Vec<f64> = k.iter().map(|c| c.re).collect();
            let im: Vec<f64> = k.iter().map(|c| c.im).collect();
            kernels.push(KernelEntry { radius: r, re, im });
        };
        for &hw in haar_half_widths {
            push_kernel(build_haar_dwt_detail(hw));
            push_kernel(build_haar_dwt_approx(hw));
        }
        let site_feat_dim = 12 * kernels.len();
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
    fn eval_kernel_3maps(
        tx: &[u8],
        oriented: i64,
        mask_lo: i64,
        mask_hi: i64,
        k: &KernelEntry,
        out_6: &mut [f32],
    ) {
        let len = tx.len() as i64;
        let r = k.radius as i64;
        let mut re = [0.0f64; 5];
        let mut im = [0.0f64; 5];

        if oriented >= r && oriented + r < len {
            let start = (oriented - r) as usize;
            let slice = &tx[start..start + k.re.len()];
            for i in 0..slice.len() {
                let b = unsafe { *slice.get_unchecked(i) } as usize;
                re[b] += unsafe { *k.re.get_unchecked(i) };
                im[b] += unsafe { *k.im.get_unchecked(i) };
            }
        } else {
            let base_start = oriented - r;
            let lo = (-base_start).max(0) as usize;
            let hi = (len - base_start).min(k.re.len() as i64).max(0) as usize;
            for i in lo..hi {
                let idx = (base_start + i as i64) as usize;
                let b = tx[idx] as usize;
                re[b] += k.re[i];
                im[b] += k.im[i];
            }
        }

        let base_start = oriented - r;
        let k_len = k.re.len() as i64;
        for d_idx in [mask_lo, mask_hi] {
            if d_idx >= 0 && d_idx < len {
                let tap = d_idx - base_start;
                if tap >= 0 && tap < k_len {
                    let b = tx[d_idx as usize] as usize;
                    let ti = tap as usize;
                    re[b] -= k.re[ti];
                    im[b] -= k.im[ti];
                }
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
    fn eval_pos(&self, tx: &[u8], p: i64, mask_lo: i64, mask_hi: i64, out: &mut [f32]) {
        let len = tx.len() as i64;
        if p < -self.max_radius || p >= len + self.max_radius {
            out.fill(0.0);
            return;
        }
        for (ki, k) in self.kernels.iter().enumerate() {
            Self::eval_kernel_3maps(tx, p, mask_lo, mask_hi, k, &mut out[ki * 6..(ki + 1) * 6]);
        }
    }

    #[inline]
    pub fn eval_site_features(&self, tx: &[u8], tx_pos: i64, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.site_feat_dim);
        let half = self.site_feat_dim / 2;
        let p0 = tx_pos - 1;
        let p1 = p0 + 1;
        self.eval_pos(tx, p0, p0, p1, &mut out[..half]);
        self.eval_pos(tx, p1, p0, p1, &mut out[half..]);
    }
}
