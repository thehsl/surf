use std::f64::consts::FRAC_1_SQRT_2;
use std::ops::{Add, Sub};

pub const HAAR_HALF_WIDTHS: &[usize] = &[1, 2, 4, 8, 16, 32];
pub const SITE_HAAR_HALF_WIDTHS: &[usize] = &[1, 2, 4, 8, 16, 32, 64];
pub const INDEP_MAPS: [usize; 3] = [0, 2, 4];
pub const SITE_FEAT_DIM: usize = 48;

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

fn build_haar_kernel(half_width: usize, detail: bool) -> Vec<Complex64> {
    let h = half_width as i64;
    let q = (half_width / 2).max(1) as i64;
    let r = h + q - 1;
    let val = 1.0 / (4.0 * half_width as f64).sqrt();
    let sign = if detail { -val } else { val };
    (-r..=r)
        .map(|t| Complex64 {
            re: if t >= -h && t < 0 {
                val
            } else if t >= 0 && t < h {
                sign
            } else {
                0.0
            },
            im: if t >= -h + q && t < q {
                val
            } else if t >= q && t < h + q {
                sign
            } else {
                0.0
            },
        })
        .collect()
}

pub fn build_haar_dwt_detail(half_width: usize) -> Vec<Complex64> {
    build_haar_kernel(half_width, true)
}

pub fn build_haar_dwt_approx(half_width: usize) -> Vec<Complex64> {
    build_haar_kernel(half_width, false)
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

    let inv_s2 = FRAC_1_SQRT_2;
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
                app.push((even + odd).scale(inv_s2));
                det.push((even - odd).scale(inv_s2));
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
                        HaarComponent::Approx => (b_even + b_odd).scale(inv_s2),
                        HaarComponent::Detail => (b_even - b_odd).scale(inv_s2),
                    };
                    cb.push(c);
                }
            } else {
                let b0 = &tree_a_app[j - 1];
                for k in 0..n_blocks {
                    let b1_even = (b0[1 + 4 * k] + b0[2 + 4 * k]).scale(inv_s2);
                    let b1_odd = (b0[3 + 4 * k] + b0[4 + 4 * k]).scale(inv_s2);
                    let c = match component {
                        HaarComponent::Approx => (b1_even + b1_odd).scale(inv_s2),
                        HaarComponent::Detail => (b1_even - b1_odd).scale(inv_s2),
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
                    a_lo = a_lo + sig[a0 + off];
                    a_hi = a_hi + sig[a0 + h + off];
                    b_lo = b_lo + sig[b0 + off];
                    b_hi = b_hi + sig[b0 + h + off];
                }
                match component {
                    HaarComponent::Approx => {
                        ca.push((a_lo + a_hi).scale(val));
                        cb.push((b_lo + b_hi).scale(val));
                    }
                    HaarComponent::Detail => {
                        ca.push((a_lo - a_hi).scale(val));
                        cb.push((b_lo - b_hi).scale(val));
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

#[inline]
fn add4(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

#[inline]
fn sub4(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}

#[inline]
fn map_complex_ortho3(w: [f64; 4], norm: f64, out: &mut [f64]) {
    let mut z = [Complex64::ZERO; 3];
    for (mi, &col) in INDEP_MAPS.iter().enumerate() {
        let mut acc = Complex64::ZERO;
        for (b, &wb) in w.iter().enumerate() {
            acc = acc + MAPPINGS[b][col].scale(wb);
        }
        z[mi] = acc;
    }
    out[0] = z[2].re * FRAC_1_SQRT_2 * norm;
    out[1] = -z[2].im * FRAC_1_SQRT_2 * norm;
    out[2] = (z[0].re + z[1].re - z[2].re) * 0.5 * norm;
}

pub struct HaarIndex {
    csum: Vec<[u32; 4]>,
}

impl HaarIndex {
    pub fn new(tx: &[u8]) -> Self {
        let mut csum = Vec::with_capacity(tx.len() + 1);
        let mut acc = [0u32; 4];
        csum.push(acc);
        for &b in tx {
            if b < 4 {
                acc[b as usize] += 1;
            }
            csum.push(acc);
        }
        Self { csum }
    }

    #[inline]
    fn range_counts(&self, lo: i64, hi: i64) -> [f64; 4] {
        let n = (self.csum.len() - 1) as i64;
        let a = lo.clamp(0, n) as usize;
        let b = hi.clamp(0, n) as usize;
        if b <= a {
            return [0.0; 4];
        }
        let (ca, cb) = (self.csum[a], self.csum[b]);
        [
            (cb[0] - ca[0]) as f64,
            (cb[1] - ca[1]) as f64,
            (cb[2] - ca[2]) as f64,
            (cb[3] - ca[3]) as f64,
        ]
    }

    #[inline]
    pub fn eval_site_features(&self, tx_pos: i64, out: &mut [f64; SITE_FEAT_DIM]) {
        let p0 = tx_pos - 1;
        let p2 = p0 + 2;

        let l64_hi = self.range_counts(p0 - 64, p0 - 32);
        let l32_hi = self.range_counts(p0 - 32, p0 - 16);
        let l16_hi = self.range_counts(p0 - 16, p0 - 8);
        let l8_hi = self.range_counts(p0 - 8, p0 - 4);
        let lm4 = self.range_counts(p0 - 4, p0 - 3);
        let lm3 = self.range_counts(p0 - 3, p0 - 2);
        let lm2 = self.range_counts(p0 - 2, p0 - 1);
        let lm1 = self.range_counts(p0 - 1, p0);

        let r1 = self.range_counts(p2, p2 + 1);
        let r2 = self.range_counts(p2 + 1, p2 + 2);
        let r3 = self.range_counts(p2 + 2, p2 + 3);
        let r4 = self.range_counts(p2 + 3, p2 + 4);
        let r8_hi = self.range_counts(p2 + 4, p2 + 8);
        let r16_hi = self.range_counts(p2 + 8, p2 + 16);
        let r32_hi = self.range_counts(p2 + 16, p2 + 32);
        let r64_hi = self.range_counts(p2 + 32, p2 + 64);

        let l_p2_far = add4(lm4, lm3);
        let l_p2_near = add4(lm2, lm1);
        let l4_near = add4(l_p2_far, l_p2_near);
        let l8_near = add4(l8_hi, l4_near);
        let l16_near = add4(l16_hi, l8_near);
        let l32_near = add4(l32_hi, l16_near);
        let l64 = add4(l64_hi, l32_near);

        let r_p2_near = add4(r1, r2);
        let r_p2_far = add4(r3, r4);
        let r4_near = add4(r_p2_near, r_p2_far);
        let r8_near = add4(r4_near, r8_hi);
        let r16_near = add4(r8_near, r16_hi);
        let r32_near = add4(r16_near, r32_hi);
        let r64 = add4(r32_near, r64_hi);

        let s128 = 1.0 / 128.0f64.sqrt();
        let s64 = 1.0 / 8.0;
        let s32 = 1.0 / 32.0f64.sqrt();
        let s16 = 1.0 / 4.0;
        let s8 = 1.0 / 8.0f64.sqrt();
        let s4 = 0.5;
        let s2 = FRAC_1_SQRT_2;

        map_complex_ortho3(add4(l64, r64), s128, &mut out[0..3]);
        map_complex_ortho3(sub4(l64, r64), s128, &mut out[3..6]);

        map_complex_ortho3(sub4(l64_hi, l32_near), s64, &mut out[6..9]);
        map_complex_ortho3(sub4(l32_hi, l16_near), s32, &mut out[9..12]);
        map_complex_ortho3(sub4(l16_hi, l8_near), s16, &mut out[12..15]);
        map_complex_ortho3(sub4(l8_hi, l4_near), s8, &mut out[15..18]);
        map_complex_ortho3(sub4(l_p2_far, l_p2_near), s4, &mut out[18..21]);
        map_complex_ortho3(sub4(lm4, lm3), s2, &mut out[21..24]);
        map_complex_ortho3(sub4(lm2, lm1), s2, &mut out[24..27]);

        map_complex_ortho3(sub4(r32_near, r64_hi), s64, &mut out[27..30]);
        map_complex_ortho3(sub4(r16_near, r32_hi), s32, &mut out[30..33]);
        map_complex_ortho3(sub4(r8_near, r16_hi), s16, &mut out[33..36]);
        map_complex_ortho3(sub4(r4_near, r8_hi), s8, &mut out[36..39]);
        map_complex_ortho3(sub4(r_p2_near, r_p2_far), s4, &mut out[39..42]);
        map_complex_ortho3(sub4(r1, r2), s2, &mut out[42..45]);
        map_complex_ortho3(sub4(r3, r4), s2, &mut out[45..48]);
    }
}
