use std::ops::{Add, Sub};

pub const HAAR_HALF_WIDTHS: &[usize] = &[1, 2, 4, 8, 16, 32];
pub const PAIRING_HAAR_HALF_WIDTH: usize = 8192;
pub const SITE_FEAT_DIM: usize = 24 * HAAR_HALF_WIDTHS.len();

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
    fn range_counts(&self, tx: &[u8], lo: i64, hi: i64, mask: Option<(i64, i64)>) -> [f64; 4] {
        let n = tx.len() as i64;
        let a = lo.clamp(0, n) as usize;
        let b = hi.clamp(0, n) as usize;
        if b <= a {
            return [0.0; 4];
        }
        let (ca, cb) = (self.csum[a], self.csum[b]);
        let mut out = [
            (cb[0] - ca[0]) as f64,
            (cb[1] - ca[1]) as f64,
            (cb[2] - ca[2]) as f64,
            (cb[3] - ca[3]) as f64,
        ];
        if let Some((m0, m1)) = mask {
            for m in [m0, m1] {
                if m >= lo && m < hi && m >= 0 && m < n {
                    let code = tx[m as usize];
                    if code < 4 {
                        out[code as usize] -= 1.0;
                    }
                }
            }
        }
        out
    }

    #[inline]
    pub fn eval_scale_12(
        &self,
        tx: &[u8],
        c: i64,
        half_width: usize,
        mask: Option<(i64, i64)>,
    ) -> [f64; 12] {
        let h = half_width as i64;
        let q = (half_width / 2).max(1) as i64;
        let val = 1.0 / (4.0 * half_width as f64).sqrt();
        let rl = self.range_counts(tx, c - h, c, mask);
        let rr = self.range_counts(tx, c, c + h, mask);
        let il = self.range_counts(tx, c - h + q, c + q, mask);
        let ir = self.range_counts(tx, c + q, c + h + q, mask);

        let mut dr = [0.0; 4];
        let mut di = [0.0; 4];
        let mut ar = [0.0; 4];
        let mut ai = [0.0; 4];
        for b in 0..4 {
            dr[b] = val * (rl[b] - rr[b]);
            di[b] = val * (il[b] - ir[b]);
            ar[b] = val * (rl[b] + rr[b]);
            ai[b] = val * (il[b] + ir[b]);
        }
        [
            dr[0] - di[1] - dr[2] + di[3],
            dr[0] - dr[1] - di[2] + di[3],
            dr[0] + di[1] - di[2] - dr[3],
            di[0] + dr[1] - di[2] - dr[3],
            di[0] - di[1] + dr[2] - dr[3],
            di[0] - dr[1] + dr[2] - di[3],
            ar[0] - ai[1] - ar[2] + ai[3],
            ar[0] - ar[1] - ai[2] + ai[3],
            ar[0] + ai[1] - ai[2] - ar[3],
            ai[0] + ar[1] - ai[2] - ar[3],
            ai[0] - ai[1] + ar[2] - ar[3],
            ai[0] - ar[1] + ar[2] - ai[3],
        ]
    }

    #[inline]
    pub fn eval_12(&self, tx: &[u8], tx_pos: i64, half_width: usize) -> [f64; 12] {
        self.eval_scale_12(tx, tx_pos - 1, half_width, None)
    }

    #[inline]
    pub fn eval_site_features(&self, tx: &[u8], tx_pos: i64, out: &mut [f64]) {
        debug_assert_eq!(out.len(), SITE_FEAT_DIM);
        let half = SITE_FEAT_DIM / 2;
        let (p0, p1) = (tx_pos - 1, tx_pos);
        let mask = Some((p0, p1));
        for (off, c) in [(0usize, p0), (half, p1)] {
            for (hi, &hw) in HAAR_HALF_WIDTHS.iter().enumerate() {
                let v = self.eval_scale_12(tx, c, hw, mask);
                out[off + hi * 12..off + (hi + 1) * 12].copy_from_slice(&v);
            }
        }
    }
}
