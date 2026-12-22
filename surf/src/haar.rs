use std::f64::consts::FRAC_1_SQRT_2;
use std::ops::Add;

pub const INDEP_MAPS: [usize; 3] = [0, 2, 4];
pub const ORTHO_HAAR_OPS: [(i64, i64, i64, i64, f64); 16] = [
    (-64, 0, 0, 64, 1.0),
    (-64, 0, 0, 64, -1.0),
    (-64, -32, -32, 0, -1.0),
    (-32, -16, -16, 0, -1.0),
    (-16, -8, -8, 0, -1.0),
    (-8, -4, -4, 0, -1.0),
    (-4, -2, -2, 0, -1.0),
    (-4, -3, -3, -2, -1.0),
    (-2, -1, -1, 0, -1.0),
    (0, 32, 32, 64, -1.0),
    (0, 16, 16, 32, -1.0),
    (0, 8, 8, 16, -1.0),
    (0, 4, 4, 8, -1.0),
    (0, 2, 2, 4, -1.0),
    (0, 1, 1, 2, -1.0),
    (2, 3, 3, 4, -1.0),
];
pub const SITE_FEAT_DIM: usize = 3 * ORTHO_HAAR_OPS.len();
pub const PAIR_HAAR_OPS: [(i64, i64, i64, i64, f64); 8] = [
    (-2048, 0, 0, 2048, 1.0),
    (-2048, 0, 0, 2048, -1.0),
    (-4096, 0, 0, 4096, 1.0),
    (-4096, 0, 0, 4096, -1.0),
    (-8192, 0, 0, 8192, 1.0),
    (-8192, 0, 0, 8192, -1.0),
    (-16384, 0, 0, 16384, 1.0),
    (-16384, 0, 0, 16384, -1.0),
];
pub const PAIR_SITE_DIM: usize = 3 * PAIR_HAAR_OPS.len();
pub const PAIR_FEAT_DIM: usize = 2 * PAIR_SITE_DIM;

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
    fn eval_ops(&self, tx_pos: i64, ops: &[(i64, i64, i64, i64, f64)], out: &mut [f64]) {
        let p0 = tx_pos - 1;
        let p2 = p0 + 2;
        let excised = |lo: i64, hi: i64| {
            if hi <= 0 {
                self.range_counts(p0 + lo, p0 + hi)
            } else {
                self.range_counts(p2 + lo, p2 + hi)
            }
        };
        for (wi, &(a0, a1, b0, b1, sign)) in ops.iter().enumerate() {
            let ca = excised(a0, a1);
            let cb = excised(b0, b1);
            let norm = 1.0 / ((a1 - a0 + b1 - b0) as f64).sqrt();
            let w = std::array::from_fn(|b| ca[b] + sign * cb[b]);
            map_complex_ortho3(w, norm, &mut out[wi * 3..wi * 3 + 3]);
        }
    }

    #[inline]
    pub fn eval_site_features(&self, tx_pos: i64, out: &mut [f64; SITE_FEAT_DIM]) {
        self.eval_ops(tx_pos, &ORTHO_HAAR_OPS, out);
    }

    #[inline]
    pub fn eval_pair_features(&self, tx_pos: i64, out: &mut [f64; PAIR_SITE_DIM]) {
        self.eval_ops(tx_pos, &PAIR_HAAR_OPS, out);
    }
}
