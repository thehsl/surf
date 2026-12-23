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
    (-256, 0, 0, 256, 1.0),
    (-256, 0, 0, 256, -1.0),
    (-1024, 0, 0, 1024, 1.0),
    (-1024, 0, 0, 1024, -1.0),
    (-4096, 0, 0, 4096, 1.0),
    (-4096, 0, 0, 4096, -1.0),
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
pub(crate) fn map_complex_ortho3(w: [f64; 4], norm: f64, out: &mut [f64]) {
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
    pub fn new(seq: &[u8]) -> Self {
        let mut csum = Vec::with_capacity(seq.len() + 1);
        let mut counts = [0u32; 4];
        csum.push(counts);
        for &base in seq {
            if base < 4 {
                counts[base as usize] += 1;
            }
            csum.push(counts);
        }
        Self { csum }
    }

    #[inline]
    fn range_counts(&self, lo: i64, hi: i64) -> [f64; 4] {
        let seq_len = (self.csum.len() - 1) as i64;
        let start = lo.clamp(0, seq_len) as usize;
        let end = hi.clamp(0, seq_len) as usize;
        if end <= start {
            return [0.0; 4];
        }
        let (start_counts, end_counts) = (self.csum[start], self.csum[end]);
        [
            (end_counts[0] - start_counts[0]) as f64,
            (end_counts[1] - start_counts[1]) as f64,
            (end_counts[2] - start_counts[2]) as f64,
            (end_counts[3] - start_counts[3]) as f64,
        ]
    }

    #[inline]
    fn eval_ops(&self, pos_1b: i64, ops: &[(i64, i64, i64, i64, f64)], out: &mut [f64]) {
        let motif_start = pos_1b - 1;
        let motif_end = motif_start + 2;
        let excised_counts = |lo: i64, hi: i64| {
            if hi <= 0 {
                self.range_counts(motif_start + lo, motif_start + hi)
            } else {
                self.range_counts(motif_end + lo, motif_end + hi)
            }
        };
        for (op_idx, &(a0, a1, b0, b1, sign)) in ops.iter().enumerate() {
            let counts_a = excised_counts(a0, a1);
            let counts_b = excised_counts(b0, b1);
            let norm = 1.0 / ((a1 - a0 + b1 - b0) as f64).sqrt();
            let diff = std::array::from_fn(|base| counts_a[base] + sign * counts_b[base]);
            map_complex_ortho3(diff, norm, &mut out[op_idx * 3..op_idx * 3 + 3]);
        }
    }

    #[inline]
    pub fn eval_site_features(&self, pos_1b: i64, out: &mut [f64; SITE_FEAT_DIM]) {
        self.eval_ops(pos_1b, &ORTHO_HAAR_OPS, out);
    }

    #[inline]
    pub fn eval_site_features_extra(&self, pos_1b: i64, extra_half_width: i64, out: &mut [f64]) {
        self.eval_ops(pos_1b, &ORTHO_HAAR_OPS, &mut out[..SITE_FEAT_DIM]);
        if extra_half_width > 0 {
            let extra_ops = [
                (-extra_half_width, 0, 0, extra_half_width, 1.0),
                (-extra_half_width, 0, 0, extra_half_width, -1.0),
            ];
            self.eval_ops(
                pos_1b,
                &extra_ops,
                &mut out[SITE_FEAT_DIM..SITE_FEAT_DIM + 6],
            );
        }
    }

    #[inline]
    pub fn eval_pair_features(&self, pos_1b: i64, out: &mut [f64; PAIR_SITE_DIM]) {
        self.eval_ops(pos_1b, &PAIR_HAAR_OPS, out);
    }
}
