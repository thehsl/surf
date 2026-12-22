use std::f64::consts::FRAC_1_SQRT_2;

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
        let (a, b) = (lo.clamp(0, n) as usize, hi.clamp(0, n) as usize);
        if b <= a {
            return [0.0; 4];
        }
        let (ca, cb) = (self.csum[a], self.csum[b]);
        std::array::from_fn(|i| (cb[i] - ca[i]) as f64)
    }

    #[inline]
    pub fn eval_site_features(&self, tx_pos: i64, out: &mut [f64; SITE_FEAT_DIM]) {
        let p0 = tx_pos - 1;
        let excised = |lo: i64, hi: i64| {
            let base = if hi <= 0 { p0 } else { p0 + 2 };
            self.range_counts(base + lo, base + hi)
        };
        for (wi, &(a0, a1, b0, b1, sign)) in ORTHO_HAAR_OPS.iter().enumerate() {
            let (ca, cb) = (excised(a0, a1), excised(b0, b1));
            let norm = 1.0 / ((a1 - a0 + b1 - b0) as f64).sqrt();
            let w: [f64; 4] = std::array::from_fn(|b| ca[b] + sign * cb[b]);
            let base = wi * 3;
            out[base] = (w[0] - w[3]) * FRAC_1_SQRT_2 * norm;
            out[base + 1] = (w[1] - w[2]) * FRAC_1_SQRT_2 * norm;
            out[base + 2] = (w[0] - w[1] - w[2] + w[3]) * 0.5 * norm;
        }
    }
}
