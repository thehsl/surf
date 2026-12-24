use std::f64::consts::FRAC_1_SQRT_2;

pub const HAAR_HALF_WIDTH: i64 = 64;
pub const ORTHO_HAAR_OPS: [(i64, i64, i64, i64, f64); 16] = [
    (-HAAR_HALF_WIDTH, 0, 0, HAAR_HALF_WIDTH, 1.0),
    (-HAAR_HALF_WIDTH, 0, 0, HAAR_HALF_WIDTH, -1.0),
    (-HAAR_HALF_WIDTH, -32, -32, 0, -1.0),
    (-32, -16, -16, 0, -1.0),
    (-16, -8, -8, 0, -1.0),
    (-8, -4, -4, 0, -1.0),
    (-4, -2, -2, 0, -1.0),
    (-4, -3, -3, -2, -1.0),
    (-2, -1, -1, 0, -1.0),
    (0, 32, 32, HAAR_HALF_WIDTH, -1.0),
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
        let (sc, ec) = (self.csum[start], self.csum[end]);
        std::array::from_fn(|b| (ec[b] - sc[b]) as f64)
    }

    #[inline]
    pub fn eval_site_features(&self, pos_1b: i64, out: &mut [f64; SITE_FEAT_DIM]) {
        let motif_start = pos_1b - 1;
        let motif_end = motif_start + 2;
        let excised = |lo: i64, hi: i64| {
            if hi <= 0 {
                self.range_counts(motif_start + lo, motif_start + hi)
            } else {
                self.range_counts(motif_end + lo, motif_end + hi)
            }
        };
        for (op_idx, &(a0, a1, b0, b1, sign)) in ORTHO_HAAR_OPS.iter().enumerate() {
            let ca = excised(a0, a1);
            let cb = excised(b0, b1);
            let norm = 1.0 / ((a1 - a0 + b1 - b0) as f64).sqrt();
            let w: [f64; 4] = std::array::from_fn(|b| ca[b] + sign * cb[b]);
            let base = op_idx * 3;
            out[base] = (w[0] - w[3]) * FRAC_1_SQRT_2 * norm;
            out[base + 1] = (w[1] - w[2]) * FRAC_1_SQRT_2 * norm;
            out[base + 2] = (w[0] - w[1] - w[2] + w[3]) * 0.5 * norm;
        }
    }
}
