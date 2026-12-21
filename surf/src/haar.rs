pub const SITE_RINGS: &[(i64, i64)] = &[
    (-64, -32),
    (-32, -16),
    (-16, -8),
    (-8, -4),
    (-4, -3),
    (-3, -2),
    (-2, -1),
    (-1, 0),
    (2, 3),
    (3, 4),
    (4, 5),
    (5, 6),
    (6, 10),
    (10, 18),
    (18, 34),
    (34, 66),
];
pub const SITE_FEAT_DIM: usize = 3 * SITE_RINGS.len();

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
    pub fn eval_site_features(&self, tx_pos: i64, out: &mut [f64; SITE_FEAT_DIM]) {
        let n = (self.csum.len() - 1) as i64;
        let p0 = tx_pos - 1;
        for (ri, &(dl, dr)) in SITE_RINGS.iter().enumerate() {
            let a = (p0 + dl).clamp(0, n) as usize;
            let b = (p0 + dr).clamp(0, n) as usize;
            let base = ri * 3;
            if b <= a {
                out[base..base + 3].fill(0.0);
                continue;
            }
            let scale = 1.0 / ((dr - dl) as f64).sqrt();
            let (ca, cb) = (self.csum[a], self.csum[b]);
            let c0 = (cb[0] - ca[0]) as f64;
            let c1 = (cb[1] - ca[1]) as f64;
            let c2 = (cb[2] - ca[2]) as f64;
            let c3 = (cb[3] - ca[3]) as f64;
            out[base] = (c0 - c3) * scale;
            out[base + 1] = (c1 - c2) * scale;
            out[base + 2] = (c0 + c3 - c1 - c2) * scale;
        }
    }
}
