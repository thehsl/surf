use crate::gff3::OrientedTx;

pub const N_LEN_BINS: usize = 96;

#[inline]
pub fn len_to_bin(len: i64) -> usize {
    let u = len.max(1) as u32;
    if u < 32 {
        (u - 1) as usize
    } else {
        let k = (31 - u.leading_zeros()) as usize;
        if k >= 21 {
            N_LEN_BINS - 1
        } else {
            let sub = ((u >> (k - 2)) & 3) as usize;
            31 + (k - 5) * 4 + sub
        }
    }
}

#[inline]
pub fn bin_range(b: usize) -> (i64, i64) {
    if b < 31 {
        let v = (b + 1) as i64;
        (v, v)
    } else if b >= N_LEN_BINS - 1 {
        (1i64 << 21, i64::MAX / 4)
    } else {
        let k = 5 + (b - 31) / 4;
        let sub = (b - 31) % 4;
        let step = 1i64 << (k - 2);
        let lo = (1i64 << k) + (sub as i64) * step;
        (lo, lo + step - 1)
    }
}

#[inline]
fn bin_width(b: usize) -> f64 {
    if b < 31 {
        1.0
    } else if b >= N_LEN_BINS - 1 {
        (1u64 << 21) as f64
    } else {
        let k = 5 + (b - 31) / 4;
        (1u64 << (k - 2)) as f64
    }
}

fn fit_log_density(lengths: &[i64], min_valid: i64) -> [f64; N_LEN_BINS] {
    let min_b = len_to_bin(min_valid);
    let mut hist = [0.0f64; N_LEN_BINS];
    for &l in lengths {
        if l >= min_valid {
            hist[len_to_bin(l)] += 1.0;
        }
    }
    let n_bins = (N_LEN_BINS - min_b) as f64;
    let total: f64 = hist[min_b..].iter().sum::<f64>() + n_bins;
    let mut lp = [f64::NEG_INFINITY; N_LEN_BINS];
    for b in min_b..N_LEN_BINS {
        let p = (hist[b] + 1.0) / total;
        lp[b] = (p / bin_width(b)).ln();
    }
    lp
}

pub struct LengthModel {
    intron_lp: [f64; N_LEN_BINS],
    exon_lp: [f64; N_LEN_BINS],
    pub splice_prior: f64,
}

impl LengthModel {
    pub fn fit(oriented: &[OrientedTx<'_>]) -> Self {
        let mut int_lens = Vec::new();
        let mut ex_lens = Vec::new();
        let n_tx = oriented.len();

        for tr in oriented {
            if tr.introns.is_empty() {
                ex_lens.push(tr.span.1 - tr.span.0 + 1);
                continue;
            }
            ex_lens.push((tr.introns[0].0 - tr.span.0).max(1));
            ex_lens.push((tr.span.1 - tr.introns.last().unwrap().1).max(1));
            for &(is, ie) in &tr.introns {
                int_lens.push(ie - is + 1);
            }
            for w in tr.introns.windows(2) {
                if w[1].0 - w[0].1 > 1 {
                    ex_lens.push(w[1].0 - w[0].1 - 1);
                }
            }
        }

        let n_int = int_lens.len();
        let splice_prior = ((n_int + 1) as f64 / (n_tx + n_int + 2) as f64).ln();

        Self {
            intron_lp: fit_log_density(&int_lens, 4),
            exon_lp: fit_log_density(&ex_lens, 1),
            splice_prior,
        }
    }

    #[inline]
    pub fn intron_log_prob(&self, len: i64) -> f64 {
        self.intron_lp[len_to_bin(len)]
    }

    #[inline]
    pub fn exon_log_prob(&self, len: i64) -> f64 {
        self.exon_lp[len_to_bin(len)]
    }
}
