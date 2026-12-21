use rayon::prelude::*;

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

fn hist_to_log_density(hist: &[usize; N_LEN_BINS], min_valid: i64) -> [f64; N_LEN_BINS] {
    let min_b = len_to_bin(min_valid);
    let n_bins = (N_LEN_BINS - min_b) as f64;
    let total: f64 = hist[min_b..].iter().map(|&c| c as f64).sum::<f64>() + n_bins;
    let mut lp = [f64::NEG_INFINITY; N_LEN_BINS];
    for b in min_b..N_LEN_BINS {
        let p = (hist[b] as f64 + 1.0) / total;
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
        let n_tx = oriented.len();
        let (int_hist, ex_hist, n_int) = oriented
            .par_iter()
            .fold(
                || ([0usize; N_LEN_BINS], [0usize; N_LEN_BINS], 0usize),
                |(mut ih, mut eh, mut ni), tr| {
                    if tr.introns.is_empty() {
                        let l = tr.span.1 - tr.span.0 + 1;
                        if l >= 1 {
                            eh[len_to_bin(l)] += 1;
                        }
                        return (ih, eh, ni);
                    }
                    eh[len_to_bin((tr.introns[0].0 - tr.span.0).max(1))] += 1;
                    eh[len_to_bin((tr.span.1 - tr.introns.last().unwrap().1).max(1))] += 1;
                    for &(is, ie) in &tr.introns {
                        let l = ie - is + 1;
                        if l >= 4 {
                            ih[len_to_bin(l)] += 1;
                        }
                        ni += 1;
                    }
                    for w in tr.introns.windows(2) {
                        if w[1].0 - w[0].1 > 1 {
                            eh[len_to_bin(w[1].0 - w[0].1 - 1)] += 1;
                        }
                    }
                    (ih, eh, ni)
                },
            )
            .reduce(
                || ([0usize; N_LEN_BINS], [0usize; N_LEN_BINS], 0usize),
                |(mut ih1, mut eh1, ni1), (ih2, eh2, ni2)| {
                    for b in 0..N_LEN_BINS {
                        ih1[b] += ih2[b];
                        eh1[b] += eh2[b];
                    }
                    (ih1, eh1, ni1 + ni2)
                },
            );

        let splice_prior = ((n_int + 1) as f64 / (n_tx + n_int + 2) as f64).ln();

        Self {
            intron_lp: hist_to_log_density(&int_hist, 4),
            exon_lp: hist_to_log_density(&ex_hist, 1),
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
