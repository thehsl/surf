use rayon::prelude::*;

use crate::gff3::OrientedTx;
use crate::seq::{Motif2, NUM_MOTIF2};
use crate::site::IndexedGenome;

const MIN_MOTIF_PAIR_DIV: usize = 2000;

pub struct MotifPairModel {
    pub donor_mask: [bool; NUM_MOTIF2],
    pub acc_mask: [bool; NUM_MOTIF2],
    allowed: [u16; NUM_MOTIF2],
}

impl MotifPairModel {
    pub fn fit(oriented: &[OrientedTx<'_>], genome: &IndexedGenome<'_>) -> Option<Self> {
        let (raw_counts, total_pairs) = oriented
            .par_iter()
            .fold(
                || ([[0usize; NUM_MOTIF2]; NUM_MOTIF2], 0usize),
                |(mut counts, mut total), tr| {
                    if let Some(view) = genome.view(tr.seqid, tr.strand) {
                        for &(is, ie) in &tr.introns {
                            if let (Some(dm), Some(am)) =
                                (Motif2::at(view.seq, is), Motif2::at(view.seq, ie - 1))
                            {
                                counts[dm.index()][am.index()] += 1;
                                total += 1;
                            }
                        }
                    }
                    (counts, total)
                },
            )
            .reduce(
                || ([[0usize; NUM_MOTIF2]; NUM_MOTIF2], 0usize),
                |(mut c1, t1), (c2, t2)| {
                    for dm in 0..NUM_MOTIF2 {
                        for am in 0..NUM_MOTIF2 {
                            c1[dm][am] += c2[dm][am];
                        }
                    }
                    (c1, t1 + t2)
                },
            );
        if total_pairs < 4 {
            return None;
        }

        let min_pair = 1.max(total_pairs / MIN_MOTIF_PAIR_DIV);
        let mut donor_mask = [false; NUM_MOTIF2];
        let mut acc_mask = [false; NUM_MOTIF2];
        let mut allowed = [0u16; NUM_MOTIF2];
        let mut valid_total = 0usize;
        for (dm, row) in raw_counts.iter().enumerate() {
            for (am, &c) in row.iter().enumerate() {
                if c >= min_pair {
                    donor_mask[dm] = true;
                    acc_mask[am] = true;
                    allowed[dm] |= 1u16 << am;
                    valid_total += c;
                }
            }
        }
        if valid_total < 4 {
            return None;
        }

        Some(Self {
            donor_mask,
            acc_mask,
            allowed,
        })
    }

    #[inline]
    pub fn contains(&self, dm: Motif2, am: Motif2) -> bool {
        (self.allowed[dm.index()] & (1u16 << am.index())) != 0
    }
}
