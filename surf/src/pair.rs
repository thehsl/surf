use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use crate::gff3::OrientedTx;
use crate::haar::{PAIR_FEAT_DIM, PAIR_SITE_DIM};
use crate::mlp::{MLP_HIDDEN, MlpModel, RowSource, fit_mlp};
use crate::seq::{Motif2, NUM_MOTIF2, Strand};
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

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

struct PairRows<'a> {
    d_feats: &'a [[f64; PAIR_SITE_DIM]],
    a_feats: &'a [[f64; PAIR_SITE_DIM]],
    pairs: &'a [(u32, u32)],
}

impl RowSource for PairRows<'_> {
    fn nrows(&self) -> usize {
        self.pairs.len()
    }

    fn ncols(&self) -> usize {
        PAIR_FEAT_DIM
    }

    fn for_each_row<F: FnMut(usize, &[f64])>(&self, start: usize, end: usize, mut f: F) {
        let mut feat = [0.0f64; PAIR_FEAT_DIM];
        for r in start..end {
            let (di, ai) = self.pairs[r];
            feat[..PAIR_SITE_DIM].copy_from_slice(&self.d_feats[di as usize]);
            feat[PAIR_SITE_DIM..].copy_from_slice(&self.a_feats[ai as usize]);
            f(r, &feat);
        }
    }
}

pub struct PairClassifier {
    model: MlpModel,
}

impl PairClassifier {
    #[inline]
    pub fn prep_donor(&self, feat: &[f64; PAIR_SITE_DIM]) -> [f64; MLP_HIDDEN] {
        self.model.project_slice(feat, 0, true)
    }

    #[inline]
    pub fn prep_acceptor(&self, feat: &[f64; PAIR_SITE_DIM]) -> [f64; MLP_HIDDEN] {
        self.model.project_slice(feat, PAIR_SITE_DIM, false)
    }

    #[inline]
    pub fn score_logit(&self, hx: &[f64; MLP_HIDDEN], hy: &[f64; MLP_HIDDEN]) -> f64 {
        self.model.score_from_preact(hx, hy)
    }
}

pub fn fit_pair_classifier(
    oriented: &[OrientedTx<'_>],
    genome: &IndexedGenome<'_>,
    motifs: &MotifPairModel,
) -> Option<PairClassifier> {
    type PairKey<'a> = (&'a str, Strand, i64, i64);
    type SiteKey<'a> = (&'a str, Strand, i64);

    let mut global_true: HashSet<PairKey<'_>> = HashSet::new();
    for tr in oriented {
        for &(is, ie) in &tr.introns {
            global_true.insert((tr.seqid, tr.strand, is, ie - 1));
        }
    }

    let per_tx: Vec<Vec<(PairKey<'_>, bool)>> = oriented
        .par_iter()
        .filter_map(|tr| {
            if tr.introns.len() < 2 {
                return None;
            }
            let view = genome.view(tr.seqid, tr.strand)?;
            let mut valid: Vec<(i64, Motif2, i64, Motif2)> = Vec::with_capacity(tr.introns.len());
            for &(is, ie) in &tr.introns {
                let (dp, ap) = (is, ie - 1);
                if let (Some(dm), Some(am)) = (Motif2::at(view.seq, dp), Motif2::at(view.seq, ap))
                    && motifs.contains(dm, am)
                {
                    valid.push((dp, dm, ap, am));
                }
            }
            let m = valid.len();
            if m < 2 {
                return None;
            }
            let mut rng = (tr.span.0 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (tr.span.1 as u64).rotate_left(17)
                ^ (tr.strand.code() as u64);
            let mut out = Vec::with_capacity(m * 2);
            for (k, &(dp, dm, ap, _)) in valid.iter().enumerate() {
                out.push(((tr.seqid, tr.strand, dp, ap), true));
                let mut neg = None;
                let off0 = 1 + (splitmix64(&mut rng) as usize) % (m - 1);
                for step in 0..(m - 1) {
                    let j = (k + off0 + step) % m;
                    let (_, _, an, anm) = valid[j];
                    if motifs.contains(dm, anm)
                        && !global_true.contains(&(tr.seqid, tr.strand, dp, an))
                    {
                        neg = Some(an);
                        break;
                    }
                }
                if let Some(an) = neg {
                    out.push(((tr.seqid, tr.strand, dp, an), false));
                }
            }
            (!out.is_empty()).then_some(out)
        })
        .collect();

    let mut seen: HashMap<PairKey<'_>, bool> = HashMap::new();
    for list in per_tx {
        for (key, lab) in list {
            let e = seen.entry(key).or_insert(lab);
            if lab {
                *e = true;
            }
        }
    }
    let mut ordered: Vec<(PairKey<'_>, bool)> = seen.into_iter().collect();
    ordered.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let n_pos = ordered.iter().filter(|x| x.1).count();
    let n_neg = ordered.len() - n_pos;
    if n_pos < 4 || n_neg < 4 {
        return None;
    }

    let mut d_keys: Vec<SiteKey<'_>> = Vec::new();
    let mut a_keys: Vec<SiteKey<'_>> = Vec::new();
    let mut d_map: HashMap<SiteKey<'_>, u32> = HashMap::new();
    let mut a_map: HashMap<SiteKey<'_>, u32> = HashMap::new();
    let mut pairs = Vec::with_capacity(ordered.len());
    let mut y = Vec::with_capacity(ordered.len());

    for &((seqid, strand, dp, ap), lab) in &ordered {
        let di = *d_map.entry((seqid, strand, dp)).or_insert_with(|| {
            let id = d_keys.len() as u32;
            d_keys.push((seqid, strand, dp));
            id
        });
        let ai = *a_map.entry((seqid, strand, ap)).or_insert_with(|| {
            let id = a_keys.len() as u32;
            a_keys.push((seqid, strand, ap));
            id
        });
        pairs.push((di, ai));
        y.push(lab);
    }

    let d_feats: Vec<[f64; PAIR_SITE_DIM]> = d_keys
        .par_iter()
        .map(|&(seqid, strand, dp)| {
            let view = genome.view(seqid, strand).unwrap();
            let mut f = [0.0f64; PAIR_SITE_DIM];
            view.haar.eval_pair_features(dp, &mut f);
            f
        })
        .collect();

    let a_feats: Vec<[f64; PAIR_SITE_DIM]> = a_keys
        .par_iter()
        .map(|&(seqid, strand, ap)| {
            let view = genome.view(seqid, strand).unwrap();
            let mut f = [0.0f64; PAIR_SITE_DIM];
            view.haar.eval_pair_features(ap, &mut f);
            f
        })
        .collect();

    let mat = PairRows {
        d_feats: &d_feats,
        a_feats: &a_feats,
        pairs: &pairs,
    };
    let model = fit_mlp(&mat, &y, 1e-4, 30, 1337)?;
    Some(PairClassifier { model })
}
