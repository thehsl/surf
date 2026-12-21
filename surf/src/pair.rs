use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use crate::gff3::OrientedTx;
use crate::haar::{PAIR_FEAT_DIM, PAIR_SITE_DIM};
use crate::length::{bin_range, len_to_bin};
use crate::logreg::{RowSource, fit_logreg};
use crate::seq::{Motif2, NUM_MOTIF2, Strand};
use crate::site::{HitMap, IndexedGenome};

const MIN_MOTIF_PAIR_DIV: usize = 2000;
const SPAN_COMP_DIM: usize = 6;
const PAIR_EXT_DIM: usize = PAIR_FEAT_DIM + SPAN_COMP_DIM;

pub struct MotifPairModel {
    pub donor_mask: [bool; NUM_MOTIF2],
    pub acc_mask: [bool; NUM_MOTIF2],
    pmi: [[f64; NUM_MOTIF2]; NUM_MOTIF2],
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
        let mut d_counts = [0usize; NUM_MOTIF2];
        let mut a_counts = [0usize; NUM_MOTIF2];
        let mut valid_total = 0usize;
        for (dm, row) in raw_counts.iter().enumerate() {
            for (am, &c) in row.iter().enumerate() {
                if c >= min_pair {
                    d_counts[dm] += c;
                    a_counts[am] += c;
                    valid_total += c;
                }
            }
        }
        if valid_total < 4 {
            return None;
        }

        let inv_tot = 1.0 / valid_total as f64;
        let mut pmi = [[f64::NEG_INFINITY; NUM_MOTIF2]; NUM_MOTIF2];
        for (dm, row) in raw_counts.iter().enumerate() {
            for (am, &c) in row.iter().enumerate() {
                if c >= min_pair {
                    let pda = c as f64 * inv_tot;
                    let pd = d_counts[dm] as f64 * inv_tot;
                    let pa = a_counts[am] as f64 * inv_tot;
                    pmi[dm][am] = (pda / (pd * pa)).ln();
                }
            }
        }

        Some(Self {
            donor_mask: std::array::from_fn(|i| d_counts[i] > 0),
            acc_mask: std::array::from_fn(|i| a_counts[i] > 0),
            pmi,
        })
    }

    #[inline]
    pub fn contains(&self, dm: Motif2, am: Motif2) -> bool {
        self.pmi[dm.index()][am.index()].is_finite()
    }

    #[inline]
    pub fn pmi(&self, dm: Motif2, am: Motif2) -> Option<f64> {
        let v = self.pmi[dm.index()][am.index()];
        v.is_finite().then_some(v)
    }
}

#[inline]
pub fn base_probs(c_lo: [u32; 4], c_hi: [u32; 4]) -> [f64; 4] {
    let c0 = c_hi[0].saturating_sub(c_lo[0]) as f64 + 1.0;
    let c1 = c_hi[1].saturating_sub(c_lo[1]) as f64 + 1.0;
    let c2 = c_hi[2].saturating_sub(c_lo[2]) as f64 + 1.0;
    let c3 = c_hi[3].saturating_sub(c_lo[3]) as f64 + 1.0;
    let inv = 1.0 / (c0 + c1 + c2 + c3);
    [c0 * inv, c1 * inv, c2 * inv, c3 * inv]
}

#[inline]
fn span_comp_features(
    csum_out: [u32; 4],
    csum_in: [u32; 4],
    tx_prob: &[f64; 4],
) -> [f64; SPAN_COMP_DIM] {
    let p_in = base_probs(csum_out, csum_in);
    [
        p_in[0],
        p_in[1],
        p_in[2],
        p_in[0] - tx_prob[0],
        p_in[1] - tx_prob[1],
        p_in[2] - tx_prob[2],
    ]
}

fn mean_inv_sd_pair(rows: &[[f64; PAIR_SITE_DIM]]) -> ([f64; PAIR_SITE_DIM], [f64; PAIR_SITE_DIM]) {
    let inv_n = 1.0 / rows.len().max(1) as f64;
    let mut mu = [0.0; PAIR_SITE_DIM];
    for r in rows {
        for j in 0..PAIR_SITE_DIM {
            mu[j] += r[j] * inv_n;
        }
    }
    let mut var = [0.0; PAIR_SITE_DIM];
    for r in rows {
        for j in 0..PAIR_SITE_DIM {
            var[j] += (r[j] - mu[j]).powi(2);
        }
    }
    let inv_sd = std::array::from_fn(|j| {
        let sd = (var[j] * inv_n).sqrt();
        if sd == 0.0 { 1.0 } else { 1.0 / sd }
    });
    (mu, inv_sd)
}

#[inline]
fn zscore_pair(
    raw: [f64; PAIR_SITE_DIM],
    mu: &[f64; PAIR_SITE_DIM],
    inv_sd: &[f64; PAIR_SITE_DIM],
) -> [f64; PAIR_SITE_DIM] {
    std::array::from_fn(|j| (raw[j] - mu[j]) * inv_sd[j])
}

struct PairRows<'a> {
    d_z: &'a [[f64; PAIR_SITE_DIM]],
    a_z: &'a [[f64; PAIR_SITE_DIM]],
    pairs: &'a [(u32, u32)],
    comps: &'a [[f64; SPAN_COMP_DIM]],
}

impl RowSource for PairRows<'_> {
    fn nrows(&self) -> usize {
        self.pairs.len()
    }

    fn ncols(&self) -> usize {
        PAIR_EXT_DIM
    }

    fn for_each_row<F: FnMut(usize, &[f64])>(&self, start: usize, end: usize, mut f: F) {
        let mut feat = [0.0f64; PAIR_EXT_DIM];
        for r in start..end {
            let (di, ai) = self.pairs[r];
            let ds = &self.d_z[di as usize];
            let as_ = &self.a_z[ai as usize];
            for j in 0..PAIR_SITE_DIM {
                feat[j] = ds[j] * as_[j];
                feat[PAIR_SITE_DIM + j] = (ds[j] - as_[j]).abs();
            }
            feat[PAIR_FEAT_DIM..PAIR_EXT_DIM].copy_from_slice(&self.comps[r]);
            f(r, &feat);
        }
    }
}

pub struct PairClassifier {
    mu_d: [f64; PAIR_SITE_DIM],
    inv_sd_d: [f64; PAIR_SITE_DIM],
    mu_a: [f64; PAIR_SITE_DIM],
    inv_sd_a: [f64; PAIR_SITE_DIM],
    w_prod: [f64; PAIR_SITE_DIM],
    w_diff: [f64; PAIR_SITE_DIM],
    w_comp: [f64; SPAN_COMP_DIM],
    bias_llr: f64,
}

impl PairClassifier {
    #[inline]
    pub fn prep_donor(
        &self,
        raw: [f64; PAIR_SITE_DIM],
    ) -> ([f64; PAIR_SITE_DIM], [f64; PAIR_SITE_DIM]) {
        let z = zscore_pair(raw, &self.mu_d, &self.inv_sd_d);
        let wd = std::array::from_fn(|k| self.w_prod[k] * z[k]);
        (z, wd)
    }

    #[inline]
    pub fn prep_acceptor(&self, raw: [f64; PAIR_SITE_DIM]) -> [f64; PAIR_SITE_DIM] {
        zscore_pair(raw, &self.mu_a, &self.inv_sd_a)
    }

    #[inline]
    pub fn score_llr(
        &self,
        ds: &[f64; PAIR_SITE_DIM],
        wd: &[f64; PAIR_SITE_DIM],
        as_: &[f64; PAIR_SITE_DIM],
        csum_out: [u32; 4],
        csum_in: [u32; 4],
        tx_prob: &[f64; 4],
    ) -> f64 {
        let comp = span_comp_features(csum_out, csum_in, tx_prob);
        let mut s = self.bias_llr;
        for j in 0..PAIR_SITE_DIM {
            s += wd[j] * as_[j] + self.w_diff[j] * (ds[j] - as_[j]).abs();
        }
        for j in 0..SPAN_COMP_DIM {
            s += self.w_comp[j] * comp[j];
        }
        s
    }
}

pub fn fit_pair_classifier(
    oriented: &[OrientedTx<'_>],
    genome: &IndexedGenome<'_>,
    d_hits: &HitMap<'_>,
    a_hits: &HitMap<'_>,
    motifs: &MotifPairModel,
) -> Option<PairClassifier> {
    type PairKey<'a> = (&'a str, Strand, i64, i64);
    type PairSample<'a> = (&'a str, Strand, i64, i64, [f64; 4], bool);

    let mut global_true: HashSet<PairKey<'_>> = HashSet::new();
    for tr in oriented {
        for &(is, ie) in &tr.introns {
            global_true.insert((tr.seqid, tr.strand, is, ie - 1));
        }
    }

    let per_tx: Vec<Vec<PairSample<'_>>> = oriented
        .par_iter()
        .filter_map(|tr| {
            if tr.introns.is_empty() || tr.span.1 - tr.span.0 + 1 < 6 {
                return None;
            }
            let view = genome.view(tr.seqid, tr.strand)?;
            let tx_prob = base_probs(
                view.haar.prefix_counts(tr.span.0 - 1),
                view.haar.prefix_counts(tr.span.1),
            );
            let d_list = d_hits.get(&(tr.seqid, tr.strand));
            let a_list = a_hits.get(&(tr.seqid, tr.strand));
            let mut out = Vec::new();

            for (k, &(is, ie)) in tr.introns.iter().enumerate() {
                let (dp, ap) = (is, ie - 1);
                let (Some(dm), Some(am)) = (Motif2::at(view.seq, dp), Motif2::at(view.seq, ap))
                else {
                    continue;
                };
                if !motifs.contains(dm, am) {
                    continue;
                }
                out.push((tr.seqid, tr.strand, dp, ap, tx_prob, true));

                let bin = len_to_bin(ap - dp + 2);
                let (b_lo, b_hi) = bin_range(bin);
                let mut matched = None;

                if let (Some(dl), Some(al)) = (d_list, a_list)
                    && !dl.is_empty()
                    && !al.is_empty()
                {
                    let right_0 = dl.partition_point(|x| x.0 <= ap + 1);
                    let left_0 = dl.partition_point(|x| x.0.saturating_add(b_hi - 1) < dp);
                    for step in 0..256usize {
                        let di_opt = if step % 2 == 0 {
                            let idx = right_0 + step / 2;
                            (idx < dl.len()).then_some(idx)
                        } else {
                            left_0.checked_sub(step.div_ceil(2))
                        };
                        let Some(di) = di_opt else {
                            if right_0 + step / 2 >= dl.len() && step.div_ceil(2) > left_0 {
                                break;
                            }
                            continue;
                        };
                        let (dn, dnm) = dl[di];
                        let a_min = dn + b_lo - 2;
                        let a_max = dn.saturating_add(b_hi - 2);
                        let ai_start = al.partition_point(|x| x.0 < a_min);
                        for &(an, anm) in &al[ai_start..] {
                            if an > a_max {
                                break;
                            }
                            if an >= dn + 2
                                && motifs.contains(dnm, anm)
                                && !global_true.contains(&(tr.seqid, tr.strand, dn, an))
                            {
                                matched = Some((dn, an));
                                break;
                            }
                        }
                        if matched.is_some() {
                            break;
                        }
                    }
                }

                if matched.is_none() && k + 1 < tr.introns.len() {
                    let an = tr.introns[k + 1].1 - 1;
                    if an >= dp + 2
                        && let Some(anm) = Motif2::at(view.seq, an)
                        && motifs.contains(dm, anm)
                        && !global_true.contains(&(tr.seqid, tr.strand, dp, an))
                    {
                        matched = Some((dp, an));
                    }
                }

                if let Some((dn, an)) = matched {
                    out.push((tr.seqid, tr.strand, dn, an, tx_prob, false));
                }
            }
            (!out.is_empty()).then_some(out)
        })
        .collect();

    let mut seen: HashMap<PairKey<'_>, ([f64; 4], bool)> = HashMap::new();
    for list in per_tx {
        for (seqid, strand, dp, ap, tp, lab) in list {
            let e = seen.entry((seqid, strand, dp, ap)).or_insert((tp, lab));
            if lab {
                *e = (tp, true);
            }
        }
    }

    let mut ordered: Vec<PairSample<'_>> = seen
        .into_iter()
        .map(|((s, st, d, a), (tp, l))| (s, st, d, a, tp, l))
        .collect();
    ordered.sort_unstable_by(|a, b| (a.0, a.1, a.2, a.3).cmp(&(b.0, b.1, b.2, b.3)));

    let n_pos = ordered.iter().filter(|x| x.5).count();
    let n_neg = ordered.len() - n_pos;
    if n_pos < 4 || n_neg < 4 {
        return None;
    }

    type SiteKey<'a> = (&'a str, Strand, i64);
    let mut d_keys: Vec<SiteKey<'_>> = Vec::new();
    let mut a_keys: Vec<SiteKey<'_>> = Vec::new();
    let mut d_map: HashMap<SiteKey<'_>, u32> = HashMap::new();
    let mut a_map: HashMap<SiteKey<'_>, u32> = HashMap::new();
    let mut pairs = Vec::with_capacity(ordered.len());
    let mut tx_probs = Vec::with_capacity(ordered.len());
    let mut y = Vec::with_capacity(ordered.len());

    for &(seqid, strand, dp, ap, tp, lab) in &ordered {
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
        tx_probs.push(tp);
        y.push(lab);
    }

    let d_info: Vec<([f64; PAIR_SITE_DIM], [u32; 4])> = d_keys
        .par_iter()
        .map(|&(seqid, strand, dp)| {
            let view = genome.view(seqid, strand).unwrap();
            (
                view.haar.eval_pair_site(view.seq, dp),
                view.haar.prefix_counts(dp + 1),
            )
        })
        .collect();

    let a_info: Vec<([f64; PAIR_SITE_DIM], [u32; 4])> = a_keys
        .par_iter()
        .map(|&(seqid, strand, ap)| {
            let view = genome.view(seqid, strand).unwrap();
            (
                view.haar.eval_pair_site(view.seq, ap),
                view.haar.prefix_counts(ap - 1),
            )
        })
        .collect();

    let d_raw: Vec<[f64; PAIR_SITE_DIM]> = d_info.iter().map(|x| x.0).collect();
    let a_raw: Vec<[f64; PAIR_SITE_DIM]> = a_info.iter().map(|x| x.0).collect();
    let (mu_d, inv_sd_d) = mean_inv_sd_pair(&d_raw);
    let (mu_a, inv_sd_a) = mean_inv_sd_pair(&a_raw);
    let d_z: Vec<[f64; PAIR_SITE_DIM]> = d_raw
        .into_par_iter()
        .map(|r| zscore_pair(r, &mu_d, &inv_sd_d))
        .collect();
    let a_z: Vec<[f64; PAIR_SITE_DIM]> = a_raw
        .into_par_iter()
        .map(|r| zscore_pair(r, &mu_a, &inv_sd_a))
        .collect();

    let comps: Vec<[f64; SPAN_COMP_DIM]> = pairs
        .par_iter()
        .zip(tx_probs.par_iter())
        .map(|(&(di, ai), tp)| span_comp_features(d_info[di as usize].1, a_info[ai as usize].1, tp))
        .collect();

    let mat = PairRows {
        d_z: &d_z,
        a_z: &a_z,
        pairs: &pairs,
        comps: &comps,
    };
    let (model, _) = fit_logreg(&mat, &y, 1.0)?;
    let pooled_prior = (n_pos as f64 / n_neg as f64).ln();

    let mut w_prod = [0.0; PAIR_SITE_DIM];
    let mut w_diff = [0.0; PAIR_SITE_DIM];
    let mut w_comp = [0.0; SPAN_COMP_DIM];
    w_prod.copy_from_slice(&model.w_eff[..PAIR_SITE_DIM]);
    w_diff.copy_from_slice(&model.w_eff[PAIR_SITE_DIM..PAIR_FEAT_DIM]);
    w_comp.copy_from_slice(&model.w_eff[PAIR_FEAT_DIM..PAIR_EXT_DIM]);

    Some(PairClassifier {
        mu_d,
        inv_sd_d,
        mu_a,
        inv_sd_a,
        w_prod,
        w_diff,
        w_comp,
        bias_llr: model.b_eff - pooled_prior,
    })
}
