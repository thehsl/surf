use std::collections::{BTreeMap, HashMap, HashSet};

use rayon::prelude::*;

use crate::gff3::{Span, Transcript, merge};
use crate::haar::{HaarIndex, PAIR_FEAT_DIM, PAIR_SITE_DIM, SITE_FEAT_DIM};
use crate::logreg::{LinearModel, RowSource, SiteFeatures, fit_logreg};
use crate::seq::{LUT, TxSeqs, to_genomic_interval, to_tx_interval};

const BASES: [u8; 5] = *b"ACGTN";
const STUDY_FOLDS: usize = 5;

type LocusEntry = (i64, i64, usize);
type TxEvalParts = (HashSet<i64>, HashSet<i64>, HashSet<Span>, Vec<Span>);

struct SiteClassifier {
    model: LinearModel,
    pooled_prior: f64,
    motif_prior: HashMap<[u8; 2], f64>,
    threshold: f64,
}

impl SiteClassifier {
    #[inline]
    fn flank_llr(&self, feat: &[f64; SITE_FEAT_DIM]) -> f64 {
        self.model.score(feat) - self.pooled_prior
    }

    #[inline]
    fn log_odds(&self, feat: &[f64; SITE_FEAT_DIM], motif: [u8; 2]) -> f64 {
        self.flank_llr(feat)
            + self
                .motif_prior
                .get(&motif)
                .copied()
                .unwrap_or(self.pooled_prior)
    }

    #[inline]
    fn excess(&self, feat: &[f64; SITE_FEAT_DIM], motif: [u8; 2]) -> f64 {
        self.log_odds(feat, motif) - self.threshold
    }
}

#[inline]
fn sigmoid_prob(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn best_f1_threshold(scores: &mut [(f64, bool)], n_pos: usize) -> f64 {
    scores.par_sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let (mut tp, mut fp) = (0usize, 0usize);
    let (mut best_f1, mut best_thr) = (-1.0f64, 0.0f64);
    for i in 0..scores.len() {
        if scores[i].1 {
            tp += 1;
        } else {
            fp += 1;
        }
        if i + 1 < scores.len() && scores[i + 1].0 == scores[i].0 {
            continue;
        }
        let denom = 2 * tp + fp + (n_pos - tp);
        let f1 = if denom == 0 {
            0.0
        } else {
            (2 * tp) as f64 / denom as f64
        };
        if f1 > best_f1 {
            best_f1 = f1;
            best_thr = if i + 1 < scores.len() {
                0.5 * (scores[i].0 + scores[i + 1].0)
            } else {
                scores[i].0 - 1e-6
            };
        }
    }
    best_thr
}

struct PairClassifier {
    mu_d: [f64; PAIR_SITE_DIM],
    inv_sd_d: [f64; PAIR_SITE_DIM],
    mu_a: [f64; PAIR_SITE_DIM],
    inv_sd_a: [f64; PAIR_SITE_DIM],
    w_prod: [f64; PAIR_SITE_DIM],
    w_diff: [f64; PAIR_SITE_DIM],
    bias_llr: f64,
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
            let ds = &self.d_z[di as usize];
            let as_ = &self.a_z[ai as usize];
            for j in 0..PAIR_SITE_DIM {
                feat[j] = ds[j] * as_[j];
                feat[PAIR_SITE_DIM + j] = (ds[j] - as_[j]).abs();
            }
            f(r, &feat);
        }
    }
}

impl PairClassifier {
    #[inline]
    fn prep_donor(&self, raw: [f64; PAIR_SITE_DIM]) -> [f64; PAIR_SITE_DIM] {
        zscore_pair(raw, &self.mu_d, &self.inv_sd_d)
    }

    #[inline]
    fn prep_acceptor(&self, raw: [f64; PAIR_SITE_DIM]) -> [f64; PAIR_SITE_DIM] {
        zscore_pair(raw, &self.mu_a, &self.inv_sd_a)
    }

    #[inline]
    fn pair_llr(&self, ds: &[f64; PAIR_SITE_DIM], as_: &[f64; PAIR_SITE_DIM]) -> f64 {
        let mut s = self.bias_llr;
        for j in 0..PAIR_SITE_DIM {
            s += self.w_prod[j] * (ds[j] * as_[j]) + self.w_diff[j] * (ds[j] - as_[j]).abs();
        }
        s
    }
}

#[inline]
fn decode_motif_2(tx: &[u8], pos_1b: i64) -> Option<[u8; 2]> {
    let i = usize::try_from(pos_1b - 1).ok()?;
    let pair = tx.get(i..i + 2)?;
    (pair[0] < 4 && pair[1] < 4).then_some([BASES[pair[0] as usize], BASES[pair[1] as usize]])
}

fn tx_span_and_introns(tr: &Transcript, strand: u8, tx_len: i64) -> (Span, Vec<Span>) {
    let tx_span = to_tx_interval(tr.span.0, tr.span.1 - tr.span.0 + 1, strand, tx_len);
    let mut introns: Vec<Span> = tr
        .introns
        .iter()
        .map(|&(a, b)| to_tx_interval(a, b - a + 1, strand, tx_len))
        .filter(|&(a, b)| a > tx_span.0 && b < tx_span.1 && b >= a + 3)
        .collect();
    introns.sort_unstable();
    (tx_span, introns)
}

fn fit_role_classifier(
    tx_seqs: &TxSeqs<'_>,
    indices: &HashMap<(String, u8), HaarIndex>,
    spans_by_ss: &HashMap<(String, u8), Vec<Span>>,
    pos_sites: &HashMap<(String, u8), HashSet<i64>>,
    motifs: &HashSet<[u8; 2]>,
) -> Option<SiteClassifier> {
    let mut table = [[false; 5]; 5];
    for &m in motifs {
        table[LUT[m[0] as usize] as usize][LUT[m[1] as usize] as usize] = true;
    }

    let keys: Vec<&(String, u8)> = spans_by_ss.keys().collect();
    type ScannedSeg<'a> = (&'a str, u8, &'a HaarIndex, Vec<i64>, Vec<[u8; 2]>);
    let scanned: Vec<ScannedSeg<'_>> = keys
        .par_iter()
        .filter_map(|key| {
            let spans = spans_by_ss.get(*key)?;
            let idx = indices.get(*key)?;
            let tx = tx_seqs.get(&key.0, key.1);
            let n = tx.len() as i64;
            let (mut pos_v, mut mot_v) = (Vec::new(), Vec::new());
            for &(s0, s1) in spans {
                let lo = (s0 - 1).max(0) as usize;
                let hi = (s1 - 1).min(n - 1).max(0) as usize;
                for p in lo..hi {
                    let (b0, b1) = (tx[p] as usize, tx[p + 1] as usize);
                    if table[b0][b1] {
                        pos_v.push((p + 1) as i64);
                        mot_v.push([BASES[b0], BASES[b1]]);
                    }
                }
            }
            (!pos_v.is_empty()).then_some((key.0.as_str(), key.1, idx, pos_v, mot_v))
        })
        .collect();

    let total_n: usize = scanned.iter().map(|s| s.3.len()).sum();
    if total_n < 4 {
        return None;
    }

    let mut segments = Vec::with_capacity(scanned.len());
    let mut y = Vec::with_capacity(total_n);
    let mut m_counts: HashMap<[u8; 2], (usize, usize)> = HashMap::new();
    let (mut off, mut n_pos) = (0usize, 0usize);
    for (seqid, strand, idx, pos_v, mot_v) in &scanned {
        segments.push((tx_seqs.get(seqid, *strand), *idx, pos_v.as_slice(), off));
        off += pos_v.len();
        let pset = pos_sites.get(&((*seqid).to_owned(), *strand));
        for (&p, &m) in pos_v.iter().zip(mot_v.iter()) {
            let is_p = pset.is_some_and(|s| s.contains(&p));
            n_pos += usize::from(is_p);
            let e = m_counts.entry(m).or_default();
            if is_p {
                e.0 += 1;
            } else {
                e.1 += 1;
            }
            y.push(is_p);
        }
    }
    let n_neg = total_n - n_pos;
    if n_pos < 2 || n_neg < 2 {
        return None;
    }

    let mat = SiteFeatures {
        segments: &segments,
        n_samples: total_n,
    };
    let (model, post) = fit_logreg(&mat, &y, 1.0)?;
    let pooled_prior = (n_pos as f64 / n_neg as f64).ln();
    let motif_prior: HashMap<[u8; 2], f64> = m_counts
        .into_iter()
        .map(|(m, (mp, mn))| (m, ((mp as f64 + 0.5) / (mn as f64 + 0.5)).ln()))
        .collect();

    let mut scored = Vec::with_capacity(total_n);
    let mut row = 0usize;
    for (_, _, _, _, mot_v) in &scanned {
        for &m in mot_v {
            let mp = motif_prior.get(&m).copied().unwrap_or(pooled_prior);
            scored.push((post[row] - pooled_prior + mp, y[row]));
            row += 1;
        }
    }
    let threshold = best_f1_threshold(&mut scored, n_pos);

    Some(SiteClassifier {
        model,
        pooled_prior,
        motif_prior,
        threshold,
    })
}

fn fit_pair_classifier(
    train_transcripts: &[Transcript],
    tx_seqs: &TxSeqs<'_>,
    indices: &HashMap<(String, u8), HaarIndex>,
    valid_pairs: &HashSet<([u8; 2], [u8; 2])>,
) -> Option<PairClassifier> {
    let mut seen = HashSet::new();
    let mut d_raw = Vec::new();
    let mut a_raw = Vec::new();
    let mut pairs = Vec::new();
    let mut y = Vec::new();
    let (mut n_pos, mut n_neg) = (0usize, 0usize);

    for tr in train_transcripts {
        let strand = match tr.strand.as_str() {
            "+" => 0u8,
            "-" => 1u8,
            _ => continue,
        };
        let Some(idx) = indices.get(&(tr.seqid.clone(), strand)) else {
            continue;
        };
        let tx = tx_seqs.get(&tr.seqid, strand);
        let (_, introns) = tx_span_and_introns(tr, strand, tx.len() as i64);
        if introns.len() < 2 {
            continue;
        }
        for w in introns.windows(2) {
            let (dp, ap, an) = (w[0].0, w[0].1 - 1, w[1].1 - 1);
            let (Some(dm), Some(am), Some(anm)) = (
                decode_motif_2(tx, dp),
                decode_motif_2(tx, ap),
                decode_motif_2(tx, an),
            ) else {
                continue;
            };
            for (a, m_a, lab) in [(ap, am, true), (an, anm, false)] {
                if a >= dp + 2
                    && valid_pairs.contains(&(dm, m_a))
                    && seen.insert((tr.seqid.clone(), strand, dp, a, lab))
                {
                    let di = d_raw.len() as u32;
                    let ai = a_raw.len() as u32;
                    d_raw.push(idx.eval_pair_site(tx, dp));
                    a_raw.push(idx.eval_pair_site(tx, a));
                    pairs.push((di, ai));
                    y.push(lab);
                    n_pos += usize::from(lab);
                    n_neg += usize::from(!lab);
                }
            }
        }
    }

    if n_pos < 4 || n_neg < 4 {
        return None;
    }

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

    let mat = PairRows {
        d_z: &d_z,
        a_z: &a_z,
        pairs: &pairs,
    };
    let (model, _) = fit_logreg(&mat, &y, 1.0)?;
    let pooled_prior = (n_pos as f64 / n_neg as f64).ln();

    let mut w_prod = [0.0; PAIR_SITE_DIM];
    let mut w_diff = [0.0; PAIR_SITE_DIM];
    w_prod.copy_from_slice(&model.w_eff[..PAIR_SITE_DIM]);
    w_diff.copy_from_slice(&model.w_eff[PAIR_SITE_DIM..2 * PAIR_SITE_DIM]);

    Some(PairClassifier {
        mu_d,
        inv_sd_d,
        mu_a,
        inv_sd_a,
        w_prod,
        w_diff,
        bias_llr: model.b_eff - pooled_prior,
    })
}

pub struct SpliceModel {
    donor: SiteClassifier,
    acceptor: SiteClassifier,
    pair: Option<PairClassifier>,
    valid_pairs: HashSet<([u8; 2], [u8; 2])>,
    donor_motifs: HashSet<[u8; 2]>,
    acc_motifs: HashSet<[u8; 2]>,
}

struct CandNode {
    pos: i64,
    motif: [u8; 2],
    u: f64,
    z: [f64; PAIR_SITE_DIM],
}

impl SpliceModel {
    pub fn fit(
        train_transcripts: &[Transcript],
        tx_seqs: &TxSeqs<'_>,
        indices: &HashMap<(String, u8), HaarIndex>,
    ) -> Option<Self> {
        let mut raw_spans: HashMap<(String, u8), Vec<Span>> = HashMap::new();
        let mut donor_pos: HashMap<(String, u8), HashSet<i64>> = HashMap::new();
        let mut acc_pos: HashMap<(String, u8), HashSet<i64>> = HashMap::new();
        let mut pair_counts: HashMap<([u8; 2], [u8; 2]), usize> = HashMap::new();
        let mut total_pairs = 0usize;

        for tr in train_transcripts {
            let strand = match tr.strand.as_str() {
                "+" => 0u8,
                "-" => 1u8,
                _ => continue,
            };
            let tx = tx_seqs.get(&tr.seqid, strand);
            let (tx_span, introns) = tx_span_and_introns(tr, strand, tx.len() as i64);
            if tx_span.1 < tx_span.0 {
                continue;
            }
            let key = (tr.seqid.clone(), strand);
            raw_spans.entry(key.clone()).or_default().push(tx_span);

            for &(is, ie) in &introns {
                let (d_pos, a_pos) = (is, ie - 1);
                if let (Some(dm), Some(am)) = (decode_motif_2(tx, d_pos), decode_motif_2(tx, a_pos))
                {
                    donor_pos.entry(key.clone()).or_default().insert(d_pos);
                    acc_pos.entry(key.clone()).or_default().insert(a_pos);
                    *pair_counts.entry((dm, am)).or_default() += 1;
                    total_pairs += 1;
                }
            }
        }

        if total_pairs < 4 {
            return None;
        }
        let min_pair = 1.max(total_pairs / 2000);
        let valid_pairs: HashSet<([u8; 2], [u8; 2])> = pair_counts
            .into_iter()
            .filter_map(|(p, c)| (c >= min_pair).then_some(p))
            .collect();
        let donor_motifs: HashSet<[u8; 2]> = valid_pairs.iter().map(|p| p.0).collect();
        let acc_motifs: HashSet<[u8; 2]> = valid_pairs.iter().map(|p| p.1).collect();

        let merged: HashMap<(String, u8), Vec<Span>> =
            raw_spans.into_iter().map(|(k, v)| (k, merge(&v))).collect();

        let donor = fit_role_classifier(tx_seqs, indices, &merged, &donor_pos, &donor_motifs)?;
        let acceptor = fit_role_classifier(tx_seqs, indices, &merged, &acc_pos, &acc_motifs)?;
        let pair = fit_pair_classifier(train_transcripts, tx_seqs, indices, &valid_pairs);

        Some(Self {
            donor,
            acceptor,
            pair,
            valid_pairs,
            donor_motifs,
            acc_motifs,
        })
    }

    pub fn decode_introns(&self, tx: &[u8], idx: &HaarIndex, tx_lo: i64, tx_hi: i64) -> Vec<Span> {
        if tx_hi - tx_lo + 1 < 6 {
            return Vec::new();
        }

        let (mut donors, mut accs) = (Vec::new(), Vec::new());
        let mut feat = [0.0; SITE_FEAT_DIM];
        for p in (tx_lo + 1)..=(tx_hi - 2) {
            let Some(m) = decode_motif_2(tx, p) else {
                continue;
            };
            let is_d = p <= tx_hi - 4 && self.donor_motifs.contains(&m);
            let is_a = p >= tx_lo + 3 && self.acc_motifs.contains(&m);
            if !is_d && !is_a {
                continue;
            }
            idx.eval_site_features(tx, p, &mut feat);
            let s_d = if is_d {
                self.donor.excess(&feat, m)
            } else {
                f64::NEG_INFINITY
            };
            let s_a = if is_a {
                self.acceptor.excess(&feat, m)
            } else {
                f64::NEG_INFINITY
            };
            let d_hit = s_d > 0.0;
            let a_hit = s_a > 0.0;
            if !d_hit && !a_hit {
                continue;
            }
            let raw_pair = if self.pair.is_some() {
                idx.eval_pair_site(tx, p)
            } else {
                [0.0; PAIR_SITE_DIM]
            };
            if d_hit {
                let z = self
                    .pair
                    .as_ref()
                    .map_or([0.0; PAIR_SITE_DIM], |pc| pc.prep_donor(raw_pair));
                donors.push(CandNode {
                    pos: p,
                    motif: m,
                    u: (0.5 * s_d).tanh(),
                    z,
                });
            }
            if a_hit {
                let z = self
                    .pair
                    .as_ref()
                    .map_or([0.0; PAIR_SITE_DIM], |pc| pc.prep_acceptor(raw_pair));
                accs.push(CandNode {
                    pos: p,
                    motif: m,
                    u: (0.5 * s_a).tanh(),
                    z,
                });
            }
        }
        if donors.is_empty() || accs.is_empty() {
            return Vec::new();
        }

        let mut don_prefix = vec![(0.0f64, usize::MAX); donors.len()];
        let mut acc_dp = vec![(f64::NEG_INFINITY, usize::MAX); accs.len()];
        let (mut di_ready, mut aj_ptr) = (0usize, 0usize);
        let mut best_chain = (0.0f64, usize::MAX);

        for j in 0..accs.len() {
            let a_node = &accs[j];
            while di_ready < donors.len() && donors[di_ready].pos + 2 <= a_node.pos {
                let d_pos = donors[di_ready].pos;
                while aj_ptr < j && accs[aj_ptr].pos + 3 <= d_pos {
                    if acc_dp[aj_ptr].0 > best_chain.0 {
                        best_chain = (acc_dp[aj_ptr].0, aj_ptr);
                    }
                    aj_ptr += 1;
                }
                don_prefix[di_ready] = best_chain;
                di_ready += 1;
            }

            let mut best_here = (f64::NEG_INFINITY, usize::MAX);
            for i in 0..di_ready {
                let d_node = &donors[i];
                if !self.valid_pairs.contains(&(d_node.motif, a_node.motif)) {
                    continue;
                }
                let p_pair = self
                    .pair
                    .as_ref()
                    .map_or(0.5, |pc| sigmoid_prob(pc.pair_llr(&d_node.z, &a_node.z)));
                let w = d_node.u * a_node.u * p_pair;
                if w > 0.0 {
                    let sc = don_prefix[i].0 + w;
                    if sc > best_here.0 {
                        best_here = (sc, i);
                    }
                }
            }
            acc_dp[j] = best_here;
        }

        let mut best_end = (0.0f64, usize::MAX);
        for (j, &(sc, _)) in acc_dp.iter().enumerate() {
            if sc > best_end.0 {
                best_end = (sc, j);
            }
        }
        if best_end.1 == usize::MAX {
            return Vec::new();
        }

        let (mut introns, mut cur_j) = (Vec::new(), best_end.1);
        while cur_j != usize::MAX {
            let cur_i = acc_dp[cur_j].1;
            introns.push((donors[cur_i].pos, accs[cur_j].pos + 1));
            cur_j = don_prefix[cur_i].1;
        }
        introns.reverse();
        introns
    }
}

pub fn select_canonical_transcripts(transcripts: &[Transcript]) -> Vec<Transcript> {
    let mut by_gene: BTreeMap<(String, String, String), Vec<&Transcript>> = BTreeMap::new();
    for tr in transcripts {
        if (tr.strand == "+" || tr.strand == "-") && tr.span.1 >= tr.span.0 {
            by_gene
                .entry((tr.seqid.clone(), tr.strand.clone(), tr.gid.clone()))
                .or_default()
                .push(tr);
        }
    }
    by_gene
        .into_values()
        .map(|list| {
            list.into_iter()
                .max_by(|a, b| {
                    let ex_len = |t: &Transcript| -> i64 {
                        let span_len = t.span.1 - t.span.0 + 1;
                        let int_len: i64 = t.introns.iter().map(|&(x, y)| y - x + 1).sum();
                        span_len - int_len
                    };
                    ex_len(a).cmp(&ex_len(b)).then_with(|| b.tid.cmp(&a.tid))
                })
                .unwrap()
                .clone()
        })
        .collect()
}

pub fn assign_locus_folds(transcripts: &[Transcript], n_folds: usize) -> Vec<usize> {
    let k = n_folds.max(1);
    let mut by_ss: BTreeMap<(String, String), Vec<LocusEntry>> = BTreeMap::new();
    for (i, tr) in transcripts.iter().enumerate() {
        by_ss
            .entry((tr.seqid.clone(), tr.strand.clone()))
            .or_default()
            .push((tr.span.0, tr.span.1, i));
    }
    let mut folds = vec![0usize; transcripts.len()];
    let mut locus_idx = 0usize;
    for mut list in by_ss.into_values() {
        list.sort_unstable();
        let mut cur_hi = i64::MIN;
        for (lo, hi, idx) in list {
            if lo > cur_hi {
                locus_idx += 1;
                cur_hi = hi;
            } else {
                cur_hi = cur_hi.max(hi);
            }
            folds[idx] = (locus_idx - 1) % k;
        }
    }
    folds
}

fn build_haar_indices(
    transcripts: &[Transcript],
    tx_seqs: &TxSeqs<'_>,
) -> HashMap<(String, u8), HaarIndex> {
    let keys: Vec<(String, u8)> = transcripts
        .iter()
        .filter_map(|tr| match tr.strand.as_str() {
            "+" => Some((tr.seqid.clone(), 0u8)),
            "-" => Some((tr.seqid.clone(), 1u8)),
            _ => None,
        })
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    keys.into_par_iter()
        .map(|(id, st)| {
            let hi = HaarIndex::new(tx_seqs.get(&id, st));
            ((id, st), hi)
        })
        .collect()
}

fn predict_subset(
    model: &SpliceModel,
    test_txs: &[Transcript],
    tx_seqs: &TxSeqs<'_>,
    indices: &HashMap<(String, u8), HaarIndex>,
) -> Vec<Transcript> {
    test_txs
        .par_iter()
        .filter_map(|tr| {
            let strand = match tr.strand.as_str() {
                "+" => 0u8,
                "-" => 1u8,
                _ => return None,
            };
            let tx = tx_seqs.get(&tr.seqid, strand);
            let tx_len = tx.len() as i64;
            let idx = indices.get(&(tr.seqid.clone(), strand))?;
            let (tx_lo, tx_hi) =
                to_tx_interval(tr.span.0, tr.span.1 - tr.span.0 + 1, strand, tx_len);
            let pred_tx = model.decode_introns(tx, idx, tx_lo, tx_hi);
            let mut introns: Vec<Span> = pred_tx
                .iter()
                .map(|&(a, b)| to_genomic_interval(a, b, strand, tx_len))
                .collect();
            introns.sort_unstable();
            Some(Transcript {
                seqid: tr.seqid.clone(),
                strand: tr.strand.clone(),
                gid: tr.gid.clone(),
                tid: tr.tid.clone(),
                span: tr.span,
                introns,
            })
        })
        .collect()
}

pub fn predict_self(transcripts: &[Transcript], tx_seqs: &TxSeqs<'_>) -> Vec<Transcript> {
    let indices = build_haar_indices(transcripts, tx_seqs);
    SpliceModel::fit(transcripts, tx_seqs, &indices).map_or_else(
        || {
            transcripts
                .iter()
                .map(|tr| Transcript {
                    seqid: tr.seqid.clone(),
                    strand: tr.strand.clone(),
                    gid: tr.gid.clone(),
                    tid: tr.tid.clone(),
                    span: tr.span,
                    introns: Vec::new(),
                })
                .collect()
        },
        |m| predict_subset(&m, transcripts, tx_seqs, &indices),
    )
}

pub fn run_study(transcripts: &[Transcript], tx_seqs: &TxSeqs<'_>) -> EvalReport {
    let canon = select_canonical_transcripts(transcripts);
    let indices = build_haar_indices(&canon, tx_seqs);
    let folds = assign_locus_folds(&canon, STUDY_FOLDS);
    let mut preds = Vec::with_capacity(canon.len());
    for f in 0..STUDY_FOLDS {
        let train: Vec<Transcript> = canon
            .iter()
            .zip(&folds)
            .filter(|&(_, &fl)| fl != f)
            .map(|(t, _)| t.clone())
            .collect();
        let test: Vec<Transcript> = canon
            .iter()
            .zip(&folds)
            .filter(|&(_, &fl)| fl == f)
            .map(|(t, _)| t.clone())
            .collect();
        if let Some(model) = SpliceModel::fit(&train, tx_seqs, &indices) {
            preds.extend(predict_subset(&model, &test, tx_seqs, &indices));
        }
    }
    evaluate_splicing(&canon, &preds)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MetricRow {
    pub tp: usize,
    pub fp: usize,
    pub fn_: usize,
}

impl MetricRow {
    pub fn precision(self) -> f64 {
        let d = self.tp + self.fp;
        if d == 0 {
            0.0
        } else {
            self.tp as f64 / d as f64
        }
    }

    pub fn recall(self) -> f64 {
        let d = self.tp + self.fn_;
        if d == 0 {
            0.0
        } else {
            self.tp as f64 / d as f64
        }
    }

    pub fn f1(self) -> f64 {
        let (p, r) = (self.precision(), self.recall());
        if p + r == 0.0 {
            0.0
        } else {
            2.0 * p * r / (p + r)
        }
    }
}

pub struct EvalReport {
    pub n_genes: usize,
    pub ss5: MetricRow,
    pub ss3: MetricRow,
    pub ss_all: MetricRow,
    pub intron: MetricRow,
    pub chain: MetricRow,
}

fn tally_set<T: Eq + std::hash::Hash>(truth: &HashSet<T>, pred: &HashSet<T>) -> MetricRow {
    let tp = pred.iter().filter(|x| truth.contains(*x)).count();
    MetricRow {
        tp,
        fp: pred.len() - tp,
        fn_: truth.len() - tp,
    }
}

pub fn evaluate_splicing(truth: &[Transcript], pred: &[Transcript]) -> EvalReport {
    let by_tid: HashMap<&str, &Transcript> = pred.iter().map(|t| (t.tid.as_str(), t)).collect();
    let (mut ss5, mut ss3, mut intron, mut chain) = (
        MetricRow::default(),
        MetricRow::default(),
        MetricRow::default(),
        MetricRow::default(),
    );
    let mut n_genes = 0usize;

    let extract = |tr: &Transcript| -> TxEvalParts {
        let mut ivs = tr.introns.clone();
        ivs.sort_unstable();
        let (mut d_set, mut a_set, mut i_set) = (HashSet::new(), HashSet::new(), HashSet::new());
        for &iv in &ivs {
            if iv.1 >= iv.0 {
                i_set.insert(iv);
                if tr.strand == "+" {
                    d_set.insert(iv.0);
                    a_set.insert(iv.1);
                } else {
                    d_set.insert(iv.1);
                    a_set.insert(iv.0);
                }
            }
        }
        (d_set, a_set, i_set, ivs)
    };

    let add = |dst: &mut MetricRow, r: MetricRow| {
        dst.tp += r.tp;
        dst.fp += r.fp;
        dst.fn_ += r.fn_;
    };

    for t in truth {
        let Some(&p) = by_tid.get(t.tid.as_str()) else {
            continue;
        };
        n_genes += 1;
        let (td, ta, ti, tc) = extract(t);
        let (pd, pa, pi, pc) = extract(p);
        add(&mut ss5, tally_set(&td, &pd));
        add(&mut ss3, tally_set(&ta, &pa));
        add(&mut intron, tally_set(&ti, &pi));
        if !tc.is_empty() || !pc.is_empty() {
            if tc == pc {
                chain.tp += 1;
            } else {
                if !pc.is_empty() {
                    chain.fp += 1;
                }
                if !tc.is_empty() {
                    chain.fn_ += 1;
                }
            }
        }
    }

    let ss_all = MetricRow {
        tp: ss5.tp + ss3.tp,
        fp: ss5.fp + ss3.fp,
        fn_: ss5.fn_ + ss3.fn_,
    };
    EvalReport {
        n_genes,
        ss5,
        ss3,
        ss_all,
        intron,
        chain,
    }
}

pub fn format_eval_report(r: &EvalReport) -> String {
    let mut out = format!(
        "genes: {}\n{:<14} {:<10} {:<10} {:<10} {:<8} {:<8} {:<8}\n",
        r.n_genes, "metric", "F1", "precision", "recall", "TP", "FP", "FN"
    );
    for (name, m) in [
        ("5ss", r.ss5),
        ("3ss", r.ss3),
        ("all-ss", r.ss_all),
        ("intron", r.intron),
        ("intron-chain", r.chain),
    ] {
        out.push_str(&format!(
            "{:<14} {:>6.2}%    {:>6.2}%    {:>6.2}%    {:<8} {:<8} {:<8}\n",
            name,
            m.f1() * 100.0,
            m.precision() * 100.0,
            m.recall() * 100.0,
            m.tp,
            m.fp,
            m.fn_
        ));
    }
    out.trim_end().to_owned()
}
