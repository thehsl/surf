use std::collections::{BTreeMap, HashMap, HashSet};

use rayon::prelude::*;

use crate::eval::{EvalReport, evaluate_splicing};
use crate::gff3::{OrientedTx, Span, Transcript, merge};
use crate::haar::{PAIR_SITE_DIM, SITE_FEAT_DIM};
use crate::length::LengthModel;
use crate::pair::{MotifPairModel, PairClassifier, base_probs, fit_pair_classifier};
use crate::seq::{Motif2, Strand, TxSeqs, to_genomic_interval, to_tx_interval};
use crate::site::{IndexedGenome, SiteClassifier, StrandView, fit_site_classifier};

const STUDY_FOLDS: usize = 5;

type LocusEntry = (i64, i64, usize);

pub trait TranscriptPredictor: Sync {
    fn predict_introns(&self, view: StrandView<'_>, tx_span: Span) -> Vec<Span>;
}

struct EmptyPredictor;

impl TranscriptPredictor for EmptyPredictor {
    fn predict_introns(&self, _view: StrandView<'_>, _tx_span: Span) -> Vec<Span> {
        Vec::new()
    }
}

struct DonorNode {
    pos: i64,
    motif: Motif2,
    llr: f64,
    csum_out: [u32; 4],
    z: [f64; PAIR_SITE_DIM],
    wd: [f64; PAIR_SITE_DIM],
}

struct AccNode {
    pos: i64,
    motif: Motif2,
    llr: f64,
    csum_in: [u32; 4],
    z: [f64; PAIR_SITE_DIM],
}

pub struct SpliceModel {
    donor: SiteClassifier,
    acceptor: SiteClassifier,
    pair: Option<PairClassifier>,
    len_mdl: LengthModel,
    motifs: MotifPairModel,
}

impl SpliceModel {
    pub fn fit(train_transcripts: &[Transcript], genome: &IndexedGenome<'_>) -> Option<Self> {
        let oriented: Vec<OrientedTx<'_>> = train_transcripts
            .par_iter()
            .filter_map(|tr| {
                let st = tr.strand_enum()?;
                let view = genome.view(&tr.seqid, st)?;
                tr.orient(view.seq.len() as i64)
            })
            .collect();
        if oriented.is_empty() {
            return None;
        }

        let motifs = MotifPairModel::fit(&oriented, genome)?;
        let mut raw_spans: HashMap<(&str, Strand), Vec<Span>> = HashMap::new();
        let mut donor_pos: HashMap<(&str, Strand), HashSet<i64>> = HashMap::new();
        let mut acc_pos: HashMap<(&str, Strand), HashSet<i64>> = HashMap::new();

        for tr in &oriented {
            let Some(view) = genome.view(tr.seqid, tr.strand) else {
                continue;
            };
            let key = (tr.seqid, tr.strand);
            raw_spans.entry(key).or_default().push(tr.span);
            for &(is, ie) in &tr.introns {
                if let (Some(dm), Some(am)) =
                    (Motif2::at(view.seq, is), Motif2::at(view.seq, ie - 1))
                    && motifs.contains(dm, am)
                {
                    donor_pos.entry(key).or_default().insert(is);
                    acc_pos.entry(key).or_default().insert(ie - 1);
                }
            }
        }

        let merged: HashMap<(&str, Strand), Vec<Span>> =
            raw_spans.into_iter().map(|(k, v)| (k, merge(&v))).collect();
        let merged_bases: usize = merged
            .values()
            .flat_map(|v| v.iter())
            .map(|&(a, b)| (b - a + 1).max(0) as usize)
            .sum();

        let len_mdl = LengthModel::fit(&oriented);
        let (donor, d_hits) =
            fit_site_classifier(genome, &merged, &donor_pos, motifs.donor_mask, merged_bases)?;
        let (acceptor, a_hits) =
            fit_site_classifier(genome, &merged, &acc_pos, motifs.acc_mask, merged_bases)?;
        let pair = fit_pair_classifier(&oriented, genome, &d_hits, &a_hits, &motifs);

        Some(Self {
            donor,
            acceptor,
            pair,
            len_mdl,
            motifs,
        })
    }

    pub fn decode_introns(&self, view: StrandView<'_>, (tx_lo, tx_hi): Span) -> Vec<Span> {
        let t_len = tx_hi - tx_lo + 1;
        if t_len < 6 {
            return Vec::new();
        }

        let (mut donors, mut accs) = (Vec::new(), Vec::new());
        let mut feat = [0.0; SITE_FEAT_DIM];
        for p in (tx_lo + 1)..=(tx_hi - 2) {
            let Some(m) = Motif2::at(view.seq, p) else {
                continue;
            };
            let is_d = p <= tx_hi - 4 && self.donor.accepts_motif(m);
            let is_a = p >= tx_lo + 3 && self.acceptor.accepts_motif(m);
            if !is_d && !is_a {
                continue;
            }
            view.haar.eval_site_features(view.seq, p, &mut feat);
            let lo_d = if is_d {
                self.donor.log_odds(&feat, m)
            } else {
                f64::NEG_INFINITY
            };
            let lo_a = if is_a {
                self.acceptor.log_odds(&feat, m)
            } else {
                f64::NEG_INFINITY
            };
            let d_hit = is_d && self.donor.is_candidate(lo_d);
            let a_hit = is_a && self.acceptor.is_candidate(lo_a);
            if !d_hit && !a_hit {
                continue;
            }
            let raw_pair = if self.pair.is_some() {
                view.haar.eval_pair_site(view.seq, p)
            } else {
                [0.0; PAIR_SITE_DIM]
            };
            if d_hit {
                let (z, wd) = self
                    .pair
                    .as_ref()
                    .map_or(([0.0; PAIR_SITE_DIM], [0.0; PAIR_SITE_DIM]), |pc| {
                        pc.prep_donor(raw_pair)
                    });
                donors.push(DonorNode {
                    pos: p,
                    motif: m,
                    llr: self.donor.bp_llr(lo_d),
                    csum_out: view.haar.prefix_counts(p + 1),
                    z,
                    wd,
                });
            }
            if a_hit {
                let z = self
                    .pair
                    .as_ref()
                    .map_or([0.0; PAIR_SITE_DIM], |pc| pc.prep_acceptor(raw_pair));
                accs.push(AccNode {
                    pos: p,
                    motif: m,
                    llr: self.acceptor.bp_llr(lo_a),
                    csum_in: view.haar.prefix_counts(p - 1),
                    z,
                });
            }
        }
        if donors.is_empty() || accs.is_empty() {
            return Vec::new();
        }

        let tx_prob = base_probs(
            view.haar.prefix_counts(tx_lo - 1),
            view.haar.prefix_counts(tx_hi),
        );
        let null_lp = self.len_mdl.exon_log_prob(t_len);
        let mut don_sc = vec![f64::NEG_INFINITY; donors.len()];
        let mut don_prev = vec![usize::MAX; donors.len()];
        let mut acc_sc = vec![f64::NEG_INFINITY; accs.len()];
        let mut acc_prev = vec![usize::MAX; accs.len()];
        let mut di_ready = 0usize;

        for (j, a_node) in accs.iter().enumerate() {
            while di_ready < donors.len() && donors[di_ready].pos + 2 <= a_node.pos {
                let d_pos = donors[di_ready].pos;
                let mut best_sc = self.len_mdl.exon_log_prob(d_pos - tx_lo) - null_lp;
                let mut best_aj = usize::MAX;
                for aj in 0..j {
                    let ex_len = d_pos - accs[aj].pos - 2;
                    if ex_len < 1 {
                        break;
                    }
                    let prev = acc_sc[aj];
                    if prev > f64::NEG_INFINITY {
                        let sc = prev + self.len_mdl.exon_log_prob(ex_len);
                        if sc > best_sc {
                            best_sc = sc;
                            best_aj = aj;
                        }
                    }
                }
                don_sc[di_ready] = best_sc;
                don_prev[di_ready] = best_aj;
                di_ready += 1;
            }

            let mut best_sc = f64::NEG_INFINITY;
            let mut best_i = usize::MAX;
            for (i, d_node) in donors[..di_ready].iter().enumerate() {
                let Some(pmi) = self.motifs.pmi(d_node.motif, a_node.motif) else {
                    continue;
                };
                let pre = don_sc[i];
                if pre == f64::NEG_INFINITY {
                    continue;
                }
                let ilen = a_node.pos - d_node.pos + 2;
                let pair_llr = self.pair.as_ref().map_or(0.0, |pc| {
                    pc.score_llr(
                        &d_node.z,
                        &d_node.wd,
                        &a_node.z,
                        d_node.csum_out,
                        a_node.csum_in,
                        &tx_prob,
                    )
                });
                let sc = pre
                    + self.len_mdl.splice_prior
                    + self.len_mdl.intron_log_prob(ilen)
                    + d_node.llr
                    + a_node.llr
                    + pmi
                    + pair_llr;
                if sc > best_sc {
                    best_sc = sc;
                    best_i = i;
                }
            }
            acc_sc[j] = best_sc;
            acc_prev[j] = best_i;
        }

        let mut best_end = (0.0f64, usize::MAX);
        for (j, &sc) in acc_sc.iter().enumerate() {
            if sc > f64::NEG_INFINITY {
                let total = sc + self.len_mdl.exon_log_prob(tx_hi - accs[j].pos - 1);
                if total > best_end.0 {
                    best_end = (total, j);
                }
            }
        }
        if best_end.1 == usize::MAX {
            return Vec::new();
        }

        let (mut introns, mut cur_j) = (Vec::new(), best_end.1);
        while cur_j != usize::MAX {
            let cur_i = acc_prev[cur_j];
            introns.push((donors[cur_i].pos, accs[cur_j].pos + 1));
            cur_j = don_prev[cur_i];
        }
        introns.reverse();
        introns
    }
}

impl TranscriptPredictor for SpliceModel {
    fn predict_introns(&self, view: StrandView<'_>, tx_span: Span) -> Vec<Span> {
        self.decode_introns(view, tx_span)
    }
}

pub fn predict_transcripts<P: TranscriptPredictor + ?Sized>(
    predictor: &P,
    transcripts: &[Transcript],
    genome: &IndexedGenome<'_>,
) -> Vec<Transcript> {
    let mut order: Vec<usize> = (0..transcripts.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        let la = transcripts[a].span.1 - transcripts[a].span.0;
        let lb = transcripts[b].span.1 - transcripts[b].span.0;
        lb.cmp(&la)
    });
    let computed: Vec<(usize, Option<Transcript>)> = order
        .into_par_iter()
        .map(|idx| {
            let tr = &transcripts[idx];
            let pred = (|| {
                let st = tr.strand_enum()?;
                let view = genome.view(&tr.seqid, st)?;
                let tx_len = view.seq.len() as i64;
                let sc = st.code();
                let tx_span = to_tx_interval(tr.span.0, tr.span.1 - tr.span.0 + 1, sc, tx_len);
                let pred_tx = predictor.predict_introns(view, tx_span);
                let mut introns: Vec<Span> = pred_tx
                    .iter()
                    .map(|&(a, b)| to_genomic_interval(a, b, sc, tx_len))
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
            })();
            (idx, pred)
        })
        .collect();
    let mut slots: Vec<Option<Transcript>> = vec![None; transcripts.len()];
    for (idx, pred) in computed {
        slots[idx] = pred;
    }
    slots.into_iter().flatten().collect()
}

pub fn select_canonical_transcripts(transcripts: &[Transcript]) -> Vec<Transcript> {
    let mut by_gene: BTreeMap<(&str, Strand, &str), Vec<&Transcript>> = BTreeMap::new();
    for tr in transcripts {
        if let Some(st) = tr.strand_enum()
            && tr.span.1 >= tr.span.0
        {
            by_gene
                .entry((&tr.seqid, st, &tr.gid))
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
    let mut by_ss: BTreeMap<(&str, &str), Vec<LocusEntry>> = BTreeMap::new();
    for (i, tr) in transcripts.iter().enumerate() {
        by_ss
            .entry((&tr.seqid, &tr.strand))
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

pub fn predict_self(transcripts: &[Transcript], tx_seqs: &TxSeqs<'_>) -> Vec<Transcript> {
    let genome = IndexedGenome::build(transcripts, tx_seqs);
    match SpliceModel::fit(transcripts, &genome) {
        Some(model) => predict_transcripts(&model, transcripts, &genome),
        None => predict_transcripts(&EmptyPredictor, transcripts, &genome),
    }
}

pub fn run_study(transcripts: &[Transcript], tx_seqs: &TxSeqs<'_>) -> EvalReport {
    let canon = select_canonical_transcripts(transcripts);
    let genome = IndexedGenome::build(&canon, tx_seqs);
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
        if let Some(model) = SpliceModel::fit(&train, &genome) {
            preds.extend(predict_transcripts(&model, &test, &genome));
        }
    }
    evaluate_splicing(&canon, &preds)
}
