use std::collections::{BTreeMap, HashMap, HashSet};

use rayon::prelude::*;

use crate::eval::{EvalReport, evaluate_splicing};
use crate::gff3::{OrientedTx, Span, Transcript, merge};
use crate::haar::{PAIR_SITE_DIM, SITE_FEAT_DIM};
use crate::mlp::MLP_HIDDEN;
use crate::pair::{MotifPairModel, PairClassifier, fit_pair_classifier};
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

struct SiteNode {
    pos: i64,
    motif: Motif2,
    score: f64,
    pair_h: [f64; MLP_HIDDEN],
}

fn exon_total_len(t: &Transcript) -> i64 {
    let span_len = t.span.1 - t.span.0 + 1;
    let int_len: i64 = t.introns.iter().map(|&(x, y)| y - x + 1).sum();
    span_len - int_len
}

fn cmp_transcript_pref(a: &Transcript, b: &Transcript) -> std::cmp::Ordering {
    exon_total_len(a)
        .cmp(&exon_total_len(b))
        .then_with(|| b.tid.cmp(&a.tid))
}

fn group_loci(transcripts: &[Transcript]) -> Vec<Vec<usize>> {
    let mut by_ss: BTreeMap<(&str, Strand), Vec<LocusEntry>> = BTreeMap::new();
    for (i, tr) in transcripts.iter().enumerate() {
        if let Some(st) = tr.strand_enum()
            && tr.span.1 >= tr.span.0
        {
            by_ss
                .entry((&tr.seqid, st))
                .or_default()
                .push((tr.span.0, tr.span.1, i));
        }
    }
    let mut loci = Vec::new();
    for mut list in by_ss.into_values() {
        list.sort_unstable();
        let mut cur_hi = i64::MIN;
        for (lo, hi, idx) in list {
            if lo > cur_hi {
                loci.push(vec![idx]);
                cur_hi = hi;
            } else {
                cur_hi = cur_hi.max(hi);
                loci.last_mut().unwrap().push(idx);
            }
        }
    }
    loci
}

fn select_locus_representatives(transcripts: &[Transcript]) -> Vec<&Transcript> {
    group_loci(transcripts)
        .into_iter()
        .map(|group| {
            group
                .into_iter()
                .map(|i| &transcripts[i])
                .max_by(|a, b| cmp_transcript_pref(a, b))
                .unwrap()
        })
        .collect()
}

fn scan_candidates(
    donor: &SiteClassifier,
    acceptor: &SiteClassifier,
    pair: Option<&PairClassifier>,
    view: StrandView<'_>,
    (tx_lo, tx_hi): Span,
) -> (Vec<SiteNode>, Vec<SiteNode>) {
    if tx_hi - tx_lo + 1 < 6 {
        return (Vec::new(), Vec::new());
    }
    let (mut donors, mut accs) = (Vec::new(), Vec::new());
    let mut feat = [0.0; SITE_FEAT_DIM];
    let mut pfeat = [0.0; PAIR_SITE_DIM];
    for p in (tx_lo + 1)..=(tx_hi - 2) {
        let Some(m) = Motif2::at(view.seq, p) else {
            continue;
        };
        let is_d = p <= tx_hi - 4 && donor.accepts_motif(m);
        let is_a = p >= tx_lo + 3 && acceptor.accepts_motif(m);
        if !is_d && !is_a {
            continue;
        }
        view.haar.eval_site_features(p, &mut feat);
        let d_sc = if is_d {
            donor.score(&feat)
        } else {
            f64::NEG_INFINITY
        };
        let a_sc = if is_a {
            acceptor.score(&feat)
        } else {
            f64::NEG_INFINITY
        };
        let d_hit = is_d && donor.is_candidate(d_sc);
        let a_hit = is_a && acceptor.is_candidate(a_sc);
        if !d_hit && !a_hit {
            continue;
        }
        if pair.is_some() {
            view.haar.eval_pair_features(p, &mut pfeat);
        }
        if d_hit {
            let pair_h = pair.map_or([0.0; MLP_HIDDEN], |pc| pc.prep_donor(&pfeat));
            donors.push(SiteNode {
                pos: p,
                motif: m,
                score: d_sc,
                pair_h,
            });
        }
        if a_hit {
            let pair_h = pair.map_or([0.0; MLP_HIDDEN], |pc| pc.prep_acceptor(&pfeat));
            accs.push(SiteNode {
                pos: p,
                motif: m,
                score: a_sc,
                pair_h,
            });
        }
    }
    (donors, accs)
}

fn decode_pairs(
    donors: &[SiteNode],
    accs: &[SiteNode],
    motifs: &MotifPairModel,
    pair: Option<&PairClassifier>,
) -> Vec<Span> {
    if donors.is_empty() || accs.is_empty() {
        return Vec::new();
    }
    let mut don_sc = vec![f64::NEG_INFINITY; donors.len()];
    let mut don_prev = vec![usize::MAX; donors.len()];
    let mut acc_sc = vec![f64::NEG_INFINITY; accs.len()];
    let mut acc_prev = vec![usize::MAX; accs.len()];
    let mut di_ready = 0usize;
    let mut aj_ready = 0usize;
    let mut best_pre_sc = 0.0f64;
    let mut best_pre_aj = usize::MAX;

    for (j, a_node) in accs.iter().enumerate() {
        while di_ready < donors.len() && donors[di_ready].pos + 2 <= a_node.pos {
            let d_pos = donors[di_ready].pos;
            while aj_ready < j && accs[aj_ready].pos + 3 <= d_pos {
                if acc_sc[aj_ready] > best_pre_sc {
                    best_pre_sc = acc_sc[aj_ready];
                    best_pre_aj = aj_ready;
                }
                aj_ready += 1;
            }
            don_sc[di_ready] = best_pre_sc;
            don_prev[di_ready] = best_pre_aj;
            di_ready += 1;
        }

        let mut best_sc = f64::NEG_INFINITY;
        let mut best_i = usize::MAX;
        for (i, d_node) in donors[..di_ready].iter().enumerate() {
            if !motifs.contains(d_node.motif, a_node.motif) {
                continue;
            }
            let pre = don_sc[i];
            if pre == f64::NEG_INFINITY {
                continue;
            }
            let pair_sc = pair.map_or(0.0, |pc| pc.score_logit(&d_node.pair_h, &a_node.pair_h));
            let edge = d_node.score + a_node.score + pair_sc;
            if edge <= 0.0 {
                continue;
            }
            let sc = pre + edge;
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
        if sc > best_end.0 {
            best_end = (sc, j);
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

pub struct SpliceModel {
    donor: SiteClassifier,
    acceptor: SiteClassifier,
    pair: Option<PairClassifier>,
    motifs: MotifPairModel,
}

impl SpliceModel {
    pub fn fit(train_transcripts: &[Transcript], genome: &IndexedGenome<'_>) -> Option<Self> {
        let reps = select_locus_representatives(train_transcripts);
        let oriented: Vec<OrientedTx<'_>> = reps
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

        let donor = fit_site_classifier(genome, &merged, &donor_pos, motifs.donor_mask)?;
        let acceptor = fit_site_classifier(genome, &merged, &acc_pos, motifs.acc_mask)?;
        let pair = fit_pair_classifier(&oriented, genome, &motifs);

        Some(Self {
            donor,
            acceptor,
            pair,
            motifs,
        })
    }
}

impl TranscriptPredictor for SpliceModel {
    fn predict_introns(&self, view: StrandView<'_>, tx_span: Span) -> Vec<Span> {
        let (donors, accs) = scan_candidates(
            &self.donor,
            &self.acceptor,
            self.pair.as_ref(),
            view,
            tx_span,
        );
        decode_pairs(&donors, &accs, &self.motifs, self.pair.as_ref())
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
                .max_by(|a, b| cmp_transcript_pref(a, b))
                .unwrap()
                .clone()
        })
        .collect()
}

pub fn assign_locus_folds(transcripts: &[Transcript], n_folds: usize) -> Vec<usize> {
    let k = n_folds.max(1);
    let mut folds = vec![0usize; transcripts.len()];
    for (locus_idx, group) in group_loci(transcripts).into_iter().enumerate() {
        let fold = locus_idx % k;
        for idx in group {
            folds[idx] = fold;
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
