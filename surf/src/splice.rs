use std::collections::{BTreeMap, HashMap, HashSet};

use rayon::prelude::*;

use crate::eval::{EvalReport, evaluate_splicing};
use crate::gff3::{OrientedTx, Span, Transcript, merge};
use crate::haar::SITE_FEAT_DIM;
use crate::pair::MotifPairModel;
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
    view: StrandView<'_>,
    (tx_lo, tx_hi): Span,
) -> (Vec<SiteNode>, Vec<SiteNode>) {
    if tx_hi - tx_lo + 1 < 6 {
        return (Vec::new(), Vec::new());
    }
    let (mut donors, mut accs) = (Vec::new(), Vec::new());
    let mut feat = [0.0; SITE_FEAT_DIM];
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
        if is_d {
            let sc = donor.score(&feat);
            if sc > 0.0 {
                donors.push(SiteNode {
                    pos: p,
                    motif: m,
                    score: sc,
                });
            }
        }
        if is_a {
            let sc = acceptor.score(&feat);
            if sc > 0.0 {
                accs.push(SiteNode {
                    pos: p,
                    motif: m,
                    score: sc,
                });
            }
        }
    }
    (donors, accs)
}

fn pair_candidates(donors: &[SiteNode], accs: &[SiteNode], motifs: &MotifPairModel) -> Vec<Span> {
    let mut introns = Vec::new();
    let mut di = 0usize;
    let mut ai = 0usize;
    while di < donors.len() && ai < accs.len() {
        while ai < accs.len() && accs[ai].pos < donors[di].pos + 2 {
            ai += 1;
        }
        if ai >= accs.len() {
            break;
        }
        let d_start = di;
        while di < donors.len() && donors[di].pos + 2 <= accs[ai].pos {
            di += 1;
        }
        let a_start = ai;
        while ai < accs.len() && (di == donors.len() || accs[ai].pos + 3 <= donors[di].pos) {
            ai += 1;
        }
        if ai == a_start {
            ai += 1;
        }
        let mut best: Option<(f64, i64, i64)> = None;
        for d in &donors[d_start..di] {
            for a in &accs[a_start..ai] {
                if motifs.contains(d.motif, a.motif) {
                    let sc = d.score + a.score;
                    if best.is_none_or(|b| sc > b.0) {
                        best = Some((sc, d.pos, a.pos + 1));
                    }
                }
            }
        }
        if let Some((_, is, ie)) = best {
            introns.push((is, ie));
            while di < donors.len() && donors[di].pos < ie + 2 {
                di += 1;
            }
        }
    }
    introns
}

pub struct SpliceModel {
    donor: SiteClassifier,
    acceptor: SiteClassifier,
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

        Some(Self {
            donor,
            acceptor,
            motifs,
        })
    }
}

impl TranscriptPredictor for SpliceModel {
    fn predict_introns(&self, view: StrandView<'_>, tx_span: Span) -> Vec<Span> {
        let (donors, accs) = scan_candidates(&self.donor, &self.acceptor, view, tx_span);
        pair_candidates(&donors, &accs, &self.motifs)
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
