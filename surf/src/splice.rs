use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use rayon::prelude::*;

use crate::eval::{EvalReport, evaluate_splicing};
use crate::gff3::{OrientedTx, Span, Transcript, merge};
use crate::haar::SITE_FEAT_DIM;
use crate::length::{LengthModel, N_LEN_BINS, bin_range, len_to_bin};
use crate::pair::MotifPairModel;
use crate::seq::{Motif2, NUM_MOTIF2, Strand, TxSeqs, to_genomic_interval, to_tx_interval};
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

struct BinWindowMax {
    items: Vec<(i64, f64, usize)>,
    ptrs: [usize; N_LEN_BINS],
    deqs: [VecDeque<usize>; N_LEN_BINS],
    min_bin: usize,
    max_bin: usize,
}

impl BinWindowMax {
    fn new(min_bin: usize, max_bin: usize) -> Self {
        Self {
            items: Vec::new(),
            ptrs: [0; N_LEN_BINS],
            deqs: std::array::from_fn(|_| VecDeque::new()),
            min_bin,
            max_bin: max_bin.min(N_LEN_BINS - 1),
        }
    }

    #[inline]
    fn push(&mut self, pos: i64, val: f64, id: usize) {
        if val > f64::NEG_INFINITY {
            self.items.push((pos, val, id));
        }
    }

    fn best(&mut self, query_end: i64, lp: &[f64; N_LEN_BINS]) -> (f64, usize) {
        let mut best_sc = f64::NEG_INFINITY;
        let mut best_id = usize::MAX;
        for b in self.min_bin..=self.max_bin {
            let (lo, hi) = bin_range(b);
            let pos_hi = query_end.saturating_sub(lo);
            let pos_lo = query_end.saturating_sub(hi);
            let deq = &mut self.deqs[b];
            while self.ptrs[b] < self.items.len() && self.items[self.ptrs[b]].0 <= pos_hi {
                let idx = self.ptrs[b];
                self.ptrs[b] += 1;
                let v = self.items[idx].1;
                while let Some(&back) = deq.back() {
                    if self.items[back].1 <= v {
                        deq.pop_back();
                    } else {
                        break;
                    }
                }
                deq.push_back(idx);
            }
            while let Some(&front) = deq.front() {
                if self.items[front].0 < pos_lo {
                    deq.pop_front();
                } else {
                    break;
                }
            }
            if let Some(&idx) = deq.front() {
                let sc = self.items[idx].1 + lp[b];
                if sc > best_sc {
                    best_sc = sc;
                    best_id = self.items[idx].2;
                }
            }
        }
        (best_sc, best_id)
    }
}

fn exon_total_len(t: &Transcript) -> i64 {
    let span_len = t.span.1 - t.span.0 + 1;
    let int_len: i64 = t.introns.iter().map(|&(x, y)| y - x + 1).sum();
    span_len - int_len
}

fn select_locus_representatives(transcripts: &[Transcript]) -> Vec<&Transcript> {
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
    let mut reps = Vec::new();
    for mut list in by_ss.into_values() {
        list.sort_unstable();
        let mut cur_hi = i64::MIN;
        let mut best: Option<&Transcript> = None;
        for (lo, hi, idx) in list {
            let tr = &transcripts[idx];
            if lo > cur_hi {
                if let Some(b) = best.take() {
                    reps.push(b);
                }
                cur_hi = hi;
                best = Some(tr);
            } else {
                cur_hi = cur_hi.max(hi);
                if let Some(b) = best
                    && (exon_total_len(tr) > exon_total_len(b)
                        || (exon_total_len(tr) == exon_total_len(b) && tr.tid < b.tid))
                {
                    best = Some(tr);
                }
            }
        }
        if let Some(b) = best {
            reps.push(b);
        }
    }
    reps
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
            let sc = donor.score(&feat, m);
            if sc > 0.0 {
                donors.push(SiteNode {
                    pos: p,
                    motif: m,
                    score: sc,
                });
            }
        }
        if is_a {
            let sc = acceptor.score(&feat, m);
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

fn decode_candidates(
    (tx_lo, tx_hi): Span,
    donors: &[SiteNode],
    accs: &[SiteNode],
    len_mdl: &LengthModel,
    motifs: &MotifPairModel,
    intron_bias: f64,
) -> Vec<Span> {
    if donors.is_empty() || accs.is_empty() || !intron_bias.is_finite() {
        return Vec::new();
    }
    let t_len = tx_hi - tx_lo + 1;
    let max_bin = len_to_bin(t_len);
    let null_lp = len_mdl.exon_log_prob(t_len);
    let exon_lp = len_mdl.exon_lp();
    let intron_lp = len_mdl.intron_lp();

    let mut donor_slot = [usize::MAX; NUM_MOTIF2];
    let mut active_donors = Vec::new();
    for m_idx in 0..NUM_MOTIF2 {
        if motifs.donor_mask[m_idx] {
            donor_slot[m_idx] = active_donors.len();
            active_donors.push(Motif2::from_codes((m_idx >> 2) as u8, (m_idx & 3) as u8).unwrap());
        }
    }

    let mut exon_win = BinWindowMax::new(0, max_bin);
    let mut intron_wins: Vec<BinWindowMax> = (0..active_donors.len())
        .map(|_| BinWindowMax::new(len_to_bin(4), max_bin))
        .collect();

    let mut don_prev = vec![usize::MAX; donors.len()];
    let mut acc_sc = vec![f64::NEG_INFINITY; accs.len()];
    let mut acc_prev = vec![usize::MAX; accs.len()];
    let mut di_ready = 0usize;

    for (j, a_node) in accs.iter().enumerate() {
        while di_ready < donors.len() && donors[di_ready].pos + 2 <= a_node.pos {
            let d_node = &donors[di_ready];
            let mut best_sc = len_mdl.exon_log_prob(d_node.pos - tx_lo) - null_lp;
            let mut best_aj = usize::MAX;
            let (win_sc, win_aj) = exon_win.best(d_node.pos - 2, exon_lp);
            if win_sc > best_sc {
                best_sc = win_sc;
                best_aj = win_aj;
            }
            don_prev[di_ready] = best_aj;
            let slot = donor_slot[d_node.motif.index()];
            if slot != usize::MAX && best_sc > f64::NEG_INFINITY {
                intron_wins[slot].push(d_node.pos, best_sc + d_node.score, di_ready);
            }
            di_ready += 1;
        }

        let mut best_sc = f64::NEG_INFINITY;
        let mut best_i = usize::MAX;
        for (slot, &dm) in active_donors.iter().enumerate() {
            if !motifs.contains(dm, a_node.motif) {
                continue;
            }
            let (w_sc, w_i) = intron_wins[slot].best(a_node.pos + 2, intron_lp);
            if w_sc > best_sc {
                best_sc = w_sc;
                best_i = w_i;
            }
        }
        if best_sc > f64::NEG_INFINITY {
            let total_acc = best_sc + intron_bias + a_node.score;
            acc_sc[j] = total_acc;
            acc_prev[j] = best_i;
            exon_win.push(a_node.pos, total_acc, j);
        }
    }

    let mut best_end = (0.0f64, usize::MAX);
    for (j, &sc) in acc_sc.iter().enumerate() {
        if sc > f64::NEG_INFINITY {
            let total = sc + len_mdl.exon_log_prob(tx_hi - accs[j].pos - 1);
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

fn calibrate_intron_bias(
    oriented: &[OrientedTx<'_>],
    genome: &IndexedGenome<'_>,
    donor: &SiteClassifier,
    acceptor: &SiteClassifier,
    len_mdl: &LengthModel,
    motifs: &MotifPairModel,
) -> f64 {
    let target: usize = oriented.iter().map(|tr| tr.introns.len()).sum();
    if target == 0 {
        return f64::NEG_INFINITY;
    }
    let cached: Vec<(Span, Vec<SiteNode>, Vec<SiteNode>)> = oriented
        .par_iter()
        .filter_map(|tr| {
            let view = genome.view(tr.seqid, tr.strand)?;
            let (d, a) = scan_candidates(donor, acceptor, view, tr.span);
            (!d.is_empty() && !a.is_empty()).then_some((tr.span, d, a))
        })
        .collect();
    if cached.is_empty() {
        return 0.0;
    }

    let count_at = |bias: f64| -> usize {
        cached
            .par_iter()
            .map(|(span, d, a)| decode_candidates(*span, d, a, len_mdl, motifs, bias).len())
            .sum()
    };

    let mut lo = 0.0;
    let mut hi = 0.0;
    let c0 = count_at(0.0);
    if c0 < target {
        let mut step = 1.0;
        let mut prev_c = c0;
        while step <= 1024.0 {
            hi = step;
            let c = count_at(hi);
            if c >= target || (step >= 32.0 && c == prev_c) {
                break;
            }
            lo = hi;
            prev_c = c;
            step *= 2.0;
        }
    } else if c0 > target {
        let mut step = 1.0;
        let mut prev_c = c0;
        while step <= 1024.0 {
            lo = -step;
            let c = count_at(lo);
            if c <= target || (step >= 32.0 && c == prev_c) {
                break;
            }
            hi = lo;
            prev_c = c;
            step *= 2.0;
        }
    } else {
        return 0.0;
    }

    for _ in 0..20 {
        let mid = 0.5 * (lo + hi);
        if count_at(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

pub struct SpliceModel {
    donor: SiteClassifier,
    acceptor: SiteClassifier,
    len_mdl: LengthModel,
    motifs: MotifPairModel,
    intron_bias: f64,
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

        let len_mdl = LengthModel::fit(&oriented);
        let donor = fit_site_classifier(genome, &merged, &donor_pos, motifs.donor_mask)?;
        let acceptor = fit_site_classifier(genome, &merged, &acc_pos, motifs.acc_mask)?;
        let intron_bias =
            calibrate_intron_bias(&oriented, genome, &donor, &acceptor, &len_mdl, &motifs);

        Some(Self {
            donor,
            acceptor,
            len_mdl,
            motifs,
            intron_bias,
        })
    }

    pub fn decode_introns(&self, view: StrandView<'_>, tx_span: Span) -> Vec<Span> {
        let (donors, accs) = scan_candidates(&self.donor, &self.acceptor, view, tx_span);
        decode_candidates(
            tx_span,
            &donors,
            &accs,
            &self.len_mdl,
            &self.motifs,
            self.intron_bias,
        )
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
                    exon_total_len(a)
                        .cmp(&exon_total_len(b))
                        .then_with(|| b.tid.cmp(&a.tid))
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
