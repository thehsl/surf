use std::collections::{BTreeMap, HashMap, HashSet};

use rayon::prelude::*;

use crate::eval::{EvalReport, evaluate_splicing};
use crate::gff3::{Gff3Dataset, OrientedTx, Span, Transcript, merge};
use crate::haar::{HAAR_HALF_WIDTH, HaarIndex, SITE_FEAT_DIM};
use crate::mlp::{MlpModel, RowSource, fit_mlp};
use crate::seq::{Motif2, NUM_MOTIF2, Strand, StrandSeqs, orient_interval};

const STUDY_FOLDS: usize = 5;
const MIN_MOTIF_PAIR_DIV: usize = 100;
const MOTIF_SIGN_ALPHA: f64 = 0.05;
const MIN_INTRON_LEN: i64 = 4;

type StrandKey<'a> = (&'a str, Strand);
type StrandSpans<'a> = HashMap<StrandKey<'a>, Vec<Span>>;
type StrandSites<'a> = HashMap<StrandKey<'a>, HashSet<i64>>;
type ValidatedMotifs = (MotifPairFilter, Vec<(usize, usize)>);
type LocusEntry = (i64, i64, usize);

#[derive(Clone, Copy)]
pub struct StrandView<'a> {
    pub seq: &'a [u8],
    pub haar: &'a HaarIndex,
}

pub struct IndexedGenome<'a> {
    strand_seqs: &'a StrandSeqs<'a>,
    indices: HashMap<String, [Option<HaarIndex>; 2]>,
}

impl<'a> IndexedGenome<'a> {
    pub fn build(transcripts: &[Transcript], strand_seqs: &'a StrandSeqs<'a>) -> Self {
        let strand_keys: HashSet<_> = transcripts
            .iter()
            .filter_map(|tr| Some((tr.seqid.clone(), tr.strand_enum()?)))
            .collect();
        let built_indices: Vec<_> = strand_keys
            .into_par_iter()
            .map(|(seqid, strand)| {
                let haar_index = HaarIndex::new(strand_seqs.get_strand(&seqid, strand));
                (seqid, strand, haar_index)
            })
            .collect();
        let mut indices: HashMap<String, [Option<HaarIndex>; 2]> = HashMap::new();
        for (seqid, strand, haar_index) in built_indices {
            indices.entry(seqid).or_default()[strand as usize] = Some(haar_index);
        }
        Self {
            strand_seqs,
            indices,
        }
    }

    #[inline]
    pub fn view(&self, seqid: &str, strand: Strand) -> Option<StrandView<'_>> {
        let haar = self.indices.get(seqid)?[strand as usize].as_ref()?;
        Some(StrandView {
            seq: self.strand_seqs.get_strand(seqid, strand),
            haar,
        })
    }
}

pub struct MotifPairFilter {
    pub donor_mask: [bool; NUM_MOTIF2],
    pub acceptor_mask: [bool; NUM_MOTIF2],
    allowed_pairs: [u16; NUM_MOTIF2],
}

impl MotifPairFilter {
    pub fn fit(transcripts: &[OrientedTx<'_>], genome: &IndexedGenome<'_>) -> Option<Self> {
        let (counts, total) = Self::count_pairs(transcripts, genome);
        (total >= 4).then(|| Self::from_counts(&counts, 1.max(total / MIN_MOTIF_PAIR_DIV)))?
    }

    #[inline]
    pub fn contains(&self, donor_motif: Motif2, acceptor_motif: Motif2) -> bool {
        (self.allowed_pairs[donor_motif.index()] & (1u16 << acceptor_motif.index())) != 0
    }

    #[inline]
    fn intron_ok(&self, seq: &[u8], start: i64, end: i64) -> bool {
        Motif2::at(seq, start)
            .zip(Motif2::at(seq, end - 1))
            .is_some_and(|(dm, am)| self.contains(dm, am))
    }

    #[inline]
    fn add_pair(&mut self, donor_idx: usize, acceptor_idx: usize) {
        self.donor_mask[donor_idx] = true;
        self.acceptor_mask[acceptor_idx] = true;
        self.allowed_pairs[donor_idx] |= 1u16 << acceptor_idx;
    }

    fn count_pairs<'a>(
        transcripts: impl IntoIterator<Item = &'a OrientedTx<'a>>,
        genome: &IndexedGenome<'_>,
    ) -> ([[usize; NUM_MOTIF2]; NUM_MOTIF2], usize) {
        let unique_introns: HashSet<_> = transcripts
            .into_iter()
            .flat_map(|tr| {
                tr.introns.iter().map(move |&(intron_start, intron_end)| {
                    (tr.seqid, tr.strand, intron_start, intron_end)
                })
            })
            .collect();
        let (mut pair_counts, mut total_introns) = ([[0usize; NUM_MOTIF2]; NUM_MOTIF2], 0usize);
        for (seqid, strand, intron_start, intron_end) in unique_introns {
            if let Some(view) = genome.view(seqid, strand)
                && let (Some(dm), Some(am)) = (
                    Motif2::at(view.seq, intron_start),
                    Motif2::at(view.seq, intron_end - 1),
                )
            {
                pair_counts[dm.index()][am.index()] += 1;
                total_introns += 1;
            }
        }
        (pair_counts, total_introns)
    }

    fn from_counts(counts: &[[usize; NUM_MOTIF2]; NUM_MOTIF2], min_count: usize) -> Option<Self> {
        let (mut donor_mask, mut acceptor_mask, mut allowed_pairs, mut valid_count) = (
            [false; NUM_MOTIF2],
            [false; NUM_MOTIF2],
            [0u16; NUM_MOTIF2],
            0usize,
        );
        for (di, row) in counts.iter().enumerate() {
            for (ai, &count) in row.iter().enumerate() {
                if count >= min_count {
                    donor_mask[di] = true;
                    acceptor_mask[ai] = true;
                    allowed_pairs[di] |= 1u16 << ai;
                    valid_count += count;
                }
            }
        }
        (valid_count >= 4).then_some(Self {
            donor_mask,
            acceptor_mask,
            allowed_pairs,
        })
    }

    fn list_pairs(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (di, &mask) in self.allowed_pairs.iter().enumerate() {
            for ai in 0..NUM_MOTIF2 {
                if (mask & (1u16 << ai)) != 0 {
                    out.push((di, ai));
                }
            }
        }
        out
    }
}

#[inline]
fn laplace_logit(n_pos: usize, n_neg: usize) -> f64 {
    ((n_pos as f64 + 1.0) / (n_neg as f64 + 1.0)).ln()
}

#[inline]
fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
fn prob_prod_logit(ld: f64, la: f64) -> f64 {
    let log_p = -softplus(-ld) - softplus(-la);
    let log_q = if log_p > -std::f64::consts::LN_2 {
        (-log_p.exp_m1()).ln()
    } else {
        (-log_p.exp()).ln_1p()
    };
    log_p - log_q
}

struct SiteFeatures<'a> {
    segments: &'a [(&'a HaarIndex, &'a [i64], usize)],
    n_rows: usize,
}

impl RowSource for SiteFeatures<'_> {
    fn nrows(&self) -> usize {
        self.n_rows
    }

    fn ncols(&self) -> usize {
        SITE_FEAT_DIM
    }

    fn for_each_row<F: FnMut(usize, &[f64])>(&self, start: usize, end: usize, mut callback: F) {
        let mut features = [0.0f64; SITE_FEAT_DIM];
        let mut row = start;
        let mut seg_idx = self
            .segments
            .partition_point(|&(_, positions, offset)| offset + positions.len() <= row);
        while row < end {
            let (haar_index, positions, offset) = self.segments[seg_idx];
            let take_end = end.min(offset + positions.len());
            for row_idx in row..take_end {
                haar_index.eval_site_features(positions[row_idx - offset], &mut features);
                callback(row_idx, &features);
            }
            row = take_end;
            seg_idx += 1;
        }
    }
}

struct SiteClassifier {
    model: MlpModel,
    prior_logit: f64,
    motif_offset: [f64; NUM_MOTIF2],
    motif_mask: [bool; NUM_MOTIF2],
}

impl SiteClassifier {
    fn fit<'a>(
        genome: &'a IndexedGenome<'a>,
        spans_by_strand: &HashMap<StrandKey<'a>, Vec<Span>>,
        positive_sites: &HashMap<StrandKey<'a>, HashSet<i64>>,
        motif_mask: [bool; NUM_MOTIF2],
    ) -> Option<Self> {
        let mut strand_keys: Vec<_> = spans_by_strand.keys().copied().collect();
        strand_keys.sort_unstable();
        let mut scanned_segments = Vec::with_capacity(strand_keys.len());
        for &(seqid, strand) in &strand_keys {
            let (Some(spans), Some(view)) = (
                spans_by_strand.get(&(seqid, strand)),
                genome.view(seqid, strand),
            ) else {
                continue;
            };
            let seq_len = view.seq.len() as i64;
            let candidate_positions: Vec<i64> = spans
                .par_iter()
                .flat_map(|&(span_start, span_end)| {
                    let (start_idx, end_idx) = (
                        (span_start - 1).max(0) as usize,
                        (span_end - 1).min(seq_len - 1).max(0) as usize,
                    );
                    (start_idx..end_idx)
                        .filter_map(|idx| {
                            Motif2::from_codes(view.seq[idx], view.seq[idx + 1])
                                .filter(|motif| motif_mask[motif.index()])
                                .map(|_| (idx + 1) as i64)
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            if !candidate_positions.is_empty() {
                scanned_segments.push((seqid, strand, view, candidate_positions));
            }
        }
        let n_samples: usize = scanned_segments.iter().map(|seg| seg.3.len()).sum();
        if n_samples < 4 {
            return None;
        }
        let (mut segments, mut labels, mut motif_counts, mut offset, mut n_pos) = (
            Vec::with_capacity(scanned_segments.len()),
            Vec::with_capacity(n_samples),
            [(0usize, 0usize); NUM_MOTIF2],
            0usize,
            0usize,
        );
        for (seqid, strand, view, candidate_positions) in &scanned_segments {
            segments.push((view.haar, candidate_positions.as_slice(), offset));
            offset += candidate_positions.len();
            let strand_positives = positive_sites.get(&(*seqid, *strand));
            for &pos in candidate_positions {
                let is_positive = strand_positives.is_some_and(|sites| sites.contains(&pos));
                n_pos += usize::from(is_positive);
                let motif_idx = Motif2::at(view.seq, pos).unwrap().index();
                if is_positive {
                    motif_counts[motif_idx].0 += 1;
                } else {
                    motif_counts[motif_idx].1 += 1;
                }
                labels.push(is_positive);
            }
        }
        let n_neg = n_samples - n_pos;
        if n_pos < 2 || n_neg < 2 {
            return None;
        }
        let model = fit_mlp(
            &SiteFeatures {
                segments: &segments,
                n_rows: n_samples,
            },
            &labels,
            1e-5,
            15,
            42,
        )?;
        let prior_logit = laplace_logit(n_pos, n_neg);
        let motif_offset = std::array::from_fn(|motif_idx| {
            if motif_mask[motif_idx] {
                laplace_logit(motif_counts[motif_idx].0, motif_counts[motif_idx].1) - prior_logit
            } else {
                0.0
            }
        });
        Some(Self {
            model,
            prior_logit,
            motif_offset,
            motif_mask,
        })
    }

    #[inline]
    fn llr(&self, features: &[f64; SITE_FEAT_DIM], motif: Motif2) -> f64 {
        self.model.score(features) + self.motif_offset[motif.index()] - self.prior_logit
    }

    #[inline]
    fn wavelet_llr(&self, features: &[f64; SITE_FEAT_DIM]) -> f64 {
        self.model.score(features) - self.prior_logit
    }

    fn fit_pair<'a>(
        genome: &'a IndexedGenome<'a>,
        transcripts: impl IntoIterator<Item = &'a OrientedTx<'a>>,
        motif_pairs: &MotifPairFilter,
    ) -> Option<(Self, Self)> {
        let (mut spans_by_strand, mut donor_sites, mut acceptor_sites): (
            StrandSpans<'a>,
            StrandSites<'a>,
            StrandSites<'a>,
        ) = (HashMap::new(), HashMap::new(), HashMap::new());
        for tr in transcripts {
            let Some(view) = genome.view(tr.seqid, tr.strand) else {
                continue;
            };
            let key = (tr.seqid, tr.strand);
            spans_by_strand.entry(key).or_default().push(tr.span);
            for &(start, end) in &tr.introns {
                if motif_pairs.intron_ok(view.seq, start, end) {
                    donor_sites.entry(key).or_default().insert(start);
                    acceptor_sites.entry(key).or_default().insert(end - 1);
                }
            }
        }
        let merged_spans: HashMap<_, _> = spans_by_strand
            .into_iter()
            .map(|(k, v)| (k, merge(&v)))
            .collect();
        let donor = Self::fit(genome, &merged_spans, &donor_sites, motif_pairs.donor_mask)?;
        let acceptor = Self::fit(
            genome,
            &merged_spans,
            &acceptor_sites,
            motif_pairs.acceptor_mask,
        )?;
        Some((donor, acceptor))
    }
}

struct CandidateSite {
    pos: i64,
    motif: Motif2,
    llr: f64,
}

fn cmp_canonical_pref(lhs: &Transcript, rhs: &Transcript) -> std::cmp::Ordering {
    let exon_len = |tr: &Transcript| {
        tr.span.1 - tr.span.0 + 1
            - tr.introns
                .iter()
                .map(|&(start, end)| end - start + 1)
                .sum::<i64>()
    };
    exon_len(lhs)
        .cmp(&exon_len(rhs))
        .then_with(|| rhs.tid.cmp(&lhs.tid))
}

fn group_loci(transcripts: &[Transcript]) -> Vec<Vec<usize>> {
    let mut by_strand: BTreeMap<StrandKey<'_>, Vec<LocusEntry>> = BTreeMap::new();
    for (tx_idx, tr) in transcripts.iter().enumerate() {
        if let Some(strand) = tr.strand_enum()
            && tr.span.1 >= tr.span.0
        {
            by_strand
                .entry((&tr.seqid, strand))
                .or_default()
                .push((tr.span.0, tr.span.1, tx_idx));
        }
    }
    let mut loci = Vec::new();
    for mut entries in by_strand.into_values() {
        entries.sort_unstable();
        let mut current_end = i64::MIN;
        for (start, end, tx_idx) in entries {
            if start > current_end {
                loci.push(vec![tx_idx]);
                current_end = end;
            } else {
                current_end = current_end.max(end);
                loci.last_mut().unwrap().push(tx_idx);
            }
        }
    }
    loci
}

fn orient_transcript<'a>(
    transcript: &'a Transcript,
    genome: &IndexedGenome<'_>,
) -> Option<OrientedTx<'a>> {
    let strand = transcript.strand_enum()?;
    transcript.orient(genome.view(&transcript.seqid, strand)?.seq.len() as i64)
}

pub struct SpliceModel {
    donor_classifier: SiteClassifier,
    acceptor_classifier: SiteClassifier,
    motif_pairs: MotifPairFilter,
}

impl SpliceModel {
    pub fn fit(train_txs: &[Transcript], genome: &IndexedGenome<'_>) -> Option<Self> {
        let oriented_txs: Vec<_> = train_txs
            .par_iter()
            .filter_map(|tr| orient_transcript(tr, genome))
            .collect();
        if oriented_txs.is_empty() {
            return None;
        }
        let motif_pairs = MotifPairFilter::fit(&oriented_txs, genome)?;
        let (donor_classifier, acceptor_classifier) =
            SiteClassifier::fit_pair(genome, &oriented_txs, &motif_pairs)?;
        Some(Self {
            donor_classifier,
            acceptor_classifier,
            motif_pairs,
        })
    }

    pub fn predict_introns(&self, view: StrandView<'_>, (tx_start, tx_end): Span) -> Vec<Span> {
        if tx_end - tx_start + 1 < 6 {
            return Vec::new();
        }
        let (mut donor_candidates, mut acceptor_candidates) = (Vec::new(), Vec::new());
        let mut site_features = [0.0; SITE_FEAT_DIM];
        for pos in (tx_start + 1)..=(tx_end - 2) {
            let Some(motif) = Motif2::at(view.seq, pos) else {
                continue;
            };
            let can_be_donor = pos <= tx_end - 4 && self.donor_classifier.motif_mask[motif.index()];
            let can_be_acceptor =
                pos >= tx_start + 3 && self.acceptor_classifier.motif_mask[motif.index()];
            if !can_be_donor && !can_be_acceptor {
                continue;
            }
            view.haar.eval_site_features(pos, &mut site_features);
            if can_be_donor {
                donor_candidates.push(CandidateSite {
                    pos,
                    motif,
                    llr: self.donor_classifier.llr(&site_features, motif),
                });
            }
            if can_be_acceptor {
                acceptor_candidates.push(CandidateSite {
                    pos,
                    motif,
                    llr: self.acceptor_classifier.llr(&site_features, motif),
                });
            }
        }
        if donor_candidates.is_empty() || acceptor_candidates.is_empty() {
            return Vec::new();
        }
        let mut introns = Vec::new();
        let mut donor_end = 0usize;
        for acceptor in &acceptor_candidates {
            while donor_end < donor_candidates.len()
                && donor_candidates[donor_end].pos + 2 <= acceptor.pos
            {
                donor_end += 1;
            }
            let acceptor_logit = acceptor.llr + self.acceptor_classifier.prior_logit;
            for donor in &donor_candidates[..donor_end] {
                if !self.motif_pairs.contains(donor.motif, acceptor.motif) {
                    continue;
                }
                let donor_logit = donor.llr + self.donor_classifier.prior_logit;
                if prob_prod_logit(donor_logit, acceptor_logit) > 0.0 {
                    introns.push((donor.pos, acceptor.pos + 1));
                }
            }
        }
        introns.sort_unstable();
        introns
    }
}

pub fn predict_transcripts<F: Fn(StrandView<'_>, Span) -> Vec<Span> + Sync>(
    predict: F,
    transcripts: &[Transcript],
    genome: &IndexedGenome<'_>,
) -> Vec<Transcript> {
    let mut order: Vec<usize> = (0..transcripts.len()).collect();
    order.sort_unstable_by_key(|&idx| -(transcripts[idx].span.1 - transcripts[idx].span.0));
    let computed: Vec<_> = order
        .into_par_iter()
        .map(|idx| {
            let transcript = &transcripts[idx];
            let predicted = transcript.strand_enum().and_then(|strand| {
                let view = genome.view(&transcript.seqid, strand)?;
                let seq_len = view.seq.len() as i64;
                let oriented_span =
                    orient_interval(transcript.span.0, transcript.span.1, strand, seq_len);
                let mut introns: Vec<_> = predict(view, oriented_span)
                    .into_iter()
                    .map(|(start, end)| orient_interval(start, end, strand, seq_len))
                    .collect();
                introns.sort_unstable();
                Some(Transcript {
                    introns,
                    ..transcript.clone()
                })
            });
            (idx, predicted)
        })
        .collect();
    let mut slots = vec![None; transcripts.len()];
    for (idx, predicted) in computed {
        slots[idx] = predicted;
    }
    slots.into_iter().flatten().collect()
}

pub fn select_canonical_transcripts(transcripts: &[Transcript]) -> Vec<Transcript> {
    let mut by_gene: BTreeMap<(&str, Strand, &str), Vec<&Transcript>> = BTreeMap::new();
    for tr in transcripts {
        if let Some(strand) = tr.strand_enum()
            && tr.span.1 >= tr.span.0
        {
            by_gene
                .entry((&tr.seqid, strand, &tr.gid))
                .or_default()
                .push(tr);
        }
    }
    by_gene
        .into_values()
        .map(|gene_transcripts| {
            gene_transcripts
                .into_iter()
                .max_by(|lhs, rhs| cmp_canonical_pref(lhs, rhs))
                .unwrap()
                .clone()
        })
        .collect()
}

pub fn assign_locus_folds(transcripts: &[Transcript], n_folds: usize) -> Vec<usize> {
    let fold_count = n_folds.max(1);
    let mut folds = vec![0usize; transcripts.len()];
    for (locus_idx, group) in group_loci(transcripts).into_iter().enumerate() {
        for tx_idx in group {
            folds[tx_idx] = locus_idx % fold_count;
        }
    }
    folds
}

pub fn predict_self(transcripts: &[Transcript], strand_seqs: &StrandSeqs<'_>) -> Vec<Transcript> {
    let genome = IndexedGenome::build(transcripts, strand_seqs);
    match SpliceModel::fit(transcripts, &genome) {
        Some(model) => predict_transcripts(
            |view, span| model.predict_introns(view, span),
            transcripts,
            &genome,
        ),
        None => predict_transcripts(|_, _| Vec::new(), transcripts, &genome),
    }
}

pub fn run_study(transcripts: &[Transcript], strand_seqs: &StrandSeqs<'_>) -> EvalReport {
    let canonical = select_canonical_transcripts(transcripts);
    let genome = IndexedGenome::build(&canonical, strand_seqs);
    let folds = assign_locus_folds(&canonical, STUDY_FOLDS);
    let mut predictions = Vec::with_capacity(canonical.len());
    for fold in 0..STUDY_FOLDS {
        let (mut train, mut test) = (Vec::new(), Vec::new());
        for (transcript, &tx_fold) in canonical.iter().zip(&folds) {
            if tx_fold == fold {
                test.push(transcript.clone());
            } else {
                train.push(transcript.clone());
            }
        }
        if let Some(model) = SpliceModel::fit(&train, &genome) {
            predictions.extend(predict_transcripts(
                |view, span| model.predict_introns(view, span),
                &test,
                &genome,
            ));
        }
    }
    evaluate_splicing(&canonical, &predictions)
}

#[derive(Clone, Debug, Default)]
pub struct RefineStats {
    pub total_tx: usize,
    pub clean_tx: usize,
    pub clean_introns: usize,
    pub passed_through: bool,
    pub repaired_tx: usize,
    pub boundaries_shifted: usize,
    pub pruned_tx: usize,
    pub accepted_motifs: Vec<(usize, usize)>,
    pub rejected_motifs: Vec<(usize, usize)>,
}

#[inline]
fn step_orf_base(state: u8, base: u8, allow_stop: bool) -> Option<u8> {
    match state {
        0 => Some(if base == 3 { 2 } else { 1 }),
        1 => Some(3),
        2 => Some(if base == 0 {
            4
        } else if base == 2 {
            5
        } else {
            3
        }),
        3 => Some(0),
        4 if (base == 0 || base == 2) && !allow_stop => None,
        5 if base == 0 && !allow_stop => None,
        4 | 5 => Some(0),
        _ => None,
    }
}

#[inline]
fn frame_state(frame: usize) -> u8 {
    match frame % 3 {
        0 => 0,
        1 => 1,
        _ => 3,
    }
}

fn prefix_orf_state(seq: &[u8], end_excl_1b: i64, min_lo_1b: i64, frame: usize) -> u8 {
    let prefix = frame % 3;
    if prefix > 0 && end_excl_1b - prefix as i64 >= min_lo_1b {
        let mut st = 0u8;
        for pos in (end_excl_1b - prefix as i64)..end_excl_1b {
            st = step_orf_base(st, seq[(pos - 1) as usize], true).unwrap_or(0);
        }
        st
    } else {
        frame_state(frame)
    }
}

fn range_has_stop(seq: &[u8], mut st: u8, lo_1b: i64, hi_1b: i64, allow_last_stop: bool) -> bool {
    for pos in lo_1b..=hi_1b {
        let Some(next) =
            step_orf_base(st, seq[(pos - 1) as usize], allow_last_stop && pos == hi_1b)
        else {
            return true;
        };
        st = next;
    }
    false
}

fn binom_half_upper_tail(n: usize, k: usize) -> f64 {
    if k == 0 {
        return 1.0;
    }
    let log_p = -(n as f64) * std::f64::consts::LN_2;
    let mut log_binom = 0.0f64;
    let mut sum = 0.0f64;
    for i in 0..=n {
        if i >= k {
            sum += (log_p + log_binom).exp();
        }
        if i < n {
            log_binom += ((n - i) as f64 / (i + 1) as f64).ln();
        }
    }
    sum.min(1.0)
}

fn orient_cds(cds: &[Span], strand: Strand, seq_len: i64) -> Vec<Span> {
    let mut out: Vec<Span> = cds
        .iter()
        .map(|&(a, b)| orient_interval(a, b, strand, seq_len))
        .filter(|&(a, b)| a >= 1 && b >= a && b <= seq_len)
        .collect();
    out.sort_unstable();
    out
}

fn cds_valid_orf(cds: &[Span], seq: &[u8]) -> (bool, bool, bool, i64) {
    let total_len: i64 = cds.iter().map(|&(a, b)| b - a + 1).sum();
    if total_len < 6 || total_len % 3 != 0 {
        return (false, false, false, total_len);
    }
    let (mut head, mut tail, mut hi, mut seen, mut st, mut ok) =
        ([4u8; 3], [4u8; 3], 0usize, 0i64, 0u8, true);
    for &(a, b) in cds {
        for &base in &seq[(a - 1) as usize..b as usize] {
            if hi < 3 {
                head[hi] = base;
                hi += 1;
            }
            if seen >= total_len - 3 {
                tail[(seen - (total_len - 3)) as usize] = base;
            }
            if ok {
                if let Some(next) = step_orf_base(st, base, seen == total_len - 1) {
                    st = next;
                } else {
                    ok = false;
                }
            }
            seen += 1;
        }
    }
    let has_atg = head == [0, 3, 2];
    let has_stop = matches!(tail, [3, 0, 0] | [3, 0, 2] | [3, 2, 0]);
    (has_atg, has_stop, ok && st == 0, total_len)
}

fn fit_validated_motifs(
    oriented: &[&OrientedTx<'_>],
    genome: &IndexedGenome<'_>,
) -> Option<ValidatedMotifs> {
    let (counts, total) = MotifPairFilter::count_pairs(oriented.iter().copied(), genome);
    if total < MIN_INTRON_LEN as usize {
        return None;
    }
    let max_c = counts.iter().flatten().copied().max().unwrap_or(0);
    let mut motifs = MotifPairFilter::from_counts(&counts, max_c.max(1))?;
    let mut minor_cands = Vec::new();
    let mut rejected = Vec::new();
    for (di, row) in counts.iter().enumerate() {
        for (ai, &cnt) in row.iter().enumerate() {
            if cnt > 0 && (motifs.allowed_pairs[di] & (1u16 << ai)) == 0 {
                if 0.5f64.powi(cnt as i32) < MOTIF_SIGN_ALPHA {
                    minor_cands.push((di, ai));
                } else {
                    rejected.push((di, ai));
                }
            }
        }
    }
    if minor_cands.is_empty() {
        return Some((motifs, rejected));
    }
    let primary_oriented: Vec<_> = oriented
        .iter()
        .copied()
        .filter(|tr| {
            genome.view(tr.seqid, tr.strand).is_some_and(|view| {
                !tr.introns.is_empty()
                    && tr.introns.iter().all(|&(s, e)| {
                        e - s + 1 >= MIN_INTRON_LEN && motifs.intron_ok(view.seq, s, e)
                    })
            })
        })
        .collect();
    let primary_introns: usize = primary_oriented.iter().map(|t| t.introns.len()).sum();
    if primary_introns < SITE_FEAT_DIM {
        rejected.extend(minor_cands);
        return Some((motifs, rejected));
    }
    let Some((d_clf, a_clf)) = SiteClassifier::fit_pair(genome, primary_oriented, &motifs) else {
        rejected.extend(minor_cands);
        return Some((motifs, rejected));
    };
    let mut by_pair: HashMap<(usize, usize), Vec<(&OrientedTx<'_>, usize)>> = HashMap::new();
    let mut seen_iv = HashSet::new();
    for &tr in oriented {
        let Some(view) = genome.view(tr.seqid, tr.strand) else {
            continue;
        };
        for (k, &(s, e)) in tr.introns.iter().enumerate() {
            if !seen_iv.insert((tr.seqid, tr.strand, s, e)) {
                continue;
            }
            if let (Some(dm), Some(am)) = (Motif2::at(view.seq, s), Motif2::at(view.seq, e - 1)) {
                let key = (dm.index(), am.index());
                if minor_cands.contains(&key) {
                    by_pair.entry(key).or_default().push((tr, k));
                }
            }
        }
    }
    let eval_w = |view: StrandView<'_>, pos: i64, is_donor: bool| {
        let mut feat = [0.0f64; SITE_FEAT_DIM];
        view.haar.eval_site_features(pos, &mut feat);
        if is_donor {
            d_clf.wavelet_llr(&feat)
        } else {
            a_clf.wavelet_llr(&feat)
        }
    };
    let gather_alt = |view: StrandView<'_>,
                      seed: i64,
                      m0: Motif2,
                      sc0: f64,
                      lo: i64,
                      hi: i64,
                      is_donor: bool| {
        let mask = if is_donor {
            &motifs.donor_mask
        } else {
            &motifs.acceptor_mask
        };
        let mut alt = vec![(sc0, seed, m0)];
        for p in lo..=hi {
            if p != seed
                && let Some(m) = Motif2::at(view.seq, p)
                && mask[m.index()]
            {
                alt.push((eval_w(view, p, is_donor), p, m));
            }
        }
        alt
    };
    let alpha_adj = MOTIF_SIGN_ALPHA / minor_cands.len() as f64;
    let mut accepted = Vec::new();
    for (di, ai) in minor_cands {
        let Some(samples) = by_pair.get(&(di, ai)) else {
            rejected.push((di, ai));
            continue;
        };
        let mut scores = Vec::with_capacity(samples.len());
        let mut wins = 0usize;
        for &(tr, k) in samples {
            let Some(view) = genome.view(tr.seqid, tr.strand) else {
                continue;
            };
            let (s, e) = tr.introns[k];
            let a_pos = e - 1;
            let (Some(dm0), Some(am0)) = (Motif2::at(view.seq, s), Motif2::at(view.seq, a_pos))
            else {
                continue;
            };
            let d0_sc = eval_w(view, s, true);
            let a0_sc = eval_w(view, a_pos, false);
            let base = d0_sc + a0_sc;
            scores.push(base);
            let d_alt = gather_alt(
                view,
                s,
                dm0,
                d0_sc,
                (s - HAAR_HALF_WIDTH).max(tr.span.0 + 1),
                (s + HAAR_HALF_WIDTH).min(a_pos - 2),
                true,
            );
            let a_alt = gather_alt(
                view,
                a_pos,
                am0,
                a0_sc,
                (a_pos - HAAR_HALF_WIDTH).max(s + 2),
                (a_pos + HAAR_HALF_WIDTH).min(tr.span.1 - 1),
                false,
            );
            let mut best = f64::NEG_INFINITY;
            for &(ds, dp, dm) in &d_alt {
                for &(as_, ap, am) in &a_alt {
                    if (dp != s || ap != a_pos)
                        && ap >= dp + 2
                        && motifs.contains(dm, am)
                        && ((dp - s) - (ap - a_pos)) % 3 == 0
                    {
                        best = best.max(ds + as_);
                    }
                }
            }
            if base >= best {
                wins += 1;
            }
        }
        scores.sort_unstable_by(f64::total_cmp);
        let med = if scores.is_empty() {
            0.0
        } else {
            scores[(scores.len() - 1) / 2]
        };
        if !scores.is_empty() && med > 0.0 && binom_half_upper_tail(scores.len(), wins) < alpha_adj
        {
            accepted.push((di, ai));
        } else {
            rejected.push((di, ai));
        }
    }
    for (di, ai) in accepted {
        motifs.add_pair(di, ai);
    }
    Some((motifs, rejected))
}

impl SpliceModel {
    fn fit_with_motifs(
        oriented_txs: &[OrientedTx<'_>],
        genome: &IndexedGenome<'_>,
        motif_pairs: MotifPairFilter,
    ) -> Option<Self> {
        if oriented_txs.is_empty() {
            return None;
        }
        let (donor_classifier, acceptor_classifier) =
            SiteClassifier::fit_pair(genome, oriented_txs, &motif_pairs)?;
        Some(Self {
            donor_classifier,
            acceptor_classifier,
            motif_pairs,
        })
    }

    #[inline]
    fn wavelet_site_llr(&self, view: StrandView<'_>, pos: i64, is_donor: bool) -> f64 {
        let mut feat = [0.0f64; SITE_FEAT_DIM];
        view.haar.eval_site_features(pos, &mut feat);
        if is_donor {
            self.donor_classifier.wavelet_llr(&feat)
        } else {
            self.acceptor_classifier.wavelet_llr(&feat)
        }
    }
}

struct RepairCand {
    pos: i64,
    motif: Motif2,
    llr: f64,
}

fn gather_repair_cands(
    model: &SpliceModel,
    view: StrandView<'_>,
    lo: i64,
    hi: i64,
    is_donor: bool,
) -> Vec<RepairCand> {
    let seq_len = view.seq.len() as i64;
    let mask = if is_donor {
        &model.donor_classifier.motif_mask
    } else {
        &model.acceptor_classifier.motif_mask
    };
    let mut cands = Vec::new();
    for pos in lo.max(1)..=hi.min(seq_len - 1) {
        if let Some(motif) = Motif2::at(view.seq, pos)
            && mask[motif.index()]
        {
            cands.push(RepairCand {
                pos,
                motif,
                llr: model.wavelet_site_llr(view, pos, is_donor),
            });
        }
    }
    cands
}

fn repair_invalid_tx(
    model: &SpliceModel,
    view: StrandView<'_>,
    cds: &[Span],
) -> Option<(Vec<Span>, usize)> {
    let m = cds.len();
    if m < 2 {
        return None;
    }
    let mut out = cds.to_vec();
    let mut shifted = 0usize;
    let mut frame = 0usize;
    for k in 0..(m - 1) {
        let (d, a) = (out[k].1 + 1, out[k + 1].0 - 2);
        let d_frame = (frame + ((out[k].1 - out[k].0 + 1) as usize % 3)) % 3;
        if a >= d + 2 && model.motif_pairs.intron_ok(view.seq, d, a + 1) {
            frame = d_frame;
            continue;
        }
        let d_lo = (d - HAAR_HALF_WIDTH).max(out[k].0 + if k == 0 { 3 } else { 1 });
        let d_hi = (d + HAAR_HALF_WIDTH).min(a - 2);
        let a_lo = (a - HAAR_HALF_WIDTH).max(d + 2);
        let a_hi = (a + HAAR_HALF_WIDTH).min(out[k + 1].1 - if k + 1 == m - 1 { 4 } else { 2 });
        let d_cands = gather_repair_cands(model, view, d_lo, d_hi, true);
        let a_cands = gather_repair_cands(model, view, a_lo, a_hi, false);
        let d_ext_st = prefix_orf_state(view.seq, d, out[k].0, d_frame);
        let threshold = prob_prod_logit(
            model.wavelet_site_llr(view, d, true),
            model.wavelet_site_llr(view, a, false),
        )
        .max(0.0);
        let mut best: Option<(f64, i64, i64)> = None;
        for dc in &d_cands {
            if dc.pos > d && range_has_stop(view.seq, d_ext_st, d, dc.pos - 1, false) {
                continue;
            }
            let next_frame = (frame + ((dc.pos - out[k].0) as usize % 3)) % 3;
            let junc_st = prefix_orf_state(view.seq, dc.pos, out[k].0, next_frame);
            for ac in &a_cands {
                let score = prob_prod_logit(dc.llr, ac.llr);
                if ac.pos < dc.pos + 2
                    || !model.motif_pairs.contains(dc.motif, ac.motif)
                    || ((dc.pos - d) - (ac.pos - a)) % 3 != 0
                    || score <= threshold
                {
                    continue;
                }
                let check_hi = if ac.pos < a {
                    (a + 1 + ((3 - d_frame) % 3) as i64).min(out[k + 1].1)
                } else {
                    (ac.pos + 1 + ((3 - next_frame) % 3) as i64).min(out[k + 1].1)
                };
                if check_hi >= ac.pos + 2
                    && range_has_stop(
                        view.seq,
                        junc_st,
                        ac.pos + 2,
                        check_hi,
                        k + 1 == m - 1 && check_hi == out[k + 1].1,
                    )
                {
                    continue;
                }
                if best.is_none_or(|(cur, _, _)| score > cur) {
                    best = Some((score, dc.pos, ac.pos));
                }
            }
        }
        if let Some((_, nd, na)) = best {
            out[k].1 = nd - 1;
            out[k + 1].0 = na + 2;
            shifted += usize::from(nd != d) + usize::from(na != a);
            frame = (frame + ((out[k].1 - out[k].0 + 1) as usize % 3)) % 3;
        } else {
            frame = d_frame;
        }
    }
    (shifted > 0 && out != cds).then_some((out, shifted))
}

pub fn refine_dataset(dataset: &mut Gff3Dataset, strand_seqs: &StrandSeqs<'_>) -> RefineStats {
    let mut stats = RefineStats {
        total_tx: dataset.txs.len(),
        ..Default::default()
    };
    let raw_txs: Vec<Transcript> = dataset.txs.iter().map(|t| t.to_transcript()).collect();
    let canonical = select_canonical_transcripts(&raw_txs);
    let genome = IndexedGenome::build(&raw_txs, strand_seqs);
    let tx_by_tid: HashMap<&str, _> = dataset.txs.iter().map(|t| (t.tid.as_str(), t)).collect();
    let valid_raw: Vec<(Transcript, bool, bool)> = canonical
        .into_iter()
        .filter_map(|tr| {
            let strand = tr.strand_enum()?;
            let view = genome.view(&tr.seqid, strand)?;
            let cds = orient_cds(
                &tx_by_tid[tr.tid.as_str()].cds,
                strand,
                view.seq.len() as i64,
            );
            let (atg, stop, ok, _) = cds_valid_orf(&cds, view.seq);
            ok.then_some((tr, atg, stop))
        })
        .collect();
    let valid_oriented: Vec<(OrientedTx<'_>, bool, bool)> = valid_raw
        .iter()
        .filter_map(|(tr, atg, stop)| Some((orient_transcript(tr, &genome)?, *atg, *stop)))
        .collect();
    let with_introns: Vec<_> = valid_oriented
        .iter()
        .filter(|(tr, _, _)| !tr.introns.is_empty())
        .map(|(tr, _, _)| tr)
        .collect();
    let Some((motifs, rejected)) = fit_validated_motifs(&with_introns, &genome) else {
        stats.passed_through = true;
        return stats;
    };
    stats.accepted_motifs = motifs.list_pairs();
    stats.rejected_motifs = rejected;
    let (n_atg, n_stop) = valid_oriented
        .iter()
        .fold((0usize, 0usize), |(a, s), &(_, atg, stop)| {
            (a + usize::from(atg), s + usize::from(stop))
        });
    let need_atg = n_atg * 2 > valid_oriented.len();
    let need_stop = n_stop * 2 > valid_oriented.len();
    let clean: Vec<OrientedTx<'_>> = valid_oriented
        .into_iter()
        .filter_map(|(otx, atg, stop)| {
            if (need_atg && !atg) || (need_stop && !stop) {
                return None;
            }
            let view = genome.view(otx.seqid, otx.strand)?;
            otx.introns
                .iter()
                .all(|&(s, e)| e - s + 1 >= MIN_INTRON_LEN && motifs.intron_ok(view.seq, s, e))
                .then_some(otx)
        })
        .collect();
    stats.clean_tx = clean.len();
    stats.clean_introns = clean.iter().map(|t| t.introns.len()).sum();
    if stats.clean_introns < SITE_FEAT_DIM {
        stats.passed_through = true;
        return stats;
    }
    let Some(model) = SpliceModel::fit_with_motifs(&clean, &genome, motifs) else {
        stats.passed_through = true;
        return stats;
    };

    let edits: Vec<_> = dataset
        .txs
        .par_iter()
        .map(|tr| {
            let Some(view) = genome.view(&tr.seqid, tr.strand) else {
                return (None, 0usize, false);
            };
            let seq_len = view.seq.len() as i64;
            let orig_cds = orient_cds(&tr.cds, tr.strand, seq_len);
            if orig_cds.len() < 2 {
                return (None, 0usize, false);
            }
            let (cur_cds, shifted) =
                repair_invalid_tx(&model, view, &orig_cds).unwrap_or_else(|| (orig_cds.clone(), 0));
            let ss_sum: f64 = cur_cds
                .windows(2)
                .filter(|w| w[1].0 > w[0].1 + 1)
                .map(|w| {
                    prob_prod_logit(
                        model.wavelet_site_llr(view, w[0].1 + 1, true),
                        model.wavelet_site_llr(view, w[1].0 - 2, false),
                    )
                })
                .sum();
            let pruned = ss_sum < 0.0;
            let changed =
                (!pruned && shifted > 0).then(|| orient_cds(&cur_cds, tr.strand, seq_len));
            (changed, shifted, pruned)
        })
        .collect();

    for (tr, (new_cds, sh, pruned)) in dataset.txs.iter_mut().zip(edits) {
        if pruned {
            tr.pruned = true;
            stats.pruned_tx += 1;
        } else if let Some(cds) = new_cds {
            tr.apply_cds(cds);
            stats.repaired_tx += 1;
            stats.boundaries_shifted += sh;
        }
    }
    stats
}
