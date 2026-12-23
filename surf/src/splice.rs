use std::collections::{BTreeMap, HashMap, HashSet};

use rayon::prelude::*;

use crate::eval::{EvalReport, evaluate_splicing};
use crate::gff3::{Gff3Dataset, OrientedTx, Span, Transcript, merge};
use crate::haar::{HaarIndex, SITE_FEAT_DIM};
use crate::mlp::{MlpModel, RowSource, fit_mlp};
use crate::seq::{Motif2, NUM_MOTIF2, Strand, StrandSeqs, orient_interval};

const STUDY_FOLDS: usize = 5;
const MIN_MOTIF_PAIR_DIV: usize = 100;
const PRIMARY_MOTIF_DIV: usize = 20;
const MINOR_MOTIF_DIV: usize = 200;
const MINOR_CHECK_LIMIT: usize = 200;
const MINOR_BEATEN_MAX: f64 = 0.22;
const MIN_CLEAN_TX: usize = 40;
const MIN_CLEAN_INTRONS: usize = 40;
const REPAIR_WINDOW: i64 = 90;
const MAX_REPAIR_CANDS: usize = 16;
const N_ORF_STATES: usize = 6;

type StrandKey<'a> = (&'a str, Strand);
type StrandSpans<'a> = HashMap<StrandKey<'a>, Vec<Span>>;
type StrandSites<'a> = HashMap<StrandKey<'a>, HashSet<i64>>;
type ValidatedMotifs = (MotifPairFilter, i64, Vec<(usize, usize)>);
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
            let donor_llr = if can_be_donor {
                self.donor_classifier.llr(&site_features, motif)
            } else {
                f64::NEG_INFINITY
            };
            let acceptor_llr = if can_be_acceptor {
                self.acceptor_classifier.llr(&site_features, motif)
            } else {
                f64::NEG_INFINITY
            };
            let is_donor = donor_llr > 0.0;
            let is_acceptor = acceptor_llr > 0.0;
            if is_donor {
                donor_candidates.push(CandidateSite {
                    pos,
                    motif,
                    llr: donor_llr,
                });
            }
            if is_acceptor {
                acceptor_candidates.push(CandidateSite {
                    pos,
                    motif,
                    llr: acceptor_llr,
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
                if donor_logit + acceptor_logit > 0.0 {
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
fn advance_orf(trans: &mut [Option<u8>; N_ORF_STATES], base: u8, allow_stop: bool) -> bool {
    let mut alive = false;
    for slot in trans.iter_mut() {
        if let Some(st) = *slot {
            *slot = step_orf_base(st, base, allow_stop);
            alive |= slot.is_some();
        }
    }
    alive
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

fn quantile_in_place(vals: &mut [f64], q: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_unstable_by(f64::total_cmp);
    vals[((vals.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize]
}

fn fit_validated_motifs(
    oriented: &[&OrientedTx<'_>],
    genome: &IndexedGenome<'_>,
) -> Option<ValidatedMotifs> {
    let (counts, total) = MotifPairFilter::count_pairs(oriented.iter().copied(), genome);
    if total < 4 {
        return None;
    }
    let mut motifs = MotifPairFilter::from_counts(&counts, 1.max(total / PRIMARY_MOTIF_DIV))?;
    let mut lens: Vec<f64> = oriented
        .iter()
        .flat_map(|tr| tr.introns.iter().map(|&(s, e)| (e - s + 1) as f64))
        .collect();
    let min_intron = (quantile_in_place(&mut lens, 0.01).round() as i64).clamp(20, 45);
    let minor_min = 4.max(total / MINOR_MOTIF_DIV);
    let mut minor_cands = Vec::new();
    for (di, row) in counts.iter().enumerate() {
        for (ai, &cnt) in row.iter().enumerate() {
            if cnt >= minor_min && (motifs.allowed_pairs[di] & (1u16 << ai)) == 0 {
                minor_cands.push((di, ai));
            }
        }
    }
    let mut rejected = Vec::new();
    if minor_cands.is_empty() {
        return Some((motifs, min_intron, rejected));
    }
    let primary_oriented: Vec<_> = oriented
        .iter()
        .copied()
        .filter(|tr| {
            genome.view(tr.seqid, tr.strand).is_some_and(|view| {
                !tr.introns.is_empty()
                    && tr
                        .introns
                        .iter()
                        .all(|&(s, e)| e - s + 1 >= min_intron && motifs.intron_ok(view.seq, s, e))
            })
        })
        .collect();
    if primary_oriented.len() < MIN_CLEAN_TX {
        rejected.extend(minor_cands);
        return Some((motifs, min_intron, rejected));
    }
    let Some((d_clf, a_clf)) = SiteClassifier::fit_pair(genome, primary_oriented, &motifs) else {
        rejected.extend(minor_cands);
        return Some((motifs, min_intron, rejected));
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
                    let slot = by_pair.entry(key).or_default();
                    if slot.len() < MINOR_CHECK_LIMIT {
                        slot.push((tr, k));
                    }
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
        alt.sort_unstable_by(|x, y| y.0.total_cmp(&x.0));
        alt.truncate(8);
        alt
    };
    let mut accepted = Vec::new();
    for (di, ai) in minor_cands {
        let Some(samples) = by_pair.get(&(di, ai)) else {
            rejected.push((di, ai));
            continue;
        };
        let mut scores = Vec::with_capacity(samples.len());
        let mut beaten = 0usize;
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
                (s - 30).max(tr.span.0 + 1),
                (s + 30).min(a_pos - min_intron),
                true,
            );
            let a_alt = gather_alt(
                view,
                a_pos,
                am0,
                a0_sc,
                (a_pos - 30).max(s + min_intron),
                (a_pos + 30).min(tr.span.1 - 1),
                false,
            );
            let mut best = f64::NEG_INFINITY;
            for &(ds, dp, dm) in &d_alt {
                for &(as_, ap, am) in &a_alt {
                    if (dp != s || ap != a_pos)
                        && ap + 1 - dp + 1 >= min_intron
                        && motifs.contains(dm, am)
                        && ((dp - s) - (ap - a_pos)) % 3 == 0
                    {
                        best = best.max(ds + as_);
                    }
                }
            }
            if best > base + 2.0 {
                beaten += 1;
            }
        }
        scores.sort_unstable_by(f64::total_cmp);
        let med = if scores.is_empty() {
            0.0
        } else {
            scores[(scores.len() - 1) / 2]
        };
        let frac = beaten as f64 / scores.len().max(1) as f64;
        if frac < MINOR_BEATEN_MAX && med > 0.0 {
            accepted.push((di, ai));
        } else {
            rejected.push((di, ai));
        }
    }
    for (di, ai) in accepted {
        motifs.add_pair(di, ai);
    }
    Some((motifs, min_intron, rejected))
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

#[derive(Clone)]
struct RepairCand {
    pos: i64,
    motif: Motif2,
    is_seed: bool,
    valid: bool,
    llr: f64,
}

fn gather_repair_cands(
    model: &SpliceModel,
    view: StrandView<'_>,
    seed_pos: i64,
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
    let mut seed_cand = None;
    for pos in lo.max(1)..=hi.min(seq_len - 1) {
        let Some(motif) = Motif2::at(view.seq, pos) else {
            continue;
        };
        let is_seed = pos == seed_pos;
        let valid = mask[motif.index()];
        if !valid && !is_seed {
            continue;
        }
        let cand = RepairCand {
            pos,
            motif,
            is_seed,
            valid,
            llr: model.wavelet_site_llr(view, pos, is_donor),
        };
        if is_seed {
            seed_cand = Some(cand);
        } else {
            cands.push(cand);
        }
    }
    if cands.len() > MAX_REPAIR_CANDS {
        cands.sort_unstable_by(|a, b| b.llr.total_cmp(&a.llr));
        cands.truncate(MAX_REPAIR_CANDS);
    }
    if let Some(sc) = seed_cand {
        cands.push(sc);
    }
    cands.sort_unstable_by_key(|c| c.pos);
    cands
}

fn repair_invalid_tx(
    model: &SpliceModel,
    view: StrandView<'_>,
    cds: &[Span],
    min_intron: i64,
) -> Option<(Vec<Span>, usize)> {
    let m = cds.len();
    if m < 2 {
        return None;
    }
    let has_invalid = cds.windows(2).any(|w| {
        !model
            .motif_pairs
            .intron_ok(view.seq, w[0].1 + 1, w[1].0 - 1)
    });
    if !has_invalid {
        return None;
    }
    let mut intron_d = Vec::with_capacity(m - 1);
    let mut intron_a = Vec::with_capacity(m - 1);
    for k in 0..(m - 1) {
        let (d, a) = (cds[k].1 + 1, cds[k + 1].0 - 2);
        intron_d.push(gather_repair_cands(
            model,
            view,
            d,
            (d - REPAIR_WINDOW).max(cds[k].0 + 3),
            (d + REPAIR_WINDOW).min(a - 3),
            true,
        ));
        intron_a.push(gather_repair_cands(
            model,
            view,
            a,
            (a - REPAIR_WINDOW).max(d + 3),
            (a + REPAIR_WINDOW).min(cds[k + 1].1 - 3),
            false,
        ));
    }
    let ex_start = |k: usize, ai: usize| {
        if k == 0 {
            cds[0].0
        } else {
            intron_a[k - 1][ai].pos + 2
        }
    };
    let cand_bias = |c: &RepairCand| {
        if !c.valid {
            -14.0
        } else if c.is_seed {
            12.0
        } else {
            0.0
        }
    };
    let mut cur_dp: Vec<[Option<f64>; N_ORF_STATES]> = vec![[None; N_ORF_STATES]; 1];
    cur_dp[0][0] = Some(0.0);
    let mut back_don = Vec::with_capacity(m - 1);
    let mut back_acc = Vec::with_capacity(m - 1);
    for k in 0..(m - 1) {
        let (d_cands, a_cands) = (&intron_d[k], &intron_a[k]);
        let mut don_dp: Vec<[Option<f64>; N_ORF_STATES]> =
            vec![[None; N_ORF_STATES]; d_cands.len()];
        let mut don_prev = vec![[(usize::MAX, usize::MAX); N_ORF_STATES]; d_cands.len()];
        for (ai, acc_states) in cur_dp.iter().enumerate() {
            if acc_states.iter().all(Option::is_none) {
                continue;
            }
            let start = ex_start(k, ai);
            let mut trans: [Option<u8>; N_ORF_STATES] = std::array::from_fn(|s| Some(s as u8));
            let mut pos = start;
            for (di, dc) in d_cands.iter().enumerate() {
                let end = dc.pos - 1;
                if end < start {
                    continue;
                }
                while pos <= end {
                    if !advance_orf(&mut trans, view.seq[(pos - 1) as usize], false) {
                        break;
                    }
                    pos += 1;
                }
                if pos <= end {
                    break;
                }
                let bias = cand_bias(dc);
                for (st_in, &opt_sc) in acc_states.iter().enumerate() {
                    let (Some(prev_sc), Some(st_out)) = (opt_sc, trans[st_in]) else {
                        continue;
                    };
                    let sc = prev_sc + dc.llr + bias;
                    let out_i = st_out as usize;
                    if don_dp[di][out_i].is_none_or(|cur| sc > cur) {
                        don_dp[di][out_i] = Some(sc);
                        don_prev[di][out_i] = (ai, st_in);
                    }
                }
            }
        }
        back_don.push(don_prev);
        let mut next_dp: Vec<[Option<f64>; N_ORF_STATES]> =
            vec![[None; N_ORF_STATES]; a_cands.len()];
        let mut acc_prev = vec![[usize::MAX; N_ORF_STATES]; a_cands.len()];
        for (ai, ac) in a_cands.iter().enumerate() {
            let bias = cand_bias(ac);
            for (di, dc) in d_cands.iter().enumerate() {
                if ac.pos + 1 - dc.pos + 1 < min_intron {
                    continue;
                }
                let pair_ok =
                    dc.valid && ac.valid && model.motif_pairs.contains(dc.motif, ac.motif);
                if !pair_ok && !(dc.is_seed && ac.is_seed) {
                    continue;
                }
                if !(dc.is_seed && ac.is_seed) && pair_ok && dc.llr + ac.llr <= 0.0 {
                    continue;
                }
                let pair_sc = if pair_ok { 0.0 } else { -16.0 };
                for st in 0..N_ORF_STATES {
                    let Some(d_sc) = don_dp[di][st] else {
                        continue;
                    };
                    let sc = d_sc + ac.llr + pair_sc + bias;
                    if next_dp[ai][st].is_none_or(|cur| sc > cur) {
                        next_dp[ai][st] = Some(sc);
                        acc_prev[ai][st] = di;
                    }
                }
            }
        }
        back_acc.push(acc_prev);
        cur_dp = next_dp;
    }
    let last_end = cds[m - 1].1;
    let mut best_final: Option<(f64, usize, usize)> = None;
    for (ai, acc_states) in cur_dp.iter().enumerate() {
        let start = ex_start(m - 1, ai);
        if start > last_end || acc_states.iter().all(Option::is_none) {
            continue;
        }
        let mut trans: [Option<u8>; N_ORF_STATES] = std::array::from_fn(|s| Some(s as u8));
        let mut alive = true;
        for pos in start..last_end {
            if !advance_orf(&mut trans, view.seq[(pos - 1) as usize], false) {
                alive = false;
                break;
            }
        }
        if !alive || !advance_orf(&mut trans, view.seq[(last_end - 1) as usize], true) {
            continue;
        }
        for (st_in, &opt_sc) in acc_states.iter().enumerate() {
            if let Some(sc) = opt_sc
                && trans[st_in] == Some(0)
                && best_final.is_none_or(|(cur, _, _)| sc > cur)
            {
                best_final = Some((sc, ai, st_in));
            }
        }
    }
    let (_, mut cur_ai, mut cur_st) = best_final?;
    let mut new_cds = vec![(0i64, 0i64); m];
    let mut shifted = 0usize;
    let mut end_pos = last_end;
    for k in (0..(m - 1)).rev() {
        new_cds[k + 1] = (ex_start(k + 1, cur_ai), end_pos);
        shifted += usize::from(!intron_a[k][cur_ai].is_seed);
        let di = back_acc[k][cur_ai][cur_st];
        shifted += usize::from(!intron_d[k][di].is_seed);
        let (prev_ai, prev_st) = back_don[k][di][cur_st];
        end_pos = intron_d[k][di].pos - 1;
        cur_ai = prev_ai;
        cur_st = prev_st;
    }
    new_cds[0] = (cds[0].0, end_pos);
    (shifted > 0 && new_cds != cds).then_some((new_cds, shifted))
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
            let (atg, stop, ok, len) = cds_valid_orf(&cds, view.seq);
            (ok && len >= 90).then_some((tr, atg, stop))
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
    let Some((motifs, min_intron, rejected)) = fit_validated_motifs(&with_introns, &genome) else {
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
    let need_atg = n_atg * 4 >= valid_oriented.len() * 3;
    let need_stop = n_stop * 4 >= valid_oriented.len() * 3;
    let clean: Vec<OrientedTx<'_>> = valid_oriented
        .into_iter()
        .filter_map(|(otx, atg, stop)| {
            if (need_atg && !atg) || (need_stop && !stop) {
                return None;
            }
            let view = genome.view(otx.seqid, otx.strand)?;
            otx.introns
                .iter()
                .all(|&(s, e)| e - s + 1 >= min_intron && motifs.intron_ok(view.seq, s, e))
                .then_some(otx)
        })
        .collect();
    stats.clean_tx = clean.len();
    stats.clean_introns = clean.iter().map(|t| t.introns.len()).sum();
    if stats.clean_tx < MIN_CLEAN_TX || stats.clean_introns < MIN_CLEAN_INTRONS {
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
            let (cur_cds, shifted) = repair_invalid_tx(&model, view, &orig_cds, min_intron)
                .unwrap_or_else(|| (orig_cds.clone(), 0));
            let ss_sum: f64 = cur_cds
                .windows(2)
                .filter(|w| w[1].0 > w[0].1 + 1)
                .map(|w| {
                    model.wavelet_site_llr(view, w[0].1 + 1, true)
                        + model.wavelet_site_llr(view, w[1].0 - 2, false)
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
