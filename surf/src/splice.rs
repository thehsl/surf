use std::collections::{BTreeMap, HashMap, HashSet};

use rayon::prelude::*;

use crate::eval::{EvalReport, evaluate_splicing};
use crate::gff3::{OrientedTx, Span, Transcript, merge};
use crate::haar::{HaarIndex, PAIR_FEAT_DIM, PAIR_SITE_DIM, SITE_FEAT_DIM};
use crate::mlp::{MLP_HIDDEN, MlpModel, RowSource, fit_mlp, splitmix64};
use crate::seq::{Motif2, NUM_MOTIF2, Strand, StrandSeqs, orient_interval};

const STUDY_FOLDS: usize = 5;
const MIN_MOTIF_PAIR_DIV: usize = 100;
const PAIR_NEG_PER_POS: usize = 3;

type StrandKey<'a> = (&'a str, Strand);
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
        let unique_introns: HashSet<_> = transcripts
            .iter()
            .flat_map(|tr| {
                tr.introns.iter().map(move |&(intron_start, intron_end)| {
                    (tr.seqid, tr.strand, intron_start, intron_end)
                })
            })
            .collect();
        let (mut pair_counts, mut total_introns) = ([[0usize; NUM_MOTIF2]; NUM_MOTIF2], 0usize);
        for (seqid, strand, intron_start, intron_end) in unique_introns {
            if let Some(view) = genome.view(seqid, strand)
                && let (Some(donor_motif), Some(acceptor_motif)) = (
                    Motif2::at(view.seq, intron_start),
                    Motif2::at(view.seq, intron_end - 1),
                )
            {
                pair_counts[donor_motif.index()][acceptor_motif.index()] += 1;
                total_introns += 1;
            }
        }
        if total_introns < 4 {
            return None;
        }
        let min_pair_count = 1.max(total_introns / MIN_MOTIF_PAIR_DIV);
        let (mut donor_mask, mut acceptor_mask, mut allowed_pairs, mut valid_count) = (
            [false; NUM_MOTIF2],
            [false; NUM_MOTIF2],
            [0u16; NUM_MOTIF2],
            0usize,
        );
        for (donor_idx, row) in pair_counts.iter().enumerate() {
            for (acceptor_idx, &count) in row.iter().enumerate() {
                if count >= min_pair_count {
                    donor_mask[donor_idx] = true;
                    acceptor_mask[acceptor_idx] = true;
                    allowed_pairs[donor_idx] |= 1u16 << acceptor_idx;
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

    #[inline]
    pub fn contains(&self, donor_motif: Motif2, acceptor_motif: Motif2) -> bool {
        (self.allowed_pairs[donor_motif.index()] & (1u16 << acceptor_motif.index())) != 0
    }
}

#[inline]
fn laplace_logit(n_pos: usize, n_neg: usize) -> f64 {
    ((n_pos as f64 + 1.0) / (n_neg as f64 + 1.0)).ln()
}

fn intern_key<T: Eq + std::hash::Hash + Copy>(
    keys: &mut Vec<T>,
    index_map: &mut HashMap<T, u32>,
    key: T,
) -> u32 {
    *index_map.entry(key).or_insert_with(|| {
        let id = keys.len() as u32;
        keys.push(key);
        id
    })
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
}

struct PairRows<'a> {
    donor_features: &'a [[f64; PAIR_SITE_DIM]],
    acceptor_features: &'a [[f64; PAIR_SITE_DIM]],
    pair_indices: &'a [(u32, u32)],
}

impl RowSource for PairRows<'_> {
    fn nrows(&self) -> usize {
        self.pair_indices.len()
    }

    fn ncols(&self) -> usize {
        PAIR_FEAT_DIM
    }

    fn for_each_row<F: FnMut(usize, &[f64])>(&self, start: usize, end: usize, mut callback: F) {
        let mut pair_feature = [0.0f64; PAIR_FEAT_DIM];
        for row_idx in start..end {
            let (donor_idx, acceptor_idx) = self.pair_indices[row_idx];
            pair_feature[..PAIR_SITE_DIM].copy_from_slice(&self.donor_features[donor_idx as usize]);
            pair_feature[PAIR_SITE_DIM..]
                .copy_from_slice(&self.acceptor_features[acceptor_idx as usize]);
            callback(row_idx, &pair_feature);
        }
    }
}

struct PairClassifier {
    model: MlpModel,
    train_prior_logit: f64,
    cond_prior_logit: f64,
}

impl PairClassifier {
    fn fit(
        transcripts: &[OrientedTx<'_>],
        genome: &IndexedGenome<'_>,
        motif_pairs: &MotifPairFilter,
    ) -> Option<Self> {
        type PairKey<'a> = (&'a str, Strand, i64, i64);
        type SiteKey<'a> = (&'a str, Strand, i64);

        let true_pairs: HashSet<PairKey<'_>> = transcripts
            .iter()
            .flat_map(|tr| {
                tr.introns.iter().map(move |&(intron_start, intron_end)| {
                    (tr.seqid, tr.strand, intron_start, intron_end - 1)
                })
            })
            .collect();

        let tx_pair_samples: Vec<Vec<(PairKey<'_>, bool)>> = transcripts
            .par_iter()
            .filter_map(|tr| {
                if tr.introns.len() < 2 {
                    return None;
                }
                let view = genome.view(tr.seqid, tr.strand)?;
                let valid_introns: Vec<_> = tr
                    .introns
                    .iter()
                    .filter_map(|&(intron_start, intron_end)| {
                        let (donor_pos, acceptor_pos) = (intron_start, intron_end - 1);
                        let (donor_motif, acceptor_motif) = (
                            Motif2::at(view.seq, donor_pos)?,
                            Motif2::at(view.seq, acceptor_pos)?,
                        );
                        motif_pairs
                            .contains(donor_motif, acceptor_motif)
                            .then_some((donor_pos, donor_motif, acceptor_pos, acceptor_motif))
                    })
                    .collect();
                let n_valid = valid_introns.len();
                if n_valid < 2 {
                    return None;
                }
                let mut rng = (tr.span.0 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ (tr.span.1 as u64).rotate_left(17)
                    ^ (tr.strand as u64);
                let mut samples = Vec::with_capacity(n_valid * 2);
                for &(donor_pos, donor_motif, acceptor_pos, _) in &valid_introns {
                    samples.push(((tr.seqid, tr.strand, donor_pos, acceptor_pos), true));
                    let forward_negs: Vec<_> = valid_introns
                        .iter()
                        .filter(|&&(_, _, neg_acceptor_pos, neg_acceptor_motif)| {
                            neg_acceptor_pos >= donor_pos + 2
                                && motif_pairs.contains(donor_motif, neg_acceptor_motif)
                                && !true_pairs.contains(&(
                                    tr.seqid,
                                    tr.strand,
                                    donor_pos,
                                    neg_acceptor_pos,
                                ))
                        })
                        .map(|&(_, _, neg_acceptor_pos, _)| neg_acceptor_pos)
                        .collect();
                    if !forward_negs.is_empty() {
                        let take_count = PAIR_NEG_PER_POS.min(forward_negs.len());
                        let start_offset = (splitmix64(&mut rng) as usize) % forward_negs.len();
                        for step in 0..take_count {
                            let neg_acceptor_pos =
                                forward_negs[(start_offset + step) % forward_negs.len()];
                            samples
                                .push(((tr.seqid, tr.strand, donor_pos, neg_acceptor_pos), false));
                        }
                    }
                }
                (!samples.is_empty()).then_some(samples)
            })
            .collect();

        let mut merged_labels: HashMap<PairKey<'_>, bool> = HashMap::new();
        for (pair_key, is_positive) in tx_pair_samples.into_iter().flatten() {
            *merged_labels.entry(pair_key).or_insert(false) |= is_positive;
        }
        let mut labeled_pairs: Vec<_> = merged_labels.into_iter().collect();
        labeled_pairs.sort_unstable_by_key(|entry| entry.0);

        let n_pos = labeled_pairs.iter().filter(|entry| entry.1).count();
        let n_neg = labeled_pairs.len() - n_pos;
        if n_pos < 4 || n_neg < 4 {
            return None;
        }

        let (mut donor_keys, mut acceptor_keys) = (Vec::new(), Vec::new());
        let (mut donor_index_map, mut acceptor_index_map) = (HashMap::new(), HashMap::new());
        let (mut pair_indices, mut labels) = (
            Vec::with_capacity(labeled_pairs.len()),
            Vec::with_capacity(labeled_pairs.len()),
        );
        for &((seqid, strand, donor_pos, acceptor_pos), is_positive) in &labeled_pairs {
            let donor_idx = intern_key(
                &mut donor_keys,
                &mut donor_index_map,
                (seqid, strand, donor_pos),
            );
            let acceptor_idx = intern_key(
                &mut acceptor_keys,
                &mut acceptor_index_map,
                (seqid, strand, acceptor_pos),
            );
            pair_indices.push((donor_idx, acceptor_idx));
            labels.push(is_positive);
        }

        let eval_pair_features = |site_keys: &[SiteKey<'_>]| -> Vec<[f64; PAIR_SITE_DIM]> {
            site_keys
                .par_iter()
                .map(|&(seqid, strand, pos)| {
                    let view = genome.view(seqid, strand).unwrap();
                    let mut features = [0.0f64; PAIR_SITE_DIM];
                    view.haar.eval_pair_features(pos, &mut features);
                    features
                })
                .collect()
        };
        let donor_features = eval_pair_features(&donor_keys);
        let acceptor_features = eval_pair_features(&acceptor_keys);
        let model = fit_mlp(
            &PairRows {
                donor_features: &donor_features,
                acceptor_features: &acceptor_features,
                pair_indices: &pair_indices,
            },
            &labels,
            1e-3,
            30,
            1337,
        )?;
        let (n_true_introns, n_fwd_true_pairs) = transcripts
            .par_iter()
            .filter_map(|tr| {
                let view = genome.view(tr.seqid, tr.strand)?;
                let valid: Vec<_> = tr
                    .introns
                    .iter()
                    .filter_map(|&(intron_start, intron_end)| {
                        let (donor_pos, acceptor_pos) = (intron_start, intron_end - 1);
                        let (donor_motif, acceptor_motif) = (
                            Motif2::at(view.seq, donor_pos)?,
                            Motif2::at(view.seq, acceptor_pos)?,
                        );
                        motif_pairs
                            .contains(donor_motif, acceptor_motif)
                            .then_some((donor_pos, donor_motif, acceptor_pos, acceptor_motif))
                    })
                    .collect();
                let true_count = valid
                    .iter()
                    .map(|&(dp, _, ap, _)| (dp, ap))
                    .collect::<HashSet<_>>()
                    .len();
                let mut donors: Vec<_> = valid.iter().map(|&(dp, dm, _, _)| (dp, dm)).collect();
                donors.sort_unstable_by_key(|x| x.0);
                donors.dedup_by_key(|x| x.0);
                let mut acceptors: Vec<_> = valid.iter().map(|&(_, _, ap, am)| (ap, am)).collect();
                acceptors.sort_unstable_by_key(|x| x.0);
                acceptors.dedup_by_key(|x| x.0);
                let mut fwd_pairs = 0usize;
                for &(dp, dm) in &donors {
                    for &(ap, am) in &acceptors {
                        if dp + 2 <= ap && motif_pairs.contains(dm, am) {
                            fwd_pairs += 1;
                        }
                    }
                }
                Some((true_count, fwd_pairs))
            })
            .reduce(|| (0usize, 0usize), |(t1, f1), (t2, f2)| (t1 + t2, f1 + f2));
        let cond_prior_logit = laplace_logit(
            n_true_introns,
            n_fwd_true_pairs.saturating_sub(n_true_introns),
        );

        Some(Self {
            model,
            train_prior_logit: laplace_logit(n_pos, n_neg),
            cond_prior_logit,
        })
    }

    #[inline]
    fn project(&self, site_features: &[f64; PAIR_SITE_DIM], is_donor: bool) -> [f64; MLP_HIDDEN] {
        self.model.project_slice(
            site_features,
            if is_donor { 0 } else { PAIR_SITE_DIM },
            is_donor,
        )
    }

    #[inline]
    fn llr(&self, donor_hidden: &[f64; MLP_HIDDEN], acceptor_hidden: &[f64; MLP_HIDDEN]) -> f64 {
        self.model.score_from_preact(donor_hidden, acceptor_hidden) - self.train_prior_logit
    }
}

struct CandidateSite {
    pos: i64,
    motif: Motif2,
    llr: f64,
    pair_hidden: [f64; MLP_HIDDEN],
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
    pair_classifier: Option<PairClassifier>,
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
        let mut spans_by_strand: HashMap<StrandKey<'_>, Vec<Span>> = HashMap::new();
        let mut donor_sites: HashMap<StrandKey<'_>, HashSet<i64>> = HashMap::new();
        let mut acceptor_sites: HashMap<StrandKey<'_>, HashSet<i64>> = HashMap::new();
        for tr in &oriented_txs {
            let Some(view) = genome.view(tr.seqid, tr.strand) else {
                continue;
            };
            let strand_key = (tr.seqid, tr.strand);
            spans_by_strand.entry(strand_key).or_default().push(tr.span);
            for &(intron_start, intron_end) in &tr.introns {
                if let (Some(donor_motif), Some(acceptor_motif)) = (
                    Motif2::at(view.seq, intron_start),
                    Motif2::at(view.seq, intron_end - 1),
                ) && motif_pairs.contains(donor_motif, acceptor_motif)
                {
                    donor_sites
                        .entry(strand_key)
                        .or_default()
                        .insert(intron_start);
                    acceptor_sites
                        .entry(strand_key)
                        .or_default()
                        .insert(intron_end - 1);
                }
            }
        }
        let merged_spans: HashMap<_, _> = spans_by_strand
            .into_iter()
            .map(|(strand_key, spans)| (strand_key, merge(&spans)))
            .collect();
        let donor_classifier =
            SiteClassifier::fit(genome, &merged_spans, &donor_sites, motif_pairs.donor_mask)?;
        let acceptor_classifier = SiteClassifier::fit(
            genome,
            &merged_spans,
            &acceptor_sites,
            motif_pairs.acceptor_mask,
        )?;
        let pair_classifier = PairClassifier::fit(&oriented_txs, genome, &motif_pairs);
        Some(Self {
            donor_classifier,
            acceptor_classifier,
            motif_pairs,
            pair_classifier,
        })
    }

    pub fn predict_introns(&self, view: StrandView<'_>, (tx_start, tx_end): Span) -> Vec<Span> {
        if tx_end - tx_start + 1 < 6 {
            return Vec::new();
        }
        let (mut donor_candidates, mut acceptor_candidates) = (Vec::new(), Vec::new());
        let (mut site_features, mut pair_features) = ([0.0; SITE_FEAT_DIM], [0.0; PAIR_SITE_DIM]);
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
            if !is_donor && !is_acceptor {
                continue;
            }
            if self.pair_classifier.is_some() {
                view.haar.eval_pair_features(pos, &mut pair_features);
            }
            let make_candidate = |llr: f64, is_donor_role: bool| CandidateSite {
                pos,
                motif,
                llr,
                pair_hidden: self
                    .pair_classifier
                    .as_ref()
                    .map_or([0.0; MLP_HIDDEN], |clf| {
                        clf.project(&pair_features, is_donor_role)
                    }),
            };
            if is_donor {
                donor_candidates.push(make_candidate(donor_llr, true));
            }
            if is_acceptor {
                acceptor_candidates.push(make_candidate(acceptor_llr, false));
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
                let passes = match self.pair_classifier.as_ref() {
                    Some(clf) => {
                        let pair_llr = clf.llr(&donor.pair_hidden, &acceptor.pair_hidden);
                        pair_llr > 0.0
                            && donor_logit + acceptor_logit + pair_llr + clf.cond_prior_logit > 0.0
                    }
                    None => donor_logit + acceptor_logit > 0.0,
                };
                if passes {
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
