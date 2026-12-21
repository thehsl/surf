use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use crate::gff3::{Span, Transcript};
use crate::haar::{HaarIndex, SITE_FEAT_DIM};
use crate::logreg::{LinearModel, RowSource, fit_logreg};
use crate::seq::{Motif2, NUM_MOTIF2, Strand, TxSeqs};

#[derive(Clone, Copy)]
pub struct StrandView<'a> {
    pub seq: &'a [u8],
    pub haar: &'a HaarIndex,
}

pub struct IndexedGenome<'a> {
    tx_seqs: &'a TxSeqs<'a>,
    indices: HashMap<String, [Option<HaarIndex>; 2]>,
}

impl<'a> IndexedGenome<'a> {
    pub fn build(transcripts: &[Transcript], tx_seqs: &'a TxSeqs<'a>) -> Self {
        let keys: Vec<(String, Strand)> = transcripts
            .iter()
            .filter_map(|tr| Some((tr.seqid.clone(), tr.strand_enum()?)))
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        let built: Vec<(String, Strand, HaarIndex)> = keys
            .into_par_iter()
            .map(|(id, st)| {
                let hi = HaarIndex::new(tx_seqs.get_strand(&id, st));
                (id, st, hi)
            })
            .collect();
        let mut indices: HashMap<String, [Option<HaarIndex>; 2]> = HashMap::new();
        for (id, st, hi) in built {
            let slot = indices.entry(id).or_default();
            slot[st.code() as usize] = Some(hi);
        }
        Self { tx_seqs, indices }
    }

    #[inline]
    pub fn view(&self, seqid: &str, strand: Strand) -> Option<StrandView<'_>> {
        let haar = self.indices.get(seqid)?[strand.code() as usize].as_ref()?;
        Some(StrandView {
            seq: self.tx_seqs.get_strand(seqid, strand),
            haar,
        })
    }
}

pub struct SiteFeatures<'a> {
    pub segments: &'a [(&'a [u8], &'a HaarIndex, &'a [i64], usize)],
    pub n_samples: usize,
}

impl RowSource for SiteFeatures<'_> {
    fn nrows(&self) -> usize {
        self.n_samples
    }

    fn ncols(&self) -> usize {
        SITE_FEAT_DIM
    }

    fn for_each_row<F: FnMut(usize, &[f64])>(&self, start: usize, end: usize, mut f: F) {
        let mut feat = [0.0f64; SITE_FEAT_DIM];
        let mut row = start;
        let mut seg = self
            .segments
            .partition_point(|&(_, _, pos, off)| off + pos.len() <= row);
        while row < end {
            let (tx, idx, pos, off) = self.segments[seg];
            let take_end = end.min(off + pos.len());
            for r in row..take_end {
                idx.eval_site_features(tx, pos[r - off], &mut feat);
                f(r, &feat);
            }
            row = take_end;
            seg += 1;
        }
    }
}

pub type SiteHit = (i64, Motif2);
pub type HitMap<'a> = HashMap<(&'a str, Strand), Vec<SiteHit>>;

pub struct SiteClassifier {
    model: LinearModel,
    pooled_prior: f64,
    base_prior: f64,
    motif_mask: [bool; NUM_MOTIF2],
    motif_prior: [f64; NUM_MOTIF2],
}

impl SiteClassifier {
    #[inline]
    pub fn accepts_motif(&self, motif: Motif2) -> bool {
        self.motif_mask[motif.index()]
    }

    #[inline]
    pub fn log_odds(&self, feat: &[f64; SITE_FEAT_DIM], motif: Motif2) -> f64 {
        (self.model.score(feat) - self.pooled_prior) + self.motif_prior[motif.index()]
    }

    #[inline]
    pub fn is_candidate(&self, log_odds: f64) -> bool {
        log_odds > self.pooled_prior
    }

    #[inline]
    pub fn bp_llr(&self, log_odds: f64) -> f64 {
        log_odds - self.base_prior
    }
}

pub fn fit_site_classifier<'a>(
    genome: &'a IndexedGenome<'a>,
    spans_by_ss: &HashMap<(&'a str, Strand), Vec<Span>>,
    pos_sites: &HashMap<(&'a str, Strand), HashSet<i64>>,
    motif_mask: [bool; NUM_MOTIF2],
    merged_bases: usize,
) -> Option<(SiteClassifier, HitMap<'a>)> {
    let mut keys: Vec<(&'a str, Strand)> = spans_by_ss.keys().copied().collect();
    keys.sort_unstable();
    type ScannedSeg<'b> = (&'b str, Strand, StrandView<'b>, Vec<i64>, Vec<Motif2>);
    let mut scanned: Vec<ScannedSeg<'_>> = Vec::with_capacity(keys.len());
    for &(seqid, strand) in &keys {
        let Some(spans) = spans_by_ss.get(&(seqid, strand)) else {
            continue;
        };
        let Some(view) = genome.view(seqid, strand) else {
            continue;
        };
        let n = view.seq.len() as i64;
        let per_span: Vec<(Vec<i64>, Vec<Motif2>)> = spans
            .par_iter()
            .map(|&(s0, s1)| {
                let lo = (s0 - 1).max(0) as usize;
                let hi = (s1 - 1).min(n - 1).max(0) as usize;
                let mut pos_v = Vec::new();
                let mut mot_v = Vec::new();
                for p in lo..hi {
                    if let Some(m) = Motif2::from_codes(view.seq[p], view.seq[p + 1])
                        && motif_mask[m.index()]
                    {
                        pos_v.push((p + 1) as i64);
                        mot_v.push(m);
                    }
                }
                (pos_v, mot_v)
            })
            .collect();
        let cap: usize = per_span.iter().map(|p| p.0.len()).sum();
        if cap == 0 {
            continue;
        }
        let mut pos_v = Vec::with_capacity(cap);
        let mut mot_v = Vec::with_capacity(cap);
        for (pv, mv) in per_span {
            pos_v.extend(pv);
            mot_v.extend(mv);
        }
        scanned.push((seqid, strand, view, pos_v, mot_v));
    }

    let total_n: usize = scanned.iter().map(|s| s.3.len()).sum();
    if total_n < 4 {
        return None;
    }

    let mut segments = Vec::with_capacity(scanned.len());
    let mut y = Vec::with_capacity(total_n);
    let mut m_counts = [(0usize, 0usize); NUM_MOTIF2];
    let (mut off, mut n_pos) = (0usize, 0usize);
    for (seqid, strand, view, pos_v, mot_v) in &scanned {
        segments.push((view.seq, view.haar, pos_v.as_slice(), off));
        off += pos_v.len();
        let pset = pos_sites.get(&(*seqid, *strand));
        for (&p, &m) in pos_v.iter().zip(mot_v.iter()) {
            let is_p = pset.is_some_and(|s| s.contains(&p));
            n_pos += usize::from(is_p);
            let e = &mut m_counts[m.index()];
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
    let bg_bases = merged_bases.saturating_sub(n_pos).max(n_neg).max(1);
    let base_prior = (n_pos as f64 / bg_bases as f64).ln();
    let mut motif_prior = [f64::NEG_INFINITY; NUM_MOTIF2];
    for i in 0..NUM_MOTIF2 {
        if motif_mask[i] && (m_counts[i].0 + m_counts[i].1) > 0 {
            motif_prior[i] = ((m_counts[i].0 as f64 + 0.5) / (m_counts[i].1 as f64 + 0.5)).ln();
        }
    }

    let clf = SiteClassifier {
        model,
        pooled_prior,
        base_prior,
        motif_mask,
        motif_prior,
    };

    let mut offsets = Vec::with_capacity(scanned.len());
    let mut off = 0usize;
    for (_, _, _, pos_v, _) in &scanned {
        offsets.push(off);
        off += pos_v.len();
    }
    let hit_map: HitMap<'a> = scanned
        .par_iter()
        .zip(offsets.par_iter())
        .map(|(&(seqid, strand, _, ref pos_v, ref mot_v), &base_row)| {
            let mut hits = Vec::new();
            for (k, (&p, &m)) in pos_v.iter().zip(mot_v.iter()).enumerate() {
                let lo = post[base_row + k] - pooled_prior + clf.motif_prior[m.index()];
                if clf.is_candidate(lo) {
                    hits.push((p, m));
                }
            }
            ((seqid, strand), hits)
        })
        .collect();

    Some((clf, hit_map))
}
