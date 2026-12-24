use std::collections::{BTreeMap, HashMap, HashSet};

use rayon::prelude::*;

use crate::eval::{EvalReport, evaluate_splicing};
use crate::gff3::{Gff3, Span, SpliceSites, Tx, merge};
use crate::haar::{HaarIndex, SITE_FEAT_DIM};
use crate::mlp::{MlpModel, RowSource, fit_mlp};
use crate::seq::{Strand, StrandSeqs, orient_interval};

const STUDY_FOLDS: usize = 5;
const MIN_INTRON_LEN: i64 = 4;
const GT: [u8; 2] = [2, 3];
const AG: [u8; 2] = [0, 2];

type StrandKey<'a> = (&'a str, Strand);
type StrandSpans<'a> = HashMap<StrandKey<'a>, Vec<Span>>;
type StrandSites<'a> = HashMap<StrandKey<'a>, HashSet<i64>>;
type ScoredSite = (i64, f64);

#[inline]
fn dinuc_at(seq: &[u8], pos: i64) -> Option<&[u8]> {
    usize::try_from(pos - 1)
        .ok()
        .and_then(|i| seq.get(i..i + 2))
}

#[inline]
fn is_gt_ag(seq: &[u8], start: i64, end: i64) -> bool {
    dinuc_at(seq, start) == Some(&GT[..]) && dinuc_at(seq, end - 1) == Some(&AG[..])
}

struct IndexedGenome<'a> {
    seqs: &'a StrandSeqs<'a>,
    indices: HashMap<String, [Option<HaarIndex>; 2]>,
}

impl<'a> IndexedGenome<'a> {
    fn build(txs: &[Tx], seqs: &'a StrandSeqs<'a>) -> Self {
        let keys: HashSet<_> = txs.iter().map(|t| (t.seqid.clone(), t.strand)).collect();
        let built: Vec<_> = keys
            .into_par_iter()
            .map(|(s, st)| (s.clone(), st, HaarIndex::new(seqs.get_strand(&s, st))))
            .collect();
        let mut indices: HashMap<String, [Option<HaarIndex>; 2]> = HashMap::new();
        for (s, st, h) in built {
            indices.entry(s).or_default()[st as usize] = Some(h);
        }
        Self { seqs, indices }
    }

    #[inline]
    fn view(&self, seqid: &str, strand: Strand) -> Option<(&'a [u8], &HaarIndex)> {
        let haar = self.indices.get(seqid)?[strand as usize].as_ref()?;
        Some((self.seqs.get_strand(seqid, strand), haar))
    }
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

    fn for_each_row<F: FnMut(usize, &[f64])>(&self, start: usize, end: usize, mut f: F) {
        let mut feat = [0.0f64; SITE_FEAT_DIM];
        let mut row = start;
        let mut seg = self
            .segments
            .partition_point(|&(_, pos, off)| off + pos.len() <= row);
        while row < end {
            let (haar, pos, off) = self.segments[seg];
            let take = end.min(off + pos.len());
            for r in row..take {
                haar.eval_site_features(pos[r - off], &mut feat);
                f(r, &feat);
            }
            row = take;
            seg += 1;
        }
    }
}

fn fit_site_mlp<'a>(
    genome: &'a IndexedGenome<'a>,
    spans: &StrandSpans<'a>,
    positives: &StrandSites<'a>,
    motif: [u8; 2],
) -> Option<MlpModel> {
    let mut keys: Vec<_> = spans.keys().copied().collect();
    keys.sort_unstable();
    let mut scanned = Vec::with_capacity(keys.len());
    for &(seqid, strand) in &keys {
        let Some((seq, haar)) = genome.view(seqid, strand) else {
            continue;
        };
        let seq_len = seq.len() as i64;
        let pos: Vec<i64> = spans[&(seqid, strand)]
            .par_iter()
            .flat_map(|&(s, e)| {
                let (lo, hi) = (
                    (s - 1).max(0) as usize,
                    (e - 1).min(seq_len - 1).max(0) as usize,
                );
                (lo..hi)
                    .filter(|&i| seq[i..i + 2] == motif)
                    .map(|i| (i + 1) as i64)
                    .collect::<Vec<_>>()
            })
            .collect();
        if !pos.is_empty() {
            scanned.push((seqid, strand, haar, pos));
        }
    }
    let n: usize = scanned.iter().map(|s| s.3.len()).sum();
    if n < 4 {
        return None;
    }
    let (mut segs, mut labels, mut off, mut n_pos) = (
        Vec::with_capacity(scanned.len()),
        Vec::with_capacity(n),
        0,
        0,
    );
    for (seqid, strand, haar, pos) in &scanned {
        segs.push((*haar, pos.as_slice(), off));
        off += pos.len();
        let ps = positives.get(&(*seqid, *strand));
        for &p in pos {
            let y = ps.is_some_and(|s| s.contains(&p));
            n_pos += usize::from(y);
            labels.push(y);
        }
    }
    (n_pos >= 2 && n - n_pos >= 2)
        .then(|| {
            fit_mlp(
                &SiteFeatures {
                    segments: &segs,
                    n_rows: n,
                },
                &labels,
                1e-5,
                15,
                42,
            )
        })
        .flatten()
}

struct SpliceModel {
    donor: MlpModel,
    acceptor: MlpModel,
}

impl SpliceModel {
    fn fit<'a>(
        genome: &'a IndexedGenome<'a>,
        items: &[(&'a str, Strand, Span, Vec<Span>)],
    ) -> Option<Self> {
        if items.is_empty() {
            return None;
        }
        let (mut spans, mut donors, mut acceptors): (StrandSpans, StrandSites, StrandSites) =
            Default::default();
        for (seqid, strand, span, introns) in items {
            let Some((seq, _)) = genome.view(seqid, *strand) else {
                continue;
            };
            let key = (*seqid, *strand);
            spans.entry(key).or_default().push(*span);
            for &(s, e) in introns {
                if is_gt_ag(seq, s, e) {
                    donors.entry(key).or_default().insert(s);
                    acceptors.entry(key).or_default().insert(e - 1);
                }
            }
        }
        let merged: StrandSpans = spans.into_iter().map(|(k, v)| (k, merge(&v))).collect();
        Some(Self {
            donor: fit_site_mlp(genome, &merged, &donors, GT)?,
            acceptor: fit_site_mlp(genome, &merged, &acceptors, AG)?,
        })
    }

    fn predict_scored(
        &self,
        seq: &[u8],
        haar: &HaarIndex,
        (tx_start, tx_end): Span,
    ) -> (Vec<ScoredSite>, Vec<ScoredSite>) {
        let (mut donors, mut acceptors) = (Vec::new(), Vec::new());
        let mut feat = [0.0; SITE_FEAT_DIM];
        for pos in (tx_start + 1)..=(tx_end - 2) {
            let pair = dinuc_at(seq, pos);
            let is_gt = pair == Some(&GT[..]);
            if !is_gt && pair != Some(&AG[..]) {
                continue;
            }
            haar.eval_site_features(pos, &mut feat);
            if is_gt {
                let l = self.donor.score(&feat);
                if l > 0.0 {
                    donors.push((pos, l));
                }
            } else {
                let l = self.acceptor.score(&feat);
                if l > 0.0 {
                    acceptors.push((pos + 1, l));
                }
            }
        }
        (donors, acceptors)
    }

    fn predict_txs<'a>(&self, txs: &[&'a Tx], genome: &IndexedGenome<'_>) -> Vec<SpliceSites<'a>> {
        txs.par_iter()
            .filter_map(|&tx| {
                let (seq, haar) = genome.view(&tx.seqid, tx.strand)?;
                let len = seq.len() as i64;
                let sp = tx.span();
                let (d, a) =
                    self.predict_scored(seq, haar, orient_interval(sp.0, sp.1, tx.strand, len));
                let map = |xs: Vec<ScoredSite>| {
                    let mut v: Vec<i64> = xs
                        .into_iter()
                        .map(|(p, _)| orient_interval(p, p, tx.strand, len).0)
                        .collect();
                    v.sort_unstable();
                    v
                };
                Some(SpliceSites {
                    tx,
                    donors: map(d),
                    acceptors: map(a),
                })
            })
            .collect()
    }
}

fn select_canonical(txs: &[Tx], use_cds: bool) -> Vec<&Tx> {
    let mut by_gene: BTreeMap<(&str, Strand, &str), Vec<&Tx>> = BTreeMap::new();
    for tr in txs {
        if use_cds && tr.cds.is_empty() {
            continue;
        }
        let sp = if use_cds {
            (tr.cds[0].0, tr.cds.last().unwrap().1)
        } else {
            tr.span()
        };
        if sp.1 >= sp.0 {
            by_gene
                .entry((&tr.seqid, tr.strand, &tr.gid))
                .or_default()
                .push(tr);
        }
    }
    let exon_len = |tr: &Tx| {
        let (sp, ivs) = if use_cds {
            (
                (tr.cds[0].0, tr.cds.last().unwrap().1),
                crate::gff3::gaps(&tr.cds),
            )
        } else {
            (tr.span(), tr.introns())
        };
        sp.1 - sp.0 + 1 - ivs.iter().map(|&(s, e)| e - s + 1).sum::<i64>()
    };
    by_gene
        .into_values()
        .map(|g| {
            g.into_iter()
                .max_by(|a, b| {
                    exon_len(a)
                        .cmp(&exon_len(b))
                        .then_with(|| b.tid.cmp(&a.tid))
                })
                .unwrap()
        })
        .collect()
}

fn locus_folds(txs: &[&Tx]) -> Vec<usize> {
    let mut by_strand: BTreeMap<StrandKey<'_>, Vec<(i64, i64, usize)>> = BTreeMap::new();
    for (idx, tr) in txs.iter().enumerate() {
        let sp = tr.span();
        if sp.1 >= sp.0 {
            by_strand
                .entry((&tr.seqid, tr.strand))
                .or_default()
                .push((sp.0, sp.1, idx));
        }
    }
    let (mut folds, mut locus) = (vec![0; txs.len()], 0);
    for mut entries in by_strand.into_values() {
        entries.sort_unstable();
        let mut cur_end = i64::MIN;
        for (start, end, idx) in entries {
            if start > cur_end {
                locus += usize::from(cur_end != i64::MIN);
                cur_end = end;
            } else {
                cur_end = cur_end.max(end);
            }
            folds[idx] = locus % STUDY_FOLDS;
        }
        locus += 1;
    }
    folds
}

fn orient_items<'a>(
    txs: &[&'a Tx],
    genome: &IndexedGenome<'_>,
) -> Vec<(&'a str, Strand, Span, Vec<Span>)> {
    txs.par_iter()
        .filter_map(|&tr| {
            let (seq, _) = genome.view(&tr.seqid, tr.strand)?;
            let (sp, ivs) = tr.oriented(seq.len() as i64, false)?;
            Some((tr.seqid.as_str(), tr.strand, sp, ivs))
        })
        .collect()
}

pub fn predict_self<'a>(txs: &'a [Tx], strand_seqs: &StrandSeqs<'_>) -> Vec<SpliceSites<'a>> {
    let genome = IndexedGenome::build(txs, strand_seqs);
    let refs: Vec<&Tx> = txs.iter().collect();
    match SpliceModel::fit(&genome, &orient_items(&refs, &genome)) {
        Some(model) => model.predict_txs(&refs, &genome),
        None => refs
            .into_iter()
            .map(|tx| SpliceSites {
                tx,
                donors: Vec::new(),
                acceptors: Vec::new(),
            })
            .collect(),
    }
}

pub fn run_study(txs: &[Tx], strand_seqs: &StrandSeqs<'_>) -> EvalReport {
    let canonical = select_canonical(txs, false);
    let genome = IndexedGenome::build(txs, strand_seqs);
    let folds = locus_folds(&canonical);
    let mut preds = Vec::with_capacity(canonical.len());
    for fold in 0..STUDY_FOLDS {
        let (mut train, mut test) = (Vec::new(), Vec::new());
        for (&tr, &f) in canonical.iter().zip(&folds) {
            if f == fold {
                test.push(tr);
            } else {
                train.push(tr);
            }
        }
        if let Some(model) = SpliceModel::fit(&genome, &orient_items(&train, &genome)) {
            preds.extend(model.predict_txs(&test, &genome));
        }
    }
    evaluate_splicing(&canonical, &preds)
}

#[derive(Clone, Debug, Default)]
pub struct RefineStats {
    pub total_tx: usize,
    pub clean_tx: usize,
    pub clean_introns: usize,
    pub passed_through: bool,
    pub repaired_tx: usize,
    pub boundaries_shifted: usize,
}

#[inline]
fn step_orf(st: u8, b: u8, allow_stop: bool) -> Option<u8> {
    match (st, b) {
        (0, 3) => Some(2),
        (0, _) => Some(1),
        (1, _) => Some(3),
        (2, 0) => Some(4),
        (2, 2) => Some(5),
        (2, _) => Some(3),
        (4, 0 | 2) | (5, 0) if !allow_stop => None,
        _ => Some(0),
    }
}

#[inline]
fn scan_no_stop(seq: &[u8], st: u8, lo: i64, hi: i64) -> Option<u8> {
    (lo..hi).try_fold(st, |s, p| step_orf(s, seq[(p - 1) as usize], false))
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

fn cds_valid_orf(cds: &[Span], seq: &[u8]) -> (bool, bool, bool) {
    let total: i64 = cds.iter().map(|&(a, b)| b - a + 1).sum();
    if total < 6 || total % 3 != 0 {
        return (false, false, false);
    }
    let (mut head, mut tail, mut seen, mut st) = ([4u8; 3], [4u8; 3], 0i64, Some(0u8));
    for &(a, b) in cds {
        for &base in &seq[(a - 1) as usize..b as usize] {
            if seen < 3 {
                head[seen as usize] = base;
            }
            if seen >= total - 3 {
                tail[(seen - (total - 3)) as usize] = base;
            }
            st = st.and_then(|s| step_orf(s, base, seen == total - 1));
            seen += 1;
        }
    }
    (
        head == [0, 3, 2],
        matches!(tail, [3, 0, 0] | [3, 0, 2] | [3, 2, 0]),
        st == Some(0),
    )
}

fn prefix_state(seq: &[u8], cds: &[Span], mut idx: usize, mut hi: i64, frame: usize) -> u8 {
    let need = frame % 3;
    let (mut bases, mut got) = ([0u8; 2], 0);
    while got < need {
        while hi > cds[idx].0 && got < need {
            hi -= 1;
            bases[got] = seq[(hi - 1) as usize];
            got += 1;
        }
        if got < need {
            if idx == 0 {
                return [0, 1, 3][need];
            }
            idx -= 1;
            hi = cds[idx].1 + 1;
        }
    }
    bases[..need]
        .iter()
        .rev()
        .fold(0, |st, &b| step_orf(st, b, true).unwrap_or(0))
}

fn no_stop(
    seq: &[u8],
    cds: &[Span],
    mut idx: usize,
    mut pos: i64,
    mut rem: i64,
    mut st: u8,
) -> bool {
    while rem > 0 && idx < cds.len() {
        if pos > cds[idx].1 {
            idx += 1;
            pos = cds.get(idx).map_or(0, |s| s.0);
            continue;
        }
        let Some(next) = step_orf(
            st,
            seq[(pos - 1) as usize],
            idx + 1 == cds.len() && pos == cds[idx].1,
        ) else {
            return false;
        };
        st = next;
        pos += 1;
        rem -= 1;
    }
    true
}

#[inline]
fn has_site(sites: &[ScoredSite], pos: i64) -> bool {
    sites.binary_search_by_key(&pos, |&(p, _)| p).is_ok()
}

#[inline]
fn sites_in(sites: &[ScoredSite], lo: i64, hi: i64) -> &[ScoredSite] {
    if hi < lo {
        return &[];
    }
    &sites[sites.partition_point(|&(p, _)| p < lo)..sites.partition_point(|&(p, _)| p <= hi)]
}

fn refine_tx_cds(
    model: &SpliceModel,
    seq: &[u8],
    haar: &HaarIndex,
    orig: &[Span],
) -> (Vec<Span>, usize) {
    let mut out = orig.to_vec();
    let (donors, acceptors) = model.predict_scored(seq, haar, (out[0].0, out.last().unwrap().1));
    let (mut shifted, mut k, mut frame) = (0usize, 0usize, 0usize);
    while k + 1 < out.len() {
        let (d, e) = (out[k].1 + 1, out[k + 1].0 - 1);
        let d_frame = (frame + (out[k].1 - out[k].0 + 1) as usize) % 3;
        let (d_ok, e_ok) = (
            e >= d + 3 && has_site(&donors, d),
            e >= d + 3 && has_site(&acceptors, e),
        );
        if d_ok && e_ok {
            frame = d_frame;
            k += 1;
            continue;
        }
        let (d_lo, e_hi) = (
            out[k].0 + if k == 0 { 3 } else { 1 },
            out[k + 1].1 - if k + 2 == out.len() { 3 } else { 1 },
        );
        let d_st = prefix_state(seq, &out, k, d, d_frame);
        let mut best: Option<(f64, i64, i64)> = None;
        for &(nd, dl) in sites_in(&donors, d_lo, e - 3) {
            if scan_no_stop(seq, d_st, d, nd).is_none() {
                continue;
            }
            let nf = (frame + (nd - out[k].0) as usize) % 3;
            let j_st = prefix_state(seq, &out, k, nd, nf);
            for &(ne, el) in sites_in(&acceptors, d + 3, e_hi) {
                let score = dl + el;
                if ne < nd + 3
                    || ((nd - d) - (ne - e)).rem_euclid(3) != 0
                    || best.is_some_and(|(cur, _, _)| score <= cur)
                {
                    continue;
                }
                let count = if ne < e {
                    (e - ne) + ((3 - d_frame) % 3) as i64
                } else {
                    ((3 - nf) % 3) as i64
                };
                if no_stop(seq, &out, k + 1, ne + 1, count, j_st) {
                    best = Some((score, nd, ne));
                }
            }
        }
        if let Some((_, nd, ne)) = best {
            out[k].1 = nd - 1;
            out[k + 1].0 = ne + 1;
            shifted += usize::from(nd != d) + usize::from(ne != e);
            frame = (frame + (out[k].1 - out[k].0 + 1) as usize) % 3;
            k += 1;
            continue;
        }
        let tail = ((3 - d_frame) % 3) as i64;
        if e >= d + 3
            && !d_ok
            && !e_ok
            && (e - d + 1).rem_euclid(3) == 0
            && scan_no_stop(seq, d_st, d, e + 1)
                .is_some_and(|st| no_stop(seq, &out, k + 1, e + 1, tail, st))
        {
            out[k].1 = out[k + 1].1;
            out.remove(k + 1);
            continue;
        }
        frame = d_frame;
        k += 1;
    }

    let (mut final_cds, mut seg_frame, total) = (Vec::with_capacity(out.len()), 0usize, out.len());
    for (idx, &(ex_lo, ex_hi)) in out.iter().enumerate() {
        let (lo, hi) = (
            ex_lo + if idx == 0 { 3 } else { 1 },
            ex_hi - if idx + 1 == total { 3 } else { 1 },
        );
        let mut pairs = Vec::new();
        if hi >= lo + 3 {
            let e_cands = sites_in(&acceptors, lo + 3, hi);
            for &(d, dl) in sites_in(&donors, lo, hi - 3) {
                let jf = (seg_frame + (d - ex_lo) as usize) % 3;
                let j_st = prefix_state(seq, &out, idx, d, jf);
                let tail = ((3 - jf) % 3) as i64;
                for &(e, el) in e_cands {
                    if e >= d + 3
                        && (e - d + 1).rem_euclid(3) == 0
                        && no_stop(seq, &out, idx, e + 1, tail, j_st)
                    {
                        pairs.push((dl + el, d, e));
                    }
                }
            }
        }
        pairs.sort_unstable_by(|x, y| y.0.total_cmp(&x.0));
        let mut chosen: Vec<Span> = Vec::new();
        for (_, d, e) in pairs {
            if chosen.iter().all(|&(pd, pe)| e + 2 <= pd || pe + 2 <= d) {
                chosen.push((d, e));
            }
        }
        chosen.sort_unstable();
        let mut cur_lo = ex_lo;
        for (d, e) in chosen {
            final_cds.push((cur_lo, d - 1));
            cur_lo = e + 1;
        }
        final_cds.push((cur_lo, ex_hi));
        seg_frame = (seg_frame + (ex_hi - ex_lo + 1) as usize) % 3;
    }
    (final_cds, shifted)
}

pub fn refine_dataset(ds: &mut Gff3, strand_seqs: &StrandSeqs<'_>) -> RefineStats {
    let mut stats = RefineStats {
        total_tx: ds.txs.iter().filter(|t| !t.cds.is_empty()).count(),
        ..Default::default()
    };
    let genome = IndexedGenome::build(&ds.txs, strand_seqs);
    let clean: Vec<_> = select_canonical(&ds.txs, true)
        .into_iter()
        .filter_map(|tr| {
            let (seq, _) = genome.view(&tr.seqid, tr.strand)?;
            let len = seq.len() as i64;
            if !cds_valid_orf(&orient_cds(&tr.cds, tr.strand, len), seq).2 {
                return None;
            }
            let (sp, ivs) = tr.oriented(len, true)?;
            ivs.iter()
                .all(|&(s, e)| e - s + 1 >= MIN_INTRON_LEN && is_gt_ag(seq, s, e))
                .then_some((tr.seqid.as_str(), tr.strand, sp, ivs))
        })
        .collect();
    stats.clean_tx = clean.len();
    stats.clean_introns = clean.iter().map(|t| t.3.len()).sum();
    let Some(model) = (stats.clean_introns >= SITE_FEAT_DIM)
        .then(|| SpliceModel::fit(&genome, &clean))
        .flatten()
    else {
        stats.passed_through = true;
        return stats;
    };
    let edits: Vec<_> = ds
        .txs
        .par_iter()
        .map(|tr| {
            if tr.cds.is_empty() {
                return (None, 0);
            }
            let Some((seq, haar)) = genome.view(&tr.seqid, tr.strand) else {
                return (None, 0);
            };
            let len = seq.len() as i64;
            let orig = orient_cds(&tr.cds, tr.strand, len);
            let (atg, stop, _) = cds_valid_orf(&orig, seq);
            let ok_gt_ag = orig.windows(2).all(|w| {
                w[1].0 <= w[0].1 + 1
                    || (w[1].0 - w[0].1 > MIN_INTRON_LEN && is_gt_ag(seq, w[0].1 + 1, w[1].0 - 1))
            });
            if !atg || !stop || !ok_gt_ag {
                return (None, 0);
            }
            let (new_cds, sh) = refine_tx_cds(&model, seq, haar, &orig);
            (
                Some(orient_cds(&new_cds, tr.strand, len)).filter(|c| *c != tr.cds),
                sh,
            )
        })
        .collect();
    for (tr, (new_cds, sh)) in ds.txs.iter_mut().zip(edits) {
        if let Some(cds) = new_cds {
            tr.apply_cds(cds);
            stats.repaired_tx += 1;
            stats.boundaries_shifted += sh;
        }
    }
    stats
}
