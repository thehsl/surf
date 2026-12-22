use std::collections::{BTreeMap, HashMap, HashSet};

use rayon::prelude::*;

use crate::eval::{EvalReport, evaluate_splicing};
use crate::gff3::{OrientedTx, Span, Transcript, merge};
use crate::haar::{HaarIndex, SITE_FEAT_DIM};
use crate::mlp::{MlpModel, RowSource, fit_mlp};
use crate::seq::{Motif2, NUM_MOTIF2, Strand, TxSeqs, orient_interval};

const STUDY_FOLDS: usize = 5;
const MIN_MOTIF_PAIR_DIV: usize = 100;
const NORMAL_IQR_TO_SD: f64 = 1.348_979_500_392_163_4;

type SsKey<'a> = (&'a str, Strand);
type LocusEntry = (i64, i64, usize);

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
        let keys: HashSet<_> = transcripts
            .iter()
            .filter_map(|tr| Some((tr.seqid.clone(), tr.strand_enum()?)))
            .collect();
        let built: Vec<_> = keys
            .into_par_iter()
            .map(|(id, st)| {
                let hi = HaarIndex::new(tx_seqs.get_strand(&id, st));
                (id, st, hi)
            })
            .collect();
        let mut indices: HashMap<String, [Option<HaarIndex>; 2]> = HashMap::new();
        for (id, st, hi) in built {
            indices.entry(id).or_default()[st as usize] = Some(hi);
        }
        Self { tx_seqs, indices }
    }

    #[inline]
    pub fn view(&self, seqid: &str, strand: Strand) -> Option<StrandView<'_>> {
        let haar = self.indices.get(seqid)?[strand as usize].as_ref()?;
        Some(StrandView {
            seq: self.tx_seqs.get_strand(seqid, strand),
            haar,
        })
    }
}

pub struct MotifPairModel {
    pub donor_mask: [bool; NUM_MOTIF2],
    pub acc_mask: [bool; NUM_MOTIF2],
    allowed: [u16; NUM_MOTIF2],
}

impl MotifPairModel {
    pub fn fit(oriented: &[OrientedTx<'_>], genome: &IndexedGenome<'_>) -> Option<Self> {
        let uniq: HashSet<_> = oriented
            .iter()
            .flat_map(|tr| {
                tr.introns
                    .iter()
                    .map(move |&(is, ie)| (tr.seqid, tr.strand, is, ie))
            })
            .collect();
        let (mut counts, mut total) = ([[0usize; NUM_MOTIF2]; NUM_MOTIF2], 0usize);
        for (seqid, strand, is, ie) in uniq {
            if let Some(view) = genome.view(seqid, strand)
                && let (Some(dm), Some(am)) =
                    (Motif2::at(view.seq, is), Motif2::at(view.seq, ie - 1))
            {
                counts[dm.index()][am.index()] += 1;
                total += 1;
            }
        }
        if total < 4 {
            return None;
        }
        let min_pair = 1.max(total / MIN_MOTIF_PAIR_DIV);
        let (mut donor_mask, mut acc_mask, mut allowed, mut valid) = (
            [false; NUM_MOTIF2],
            [false; NUM_MOTIF2],
            [0u16; NUM_MOTIF2],
            0usize,
        );
        for (dm, row) in counts.iter().enumerate() {
            for (am, &c) in row.iter().enumerate() {
                if c >= min_pair {
                    donor_mask[dm] = true;
                    acc_mask[am] = true;
                    allowed[dm] |= 1u16 << am;
                    valid += c;
                }
            }
        }
        (valid >= 4).then_some(Self {
            donor_mask,
            acc_mask,
            allowed,
        })
    }

    #[inline]
    pub fn contains(&self, dm: Motif2, am: Motif2) -> bool {
        (self.allowed[dm.index()] & (1u16 << am.index())) != 0
    }
}

struct SiteFeatures<'a>(&'a [(&'a HaarIndex, &'a [i64], usize)], usize);

impl RowSource for SiteFeatures<'_> {
    fn nrows(&self) -> usize {
        self.1
    }

    fn ncols(&self) -> usize {
        SITE_FEAT_DIM
    }

    fn for_each_row<F: FnMut(usize, &[f64])>(&self, start: usize, end: usize, mut f: F) {
        let mut feat = [0.0f64; SITE_FEAT_DIM];
        let mut row = start;
        let mut seg = self
            .0
            .partition_point(|&(_, pos, off)| off + pos.len() <= row);
        while row < end {
            let (idx, pos, off) = self.0[seg];
            let take = end.min(off + pos.len());
            for r in row..take {
                idx.eval_site_features(pos[r - off], &mut feat);
                f(r, &feat);
            }
            row = take;
            seg += 1;
        }
    }
}

struct SiteClassifier {
    model: MlpModel,
    prior_logit: f64,
    motif_offset: [f64; NUM_MOTIF2],
    log_density: f64,
    motif_mask: [bool; NUM_MOTIF2],
}

impl SiteClassifier {
    fn fit<'a>(
        genome: &'a IndexedGenome<'a>,
        spans_by_ss: &HashMap<SsKey<'a>, Vec<Span>>,
        pos_sites: &HashMap<SsKey<'a>, HashSet<i64>>,
        motif_mask: [bool; NUM_MOTIF2],
    ) -> Option<Self> {
        let mut keys: Vec<_> = spans_by_ss.keys().copied().collect();
        keys.sort_unstable();
        let (mut scanned, mut span_bp) = (Vec::with_capacity(keys.len()), 0usize);
        for &(seqid, strand) in &keys {
            let (Some(spans), Some(view)) = (
                spans_by_ss.get(&(seqid, strand)),
                genome.view(seqid, strand),
            ) else {
                continue;
            };
            let n = view.seq.len() as i64;
            let parts: Vec<_> = spans
                .par_iter()
                .map(|&(s0, s1)| {
                    let (lo, hi) = (
                        (s0 - 1).max(0) as usize,
                        (s1 - 1).min(n - 1).max(0) as usize,
                    );
                    let mut pv = Vec::new();
                    for p in lo..hi {
                        if let Some(m) = Motif2::from_codes(view.seq[p], view.seq[p + 1])
                            && motif_mask[m.index()]
                        {
                            pv.push((p + 1) as i64);
                        }
                    }
                    (pv, hi.saturating_sub(lo))
                })
                .collect();
            let cap: usize = parts.iter().map(|x| x.0.len()).sum();
            span_bp += parts.iter().map(|x| x.1).sum::<usize>();
            if cap > 0 {
                let mut pos_v = Vec::with_capacity(cap);
                for (pv, _) in parts {
                    pos_v.extend(pv);
                }
                scanned.push((seqid, strand, view, pos_v));
            }
        }
        let total_n: usize = scanned.iter().map(|s| s.3.len()).sum();
        if total_n < 4 || span_bp == 0 {
            return None;
        }
        let (mut segs, mut y, mut mc, mut off, mut n_pos) = (
            Vec::with_capacity(scanned.len()),
            Vec::with_capacity(total_n),
            [(0usize, 0usize); NUM_MOTIF2],
            0usize,
            0usize,
        );
        for (seqid, strand, view, pos_v) in &scanned {
            segs.push((view.haar, pos_v.as_slice(), off));
            off += pos_v.len();
            let pset = pos_sites.get(&(*seqid, *strand));
            for &p in pos_v {
                let is_p = pset.is_some_and(|s| s.contains(&p));
                n_pos += usize::from(is_p);
                let mi = Motif2::at(view.seq, p).unwrap().index();
                if is_p {
                    mc[mi].0 += 1;
                } else {
                    mc[mi].1 += 1;
                }
                y.push(is_p);
            }
        }
        let n_neg = total_n - n_pos;
        if n_pos < 2 || n_neg < 2 {
            return None;
        }
        let model = fit_mlp(&SiteFeatures(&segs, total_n), &y, 1e-5, 15, 42)?;
        let prior_logit = (n_pos as f64 / n_neg as f64).ln();
        let motif_offset = std::array::from_fn(|i| {
            if motif_mask[i] && mc[i].0 > 0 && mc[i].1 > 0 {
                (mc[i].0 as f64 / mc[i].1 as f64).ln() - prior_logit
            } else {
                0.0
            }
        });
        Some(Self {
            model,
            prior_logit,
            motif_offset,
            log_density: (total_n as f64 / span_bp as f64).ln(),
            motif_mask,
        })
    }

    #[inline]
    fn llr(&self, feat: &[f64; SITE_FEAT_DIM], motif: Motif2) -> f64 {
        self.model.score(feat) + self.motif_offset[motif.index()] - self.prior_logit
    }
}

#[derive(Clone)]
struct LogKde {
    u_lo: f64,
    u_hi: f64,
    du: f64,
    h: f64,
    log_f: Vec<f64>,
}

impl LogKde {
    fn fit(lengths: &[i64], min_support: i64) -> Option<Self> {
        let mut us: Vec<f64> = lengths
            .iter()
            .filter(|&&l| l >= min_support)
            .map(|&l| (l as f64).ln())
            .collect();
        let n = us.len();
        if n == 0 {
            return None;
        }
        us.sort_unstable_by(f64::total_cmp);
        let mean = us.iter().sum::<f64>() / n as f64;
        let sd = (us.iter().map(|&u| (u - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
        let iqr = (us[(3 * n) / 4] - us[n / 4]) / NORMAL_IQR_TO_SD;
        let sigma = if iqr > 0.0 && sd > 0.0 {
            sd.min(iqr)
        } else {
            sd.max(iqr)
        };
        let h = 0.9 * (if sigma > 0.0 { sigma } else { 1.0 }) * (n as f64).powf(-0.2);
        let (u_lo, u_hi, du) = (us[0], us[n - 1], h * 0.25);
        let m = if u_hi > u_lo {
            ((u_hi - u_lo) / du).ceil() as usize + 1
        } else {
            1
        };
        let mut w = vec![0.0f64; m];
        if m == 1 {
            w[0] = n as f64;
        } else {
            for &u in &us {
                let pos = ((u - u_lo) / du).clamp(0.0, (m - 1) as f64);
                let idx = (pos as usize).min(m - 2);
                let frac = pos - idx as f64;
                w[idx] += 1.0 - frac;
                w[idx + 1] += frac;
            }
        }
        let nz: Vec<(f64, f64)> = w
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v > 0.0)
            .map(|(i, &v)| (i as f64, v.ln()))
            .collect();
        let (inv_h, log_norm) = (
            1.0 / h,
            -(n as f64).ln() - h.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln(),
        );
        let log_f = (0..m)
            .map(|gi| {
                let g = gi as f64;
                let max_z = nz
                    .iter()
                    .map(|&(b, lw)| lw - 0.5 * ((g - b) * du * inv_h).powi(2))
                    .fold(f64::NEG_INFINITY, f64::max);
                let acc: f64 = nz
                    .iter()
                    .map(|&(b, lw)| (lw - 0.5 * ((g - b) * du * inv_h).powi(2) - max_z).exp())
                    .sum();
                log_norm + max_z + acc.ln()
            })
            .collect();
        Some(Self {
            u_lo,
            u_hi,
            du,
            h,
            log_f,
        })
    }

    #[inline]
    fn log_prob(&self, len: i64) -> f64 {
        if len < 1 {
            return f64::NEG_INFINITY;
        }
        let (u, last) = ((len as f64).ln(), self.log_f.len() - 1);
        let lf = if last == 0 || u <= self.u_lo {
            self.log_f[0] - 0.5 * ((u - self.u_lo) / self.h).powi(2)
        } else if u >= self.u_hi {
            self.log_f[last] - 0.5 * ((u - self.u_hi) / self.h).powi(2)
        } else {
            let pos = (u - self.u_lo) / self.du;
            let idx = (pos as usize).min(last - 1);
            let t = pos - idx as f64;
            self.log_f[idx] * (1.0 - t) + self.log_f[idx + 1] * t
        };
        lf - u
    }
}

struct StructureModel {
    intron: LogKde,
    exon_int: LogKde,
    exon_init: LogKde,
    exon_term: LogKde,
    exon_single: LogKde,
    log_p_multi: f64,
    log_p_single: f64,
    log_q_cont: f64,
    log_1m_q_cont: f64,
}

impl StructureModel {
    fn fit(oriented: &[OrientedTx<'_>]) -> Option<Self> {
        let (mut int_l, mut ex_int, mut ex_init, mut ex_term, mut ex_s, mut ex_all) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let (mut n_multi, mut n_single, mut n_introns) = (0usize, 0usize, 0usize);
        for tr in oriented {
            if tr.introns.is_empty() {
                let l = tr.span.1 - tr.span.0 + 1;
                if l >= 1 {
                    n_single += 1;
                    ex_s.push(l);
                    ex_all.push(l);
                }
                continue;
            }
            n_multi += 1;
            n_introns += tr.introns.len();
            for (l, dst) in [
                (tr.introns[0].0 - tr.span.0, &mut ex_init),
                (tr.span.1 - tr.introns.last().unwrap().1, &mut ex_term),
            ] {
                if l >= 1 {
                    dst.push(l);
                    ex_all.push(l);
                }
            }
            int_l.extend(
                tr.introns
                    .iter()
                    .map(|&(a, b)| b - a + 1)
                    .filter(|&l| l >= 4),
            );
            for w in tr.introns.windows(2) {
                let l = w[1].0 - w[0].1 - 1;
                if l >= 1 {
                    ex_int.push(l);
                    ex_all.push(l);
                }
            }
        }
        if n_multi == 0 || n_introns == 0 {
            return None;
        }
        let intron = LogKde::fit(&int_l, 4)?;
        let ex_fb = LogKde::fit(&ex_all, 1)?;
        let p_multi = (n_multi as f64 + 0.5) / ((n_multi + n_single) as f64 + 1.0);
        let q_cont = ((n_introns - n_multi) as f64 + 0.5) / (n_introns as f64 + 1.0);
        Some(Self {
            intron,
            exon_int: LogKde::fit(&ex_int, 1).unwrap_or_else(|| ex_fb.clone()),
            exon_init: LogKde::fit(&ex_init, 1).unwrap_or_else(|| ex_fb.clone()),
            exon_term: LogKde::fit(&ex_term, 1).unwrap_or_else(|| ex_fb.clone()),
            exon_single: LogKde::fit(&ex_s, 1).unwrap_or(ex_fb),
            log_p_multi: p_multi.ln(),
            log_p_single: (1.0 - p_multi).ln(),
            log_q_cont: q_cont.ln(),
            log_1m_q_cont: (1.0 - q_cont).ln(),
        })
    }
}

fn cmp_tx_pref(a: &Transcript, b: &Transcript) -> std::cmp::Ordering {
    let elen = |t: &Transcript| {
        t.span.1 - t.span.0 + 1 - t.introns.iter().map(|&(x, y)| y - x + 1).sum::<i64>()
    };
    elen(a).cmp(&elen(b)).then_with(|| b.tid.cmp(&a.tid))
}

fn group_loci(transcripts: &[Transcript]) -> Vec<Vec<usize>> {
    let mut by_ss: BTreeMap<SsKey<'_>, Vec<LocusEntry>> = BTreeMap::new();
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

fn orient_tx<'a>(tr: &'a Transcript, genome: &IndexedGenome<'_>) -> Option<OrientedTx<'a>> {
    let st = tr.strand_enum()?;
    tr.orient(genome.view(&tr.seqid, st)?.seq.len() as i64)
}

pub struct SpliceModel {
    donor: SiteClassifier,
    acceptor: SiteClassifier,
    motifs: MotifPairModel,
    structure: StructureModel,
}

impl SpliceModel {
    pub fn fit(train_txs: &[Transcript], genome: &IndexedGenome<'_>) -> Option<Self> {
        let all: Vec<_> = train_txs
            .par_iter()
            .filter_map(|t| orient_tx(t, genome))
            .collect();
        let reps: Vec<_> = group_loci(train_txs)
            .into_par_iter()
            .filter_map(|g| {
                let rep = g
                    .into_iter()
                    .map(|i| &train_txs[i])
                    .max_by(|a, b| cmp_tx_pref(a, b))?;
                orient_tx(rep, genome)
            })
            .collect();
        if all.is_empty() || reps.is_empty() {
            return None;
        }
        let motifs = MotifPairModel::fit(&all, genome)?;
        let structure = StructureModel::fit(&reps)?;
        let mut raw_spans: HashMap<SsKey<'_>, Vec<Span>> = HashMap::new();
        let mut donor_pos: HashMap<SsKey<'_>, HashSet<i64>> = HashMap::new();
        let mut acc_pos: HashMap<SsKey<'_>, HashSet<i64>> = HashMap::new();
        for tr in &all {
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
        let merged: HashMap<_, _> = raw_spans.into_iter().map(|(k, v)| (k, merge(&v))).collect();
        Some(Self {
            donor: SiteClassifier::fit(genome, &merged, &donor_pos, motifs.donor_mask)?,
            acceptor: SiteClassifier::fit(genome, &merged, &acc_pos, motifs.acc_mask)?,
            motifs,
            structure,
        })
    }

    pub fn predict_introns(&self, view: StrandView<'_>, (tx_lo, tx_hi): Span) -> Vec<Span> {
        if tx_hi - tx_lo + 1 < 6 {
            return Vec::new();
        }
        let (mut donors, mut accs, mut feat) = (Vec::new(), Vec::new(), [0.0; SITE_FEAT_DIM]);
        for p in (tx_lo + 1)..=(tx_hi - 2) {
            let Some(m) = Motif2::at(view.seq, p) else {
                continue;
            };
            let is_d = p <= tx_hi - 4 && self.donor.motif_mask[m.index()];
            let is_a = p >= tx_lo + 3 && self.acceptor.motif_mask[m.index()];
            if !is_d && !is_a {
                continue;
            }
            view.haar.eval_site_features(p, &mut feat);
            if is_d {
                let llr = self.donor.llr(&feat, m);
                if llr > 0.0 {
                    donors.push((p, m, llr - self.donor.log_density));
                }
            }
            if is_a {
                let llr = self.acceptor.llr(&feat, m);
                if llr > 0.0 {
                    accs.push((p, m, llr - self.acceptor.log_density));
                }
            }
        }
        if donors.is_empty() || accs.is_empty() {
            return Vec::new();
        }

        let st = &self.structure;
        let init_c = st.log_p_multi + st.log_1m_q_cont;
        let (mut don_sc, mut don_prev) = (
            vec![f64::NEG_INFINITY; donors.len()],
            vec![usize::MAX; donors.len()],
        );
        let (mut acc_sc, mut acc_prev) = (
            vec![f64::NEG_INFINITY; accs.len()],
            vec![usize::MAX; accs.len()],
        );
        let mut di = 0usize;
        for (j, &(a_pos, a_m, a_emit)) in accs.iter().enumerate() {
            while di < donors.len() && donors[di].0 + 2 <= a_pos {
                let d_pos = donors[di].0;
                let mut best = (init_c + st.exon_init.log_prob(d_pos - tx_lo), usize::MAX);
                for (aj, &prev) in acc_sc[..j].iter().enumerate() {
                    let ex_len = d_pos - accs[aj].0 - 2;
                    if ex_len < 1 {
                        break;
                    }
                    if prev > f64::NEG_INFINITY {
                        let sc = prev + st.log_q_cont + st.exon_int.log_prob(ex_len);
                        if sc > best.0 {
                            best = (sc, aj);
                        }
                    }
                }
                (don_sc[di], don_prev[di]) = best;
                di += 1;
            }
            let mut best = (f64::NEG_INFINITY, usize::MAX);
            for (i, &(d_pos, d_m, d_emit)) in donors[..di].iter().enumerate() {
                if self.motifs.contains(d_m, a_m) && don_sc[i] > f64::NEG_INFINITY {
                    let sc = don_sc[i] + d_emit + a_emit + st.intron.log_prob(a_pos - d_pos + 2);
                    if sc > best.0 {
                        best = (sc, i);
                    }
                }
            }
            (acc_sc[j], acc_prev[j]) = best;
        }
        let mut best_end = (
            st.log_p_single + st.exon_single.log_prob(tx_hi - tx_lo + 1),
            usize::MAX,
        );
        for (j, &sc) in acc_sc.iter().enumerate() {
            if sc > f64::NEG_INFINITY {
                let total = sc + st.exon_term.log_prob(tx_hi - accs[j].0 - 1);
                if total > best_end.0 {
                    best_end = (total, j);
                }
            }
        }
        let (mut introns, mut cur_j) = (Vec::new(), best_end.1);
        while cur_j != usize::MAX {
            let cur_i = acc_prev[cur_j];
            introns.push((donors[cur_i].0, accs[cur_j].0 + 1));
            cur_j = don_prev[cur_i];
        }
        introns.reverse();
        introns
    }
}

pub fn predict_transcripts<F: Fn(StrandView<'_>, Span) -> Vec<Span> + Sync>(
    predict: F,
    transcripts: &[Transcript],
    genome: &IndexedGenome<'_>,
) -> Vec<Transcript> {
    let mut order: Vec<usize> = (0..transcripts.len()).collect();
    order.sort_unstable_by_key(|&i| -(transcripts[i].span.1 - transcripts[i].span.0));
    let computed: Vec<_> = order
        .into_par_iter()
        .map(|idx| {
            let tr = &transcripts[idx];
            let pred = tr.strand_enum().and_then(|st| {
                let view = genome.view(&tr.seqid, st)?;
                let tx_len = view.seq.len() as i64;
                let tx_span = orient_interval(tr.span.0, tr.span.1, st, tx_len);
                let mut introns: Vec<_> = predict(view, tx_span)
                    .into_iter()
                    .map(|(a, b)| orient_interval(a, b, st, tx_len))
                    .collect();
                introns.sort_unstable();
                Some(Transcript {
                    introns,
                    ..tr.clone()
                })
            });
            (idx, pred)
        })
        .collect();
    let mut slots = vec![None; transcripts.len()];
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
        .map(|l| {
            l.into_iter()
                .max_by(|a, b| cmp_tx_pref(a, b))
                .unwrap()
                .clone()
        })
        .collect()
}

pub fn assign_locus_folds(transcripts: &[Transcript], n_folds: usize) -> Vec<usize> {
    let k = n_folds.max(1);
    let mut folds = vec![0usize; transcripts.len()];
    for (locus_idx, group) in group_loci(transcripts).into_iter().enumerate() {
        for idx in group {
            folds[idx] = locus_idx % k;
        }
    }
    folds
}

pub fn predict_self(transcripts: &[Transcript], tx_seqs: &TxSeqs<'_>) -> Vec<Transcript> {
    let genome = IndexedGenome::build(transcripts, tx_seqs);
    match SpliceModel::fit(transcripts, &genome) {
        Some(m) => predict_transcripts(|v, s| m.predict_introns(v, s), transcripts, &genome),
        None => predict_transcripts(|_, _| Vec::new(), transcripts, &genome),
    }
}

pub fn run_study(transcripts: &[Transcript], tx_seqs: &TxSeqs<'_>) -> EvalReport {
    let canon = select_canonical_transcripts(transcripts);
    let genome = IndexedGenome::build(&canon, tx_seqs);
    let folds = assign_locus_folds(&canon, STUDY_FOLDS);
    let mut preds = Vec::with_capacity(canon.len());
    for f in 0..STUDY_FOLDS {
        let train: Vec<_> = canon
            .iter()
            .zip(&folds)
            .filter(|&(_, &fl)| fl != f)
            .map(|(t, _)| t.clone())
            .collect();
        let test: Vec<_> = canon
            .iter()
            .zip(&folds)
            .filter(|&(_, &fl)| fl == f)
            .map(|(t, _)| t.clone())
            .collect();
        if let Some(m) = SpliceModel::fit(&train, &genome) {
            preds.extend(predict_transcripts(
                |v, s| m.predict_introns(v, s),
                &test,
                &genome,
            ));
        }
    }
    evaluate_splicing(&canon, &preds)
}
