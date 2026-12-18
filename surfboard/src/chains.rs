use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use crate::gff3::{Span, Transcript, merge};
use crate::haar::{HaarIndex, PAIRING_HAAR_HALF_WIDTH};
use crate::logreg::{LinearModel, fit_dense_logreg};
use crate::seq::{TxSeqs, is_stop_codon, to_genomic_interval, to_tx_interval};
use crate::sites::{CandidateSite, Role, ValidPairs};

pub const MAX_AS_ISOFORMS: usize = 12;
const N_ORF: usize = 6;

pub fn valid_orf(tx_spans: &[Span], tx: &[u8]) -> bool {
    let total_len: usize = tx_spans
        .iter()
        .filter(|&&(a, b)| a >= 1 && b >= a)
        .map(|&(a, b)| (b as usize).min(tx.len()).saturating_sub((a - 1) as usize))
        .sum();
    if total_len < 6 || !total_len.is_multiple_of(3) {
        return false;
    }
    let (limit, mut codon, mut k, mut emitted) = (total_len - 3, [0u8; 3], 0usize, 0usize);
    for &(a, b) in tx_spans {
        if a < 1 || b < a {
            continue;
        }
        for &base in tx
            .get((a - 1) as usize..(b as usize).min(tx.len()))
            .unwrap_or(&[])
        {
            codon[k] = base;
            k += 1;
            emitted += 1;
            if k == 3 {
                if is_stop_codon(codon[0], codon[1], codon[2]) {
                    return false;
                }
                k = 0;
                if emitted >= limit {
                    return true;
                }
            }
        }
    }
    true
}

#[inline]
fn step_orf_base(state: u8, b: u8, allow_stop: bool) -> Option<u8> {
    match state {
        0 => Some(if b == 3 { 2 } else { 1 }),
        1 => Some(3),
        2 => Some(if b == 0 {
            4
        } else if b == 2 {
            5
        } else {
            3
        }),
        3 => Some(0),
        4 if (b == 0 || b == 2) && !allow_stop => None,
        5 if b == 0 && !allow_stop => None,
        4 | 5 => Some(0),
        _ => None,
    }
}

#[inline]
fn step_span(mut st: u8, (a, b): Span, is_term: bool, tx: &[u8]) -> Option<u8> {
    if a < 1 || b < a || b as usize > tx.len() {
        return None;
    }
    for pos in a..=b {
        st = step_orf_base(st, tx[(pos - 1) as usize], is_term && pos == b)?;
    }
    Some(st)
}

#[inline]
fn advance_trans(trans: &mut [Option<u8>; N_ORF], b: u8, allow_stop: bool) -> bool {
    let mut alive = false;
    for st in trans {
        if let Some(cur) = *st {
            *st = step_orf_base(cur, b, allow_stop);
            alive |= st.is_some();
        }
    }
    alive
}

fn mean_inv_sd_12(rows: &[[f64; 12]]) -> ([f64; 12], [f64; 12]) {
    let inv_n = 1.0 / rows.len().max(1) as f64;
    let mut mu = [0.0; 12];
    for r in rows {
        for j in 0..12 {
            mu[j] += r[j] * inv_n;
        }
    }
    let mut var = [0.0; 12];
    for r in rows {
        for j in 0..12 {
            var[j] += (r[j] - mu[j]).powi(2);
        }
    }
    let inv_sd = std::array::from_fn(|j| {
        let sd = (var[j] * inv_n).sqrt();
        if sd == 0.0 { 1.0 } else { 1.0 / sd }
    });
    (mu, inv_sd)
}

#[inline]
fn zscore_12(raw: [f64; 12], mu: &[f64; 12], inv_sd: &[f64; 12]) -> [f64; 12] {
    std::array::from_fn(|j| (raw[j] - mu[j]) * inv_sd[j])
}

pub struct PairingModel {
    mu_d: [f64; 12],
    inv_sd_d: [f64; 12],
    mu_a: [f64; 12],
    inv_sd_a: [f64; 12],
    clf: LinearModel,
}

impl PairingModel {
    pub fn fit(
        transcripts: &[Transcript],
        indices: &HashMap<(&str, u8), HaarIndex>,
        tx_seqs: &TxSeqs<'_>,
    ) -> Option<Self> {
        let (mut seen, mut df, mut af, mut labels) =
            (HashSet::new(), Vec::new(), Vec::new(), Vec::new());
        for tr in transcripts {
            let strand = match tr.strand.as_str() {
                "+" if tr.cds.len() >= 3 => 0u8,
                "-" if tr.cds.len() >= 3 => 1u8,
                _ => continue,
            };
            let Some(idx) = indices.get(&(tr.seqid.as_str(), strand)) else {
                continue;
            };
            let tx = tx_seqs.get(&tr.seqid, strand);
            let mut spans: Vec<Span> = tr
                .cds
                .iter()
                .map(|&(a, b)| to_tx_interval(a, b - a + 1, strand, tx.len() as i64))
                .collect();
            spans.sort_unstable();
            for w in spans.windows(3) {
                let (dp, ap, an) = (w[0].1 + 1, w[1].0 - 2, w[2].0 - 2);
                for (a, lab) in [(ap, true), (an, false)] {
                    if a > dp + 1 && seen.insert((tr.seqid.as_str(), strand, dp, a, lab)) {
                        df.push(idx.eval_12(tx, dp, PAIRING_HAAR_HALF_WIDTH));
                        af.push(idx.eval_12(tx, a, PAIRING_HAAR_HALF_WIDTH));
                        labels.push(lab);
                    }
                }
            }
        }
        let n_pos = labels.iter().filter(|&&v| v).count();
        if n_pos < 4 || labels.len() - n_pos < 4 {
            return None;
        }
        let ((mu_d, inv_sd_d), (mu_a, inv_sd_a)) = (mean_inv_sd_12(&df), mean_inv_sd_12(&af));
        let mut x = vec![0.0; labels.len() * 24];
        for i in 0..labels.len() {
            let (ds, as_) = (
                zscore_12(df[i], &mu_d, &inv_sd_d),
                zscore_12(af[i], &mu_a, &inv_sd_a),
            );
            for j in 0..12 {
                x[i * 24 + j] = ds[j] * as_[j];
                x[i * 24 + 12 + j] = (ds[j] - as_[j]).abs();
            }
        }
        Some(Self {
            mu_d,
            inv_sd_d,
            mu_a,
            inv_sd_a,
            clf: fit_dense_logreg(&x, &labels, labels.len(), 24, 20.0)?,
        })
    }

    #[inline]
    fn score_z(&self, ds: &[f64; 12], as_: &[f64; 12]) -> f64 {
        let w = &self.clf.w_eff;
        (0..12).fold(self.clf.b_eff, |acc, j| {
            acc + w[j] * (ds[j] * as_[j]) + w[12 + j] * (ds[j] - as_[j]).abs()
        })
    }

    #[inline]
    pub fn score_pair(&self, idx: &HaarIndex, tx: &[u8], d_pos: i64, a_pos: i64) -> f64 {
        let ds = zscore_12(
            idx.eval_12(tx, d_pos, PAIRING_HAAR_HALF_WIDTH),
            &self.mu_d,
            &self.inv_sd_d,
        );
        let as_ = zscore_12(
            idx.eval_12(tx, a_pos, PAIRING_HAAR_HALF_WIDTH),
            &self.mu_a,
            &self.inv_sd_a,
        );
        self.score_z(&ds, &as_)
    }
}

#[derive(Clone, Copy)]
struct SiteRef {
    pos: i64,
    motif: [u8; 2],
    score: f64,
    post: f64,
    is_seed: bool,
    z12: [f64; 12],
}

fn mk_site_ref(
    s: &CandidateSite,
    is_d: bool,
    tx: &[u8],
    idx: Option<&HaarIndex>,
    pm: Option<&PairingModel>,
) -> SiteRef {
    SiteRef {
        pos: s.tx_start,
        motif: s.motif,
        score: s.score,
        post: s.post,
        is_seed: s.is_seed,
        z12: match (pm, idx) {
            (Some(p), Some(wi)) => {
                let raw = wi.eval_12(tx, s.tx_start, PAIRING_HAAR_HALF_WIDTH);
                if is_d {
                    zscore_12(raw, &p.mu_d, &p.inv_sd_d)
                } else {
                    zscore_12(raw, &p.mu_a, &p.inv_sd_a)
                }
            }
            _ => [0.0; 12],
        },
    }
}

fn build_exon_edges(
    uz: usize,
    u_start: i64,
    ends: &[(usize, i64, Option<SiteRef>)],
    tx: &[u8],
) -> Vec<(usize, Span, [Option<u8>; N_ORF])> {
    let tx_len = tx.len() as i64;
    if u_start < 1 || u_start > tx_len {
        return Vec::new();
    }
    let mut targets: Vec<(usize, i64, bool)> = ends
        .iter()
        .enumerate()
        .filter(|(_, (vz, e_end, _))| {
            *e_end >= u_start
                && *e_end <= tx_len
                && if uz.is_multiple_of(2) {
                    *vz >= uz && vz.is_multiple_of(2)
                } else {
                    *vz == uz
                }
        })
        .map(|(vi, (_, e_end, don))| (vi, *e_end, don.is_none()))
        .collect();
    targets.sort_unstable_by_key(|t| t.1);

    let (mut edges, mut pos, mut ti) = (Vec::new(), u_start, 0usize);
    let mut trans: [Option<u8>; N_ORF] = std::array::from_fn(|s| Some(s as u8));
    while ti < targets.len() {
        let tend = targets[ti].1;
        while pos < tend {
            if !advance_trans(&mut trans, tx[(pos - 1) as usize], false) {
                return edges;
            }
            pos += 1;
        }
        let b_end = tx[(tend - 1) as usize];
        while ti < targets.len() && targets[ti].1 == tend {
            let (vi, _, is_term) = targets[ti];
            let mut et = trans;
            if advance_trans(&mut et, b_end, is_term) {
                edges.push((vi, (u_start, tend), et));
            }
            ti += 1;
        }
        if ti < targets.len() && !advance_trans(&mut trans, b_end, false) {
            return edges;
        }
        pos += 1;
    }
    edges
}

#[allow(clippy::too_many_arguments)]
fn solve_top(
    spans: &[Span],
    d_sites: &[&CandidateSite],
    a_sites: &[&CandidateSite],
    valid_pairs: &ValidPairs,
    tx: &[u8],
    idx: Option<&HaarIndex>,
    pm: Option<&PairingModel>,
) -> Option<(f64, Vec<Span>)> {
    let m = spans.len();
    let mut starts: Vec<(usize, i64, Option<SiteRef>)> = vec![(0, spans[0].0, None)];
    let mut ends: Vec<(usize, i64, Option<SiteRef>)> = Vec::new();
    for k in 0..(m - 1) {
        let ((ak, bk), (ak1, bk1)) = (spans[k], spans[k + 1]);
        for &d in &d_sites[d_sites.partition_point(|s| s.tx_start - 1 < ak)
            ..d_sites.partition_point(|s| s.tx_start - 1 <= ak1 - 3)]
        {
            ends.push((
                2 * k,
                d.tx_start - 1,
                Some(mk_site_ref(d, true, tx, idx, pm)),
            ));
        }
        if ak1 - bk > 6 {
            let ca = &a_sites[a_sites.partition_point(|s| s.tx_start + 2 < bk + 3)
                ..a_sites.partition_point(|s| s.tx_start + 2 <= ak1 - 3)];
            let cd = &d_sites[d_sites.partition_point(|s| s.tx_start - 1 < bk + 3)
                ..d_sites.partition_point(|s| s.tx_start - 1 <= ak1 - 3)];
            if !ca.is_empty() && !cd.is_empty() {
                for &a in ca {
                    starts.push((
                        2 * k + 1,
                        a.tx_start + 2,
                        Some(mk_site_ref(a, false, tx, idx, pm)),
                    ));
                }
                for &d in cd {
                    ends.push((
                        2 * k + 1,
                        d.tx_start - 1,
                        Some(mk_site_ref(d, true, tx, idx, pm)),
                    ));
                }
            }
        }
        for &a in &a_sites[a_sites.partition_point(|s| s.tx_start + 2 < bk + 3)
            ..a_sites.partition_point(|s| s.tx_start + 2 <= bk1)]
        {
            starts.push((
                2 * (k + 1),
                a.tx_start + 2,
                Some(mk_site_ref(a, false, tx, idx, pm)),
            ));
        }
    }
    let last_end = ends.len();
    ends.push((2 * (m - 1), spans[m - 1].1, None));

    enum Prev {
        Start,
        Intron(usize),
        Exon(usize, Span),
    }
    let mut arena = vec![Prev::Start];
    let mut s_dp: Vec<[Option<(f64, i64, usize)>; N_ORF]> = vec![[None; N_ORF]; starts.len()];
    let mut e_dp: Vec<[Option<(f64, i64, usize)>; N_ORF]> = vec![[None; N_ORF]; ends.len()];
    s_dp[0][0] = Some((0.0, 0, 0));

    for (ui, &(uz, us, acc_opt)) in starts.iter().enumerate() {
        if let Some(acc) = acc_opt {
            for (vi, &(vz, _, don_opt)) in ends.iter().enumerate() {
                if vz >= uz {
                    break;
                }
                let Some(don) = don_opt else { continue };
                if acc.pos <= don.pos + 1 || !valid_pairs.contains(&(don.motif, acc.motif)) {
                    continue;
                }
                let w = don.score + acc.score + pm.map_or(0.0, |p| p.score_z(&don.z12, &acc.z12));
                for st in 0..N_ORF {
                    let Some((psc, pbp, pe)) = e_dp[vi][st] else {
                        continue;
                    };
                    let sc = psc + w;
                    if s_dp[ui][st].is_none_or(|(cur, _, _)| sc > cur) {
                        let id = arena.len();
                        arena.push(Prev::Intron(pe));
                        s_dp[ui][st] = Some((sc, pbp, id));
                    }
                }
            }
        }
        for (vi, span, trans) in build_exon_edges(uz, us, &ends, tx) {
            let slen = span.1 - span.0 + 1;
            for (in_s, out_opt) in trans.iter().enumerate() {
                let Some(os) = *out_opt else { continue };
                let out_s = os as usize;
                let Some((psc, pbp, pe)) = s_dp[ui][in_s] else {
                    continue;
                };
                if vi == last_end && out_s == 0 && pbp + slen < 6 {
                    continue;
                }
                if e_dp[vi][out_s].is_none_or(|(cur, _, _)| psc > cur) {
                    let id = arena.len();
                    arena.push(Prev::Exon(pe, span));
                    e_dp[vi][out_s] = Some((psc, pbp + slen, id));
                }
            }
        }
    }

    let (best_sc, bp, mut cur) = e_dp[last_end][0]?;
    if bp < 6 {
        return None;
    }
    let mut out = Vec::new();
    loop {
        match arena[cur] {
            Prev::Start => break,
            Prev::Intron(pe) => cur = pe,
            Prev::Exon(pe, sp) => {
                out.push(sp);
                cur = pe;
            }
        }
    }
    out.reverse();
    Some((best_sc, out))
}

#[inline]
fn site_ok(s: &SiteRef, changed: bool, min_score: f64) -> bool {
    if changed {
        s.post > min_score || (min_score <= 0.0 && s.is_seed && s.score > 0.0)
    } else {
        s.post > min_score || (min_score <= 0.0 && s.score > 0.0)
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_as(
    base: &[Span],
    seed_spans: &[Span],
    top_spans: &[Span],
    d_sites: &[&CandidateSite],
    a_sites: &[&CandidateSite],
    valid_pairs: &ValidPairs,
    tx: &[u8],
    idx: Option<&HaarIndex>,
    pm: Option<&PairingModel>,
    min_score: f64,
) -> Vec<Vec<Span>> {
    let m = base.len();
    if m < 2 {
        return Vec::new();
    }
    let has_pm = pm.is_some();
    let delta_floor = if has_pm {
        -3.0 + 2.0 * min_score.min(0.0)
    } else {
        f64::NEG_INFINITY
    };
    let find_site = |list: &[&CandidateSite], pos: i64, is_d: bool| -> Option<SiteRef> {
        list.binary_search_by_key(&pos, |s| s.tx_start)
            .ok()
            .map(|i| mk_site_ref(list[i], is_d, tx, idx, pm))
    };

    let mut bd = Vec::with_capacity(m - 1);
    let mut ba = Vec::with_capacity(m - 1);
    let mut bps = Vec::with_capacity(m - 1);
    let mut bw = Vec::with_capacity(m - 1);
    for w in base.windows(2) {
        let (Some(d), Some(a)) = (
            find_site(d_sites, w[0].1 + 1, true),
            find_site(a_sites, w[1].0 - 2, false),
        ) else {
            return Vec::new();
        };
        let ps = pm.map_or(0.0, |p| p.score_z(&d.z12, &a.z12));
        bw.push(d.post + a.post + 2.0 * ps);
        bd.push(d);
        ba.push(a);
        bps.push(ps);
    }

    let base_bp: i64 = base.iter().map(|s| s.1 - s.0 + 1).sum();
    let mut pre_st = vec![None; m + 1];
    pre_st[0] = Some(0);
    for k in 0..m {
        if let Some(st) = pre_st[k] {
            pre_st[k + 1] = step_span(st, base[k], k + 1 == m, tx);
        }
    }
    if pre_st[m] != Some(0) || base_bp < 6 {
        return Vec::new();
    }
    let mut suf_ok = vec![[false; N_ORF]; m];
    suf_ok[m - 1][0] = true;
    for j in (0..m - 1).rev() {
        for s in 0..N_ORF {
            suf_ok[j][s] = step_span(s as u8, base[j + 1], j + 1 == m - 1, tx)
                .is_some_and(|sn| suf_ok[j + 1][sn as usize]);
        }
    }

    let mut alts: Vec<(f64, Vec<Span>)> = Vec::new();
    if seed_spans != top_spans
        && valid_orf(seed_spans, tx)
        && seed_spans.windows(2).all(|w| {
            find_site(d_sites, w[0].1 + 1, true).is_some_and(|d| site_ok(&d, false, min_score))
                && find_site(a_sites, w[1].0 - 2, false)
                    .is_some_and(|a| site_ok(&a, false, min_score))
        })
    {
        alts.push((0.0, seed_spans.to_vec()));
    }

    for k in 0..(m - 1) {
        let ((a1, b1), (a2, b2)) = (base[k], base[k + 1]);
        let Some(s0) = pre_st[k] else { continue };
        let old_two_bp = (b1 - a1 + 1) + (b2 - a2 + 1);

        if bd[k].post <= -min_score
            && ba[k].post <= -min_score
            && (!has_pm || bps[k] <= -min_score)
            && base_bp - old_two_bp + (b2 - a1 + 1) >= 6
            && step_span(s0, (a1, b2), k + 1 == m - 1, tx)
                .is_some_and(|sn| suf_ok[k + 1][sn as usize])
        {
            let mut sp = Vec::with_capacity(m - 1);
            sp.extend_from_slice(&base[..k]);
            sp.push((a1, b2));
            sp.extend_from_slice(&base[k + 2..]);
            alts.push((-bw[k], sp));
        }

        let d_slice = &d_sites[d_sites.partition_point(|s| s.tx_start - 1 < a1)
            ..d_sites.partition_point(|s| s.tx_start - 1 <= b2 - 3)];
        let a_slice = &a_sites[a_sites.partition_point(|s| s.tx_start + 2 < a1 + 3)
            ..a_sites.partition_point(|s| s.tx_start + 2 <= b2)];

        let d_cands: Vec<(SiteRef, u8)> = d_slice
            .iter()
            .filter_map(|&ds| {
                let r = mk_site_ref(ds, true, tx, idx, pm);
                site_ok(&r, r.pos != bd[k].pos, min_score)
                    .then(|| step_span(s0, (a1, r.pos - 1), false, tx).map(|st| (r, st)))
                    .flatten()
            })
            .collect();

        let a_cands: Vec<(SiteRef, [bool; N_ORF])> = a_slice
            .iter()
            .filter_map(|&as_| {
                let r = mk_site_ref(as_, false, tx, idx, pm);
                if !site_ok(&r, r.pos != ba[k].pos, min_score) {
                    return None;
                }
                let ok: [bool; N_ORF] = std::array::from_fn(|st| {
                    step_span(st as u8, (r.pos + 2, b2), k + 1 == m - 1, tx)
                        .is_some_and(|sn| suf_ok[k + 1][sn as usize])
                });
                ok.iter().any(|&v| v).then_some((r, ok))
            })
            .collect();

        for &(d, ds_orf) in &d_cands {
            let nb1 = d.pos - 1;
            for &(a, ref a_ok) in &a_cands {
                let na2 = a.pos + 2;
                if (d.pos, a.pos) == (bd[k].pos, ba[k].pos)
                    || a.pos <= d.pos + 1
                    || !a_ok[ds_orf as usize]
                    || !valid_pairs.contains(&(d.motif, a.motif))
                    || base_bp - old_two_bp + (nb1 - a1 + 1) + (b2 - na2 + 1) < 6
                {
                    continue;
                }
                let ps = pm.map_or(0.0, |p| p.score_z(&d.z12, &a.z12));
                let delta = (d.post + a.post + 2.0 * ps) - bw[k];
                if delta >= delta_floor {
                    let mut sp = base.to_vec();
                    sp[k] = (a1, nb1);
                    sp[k + 1] = (na2, b2);
                    alts.push((delta, sp));
                }
            }
        }

        let push_cass = |alts: &mut Vec<(f64, Vec<Span>)>,
                         lo: i64,
                         hi: i64,
                         dl: SiteRef,
                         ar: SiteRef,
                         sk: u8,
                         r_idx: usize,
                         b_cost: f64,
                         drop_bp: i64| {
            if hi < lo {
                return;
            }
            let ca: Vec<SiteRef> = a_sites[a_sites.partition_point(|s| s.tx_start + 2 < lo)
                ..a_sites.partition_point(|s| s.tx_start + 2 <= hi)]
                .iter()
                .map(|&s| mk_site_ref(s, false, tx, idx, pm))
                .filter(|r| r.post > min_score && valid_pairs.contains(&(dl.motif, r.motif)))
                .collect();
            let cd: Vec<SiteRef> = d_sites[d_sites.partition_point(|s| s.tx_start - 1 < lo)
                ..d_sites.partition_point(|s| s.tx_start - 1 <= hi)]
                .iter()
                .map(|&s| mk_site_ref(s, true, tx, idx, pm))
                .filter(|r| r.post > min_score && valid_pairs.contains(&(r.motif, ar.motif)))
                .collect();
            for &ai in &ca {
                let na = ai.pos + 2;
                for &di in &cd {
                    let nb = di.pos - 1;
                    if nb < na
                        || di.pos <= ai.pos + 2
                        || base_bp - drop_bp + (nb - na + 1) < 6
                        || !step_span(sk, (na, nb), false, tx)
                            .is_some_and(|sc| suf_ok[r_idx][sc as usize])
                    {
                        continue;
                    }
                    let ps1 = pm.map_or(0.0, |p| p.score_z(&dl.z12, &ai.z12));
                    let ps2 = pm.map_or(0.0, |p| p.score_z(&di.z12, &ar.z12));
                    let delta =
                        (dl.post + ai.post + 2.0 * ps1) + (di.post + ar.post + 2.0 * ps2) - b_cost;
                    if delta >= delta_floor {
                        let mut sp = Vec::with_capacity(m + 1);
                        sp.extend_from_slice(&base[..=k]);
                        sp.push((na, nb));
                        sp.extend_from_slice(&base[r_idx + 1..]);
                        alts.push((delta, sp));
                    }
                }
            }
        };

        if a2 - b1 > 6
            && site_ok(&bd[k], false, min_score)
            && site_ok(&ba[k], false, min_score)
            && let Some(sk) = pre_st[k + 1]
        {
            push_cass(&mut alts, b1 + 3, a2 - 3, bd[k], ba[k], sk, k, bw[k], 0);
        }

        if k + 2 < m
            && site_ok(&bd[k], false, min_score)
            && site_ok(&ba[k + 1], false, min_score)
            && let Some(sk) = pre_st[k + 1]
        {
            let (a3, _) = base[k + 2];
            let drop_bp = b2 - a2 + 1;
            let weak_both = ba[k].post <= -min_score && bd[k + 1].post <= -min_score;
            let weak_asym = has_pm
                && ba[k].post.min(bd[k + 1].post) <= -min_score - 1.0
                && ba[k].post + bd[k + 1].post <= -2.0 * min_score - 0.5;
            if (weak_both || weak_asym)
                && ba[k + 1].pos > bd[k].pos + 1
                && valid_pairs.contains(&(bd[k].motif, ba[k + 1].motif))
                && suf_ok[k + 1][sk as usize]
                && base_bp - drop_bp >= 6
            {
                let ps_sp = pm.map_or(0.0, |p| p.score_z(&bd[k].z12, &ba[k + 1].z12));
                let es_sc = (bd[k].post + ba[k + 1].post) - (ba[k].post + bd[k + 1].post)
                    + (ps_sp - 0.5 * (bps[k] + bps[k + 1]));
                if !has_pm || es_sc >= 3.0 + 2.0 * min_score {
                    let mut sp = Vec::with_capacity(m - 1);
                    sp.extend_from_slice(&base[..=k]);
                    sp.extend_from_slice(&base[k + 2..]);
                    alts.push((es_sc - 3.0, sp));
                }
            }

            if ba[k].post <= -min_score || bd[k + 1].post <= -min_score {
                for (lo, hi) in [(b1 + 3, a2 - 3), (b2 + 3, a3 - 3)] {
                    push_cass(
                        &mut alts,
                        lo,
                        hi,
                        bd[k],
                        ba[k + 1],
                        sk,
                        k + 1,
                        bw[k] + bw[k + 1],
                        drop_bp,
                    );
                }
            }
        }
    }

    alts.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut seen: HashSet<Vec<Span>> = HashSet::from([top_spans.to_vec()]);
    let mut out = Vec::new();
    for (_, sp) in alts {
        if seen.insert(sp.clone()) {
            out.push(sp);
            if out.len() >= MAX_AS_ISOFORMS {
                break;
            }
        }
    }
    out
}

fn to_transcript(
    tr: &Transcript,
    tx_spans: &[Span],
    strand: u8,
    len: i64,
    tid: String,
) -> Transcript {
    let mut cds: Vec<Span> = tx_spans
        .iter()
        .map(|&(a, b)| to_genomic_interval(a, b, strand, len))
        .collect();
    cds.sort_unstable();
    let mut ex = cds.clone();
    ex.extend_from_slice(&tr.utr5);
    ex.extend_from_slice(&tr.utr3);
    Transcript {
        seqid: tr.seqid.clone(),
        strand: tr.strand.clone(),
        gid: tr.gid.clone(),
        tid,
        exon: merge(&ex),
        cds,
        utr5: tr.utr5.clone(),
        utr3: tr.utr3.clone(),
        start_codon: Vec::new(),
        stop_codon: Vec::new(),
    }
}

pub fn resolve_transcripts(
    transcripts: &[Transcript],
    candidates: &[CandidateSite],
    valid_pairs: &ValidPairs,
    tx_seqs: &TxSeqs<'_>,
    predict_as: bool,
    as_min_score: f64,
) -> Vec<Transcript> {
    let (mut donors, mut accs): (HashMap<_, Vec<_>>, HashMap<_, Vec<_>>) =
        (HashMap::new(), HashMap::new());
    for s in candidates {
        match s.role {
            Role::Donor => donors
                .entry((s.seqid.as_str(), s.strand))
                .or_default()
                .push(s),
            Role::Acceptor => accs
                .entry((s.seqid.as_str(), s.strand))
                .or_default()
                .push(s),
        }
    }
    let ss_keys: Vec<(&str, u8)> = transcripts
        .iter()
        .filter_map(|tr| match tr.strand.as_str() {
            "+" if tr.cds.len() >= 2 => Some((tr.seqid.as_str(), 0u8)),
            "-" if tr.cds.len() >= 2 => Some((tr.seqid.as_str(), 1u8)),
            _ => None,
        })
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    let indices: HashMap<(&str, u8), HaarIndex> = ss_keys
        .into_par_iter()
        .map(|(id, st)| ((id, st), HaarIndex::new(tx_seqs.get(id, st))))
        .collect();

    let pm = PairingModel::fit(transcripts, &indices, tx_seqs);

    let groups: Vec<Vec<Transcript>> = transcripts
        .par_iter()
        .filter_map(|tr| {
            let strand = match tr.strand.as_str() {
                "+" if tr.cds.len() >= 2 => 0u8,
                "-" if tr.cds.len() >= 2 => 1u8,
                _ => return Some(vec![tr.clone()]),
            };
            let tx = tx_seqs.get(&tr.seqid, strand);
            let len = tx.len() as i64;
            let mut spans: Vec<Span> = tr
                .cds
                .iter()
                .map(|&(a, b)| to_tx_interval(a, b - a + 1, strand, len))
                .collect();
            spans.sort_unstable();

            let key = (tr.seqid.as_str(), strand);
            let ds = donors.get(&key).map_or(&[][..], Vec::as_slice);
            let as_ = accs.get(&key).map_or(&[][..], Vec::as_slice);
            let wi = indices.get(&key);

            let Some((top_sc, top_spans)) =
                solve_top(&spans, ds, as_, valid_pairs, tx, wi, pm.as_ref())
            else {
                let sum: f64 = spans
                    .windows(2)
                    .map(|w| {
                        let dsc = ds
                            .binary_search_by_key(&(w[0].1 + 1), |s| s.tx_start)
                            .map_or(0.0, |i| ds[i].score);
                        let asc = as_
                            .binary_search_by_key(&(w[1].0 - 2), |s| s.tx_start)
                            .map_or(0.0, |i| as_[i].score);
                        dsc + asc
                    })
                    .sum();
                return (sum > 0.0).then(|| vec![tr.clone()]);
            };
            if top_sc <= 0.0 {
                return None;
            }
            let mut out = vec![if top_spans == spans {
                tr.clone()
            } else {
                to_transcript(tr, &top_spans, strand, len, tr.tid.clone())
            }];
            if predict_as {
                let base = if top_spans.len() == spans.len() {
                    top_spans.as_slice()
                } else {
                    spans.as_slice()
                };
                for (i, alt) in collect_as(
                    base,
                    &spans,
                    &top_spans,
                    ds,
                    as_,
                    valid_pairs,
                    tx,
                    wi,
                    pm.as_ref(),
                    as_min_score,
                )
                .into_iter()
                .enumerate()
                {
                    let tid = format!("{}.as{}", tr.tid, i + 1);
                    out.push(to_transcript(tr, &alt, strand, len, tid));
                }
            }
            Some(out)
        })
        .collect();

    let flat: Vec<Transcript> = groups.into_iter().flatten().collect();
    if flat.is_empty() {
        transcripts.to_vec()
    } else {
        flat
    }
}
