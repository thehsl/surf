use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use rayon::prelude::*;

use crate::gff3::{ModTx, Span, TxCore, gaps, rewrite_gff3, scan_cds_gff3};
use crate::haar::{WaveletBank, WaveletConfig};
use crate::seq::{Genome, Strand, orient_interval, read_fasta};

const MIN_INTRON_LEN: i64 = 4;
const GT: [u8; 2] = [2, 3];
const AG: [u8; 2] = [0, 2];
const CRF_ITERS: i32 = 60;
const CRF_REG: f64 = 1e-2;
const LR_MAX: f64 = 0.08;
const LR_MIN: f64 = 0.005;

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

#[inline]
fn wavelet_pad(wavelet: &WaveletConfig) -> i64 {
    wavelet.sizes.iter().copied().max().unwrap_or(2) as i64 + 2
}

#[inline]
fn logaddexp(a: f64, b: f64, cut: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    let diff = lo - hi;
    if diff < -cut {
        hi
    } else {
        hi + diff.exp().ln_1p()
    }
}

#[inline]
fn ex_score(len: i64, w_ex: [f64; 2]) -> f64 {
    let l = (len.max(1) as f64).ln();
    w_ex[0] * l + w_ex[1] * l * l
}

#[inline]
fn iv_score(len: i64, w_iv: [f64; 3]) -> f64 {
    let l = (len.max(1) as f64).ln();
    w_iv[0] + w_iv[1] * l + w_iv[2] * l * l
}

struct RunningScaler {
    n: usize,
    sum_sq: Vec<f64>,
}

impl RunningScaler {
    fn new(dim: usize) -> Self {
        Self {
            n: 0,
            sum_sq: vec![0.0; dim],
        }
    }

    fn push(&mut self, row: &[f64]) {
        self.n += 1;
        for (s, &x) in self.sum_sq.iter_mut().zip(row) {
            *s += x * x;
        }
    }

    fn merge(mut self, other: Self) -> Self {
        self.n += other.n;
        for (s, o) in self.sum_sq.iter_mut().zip(other.sum_sq) {
            *s += o;
        }
        self
    }

    fn finish(self) -> Vec<f64> {
        let inv_n = 1.0 / self.n.max(1) as f64;
        self.sum_sq
            .into_iter()
            .map(|v| {
                let rms = (v * inv_n).sqrt();
                if rms == 0.0 { 1.0 } else { 1.0 / rms }
            })
            .collect()
    }
}

struct CleanGene<'a> {
    tr: &'a TxCore,
    orig_lo: i64,
    orig_hi: i64,
    introns: Vec<Span>,
}

fn build_first_a(gt_pos: &[i64], ag_end: &[i64]) -> Vec<usize> {
    let mut first_a = Vec::with_capacity(gt_pos.len());
    let mut aj = 0usize;
    for &p in gt_pos {
        while aj < ag_end.len() && ag_end[aj] < p + 3 {
            aj += 1;
        }
        first_a.push(aj);
    }
    first_a
}

fn extract_gene_cands(
    seq: &[u8],
    (sp0, sp1): Span,
    bank: &WaveletBank,
    feat: &mut [f64],
) -> (Vec<i64>, Vec<i64>, Vec<f32>, Vec<f32>) {
    let g_len = sp1 - sp0 + 1;
    if g_len < 6 {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    let (mut gt_pos, mut ag_end) = (Vec::new(), Vec::new());
    let (mut d_feat, mut a_feat) = (Vec::new(), Vec::new());
    for pos in (sp0 + 1)..=(sp1 - 4) {
        if dinuc_at(seq, pos) == Some(&GT[..]) {
            bank.eval_site(seq, pos, feat);
            gt_pos.push(pos - sp0);
            d_feat.extend(feat.iter().map(|&v| v as f32));
        }
    }
    for pos in (sp0 + 2)..=(sp1 - 2) {
        if dinuc_at(seq, pos) == Some(&AG[..]) {
            bank.eval_site(seq, pos, feat);
            ag_end.push(pos + 1 - sp0);
            a_feat.extend(feat.iter().map(|&v| v as f32));
        }
    }
    (gt_pos, ag_end, d_feat, a_feat)
}

fn scale_in_place(rows: &mut [f32], dim: usize, inv_scale: &[f64]) {
    for row in rows.chunks_exact_mut(dim) {
        for c in 0..dim {
            row[c] = (row[c] as f64 * inv_scale[c]) as f32;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gene_crf_nll_and_grad(
    g_len: i64,
    gt_pos: &[i64],
    ag_end: &[i64],
    d_feat: &[f32],
    a_feat: &[f32],
    dim: usize,
    truth: &[Span],
    w: &[f64],
    gv: &mut [f64],
) -> f64 {
    let cut = -f64::EPSILON.ln();
    let (wd_off, wa_off) = (0usize, dim);
    let (ex_off, iv_off) = (2 * dim, 2 * dim + 2);
    let w_ex = [w[ex_off], w[ex_off + 1]];
    let w_iv = [w[iv_off], w[iv_off + 1], w[iv_off + 2]];
    let (n_gt, n_ag) = (gt_pos.len(), ag_end.len());

    let mut truth_score = 0.0;
    let mut prev_end = -1i64;
    let add_ex = |gv: &mut [f64], len: i64, coeff: f64| {
        let l = (len.max(1) as f64).ln();
        gv[ex_off] += coeff * l;
        gv[ex_off + 1] += coeff * l * l;
    };
    let add_iv = |gv: &mut [f64], len: i64, coeff: f64| {
        let l = (len.max(1) as f64).ln();
        gv[iv_off] += coeff;
        gv[iv_off + 1] += coeff * l;
        gv[iv_off + 2] += coeff * l * l;
    };

    let ds: Vec<f64> = d_feat
        .chunks_exact(dim)
        .map(|r| (0..dim).map(|c| w[wd_off + c] * r[c] as f64).sum())
        .collect();
    let as_: Vec<f64> = a_feat
        .chunks_exact(dim)
        .map(|r| (0..dim).map(|c| w[wa_off + c] * r[c] as f64).sum())
        .collect();

    let first_a = build_first_a(gt_pos, ag_end);
    let mut prev_f = vec![f64::NEG_INFINITY; n_gt];
    let mut dp_f = vec![f64::NEG_INFINITY; n_ag];
    let mut k_hi_of = vec![0usize; n_gt];
    let mut k_hi = 0usize;

    for i in 0..n_gt {
        let aj0 = first_a[i];
        if aj0 >= n_ag {
            break;
        }
        let gp = gt_pos[i];
        while k_hi < n_ag && ag_end[k_hi] + 1 < gp {
            k_hi += 1;
        }
        k_hi_of[i] = k_hi;
        let mut pf = ex_score(gp, w_ex);
        for (k, &dfk) in dp_f[..k_hi].iter().enumerate() {
            if dfk.is_finite() {
                pf = logaddexp(pf, dfk + ex_score(gp - 1 - ag_end[k], w_ex), cut);
            }
        }
        prev_f[i] = pf;
        let base_i = pf + ds[i];
        for j in aj0..n_ag {
            let edge = base_i + as_[j] + iv_score(ag_end[j] - gp + 1, w_iv);
            dp_f[j] = logaddexp(dp_f[j], edge, cut);
        }
    }

    let ex_all = ex_score(g_len, w_ex);
    let mut log_z = ex_all;
    for (k, &dfk) in dp_f.iter().enumerate() {
        if dfk.is_finite() {
            log_z = logaddexp(log_z, dfk + ex_score(g_len - 1 - ag_end[k], w_ex), cut);
        }
    }

    let mut gd = vec![0.0f64; n_gt];
    let mut ga = vec![0.0f64; n_ag];

    let lp0 = ex_all - log_z;
    if lp0 >= -cut {
        add_ex(gv, g_len, lp0.exp());
    }
    let mut dp_b = vec![f64::NEG_INFINITY; n_ag];
    for (k, dbk) in dp_b.iter_mut().enumerate() {
        let l_end = g_len - 1 - ag_end[k];
        let ext = ex_score(l_end, w_ex);
        *dbk = ext;
        if dp_f[k].is_finite() {
            let lp = dp_f[k] + ext - log_z;
            if lp >= -cut {
                add_ex(gv, l_end, lp.exp());
            }
        }
    }

    for i in (0..n_gt).rev() {
        let aj0 = first_a[i];
        if aj0 >= n_ag {
            continue;
        }
        let gp = gt_pos[i];
        let pfi = prev_f[i];
        let mut suf_b = f64::NEG_INFINITY;
        for j in aj0..n_ag {
            let iv_l = ag_end[j] - gp + 1;
            let tail = ds[i] + as_[j] + iv_score(iv_l, w_iv) + dp_b[j];
            suf_b = logaddexp(suf_b, tail, cut);
            if pfi.is_finite() {
                let lp = pfi + tail - log_z;
                if lp >= -cut {
                    let p = lp.exp();
                    gd[i] += p;
                    ga[j] += p;
                    add_iv(gv, iv_l, p);
                }
            }
        }
        if suf_b.is_finite() {
            let ex0 = ex_score(gp, w_ex);
            let lp_start = ex0 + suf_b - log_z;
            if lp_start >= -cut {
                add_ex(gv, gp, lp_start.exp());
            }
            for k in 0..k_hi_of[i] {
                let ex_l = gp - 1 - ag_end[k];
                let ext = ex_score(ex_l, w_ex);
                if dp_f[k].is_finite() {
                    let lp = dp_f[k] + ext + suf_b - log_z;
                    if lp >= -cut {
                        add_ex(gv, ex_l, lp.exp());
                    }
                }
                dp_b[k] = logaddexp(dp_b[k], ext + suf_b, cut);
            }
        }
    }

    for &(s, e) in truth {
        let (Ok(di), Ok(ai)) = (gt_pos.binary_search(&s), ag_end.binary_search(&e)) else {
            continue;
        };
        let ex_l = s - 1 - prev_end;
        let iv_l = e - s + 1;
        truth_score += ex_score(ex_l, w_ex) + ds[di] + as_[ai] + iv_score(iv_l, w_iv);
        add_ex(gv, ex_l, -1.0);
        add_iv(gv, iv_l, -1.0);
        gd[di] -= 1.0;
        ga[ai] -= 1.0;
        prev_end = e;
    }
    let l_last = g_len - 1 - prev_end;
    truth_score += ex_score(l_last, w_ex);
    add_ex(gv, l_last, -1.0);

    for (i, &gi) in gd.iter().enumerate() {
        if gi != 0.0 {
            let di = &d_feat[i * dim..(i + 1) * dim];
            for c in 0..dim {
                gv[wd_off + c] += gi * di[c] as f64;
            }
        }
    }
    for (j, &gj) in ga.iter().enumerate() {
        if gj != 0.0 {
            let aj = &a_feat[j * dim..(j + 1) * dim];
            for c in 0..dim {
                gv[wa_off + c] += gj * aj[c] as f64;
            }
        }
    }

    log_z - truth_score
}

#[allow(clippy::too_many_arguments)]
pub fn viterbi_decode(
    g_len: i64,
    gt_pos: &[i64],
    ag_end: &[i64],
    ds: &[f64],
    as_: &[f64],
    w_ex: [f64; 2],
    w_iv: [f64; 3],
    seed_introns: &[Span],
    seed_bonus: f64,
) -> Vec<Span> {
    let (n_gt, n_ag) = (gt_pos.len(), ag_end.len());
    if n_gt == 0 || n_ag == 0 {
        return Vec::new();
    }
    let first_a = build_first_a(gt_pos, ag_end);
    let mut dp = vec![f64::NEG_INFINITY; n_ag];
    let mut back: Vec<Option<(usize, Option<usize>)>> = vec![None; n_ag];
    let mut k_hi = 0usize;

    for i in 0..n_gt {
        let aj0 = first_a[i];
        if aj0 >= n_ag {
            break;
        }
        let gp = gt_pos[i];
        while k_hi < n_ag && ag_end[k_hi] + 1 < gp {
            k_hi += 1;
        }
        let mut best_prev_s = ex_score(gp, w_ex);
        let mut best_prev_k: Option<usize> = None;
        for (k, &dpk) in dp[..k_hi].iter().enumerate() {
            if dpk.is_finite() {
                let cand = dpk + ex_score(gp - 1 - ag_end[k], w_ex);
                if cand > best_prev_s {
                    best_prev_s = cand;
                    best_prev_k = Some(k);
                }
            }
        }
        let seed_end = if seed_bonus != 0.0 {
            seed_introns
                .binary_search_by_key(&gp, |&(s, _)| s)
                .ok()
                .map(|idx| seed_introns[idx].1)
        } else {
            None
        };
        let base_i = best_prev_s + ds[i];
        for j in aj0..n_ag {
            let bonus = if seed_bonus == 0.0 {
                0.0
            } else if seed_end == Some(ag_end[j]) {
                seed_bonus
            } else {
                -seed_bonus
            };
            let cand = base_i + as_[j] + iv_score(ag_end[j] - gp + 1, w_iv) + bonus;
            if cand > dp[j] {
                dp[j] = cand;
                back[j] = Some((i, best_prev_k));
            }
        }
    }

    let mut best_total = ex_score(g_len, w_ex);
    let mut best_k: Option<usize> = None;
    for (k, &dpk) in dp.iter().enumerate() {
        if dpk.is_finite() {
            let cand = dpk + ex_score(g_len - 1 - ag_end[k], w_ex);
            if cand > best_total {
                best_total = cand;
                best_k = Some(k);
            }
        }
    }

    let mut pred = Vec::new();
    let mut cur_k = best_k;
    while let Some(k) = cur_k {
        let (di, pk) = back[k].unwrap();
        pred.push((gt_pos[di], ag_end[k]));
        cur_k = pk;
    }
    pred.reverse();
    pred
}

struct CrfModel {
    w_d: Vec<f64>,
    w_a: Vec<f64>,
    w_ex: [f64; 2],
    w_iv: [f64; 3],
    bank: WaveletBank,
    pad: i64,
}

impl CrfModel {
    fn fit(genome: &Genome, clean: &[CleanGene<'_>], bank: WaveletBank, pad: i64) -> Option<Self> {
        if clean.is_empty() {
            return None;
        }
        let dim = bank.dim();
        let (sc_d, sc_a) = clean
            .par_iter()
            .fold(
                || {
                    (
                        RunningScaler::new(dim),
                        RunningScaler::new(dim),
                        Vec::new(),
                        vec![0.0f64; dim],
                    )
                },
                |(mut sd, mut sa, mut buf, mut feat), cg| {
                    let seq = &genome[&cg.tr.seqid];
                    let sp =
                        seq.extract_window(cg.orig_lo, cg.orig_hi, cg.tr.strand, pad, &mut buf);
                    if sp.1 - sp.0 + 1 >= 6 {
                        for pos in (sp.0 + 1)..=(sp.1 - 4) {
                            if dinuc_at(&buf, pos) == Some(&GT[..]) {
                                bank.eval_site(&buf, pos, &mut feat);
                                sd.push(&feat);
                            }
                        }
                        for pos in (sp.0 + 2)..=(sp.1 - 2) {
                            if dinuc_at(&buf, pos) == Some(&AG[..]) {
                                bank.eval_site(&buf, pos, &mut feat);
                                sa.push(&feat);
                            }
                        }
                    }
                    (sd, sa, buf, feat)
                },
            )
            .map(|(sd, sa, _, _)| (sd, sa))
            .reduce(
                || (RunningScaler::new(dim), RunningScaler::new(dim)),
                |(d1, a1), (d2, a2)| (d1.merge(d2), a1.merge(a2)),
            );

        if sc_d.n == 0 || sc_a.n == 0 {
            return None;
        }
        let inv_sd = sc_d.finish();
        let inv_sa = sc_a.finish();

        let (wd_off, wa_off) = (0usize, dim);
        let (ex_off, iv_off) = (2 * dim, 2 * dim + 2);
        let np = iv_off + 3;
        let inv_n = 1.0 / clean.len() as f64;
        let mut w = vec![0.0f64; np];
        let (mut m1, mut m2) = (vec![0.0f64; np], vec![0.0f64; np]);

        for it in 1..=CRF_ITERS {
            let lr = LR_MIN
                + 0.5
                    * (LR_MAX - LR_MIN)
                    * (1.0 + (std::f64::consts::PI * (it - 1) as f64 / CRF_ITERS as f64).cos());

            let grad = clean
                .par_iter()
                .fold(
                    || (vec![0.0f64; np], Vec::new(), vec![0.0f64; dim]),
                    |(mut gv, mut buf, mut feat), cg| {
                        let seq = &genome[&cg.tr.seqid];
                        let sp =
                            seq.extract_window(cg.orig_lo, cg.orig_hi, cg.tr.strand, pad, &mut buf);
                        let g_len = sp.1 - sp.0 + 1;
                        if g_len < 6 {
                            return (gv, buf, feat);
                        }
                        let (gt_pos, ag_end, mut d_feat, mut a_feat) =
                            extract_gene_cands(&buf, sp, &bank, &mut feat);
                        if gt_pos.is_empty() || ag_end.is_empty() {
                            return (gv, buf, feat);
                        }
                        scale_in_place(&mut d_feat, dim, &inv_sd);
                        scale_in_place(&mut a_feat, dim, &inv_sa);
                        gene_crf_nll_and_grad(
                            g_len,
                            &gt_pos,
                            &ag_end,
                            &d_feat,
                            &a_feat,
                            dim,
                            &cg.introns,
                            &w,
                            &mut gv,
                        );
                        (gv, buf, feat)
                    },
                )
                .map(|(gv, _, _)| gv)
                .reduce(
                    || vec![0.0f64; np],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b) {
                            *x += y;
                        }
                        a
                    },
                );

            let slr = lr * (1.0 - 0.999f64.powi(it)).sqrt() / (1.0 - 0.9f64.powi(it));
            for k in 0..np {
                let gk = grad[k] * inv_n + CRF_REG * inv_n * w[k];
                m1[k] = 0.9 * m1[k] + 0.1 * gk;
                m2[k] = 0.999 * m2[k] + 0.001 * gk * gk;
                w[k] -= slr * m1[k] / (m2[k].sqrt() + 1e-8);
            }
        }

        let w_d: Vec<f64> = (0..dim).map(|c| w[wd_off + c] * inv_sd[c]).collect();
        let w_a: Vec<f64> = (0..dim).map(|c| w[wa_off + c] * inv_sa[c]).collect();
        Some(Self {
            w_d,
            w_a,
            w_ex: [w[ex_off], w[ex_off + 1]],
            w_iv: [w[iv_off], w[iv_off + 1], w[iv_off + 2]],
            bank,
            pad,
        })
    }

    fn predict_introns(
        &self,
        seq: &[u8],
        (sp0, sp1): Span,
        seed_introns: &[Span],
        seed_bonus: f64,
    ) -> Vec<Span> {
        let g_len = sp1 - sp0 + 1;
        if g_len < 6 {
            return Vec::new();
        }
        let dim = self.bank.dim();
        let mut feat = vec![0.0f64; dim];
        let (mut gt_pos, mut ds) = (Vec::new(), Vec::new());
        let (mut ag_end, mut as_) = (Vec::new(), Vec::new());
        for pos in (sp0 + 1)..=(sp1 - 4) {
            if dinuc_at(seq, pos) == Some(&GT[..]) {
                self.bank.eval_site(seq, pos, &mut feat);
                let s = self
                    .w_d
                    .iter()
                    .zip(&feat)
                    .map(|(&w, &x)| w * x)
                    .sum::<f64>();
                gt_pos.push(pos - sp0);
                ds.push(s);
            }
        }
        for pos in (sp0 + 2)..=(sp1 - 2) {
            if dinuc_at(seq, pos) == Some(&AG[..]) {
                self.bank.eval_site(seq, pos, &mut feat);
                let s = self
                    .w_a
                    .iter()
                    .zip(&feat)
                    .map(|(&w, &x)| w * x)
                    .sum::<f64>();
                ag_end.push(pos + 1 - sp0);
                as_.push(s);
            }
        }
        viterbi_decode(
            g_len,
            &gt_pos,
            &ag_end,
            &ds,
            &as_,
            self.w_ex,
            self.w_iv,
            seed_introns,
            seed_bonus,
        )
        .into_iter()
        .map(|(s, e)| (sp0 + s, sp0 + e))
        .collect()
    }
}

fn select_canonical(txs: &[TxCore]) -> Vec<&TxCore> {
    let mut by_gene: BTreeMap<(&str, Strand, &str), Vec<&TxCore>> = BTreeMap::new();
    for tr in txs {
        if !tr.cds.is_empty() && tr.cds.last().unwrap().1 >= tr.cds[0].0 {
            by_gene
                .entry((&tr.seqid, tr.strand, &tr.gid))
                .or_default()
                .push(tr);
        }
    }
    let exon_len = |tr: &TxCore| -> i64 { tr.cds.iter().map(|&(a, b)| b - a + 1).sum() };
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

fn changed_endpoints(orig: &[Span], pred: &[Span]) -> usize {
    let mut od = HashSet::new();
    let mut oa = HashSet::new();
    for w in orig.windows(2) {
        if w[1].0 > w[0].1 + 1 {
            od.insert(w[0].1 + 1);
            oa.insert(w[1].0 - 1);
        }
    }
    let nd: HashSet<i64> = pred.iter().map(|&(s, _)| s).collect();
    let na: HashSet<i64> = pred.iter().map(|&(_, e)| e).collect();
    od.symmetric_difference(&nd).count() + oa.symmetric_difference(&na).count()
}

pub fn refine_txs(
    txs: &[TxCore],
    genome: &Genome,
    wavelet: &WaveletConfig,
    seed_bonus: f64,
) -> (HashMap<String, ModTx>, RefineStats) {
    let mut stats = RefineStats {
        total_tx: txs.len(),
        ..Default::default()
    };
    let bank = WaveletBank::new(wavelet);
    let feat_dim = bank.dim();
    let pad = wavelet_pad(wavelet);

    let clean: Vec<CleanGene<'_>> = select_canonical(txs)
        .into_iter()
        .filter_map(|tr| {
            let seq = genome.get(&tr.seqid)?;
            let len = seq.len() as i64;
            let orig = tr.oriented_cds(len);
            if orig.is_empty() {
                return None;
            }
            let (orig_lo, orig_hi) = (orig[0].0, orig.last().unwrap().1);
            let mut buf = Vec::new();
            let sp = seq.extract_window(orig_lo, orig_hi, tr.strand, pad, &mut buf);
            let shift = sp.0 - orig_lo;
            let local_orig: Vec<Span> = orig.iter().map(|&(a, b)| (a + shift, b + shift)).collect();
            if !cds_valid_orf(&local_orig, &buf).2 {
                return None;
            }
            let local_ivs: Vec<Span> = gaps(&local_orig);
            if !local_ivs
                .iter()
                .all(|&(s, e)| e - s + 1 >= MIN_INTRON_LEN && is_gt_ag(&buf, s, e))
            {
                return None;
            }
            let rel_ivs = local_ivs
                .into_iter()
                .map(|(s, e)| (s - sp.0, e - sp.0))
                .collect();
            Some(CleanGene {
                tr,
                orig_lo,
                orig_hi,
                introns: rel_ivs,
            })
        })
        .collect();

    stats.clean_tx = clean.len();
    stats.clean_introns = clean.iter().map(|c| c.introns.len()).sum();
    let Some(model) = (stats.clean_introns >= feat_dim)
        .then(|| CrfModel::fit(genome, &clean, bank, pad))
        .flatten()
    else {
        stats.passed_through = true;
        return (HashMap::new(), stats);
    };

    let edits: Vec<_> = txs
        .par_iter()
        .filter_map(|tr| {
            let seq = &genome[&tr.seqid];
            let len = seq.len() as i64;
            let orig = tr.oriented_cds(len);
            if orig.is_empty() {
                return None;
            }
            let (orig_lo, orig_hi) = (orig[0].0, orig.last().unwrap().1);
            let mut buf = Vec::new();
            let sp = seq.extract_window(orig_lo, orig_hi, tr.strand, model.pad, &mut buf);
            let shift = sp.0 - orig_lo;
            let local_orig: Vec<Span> = orig.iter().map(|&(a, b)| (a + shift, b + shift)).collect();
            let (atg, stop, _) = cds_valid_orf(&local_orig, &buf);
            let ok_gt_ag = local_orig.windows(2).all(|w| {
                w[1].0 <= w[0].1 + 1
                    || (w[1].0 - w[0].1 > MIN_INTRON_LEN && is_gt_ag(&buf, w[0].1 + 1, w[1].0 - 1))
            });
            if !atg || !stop || !ok_gt_ag {
                return None;
            }
            let local_seed: Vec<Span> = gaps(&local_orig)
                .into_iter()
                .map(|(s, e)| (s - sp.0, e - sp.0))
                .collect();
            let local_pred = model.predict_introns(&buf, sp, &local_seed, seed_bonus);
            let pred_orig: Vec<Span> = local_pred
                .into_iter()
                .map(|(s, e)| (s - shift, e - shift))
                .collect();
            let mut new_orig_cds = Vec::with_capacity(pred_orig.len() + 1);
            let mut cur = orig_lo;
            for &(s, e) in &pred_orig {
                new_orig_cds.push((cur, s - 1));
                cur = e + 1;
            }
            new_orig_cds.push((cur, orig_hi));
            let mut new_cds: Vec<Span> = new_orig_cds
                .into_iter()
                .map(|(a, b)| orient_interval(a, b, tr.strand, len))
                .collect();
            new_cds.sort_unstable();
            if new_cds == tr.cds {
                return None;
            }
            let sh = changed_endpoints(&orig, &pred_orig);
            let (old_lo, old_hi) = (tr.cds[0].0, tr.cds.last().unwrap().1);
            Some((
                tr.tid.clone(),
                ModTx {
                    old_lo,
                    old_hi,
                    new_cds,
                    old_exons: Vec::new(),
                    meta: None,
                },
                sh,
            ))
        })
        .collect();

    let mut modified = HashMap::with_capacity(edits.len());
    for (tid, m, sh) in edits {
        modified.insert(tid, m);
        stats.repaired_tx += 1;
        stats.boundaries_shifted += sh;
    }
    (modified, stats)
}

pub fn refine_gff3(
    fasta_path: &Path,
    gff3_path: &Path,
    out_path: &Path,
    wavelet: &WaveletConfig,
    seed_bonus: f64,
) -> Result<RefineStats, String> {
    let genome = read_fasta(fasta_path)?;
    let txs = scan_cds_gff3(gff3_path)?;
    if let Some(tr) = txs.iter().find(|tr| !genome.contains_key(&tr.seqid)) {
        return Err(format!("seqid '{}' is absent from FASTA", tr.seqid));
    }
    let (modified, stats) = refine_txs(&txs, &genome, wavelet, seed_bonus);
    drop(txs);
    drop(genome);
    rewrite_gff3(gff3_path, out_path, modified)?;
    Ok(stats)
}
