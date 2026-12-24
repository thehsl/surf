use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use rayon::prelude::*;

use crate::gff3::{ModTx, Span, TxCore, gaps, rewrite_gff3, scan_cds_gff3};
use crate::haar::{WaveletBank, WaveletConfig};
use crate::seq::{Genome, Strand, orient_interval, read_fasta};

const MIN_INTRON_LEN: i64 = 4;
const GT: [u8; 2] = [2, 3];
const AG: [u8; 2] = [0, 2];
const MLM_REG: f64 = 1e-2;
const NEWTON_MAX_ITERS: usize = 30;
const ARMIJO_C: f64 = 1e-4;
const Q_DIM: usize = 5;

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
fn pair_q(ex_l: i64, ex_r: i64, iv_l: i64) -> [f64; Q_DIM] {
    let ll = (ex_l.max(1) as f64).ln();
    let lr = (ex_r.max(1) as f64).ln();
    let li = (iv_l.max(1) as f64).ln();
    [ll + lr, ll * ll + lr * lr, 1.0, li, li * li]
}

#[inline]
fn empty_q(win_len: i64) -> [f64; Q_DIM] {
    let lw = (win_len.max(1) as f64).ln();
    [lw, lw * lw, 0.0, 0.0, 0.0]
}

#[inline]
fn q_dot(w_q: &[f64], q: &[f64; Q_DIM]) -> f64 {
    w_q[0] * q[0] + w_q[1] * q[1] + w_q[2] * q[2] + w_q[3] * q[3] + w_q[4] * q[4]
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

fn cholesky_solve(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    Some(x)
}

#[derive(Clone)]
struct MlmSlot {
    win_lo: i64,
    win_hi: i64,
    gt_pos: Vec<i64>,
    ag_end: Vec<i64>,
    d_feat: Vec<f32>,
    a_feat: Vec<f32>,
    pairs: Vec<(usize, usize)>,
    allow_empty: bool,
    target: Option<(usize, usize)>,
}

fn no_stop_span(
    seq: &[u8],
    start_state: u8,
    lo: i64,
    hi: i64,
    allow_last_stop: bool,
) -> Option<u8> {
    let mut st = start_state;
    for pos in lo..=hi {
        st = step_orf(st, seq[(pos - 1) as usize], allow_last_stop && pos == hi)?;
    }
    Some(st)
}

fn prefix_state_in_exon(seq: &[u8], ex_lo: i64, pos: i64, frame_at_lo: usize) -> u8 {
    let need = (frame_at_lo + (pos - ex_lo).max(0) as usize) % 3;
    let take = need.min((pos - ex_lo).max(0) as usize);
    let start = pos - take as i64;
    let mut st = match need - take {
        0 => 0,
        1 => 1,
        _ => 3,
    };
    for p in start..pos {
        st = step_orf(st, seq[(p - 1) as usize], true).unwrap_or(0);
    }
    st
}

#[allow(clippy::too_many_arguments)]
fn build_slot(
    seq: &[u8],
    win_lo: i64,
    win_hi: i64,
    frame_at_lo: usize,
    is_first_exon: bool,
    is_last_exon: bool,
    orig_iv: Option<Span>,
    bank: &WaveletBank,
    feat: &mut [f64],
) -> MlmSlot {
    let d_lo = win_lo + if is_first_exon { 3 } else { 1 };
    let a_hi = win_hi - if is_last_exon { 3 } else { 1 };
    let mut gt_pos = Vec::new();
    let mut d_feat = Vec::new();
    let mut ag_end = Vec::new();
    let mut a_feat = Vec::new();
    if a_hi >= d_lo + 3 {
        for pos in d_lo..=(a_hi - 3) {
            if dinuc_at(seq, pos) == Some(&GT[..]) {
                bank.eval_site(seq, pos, feat);
                gt_pos.push(pos);
                d_feat.extend(feat.iter().map(|&v| v as f32));
            }
        }
        for pos in (d_lo + 2)..=(a_hi - 1) {
            if dinuc_at(seq, pos) == Some(&AG[..]) {
                bank.eval_site(seq, pos, feat);
                ag_end.push(pos + 1);
                a_feat.extend(feat.iter().map(|&v| v as f32));
            }
        }
    }

    let orig_len = orig_iv.map(|(s, e)| e - s + 1);
    let allow_empty = match orig_len {
        None => no_stop_span(
            seq,
            [0, 1, 3][frame_at_lo % 3],
            win_lo,
            win_hi,
            is_last_exon,
        )
        .is_some(),
        Some(len) => {
            len.rem_euclid(3) == 0
                && no_stop_span(
                    seq,
                    [0, 1, 3][frame_at_lo % 3],
                    win_lo,
                    win_hi,
                    is_last_exon,
                )
                .is_some()
        }
    };

    let orig_exon_stop = orig_iv.is_none() && !allow_empty;
    let init_st = [0, 1, 3][frame_at_lo % 3];
    let mut pairs = Vec::new();
    let mut d_cache: Vec<Option<u8>> = Vec::with_capacity(gt_pos.len());
    let mut scan_pos = orig_iv.map_or(win_lo, |(od, _)| od);
    let mut scan_st = Some(if orig_iv.is_some() {
        prefix_state_in_exon(seq, win_lo, scan_pos, frame_at_lo)
    } else {
        init_st
    });
    for &d in &gt_pos {
        if let Some(od) = orig_iv.map(|x| x.0) {
            if d <= od {
                d_cache.push(Some(prefix_state_in_exon(seq, win_lo, d, frame_at_lo)));
            } else {
                while scan_pos < d {
                    scan_st =
                        scan_st.and_then(|st| step_orf(st, seq[(scan_pos - 1) as usize], false));
                    scan_pos += 1;
                }
                d_cache.push(scan_st);
            }
        } else if orig_exon_stop {
            while scan_pos < d {
                scan_st = scan_st.and_then(|st| step_orf(st, seq[(scan_pos - 1) as usize], false));
                scan_pos += 1;
            }
            d_cache.push(scan_st);
        } else {
            d_cache.push(Some(prefix_state_in_exon(seq, win_lo, d, frame_at_lo)));
        }
    }

    let mut aj_start = 0usize;
    for (i, &d) in gt_pos.iter().enumerate() {
        while aj_start < ag_end.len() && ag_end[aj_start] < d + 3 {
            aj_start += 1;
        }
        let Some(j_st) = d_cache[i] else {
            continue;
        };
        let jf = (frame_at_lo + (d - win_lo) as usize) % 3;
        let tail_need = ((3 - jf) % 3) as i64;
        for (j, &a) in ag_end.iter().enumerate().skip(aj_start) {
            let iv_l = a - d + 1;
            let frame_ok = match orig_len {
                Some(ol) => (iv_l - ol).rem_euclid(3) == 0,
                None => iv_l.rem_euclid(3) == 0,
            };
            if !frame_ok {
                continue;
            }
            let check_hi = match orig_iv {
                Some((_, oa)) if a < oa => (oa + 2).min(win_hi),
                None if orig_exon_stop => win_hi,
                _ => (a + tail_need).min(win_hi),
            };
            if no_stop_span(
                seq,
                j_st,
                a + 1,
                check_hi,
                is_last_exon && check_hi == win_hi,
            )
            .is_some()
            {
                pairs.push((i, j));
            }
        }
    }

    let target = orig_iv.and_then(|(s, e)| {
        let di = gt_pos.binary_search(&s).ok()?;
        let ai = ag_end.binary_search(&e).ok()?;
        pairs.contains(&(di, ai)).then_some((di, ai))
    });

    MlmSlot {
        win_lo,
        win_hi,
        gt_pos,
        ag_end,
        d_feat,
        a_feat,
        pairs,
        allow_empty,
        target,
    }
}

fn slot_nll_grad_hess(
    slot: &MlmSlot,
    dim: usize,
    w: &[f64],
    grad: &mut [f64],
    hess: &mut [f64],
) -> f64 {
    let np = 2 * dim + Q_DIM;
    let (wd_off, wa_off, q_off) = (0usize, dim, 2 * dim);
    let w_q = &w[q_off..q_off + Q_DIM];
    let (n_gt, n_ag) = (slot.gt_pos.len(), slot.ag_end.len());
    let has_target = slot.target.is_some() || (slot.target.is_none() && slot.allow_empty);
    if !has_target || (slot.pairs.is_empty() && !slot.allow_empty) {
        return 0.0;
    }

    let ds: Vec<f64> = slot
        .d_feat
        .chunks_exact(dim)
        .map(|r| (0..dim).map(|c| w[wd_off + c] * r[c] as f64).sum())
        .collect();
    let as_: Vec<f64> = slot
        .a_feat
        .chunks_exact(dim)
        .map(|r| (0..dim).map(|c| w[wa_off + c] * r[c] as f64).sum())
        .collect();

    let win_len = slot.win_hi - slot.win_lo + 1;
    let q0 = empty_q(win_len);
    let s0 = if slot.allow_empty {
        q_dot(w_q, &q0)
    } else {
        f64::NEG_INFINITY
    };

    let mut max_s = s0;
    let mut scores = Vec::with_capacity(slot.pairs.len());
    for &(i, j) in &slot.pairs {
        let q = pair_q(
            slot.gt_pos[i] - slot.win_lo,
            slot.win_hi - slot.ag_end[j],
            slot.ag_end[j] - slot.gt_pos[i] + 1,
        );
        let s = ds[i] + as_[j] + q_dot(w_q, &q);
        if s > max_s {
            max_s = s;
        }
        scores.push((s, q));
    }

    let cut = -f64::EPSILON.ln();
    let mut z = if slot.allow_empty && s0 >= max_s - cut {
        (s0 - max_s).exp()
    } else {
        0.0
    };
    for &(s, _) in &scores {
        if s >= max_s - cut {
            z += (s - max_s).exp();
        }
    }
    let inv_z = 1.0 / z;
    let log_z = max_s + z.ln();

    let mut mu = vec![0.0f64; np];
    let mut p_d = vec![0.0f64; n_gt];
    let mut p_a = vec![0.0f64; n_ag];
    let mut sa_for_d = vec![0.0f64; n_gt * dim];
    let mut sq_for_d = vec![[0.0f64; Q_DIM]; n_gt];
    let mut sq_for_a = vec![[0.0f64; Q_DIM]; n_ag];
    let mut e_qq = [[0.0f64; Q_DIM]; Q_DIM];

    if slot.allow_empty && s0 >= max_s - cut {
        let p0 = (s0 - max_s).exp() * inv_z;
        for c in 0..Q_DIM {
            mu[q_off + c] += p0 * q0[c];
            for d in 0..Q_DIM {
                e_qq[c][d] += p0 * q0[c] * q0[d];
            }
        }
    }

    let mut target_score = s0;
    for (idx, &(i, j)) in slot.pairs.iter().enumerate() {
        let (s, q) = scores[idx];
        if slot.target == Some((i, j)) {
            target_score = s;
            let di = &slot.d_feat[i * dim..(i + 1) * dim];
            let aj = &slot.a_feat[j * dim..(j + 1) * dim];
            for c in 0..dim {
                grad[wd_off + c] -= di[c] as f64;
                grad[wa_off + c] -= aj[c] as f64;
            }
            for c in 0..Q_DIM {
                grad[q_off + c] -= q[c];
            }
        }
        if s >= max_s - cut {
            let p = (s - max_s).exp() * inv_z;
            p_d[i] += p;
            p_a[j] += p;
            let aj = &slot.a_feat[j * dim..(j + 1) * dim];
            let sad = &mut sa_for_d[i * dim..(i + 1) * dim];
            for c in 0..dim {
                sad[c] += p * aj[c] as f64;
            }
            for c in 0..Q_DIM {
                sq_for_d[i][c] += p * q[c];
                sq_for_a[j][c] += p * q[c];
                mu[q_off + c] += p * q[c];
                for d in 0..Q_DIM {
                    e_qq[c][d] += p * q[c] * q[d];
                }
            }
        }
    }
    if slot.target.is_none() {
        for c in 0..Q_DIM {
            grad[q_off + c] -= q0[c];
        }
    }

    for i in 0..n_gt {
        let pi = p_d[i];
        if pi == 0.0 {
            continue;
        }
        let di = &slot.d_feat[i * dim..(i + 1) * dim];
        for c in 0..dim {
            let dc = di[c] as f64;
            mu[wd_off + c] += pi * dc;
            for c2 in c..dim {
                hess[(wd_off + c) * np + (wd_off + c2)] += pi * dc * di[c2] as f64;
            }
            let sad = &sa_for_d[i * dim..(i + 1) * dim];
            for c2 in 0..dim {
                hess[(wd_off + c) * np + (wa_off + c2)] += dc * sad[c2];
            }
            for c2 in 0..Q_DIM {
                hess[(wd_off + c) * np + (q_off + c2)] += dc * sq_for_d[i][c2];
            }
        }
    }
    for j in 0..n_ag {
        let pj = p_a[j];
        if pj == 0.0 {
            continue;
        }
        let aj = &slot.a_feat[j * dim..(j + 1) * dim];
        for c in 0..dim {
            let ac = aj[c] as f64;
            mu[wa_off + c] += pj * ac;
            for c2 in c..dim {
                hess[(wa_off + c) * np + (wa_off + c2)] += pj * ac * aj[c2] as f64;
            }
            for c2 in 0..Q_DIM {
                hess[(wa_off + c) * np + (q_off + c2)] += ac * sq_for_a[j][c2];
            }
        }
    }
    for c in 0..Q_DIM {
        for c2 in c..Q_DIM {
            hess[(q_off + c) * np + (q_off + c2)] += e_qq[c][c2];
        }
    }
    for r in 0..np {
        grad[r] += mu[r];
        for c in r..np {
            hess[r * np + c] -= mu[r] * mu[c];
        }
    }

    log_z - target_score
}

fn slot_nll(slot: &MlmSlot, dim: usize, w: &[f64]) -> f64 {
    let (wd_off, wa_off, q_off) = (0usize, dim, 2 * dim);
    let w_q = &w[q_off..q_off + Q_DIM];
    if (slot.target.is_none() && !slot.allow_empty) || (slot.pairs.is_empty() && !slot.allow_empty)
    {
        return 0.0;
    }
    let ds: Vec<f64> = slot
        .d_feat
        .chunks_exact(dim)
        .map(|r| (0..dim).map(|c| w[wd_off + c] * r[c] as f64).sum())
        .collect();
    let as_: Vec<f64> = slot
        .a_feat
        .chunks_exact(dim)
        .map(|r| (0..dim).map(|c| w[wa_off + c] * r[c] as f64).sum())
        .collect();
    let s0 = if slot.allow_empty {
        q_dot(w_q, &empty_q(slot.win_hi - slot.win_lo + 1))
    } else {
        f64::NEG_INFINITY
    };
    let mut max_s = s0;
    let mut target_s = s0;
    for &(i, j) in &slot.pairs {
        let q = pair_q(
            slot.gt_pos[i] - slot.win_lo,
            slot.win_hi - slot.ag_end[j],
            slot.ag_end[j] - slot.gt_pos[i] + 1,
        );
        let s = ds[i] + as_[j] + q_dot(w_q, &q);
        if s > max_s {
            max_s = s;
        }
        if slot.target == Some((i, j)) {
            target_s = s;
        }
    }
    let cut = -f64::EPSILON.ln();
    let mut z = if slot.allow_empty && s0 >= max_s - cut {
        (s0 - max_s).exp()
    } else {
        0.0
    };
    for &(i, j) in &slot.pairs {
        let q = pair_q(
            slot.gt_pos[i] - slot.win_lo,
            slot.win_hi - slot.ag_end[j],
            slot.ag_end[j] - slot.gt_pos[i] + 1,
        );
        let s = ds[i] + as_[j] + q_dot(w_q, &q);
        if s >= max_s - cut {
            z += (s - max_s).exp();
        }
    }
    max_s + z.ln() - target_s
}

fn symmetrize_upper(h: &mut [f64], n: usize) {
    for r in 0..n {
        for c in (r + 1)..n {
            h[c * n + r] = h[r * n + c];
        }
    }
}

fn scale_slot_in_place(slot: &mut MlmSlot, dim: usize, inv_sd: &[f64], inv_sa: &[f64]) {
    for row in slot.d_feat.chunks_exact_mut(dim) {
        for c in 0..dim {
            row[c] = (row[c] as f64 * inv_sd[c]) as f32;
        }
    }
    for row in slot.a_feat.chunks_exact_mut(dim) {
        for c in 0..dim {
            row[c] = (row[c] as f64 * inv_sa[c]) as f32;
        }
    }
}

fn build_gene_mlm_slots(
    seq: &[u8],
    local_orig: &[Span],
    bank: &WaveletBank,
    feat: &mut [f64],
) -> Vec<MlmSlot> {
    let n_ex = local_orig.len();
    let mut frames = Vec::with_capacity(n_ex);
    let mut f = 0usize;
    for &(a, b) in local_orig {
        frames.push(f);
        f = (f + (b - a + 1) as usize) % 3;
    }
    let mut slots = Vec::with_capacity(2 * n_ex - 1);
    for t in 0..(n_ex - 1) {
        let orig_iv = (local_orig[t].1 + 1, local_orig[t + 1].0 - 1);
        if orig_iv.1 >= orig_iv.0 + 3 && is_gt_ag(seq, orig_iv.0, orig_iv.1) {
            let slot = build_slot(
                seq,
                local_orig[t].0,
                local_orig[t + 1].1,
                frames[t],
                t == 0,
                t + 1 == n_ex - 1,
                Some(orig_iv),
                bank,
                feat,
            );
            if slot.target.is_some() {
                slots.push(slot);
            }
        }
    }
    for t in 0..n_ex {
        let slot = build_slot(
            seq,
            local_orig[t].0,
            local_orig[t].1,
            frames[t],
            t == 0,
            t == n_ex - 1,
            None,
            bank,
            feat,
        );
        if !slot.pairs.is_empty() && slot.allow_empty {
            slots.push(slot);
        }
    }
    slots
}

fn choose_slot(slot: &MlmSlot, dim: usize, w: &[f64], seed_bonus: f64) -> Option<Span> {
    let (wd_off, wa_off, q_off) = (0usize, dim, 2 * dim);
    let w_q = &w[q_off..q_off + Q_DIM];
    let ds: Vec<f64> = slot
        .d_feat
        .chunks_exact(dim)
        .map(|r| (0..dim).map(|c| w[wd_off + c] * r[c] as f64).sum())
        .collect();
    let as_: Vec<f64> = slot
        .a_feat
        .chunks_exact(dim)
        .map(|r| (0..dim).map(|c| w[wa_off + c] * r[c] as f64).sum())
        .collect();
    let mut best_s = if slot.allow_empty {
        q_dot(w_q, &empty_q(slot.win_hi - slot.win_lo + 1))
            + if slot.target.is_none() {
                seed_bonus
            } else {
                0.0
            }
    } else {
        f64::NEG_INFINITY
    };
    let mut best_pair: Option<(usize, usize)> = None;
    for &(i, j) in &slot.pairs {
        let q = pair_q(
            slot.gt_pos[i] - slot.win_lo,
            slot.win_hi - slot.ag_end[j],
            slot.ag_end[j] - slot.gt_pos[i] + 1,
        );
        let bonus = if slot.target == Some((i, j)) {
            seed_bonus
        } else {
            0.0
        };
        let s = ds[i] + as_[j] + q_dot(w_q, &q) + bonus;
        if s > best_s {
            best_s = s;
            best_pair = Some((i, j));
        }
    }
    best_pair.map(|(i, j)| (slot.gt_pos[i], slot.ag_end[j]))
}

pub struct GeneMlmData {
    slots: Vec<MlmSlot>,
}

pub fn fit_mlm_newton(genes: &[GeneMlmData], dim: usize, reg: f64) -> (Vec<f64>, Vec<f64>) {
    let np = 2 * dim + Q_DIM;
    let mut w = vec![0.0f64; np];
    let mut last_hess = vec![0.0f64; np * np];

    for _ in 0..NEWTON_MAX_ITERS {
        let (nll, mut grad, mut hess) = genes
            .par_iter()
            .fold(
                || (0.0f64, vec![0.0f64; np], vec![0.0f64; np * np]),
                |(mut nl, mut g, mut h), gd| {
                    for sl in &gd.slots {
                        nl += slot_nll_grad_hess(sl, dim, &w, &mut g, &mut h);
                    }
                    (nl, g, h)
                },
            )
            .reduce(
                || (0.0f64, vec![0.0f64; np], vec![0.0f64; np * np]),
                |(n1, mut g1, mut h1), (n2, g2, h2)| {
                    for (a, b) in g1.iter_mut().zip(g2) {
                        *a += b;
                    }
                    for (a, b) in h1.iter_mut().zip(h2) {
                        *a += b;
                    }
                    (n1 + n2, g1, h1)
                },
            );
        let mut reg_nll = nll;
        for k in 0..np {
            reg_nll += 0.5 * reg * w[k] * w[k];
            grad[k] += reg * w[k];
            hess[k * np + k] += reg;
        }
        symmetrize_upper(&mut hess, np);
        last_hess.copy_from_slice(&hess);

        let g_inf = grad.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        if g_inf < 1e-6 {
            break;
        }
        let Some(step) = cholesky_solve(&hess, &grad, np) else {
            break;
        };
        let slope: f64 = -grad.iter().zip(&step).map(|(a, b)| a * b).sum::<f64>();
        if slope >= -1e-12 {
            break;
        }
        let mut alpha = 1.0f64;
        let mut accepted = false;
        while alpha >= 1e-6 {
            let cand: Vec<f64> = w.iter().zip(&step).map(|(a, b)| a - alpha * b).collect();
            let raw_nl: f64 = genes
                .par_iter()
                .map(|gd| {
                    gd.slots
                        .iter()
                        .map(|sl| slot_nll(sl, dim, &cand))
                        .sum::<f64>()
                })
                .sum();
            let c_nl = raw_nl + 0.5 * reg * cand.iter().map(|v| v * v).sum::<f64>();
            if c_nl <= reg_nll + ARMIJO_C * alpha * slope {
                w = cand;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted || step.iter().fold(0.0f64, |m, &v| m.max((alpha * v).abs())) < 1e-9 {
            break;
        }
    }
    (w, last_hess)
}

pub fn loo_weights(w_star: &[f64], hess_all: &[f64], gene: &GeneMlmData, dim: usize) -> Vec<f64> {
    let np = 2 * dim + Q_DIM;
    let mut g = vec![0.0f64; np];
    let mut hg = vec![0.0f64; np * np];
    for sl in &gene.slots {
        slot_nll_grad_hess(sl, dim, w_star, &mut g, &mut hg);
    }
    symmetrize_upper(&mut hg, np);
    let h_sub: Vec<f64> = hess_all.iter().zip(&hg).map(|(a, b)| a - b).collect();
    match cholesky_solve(&h_sub, &g, np) {
        Some(delta) => w_star.iter().zip(delta).map(|(a, b)| a + b).collect(),
        None => w_star.to_vec(),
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

fn correct_tx_mlm(
    seq: &[u8],
    local_orig: &[Span],
    bank: &WaveletBank,
    inv_sd: &[f64],
    inv_sa: &[f64],
    w: &[f64],
    seed_bonus: f64,
) -> Vec<Span> {
    let dim = bank.dim();
    let mut feat = vec![0.0f64; dim];
    let mut out = local_orig.to_vec();
    let mut k = 0usize;
    let mut frame = 0usize;
    while k + 1 < out.len() {
        let orig_iv = (out[k].1 + 1, out[k + 1].0 - 1);
        let is_first = k == 0;
        let is_last = k + 2 == out.len();
        let mut slot = build_slot(
            seq,
            out[k].0,
            out[k + 1].1,
            frame,
            is_first,
            is_last,
            Some(orig_iv),
            bank,
            &mut feat,
        );
        scale_slot_in_place(&mut slot, dim, inv_sd, inv_sa);
        if !slot.pairs.is_empty() || slot.allow_empty {
            match choose_slot(&slot, dim, w, seed_bonus) {
                Some((nd, ne)) => {
                    out[k].1 = nd - 1;
                    out[k + 1].0 = ne + 1;
                    frame = (frame + (out[k].1 - out[k].0 + 1) as usize) % 3;
                    k += 1;
                }
                None => {
                    out[k].1 = out[k + 1].1;
                    out.remove(k + 1);
                }
            }
        } else {
            frame = (frame + (out[k].1 - out[k].0 + 1) as usize) % 3;
            k += 1;
        }
    }

    let mut final_cds = Vec::with_capacity(out.len());
    let mut seg_frame = 0usize;
    let total = out.len();
    for (idx, &(ex_lo, ex_hi)) in out.iter().enumerate() {
        let mut slot = build_slot(
            seq,
            ex_lo,
            ex_hi,
            seg_frame,
            idx == 0,
            idx + 1 == total,
            None,
            bank,
            &mut feat,
        );
        scale_slot_in_place(&mut slot, dim, inv_sd, inv_sa);
        if !slot.pairs.is_empty()
            && let Some((d, e)) = choose_slot(&slot, dim, w, seed_bonus)
        {
            final_cds.push((ex_lo, d - 1));
            final_cds.push((e + 1, ex_hi));
        } else {
            final_cds.push((ex_lo, ex_hi));
        }
        seg_frame = (seg_frame + (ex_hi - ex_lo + 1) as usize) % 3;
    }
    final_cds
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
    let dim = bank.dim();
    let pad = wavelet_pad(wavelet);

    let clean_raw: Vec<(&TxCore, GeneMlmData, usize)> = select_canonical(txs)
        .into_par_iter()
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
            let ivs = gaps(&local_orig);
            if !ivs
                .iter()
                .all(|&(s, e)| e - s + 1 >= MIN_INTRON_LEN && is_gt_ag(&buf, s, e))
            {
                return None;
            }
            let mut feat = vec![0.0f64; dim];
            let slots = build_gene_mlm_slots(&buf, &local_orig, &bank, &mut feat);
            Some((tr, GeneMlmData { slots }, ivs.len()))
        })
        .collect();

    stats.clean_tx = clean_raw.len();
    stats.clean_introns = clean_raw.iter().map(|x| x.2).sum();
    if stats.clean_introns < dim {
        stats.passed_through = true;
        return (HashMap::new(), stats);
    }

    let (sc_d, sc_a) = clean_raw
        .par_iter()
        .fold(
            || {
                (
                    RunningScaler::new(dim),
                    RunningScaler::new(dim),
                    vec![0.0; dim],
                )
            },
            |(mut sd, mut sa, mut tmp), (_, gd, _)| {
                for sl in &gd.slots {
                    for r in sl.d_feat.chunks_exact(dim) {
                        for c in 0..dim {
                            tmp[c] = r[c] as f64;
                        }
                        sd.push(&tmp);
                    }
                    for r in sl.a_feat.chunks_exact(dim) {
                        for c in 0..dim {
                            tmp[c] = r[c] as f64;
                        }
                        sa.push(&tmp);
                    }
                }
                (sd, sa, tmp)
            },
        )
        .map(|(sd, sa, _)| (sd, sa))
        .reduce(
            || (RunningScaler::new(dim), RunningScaler::new(dim)),
            |(d1, a1), (d2, a2)| (d1.merge(d2), a1.merge(a2)),
        );
    if sc_d.n == 0 || sc_a.n == 0 {
        stats.passed_through = true;
        return (HashMap::new(), stats);
    }
    let inv_sd = sc_d.finish();
    let inv_sa = sc_a.finish();

    let mut clean_keys = Vec::with_capacity(clean_raw.len());
    let mut clean_data = Vec::with_capacity(clean_raw.len());
    for (tr, mut gd, _) in clean_raw {
        for sl in &mut gd.slots {
            scale_slot_in_place(sl, dim, &inv_sd, &inv_sa);
        }
        clean_keys.push((tr.seqid.as_str(), tr.strand, tr.gid.as_str()));
        clean_data.push(gd);
    }

    let (w_star, hess_all) = fit_mlm_newton(&clean_data, dim, MLM_REG);
    let loo_map: HashMap<(&str, Strand, &str), Vec<f64>> = clean_keys
        .par_iter()
        .zip(clean_data.par_iter())
        .map(|(&key, gd)| (key, loo_weights(&w_star, &hess_all, gd, dim)))
        .collect();
    drop(clean_data);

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
            let sp = seq.extract_window(orig_lo, orig_hi, tr.strand, pad, &mut buf);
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
            let key = (tr.seqid.as_str(), tr.strand, tr.gid.as_str());
            let w_use = loo_map.get(&key).map_or(w_star.as_slice(), Vec::as_slice);
            let new_local = correct_tx_mlm(
                &buf,
                &local_orig,
                &bank,
                &inv_sd,
                &inv_sa,
                w_use,
                seed_bonus,
            );
            let mut new_cds: Vec<Span> = new_local
                .iter()
                .map(|&(a, b)| orient_interval(a - shift, b - shift, tr.strand, len))
                .collect();
            new_cds.sort_unstable();
            if new_cds == tr.cds {
                return None;
            }
            let pred_orig: Vec<Span> = gaps(&new_local)
                .into_iter()
                .map(|(s, e)| (s - shift, e - shift))
                .collect();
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

pub fn mlm_debug_check(
    gt_pos: Vec<i64>,
    ag_end: Vec<i64>,
    d_feat: Vec<f32>,
    a_feat: Vec<f32>,
    dim: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let slot = MlmSlot {
        win_lo: 1,
        win_hi: 80,
        gt_pos,
        ag_end,
        d_feat,
        a_feat,
        pairs: vec![(0, 0), (0, 1), (1, 1), (1, 2)],
        allow_empty: true,
        target: Some((1, 1)),
    };
    let np = 2 * dim + Q_DIM;
    let w = vec![0.2; np];
    let mut g = vec![0.0; np];
    let mut h = vec![0.0; np * np];
    slot_nll_grad_hess(&slot, dim, &w, &mut g, &mut h);
    symmetrize_upper(&mut h, np);
    let mut g_fd = vec![0.0; np];
    let mut h_fd = vec![0.0; np * np];
    let eps = 1e-6;
    for k in 0..np {
        let mut wp = w.clone();
        wp[k] += eps;
        let mut wm = w.clone();
        wm[k] -= eps;
        g_fd[k] = (slot_nll(&slot, dim, &wp) - slot_nll(&slot, dim, &wm)) / (2.0 * eps);
        let (mut gp, mut gm) = (vec![0.0; np], vec![0.0; np]);
        let mut dummy = vec![0.0; np * np];
        slot_nll_grad_hess(&slot, dim, &wp, &mut gp, &mut dummy);
        dummy.fill(0.0);
        slot_nll_grad_hess(&slot, dim, &wm, &mut gm, &mut dummy);
        for r in 0..np {
            h_fd[r * np + k] = (gp[r] - gm[r]) / (2.0 * eps);
        }
    }
    (
        g.iter().zip(g_fd).map(|(a, b)| (a - b).abs()).collect(),
        h.iter().zip(h_fd).map(|(a, b)| (a - b).abs()).collect(),
        w,
    )
}
